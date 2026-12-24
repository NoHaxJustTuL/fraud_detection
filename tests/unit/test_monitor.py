"""Monitor: PSI states, reset, Poisson alert-rate test, OOD/writer/mismatch banners, latency, stats, run loop."""

from __future__ import annotations

import asyncio
import json
import math
import time
from pathlib import Path

import numpy as np
import pytest

from fraudrt.config import Config, MonitorConfig, SseConfig, WriterConfig
from fraudrt.features import FEATURE_ORDER, build_features, raw_matrix
from fraudrt.modeling.artifact import load_artifact
from fraudrt.modeling.calibration import Platt
from fraudrt.modeling.policy import Policy
from fraudrt.serving.hub import Hub, encode
from fraudrt.serving.monitor import LATENCY_EDGES_MS, Monitor
from fraudrt.serving.ood import OodGuard
from fraudrt.serving.writer import DbWriter

EDGES = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
CENTERS = np.arange(10) * 0.1 + 0.05
UNIFORM = [100] * 10  # per 1000: the reference itself
MODERATE = [160, 160, 40, 40, 100, 100, 100, 100, 100, 100]  # PSI = 0.12 ln 4 = 0.166: WARN zone
SHIFTED = [0] * 9 + [1000]  # everything in the top decile: PSI ~ 8


class FakeHub:
    def __init__(self) -> None:
        self.events: list[tuple[str, dict]] = []

    def publish(self, event: str, payload: dict) -> str | None:
        encode(payload)  # must be JSON-safe like the real hub
        self.events.append((event, payload))
        return None

    def of(self, event: str) -> list[dict]:
        return [p for e, p in self.events if e == event]


class FakeClock:
    def __init__(self, t: float = 1_800_000_000.0) -> None:
        self.t = t

    def __call__(self) -> float:
        return self.t


def meta(expected: float | None = 2.0, dataset: str = "zenodo_v7", model_id: str = "m-1") -> dict:
    feats = {f: {"edges": EDGES, "ref_fracs": [0.1] * 10} for f in FEATURE_ORDER}
    return {
        "model_id": model_id,
        "dataset": dataset,
        "drift_reference": {"score": {"edges": EDGES, "ref_fracs": [0.1] * 10}, "features": feats,
                            "top_features": list(FEATURE_ORDER[:8])},
        "policy": {"expected_alerts_per_1000": expected},
    }


def scores(counts_per_1000: list[int], n: int, seed: int = 0) -> np.ndarray:
    """n scores at the bin centres with exactly the given per-1000 bin counts (scaled), shuffled."""
    assert sum(counts_per_1000) == 1000
    reps = [c * n // 1000 for c in counts_per_1000]
    s = np.repeat(CENTERS, reps)
    return np.random.default_rng(seed).permutation(s)


def feed(m: Monitor, p: np.ndarray, *, chunk: int = 200, alerts: np.ndarray | None = None,
         ood: np.ndarray | None = None, batch: bool = True, ms: float = 2.0) -> None:
    for i in range(0, len(p), chunk):
        sl = slice(i, i + chunk)
        pp = p[sl]
        X = np.tile(pp[:, None], (1, len(FEATURE_ORDER)))  # features follow the scores
        a = None if alerts is None else alerts[sl]
        o = None if ood is None else ood[sl]
        m.observe(p=pp, X=X, n_alerts=0 if a is None else int(a.sum()), n_ood=0 if o is None else int(o.sum()),
                  service_ms_total=ms, batch=batch, alert_mask=a, ood_mask=o)


def new_monitor(cfg: MonitorConfig | None = None, **kw) -> tuple[Monitor, FakeHub]:
    hub = FakeHub()
    m = Monitor(cfg or MonitorConfig(), hub, **kw)
    m.reset(run_id="run-1", model_meta=meta(), reason="run_start")
    return m, hub


# ------------------------------------------------------------------------------------- PSI
def test_psi_states_insufficient_alarm_at_min_n_and_warn_only_on_full_window():
    m, _ = new_monitor()
    assert m.drift_state()["psi_state"] == "INSUFFICIENT" and m.drift_state()["n"] == 0

    feed(m, scores(SHIFTED, 199))
    d = m.drift_state()
    assert d["n"] == 199 and d["score_psi"] > 5 and d["psi_state"] == "INSUFFICIENT"
    feed(m, scores(SHIFTED, 1))
    assert m.drift_state()["psi_state"] == "ALARM"  # n reaches min_n_alarm = 200

    m.reset(run_id="run-2", model_meta=meta(), reason="run_start")
    feed(m, scores(MODERATE, 500))
    d = m.drift_state()
    assert d["score_psi"] == pytest.approx(0.12 * math.log(4), rel=1e-9)
    assert d["psi_state"] == "OK"  # WARN needs a full window
    feed(m, scores(MODERATE, 500, seed=1))
    d = m.drift_state()
    assert d["n"] == 1000 and d["psi_state"] == "WARN"

    m.reset(run_id="run-3", model_meta=meta(), reason="run_start")
    feed(m, scores(UNIFORM, 1000))
    d = m.drift_state()
    assert d["score_psi"] == pytest.approx(0.0, abs=1e-12) and d["psi_state"] == "OK"
    assert set(d["feature_psi"]) == set(FEATURE_ORDER[:8])
    assert all(v == pytest.approx(0.0, abs=1e-12) for v in d["feature_psi"].values())


def test_window_keeps_only_the_last_window_n_transactions():
    m, _ = new_monitor()
    feed(m, scores(SHIFTED, 1000))
    assert m.drift_state()["psi_state"] == "ALARM"
    feed(m, scores(UNIFORM, 1000), chunk=300)  # wraps the ring at odd offsets
    d = m.drift_state()
    assert d["n"] == 1000 and d["score_psi"] == pytest.approx(0.0, abs=1e-12)
    m.observe(p=scores(SHIFTED, 2000), X=np.zeros((2000, 29)), n_alerts=0, n_ood=0, service_ms_total=1.0,
              batch=True)  # one batch larger than the window
    assert m.drift_state()["n"] == 1000 and m.drift_state()["psi_state"] == "ALARM"


def test_reset_clears_windows_and_swaps_the_reference():
    m, hub = new_monitor()
    feed(m, scores(SHIFTED, 1000), alerts=np.ones(1000, dtype=bool))
    m.observe_http("/v1/score", 1.0)
    m.check()
    assert m.stats()["n_scored"] == 1000 and m.drift_state()["history"]

    shifted_ref = meta(expected=5.0, model_id="m-2")
    shifted_ref["drift_reference"]["score"]["ref_fracs"] = [1e-4] * 9 + [1 - 9e-4]
    m.reset(run_id="run-1", model_meta=shifted_ref, reason="model_activate")
    s, d = m.stats(), m.drift_state()
    # same run: the drift window, reference and banners are new, the run's KPIs carry on
    assert (d["n"], d["psi_state"], d["score_psi"], d["alert_rate"]["observed"], s["window_n"]) == (
        0, "INSUFFICIENT", None, 0, 0)
    assert (s["n_scored"], s["alerts_total"], s["model_id"], s["run_id"]) == (1000, 1000, "m-2", "run-1")
    assert s["latency"]["http"]["n"] == 1 and s["latency"]["batch_amortized"]["n"] == 1000
    assert m.active_banners() == [] and hub.of("banner")[-1]["active"] is False  # DRIFT_ALARM retired
    assert len(d["history"]) == 1  # kept across a model activation
    feed(m, scores(SHIFTED, 1000))
    d = m.drift_state()
    assert d["score_psi"] < 0.01 and d["psi_state"] == "OK"  # judged against the new reference
    assert d["alert_rate"]["expected"] == pytest.approx(5.0) and d["alert_rate"]["observed"] == 0
    assert m.stats()["n_scored"] == 2000

    m.reset(run_id="run-2", model_meta=meta(), reason="run_start")
    s = m.stats()
    assert m.drift_state()["history"] == [] and s["run_id"] == "run-2"
    assert (s["n_scored"], s["alerts_total"], s["latency"]["http"]["n"], s["throughput_tps"]) == (0, 0, 0, 0.0)


def test_missing_reference_is_insufficient_not_an_error():
    m = Monitor(MonitorConfig(), FakeHub())
    m.reset(run_id="r", model_meta={"model_id": "fake"}, reason="run_start")
    feed(m, scores(SHIFTED, 1000))
    d = m.drift_state()
    assert (d["score_psi"], d["psi_state"], d["feature_psi"], d["alert_rate"]["state"]) == (
        None, "INSUFFICIENT", {}, "INSUFFICIENT")
    assert m.check() == []


# ------------------------------------------------------------------------------- banners
def test_banner_transitions():
    m, _ = new_monitor()
    assert m.check() == []
    feed(m, scores(SHIFTED, 1000))
    (b,) = m.check()
    assert (b["code"], b["level"], b["active"]) == ("DRIFT_ALARM", "alarm", True)
    assert "PSI" in b["message"] and isinstance(b["at"], float)
    assert m.check() == []  # no change, no transition
    assert [x["code"] for x in m.active_banners()] == ["DRIFT_ALARM"]

    feed(m, scores(MODERATE, 1000))
    t = {x["code"]: x["active"] for x in m.check()}
    assert t == {"DRIFT_ALARM": False, "DRIFT_WARN": True}

    # a reset retires the active banners at once (published), so the next check has nothing to clear
    hub = m.hub
    n_events = len(hub.events)
    m.reset(run_id="run-2", model_meta=meta(), reason="run_start")
    [off] = hub.of("banner")[-1:]
    assert len(hub.events) == n_events + 1 and (off["code"], off["active"], off["level"]) == ("DRIFT_WARN", False, "warn")
    assert m.active_banners() == [] and m.check() == []
    feed(m, scores(SHIFTED, 1000))
    assert [(x["code"], x["active"]) for x in m.check()] == [("DRIFT_ALARM", True)]  # raised again by the data


def test_ood_rate_banner():
    m, _ = new_monitor()
    ood = np.zeros(400, dtype=bool)
    ood[::50] = True  # 2% OOD
    feed(m, scores(UNIFORM, 400), ood=ood)
    assert m.drift_state()["ood_rate"] == pytest.approx(0.02)
    assert [(x["code"], x["level"], x["active"]) for x in m.check()] == [("OOD_RATE", "warn", True)]

    feed(m, scores(UNIFORM, 1000), ood=np.r_[np.ones(5, bool), np.zeros(995, bool)])  # now 0.5%: fine
    assert [(x["code"], x["active"]) for x in m.check()] == [("OOD_RATE", False)]

    feed(m, scores(UNIFORM, 100), ood=np.ones(100, bool))  # 10% of the window
    assert [(x["code"], x["active"]) for x in m.check()] == [("OOD_RATE", True)]
    m.reset(run_id="run-2", model_meta=meta(), reason="run_start")
    assert m.active_banners() == [] and m.check() == []  # retired by the reset

    m.reset(run_id="run-3", model_meta=meta(), reason="run_start")
    feed(m, scores(UNIFORM, 100), ood=np.ones(100, bool))  # 100%, but n < min_n_alarm
    assert m.check() == []


# ------------------------------------------------------------------------------- alert rate
def _alert_rate_alarms(m: Monitor, alerts: np.ndarray, step: int = 500) -> list[int]:
    """Feed a uniform score stream with the given alert flags, checking every ``step`` tx."""
    p = np.tile(CENTERS, len(alerts) // 10 + 1)[: len(alerts)]
    hits = []
    for i in range(0, len(alerts), step):
        feed(m, p[i : i + step], alerts=alerts[i : i + step])
        if m.drift_state()["alert_rate"]["state"] == "ALARM":
            hits.append(i + step)
    return hits


def test_poisson_alert_rate_no_false_alarm_on_a_stationary_stream():
    m, _ = new_monitor()
    rng = np.random.default_rng(7)
    alerts = rng.random(200_000) < 0.002  # exactly the expected 2 per 1000
    assert _alert_rate_alarms(m, alerts) == []
    d = m.drift_state()["alert_rate"]
    assert d["expected"] == pytest.approx(2.0) and d["state"] == "OK" and 0 < d["p_value"] <= 1


def test_poisson_alert_rate_alarms_on_a_surge():
    m, _ = new_monitor()
    rng = np.random.default_rng(8)
    calm = rng.random(5000) < 0.002
    surge = rng.random(2000) < 0.02  # 10x the expected rate
    hits = _alert_rate_alarms(m, np.r_[calm, surge])
    assert hits and hits[0] <= 5000 + 1000
    t = {x["code"]: x for x in m.check()}
    assert t["ALERT_RATE"]["active"] and t["ALERT_RATE"]["level"] == "alarm"
    ar = m.drift_state()["alert_rate"]
    assert ar["observed"] > 10 and ar["p_value"] < 1e-3


def test_alert_rate_needs_min_n_and_counts_attribution():
    m, _ = new_monitor()
    for _ in range(3):  # 3 alerts in 3 single requests: p tiny, but n < min_n_alarm
        m.observe(p=np.array([0.95]), X=np.zeros((1, 29)), n_alerts=1, n_ood=0, service_ms_total=0.3,
                  batch=False)
    ar = m.drift_state()["alert_rate"]
    assert ar["observed"] == 3 and ar["p_value"] < 1e-3 and ar["state"] == "INSUFFICIENT"
    m.observe(p=np.full(200, 0.5), X=np.zeros((200, 29)), n_alerts=0, n_ood=0, service_ms_total=4.0, batch=True)
    assert m.drift_state()["alert_rate"]["state"] == "OK"  # 3 vs 0.41 expected: p = 0.008


# ---------------------------------------------------------------------------------- latency
def test_latency_histograms_single_vs_batch_amortized_vs_http():
    m, _ = new_monitor()
    for i in range(1, 101):
        m.observe(p=np.array([0.5]), X=np.zeros((1, 29)), n_alerts=0, n_ood=0, service_ms_total=i / 100,
                  batch=False)
    m.observe(p=np.full(200, 0.5), X=np.zeros((200, 29)), n_alerts=0, n_ood=0, service_ms_total=4.0, batch=True)
    m.observe(p=np.full(100, 0.5), X=np.zeros((100, 29)), n_alerts=0, n_ood=0, service_ms_total=10.0, batch=True)
    m.observe_http("/v1/score", 0.8)
    m.observe_http("/v1/score/", 1.2)
    m.observe_http("/v1/stream", 60_000.0)  # long-lived SSE: not a scoring latency
    m.observe_http("/v1/score/batch", 12.0)
    lat = m.stats()["latency"]
    single, batch, http = lat["single"], lat["batch_amortized"], lat["http"]
    assert (single["n"], single["p50"], single["p95"], single["p99"], single["max"]) == (100, 0.5, 0.95, 0.99, 1.0)
    assert batch["n"] == 300  # weighted by transactions
    assert batch["p50"] == pytest.approx(0.02) and batch["p95"] == pytest.approx(0.1)
    assert batch["max"] == pytest.approx(0.1)
    assert (http["n"], http["max"]) == (2, 1.2) and lat["http_batch"]["n"] == 1
    for track in (single, batch, http):
        h = track["hist"]
        assert h["edges"] == list(LATENCY_EDGES_MS) and len(h["counts"]) == len(h["edges"]) - 1
        assert sum(h["counts"]) == track["n"]
    ratios = np.diff(np.log10(LATENCY_EDGES_MS))
    assert np.allclose(ratios, ratios[0])  # fixed log-spaced bins
    assert LATENCY_EDGES_MS[0] == pytest.approx(0.01) and LATENCY_EDGES_MS[-1] == pytest.approx(10_000.0)
    # the batch histogram: 200 tx in the 0.02 ms bin, 100 in the 0.1 ms bin
    edges = np.array(LATENCY_EDGES_MS)
    counts = np.array(batch["hist"]["counts"])
    assert counts[np.searchsorted(edges, 0.02, side="right") - 1] == 200
    assert counts[np.searchsorted(edges, 0.1, side="right") - 1] == 100


def test_latency_samples_sets_what_the_percentiles_cover():
    m, _ = new_monitor(MonitorConfig(latency_samples=50))
    for i in range(1, 101):
        m.observe(p=np.array([0.5]), X=np.zeros((1, 29)), n_alerts=0, n_ood=0, service_ms_total=float(i), batch=False)
    m.observe(p=np.full(20, 0.5), X=np.zeros((20, 29)), n_alerts=0, n_ood=0, service_ms_total=4.0, batch=True)
    lat = m.stats()["latency"]
    single = lat["single"]
    assert (single["n"], single["n_percentiles"]) == (100, 50)
    assert single["p50"] == 75.0 and sum(single["hist"]["counts"]) == 100  # the last 50 values are 51..100
    assert (lat["batch_amortized"]["n"], lat["batch_amortized"]["n_percentiles"]) == (20, 20)  # in transactions
    assert (lat["http"]["n"], lat["http"]["n_percentiles"], lat["http"]["p50"]) == (0, 0, None)


def test_latency_values_outside_the_bins_are_clamped():
    m, _ = new_monitor()
    for ms in (0.0001, 1e6, float("nan")):
        m.observe(p=np.array([0.5]), X=np.zeros((1, 29)), n_alerts=0, n_ood=0, service_ms_total=ms, batch=False)
    h = m.stats()["latency"]["single"]
    assert h["n"] == 2 and h["hist"]["counts"][0] == 1 and h["hist"]["counts"][-1] == 1 and h["max"] == 1e6


# ------------------------------------------------------------------------------------ stats
def test_stats_counters_throughput_and_alerts_per_event_hour():
    clock = FakeClock()
    m = Monitor(MonitorConfig(), FakeHub(), clock=clock)
    m.reset(run_id="run-1", model_meta=meta(), reason="run_start")
    m.set_extra_stats(lambda: {"open_alerts": 4})
    t0 = 1_769_385_600.0
    for sec in range(5):
        for j in range(5):  # 50 tx per wall second, in batches of 10
            ev = t0 + 720.0 * (sec + j / 5) + np.arange(10)
            m.observe(p=np.full(10, 0.5), X=np.zeros((10, 29)), n_alerts=1, n_ood=0, service_ms_total=1.0,
                      batch=True, n_audits=1 if j == 0 else 0, event_time=ev)
        clock.t += 1.0
    s = m.stats()
    assert s["n_scored"] == 250 and s["alerts_total"] == 25 and s["audits"] == 5
    assert s["alerts_per_1000"] == pytest.approx(100.0)
    assert s["throughput_tps"] == pytest.approx(50.0)
    span = (t0 + 720.0 * (4 + 4 / 5) + 9) - t0
    assert s["alerts_per_event_hour"] == pytest.approx(25 * 3600.0 / span)
    assert s["event_time_last"] == pytest.approx(t0 + span)
    assert s["open_alerts"] == 4 and s["run_id"] == "run-1"
    clock.t += 30.0
    assert m.stats()["throughput_tps"] == 0.0  # idle
    json.loads(encode(s))


def test_alerts_per_event_hour_needs_ten_event_minutes():
    m, _ = new_monitor()
    m.observe(p=np.array([0.9]), X=np.zeros((1, 29)), n_alerts=1, n_ood=0, service_ms_total=0.3, batch=False,
              event_time=1_769_385_600.0)
    m.observe(p=np.array([0.9]), X=np.zeros((1, 29)), n_alerts=1, n_ood=0, service_ms_total=0.3, batch=False,
              event_time=1_769_385_660.0)
    assert m.stats()["alerts_per_event_hour"] is None


def test_observe_is_cheap():
    m, _ = new_monitor()
    rng = np.random.default_rng(0)
    p, X = rng.random(200), rng.normal(size=(200, 29))
    p1, X1 = p[:1].copy(), X[:1].copy()
    n = 2000
    t = time.perf_counter()
    for _ in range(n):
        m.observe(p=p, X=X, n_alerts=1, n_ood=0, service_ms_total=4.0, batch=True, event_time=1.7e9)
    per_batch_ms = (time.perf_counter() - t) / n * 1e3
    t = time.perf_counter()
    for _ in range(n):
        m.observe(p=p1, X=X1, n_alerts=0, n_ood=0, service_ms_total=0.3, batch=False)
    per_single_ms = (time.perf_counter() - t) / n * 1e3
    assert per_batch_ms < 0.25, per_batch_ms  # measured ~0.005 ms
    assert per_single_ms < 0.1, per_single_ms


# --------------------------------------------------------------------------------- run loop
@pytest.mark.anyio
async def test_run_loop_publishes_stats_drift_banners_and_writes_snapshots(tmp_path: Path):
    hub = Hub(SseConfig(), boot_id="b00t")
    writer = DbWriter(tmp_path / "var" / "db.sqlite", WriterConfig())
    writer.start()
    try:
        m = Monitor(MonitorConfig(snapshot_s=0.05), hub, writer, stats_interval_s=0.02)
        m.reset(run_id="run-1", model_meta=meta(), reason="run_start")
        sub = hub.subscribe()
        assert (await asyncio.wait_for(sub.__anext__(), 1.0)).event == "snapshot"
        feed(m, scores(SHIFTED, 400))
        stop = asyncio.Event()
        task = asyncio.create_task(m.run(stop))
        await asyncio.sleep(0.3)
        stop.set()
        await asyncio.wait_for(task, 1.0)  # stops promptly
        seen: dict[str, list[dict]] = {}
        while True:
            try:
                ev = await asyncio.wait_for(sub.__anext__(), 0.05)
            except TimeoutError:
                break
            seen.setdefault(ev.event, []).append(json.loads(ev.raw_data))
        sub.close()
        assert len(seen["stats"]) >= 5 and seen["stats"][-1]["n_scored"] == 400
        assert len(seen["drift"]) >= 2 and seen["drift"][-1]["psi_state"] == "ALARM"
        assert [b["code"] for b in seen["banner"]] == ["DRIFT_ALARM"]  # one transition, not one per tick
        assert writer.flush()
        rows = writer.query("SELECT * FROM monitor_snapshots ORDER BY id")
        assert len(rows) >= 2
        r = rows[-1]
        assert (r["run_id"], r["model_id"], r["n"], r["psi_state"]) == ("run-1", "m-1", 400, "ALARM")
        blob = json.loads(r["stats"])
        assert blob["stats"]["n_scored"] == 400 and blob["drift"]["score_psi"] == pytest.approx(r["score_psi"])
    finally:
        writer.close()


@pytest.mark.anyio
async def test_run_loop_survives_a_failing_writer():
    class DeadWriter:
        def submit(self, table: str, row: dict, op: str = "insert") -> None:
            raise RuntimeError("writer gone")  # e.g. WriterUnavailable

    hub = FakeHub()
    m = Monitor(MonitorConfig(snapshot_s=0.02), hub, DeadWriter(), stats_interval_s=0.01)
    m.reset(run_id="run-1", model_meta=meta(), reason="run_start")
    feed(m, scores(SHIFTED, 300))
    stop = asyncio.Event()
    task = asyncio.create_task(m.run(stop))
    await asyncio.sleep(0.15)
    stop.set()
    await asyncio.wait_for(task, 1.0)
    assert len(hub.of("drift")) >= 2 and len(hub.of("stats")) >= 4  # kept ticking after failed writes
    assert [(b["code"], b["active"]) for b in hub.of("banner")] == [("DRIFT_ALARM", True)]


# ----------------------------------------------------------------- synthetic artifact sanity
def _score_frame(art, df):
    X = build_features(df)
    raw = art.booster.predict(X, raw_score=True, num_threads=1)
    p = Platt.from_dict(art.metadata["calibration"])(raw)
    return p, X


def test_synthetic_model_stationary_stream_vs_shifted_stream(synthetic_artifact_path: Path, synthetic_frame):
    art = load_artifact(synthetic_artifact_path)
    test = synthetic_frame[synthetic_frame.split == "test"].reset_index(drop=True)
    m = Monitor(MonitorConfig(window_n=1000), FakeHub())
    m.reset(run_id="run-1", model_meta=art.metadata, reason="run_start")
    p, X = _score_frame(art, test)
    alerts = Policy.from_dict(art.metadata["policy"]).decide_many(p) != "ALLOW"
    for i in range(0, len(p), 200):
        sl = slice(i, i + 200)
        m.observe(p=p[sl], X=X[sl], n_alerts=int(alerts[sl].sum()), n_ood=0, service_ms_total=3.0, batch=True,
                  alert_mask=alerts[sl])
    d = m.drift_state()
    assert d["n"] == 1000 and d["score_psi"] < 0.10 and d["psi_state"] == "OK"
    assert max(d["feature_psi"].values()) < 0.10
    assert d["alert_rate"]["state"] == "OK"

    shifted = test.copy()
    shifted["v14"] = shifted["v14"] - 3.0  # the synthetic fraud direction
    shifted["v12"] = shifted["v12"] - 2.0
    m.reset(run_id="run-2", model_meta=art.metadata, reason="run_start")
    ps, Xs = _score_frame(art, shifted)
    m.observe(p=ps[:200], X=Xs[:200], n_alerts=0, n_ood=0, service_ms_total=3.0, batch=True)
    d = m.drift_state()
    assert d["score_psi"] >= 0.25 and d["psi_state"] == "ALARM"
    assert d["feature_psi"].get("v14", 1.0) >= 0.25 or d["feature_psi"].get("v12", 1.0) >= 0.25


# ------------------------------------------------------------- planning numbers (real models)
def _stream_psi(meta_: dict, p: np.ndarray, window: int = 1000) -> list[float]:
    m = Monitor(MonitorConfig(window_n=window), FakeHub())
    out = []
    for i in range(0, len(p) - window + 1, window):
        m.reset(run_id="r", model_meta=meta_, reason="run_start")
        m.observe(p=p[i : i + window], X=np.zeros((window, 29)), n_alerts=0, n_ood=0, service_ms_total=1.0,
                  batch=True)
        out.append(m.drift_state()["score_psi"])
    return out


@pytest.mark.data
def test_planning_drift_numbers_on_trained_models(project_config: Config):
    from helpers import require_model, require_processed

    from fraudrt.data.loaders import load_processed

    cfg = project_config
    require_processed(cfg, "ulb")
    require_processed(cfg, "zenodo_v7")
    ulb = load_artifact(require_model(cfg, "ulb-latest"))
    zen = load_artifact(require_model(cfg, "zenodo_v7-latest"))
    ulb_test = load_processed("ulb", cfg, split="test")
    zen_test = load_processed("zenodo_v7", cfg, split="test")

    p_ulb, X_ulb = _score_frame(ulb, ulb_test)
    p_zen, _ = _score_frame(zen, zen_test)
    p_zen_ulb, X_zen = _score_frame(ulb, zen_test)

    own_ulb = np.array(_stream_psi(ulb.metadata, p_ulb))
    own_zen = np.array(_stream_psi(zen.metadata, p_zen))
    cross = np.array(_stream_psi(ulb.metadata, p_zen_ulb))
    print(f"\nULB own: p50 {np.median(own_ulb):.3f} max {own_ulb.max():.3f} (planning 0.025 / 0.087); "
          f"Zenodo own max {own_zen.max():.4f} (<= 0.007); Zenodo via ULB median {np.median(cross):.2f} (~0.79)")
    assert np.median(own_ulb) < 0.06 and own_ulb.max() < 0.20
    assert own_zen.max() < 0.03
    assert 0.5 < np.median(cross) < 1.2 and 0.6 < cross[0] < 1.0  # planning: ~0.79 on the first 1,000

    # the live monitor: ALARM within the first 200-500 transactions of Zenodo through the ULB model
    m = Monitor(MonitorConfig(), FakeHub())
    m.reset(run_id="swap", model_meta=ulb.metadata, reason="model_activate")
    first_alarm = None
    for i in range(0, 1000, 100):
        m.observe(p=p_zen_ulb[i : i + 100], X=X_zen[i : i + 100], n_alerts=0, n_ood=0, service_ms_total=1.0,
                  batch=True)
        if first_alarm is None and m.drift_state()["psi_state"] == "ALARM":
            first_alarm = i + 100
    assert first_alarm is not None and first_alarm <= 500

    # Poisson alert-rate test: no false alarm on ULB's own test stream (MODEL + OOD alerts), checked every 200 tx
    pol = Policy.from_dict(ulb.metadata["policy"])
    ood = OodGuard.from_metadata(ulb.metadata).is_ood(raw_matrix(ulb_test))
    alerts = pol.decide_many(p_ulb, ood) != "ALLOW"
    m = Monitor(MonitorConfig(), FakeHub())
    m.reset(run_id="ulb", model_meta=ulb.metadata, reason="run_start")
    alarms = 0
    for i in range(0, len(p_ulb), 200):
        sl = slice(i, i + 200)
        m.observe(p=p_ulb[sl], X=X_ulb[sl], n_alerts=int(alerts[sl].sum()), n_ood=int(ood[sl].sum()),
                  service_ms_total=1.0, batch=True, alert_mask=alerts[sl], ood_mask=ood[sl])
        alarms += any(b["code"] == "ALERT_RATE" and b["active"] for b in m.check())
    print(f"ULB test: {int(alerts.sum())} alerts, ALERT_RATE alarms: {alarms}")
    assert alarms == 0
