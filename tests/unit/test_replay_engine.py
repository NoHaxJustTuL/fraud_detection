"""ReplayEngine with a fake sink: modes, batch limits, pacing, stop, nothing dropped, label-side counts."""

from __future__ import annotations

import asyncio
import math
import time

import numpy as np
import pandas as pd
import pytest

from fraudrt.replay.engine import FINISHED, RUNNING, STOPPED, ReplayEngine, replay_label, run_mismatch
from fraudrt.replay.oracle import RESOLVED, Oracle
from fraudrt.replay.sinks import BATCH, SINGLE, SendResult, SinkError
from fraudrt.replay.sources import select_frame


class FakeSink:
    """Scores by label: frauds BLOCK (MODEL alert), every 4th fraud slips through as ALLOW; records sends."""

    def __init__(self, mode: str, labels: dict[str, int], fail_after: int | None = None) -> None:
        self.mode = mode
        self.labels = labels
        self.sends: list[tuple[float, list[str]]] = []
        self.fail_after = fail_after
        self.retries = 0
        self._frauds = 0
        self._alerts = 0

    async def send(self, payloads: list[dict]) -> list[SendResult]:
        if self.fail_after is not None and len(self.sends) >= self.fail_after:
            raise SinkError("server unreachable")
        self.sends.append((time.monotonic(), [p["transaction_id"] for p in payloads]))
        out = []
        for p in payloads:
            assert "label" not in p
            alert = None
            decision = "ALLOW"
            if self.labels[p["transaction_id"]]:
                self._frauds += 1
                if self._frauds % 4:
                    decision = "BLOCK"
                    self._alerts += 1
                    alert = {"alert_id": f"A{self._alerts}", "kind": "MODEL", "state": "NEW"}
            out.append(SendResult(200, body={"transaction_id": p["transaction_id"], "decision": decision, "risk": 0.5,
                                             "raw_score": 0.0, "service_time_ms": 0.1, "decided_at": time.time(),
                                             "alert": alert, "cached": False}, client_ms=0.5))
        await asyncio.sleep(0)
        return out

    async def aclose(self) -> None:
        return None


def frame(n: int = 400, dt: float = 10.0, gap_at: int | None = None, gap_s: float = 0.0) -> pd.DataFrame:
    t = 1_769_385_600.0 + dt * np.arange(n)
    if gap_at is not None:
        t[gap_at:] += gap_s
    df = pd.DataFrame({"transaction_id": [f"E-{i:05d}" for i in range(n)], "event_time": t, "amount": 1.0})
    for i in range(1, 29):
        df[f"v{i}"] = 0.5
    df["label"] = np.array([1 if i % 25 == 0 else 0 for i in range(n)], dtype=np.int8)
    df["split"] = "test"
    return df


def labels_of(df: pd.DataFrame) -> dict[str, int]:
    return dict(zip(df.transaction_id, df.label.astype(int)))


@pytest.mark.anyio
async def test_single_mode_max_speed_sends_everything_in_order():
    df = frame()
    src = select_frame(df, dataset="synthetic", split="test")
    sink = FakeSink(SINGLE, labels_of(df))
    statuses: list[str] = []
    eng = ReplayEngine(src, sink, speed=math.inf, on_status=lambda st, reason: statuses.append(st["state"]))
    st = await eng.run()
    assert st["state"] == FINISHED and st["sent"] == st["total"] == 400 and st["statuses"] == {"200": 400}
    assert [ids for _, ids in sink.sends] == [[t] for t in df.transaction_id]
    frauds = int(df.label.sum())
    assert st["frauds_sent"] == frauds and st["true_missed_frauds"] == frauds // 4 and st["frauds_alerted"] == frauds - frauds // 4
    assert st["alerts"] == st["alerts_by_kind"]["MODEL"] == frauds - frauds // 4
    assert st["speed"] is None and st["max_speed"] and st["lag_s"] == 0.0
    assert statuses[0] == RUNNING and statuses[-1] == FINISHED
    assert eng.decision == ["BLOCK" if x else "ALLOW" for x in
                            [(lab and (k % 4)) for k, lab in zip(np.cumsum(df.label), df.label)]]


@pytest.mark.anyio
async def test_batch_mode_respects_batch_max_and_interval():
    df = frame(n=450, dt=1.0)
    src = select_frame(df, dataset="synthetic", split="test")
    sink = FakeSink(BATCH, labels_of(df))
    st = await ReplayEngine(src, sink, speed=math.inf, batch_max=200).run()
    assert [len(ids) for _, ids in sink.sends] == [200, 200, 50] and st["sent"] == 450
    # paced: 450 event-s at 1,500x = 0.3 s wall; one batch per 100 ms holding everything due
    sink2 = FakeSink(BATCH, labels_of(df))
    t0 = time.monotonic()
    st2 = await ReplayEngine(src, sink2, speed=1500.0, batch_max=200, batch_interval_ms=100).run()
    wall = time.monotonic() - t0
    sizes = [len(ids) for _, ids in sink2.sends]
    assert st2["state"] == FINISHED and sum(sizes) == 450 and max(sizes) <= 200
    gaps = np.diff([t for t, _ in sink2.sends])
    assert np.all(gaps >= 0.095) and 2 <= len(sizes) <= 8 and 0.25 <= wall < 3.0
    flat = [t for _, ids in sink2.sends for t in ids]
    assert flat == list(df.transaction_id)  # nothing dropped or reordered


@pytest.mark.anyio
async def test_gap_skipping_and_pause_resume_stop():
    df = frame(n=60, dt=1.0, gap_at=30, gap_s=36_000.0)  # a 10-hour hole in the middle
    src = select_frame(df, dataset="synthetic", split="test")
    sink = FakeSink(SINGLE, labels_of(df))
    eng = ReplayEngine(src, sink, speed=300.0, max_idle_s=0.5)
    t0 = time.monotonic()
    st = await eng.run()
    assert st["state"] == FINISHED and time.monotonic() - t0 < 2.0  # 10 h at 300x would be 120 s
    assert st["gaps_skipped"] == 1 and st["skipped_event_s"] == pytest.approx(36_000.0, abs=1.0)

    sink2 = FakeSink(SINGLE, labels_of(df))
    eng2 = ReplayEngine(select_frame(df, dataset="synthetic", split="test"), sink2, speed=20.0)
    task = asyncio.create_task(eng2.run())
    await asyncio.sleep(0.3)
    eng2.pause()
    await asyncio.sleep(0.05)
    n_paused = eng2.sent
    await asyncio.sleep(0.3)
    assert eng2.sent == n_paused and eng2.status()["state"] == "paused"
    eng2.resume()
    await asyncio.sleep(0.2)
    assert eng2.sent > n_paused
    eng2.request_stop()
    st2 = await asyncio.wait_for(task, 2.0)
    assert st2["state"] == STOPPED and 0 < st2["sent"] < 60
    assert [t for _, ids in sink2.sends for t in ids] == list(df.transaction_id[: st2["sent"]])


@pytest.mark.anyio
async def test_sink_failure_stops_and_reports_where():
    df = frame(n=50)
    sink = FakeSink(SINGLE, labels_of(df), fail_after=20)
    st = await ReplayEngine(select_frame(df, dataset="synthetic", split="test"), sink, speed=math.inf).run()
    assert st["state"] == STOPPED and st["sent"] == 20 and "unreachable" in st["error"]


@pytest.mark.anyio
async def test_slow_sink_reports_its_lag_and_drops_nothing():
    df = frame(n=20, dt=1.0)

    class SlowSink(FakeSink):
        async def send(self, payloads):
            await asyncio.sleep(0.03)
            return await super().send(payloads)

    sink, seen = SlowSink(SINGLE, labels_of(df)), []
    eng = ReplayEngine(select_frame(df, dataset="synthetic", split="test"), sink, speed=100.0,  # due every 10 ms
                       on_status=lambda st, reason: seen.append((st["state"], st["lag_s"])), progress_interval_s=0.0)
    st = await eng.run()
    assert st["state"] == FINISHED and st["sent"] == len(sink.sends) == 20
    assert st["max_lag_s"] >= 0.3 and eng.lags[0] < eng.lags[10] < eng.lags[-1]  # ~20 ms further behind per send
    assert max(lag for state, lag in seen if state == RUNNING) >= 0.3 and st["lag_s"] == 0.0


class ReplySink(FakeSink):
    """Answers every row with a REVIEW alert; ``reply(k)`` -> (extra body keys, attempts) of the k-th row."""

    def __init__(self, reply) -> None:
        super().__init__(SINGLE, {})
        self.reply = reply

    async def send(self, payloads):
        k = len(self.sends)
        self.sends.append((0.0, [p["transaction_id"] for p in payloads]))
        extra, attempts = self.reply(k)
        body = {"decision": "REVIEW", "alert": {"alert_id": f"A{k}", "kind": "MODEL"}, "cached": False, **extra}
        return [SendResult(200, body=body, attempts=attempts)]


@pytest.mark.anyio
async def test_stops_when_another_run_was_opened():
    sink = ReplySink(lambda k: ({"run_id": "R1" if k < 5 else "R2"}, 1))
    st = await ReplayEngine(select_frame(frame(n=20), dataset="synthetic", split="test"), sink, speed=math.inf, run_id="R1").run()
    assert st["state"] == STOPPED and st["sent"] == 5 and len(sink.sends) == 6 and st["alerts"] == 5
    assert "R1" in st["error"] and "R2" in st["error"]


@pytest.mark.anyio
async def test_alert_whose_first_response_was_lost_is_counted_once():
    # row 0: normal; 1: cached answer to a retry; 2: cached resend; 3: row 1's alert again
    replies = [({}, 1), ({"cached": True}, 2), ({"cached": True}, 1),
               ({"cached": True, "alert": {"alert_id": "A1", "kind": "MODEL"}}, 2)]
    st = await ReplayEngine(select_frame(frame(n=4), dataset="synthetic", split="test"), ReplySink(replies.__getitem__),
                            speed=math.inf).run()
    assert st["state"] == FINISHED and st["alerts"] == 2 and st["alerts_by_kind"] == {"MODEL": 2} and st["cached"] == 3


@pytest.mark.anyio
async def test_oracle_ticks_on_sent_event_time():
    df = frame(n=600, dt=10.0)  # 100 minutes of event time
    src = select_frame(df, dataset="synthetic", split="test")

    resolved_at: dict[str, float] = {}
    eng: ReplayEngine | None = None

    async def resolver(alert_id: str, resolution: str) -> str:
        resolved_at[alert_id] = eng.status()["event_time"]
        return RESOLVED

    oracle = Oracle(resolver, 1800.0)
    eng = ReplayEngine(src, FakeSink(SINGLE, labels_of(df)), speed=math.inf, oracle=oracle, drain_oracle=False)
    st = await eng.run()
    alert_rows = [i for i, a in enumerate(eng.alert_id) if a]
    due = [i for i in alert_rows if src.event_time[i] + 1800.0 <= src.event_time[-1]]
    assert st["oracle_resolved"] == len(due) and st["oracle_pending"] == len(alert_rows) - len(due)
    for i in due:
        assert resolved_at[eng.alert_id[i]] - src.event_time[i] == pytest.approx(1800.0, abs=10.0)


def test_run_mismatch():
    src = select_frame(frame(n=10), dataset="synthetic", split="test")
    t0, t1 = float(src.event_time[0]), float(src.event_time[-1])
    run = {"run_id": "R1", "dataset": "synthetic", "window_start": None, "window_end": None}
    assert run_mismatch(run, src) is None
    assert run_mismatch({**run, "window_start": t0, "window_end": t1 + 1}, src) is None
    assert "ulb" in run_mismatch({**run, "dataset": "ulb"}, src) and "no dataset" in run_mismatch({**run, "dataset": None}, src)
    assert "window" in run_mismatch({**run, "window_start": t0 + 1}, src) and "window" in run_mismatch({**run, "window_end": t1}, src)


def test_replay_label():
    assert replay_label("zenodo_v7", "test", "2026-01-26", 0, 300, 3600.0) == "replay zenodo_v7 test 2026-01-26 rows 0+300 @3600x"
    assert replay_label("ulb", "test", None, None, None, math.inf) == "replay ulb test @max"
