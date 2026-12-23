"""End-to-end (PLAN.md "Verification" item 5): a real uvicorn on port 0 with models/zenodo_v7-latest and a tmp DB.

Zenodo Jan 26 (1,900 transactions, 8 labelled frauds) goes through ``HttpSink(mode="single")`` at max speed with
an SSE client listening; then the whole day is re-sent into the same run; then a batch-mode pass in a new run.
The CLI (``replay``, ``report-run --check-offline``) and ``record_run`` are exercised against real servers too.
Run with ``pytest -m e2e``; skips cleanly when data/processed or the model is missing.
"""

from __future__ import annotations

import asyncio
import json
import math
from pathlib import Path

import httpx
import numpy as np
import pytest
from helpers import PROJECT_ROOT, require_model, require_processed

from fraudrt.config import Config, load_config
from fraudrt.features import features_from_raw
from fraudrt.modeling.artifact import load_artifact
from fraudrt.modeling.calibration import Platt
from fraudrt.replay.remote import SseListener, http_replay, open_remote_run
from fraudrt.replay.report import dist, offline_parity
from fraudrt.replay.sinks import BATCH, SINGLE
from fraudrt.replay.sources import ReplaySource, load_source, processed_loader

pytestmark = pytest.mark.e2e

MODEL = "zenodo_v7-latest"
DAY = "2026-01-26"
SERVICE_P95_MAX_MS = 5.0
SSE_P95_MAX_MS = 100.0


def e2e_config(tmp: Path) -> Config:
    return load_config(
        PROJECT_ROOT / "configs" / "default.toml",
        overrides={"paths.db": str(tmp / "e2e.sqlite"), "paths.reports": str(tmp / "reports"), "server.port": 0,
                   "server.model": MODEL},
    )


@pytest.fixture(scope="module")
def e2e_cfg(project_config: Config, tmp_path_factory: pytest.TempPathFactory) -> Config:
    require_processed(project_config, "zenodo_v7")
    require_model(project_config, MODEL)
    return e2e_config(tmp_path_factory.mktemp("e2e"))


@pytest.fixture(scope="module")
def server(e2e_cfg: Config):
    from fraudrt.serving.server import run_server_in_thread

    handle = run_server_in_thread(e2e_cfg, model_ref=MODEL)
    yield handle
    handle.stop()


@pytest.fixture(scope="module")
def day(e2e_cfg: Config) -> ReplaySource:
    src = load_source(processed_loader(e2e_cfg), dataset="zenodo_v7", split="test", day=DAY)
    assert len(src) == 1900 and src.n_frauds == 8
    return src


def scored_rows(handle, run_id: str) -> int:
    assert handle.app.state.ctx.writer.flush(30.0)
    return handle.app.state.ctx.writer.query("SELECT COUNT(*) AS n FROM scored_tx WHERE run_id = ?", (run_id,))[0]["n"]


async def run_alerts(client: httpx.AsyncClient, run_id: str) -> list[dict]:
    return (await client.get("/v1/alerts", params={"run_id": run_id, "limit": 5000})).json()["alerts"]


def test_zenodo_day_single_then_resend_then_batch(server, day: ReplaySource, e2e_cfg: Config, record_property):
    listener = SseListener(server.url).start()
    ctx = server.app.state.ctx
    rcfg = e2e_cfg.replay

    async def scenario() -> dict:
        async with httpx.AsyncClient(base_url=server.url, timeout=30.0) as client:
            run = await open_remote_run(client, dataset="zenodo_v7", split="test", speed=math.inf, label="e2e single")
            rid = run["run_id"]
            eng, _ = await http_replay(client, day, mode=SINGLE, speed=math.inf, batch_max=rcfg.batch_max,
                                       batch_interval_ms=rcfg.batch_interval_ms, run_id=rid)
            rows_1 = await asyncio.to_thread(scored_rows, server, rid)
            alerts_1 = await run_alerts(client, rid)
            await asyncio.sleep(0.3)  # let the last SSE events arrive
            sse_alerts_1 = len(listener.of("alert", rid))

            again, _ = await http_replay(client, day, mode=SINGLE, speed=math.inf, batch_max=rcfg.batch_max,
                                         batch_interval_ms=rcfg.batch_interval_ms, run_id=rid)
            rows_2 = await asyncio.to_thread(scored_rows, server, rid)
            alerts_2 = await run_alerts(client, rid)
            await asyncio.sleep(0.3)
            sse_alerts_2 = len(listener.of("alert", rid))

            brun = await open_remote_run(client, dataset="zenodo_v7", split="test", speed=math.inf, label="e2e batch")
            beng, _ = await http_replay(client, day, mode=BATCH, speed=math.inf, batch_max=rcfg.batch_max,
                                        batch_interval_ms=rcfg.batch_interval_ms, run_id=brun["run_id"])
            rows_b = await asyncio.to_thread(scored_rows, server, brun["run_id"])
            stats = (await client.get("/v1/stats")).json()
        return {"rid": rid, "eng": eng, "rows_1": rows_1, "alerts_1": alerts_1, "sse_alerts_1": sse_alerts_1,
                "again": again, "rows_2": rows_2, "alerts_2": alerts_2, "sse_alerts_2": sse_alerts_2,
                "brun": brun, "beng": beng, "rows_b": rows_b, "stats": stats}

    try:
        r = asyncio.run(scenario())
    finally:
        listener.stop()
    eng, again, beng = r["eng"], r["again"], r["beng"]
    n = len(day)

    # every response 200; all 8 labelled frauds alerted; <= 15 MODEL alerts
    st = eng.status()
    assert st["state"] == "finished" and st["statuses"] == {"200": n} and st["cached"] == 0
    frauds = np.flatnonzero(day.labels == 1)
    assert all(eng.decision[i] != "ALLOW" and eng.alert_kind[i] in ("MODEL", "OOD") for i in frauds)
    assert st["frauds_alerted"] == 8 and st["true_missed_frauds"] == 0
    kinds = [a["kind"] for a in r["alerts_1"]]
    assert kinds.count("MODEL") <= 15 and len(kinds) == st["alerts"]

    # re-sending the whole day into the same run: all cached, zero new alerts, rows or alert events
    st2 = again.status()
    assert st2["statuses"] == {"200": n} and st2["cached"] == n and st2["alerts"] == 0
    assert np.array_equal(again.raw_score, eng.raw_score) and again.decision == eng.decision
    assert r["rows_1"] == r["rows_2"] == n  # the writer flushed every row, exactly once
    assert len(r["alerts_2"]) == len(r["alerts_1"]) and r["sse_alerts_2"] == r["sse_alerts_1"] == len(r["alerts_1"])

    # latency: service p95 <= 5 ms; decision -> SSE receipt p95 <= 100 ms (alert events)
    svc = dist(eng.service_ms)
    sse = dist(listener.decision_to_receipt_ms(r["rid"]))
    client = dist(eng.client_ms)
    assert svc["n"] == n and svc["p95"] <= SERVICE_P95_MAX_MS, svc
    assert sse["n"] == len(r["alerts_1"]) and sse["p95"] <= SSE_P95_MAX_MS, sse

    # online == offline, bit for bit (responses and the logged rows)
    art = load_artifact(MODEL, e2e_cfg.paths.models)
    raw = art.booster.predict(features_from_raw(day.raw), raw_score=True, num_threads=1)
    p = Platt.from_dict(art.metadata["calibration"])(raw)
    assert np.array_equal(eng.raw_score, raw) and np.array_equal(eng.risk, p)
    assert np.array_equal(beng.raw_score, raw) and np.array_equal(beng.risk, p)
    parity = offline_parity(e2e_cfg.paths.db, e2e_cfg, [r["rid"], r["brun"]["run_id"]])
    assert parity["n"] == 2 * n and parity["bit_exact"] and parity["decision_agreement"] == 1.0
    assert parity["max_abs_diff_raw_score"] == 0.0 and parity["max_abs_diff_risk"] == 0.0

    # batch pass (new run): every item 200, every row logged; report the amortized time per transaction
    bst = beng.status()
    assert bst["statuses"] == {"200": n} and r["rows_b"] == n and beng.sends == math.ceil(n / e2e_cfg.replay.batch_max)
    amortized = dist(beng.service_ms)
    record_property("single_service_ms", json.dumps(svc))
    record_property("single_client_ms", json.dumps(client))
    record_property("decision_to_sse_ms", json.dumps(sse))
    record_property("batch_amortized_service_ms_per_tx", json.dumps(amortized))
    print(f"\nsingle: service p50 {svc['p50']:.3f} p95 {svc['p95']:.3f} ms; client p50 {client['p50']:.3f} "
          f"p95 {client['p95']:.3f} ms; decision->SSE p95 {sse['p95']:.2f} ms (n={sse['n']})")
    print(f"batch: {beng.sends} requests, amortized service time per tx mean {amortized['mean']:.4f} ms "
          f"(p50 {amortized['p50']:.4f}); monitor batch_amortized {r['stats']['monitor']['latency']['batch_amortized']['p50']}")


def test_cli_replay_and_report_run(server, e2e_cfg: Config, tmp_path: Path, capsys):
    from fraudrt.cli import main

    rc = main(["replay", "--dataset", "zenodo", "--day", DAY, "--limit", "150", "--speed", "max", "--mode", "batch",
               "--url", server.url, "--oracle"])
    out = capsys.readouterr().out
    assert rc == 0, out
    assert "finished: sent 150/150" in out and "{'200': 150}" in out
    run = server.app.state.ctx.runs.current
    assert (run.window_start, run.window_end) == (1769385600.0, 1769472000.0)  # --day, not the whole split
    rc = main(["replay", "--dataset", "zenodo_v7", "--day", DAY, "--limit", "150", "--speed", "max",
               "--url", server.url, "--run", "current"])
    out = capsys.readouterr().out
    assert rc == 0 and "cached 150" in out, out

    assert server.app.state.ctx.writer.flush(30.0)
    rc = main(["report-run", "--run-json", str(tmp_path / "missing.json"), "--db", str(e2e_cfg.paths.db), "--check-offline"])
    out = capsys.readouterr().out
    assert rc == 0, out
    assert "provenance unverified" in out and "OK" in out and "MISMATCH" not in out


def test_record_run_small_slice(e2e_cfg: Config, tmp_path: Path):
    from fraudrt.replay.record import record_run

    out, db = tmp_path / "run_zenodo_v7.json", tmp_path / "run_zenodo_v7.sqlite"
    rep = record_run(e2e_cfg, dataset="zenodo_v7", day=DAY, limit=400, oracle=True, out_path=out, db_path=db,
                     printer=lambda s: None)
    on_disk = json.loads(out.read_text())
    assert on_disk["run_id"] == rep["run_id"] and db.is_file()
    c = rep["counts"]
    assert c["sent"] == c["total"] == c["scored_tx_rows"] == 400 and c["writer_flushed"]
    assert rep["parity"]["bit_exact"] and rep["parity"]["n"] == 800  # single + batch pass
    assert rep["latency"]["server_http_ms"]["n_percentiles"] == rep["latency"]["server_http_ms"]["n"]
    assert rep["latency"]["service_time_ms"]["n"] == 400 and rep["latency"]["server_http_ms"]["n"] >= 400
    assert rep["batch_pass"]["sent"] == 400 and rep["batch_pass"]["scored_tx_rows"] == 400
    assert rep["oracle"]["resolved"] == sum(rep["alerts_by_kind"].values())
    assert rep["feedback"]["by_actor"] == ({"oracle": rep["oracle"]["resolved"]} if rep["oracle"]["resolved"] else {})
    assert rep["audit"]["true_missed_frauds"] == c["true_missed_frauds"]
    assert rep["logged_response_time_ms"]["label"].startswith("logged response_time_ms")
    assert sum(h["tx"] for h in rep["alerts_per_event_hour"]) == 400
