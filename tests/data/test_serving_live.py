"""The realtime service end to end with the trained models over loopback (``pytest -m data``).

* Hot swap + drift demo: ``zenodo_v7-latest`` serving Zenodo test rows in a Zenodo run is calm; activating
  ``ulb-latest`` mid-stream publishes ``model`` + ``reset`` and raises ``MODEL_MISMATCH`` and, after >= 200
  transactions, ``DRIFT_ALARM`` (planning: score PSI of Zenodo through the ULB model ~0.64-0.88 after 100-500 tx).
* curl-equivalent checks of ``examples/``: ``v5_paysim_422.json`` -> 422, ``v5_paysim_ood.json`` -> 200 REVIEW
  with OOD flags, ``ulb_test_fraud.json`` -> BLOCK under ``ulb-latest``.
* Latency (PLAN "Targets, for single requests"), measured against ``fraudrt serve`` in its own process (one
  worker, as in production) with an async httpx client and an SSE listener: service p95 (target <= 2 ms),
  server HTTP p95 (<= 5 ms), loopback client p95 (<= 10 ms) and decision -> SSE receipt p95 on alert events
  (<= 50 ms). The machine is shared, so the assertions use looser bounds; the measured numbers are printed
  (``-s``) and attached to the test report (``record_property``).
"""

from __future__ import annotations

import asyncio
import json
import os
import re
import subprocess
import sys
import threading
import time
from pathlib import Path

import httpx
import numpy as np
import pandas as pd
import pytest
from fakes import SseRecorder, config_with
from helpers import PROJECT_ROOT, require_model, require_processed, tx_payload

from fraudrt.data.loaders import load_processed
from fraudrt.serving.server import run_server_in_thread

pytestmark = pytest.mark.data

H = {"Content-Type": "application/json"}
EXAMPLES = PROJECT_ROOT / "examples"
URL_LINE = re.compile(r"fraudrt dashboard: (http://127\.0\.0\.1:\d+)/dashboard/")
# Loose bounds for a shared, loaded machine (PLAN targets: 2 / 5 / 10 / 50 ms).
BOUNDS_MS = {"service_p95": 10.0, "http_p95": 20.0, "client_p95": 40.0, "sse_p95": 250.0}


def p95(values) -> float:
    return float(np.percentile(np.asarray(values, dtype=np.float64), 95))


@pytest.fixture(scope="module")
def zenodo_test(project_config) -> pd.DataFrame:
    require_processed(project_config, "zenodo_v7")
    return load_processed("zenodo_v7", project_config, split="test")


@pytest.fixture
def real_server(project_config, tmp_path):
    require_model(project_config, "zenodo_v7-latest")
    require_model(project_config, "ulb-latest")
    cfg = config_with(project_config, {"paths.db": tmp_path / "fraudrt.sqlite", "monitor.snapshot_s": 0.25})
    handle = run_server_in_thread(cfg, model_ref="zenodo_v7-latest", replay=None)
    yield handle
    handle.stop()


async def post(http: httpx.AsyncClient, path: str, body) -> httpx.Response:
    return await http.post(path, content=body if isinstance(body, (str, bytes)) else json.dumps(body), headers=H)


@pytest.mark.anyio
async def test_zenodo_to_ulb_hot_swap_raises_drift_alarm_and_mismatch(real_server, zenodo_test, record_property):
    h = real_server
    rows = [tx_payload(r) for _, r in zenodo_test.iloc[:1000].iterrows()]
    async with SseRecorder(h.url) as sse, httpx.AsyncClient(base_url=h.url, timeout=30) as http:
        snap = await sse.wait_for(lambda e: e.event == "snapshot")
        assert snap.data["model"]["dataset"] == "zenodo_v7"
        r = await post(http, "/v1/runs", {"kind": "replay", "dataset": "zenodo", "split": "test", "label": "swap demo"})
        assert r.status_code == 201 and r.json()["dataset"] == "zenodo_v7"
        for k in range(0, 600, 100):
            assert (await post(http, "/v1/score/batch", {"items": rows[k:k + 100]})).status_code == 200
        calm = await sse.wait_for(lambda e: e.event == "drift" and e.data["n"] == 600, timeout=3.0)
        assert calm.data["psi_state"] == "OK" and calm.data["score_psi"] < 0.10
        assert not any(e.data["active"] for e in sse.of("banner"))

        t_swap = time.time()
        r = await http.post("/v1/models/ulb-latest/activate")
        assert r.status_code == 200 and r.json()["dataset"] == "ulb"
        model = await sse.wait_for(lambda e: e.event == "model")
        assert model.data["dataset"] == "ulb" and model.data["prev_model_id"].startswith("zenodo_v7-lgbm-")
        await sse.wait_for(lambda e: e.event == "reset" and e.data["reason"] == "model_activate")
        await sse.wait_for(lambda e: e.event == "banner" and e.data["code"] == "MODEL_MISMATCH" and e.data["active"])
        for k in range(600, 900, 100):
            assert (await post(http, "/v1/score/batch", {"items": rows[k:k + 100]})).status_code == 200
        alarm = await sse.wait_for(lambda e: e.event == "banner" and e.data["code"] == "DRIFT_ALARM" and e.data["active"],
                                   timeout=5.0)
        drift = await sse.wait_for(lambda e: e.event == "drift" and e.data["psi_state"] == "ALARM")
    psi = drift.data["score_psi"]
    print(f"\nZenodo under zenodo_v7-latest: PSI {calm.data['score_psi']:.4f} (n=600); after activating ulb-latest: "
          f"PSI {psi:.3f} (n={drift.data['n']}), DRIFT_ALARM {alarm.t_recv - t_swap:.2f} s after the swap")
    record_property("psi_zenodo_model", calm.data["score_psi"])
    record_property("psi_ulb_model_on_zenodo", psi)
    assert 0.4 <= psi <= 1.5 and drift.data["n"] >= 200


@pytest.mark.anyio
async def test_examples_curl_equivalents(real_server):
    h = real_server
    async with httpx.AsyncClient(base_url=h.url, timeout=30) as http:
        r = await post(http, "/v1/score", (EXAMPLES / "v5_paysim_422.json").read_bytes())
        assert r.status_code == 422
        assert any(e["loc"][-1] == "event_time" for e in r.json()["detail"])
        assert all(set(e) == {"loc", "msg", "type"} for e in r.json()["detail"])

        r = await post(http, "/v1/score", (EXAMPLES / "v5_paysim_ood.json").read_bytes())
        assert r.status_code == 200
        body = r.json()
        assert body["decision"] == "REVIEW" and body["model_decision"] == "ALLOW"
        assert set(body["ood"]["flags"]) == {"RANGE", "ZERO_PADDED"} and "v2" in body["ood"]["features"]
        assert body["alert"]["kind"] == "OOD" and body["model_id"].startswith("zenodo_v7-lgbm-")

        assert (await http.post("/v1/models/ulb-latest/activate")).status_code == 200
        r = await post(http, "/v1/score", (EXAMPLES / "ulb_test_fraud.json").read_bytes())
        assert r.status_code == 200
        body = r.json()
        assert body["decision"] == "BLOCK" and body["alert"]["kind"] == "MODEL" and body["ood"]["flags"] == []
        assert body["model_id"].startswith("ulb-lgbm-") and len(body["reasons"]) == 3
        assert body["risk"] >= body["thresholds"]["t_block"]


# ------------------------------------------------------------------------------------- latency
def start_serve(model: str, db: Path) -> tuple[subprocess.Popen, list[str], str]:
    cmd = [sys.executable, "-m", "fraudrt.cli", "serve", "--port", "0", "--model", model, "--db", str(db)]
    proc = subprocess.Popen(cmd, cwd=PROJECT_ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                            env={**os.environ, "PYTHONUNBUFFERED": "1"})
    lines: list[str] = []
    url: list[str] = []
    found = threading.Event()

    def pump() -> None:
        for line in proc.stdout:  # type: ignore[union-attr]
            lines.append(line.rstrip("\n"))
            m = URL_LINE.search(line)
            if m and not url:
                url.append(m.group(1))
                found.set()

    threading.Thread(target=pump, daemon=True).start()
    if not found.wait(120.0):
        proc.kill()
        raise AssertionError("fraudrt serve did not start:\n" + "\n".join(lines))
    return proc, lines, url[0]


def latency_traffic(cfg, model: str, n_legit: int = 1500) -> list[dict]:
    """Test-split rows plus every labelled fraud of the dataset (so ~5% of requests alert), shuffled."""
    ds = "zenodo_v7" if model.startswith("zenodo") else "ulb"
    require_processed(cfg, ds)
    df = load_processed(ds, cfg)
    test = df[df.split == "test"].iloc[:n_legit]
    frauds = df[(df.label == 1) & ~df.transaction_id.isin(test.transaction_id)]
    rows = pd.concat([test, frauds]).sample(frac=1.0, random_state=0)
    return [tx_payload(r) for _, r in rows.iterrows()]


@pytest.mark.anyio
@pytest.mark.parametrize("model", ["zenodo_v7-latest", "ulb-latest"])
async def test_single_request_latency_targets(project_config, tmp_path, model, record_property):
    require_model(project_config, model)
    traffic = latency_traffic(project_config, model)
    proc, lines, url = start_serve(model, tmp_path / "latency.sqlite")
    try:
        async with SseRecorder(url) as sse, httpx.AsyncClient(base_url=url, timeout=30) as http:
            await sse.wait_for(lambda e: e.event == "snapshot", timeout=10)
            for body in traffic[:200]:  # warm-up (connection, caches, first pred_contrib), then a fresh run
                await post(http, "/v1/score", {**body, "transaction_id": "W" + body["transaction_id"]})
            r = await post(http, "/v1/runs", {"kind": "loadtest", "label": "latency"})
            run_id = r.json()["run_id"]
            await sse.wait_for(lambda e: e.event == "reset" and e.data["run"]["run_id"] == run_id)
            mark = len(sse.events)
            client_ms, service_ms, alert_ids = [], [], set()
            for body in traffic:
                payload = json.dumps(body)
                t0 = time.perf_counter()
                resp = await http.post("/v1/score", content=payload, headers=H)
                client_ms.append((time.perf_counter() - t0) * 1000.0)
                out = resp.json()
                service_ms.append(out["service_time_ms"])
                if out["alert"] is not None:
                    alert_ids.add(out["alert"]["alert_id"])
            await sse.wait_count(lambda e: e.event == "alert" and e.data["alert_id"] in alert_ids, len(alert_ids),
                                 timeout=10)
            sse_ms = [1000.0 * (e.t_recv - e.data["decided_at"]) for e in sse.events[mark:]
                      if e.event == "alert" and e.data["alert_id"] in alert_ids]
            batch_n, batches = 200, []
            for k in range(0, 1000, batch_n):  # amortized batch cost, reported only
                items = [{**b, "transaction_id": "B" + b["transaction_id"]} for b in traffic[k:k + batch_n]]
                batches.append((await post(http, "/v1/score/batch", {"items": items})).json()["service_time_ms"] / batch_n)
            mon = (await http.get("/v1/stats")).json()["monitor"]["latency"]
    finally:
        proc.terminate()
        proc.wait(10)
    numbers = {
        "n_requests": len(traffic),
        "n_alerts": len(alert_ids),
        "service_p50": float(np.median(service_ms)),
        "service_p95": p95(service_ms),
        "service_p95_monitor": mon["single"]["p95"],
        "http_p95": mon["http"]["p95"],
        "http_p50": mon["http"]["p50"],
        "client_p50": float(np.median(client_ms)),
        "client_p95": p95(client_ms),
        "sse_p50": float(np.median(sse_ms)),
        "sse_p95": p95(sse_ms),
        "batch_amortized_per_tx": float(np.median(batches)),
    }
    print(f"\n{model} single-request latency (ms): " + ", ".join(
        f"{k} {v:.3f}" if isinstance(v, float) else f"{k} {v}" for k, v in numbers.items()))
    for k, v in numbers.items():
        record_property(k, v)
    assert len(sse_ms) == len(alert_ids) >= 30 and mon["single"]["n"] == len(traffic)
    for key, bound in BOUNDS_MS.items():
        assert numbers[key] <= bound, f"{key} {numbers[key]:.2f} ms > {bound} ms (loose bound)"
