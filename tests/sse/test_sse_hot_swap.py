"""Hot swap + drift demo on synthetic models, over a real uvicorn with the real Monitor (short snapshot interval).

Model A (the session's synthetic model) sees traffic like its validation data: score PSI stays OK. Activating
model B, trained on shifted data and labelled with another dataset, publishes ``model`` and ``reset``
(``model_activate``), resets the monitor's drift window (the run's KPIs carry on), raises ``MODEL_MISMATCH`` (the
run carries ``synthetic`` traffic) and, once >= ``min_n_alarm`` transactions were scored under B, ``DRIFT_ALARM``.
Swapping back retires both banners.
"""

from __future__ import annotations

import json
import shutil
import sqlite3
import time
from pathlib import Path

import httpx
import pytest
from fakes import SseRecorder, config_with
from helpers import build_synthetic_artifact, make_synthetic_frame, tx_payload

from fraudrt.features import V_COLS

pytestmark = pytest.mark.anyio

H = {"Content-Type": "application/json"}
SHIFTED_ID = "shifted-lgbm-20260101T000000Z"


@pytest.fixture(scope="module")
def swap_models(tmp_path_factory, synthetic_artifact_path) -> dict:
    """Models dir with A (the synthetic model) and B (trained on shifted features, dataset 'shifted')."""
    d = tmp_path_factory.mktemp("swap_models")
    a = d / synthetic_artifact_path.name
    shutil.copytree(synthetic_artifact_path, a)
    frame = make_synthetic_frame(seed=3)
    for c in V_COLS[:14]:
        frame[c] = frame[c] + 1.5
    built = build_synthetic_artifact(tmp_path_factory.mktemp("shifted_build"), frame)
    b = d / SHIFTED_ID
    shutil.copytree(built, b)
    meta = json.loads((b / "metadata.json").read_text())
    meta.update(model_id=SHIFTED_ID, dataset="shifted")
    (b / "metadata.json").write_text(json.dumps(meta))
    return {"dir": d, "a": a.name, "b": SHIFTED_ID}


@pytest.fixture(scope="module")
def traffic() -> list[dict]:
    """1,500 fresh synthetic transactions (unique ids), distributed like model A's training data."""
    df = make_synthetic_frame(n=1500, seed=11)
    return [tx_payload(row, transaction_id=f"LIVE-{i:05d}") for i, (_, row) in enumerate(df.iterrows())]


async def send(http: httpx.AsyncClient, items: list[dict], size: int = 100) -> None:
    for k in range(0, len(items), size):
        r = await http.post("/v1/score/batch", content=json.dumps({"items": items[k:k + size]}), headers=H)
        assert r.status_code == 200 and {x["status"] for x in r.json()["results"]} == {200}


def banner(code: str, active: bool):
    return lambda e: e.event == "banner" and e.data["code"] == code and e.data["active"] is active


async def test_hot_swap_resets_the_monitor_and_raises_drift_alarm(live_server, tmp_config, swap_models, traffic):
    cfg = config_with(tmp_config, {"paths.models": swap_models["dir"], "monitor.snapshot_s": 0.2})
    h = live_server(cfg=cfg, model_ref=swap_models["a"])
    async with SseRecorder(h.url) as sse, httpx.AsyncClient(base_url=h.url, timeout=10) as http:
        await sse.wait_for(lambda e: e.event == "snapshot")
        r = await http.post("/v1/runs", content=json.dumps({"kind": "replay", "dataset": "synthetic", "split": "test",
                                                            "label": "drift demo"}), headers=H)
        assert r.status_code == 201
        run_id = r.json()["run_id"]
        await sse.wait_for(lambda e: e.event == "reset" and e.data["reason"] == "run_start")

        # model A on its own kind of traffic: no drift
        await send(http, traffic[:600])
        mark = len(sse.events)
        drift = await sse.wait_for(lambda e: e.event == "drift" and e.data["n"] == 600, start=mark, timeout=3.0)
        assert drift.data["psi_state"] == "OK" and drift.data["score_psi"] < 0.10
        assert not [e for e in sse.of("banner") if e.data["active"]]

        # hot swap to B
        t_swap = time.time()
        r = await http.post(f"/v1/models/{swap_models['b']}/activate")
        assert r.status_code == 200 and r.json()["changed"] is True
        model = await sse.wait_for(lambda e: e.event == "model")
        assert model.data == {"model_id": swap_models["b"], "dataset": "shifted", "prev_model_id": swap_models["a"],
                              "activated_at": model.data["activated_at"]}
        reset = await sse.wait_for(lambda e: e.event == "reset" and e.data["reason"] == "model_activate")
        assert reset.data["run"]["run_id"] == run_id
        mismatch = await sse.wait_for(banner("MODEL_MISMATCH", True))
        assert mismatch.data["level"] == "warn" and "shifted" in mismatch.data["message"]
        assert int(model.id.split(":")[1]) < int(reset.id.split(":")[1]) < int(mismatch.id.split(":")[1])
        stats = (await http.get("/v1/stats")).json()
        assert stats["drift"]["n"] == 0 and stats["drift"]["model_id"] == swap_models["b"]  # window reset
        assert stats["monitor"]["n_scored"] == 600 and stats["monitor"]["model_id"] == swap_models["b"]  # KPIs: per run

        # B on the same traffic: DRIFT_ALARM once >= min_n_alarm (200) transactions were scored under B
        await send(http, traffic[600:900])
        alarm = await sse.wait_for(banner("DRIFT_ALARM", True), timeout=5.0)
        t_alarm = alarm.t_recv - t_swap
        assert alarm.data["level"] == "alarm" and "PSI" in alarm.data["message"]
        drift = await sse.wait_for(lambda e: e.event == "drift" and e.data["psi_state"] == "ALARM")
        assert drift.data["n"] >= 200 and drift.data["model_id"] == swap_models["b"] and drift.data["score_psi"] >= 0.25
        assert t_alarm < 5.0, f"DRIFT_ALARM {t_alarm:.2f} s after the swap"
        assert drift.data["history"][0]["score_psi"] < 0.10  # the sparkline keeps model A's calm history

        # a dashboard that connects now sees both banners in its snapshot
        async with SseRecorder(h.url) as late:
            snap = await late.wait_for(lambda e: e.event == "snapshot")
            assert {b["code"] for b in snap.data["banners"]} >= {"DRIFT_ALARM", "MODEL_MISMATCH"}
            assert snap.data["model"]["model_id"] == swap_models["b"] and snap.data["drift"]["psi_state"] == "ALARM"

        # swapping back retires both banners
        mark = len(sse.events)
        assert (await http.post(f"/v1/models/{swap_models['a']}/activate")).json()["changed"] is True
        await sse.wait_for(banner("DRIFT_ALARM", False), start=mark)
        await sse.wait_for(banner("MODEL_MISMATCH", False), start=mark)
        assert (await http.get("/v1/stats")).json()["banners"] == []  # the monitor's ones too (ALERT_RATE)

    h.stop()  # drains the writer
    conn = sqlite3.connect(Path(cfg.paths.db))
    events = [r[0] for r in conn.execute("SELECT event FROM model_events ORDER BY id")]
    states = {r[0] for r in conn.execute("SELECT psi_state FROM monitor_snapshots WHERE model_id = ?", (swap_models["b"],))}
    conn.close()
    assert events == ["load", "activate", "activate"] and "ALARM" in states
