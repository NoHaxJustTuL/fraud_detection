"""Operations against a real uvicorn with the real DbWriter/Hub/Monitor: fail-closed 503 paths with the WRITER
banner, and ``fraudrt feedback export`` on the SQLite file the service wrote (while serving and after shutdown)."""

from __future__ import annotations

import csv
import json
import time

import httpx
import pytest
from fakes import SseRecorder

from fraudrt.cli import main
from fraudrt.serving.alerts import FEEDBACK_COLUMNS
from fraudrt.serving.server import run_server_in_thread

H = {"Content-Type": "application/json"}
DAY = "2026-01-26"
DAY_START, DAY_END = 1769385600.0, 1769472000.0


@pytest.fixture
def server(tmp_config):
    handle = run_server_in_thread(tmp_config, replay=None)
    yield handle
    handle.stop()


def alerting(offline, n: int) -> list[int]:
    hits = [i for i, d in enumerate(offline.decision) if d != "ALLOW"]
    assert len(hits) >= n
    return hits[:n]


@pytest.mark.anyio
async def test_writer_down_fails_closed_with_a_writer_banner(server, make_tx, offline):
    ctx = server.app.state.ctx
    async with SseRecorder(server.url) as sse, httpx.AsyncClient(base_url=server.url, timeout=10) as http:
        await sse.wait_for(lambda e: e.event == "snapshot")
        body = (await http.post("/v1/score", content=json.dumps(make_tx(offline.first("BLOCK"))), headers=H)).json()
        ctx.writer.close()  # the writer is gone (as if its thread died): everything that writes must refuse
        r = await http.post("/v1/score", content=json.dumps(make_tx(1)), headers=H)
        assert r.status_code == 503 and r.json() == {"detail": "db writer not accepting (fail closed)"}
        r = await http.post("/v1/score/batch", content=json.dumps({"items": [make_tx(2)]}), headers=H)
        assert r.status_code == 503
        r = await http.post(f"/v1/alerts/{body['alert']['alert_id']}/resolve",
                            content=json.dumps({"resolution": "CONFIRMED_FRAUD", "analyst": "ana"}), headers=H)
        assert r.status_code == 503 and "writer" in r.json()["detail"]
        ready = await http.get("/readyz")
        assert ready.status_code == 503 and ready.json()["writer_accepting"] is False
        banner = await sse.wait_for(lambda e: e.event == "banner" and e.data["code"] == "WRITER")
        assert banner.data["active"] is True and banner.data["level"] == "alarm"
        assert (await http.get("/healthz")).status_code == 200  # alive, just not ready
        # a 422 is still answered (and published) without touching the dead writer
        r = await http.post("/v1/score", content=json.dumps(make_tx(3, v1=float("nan"))), headers=H)
        assert r.status_code == 422
        await sse.wait_for(lambda e: e.event == "rejected")
        snap_banners = (await http.get("/v1/stats")).json()["banners"]
        assert [b["code"] for b in snap_banners] == ["WRITER"]


@pytest.mark.anyio
async def test_feedback_export_cli_on_the_service_db(server, make_tx, offline, tmp_config, tmp_path, capsys):
    ctx = server.app.state.ctx
    async with httpx.AsyncClient(base_url=server.url, timeout=10) as http:
        r = await http.post("/v1/runs", content=json.dumps({"kind": "replay", "dataset": "synthetic", "day": DAY,
                                                            "label": "feedback"}), headers=H)
        run_id = r.json()["run_id"]
        ids = []
        for i in alerting(offline, 3):
            ids.append((await http.post("/v1/score", content=json.dumps(make_tx(i)), headers=H)).json()["alert"]["alert_id"])
        for alert_id, resolution in zip(ids, ("CONFIRMED_FRAUD", "FALSE_POSITIVE")):
            r = await http.post(f"/v1/alerts/{alert_id}/resolve",
                                content=json.dumps({"resolution": resolution, "analyst": "ana"}), headers=H)
            assert r.status_code == 200
        rest = (await http.get("/v1/feedback/export", params={"run_id": run_id})).json()
        assert ctx.writer.flush(5.0)

        # while the service runs (WAL: the read-only export does not block the writer)
        out = tmp_path / "live.csv"
        assert main(["feedback", "export", "--db", str(tmp_config.paths.db), "--run-id", run_id, "--out", str(out)]) == 0
        live_rows = list(csv.DictReader(out.open()))
        assert [r["alert_id"] for r in live_rows] == ids[:2]

    server.stop()
    capsys.readouterr()
    assert main(["feedback", "export", "--db", str(tmp_config.paths.db), "--format", "json"]) == 0
    data = json.loads(capsys.readouterr().out)
    assert data["columns"] == list(FEEDBACK_COLUMNS) and data["n"] == 2
    rows = data["rows"]
    assert [r["label"] for r in rows] == [1, 0] and {r["label_source"] for r in rows} == {"ALERT_REVIEW"}
    assert {(r["run_id"], r["run_dataset"], r["window_start"], r["window_end"], r["actor"]) for r in rows} == {
        (run_id, "synthetic", DAY_START, DAY_END, "human")}
    assert all(r["sampling_weight"] is None and r["resolved_at"] <= time.time() for r in rows)
    assert rows == rest["rows"]  # the DB says what the API said
