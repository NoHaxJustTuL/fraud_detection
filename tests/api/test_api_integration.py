"""The app with its real components (DbWriter, Hub, Monitor): rows land in SQLite as the contract says."""

from __future__ import annotations

import json
import sqlite3

from fastapi.testclient import TestClient

from fraudrt.serving.app import create_app

H = {"Content-Type": "application/json"}


def test_real_components_persist_every_row(tmp_config, make_tx, offline):
    app = create_app(tmp_config, start_background=True, replay=None)
    ctx = app.state.ctx
    with TestClient(app) as c:
        session = ctx.runs.current.run_id
        block = offline.first("BLOCK")
        out = c.post("/v1/score", content=json.dumps(make_tx(block)), headers=H).json()
        c.post("/v1/score", content=json.dumps(make_tx(block)), headers=H)  # cached repeat: no second row
        batch = c.post("/v1/score/batch", content=json.dumps({"items": [make_tx(i) for i in range(50)]}), headers=H).json()
        c.post("/v1/score", content=json.dumps(make_tx(1, v1=float("nan"))), headers=H)
        alert_id = out["alert"]["alert_id"]
        r = c.post(f"/v1/alerts/{alert_id}/resolve", content=json.dumps({"resolution": "CONFIRMED_FRAUD", "analyst": "ana"}), headers=H)
        assert r.status_code == 200
        stats = c.get("/v1/stats").json()
        assert stats["monitor"]["n_scored"] == 1 + sum(x["status"] == 200 and not x["body"]["cached"] for x in batch["results"])
        assert stats["monitor"]["open_alerts"] == stats["alerts"]["by_state"]["NEW"]
        assert c.get("/readyz").status_code == 200
        assert ctx.writer.flush(timeout=5.0)
        n_scored = len({make_tx(block)["transaction_id"]} | {make_tx(i)["transaction_id"] for i in range(50)})
    conn = sqlite3.connect(tmp_config.paths.db)
    conn.row_factory = sqlite3.Row
    q = lambda sql, *a: [dict(r) for r in conn.execute(sql, a)]  # noqa: E731
    assert q("SELECT COUNT(*) AS n FROM scored_tx WHERE run_id = ?", session)[0]["n"] == n_scored
    row = q("SELECT * FROM scored_tx WHERE transaction_id = ?", out["transaction_id"])[0]
    assert row["risk"] == out["risk"] and row["raw_score"] == out["raw_score"] and row["alert_id"] == alert_id
    [alert] = q("SELECT * FROM alerts WHERE alert_id = ?", alert_id)
    assert alert["state"] == "CONFIRMED_FRAUD" and alert["analyst"] == "ana" and json.loads(alert["reasons"]) == out["reasons"]
    events = q("SELECT from_state, to_state FROM alert_events WHERE alert_id = ? ORDER BY id", alert_id)
    assert [(e["from_state"], e["to_state"]) for e in events] == [(None, "NEW"), ("NEW", "ACKNOWLEDGED"), ("ACKNOWLEDGED", "CONFIRMED_FRAUD")]
    [fb] = q("SELECT * FROM feedback")
    assert fb["alert_id"] == alert_id and fb["label"] == 1 and fb["label_source"] == "ALERT_REVIEW" and fb["actor"] == "human"
    [run] = q("SELECT * FROM runs WHERE run_id = ?", session)
    assert run["kind"] == "session" and run["closed_at"] is not None
    assert len(q("SELECT * FROM rejected_requests")) == 1
    assert [e["event"] for e in q("SELECT event FROM model_events")] == ["load"]
    conn.close()
