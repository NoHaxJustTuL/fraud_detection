"""The app with its real components (DbWriter, Hub, Monitor): rows land in SQLite as the contract says."""

from __future__ import annotations

import dataclasses
import json
import sqlite3

import pytest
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


@pytest.mark.parametrize("path", ["/v1/score", "/v1/score/batch"])
def test_unencodable_transaction_id_does_not_stop_the_service(tmp_config, make_tx, path):
    """A lone surrogate is valid JSON but no UTF-8: 422, and the writer thread survives recording it."""
    app = create_app(tmp_config, start_background=False, replay=None)
    writer = app.state.ctx.writer
    with TestClient(app) as c:
        good, bad = make_tx(0), make_tx(1, transaction_id="\ud800x")
        if path == "/v1/score":
            assert c.post(path, content=json.dumps(good), headers=H).status_code == 200
            assert c.post(path, content=json.dumps(bad), headers=H).status_code == 422
        else:
            out = c.post(path, content=json.dumps({"items": [good, bad]}), headers=H).json()
            assert [x["status"] for x in out["results"]] == [200, 422]
        assert writer.flush()
        assert c.get("/readyz").status_code == 200
        assert c.post("/v1/score", content=json.dumps(make_tx(2)), headers=H).status_code == 200
        assert writer.flush()
        assert writer.query("SELECT COUNT(*) AS n FROM scored_tx") == [{"n": 2}]
        assert writer.query("SELECT transaction_id FROM rejected_requests") == [{"transaction_id": "?x"}]
        assert writer.stats()["row_errors"] == 0


def _fill(writer, n: int) -> None:
    writer.submit_many("model_events", [{"at": 0.0, "event": "fill"}] * n)


def test_a_request_let_in_just_below_the_threshold_is_written_whole(tmp_config, make_tx, offline):
    """The 80% line is checked before a request, never in the middle of its ops."""
    app = create_app(tmp_config, start_background=False, replay=None)
    writer = app.state.ctx.writer
    limit = int(tmp_config.writer.queue_max * tmp_config.writer.fail_closed_frac)
    with TestClient(app) as c:
        assert writer.flush()
        lock = sqlite3.connect(tmp_config.paths.db, isolation_level=None)
        lock.execute("BEGIN IMMEDIATE")  # nothing is committed while the queue fills
        _fill(writer, limit - 1)
        out = c.post("/v1/score", content=json.dumps(make_tx(offline.first("BLOCK"))), headers=H).json()
        assert out["decision"] == "BLOCK" and not writer.accepting
        assert c.post("/v1/score", content=json.dumps(make_tx(1)), headers=H).status_code == 503
        lock.execute("ROLLBACK")
        assert writer.flush(30.0)
        lock.execute("BEGIN IMMEDIATE")
        _fill(writer, limit - 1)
        url = f"/v1/alerts/{out['alert']['alert_id']}/resolve"
        r = c.post(url, content=json.dumps({"resolution": "CONFIRMED_FRAUD", "analyst": "ana"}), headers=H)
        assert r.status_code == 200 and not writer.accepting
        lock.execute("ROLLBACK")
        lock.close()
        assert writer.flush(30.0)
        assert writer.query("SELECT state FROM alerts") == [{"state": "CONFIRMED_FRAUD"}]
        assert writer.query("SELECT (SELECT COUNT(*) FROM scored_tx) AS tx, (SELECT COUNT(*) FROM alert_events) AS ev, "
                            "(SELECT COUNT(*) FROM feedback) AS fb") == [{"tx": 1, "ev": 3, "fb": 1}]


def test_batch_that_cannot_fit_a_small_queue_is_refused_whole(tmp_config, make_tx):
    cfg = tmp_config.replace(writer=dataclasses.replace(tmp_config.writer, queue_max=100))
    app = create_app(cfg, start_background=False, replay=None)
    ctx = app.state.ctx
    with TestClient(app) as c:
        assert ctx.writer.flush()
        r = c.post("/v1/score/batch", content=json.dumps({"items": [make_tx(i) for i in range(34)]}), headers=H)
        assert r.status_code == 503 and "no room" in r.json()["detail"]  # up to 3 * 34 ops > 100
        assert len(ctx.idempotency) == 0 and ctx.monitor.stats()["n_scored"] == 0
        r = c.post("/v1/score/batch", content=json.dumps({"items": [make_tx(i) for i in range(33)]}), headers=H)
        assert r.status_code == 200
        assert ctx.writer.flush()
        assert ctx.writer.query("SELECT COUNT(*) AS n FROM scored_tx") == [{"n": 33}]
