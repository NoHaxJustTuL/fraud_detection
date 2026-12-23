"""Operations endpoints, SSE stream wiring, replay delegation, middleware and lifespan."""

from __future__ import annotations

import importlib.util
import json

import pytest
from fakes import FakeReplay, RecordingHub, RecordingMonitor, RecordingWriter
from fastapi.testclient import TestClient

from fraudrt.serving.app import STATIC_DIR

SNAPSHOT_KEYS = {"boot_id", "run", "model", "alerts", "stats", "drift", "banners", "replay", "server_time"}


def parse_sse(text: str) -> list[dict]:
    """Minimal SSE parser: [{"event", "id", "data"}] (data JSON-decoded)."""
    events = []
    for block in text.strip().split("\n\n"):
        fields: dict = {}
        for line in block.splitlines():
            if line.startswith(":"):
                continue
            key, _, value = line.partition(": ")
            fields[key] = value
        if "data" in fields:
            fields["data"] = json.loads(fields["data"])
            events.append(fields)
    return events


def test_healthz_and_readyz(client, writer, ctx):
    assert client.get("/healthz").json() == {"status": "ok", "boot_id": ctx.boot_id}
    ready = client.get("/readyz")
    assert ready.status_code == 200 and ready.json()["ready"] is True
    writer.accepting = False
    r = client.get("/readyz")
    assert r.status_code == 503 and r.json()["detail"] == "db writer not accepting"


def test_stats(client, post, make_tx):
    post("/v1/score", make_tx(0))
    stats = client.get("/v1/stats").json()
    assert {"boot_id", "run", "model", "monitor", "drift", "scoring", "alerts", "writer", "hub", "banners", "replay"} <= set(stats)
    assert stats["scoring"]["scored"] == 1 and stats["replay"] is None


def test_dashboard_mount_never_crashes(client):
    r = client.get("/dashboard/")
    expected = 200 if (STATIC_DIR / "index.html").is_file() else 404
    assert r.status_code == expected
    root = client.get("/", follow_redirects=False)
    assert root.status_code in (302, 307) and root.headers["location"] == "/dashboard/"


def test_stream_sends_snapshot_first(client, post, make_tx, offline, hub, ctx):
    post("/v1/score", make_tx(offline.first("BLOCK")))
    r = client.get("/v1/stream")
    assert r.status_code == 200 and r.headers["content-type"].startswith("text/event-stream")
    events = parse_sse(r.text)
    assert events[0]["event"] == "snapshot"
    snap = events[0]["data"]
    assert set(snap) == SNAPSHOT_KEYS
    assert snap["run"]["run_id"] == ctx.runs.current.run_id and snap["model"]["model_id"] == ctx.registry.active.model_id
    assert [a["kind"] for a in snap["alerts"]] == ["MODEL"]
    assert hub.subscribe_calls == [None] and hub.subscriptions == []  # closed on completion


def test_stream_resume_passes_last_event_id(client, post, make_tx, offline, hub):
    first_id = hub.publish("banner", {"code": "X", "level": "info", "message": "m", "active": True, "at": 0.0})
    post("/v1/score", make_tx(offline.first("BLOCK")))
    r = client.get("/v1/stream", headers={"Last-Event-ID": first_id})
    events = parse_sse(r.text)
    assert hub.subscribe_calls == [first_id]
    assert [e["event"] for e in events] == ["alert"]
    assert events[0]["id"].startswith(hub.boot_id + ":")


def test_http_timing_middleware(client, post, make_tx, monitor):
    post("/v1/score", make_tx(0))
    client.get("/healthz")
    client.get("/v1/stream")
    paths = [p for p, _ in monitor.http]
    assert paths == ["/v1/score", "/healthz"]
    assert all(ms > 0 for _, ms in monitor.http)


@pytest.mark.parametrize(
    "method, path, body",
    [
        ("post", "/v1/replay/start", {"dataset": "zenodo"}),
        ("post", "/v1/replay/pause", None),
        ("post", "/v1/replay/resume", None),
        ("post", "/v1/replay/stop", None),
        ("post", "/v1/replay/speed", {"speed": 60}),
        ("get", "/v1/replay/status", None),
    ],
)
def test_replay_endpoints_503_without_controller(client, method, path, body):
    kwargs = {"content": json.dumps(body), "headers": {"Content-Type": "application/json"}} if body is not None else {}
    r = getattr(client, method)(path, **kwargs)
    assert r.status_code == 503 and r.json() == {"detail": "replay unavailable"}


def test_replay_endpoints_delegate(make_app):
    replay = FakeReplay()
    app = make_app(replay=replay)
    h = {"Content-Type": "application/json"}
    with TestClient(app) as c:
        r = c.post("/v1/replay/start", content=json.dumps({"dataset": "zenodo", "speed": 3600, "oracle": True}), headers=h)
        assert r.status_code == 200 and r.json()["state"] == "running"
        assert replay.calls[0] == ("start", {"dataset": "zenodo", "split": "test", "day": None, "speed": 3600.0,
                                             "oracle": True, "fresh": True, "start": None, "limit": None})
        assert c.post("/v1/replay/start", content=json.dumps({"dataset": "ulb"}), headers=h).status_code == 409
        assert c.post("/v1/replay/pause").json()["state"] == "paused"
        assert c.post("/v1/replay/resume").json()["state"] == "running"
        assert c.post("/v1/replay/speed", content=json.dumps({"speed": 120}), headers=h).status_code == 200
        assert c.post("/v1/replay/speed", content=json.dumps({"speed": 0}), headers=h).status_code == 422
        assert c.get("/v1/replay/status").json()["state"] == "running"
        assert c.post("/v1/replay/start", content=json.dumps({"dataset": "ulb", "day": "Jan 26"}), headers=h).status_code == 422
    # shutdown stops a running replay
    assert replay.calls[-1][0] == "stop" and replay.state == "stopped"


def test_lifespan_startup_and_shutdown(tmp_config, make_app):
    writer, hub, monitor = RecordingWriter(), RecordingHub(), RecordingMonitor()
    app = make_app(writer=writer, hub=hub, monitor=monitor, start_background=True)
    with TestClient(app) as c:
        assert c.get("/healthz").status_code == 200
        run_id = app.state.ctx.runs.current.run_id
        assert writer.started and monitor.ran
    assert writer.closed and hub.closed_all == 1
    assert app.state.ctx.runs.current is None
    closing = [r for r in writer.rows("runs", op="update") if r["run_id"] == run_id]
    assert closing and closing[0]["closed_at"] is not None


def test_replay_auto_uses_the_engine_when_present(make_app):
    app = make_app(replay="auto")
    has_engine = importlib.util.find_spec("fraudrt.replay.engine") is not None
    assert (app.state.ctx.replay is not None) == has_engine
