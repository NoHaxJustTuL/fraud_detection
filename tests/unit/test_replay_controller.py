"""In-process ReplayController through the app's /v1/replay/* endpoints (synthetic model, no data needed)."""

from __future__ import annotations

import time
from typing import Callable

import pandas as pd
import pytest
from fakes import RecordingHub, RecordingMonitor, RecordingWriter
from fastapi.testclient import TestClient

from fraudrt.replay.engine import ReplayController
from fraudrt.replay.oracle import ORACLE_ACTOR
from fraudrt.serving.app import create_app

TERMINAL = {"CONFIRMED_FRAUD", "FALSE_POSITIVE"}


def wait_until(c: TestClient, pred: Callable[[dict], bool], timeout: float = 20.0) -> dict:
    """Poll GET /v1/replay/status until ``pred(status)``."""
    deadline = time.monotonic() + timeout
    while True:
        st = c.get("/v1/replay/status").json()
        if pred(st):
            return st
        assert time.monotonic() < deadline, f"timed out waiting; last status {st}"
        time.sleep(0.02)


@pytest.fixture
def replay_app(tmp_config, synthetic_frame: pd.DataFrame):
    writer, hub, monitor = RecordingWriter(), RecordingHub(), RecordingMonitor()
    app = create_app(tmp_config, writer=writer, hub=hub, monitor=monitor, start_background=False, replay=None)
    ctx = app.state.ctx

    def loader(dataset: str, split: str | None) -> pd.DataFrame:
        if dataset != "synthetic":
            raise ValueError(f"unknown dataset {dataset!r}")
        return synthetic_frame

    ctx.replay = ReplayController(ctx, loader=loader)
    return app, writer, hub


def test_replay_lifecycle_and_oracle(replay_app, synthetic_frame, tmp_config):
    app, writer, hub = replay_app
    ctx = app.state.ctx
    test = synthetic_frame[synthetic_frame.split == "test"]
    labels = dict(zip(test["transaction_id"], test["label"].astype(int)))
    delay = tmp_config.replay.oracle_delay_event_s
    with TestClient(app) as c:
        session = ctx.runs.current.run_id
        assert c.get("/v1/replay/status").json()["state"] == "idle"
        r = c.post("/v1/replay/start", json={"dataset": "synthetic", "speed": 1500, "oracle": True})
        assert r.status_code == 200, r.text
        st = r.json()
        run_id = st["run_id"]
        assert st["state"] == "running" and st["total"] == len(test) and st["oracle"] is True
        assert run_id != session and ctx.runs.current.run_id == run_id and ctx.runs.current.kind == "replay"
        # one replay at a time; no new run while it runs
        assert c.post("/v1/replay/start", json={"dataset": "synthetic"}).status_code == 409
        assert c.post("/v1/runs", json={"kind": "manual"}).status_code == 409

        wait_until(c, lambda s: s["sent"] >= 600)
        paused = c.post("/v1/replay/pause").json()
        assert paused["state"] == "paused"
        time.sleep(0.3)
        s1 = c.get("/v1/replay/status").json()
        time.sleep(0.4)
        s2 = c.get("/v1/replay/status").json()
        assert s1["sent"] == s2["sent"] < len(test) and s2["state"] == "paused"

        # the oracle resolves exactly the alerts whose event time is >= 30 event-minutes behind the replay
        ev = s2["event_time"]
        alerts = ctx.alerts.list_alerts(run_id=run_id, limit=5000)
        assert alerts, "the synthetic slice should raise alerts"
        resolved = [a for a in alerts if a["state"] in TERMINAL]
        assert resolved, "some alerts should be past the oracle delay"
        for a in alerts:
            if a["state"] in TERMINAL:
                assert a["event_time"] + delay <= ev
                assert a["actor"] == ORACLE_ACTOR and a["analyst"] == "oracle"
                assert a["resolution"] == ("CONFIRMED_FRAUD" if labels[a["transaction_id"]] else "FALSE_POSITIVE")
            else:
                assert a["event_time"] + delay > ev
        assert s2["oracle_resolved"] == len(resolved)

        sp = c.post("/v1/replay/speed", json={"speed": 3000}).json()
        assert sp["speed"] == 3000 and sp["state"] == "paused"
        assert c.post("/v1/replay/resume").json()["state"] == "running"
        wait_until(c, lambda s: s["sent"] > s2["sent"])
        c.post("/v1/replay/speed", json={"speed": 1e6})
        done = wait_until(c, lambda s: s["state"] == "finished")

        assert done["sent"] == done["total"] == len(test) and done["statuses"] == {"200": len(test)}
        assert done["lag_s"] == 0.0 and done["oracle_pending"] == 0
        # at the end the oracle drains: every alert of the run is resolved, as simulated feedback
        alerts = ctx.alerts.list_alerts(run_id=run_id, limit=5000)
        assert all(a["state"] in TERMINAL and a["actor"] == ORACLE_ACTOR for a in alerts)
        assert done["oracle_resolved"] == len(alerts) == done["alerts"]
        feedback = [r for r in writer.rows("feedback") if r["run_id"] == run_id]
        assert len(feedback) == len(alerts) and {r["actor"] for r in feedback} == {"oracle"}
        # the true missed-fraud count comes from the held-out labels of ALLOW traffic
        scored = [r for r in writer.rows("scored_tx") if r["run_id"] == run_id]
        assert len(scored) == len(test)
        missed = sum(1 for r in scored if r["decision"] == "ALLOW" and labels[r["transaction_id"]] == 1)
        assert done["true_missed_frauds"] == missed
        assert done["frauds_alerted"] + missed == done["frauds_sent"] == int(test["label"].sum())
        states = [p["state"] for p in hub.of("replay")]
        assert states[0] == "running" and "paused" in states and states[-1] == "finished"
        assert c.post("/v1/runs", json={"kind": "manual"}).status_code == 201  # no replay running any more


def test_replay_stop_slice_and_resend(replay_app, synthetic_frame):
    app, writer, hub = replay_app
    ctx = app.state.ctx
    with TestClient(app) as c:
        r = c.post("/v1/replay/start", json={"dataset": "synthetic", "speed": 60, "start": 100, "limit": 200})
        st = r.json()
        assert st["total"] == 200 and st["start"] == 100 and st["state"] == "running"
        wait_until(c, lambda s: s["sent"] >= 1)
        stopped = c.post("/v1/replay/stop").json()
        assert stopped["state"] == "stopped" and 0 < stopped["sent"] < 200
        run_id = stopped["run_id"]
        n_alerts = len(ctx.alerts.list_alerts(run_id=run_id, limit=5000))

        # fresh=false resends into the same run: answered from the idempotency cache, nothing new
        r = c.post("/v1/replay/start", json={"dataset": "synthetic", "speed": 1e6, "start": 100,
                                             "limit": stopped["sent"], "fresh": False})
        assert r.json()["run_id"] == run_id
        again = wait_until(c, lambda s: s["state"] == "finished")
        assert again["cached"] == again["sent"] == stopped["sent"] and again["alerts"] == 0
        assert len(ctx.alerts.list_alerts(run_id=run_id, limit=5000)) == n_alerts
        assert len([x for x in writer.rows("scored_tx") if x["run_id"] == run_id]) == stopped["sent"]

        # a run declared for other traffic is not continued: badge and feedback windows would be wrong
        other = c.post("/v1/runs", json={"kind": "manual", "dataset": "ulb", "split": "test"}).json()["run_id"]
        r = c.post("/v1/replay/start", json={"dataset": "synthetic", "limit": 10, "fresh": False})
        assert r.status_code == 409 and other in r.json()["detail"] and ctx.runs.current.run_id == other
        assert c.get("/v1/replay/status").json()["run_id"] == run_id  # nothing started

        # bad selections are 422, an unknown dataset too
        assert c.post("/v1/replay/start", json={"dataset": "synthetic", "start": 10_000}).status_code == 422
        assert c.post("/v1/replay/start", json={"dataset": "synthetic", "day": "2020-01-01"}).status_code == 422
        assert c.post("/v1/replay/start", json={"dataset": "nope"}).status_code == 422
        assert c.get("/v1/replay/status").json()["state"] == "finished"
