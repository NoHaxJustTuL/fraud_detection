"""``GET /v1/stream`` over HTTP against a real uvicorn (port 0) with the real DbWriter, Hub and Monitor.

Covers the M6 SSE checks end to end: snapshot first; an ``alert`` event (with ``decided_at``) after scoring a
fraud-like row; Last-Event-ID resume (same boot, still in the ring) gets only the missed reliable events and no
snapshot, while a foreign, old or garbage id gets a snapshot; a client-queue overflow resyncs with a fresh
snapshot; numpy / NaN payloads arrive as valid JSON (null); closing a client unsubscribes it; ``stats`` arrives
at ~1 Hz and ``drift`` every ``snapshot_s``.
"""

from __future__ import annotations

import asyncio
import json
import statistics
import time

import httpx
import numpy as np
import pytest
from fakes import SseRecorder

from fraudrt.serving.alerts import ALERT_KEYS
from fraudrt.serving.runs import RUN_KEYS

pytestmark = pytest.mark.anyio

H = {"Content-Type": "application/json"}
SNAPSHOT_KEYS = {"boot_id", "run", "model", "alerts", "stats", "drift", "banners", "replay", "server_time"}
TX_KEYS = {"transaction_id", "run_id", "event_time", "amount", "risk", "decision", "model_decision", "ood_flags",
           "audit", "alert_id", "decided_at", "service_time_ms"}
MODEL_SUMMARY_KEYS = {"model_id", "dataset", "num_trees", "t_block", "t_review", "expected_alerts_per_1000", "created_at"}


async def score(http: httpx.AsyncClient, body: dict) -> dict:
    r = await http.post("/v1/score", content=json.dumps(body), headers=H)
    assert r.status_code == 200, r.text
    return r.json()


async def hub_clients(http: httpx.AsyncClient) -> int:
    return (await http.get("/v1/stats")).json()["hub"]["clients"]


async def wait_clients(http: httpx.AsyncClient, n: int, timeout: float = 3.0) -> None:
    deadline = time.monotonic() + timeout
    while (got := await hub_clients(http)) != n:
        assert time.monotonic() < deadline, f"hub has {got} clients, expected {n}"
        await asyncio.sleep(0.02)


async def test_snapshot_first_then_alert_with_decided_at(live_server, make_tx, alerting_rows):
    h = live_server()
    ctx = h.app.state.ctx
    async with SseRecorder(h.url) as sse, httpx.AsyncClient(base_url=h.url, timeout=10) as http:
        assert sse.status_code == 200 and sse.content_type.startswith("text/event-stream")
        snap = await sse.wait_for(lambda e: True)
        assert snap.event == "snapshot" and snap.id.startswith(f"{ctx.boot_id}:")
        assert set(snap.data) == SNAPSHOT_KEYS
        assert snap.data["boot_id"] == ctx.boot_id and set(snap.data["run"]) == set(RUN_KEYS)
        assert snap.data["run"]["kind"] == "session" and set(snap.data["model"]) == MODEL_SUMMARY_KEYS
        assert snap.data["alerts"] == [] and snap.data["banners"] == [] and snap.data["replay"] is None
        assert {"open_alerts", "open_by_queue", "latency", "n_scored"} <= set(snap.data["stats"])
        assert snap.data["drift"]["psi_state"] == "INSUFFICIENT"

        body = await score(http, make_tx(alerting_rows[0]))
        assert body["alert"] is not None
        alert = await sse.wait_for(lambda e: e.event == "alert")
        assert set(alert.data) == set(ALERT_KEYS)
        assert alert.data["alert_id"] == body["alert"]["alert_id"] and alert.data["state"] == "NEW"
        assert alert.data["decided_at"] == body["decided_at"] and alert.data["risk"] == body["risk"]
        assert alert.data["run_id"] == snap.data["run"]["run_id"] and alert.data["reasons"] == body["reasons"]
        boot, seq = alert.id.split(":")
        assert boot == ctx.boot_id and int(seq) > int(snap.id.split(":")[1])
        assert 0.0 <= alert.t_recv - alert.data["decided_at"] < 2.0  # decision -> dashboard (same clock)
        tx = await sse.wait_for(lambda e: e.event == "tx")
        assert set(tx.data) == TX_KEYS and tx.data["alert_id"] == body["alert"]["alert_id"] and tx.id is None

        # an analyst action reaches the stream as alert_update
        r = await http.post(f"/v1/alerts/{body['alert']['alert_id']}/resolve",
                            content=json.dumps({"resolution": "FALSE_POSITIVE", "analyst": "ana"}), headers=H)
        assert r.status_code == 200
        upd = await sse.wait_for(lambda e: e.event == "alert_update")
        assert upd.data["state"] == "FALSE_POSITIVE" and upd.data["decided_at"] == body["decided_at"]


async def test_last_event_id_resume_gets_only_the_missed_reliable_events(live_server, make_tx, alerting_rows):
    h = live_server()
    async with httpx.AsyncClient(base_url=h.url, timeout=10) as http:
        async with SseRecorder(h.url) as first:
            snap = await first.wait_for(lambda e: e.event == "snapshot")
        await wait_clients(http, 0)
        missed = [(await score(http, make_tx(i)))["alert"]["alert_id"] for i in alerting_rows[:3]]

        async with SseRecorder(h.url, last_event_id=snap.id) as again:
            events = await again.wait_count(lambda e: e.event == "alert", 3)
            assert again.of("snapshot") == []
            reliable = again.reliable()
            assert [e.event for e in reliable] == ["alert"] * 3
            assert [e.data["alert_id"] for e in events] == missed
            seq0 = int(snap.id.split(":")[1])
            assert [int(e.id.split(":")[1]) for e in reliable] == [seq0 + 1, seq0 + 2, seq0 + 3]
            # the resumed stream is live too
            live = (await score(http, make_tx(alerting_rows[3])))["alert"]["alert_id"]
            nxt = (await again.wait_count(lambda e: e.event == "alert", 4))[-1]
            assert nxt.data["alert_id"] == live and again.of("snapshot") == []


@pytest.mark.parametrize("kind", ["foreign", "old", "garbage", "future"])
async def test_unresumable_ids_get_a_snapshot_first(live_server, make_tx, alerting_rows, kind):
    h = live_server(overrides={"sse.ring": 4})
    boot = h.app.state.ctx.boot_id
    async with httpx.AsyncClient(base_url=h.url, timeout=10) as http:
        ids = [(await score(http, make_tx(i)))["alert"]["alert_id"] for i in alerting_rows[:6]]
        last_id = {"foreign": "0badb00t:2", "old": f"{boot}:1", "garbage": "not-an-id", "future": f"{boot}:9999"}[kind]
        async with SseRecorder(h.url, last_event_id=last_id) as sse:
            first = await sse.wait_for(lambda e: True)
            assert first.event == "snapshot"
            assert {a["alert_id"] for a in first.data["alerts"]} == set(ids)  # the snapshot covers what was missed


async def test_resume_at_the_latest_id_gets_nothing_but_live_events(live_server, make_tx, alerting_rows):
    h = live_server(overrides={"monitor.snapshot_s": 60.0})
    async with httpx.AsyncClient(base_url=h.url, timeout=10) as http:
        await score(http, make_tx(alerting_rows[0]))
        async with SseRecorder(h.url) as first:
            last = (await first.wait_for(lambda e: e.event == "snapshot")).id
        async with SseRecorder(h.url, last_event_id=last) as sse:
            await sse.wait_for(lambda e: e.event == "stats", timeout=3.0)  # lossy 1 Hz ticker keeps flowing
            assert sse.reliable() == []


async def test_client_queue_overflow_resyncs_with_a_fresh_snapshot(live_server, make_tx, alerting_rows):
    h = live_server(overrides={"sse.client_queue": 4})
    async with SseRecorder(h.url) as sse, httpx.AsyncClient(base_url=h.url, timeout=10) as http:
        await sse.wait_for(lambda e: e.event == "snapshot")
        # one batch publishes its alert events in one synchronous step: more than the client queue holds
        items = [make_tx(i) for i in alerting_rows[:10]]
        r = await http.post("/v1/score/batch", content=json.dumps({"items": items}), headers=H)
        assert r.status_code == 200
        alert_ids = {x["body"]["alert"]["alert_id"] for x in r.json()["results"]}
        assert len(alert_ids) == 10
        resync = await sse.wait_for(lambda e: e.event == "snapshot", start=1)
        assert alert_ids <= {a["alert_id"] for a in resync.data["alerts"]}
        assert len(sse.of("alert")) < 10  # the overflowed alerts came inside the snapshot instead
        stats = (await http.get("/v1/stats")).json()["hub"]
        assert stats["resyncs"] >= 1 and stats["clients"] == 1
        # after the resync the client is live again
        body = await score(http, make_tx(alerting_rows[10]))
        ev = await sse.wait_for(lambda e: e.event == "alert" and e.data["alert_id"] == body["alert"]["alert_id"])
        assert ev.data["decided_at"] == body["decided_at"]


async def test_numpy_and_nan_payloads_arrive_as_valid_json(live_server):
    h = live_server(overrides={"monitor.snapshot_s": 0.3})
    ctx = h.app.state.ctx
    payload = {"code": "TEST", "level": np.str_("info"), "message": "numpy", "active": np.bool_(True),
               "at": np.float64("nan"), "n": np.int64(3), "x": np.float32(0.5), "arr": np.array([1.0, np.inf]),
               "nested": {"neg_inf": float("-inf"), "ok": [np.int32(1), None]}}
    async with SseRecorder(h.url) as sse:
        snap = await sse.wait_for(lambda e: e.event == "snapshot")
        assert snap.data["stats"]["latency"]["single"]["p95"] is None  # nothing scored yet: null, not NaN
        ctx.loop.call_soon_threadsafe(ctx.hub.publish, "banner", {"code": "BAD", "obj": object()})  # TypeError
        ctx.loop.call_soon_threadsafe(ctx.hub.publish, "banner", payload)
        ev = await sse.wait_for(lambda e: e.event == "banner")
        assert ev.data == {"code": "TEST", "level": "info", "message": "numpy", "active": True, "at": None, "n": 3,
                           "x": 0.5, "arr": [1.0, None], "nested": {"neg_inf": None, "ok": [1, None]}}
        drift = await sse.wait_for(lambda e: e.event == "drift")  # score_psi is None before any traffic
        assert drift.data["score_psi"] is None and drift.data["psi_state"] == "INSUFFICIENT"
        assert not sse.ended.is_set()  # the unserializable payload was refused at publish, the stream lives on


async def test_closing_a_client_unsubscribes_it(live_server):
    h = live_server()
    async with httpx.AsyncClient(base_url=h.url, timeout=10) as http:
        assert await hub_clients(http) == 0
        async with SseRecorder(h.url) as a:
            await a.wait_for(lambda e: e.event == "snapshot")
            async with SseRecorder(h.url) as b:
                await b.wait_for(lambda e: e.event == "snapshot")
                await wait_clients(http, 2)
            await wait_clients(http, 1)
        await wait_clients(http, 0)


async def test_stats_at_one_hertz_and_drift_every_snapshot_s(live_server, make_tx):
    h = live_server(overrides={"monitor.snapshot_s": 0.5})
    async with SseRecorder(h.url) as sse, httpx.AsyncClient(base_url=h.url, timeout=10) as http:
        await sse.wait_for(lambda e: e.event == "snapshot")
        await score(http, make_tx(0))
        stats = await sse.wait_count(lambda e: e.event == "stats", 4, timeout=6.0)
        gaps = [b.t_recv - a.t_recv for a, b in zip(stats, stats[1:])]
        assert 0.7 <= statistics.median(gaps) <= 1.4, gaps
        assert stats[-1].data["n_scored"] == 1 and stats[-1].data["open_by_queue"].keys() == {"open", "audit"}
        assert stats[-1].id is None
        drift = sse.of("drift")
        span = stats[-1].t_recv - stats[0].t_recv
        assert len(drift) >= int(span / 0.5) - 1 and drift[-1].id is None
