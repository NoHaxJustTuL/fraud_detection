"""SSE Hub: snapshot first, reliable ids + Last-Event-ID resume, bounded queues, throttling, JSON safety, cleanup."""

from __future__ import annotations

import gc
import json

import anyio
import numpy as np
import pytest
from fastapi import FastAPI, Header
from fastapi.sse import EventSourceResponse, ServerSentEvent
from fastapi.testclient import TestClient

from fraudrt.config import SseConfig
from fraudrt.serving.hub import LOSSY_EVENTS, RELIABLE_EVENTS, Hub, Subscription


class FakeClock:
    def __init__(self, t: float = 100.0) -> None:
        self.t = t

    def __call__(self) -> float:
        return self.t


def make_hub(**cfg) -> Hub:
    hub = Hub(SseConfig(**cfg), boot_id="b00t")
    hub.set_snapshot_provider(lambda: {"run": {"run_id": "run-1"}, "alerts": [], "n_published": hub.stats()["published"]})
    return hub


def strict_loads(raw: str):
    def bad(c):
        raise ValueError(f"non-standard JSON constant {c}")

    return json.loads(raw, parse_constant=bad)


async def nxt(sub: Subscription, timeout: float = 1.0) -> ServerSentEvent:
    with anyio.fail_after(timeout):
        return await sub.__anext__()


async def nothing_pending(sub: Subscription, wait: float = 0.05) -> bool:
    with anyio.move_on_after(wait) as scope:
        ev = await sub.__anext__()
        pytest.fail(f"unexpected event {ev.event} {ev.raw_data}")
    return scope.cancelled_caught


pytestmark = pytest.mark.anyio


def test_event_sets_match_the_contract():
    assert RELIABLE_EVENTS == {"snapshot", "alert", "alert_update", "model", "replay", "banner", "reset"}
    assert LOSSY_EVENTS == {"tx", "stats", "drift", "rejected"}


async def test_snapshot_first_then_alert_event():
    hub = make_hub()
    sub = hub.subscribe()
    snap = await nxt(sub)
    assert (snap.event, snap.id) == ("snapshot", "b00t:0")
    data = strict_loads(snap.raw_data)
    assert data["boot_id"] == "b00t" and data["run"] == {"run_id": "run-1"} and isinstance(data["server_time"], float)
    alert = {"alert_id": "A1", "kind": "MODEL", "state": "NEW", "risk": 0.97, "decided_at": 1.7e9}
    eid = hub.publish("alert", alert)
    assert eid == "b00t:1"
    ev = await nxt(sub)
    assert (ev.event, ev.id) == ("alert", "b00t:1")
    assert strict_loads(ev.raw_data) == alert
    assert ev.raw_data == '{"alert_id":"A1","kind":"MODEL","state":"NEW","risk":0.97,"decided_at":1700000000.0}'
    assert await nothing_pending(sub)
    sub.close()


async def test_events_before_the_first_read_are_covered_by_the_snapshot():
    hub = make_hub()
    sub = hub.subscribe()
    hub.publish("alert", {"alert_id": "A1"})
    hub.publish("stats", {"n_scored": 1})
    snap = await nxt(sub)
    assert snap.event == "snapshot" and snap.id == "b00t:1"  # taken at read time, covers seq 1
    assert strict_loads(snap.raw_data)["n_published"] == 2
    assert await nothing_pending(sub)  # no duplicate of A1
    sub.close()


async def test_last_event_id_resume_gets_only_missed_reliable_events():
    hub = make_hub()
    sub = hub.subscribe()
    await nxt(sub)
    first = hub.publish("alert", {"alert_id": "A1"})
    assert (await nxt(sub)).id == first
    sub.close()  # client disconnects
    hub.publish("alert", {"alert_id": "A2"})
    hub.publish("stats", {"n_scored": 5})  # lossy: not replayed
    hub.publish("alert_update", {"alert_id": "A1", "state": "ACKNOWLEDGED"})

    again = hub.subscribe(first)
    assert again.resumed
    ev1, ev2 = await nxt(again), await nxt(again)
    assert [(e.event, e.id) for e in (ev1, ev2)] == [("alert", "b00t:2"), ("alert_update", "b00t:3")]
    assert strict_loads(ev1.raw_data) == {"alert_id": "A2"}
    assert await nothing_pending(again)
    hub.publish("banner", {"code": "DRIFT_ALARM", "active": True})
    assert (await nxt(again)).id == "b00t:4"
    again.close()

    caught_up = hub.subscribe("b00t:4")  # nothing missed: no snapshot, nothing queued
    assert caught_up.resumed and await nothing_pending(caught_up)
    caught_up.close()


async def test_resume_from_a_snapshot_id():
    hub = make_hub()
    hub.publish("alert", {"alert_id": "A1"})
    sub = hub.subscribe()
    snap = await nxt(sub)
    assert snap.id == "b00t:1"
    sub.close()
    hub.publish("alert", {"alert_id": "A2"})
    again = hub.subscribe(snap.id)
    ev = await nxt(again)
    assert (ev.event, ev.id) == ("alert", "b00t:2")
    again.close()


@pytest.mark.parametrize("last_id", ["b00t:1", "other:5", "garbage", "b00t:x", "b00t:99", "", None])
async def test_unknown_old_or_foreign_ids_get_a_snapshot(last_id):
    hub = make_hub(ring=3)
    for i in range(5):
        hub.publish("alert", {"alert_id": f"A{i + 1}"})  # ring keeps seq 3..5
    sub = hub.subscribe(last_id)
    assert not sub.resumed
    snap = await nxt(sub)
    assert (snap.event, snap.id) == ("snapshot", "b00t:5")
    assert await nothing_pending(sub)
    sub.close()


async def test_resume_at_the_ring_edge():
    hub = make_hub(ring=3)
    for i in range(5):
        hub.publish("alert", {"alert_id": f"A{i + 1}"})
    sub = hub.subscribe("b00t:2")  # seq 3..5 all still in the ring
    assert sub.resumed
    assert [(await nxt(sub)).id for _ in range(3)] == ["b00t:3", "b00t:4", "b00t:5"]
    sub.close()


async def test_resume_backlog_larger_than_the_client_queue_gets_a_snapshot():
    hub = make_hub(ring=100, client_queue=3)
    for i in range(5):
        hub.publish("alert", {"alert_id": f"A{i + 1}"})
    sub = hub.subscribe("b00t:1")  # 4 missed > 3
    assert (await nxt(sub)).event == "snapshot"
    sub.close()


async def test_reliable_overflow_resyncs_with_a_fresh_snapshot():
    hub = make_hub(client_queue=3)
    sub = hub.subscribe()
    await nxt(sub)
    for i in range(4):  # the 4th reliable event does not fit
        hub.publish("alert", {"alert_id": f"A{i + 1}"})
    assert hub.stats()["resyncs"] == 1 and sub.resyncs == 1
    snap = await nxt(sub)
    assert (snap.event, snap.id) == ("snapshot", "b00t:4")
    assert await nothing_pending(sub)
    hub.publish("alert", {"alert_id": "A5"})
    assert (await nxt(sub)).id == "b00t:5"
    sub.close()


async def test_lossy_events_are_dropped_on_overflow():
    hub = make_hub(client_queue=3)
    sub = hub.subscribe()
    await nxt(sub)
    for i in range(5):
        assert hub.publish("stats", {"i": i}) is None
    assert hub.stats()["dropped_lossy"] == 2 and sub.dropped == 2
    got = [strict_loads((await nxt(sub)).raw_data)["i"] for _ in range(3)]
    assert got == [0, 1, 2]
    hub.publish("alert", {"alert_id": "A1"})  # room again: no resync
    ev = await nxt(sub)
    assert ev.event == "alert" and hub.stats()["resyncs"] == 0
    sub.close()


async def test_numpy_and_nan_payloads_become_valid_json_with_null():
    hub = make_hub()
    hub.set_snapshot_provider(lambda: {"stats": {"p95": float("nan"), "n": np.int64(3)}})
    sub = hub.subscribe()
    snap = strict_loads((await nxt(sub)).raw_data)
    assert snap["stats"] == {"p95": None, "n": 3}
    payload = {
        "risk": np.float32(0.25),
        "raw_score": np.float64(-1.5),
        "n": np.int64(7),
        "audit": np.bool_(True),
        "vec": np.array([1.0, np.nan, np.inf]),
        "nested": [{"x": float("-inf")}, (np.int32(2), "s")],
        "missing": float("nan"),
    }
    hub.publish("alert", payload)
    hub.publish("tx", {"risk": np.float64("nan"), "decision": "ALLOW"})
    alert = strict_loads((await nxt(sub)).raw_data)
    assert alert == {"risk": 0.25, "raw_score": -1.5, "n": 7, "audit": True, "vec": [1.0, None, None],
                     "nested": [{"x": None}, [2, "s"]], "missing": None}
    assert strict_loads((await nxt(sub)).raw_data) == {"risk": None, "decision": "ALLOW"}
    sub.close()


async def test_non_json_payload_raises_and_unknown_events_are_rejected():
    hub = make_hub()
    with pytest.raises(ValueError, match="unknown SSE event"):
        hub.publish("bogus", {})
    assert hub.publish("stats", {"obj": object()}) is None  # no clients: lossy events are not even encoded
    sub = hub.subscribe()
    with pytest.raises(TypeError):
        hub.publish("alert", {"obj": object()})
    assert hub.stats()["published"] == 1  # the failed publish changed nothing
    assert (await nxt(sub)).id == "b00t:0"
    sub.close()


async def test_tx_is_throttled_to_tx_rate():
    clock = FakeClock()
    hub = Hub(SseConfig(tx_rate=10, client_queue=1000), boot_id="b00t", clock=clock)
    sub = hub.subscribe()
    await nxt(sub)
    for i in range(25):
        assert hub.publish("tx", {"i": i}) is None  # lossy: no id
    assert hub.stats()["tx_throttled"] == 15
    clock.t += 0.5  # 5 more tokens
    for i in range(25, 35):
        hub.publish("tx", {"i": i})
    clock.t += 60.0  # the bucket refills to its capacity (1 s of tx), not beyond
    for i in range(35, 60):
        hub.publish("tx", {"i": i})
    got = []
    with anyio.move_on_after(0.1):
        while True:
            got.append(strict_loads((await sub.__anext__()).raw_data)["i"])
    assert got == list(range(10)) + list(range(25, 30)) + list(range(35, 45))
    assert hub.stats()["tx_throttled"] == 15 + 5 + 15
    hub.publish("alert", {"alert_id": "A1"})  # reliable events are never throttled
    assert (await nxt(sub)).event == "alert"
    sub.close()


async def test_tx_rate_zero_disables_the_throttle():
    hub = Hub(SseConfig(tx_rate=0), boot_id="b00t", clock=FakeClock())
    sub = hub.subscribe()
    await nxt(sub)
    for i in range(50):
        hub.publish("tx", {"i": i})
    assert hub.stats()["tx_throttled"] == 0
    sub.close()


async def test_unsubscribe_on_close_aclose_context_exit_and_gc():
    hub = make_hub()
    sub = hub.subscribe()
    assert hub.stats()["clients"] == 1
    await nxt(sub)
    sub.close()
    sub.close()  # idempotent
    assert sub.closed and hub.stats()["clients"] == 0
    with pytest.raises(StopAsyncIteration):
        await sub.__anext__()
    hub.publish("alert", {"alert_id": "A1"})  # a closed subscription receives nothing

    sub2 = hub.subscribe()
    await sub2.aclose()
    assert hub.stats()["clients"] == 0

    async with hub.subscribe() as sub3:
        assert hub.stats()["clients"] == 1
        assert (await nxt(sub3)).event == "snapshot"
    assert hub.stats()["clients"] == 0

    async def consumer():
        async for ev in hub.subscribe():
            if ev.event == "snapshot":
                break  # the consumer stops iterating without closing

    await consumer()
    gc.collect()
    assert hub.stats()["clients"] == 0  # the hub holds subscriptions weakly


async def test_close_wakes_a_pending_read():
    hub = make_hub()
    sub = hub.subscribe()
    await nxt(sub)
    done = anyio.Event()

    async def reader():
        with pytest.raises(StopAsyncIteration):
            await sub.__anext__()
        done.set()

    async with anyio.create_task_group() as tg:
        tg.start_soon(reader)
        await anyio.sleep(0.01)
        sub.close()
        with anyio.fail_after(1):
            await done.wait()


async def test_close_all_ends_every_iterator_promptly():
    hub = make_hub()
    received: dict[int, list[str]] = {0: [], 1: [], 2: []}

    async def client(k: int):
        async for ev in hub.subscribe():
            received[k].append(ev.event)

    with anyio.fail_after(2):
        async with anyio.create_task_group() as tg:
            for k in received:
                tg.start_soon(client, k)
            await anyio.sleep(0.02)
            assert hub.stats()["clients"] == 3
            hub.publish("alert", {"alert_id": "A1"})
            await anyio.sleep(0.02)
            hub.close_all()
    assert all(v == ["snapshot", "alert"] for v in received.values())
    assert hub.stats()["clients"] == 0


async def test_subscriptions_after_close_all_end_at_once():
    """A client that reconnects during shutdown must not hold the connection open (it would block uvicorn)."""
    hub = make_hub()
    assert not hub.closed
    hub.close_all()
    assert hub.closed
    for last_id in (None, "b00t:0"):
        sub = hub.subscribe(last_id)
        assert sub.closed and hub.stats()["clients"] == 0
        with pytest.raises(StopAsyncIteration):
            await nxt(sub)
    assert hub.publish("alert", {"alert_id": "A1"}) == "b00t:1"  # publishing still works (ring only)
    hub.close_all()  # idempotent


async def test_failing_snapshot_provider_sends_a_minimal_snapshot():
    hub = Hub(SseConfig(), boot_id="b00t")

    def broken():
        raise RuntimeError("db down")

    hub.set_snapshot_provider(broken)
    sub = hub.subscribe()
    snap = strict_loads((await nxt(sub)).raw_data)
    assert snap["boot_id"] == "b00t" and snap["error"] == "snapshot unavailable"
    sub.close()


def test_publish_from_another_thread_wakes_the_reader():
    hub = make_hub()

    async def main():
        sub = hub.subscribe()
        await nxt(sub)
        await anyio.to_thread.run_sync(lambda: hub.publish("alert", {"alert_id": "T"}))
        ev = await nxt(sub)
        sub.close()
        return ev.event

    assert anyio.run(main) == "alert"


def test_default_boot_ids_are_unique():
    a, b = Hub(SseConfig()), Hub(SseConfig())
    assert a.boot_id != b.boot_id and ":" not in a.boot_id


# ----------------------------------------------------------- over the wire (FastAPI EventSourceResponse)
def _sse_app(hub: Hub) -> FastAPI:
    app = FastAPI()

    @app.get("/stream", response_class=EventSourceResponse)
    async def stream(last_event_id: str | None = Header(None)):
        sub = hub.subscribe(last_event_id)
        try:
            async for ev in sub:
                yield ev
        finally:
            sub.close()

    @app.post("/publish/{event}")
    async def publish(event: str, payload: dict):
        return {"id": hub.publish(event, payload)}

    return app


def _read_events(lines, n: int) -> list[dict]:
    """Parse ``n`` SSE frames from an iterator of lines."""
    out: list[dict] = []
    frame: dict = {}
    for line in lines:
        if line == "":
            if frame:
                out.append(frame)
                frame = {}
                if len(out) == n:
                    return out
            continue
        if line.startswith(":"):
            continue
        key, _, value = line.partition(": ")
        frame[key] = value
    raise AssertionError(f"stream ended after {len(out)} events")


def test_wire_format_resume_and_unsubscribe_on_disconnect():
    hub = make_hub()
    with TestClient(_sse_app(hub)) as client:
        with client.stream("GET", "/stream") as r:
            assert r.status_code == 200 and r.headers["content-type"].startswith("text/event-stream")
            lines = r.iter_lines()
            (snap,) = _read_events(lines, 1)
            assert snap["event"] == "snapshot" and snap["id"] == "b00t:0"
            assert strict_loads(snap["data"])["boot_id"] == "b00t"
            assert client.post("/publish/alert", json={"alert_id": "A1", "risk": 0.9}).json() == {"id": "b00t:1"}
            client.post("/publish/stats", json={"n_scored": 10})
            alert, stats = _read_events(lines, 2)
            assert (alert["event"], alert["id"], strict_loads(alert["data"])) == ("alert", "b00t:1",
                                                                                 {"alert_id": "A1", "risk": 0.9})
            assert stats["event"] == "stats" and "id" not in stats
            assert hub.stats()["clients"] == 1
        # the client went away: the endpoint generator is cancelled and the subscription removed
        assert hub.stats()["clients"] == 0

        client.post("/publish/alert", json={"alert_id": "A2"})
        with client.stream("GET", "/stream", headers={"Last-Event-ID": "b00t:1"}) as r:
            (ev,) = _read_events(r.iter_lines(), 1)
            assert (ev["event"], ev["id"]) == ("alert", "b00t:2")  # resumed: no snapshot
        assert hub.stats()["clients"] == 0


def test_disconnect_with_undelivered_events_still_unsubscribes():
    """The endpoint generator is left suspended at ``yield`` (FastAPI cancels its reader task without closing
    it), so its ``finally`` would wait for the cyclic GC; the subscription notices the cancelled reader."""
    hub = make_hub(tx_rate=0)
    with TestClient(_sse_app(hub)) as client:
        with client.stream("GET", "/stream") as r:
            lines = r.iter_lines()
            _read_events(lines, 1)
            for i in range(50):
                client.post("/publish/tx", json={"i": i})
            _read_events(lines, 3)  # leave most of them undelivered
        assert hub.stats()["clients"] == 0
        assert hub.publish("alert", {"alert_id": "A1"}) == "b00t:1"
