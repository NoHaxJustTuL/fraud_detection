"""Replay sinks: HttpSink retries resend the same ids (httpx.MockTransport); batch mapping; InProcessSink 503 retry."""

from __future__ import annotations

import json
from types import SimpleNamespace

import httpx
import pytest

from fraudrt.replay.sinks import BATCH, SINGLE, HttpSink, InProcessSink, SinkError
from fraudrt.serving.errors import ServiceUnavailable


def body_for(tx: dict, *, cached: bool = False) -> dict:
    return {"transaction_id": tx["transaction_id"], "decision": "ALLOW", "risk": 0.01, "raw_score": -4.0,
            "service_time_ms": 0.2, "decided_at": 1.0, "alert": None, "cached": cached}


class FlakyServer:
    """Fails the first ``fail`` requests (``mode``: 503 or a connection error), then answers; records bodies."""

    def __init__(self, fail: int, mode: str = "503") -> None:
        self.fail = fail
        self.mode = mode
        self.requests: list[tuple[str, dict]] = []
        self.scored: set[str] = set()

    def __call__(self, request: httpx.Request) -> httpx.Response:
        data = json.loads(request.content)
        self.requests.append((request.url.path, data))
        if len(self.requests) <= self.fail:
            if self.mode == "connect":
                raise httpx.ConnectError("refused", request=request)
            if self.mode == "lost":  # the server scored it, but the response never arrived
                self._score(data)
                raise httpx.ReadError("connection reset", request=request)
            return httpx.Response(503, json={"detail": "db writer not accepting (fail closed)"})
        if request.url.path == "/v1/score/batch":
            return httpx.Response(200, json={"run_id": "r", "n": len(data["items"]),
                                             "results": [{"status": 200, "body": self._score(t)} for t in data["items"]],
                                             "service_time_ms": 1.0})
        return httpx.Response(200, json=self._score(data))

    def _score(self, tx: dict) -> dict:
        cached = tx["transaction_id"] in self.scored
        self.scored.add(tx["transaction_id"])
        return body_for(tx, cached=cached)


def tx(i: int) -> dict:
    return {"transaction_id": f"T-{i}", "event_time": 1_769_385_600.0 + i, "amount": 10.0}


def make_sink(server, mode=SINGLE, **kw) -> HttpSink:
    return HttpSink("http://replay.test", mode=mode, transport=httpx.MockTransport(server), backoff_s=0.0, **kw)


@pytest.mark.anyio
@pytest.mark.parametrize("failure", ["503", "connect", "lost"])
async def test_single_retry_reuses_the_same_id(failure):
    server = FlakyServer(fail=2, mode=failure)
    sink = make_sink(server)
    [res] = await sink.send([tx(7)])
    await sink.aclose()
    assert res.ok and res.attempts == 3 and sink.retries == 2
    assert [p for p, _ in server.requests] == ["/v1/score"] * 3
    assert {b["transaction_id"] for _, b in server.requests} == {"T-7"}
    assert all(b == tx(7) for _, b in server.requests)  # byte-for-byte the same payload
    # after a lost response the retry is answered from the idempotency cache: a success, not an error
    assert res.body["cached"] is (failure == "lost")


@pytest.mark.anyio
async def test_batch_mode_posts_items_and_maps_results():
    server = FlakyServer(fail=1)
    sink = make_sink(server, mode=BATCH)
    payloads = [tx(i) for i in range(5)]
    results = await sink.send(payloads)
    assert [p for p, _ in server.requests] == ["/v1/score/batch"] * 2
    assert server.requests[0][1] == server.requests[1][1] == {"items": payloads}
    assert [r.body["transaction_id"] for r in results] == [p["transaction_id"] for p in payloads]
    assert all(r.ok and r.attempts == 2 and r.client_ms is not None for r in results)


@pytest.mark.anyio
async def test_per_item_errors_are_results_and_exhausted_retries_raise():
    def handler(request: httpx.Request) -> httpx.Response:
        data = json.loads(request.content)
        if request.url.path == "/v1/score/batch":
            return httpx.Response(200, json={"results": [{"status": 200, "body": body_for(data["items"][0])},
                                                         {"status": 422, "detail": [{"loc": ["v1"], "msg": "bad", "type": "x"}]},
                                                         {"status": 409, "detail": "conflict"}]})
        return httpx.Response(409, json={"detail": "different payload"})

    sink = make_sink(handler, mode=BATCH)
    res = await sink.send([tx(1), tx(2), tx(3)])
    assert [r.status for r in res] == [200, 422, 409] and res[2].detail == "conflict" and not res[1].ok
    single = make_sink(handler)
    [r] = await single.send([tx(1)])
    assert r.status == 409 and r.detail == "different payload" and single.retries == 0

    down = make_sink(FlakyServer(fail=100), max_retries=3)
    with pytest.raises(SinkError, match="4 attempts"):
        await down.send([tx(1)])
    assert down.requests == 4


@pytest.mark.anyio
async def test_inprocess_sink_retries_while_unavailable():
    calls: list[list[dict]] = []

    def score_items(items, *, t_entry, path):
        calls.append(items)
        if len(calls) < 3:
            raise ServiceUnavailable("db writer not accepting (fail closed)")
        return [{"status": 200, "body": body_for(t)} for t in items]

    ctx = SimpleNamespace(scoring=SimpleNamespace(score_items=score_items))
    sink = InProcessSink(ctx, backoff_s=0.0)
    res = await sink.send([tx(1), tx(2)])
    assert len(calls) == 3 and calls[0] == calls[2] and sink.retries == 2
    assert [r.body["transaction_id"] for r in res] == ["T-1", "T-2"] and all(r.attempts == 3 for r in res)

    stopping = InProcessSink(SimpleNamespace(scoring=SimpleNamespace(score_items=lambda *a, **k: (_ for _ in ()).throw(
        ServiceUnavailable("no model loaded")))), should_stop=lambda: True)
    with pytest.raises(SinkError, match="no model loaded"):
        await stopping.send([tx(1)])
