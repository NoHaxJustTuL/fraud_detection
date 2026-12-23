"""Oracle analyst: event-time delay, verdicts from labels, retries, drain, and the HTTP resolver's fallback."""

from __future__ import annotations

import json

import httpx
import pytest

from fraudrt.replay.oracle import (
    CONFLICT,
    ORACLE_ACTOR,
    RESOLVED,
    RETRY,
    UNSUPPORTED,
    HttpResolver,
    Oracle,
    resolution_for,
)

T0 = 1_769_385_600.0
DELAY = 1800.0


class FakeResolver:
    def __init__(self, outcomes: dict[str, list[str]] | None = None) -> None:
        self.calls: list[tuple[str, str]] = []
        self.outcomes = outcomes or {}

    async def __call__(self, alert_id: str, resolution: str) -> str:
        self.calls.append((alert_id, resolution))
        queue = self.outcomes.get(alert_id)
        return queue.pop(0) if queue else RESOLVED


@pytest.mark.anyio
async def test_resolves_after_event_time_delay():
    res = FakeResolver()
    oracle = Oracle(res, DELAY)
    oracle.observe("A1", "MODEL", T0, 1)
    oracle.observe("A2", "AUDIT", T0 + 600, 0)
    oracle.observe("A1", "MODEL", T0, 1)  # a cached repeat is not queued twice
    assert await oracle.tick(T0 + DELAY - 1) == 0 and res.calls == []
    assert await oracle.tick(T0 + DELAY) == 1 and res.calls == [("A1", "CONFIRMED_FRAUD")]
    assert await oracle.tick(T0 + 600 + DELAY - 0.5) == 0
    assert await oracle.tick(T0 + 10 * DELAY) == 1 and res.calls[-1] == ("A2", "FALSE_POSITIVE")
    st = oracle.stats()
    assert st["resolved"] == 2 and st["pending"] == 0 and st["simulated"] is True
    assert st["by_resolution"] == {"CONFIRMED_FRAUD": 1, "FALSE_POSITIVE": 1} and st["by_kind"] == {"MODEL": 1, "AUDIT": 1}
    assert [r["resolved_at_event"] - r["event_time"] >= DELAY for r in oracle.resolved_log] == [True, True]
    assert resolution_for(1) == "CONFIRMED_FRAUD" and resolution_for(0) == "FALSE_POSITIVE"


@pytest.mark.anyio
async def test_retry_conflict_and_drain():
    res = FakeResolver({"A1": [RETRY], "A2": [CONFLICT]})
    oracle = Oracle(res, DELAY)
    oracle.observe("A1", "MODEL", T0, 0)
    oracle.observe("A2", "MODEL", T0 + 1, 1)
    oracle.observe("A3", "OOD", T0 + 5000, 0)
    assert await oracle.tick(T0 + DELAY + 10) == 0  # A1 transient: kept, ticking stops for now
    assert oracle.pending == 3
    assert await oracle.tick(T0 + DELAY + 10) == 1  # A1 resolved, A2 conflict (a human resolved it differently)
    assert oracle.outcomes[CONFLICT] == 1 and oracle.pending == 1
    assert await oracle.drain() == 1 and oracle.pending == 0 and oracle.stats()["drained_at_end"] == 1


@pytest.mark.anyio
async def test_unsupported_api_disables_the_oracle():
    oracle = Oracle(FakeResolver({"A1": [UNSUPPORTED]}), DELAY)
    oracle.observe("A1", "MODEL", T0, 1)
    oracle.observe("A2", "MODEL", T0, 1)
    await oracle.tick(T0 + DELAY)
    assert oracle.enabled is False and oracle.resolved == 0 and oracle.pending == 2
    oracle.observe("A3", "MODEL", T0, 1)
    assert oracle.pending == 2


def resolve_api(accepts_actor: bool, seen: list[dict]):
    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        seen.append(body)
        if "actor" in body and not accepts_actor:
            return httpx.Response(422, json={"detail": [{"loc": ["body", "actor"], "msg": "Extra inputs are not permitted",
                                                         "type": "extra_forbidden"}]})
        return httpx.Response(200, json={"alert_id": "A1", "state": body["resolution"], "actor": body.get("actor", "human")})

    return handler


@pytest.mark.anyio
async def test_http_resolver_records_actor_oracle():
    seen: list[dict] = []
    async with httpx.AsyncClient(base_url="http://t", transport=httpx.MockTransport(resolve_api(True, seen))) as c:
        resolver = HttpResolver(c)
        assert await resolver("A1", "CONFIRMED_FRAUD") == RESOLVED
    assert seen == [{"resolution": "CONFIRMED_FRAUD", "analyst": "oracle", "note": seen[0]["note"], "actor": ORACLE_ACTOR}]
    assert seen[0]["note"].startswith("simulated") and resolver.api_supports_actor is True and resolver.gap is None


@pytest.mark.anyio
async def test_http_resolver_without_actor_support_never_records_as_human():
    seen: list[dict] = []
    fallback = FakeResolver()
    async with httpx.AsyncClient(base_url="http://t", transport=httpx.MockTransport(resolve_api(False, seen))) as c:
        plain = HttpResolver(c)
        assert await plain("A1", "FALSE_POSITIVE") == UNSUPPORTED
        assert plain.api_supports_actor is False and "actor" in plain.gap
        with_fallback = HttpResolver(c, fallback=fallback)
        assert await with_fallback("A1", "FALSE_POSITIVE") == RESOLVED
        assert await with_fallback("A2", "CONFIRMED_FRAUD") == RESOLVED  # no second HTTP attempt
    assert all("actor" in b for b in seen) and len(seen) == 2  # never re-sent without actor (as a human)
    assert fallback.calls == [("A1", "FALSE_POSITIVE"), ("A2", "CONFIRMED_FRAUD")]
