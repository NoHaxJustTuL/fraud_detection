"""Oracle analyst: a *simulated* analyst that resolves alerts from the held-out replay labels.

An alert raised for a replayed transaction is resolved ``delay_event_s`` (``replay.oracle_delay_event_s``,
30 min) of **event time** after the transaction: ``CONFIRMED_FRAUD`` if its label is 1, else
``FALSE_POSITIVE``, with ``actor="oracle"`` and ``analyst="oracle"``. The service records these as
simulated (feedback ``actor = oracle``), never as analyst judgements. Event time is the event time of the
last transaction the replay sent, so the timing is deterministic and does not depend on wall-clock speed.
When a replay finishes, the alerts still inside the delay are resolved too (``drain``), so the run's
feedback is complete; a stopped replay leaves them open.

Resolvers (``async (alert_id, resolution) -> outcome``):

* :func:`inprocess_resolver`: ``ctx.alerts.resolve(...)`` on the event loop that owns the state;
* :func:`threadsafe_resolver`: the same for a server running in another thread (``record-run``);
* :class:`HttpResolver`: ``POST /v1/alerts/{id}/resolve`` with ``"actor": "oracle"``. If the API rejects the
  ``actor`` field (422 ``extra_forbidden``), it switches to its fallback resolver when it has one, else it
  reports :data:`UNSUPPORTED` and the oracle disables itself rather than record simulated labels as human.
"""

from __future__ import annotations

import asyncio
import heapq
import logging
from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Awaitable, Callable

import httpx

log = logging.getLogger(__name__)

ORACLE_ACTOR = "oracle"
ORACLE_ANALYST = "oracle"
ORACLE_NOTE = "simulated: resolved by the replay oracle from held-out labels"
CONFIRMED_FRAUD, FALSE_POSITIVE = "CONFIRMED_FRAUD", "FALSE_POSITIVE"

# resolver outcomes
RESOLVED = "resolved"  # this call changed the alert
UNCHANGED = "unchanged"  # already resolved the same way (e.g. by a human)
CONFLICT = "conflict"  # already resolved differently (a human got there first)
RETRY = "retry"  # transient (writer not accepting, 503): try again at the next tick
FAILED = "failed"  # unknown alert or unexpected error
UNSUPPORTED = "unsupported"  # the API cannot record actor=oracle

Resolver = Callable[[str, str], Awaitable[str]]


def resolution_for(label: int) -> str:
    """The oracle's verdict for a held-out label."""
    return CONFIRMED_FRAUD if int(label) == 1 else FALSE_POSITIVE


@dataclass(order=True)
class PendingAlert:
    """An alert waiting for the oracle, ordered by due event time (then arrival)."""

    due: float
    seq: int
    alert_id: str = field(compare=False)
    kind: str = field(compare=False)
    label: int = field(compare=False)
    event_time: float = field(compare=False)


class Oracle:
    """Resolves observed alerts once event time passes ``event_time + delay_event_s``."""

    def __init__(self, resolver: Resolver, delay_event_s: float) -> None:
        self.resolver = resolver
        self.delay_event_s = float(delay_event_s)
        self.enabled = True
        self._heap: list[PendingAlert] = []
        self._seq = 0
        self._seen: set[str] = set()
        self.outcomes: Counter[str] = Counter()
        self.by_resolution: Counter[str] = Counter()
        self.by_kind: Counter[str] = Counter()
        self.drained = 0
        self.resolved_log: list[dict] = []  # {"alert_id", "event_time", "resolved_at_event", "resolution"}

    @property
    def pending(self) -> int:
        return len(self._heap)

    @property
    def resolved(self) -> int:
        """Alerts this oracle resolved (changed)."""
        return self.outcomes[RESOLVED]

    def observe(self, alert_id: str, kind: str, event_time: float, label: int) -> None:
        """Queue an alert (each id once; cached repeats of a transaction are ignored)."""
        if not self.enabled or alert_id in self._seen:
            return
        self._seen.add(alert_id)
        self._seq += 1
        heapq.heappush(
            self._heap,
            PendingAlert(float(event_time) + self.delay_event_s, self._seq, alert_id, kind, int(label), float(event_time)),
        )

    async def tick(self, event_now: float) -> int:
        """Resolve every alert due at ``event_now``; returns how many were resolved by this call."""
        return await self._resolve_while(lambda item: item.due <= event_now, event_now)

    async def drain(self) -> int:
        """Resolve everything still pending (the replay finished); returns how many were resolved."""
        before = self.resolved
        await self._resolve_while(lambda item: True, None)
        self.drained += self.resolved - before
        return self.resolved - before

    async def _resolve_while(self, due: Callable[[PendingAlert], bool], event_now: float | None) -> int:
        before = self.resolved
        while self.enabled and self._heap and due(self._heap[0]):
            item = heapq.heappop(self._heap)
            resolution = resolution_for(item.label)
            try:
                outcome = await self.resolver(item.alert_id, resolution)
            except Exception:  # noqa: BLE001 - the oracle must not kill the replay
                log.exception("oracle failed to resolve %s", item.alert_id)
                outcome = FAILED
            if outcome == RETRY:
                heapq.heappush(self._heap, item)
                break
            if outcome == UNSUPPORTED:
                heapq.heappush(self._heap, item)
                self.enabled = False
                log.warning("the API cannot record actor=oracle: oracle disabled, %d alerts left open", self.pending)
                break
            self.outcomes[outcome] += 1
            if outcome == RESOLVED:
                self.by_resolution[resolution] += 1
                self.by_kind[item.kind] += 1
                self.resolved_log.append(
                    {"alert_id": item.alert_id, "kind": item.kind, "event_time": item.event_time,
                     "resolved_at_event": event_now, "resolution": resolution}
                )
        return self.resolved - before

    def stats(self) -> dict:
        """JSON-ready counters."""
        return {
            "enabled": self.enabled,
            "delay_event_s": self.delay_event_s,
            "observed": len(self._seen),
            "pending": self.pending,
            "resolved": self.resolved,
            "drained_at_end": self.drained,
            "outcomes": dict(self.outcomes),
            "by_resolution": dict(self.by_resolution),
            "by_kind": dict(self.by_kind),
            "simulated": True,
        }


def inprocess_resolver(ctx: Any) -> Resolver:
    """Resolve through ``ctx.alerts`` (must run on the event loop that owns the app state)."""
    from fraudrt.serving.errors import ConflictError, NotFoundError, ServiceUnavailable

    async def resolve(alert_id: str, resolution: str) -> str:
        try:
            _, changed = ctx.alerts.resolve(alert_id, resolution, analyst=ORACLE_ANALYST, actor=ORACLE_ACTOR, note=ORACLE_NOTE)
        except ServiceUnavailable:
            return RETRY
        except ConflictError:
            return CONFLICT
        except NotFoundError:
            return FAILED
        return RESOLVED if changed else UNCHANGED

    return resolve


def threadsafe_resolver(ctx: Any) -> Resolver:
    """:func:`inprocess_resolver` for an app whose event loop (``ctx.loop``) runs in another thread."""
    inner = inprocess_resolver(ctx)

    async def resolve(alert_id: str, resolution: str) -> str:
        loop = ctx.loop
        if loop is None or not loop.is_running():
            return FAILED
        fut = asyncio.run_coroutine_threadsafe(inner(alert_id, resolution), loop)
        return await asyncio.wrap_future(fut)

    return resolve


class HttpResolver:
    """``POST /v1/alerts/{id}/resolve`` with ``actor: oracle`` (falls back when the API lacks that field)."""

    def __init__(self, client: Any, *, fallback: Resolver | None = None) -> None:
        self.client = client
        self.fallback = fallback
        self.api_supports_actor: bool | None = None  # learnt from the first response
        self.gap: str | None = None

    async def __call__(self, alert_id: str, resolution: str) -> str:
        if self.api_supports_actor is False:
            return await self.fallback(alert_id, resolution) if self.fallback else UNSUPPORTED
        body = {"resolution": resolution, "analyst": ORACLE_ANALYST, "note": ORACLE_NOTE, "actor": ORACLE_ACTOR}
        try:
            resp = await self.client.post(f"/v1/alerts/{alert_id}/resolve", json=body)
        except httpx.TransportError:
            return RETRY
        if resp.status_code == 422 and _rejects_actor(resp):
            self.api_supports_actor = False
            self.gap = "POST /v1/alerts/{id}/resolve does not accept 'actor': oracle resolutions cannot be recorded over HTTP"
            log.warning("%s%s", self.gap, "; using the in-process fallback" if self.fallback else "")
            return await self.fallback(alert_id, resolution) if self.fallback else UNSUPPORTED
        if resp.status_code == 200:
            self.api_supports_actor = True
            data = resp.json()
            return RESOLVED if data.get("actor") == ORACLE_ACTOR and data.get("state") == resolution else UNCHANGED
        if resp.status_code == 409:
            return CONFLICT
        if resp.status_code in (429, 502, 503, 504):
            return RETRY
        return FAILED


def _rejects_actor(resp: Any) -> bool:
    try:
        detail = resp.json().get("detail", [])
    except (ValueError, AttributeError):
        return False
    return any(isinstance(e, dict) and list(e.get("loc", []))[-1:] == ["actor"] for e in detail if isinstance(detail, list))
