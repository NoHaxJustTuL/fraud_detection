"""SSE fan-out hub for the dashboard (``GET /v1/stream`` with FastAPI's native ``EventSourceResponse``).

* **Serialize once.** ``publish`` encodes the payload a single time with
  ``json.dumps(clean_json(payload), allow_nan=False, separators=(",", ":"))``: numpy scalars become Python
  values and non-finite floats become ``null`` (a raw numpy scalar would otherwise kill the stream). All clients
  share the resulting :class:`fastapi.sse.ServerSentEvent`.
* **Reliable vs lossy.** Reliable events (:data:`RELIABLE_EVENTS`) get the id ``f"{boot_id}:{seq}"`` and are kept
  in a ring of ``sse.ring`` events. Lossy events (:data:`LOSSY_EVENTS`) carry no id; ``tx`` is throttled to
  ``sse.tx_rate`` per second by a token bucket (``tx_rate <= 0`` disables the throttle).
* **Bounded per-client queues** of ``sse.client_queue``: on overflow a lossy event is dropped, while a reliable
  event marks the client for resync: its queue is cleared and it next receives a fresh ``snapshot``.
* **Reconnects.** ``subscribe(last_event_id)`` with an id of this boot whose successors are all still in the ring
  queues only the missed reliable events (no snapshot); anything else starts with a ``snapshot``. A snapshot
  carries the id of the last reliable event it covers, so a client that reconnects right after it resumes.
* **Concurrency.** Everything runs on the event loop: ``publish`` is synchronous and never awaits, so no locks.
  (A publish from another thread still wakes a waiting client safely, but should not be the normal path.)
* **Cleanup.** A :class:`Subscription` unsubscribes on ``close()`` / ``aclose()`` / ``async with`` exit. On a client
  disconnect FastAPI cancels the task iterating the endpoint generator but does not close the generator, so a
  ``finally`` in the endpoint only runs when the generator is garbage-collected (it can sit in a reference cycle).
  The subscription therefore remembers the task that last read from it and closes itself at the next
  ``publish`` / ``stats()`` once that task is cancelled while not reading; the hub also holds subscriptions
  weakly. A subscription is meant to be read from one long-lived task (as an SSE endpoint does).
* **Shutdown.** ``close_all()`` ends every open subscription and closes the hub: a client that reconnects while
  the server is shutting down gets a subscription that ends at once, so it cannot hold up uvicorn's graceful
  shutdown (open SSE connections block it). Publishing still works (to nobody but the ring).

Endpoint pattern::

    @app.get("/v1/stream", response_class=EventSourceResponse)
    async def stream(last_event_id: str | None = Header(None)):
        sub = hub.subscribe(last_event_id)
        try:
            async for ev in sub:
                yield ev
        finally:
            sub.close()
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
import uuid
import weakref
from collections import deque
from itertools import islice
from typing import Any, Callable

from fastapi.sse import ServerSentEvent

from fraudrt.config import SseConfig
from fraudrt.modeling.artifact import clean_json

logger = logging.getLogger(__name__)

RELIABLE_EVENTS = frozenset({"snapshot", "alert", "alert_update", "model", "replay", "banner", "reset"})
LOSSY_EVENTS = frozenset({"tx", "stats", "drift", "rejected"})
EVENTS = RELIABLE_EVENTS | LOSSY_EVENTS


def encode(payload: Any) -> str:
    """The one wire encoding: compact, strict JSON after numpy/non-finite cleaning."""
    return json.dumps(clean_json(payload), allow_nan=False, separators=(",", ":"))


class Hub:
    """Publish/subscribe hub for SSE clients (see the module docstring)."""

    def __init__(self, cfg: SseConfig, boot_id: str | None = None, clock: Callable[[], float] = time.monotonic) -> None:
        self.cfg = cfg
        self.boot_id: str = boot_id or uuid.uuid4().hex[:12]
        self._clock = clock
        self._client_queue = max(1, int(cfg.client_queue))
        self._seq = 0
        self._ring: deque[tuple[int, ServerSentEvent]] = deque(maxlen=max(0, int(cfg.ring)))
        self._subs: weakref.WeakSet[Subscription] = weakref.WeakSet()
        self._snapshot_fn: Callable[[], dict] | None = None
        self._tx_rate = float(cfg.tx_rate)
        self._tx_capacity = max(1.0, self._tx_rate)
        self._tx_tokens = self._tx_capacity
        self._tx_last: float | None = None
        self._published = 0
        self._dropped_lossy = 0
        self._resyncs = 0
        self._tx_throttled = 0
        self._closed = False

    @property
    def closed(self) -> bool:
        """True after :meth:`close_all` (shutdown): new subscriptions end immediately."""
        return self._closed

    # ------------------------------------------------------------------------------ publish
    def set_snapshot_provider(self, fn: Callable[[], dict]) -> None:
        """``fn()`` returns the snapshot payload; ``boot_id`` and ``server_time`` are filled in if missing."""
        self._snapshot_fn = fn

    def publish(self, event: str, payload: dict) -> str | None:
        """Serialize once and fan out to every client. Returns the event id for reliable events, else None.
        Raises ``ValueError`` for an unknown event name and ``TypeError`` for a non-JSON payload."""
        if event not in EVENTS:
            raise ValueError(f"unknown SSE event {event!r}")
        reliable = event in RELIABLE_EVENTS
        if event == "tx" and not self._take_tx_token():
            self._tx_throttled += 1
            return None
        if not reliable and not self._subs:
            self._published += 1
            return None  # nobody listening and nothing to keep: skip the encoding
        raw = encode(payload)
        if reliable:
            self._seq += 1
            eid = f"{self.boot_id}:{self._seq}"
            sse = ServerSentEvent(raw_data=raw, event=event, id=eid)
            self._ring.append((self._seq, sse))
        else:
            eid = None
            sse = ServerSentEvent(raw_data=raw, event=event)
        self._published += 1
        for sub in list(self._subs):
            sub._offer(sse, reliable)
        return eid

    def _take_tx_token(self) -> bool:
        if self._tx_rate <= 0:
            return True
        now = self._clock()
        if self._tx_last is not None:
            self._tx_tokens = min(self._tx_capacity, self._tx_tokens + (now - self._tx_last) * self._tx_rate)
        self._tx_last = now
        if self._tx_tokens >= 1.0:
            self._tx_tokens -= 1.0
            return True
        return False

    # ---------------------------------------------------------------------------- subscribe
    def subscribe(self, last_event_id: str | None = None) -> "Subscription":
        """New client. A resumable ``last_event_id`` replays only the missed reliable events; otherwise the
        first event is a fresh ``snapshot``."""
        missed = self._missed_since(last_event_id)
        sub = Subscription(self, self._client_queue, missed)
        if self._closed:
            sub.close()  # shutting down: end at once instead of holding the connection open
            return sub
        self._subs.add(sub)
        return sub

    def _missed_since(self, last_event_id: str | None) -> list[ServerSentEvent] | None:
        """Reliable events after ``last_event_id`` if all of them are still in the ring, else None."""
        if not last_event_id:
            return None
        boot, sep, seq_s = last_event_id.strip().rpartition(":")
        if not sep or boot != self.boot_id:
            return None
        try:
            seq = int(seq_s)
        except ValueError:
            return None
        first = self._ring[0][0] if self._ring else self._seq + 1
        if seq < first - 1 or seq > self._seq:
            return None
        missed = [ev for _, ev in islice(self._ring, seq - first + 1, None)]
        if len(missed) > self._client_queue:
            return None
        return missed

    def _snapshot_event(self) -> ServerSentEvent:
        payload: dict = {}
        if self._snapshot_fn is not None:
            try:
                payload = dict(self._snapshot_fn())
            except Exception:  # noqa: BLE001 - a broken provider must not kill every stream
                logger.exception("SSE snapshot provider failed; sending a minimal snapshot")
                payload = {"error": "snapshot unavailable"}
        payload.setdefault("boot_id", self.boot_id)
        payload.setdefault("server_time", time.time())
        return ServerSentEvent(raw_data=encode(payload), event="snapshot", id=f"{self.boot_id}:{self._seq}")

    def _discard(self, sub: "Subscription") -> None:
        self._subs.discard(sub)

    # ------------------------------------------------------------------------------ lifecycle
    def close_all(self) -> None:
        """End every open subscription promptly and refuse new ones (server shutdown). Idempotent."""
        self._closed = True
        for sub in list(self._subs):
            sub.close()

    def stats(self) -> dict:
        """Hub counters: open clients, events published, lossy drops, resyncs and throttled tx events."""
        for sub in list(self._subs):
            if sub._abandoned():
                sub.close()
        return {
            "clients": len(self._subs),
            "published": self._published,
            "dropped_lossy": self._dropped_lossy,
            "resyncs": self._resyncs,
            "tx_throttled": self._tx_throttled,
        }


class Subscription:
    """One SSE client: an async iterator of :class:`fastapi.sse.ServerSentEvent` over a bounded queue."""

    def __init__(self, hub: Hub, maxsize: int, backlog: list[ServerSentEvent] | None) -> None:
        self._hub = hub
        self._maxsize = maxsize
        self._q: deque[ServerSentEvent] = deque(backlog or ())
        self._needs_snapshot = backlog is None
        self._closed = False
        self._waiter: asyncio.Future[None] | None = None
        self._reader: weakref.ref[asyncio.Task] | None = None  # the task that last called __anext__
        self.resumed: bool = backlog is not None  # True when Last-Event-ID resume skipped the snapshot
        self.dropped = 0
        self.resyncs = 0

    @property
    def closed(self) -> bool:
        return self._closed

    def _abandoned(self) -> bool:
        """True when the reading task was cancelled while not reading (the client went away)."""
        if self._waiter is not None or self._reader is None:
            return False
        task = self._reader()
        return task is not None and task.cancelled()

    def _offer(self, sse: ServerSentEvent, reliable: bool) -> None:
        if self._closed:
            return
        if self._abandoned():
            self.close()
            return
        if self._needs_snapshot:
            return  # a pending snapshot supersedes everything published before it is taken
        if len(self._q) >= self._maxsize:
            if reliable:
                self._q.clear()
                self._needs_snapshot = True
                self.resyncs += 1
                self._hub._resyncs += 1
                self._wake()
            else:
                self.dropped += 1
                self._hub._dropped_lossy += 1
            return
        self._q.append(sse)
        self._wake()

    def _wake(self) -> None:
        w = self._waiter
        if w is None or w.done():
            return
        loop = w.get_loop()
        try:
            same_loop = asyncio.get_running_loop() is loop
        except RuntimeError:
            same_loop = False
        if same_loop:
            w.set_result(None)
        else:
            loop.call_soon_threadsafe(_resolve, w)

    def __aiter__(self) -> "Subscription":
        return self

    async def __anext__(self) -> ServerSentEvent:
        task = asyncio.current_task()
        self._reader = weakref.ref(task) if task is not None else None
        while True:
            if self._closed:
                raise StopAsyncIteration
            if self._needs_snapshot:
                self._needs_snapshot = False
                self._q.clear()
                return self._hub._snapshot_event()
            if self._q:
                return self._q.popleft()
            self._waiter = asyncio.get_running_loop().create_future()
            try:
                await self._waiter
            finally:
                self._waiter = None

    def close(self) -> None:
        """Unsubscribe and end the iteration (a pending ``__anext__`` returns promptly). Idempotent."""
        if self._closed:
            return
        self._closed = True
        self._q.clear()
        self._hub._discard(self)
        self._wake()

    async def aclose(self) -> None:
        self.close()

    async def __aenter__(self) -> "Subscription":
        return self

    async def __aexit__(self, *exc: object) -> None:
        self.close()


def _resolve(w: asyncio.Future[None]) -> None:
    if not w.done():
        w.set_result(None)
