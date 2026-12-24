"""Recording fakes for the realtime-service components, implementing exactly the contract interfaces.

* :class:`RecordingWriter` (DbWriter): records every op and checks rows against the contract DDL (known
  table, known columns, primary key present on updates, Python scalars only, since STRICT tables reject
  numpy values); ``accepting`` can be switched off to test fail-closed behaviour.
* :class:`RecordingHub` (Hub): records publishes; ``subscribe()`` returns an async iterator of
  ``fastapi.sse.ServerSentEvent`` built from published events (snapshot first unless resuming). By default
  a subscription yields what is already there and ends (so a TestClient stream completes); with
  ``follow=True`` it waits for new events until closed.
* :class:`RecordingMonitor` (Monitor): records resets and observations (contract arguments plus the
  optional ``n_audits``, ``event_time``, ``alert_mask``, ``ood_mask`` extras of the real Monitor).
* :class:`FakeReplay` (ReplayController): a settable state.

Live-server helpers (real uvicorn, real sockets):

* :class:`SseRecorder`: an async stand-in for the dashboard's EventSource. It reads ``GET /v1/stream`` with
  httpx 0.28 (Starlette's TestClient buffers SSE unreliably), parses every frame strictly (NaN/Infinity are
  rejected) and records it with its receipt time (``time.time()``, the clock ``decided_at`` uses).
* :func:`config_with`: a copy of a Config with dotted-key overrides (``{"sse.ring": 8}``).
"""

from __future__ import annotations

import asyncio
import dataclasses
import json
import math
import time
from collections import deque
from dataclasses import dataclass
from typing import Any, Callable

import httpx
from fastapi.sse import ServerSentEvent

from fraudrt.config import Config
from fraudrt.modeling.artifact import clean_json

TABLE_COLUMNS: dict[str, frozenset[str]] = {
    "runs": frozenset("run_id kind dataset split speed label model_id boot_id opened_at closed_at window_start window_end".split()),
    "scored_tx": frozenset(
        "run_id transaction_id event_time amount model_id raw_score risk decision model_decision ood_flags audit "
        "audit_weight alert_id decided_at service_time_ms batch payload_hash".split()
    ),
    "alerts": frozenset(
        "alert_id run_id transaction_id kind state decision risk amount event_time model_id reasons ood_flags "
        "audit_weight decided_at created_at updated_at resolution analyst actor note".split()
    ),
    "alert_events": frozenset("id alert_id run_id at from_state to_state analyst actor note".split()),
    "feedback": frozenset(
        "id alert_id run_id transaction_id label label_source actor analyst sampling_weight model_id kind decision "
        "risk event_time resolved_at run_dataset run_split window_start window_end".split()
    ),
    "rejected_requests": frozenset("id run_id at path transaction_id n_errors errors".split()),
    "monitor_snapshots": frozenset("id run_id at model_id n score_psi psi_state alert_rate_p ood_rate stats".split()),
    "model_events": frozenset("id at event model_id prev_model_id detail".split()),
}
PRIMARY_KEYS = {"runs": "run_id", "alerts": "alert_id"}
RELIABLE_EVENTS = frozenset({"snapshot", "alert", "alert_update", "model", "replay", "banner", "reset"})


class FakeWriterUnavailable(RuntimeError):
    """Stands in for serving.writer.WriterUnavailable (a RuntimeError, per the contract)."""


class RecordingWriter:
    def __init__(self, accepting: bool = True) -> None:
        self.accepting = accepting
        self.ops: list[tuple[str, dict, str]] = []
        self.started = False
        self.closed = False

    def start(self) -> None:
        self.started = True

    def accepts(self, n_ops: int) -> bool:
        return self.accepting

    def _check(self, table: str, row: dict, op: str) -> None:
        if table not in TABLE_COLUMNS:
            raise AssertionError(f"unknown table {table!r}")
        unknown = set(row) - TABLE_COLUMNS[table]
        if unknown:
            raise AssertionError(f"{table}: unknown columns {sorted(unknown)}")
        if op not in ("insert", "update"):
            raise AssertionError(f"bad op {op!r}")
        if op == "update" and PRIMARY_KEYS.get(table) not in row:
            raise AssertionError(f"{table}: update without primary key")
        for k, v in row.items():
            if v is not None and type(v) not in (int, float, str):
                raise AssertionError(f"{table}.{k}: {type(v).__name__} is not a Python scalar")
            if isinstance(v, float) and not math.isfinite(v):
                raise AssertionError(f"{table}.{k}: non-finite {v}")

    def submit(self, table: str, row: dict, op: str = "insert") -> None:
        if not self.accepting:
            raise FakeWriterUnavailable("writer not accepting")
        self._check(table, row, op)
        self.ops.append((table, dict(row), op))

    def submit_many(self, table: str, rows: list[dict], op: str = "insert") -> None:
        if not self.accepting:
            raise FakeWriterUnavailable("writer not accepting")
        for row in rows:
            self._check(table, row, op)
        self.ops.extend((table, dict(r), op) for r in rows)

    def flush(self, timeout: float = 5.0) -> bool:
        return True

    def close(self, timeout: float = 10.0) -> None:
        self.closed = True

    def stats(self) -> dict:
        return {"alive": not self.closed, "queued": 0, "committed_ops": len(self.ops), "commits": 0,
                "integrity_errors": 0, "last_error": None}

    def query(self, sql: str, params: tuple = ()) -> list[dict]:
        raise NotImplementedError("RecordingWriter has no database")

    # test helpers
    def rows(self, table: str, op: str | None = None) -> list[dict]:
        return [r for t, r, o in self.ops if t == table and (op is None or o == op)]


class RecordingSubscription:
    def __init__(self, hub: "RecordingHub", initial: list[ServerSentEvent], follow: bool) -> None:
        self.hub = hub
        self.buffer: deque[ServerSentEvent] = deque(initial)
        self.follow = follow
        self.closed = False
        self._wake = asyncio.Event()

    def push(self, event: ServerSentEvent) -> None:
        self.buffer.append(event)
        self._wake.set()

    def __aiter__(self) -> "RecordingSubscription":
        return self

    async def __anext__(self) -> ServerSentEvent:
        while True:
            if self.buffer:
                return self.buffer.popleft()
            if self.closed or not self.follow:
                raise StopAsyncIteration
            self._wake.clear()
            await self._wake.wait()

    def close(self) -> None:
        self.closed = True
        self._wake.set()
        if self in self.hub.subscriptions:
            self.hub.subscriptions.remove(self)


class RecordingHub:
    def __init__(self, boot_id: str = "testboot", follow: bool = False) -> None:
        self.boot_id = boot_id
        self.follow = follow
        self.events: list[tuple[str, dict]] = []
        self.history: list[ServerSentEvent] = []
        self.subscriptions: list[RecordingSubscription] = []
        self.subscribe_calls: list[str | None] = []
        self.snapshot_provider: Callable[[], dict] | None = None
        self.closed_all = 0
        self._seq = 0

    def set_snapshot_provider(self, fn: Callable[[], dict]) -> None:
        self.snapshot_provider = fn

    def _sse(self, event: str, payload: dict, event_id: str | None) -> ServerSentEvent:
        raw = json.dumps(clean_json(payload), allow_nan=False, separators=(",", ":"))
        return ServerSentEvent(raw_data=raw, event=event, id=event_id)

    def publish(self, event: str, payload: dict) -> str | None:
        event_id = None
        if event in RELIABLE_EVENTS:
            self._seq += 1
            event_id = f"{self.boot_id}:{self._seq}"
        sse = self._sse(event, payload, event_id)  # serialization must succeed for every payload
        self.events.append((event, payload))
        self.history.append(sse)
        for sub in list(self.subscriptions):
            sub.push(sse)
        return event_id

    def subscribe(self, last_event_id: str | None = None) -> RecordingSubscription:
        self.subscribe_calls.append(last_event_id)
        ids = [e.id for e in self.history]
        if last_event_id is not None and last_event_id in ids:
            start = ids.index(last_event_id) + 1
            initial = [e for e in self.history[start:] if e.id is not None]
        else:
            snap = self.snapshot_provider() if self.snapshot_provider else {"boot_id": self.boot_id}
            initial = [self._sse("snapshot", snap, None)]
        sub = RecordingSubscription(self, initial, self.follow)
        self.subscriptions.append(sub)
        return sub

    def close_all(self) -> None:
        self.closed_all += 1
        for sub in list(self.subscriptions):
            sub.close()

    def stats(self) -> dict:
        return {"clients": len(self.subscriptions), "published": len(self.events), "dropped_lossy": 0,
                "resyncs": 0, "tx_throttled": 0}

    # test helpers
    def of(self, event: str) -> list[dict]:
        return [p for e, p in self.events if e == event]


class RecordingMonitor:
    def __init__(self) -> None:
        self.resets: list[dict] = []
        self.observations: list[dict] = []
        self.http: list[tuple[str, float]] = []
        self.ran = False

    def reset(self, *, run_id: str, model_meta: dict, reason: str) -> None:
        self.resets.append({"run_id": run_id, "model_id": model_meta.get("model_id"), "reason": reason})

    def observe(
        self,
        *,
        p: Any,
        X: Any,
        n_alerts: int,
        n_ood: int,
        service_ms_total: float,
        batch: bool,
        n_audits: int = 0,
        event_time: Any = None,
        alert_mask: Any = None,
        ood_mask: Any = None,
    ) -> None:
        """Contract arguments plus the optional per-row extras the real Monitor accepts."""
        self.observations.append(
            {"p": p, "X": X, "n_alerts": n_alerts, "n_ood": n_ood, "service_ms_total": service_ms_total, "batch": batch,
             "n_audits": n_audits, "event_time": event_time, "alert_mask": alert_mask, "ood_mask": ood_mask}
        )

    def observe_http(self, path: str, ms: float) -> None:
        self.http.append((path, ms))

    def stats(self) -> dict:
        return {"run_id": self.resets[-1]["run_id"] if self.resets else None,
                "n_scored": sum(len(o["p"]) for o in self.observations)}

    def drift_state(self) -> dict:
        return {"n": 0, "score_psi": None, "psi_state": "INSUFFICIENT"}

    def check(self) -> list[dict]:
        return []

    async def run(self, stop: asyncio.Event) -> None:
        self.ran = True
        await stop.wait()


class FakeReplay:
    """A ReplayController stand-in with a settable state."""

    def __init__(self, state: str = "idle") -> None:
        self.state = state
        self.calls: list[tuple[str, dict]] = []

    def status(self) -> dict:
        return {"state": self.state, "run_id": None, "dataset": None, "split": None, "day": None, "speed": None,
                "sent": 0, "total": 0, "alerts": 0, "lag_s": 0.0, "event_time": None, "oracle": False,
                "oracle_resolved": 0, "started_at": None}

    async def start(self, **kwargs: Any) -> dict:
        self.calls.append(("start", kwargs))
        self.state = "running"
        return self.status()

    def pause(self) -> dict:
        self.calls.append(("pause", {}))
        self.state = "paused"
        return self.status()

    def resume(self) -> dict:
        self.calls.append(("resume", {}))
        self.state = "running"
        return self.status()

    async def stop(self) -> dict:
        self.calls.append(("stop", {}))
        self.state = "stopped"
        return self.status()

    def set_speed(self, speed: float) -> dict:
        self.calls.append(("speed", {"speed": speed}))
        return self.status()


# ------------------------------------------------------------------------------------ live helpers
def config_with(cfg: Config, overrides: dict[str, Any]) -> Config:
    """``cfg`` with dotted-key overrides of scalar settings, e.g. ``{"sse.ring": 8, "monitor.snapshot_s": 0.2}``."""
    sections: dict[str, dict[str, Any]] = {}
    for dotted, value in overrides.items():
        section, _, key = dotted.partition(".")
        if not key or not hasattr(getattr(cfg, section), key):
            raise KeyError(f"unknown config key {dotted!r}")
        sections.setdefault(section, {})[key] = value
    return cfg.replace(**{name: dataclasses.replace(getattr(cfg, name), **kv) for name, kv in sections.items()})


def strict_json(raw: str) -> Any:
    """``json.loads`` that rejects NaN/Infinity (what a browser's ``JSON.parse`` accepts)."""

    def bad(constant: str) -> Any:
        raise ValueError(f"non-standard JSON constant {constant}")

    return json.loads(raw, parse_constant=bad)


@dataclass
class SseEvent:
    """One SSE frame as a client received it."""

    event: str | None
    id: str | None
    data: Any
    t_recv: float  # time.time() when the frame was complete


class SseRecorder:
    """Async SSE client for ``GET /v1/stream`` on a live server (``async with SseRecorder(url) as sse``).

    Frames are parsed strictly and appended to ``events``; ``ended`` is set when the server closes the stream
    and ``error`` holds a transport error, if any. Leaving the ``async with`` block disconnects.
    """

    def __init__(self, base_url: str, *, last_event_id: str | None = None, path: str = "/v1/stream",
                 timeout: float = 30.0) -> None:
        self.url = base_url.rstrip("/") + path
        self.headers = {"Accept": "text/event-stream"}
        if last_event_id is not None:
            self.headers["Last-Event-ID"] = last_event_id
        self.timeout = timeout
        self.events: list[SseEvent] = []
        self.status_code: int | None = None
        self.content_type: str | None = None
        self.ended = asyncio.Event()
        self.error: BaseException | None = None
        self._changed = asyncio.Event()
        self._connected = asyncio.Event()
        self._task: asyncio.Task | None = None

    async def __aenter__(self) -> "SseRecorder":
        self._task = asyncio.create_task(self._run())
        await asyncio.wait_for(self._connected.wait(), self.timeout)
        if self.error is not None:
            raise self.error
        return self

    async def __aexit__(self, *exc: object) -> None:
        await self.close()

    async def close(self) -> None:
        """Disconnect (idempotent)."""
        if self._task is not None and not self._task.done():
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass

    async def _run(self) -> None:
        try:
            async with httpx.AsyncClient(timeout=httpx.Timeout(self.timeout, read=None)) as client:
                async with client.stream("GET", self.url, headers=self.headers) as resp:
                    self.status_code = resp.status_code
                    self.content_type = resp.headers.get("content-type")
                    self._connected.set()
                    frame: dict[str, str] = {}
                    async for line in resp.aiter_lines():
                        if line == "":
                            if "data" in frame:
                                self.events.append(SseEvent(frame.get("event"), frame.get("id"),
                                                            strict_json(frame["data"]), time.time()))
                                self._changed.set()
                            frame = {}
                        elif not line.startswith(":"):
                            key, _, value = line.partition(":")
                            frame[key] = value[1:] if value.startswith(" ") else value
        except (httpx.HTTPError, ValueError) as exc:
            self.error = exc
        finally:
            self._connected.set()
            self.ended.set()
            self._changed.set()

    # queries
    def of(self, event: str) -> list[SseEvent]:
        """Received events of one type, in order."""
        return [e for e in self.events if e.event == event]

    def reliable(self) -> list[SseEvent]:
        """Received events that carry an id (the reliable ones), in order."""
        return [e for e in self.events if e.id is not None]

    async def wait_for(self, pred: Callable[[SseEvent], bool], timeout: float = 5.0, *, start: int = 0) -> SseEvent:
        """The first event (from index ``start``) matching ``pred``, waiting up to ``timeout`` s for it."""
        deadline = time.monotonic() + timeout
        i = start
        while True:
            while i < len(self.events):
                if pred(self.events[i]):
                    return self.events[i]
                i += 1
            if self.ended.is_set():
                raise AssertionError(f"stream ended ({self.error!r}) without a matching event; got "
                                     f"{[e.event for e in self.events]}")
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise AssertionError(f"no matching event within {timeout} s; got {[e.event for e in self.events]}")
            self._changed.clear()
            try:
                await asyncio.wait_for(self._changed.wait(), remaining)
            except TimeoutError:
                pass

    async def wait_count(self, pred: Callable[[SseEvent], bool], n: int, timeout: float = 5.0) -> list[SseEvent]:
        """Wait until ``n`` received events match ``pred``; returns them."""
        deadline = time.monotonic() + timeout
        while True:
            hits = [e for e in self.events if pred(e)]
            if len(hits) >= n:
                return hits
            remaining = deadline - time.monotonic()
            if remaining <= 0 or self.ended.is_set():
                raise AssertionError(f"{len(hits)} of {n} matching events (ended={self.ended.is_set()}); "
                                     f"got {[e.event for e in self.events]}")
            self._changed.clear()
            try:
                await asyncio.wait_for(self._changed.wait(), remaining)
            except TimeoutError:
                pass
