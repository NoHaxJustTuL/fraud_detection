"""Replaying to a running server over HTTP (the ``fraudrt replay`` CLI, ``record-run`` and the e2e test).

* :func:`open_remote_run` / :func:`current_remote_run`: ``POST /v1/runs`` (a fresh idempotency scope, monitor
  windows and KPIs) or ``GET /v1/runs/current`` (``--run current``: a resend is answered from the cache).
* :func:`http_replay`: an :class:`~fraudrt.replay.engine.ReplayEngine` on an
  :class:`~fraudrt.replay.sinks.HttpSink`, with the oracle resolving over ``POST /v1/alerts/{id}/resolve``.
* :class:`SseListener`: a ``GET /v1/stream`` client in its own thread that timestamps every event on receipt,
  for the decision -> dashboard latency (``decided_at`` of an ``alert`` event -> receipt). It runs in a thread
  so the sender's event loop cannot delay a receipt.
"""

from __future__ import annotations

import json
import logging
import math
import threading
import time
from dataclasses import dataclass
from typing import Any

import httpx
import numpy as np

from fraudrt.replay.engine import ReplayEngine, StatusCallback
from fraudrt.replay.oracle import HttpResolver, Oracle, Resolver
from fraudrt.replay.sinks import SINGLE, HttpSink
from fraudrt.replay.sources import ReplaySource

log = logging.getLogger(__name__)


class RemoteError(RuntimeError):
    """The server refused a control request (e.g. 409 while an in-process replay runs)."""


async def open_remote_run(
    client: httpx.AsyncClient, *, dataset: str, split: str | None, speed: float, label: str, kind: str = "replay",
    day: str | None = None,
) -> dict:
    """``POST /v1/runs``; returns the run row. Max speed is sent as ``speed: null``."""
    body = {"kind": kind, "dataset": dataset, "split": split, "day": day, "speed": None if math.isinf(speed) else speed,
            "label": label}
    resp = await client.post("/v1/runs", json=body)
    if resp.status_code != 201:
        raise RemoteError(f"POST /v1/runs -> {resp.status_code}: {resp.text[:300]}")
    return resp.json()


async def current_remote_run(client: httpx.AsyncClient) -> dict:
    """``GET /v1/runs/current``."""
    resp = await client.get("/v1/runs/current")
    if resp.status_code != 200:
        raise RemoteError(f"GET /v1/runs/current -> {resp.status_code}: {resp.text[:300]}")
    return resp.json()


async def http_replay(
    client: httpx.AsyncClient,
    source: ReplaySource,
    *,
    mode: str = SINGLE,
    speed: float,
    batch_max: int,
    batch_interval_ms: float,
    run_id: str | None,
    oracle_delay_event_s: float | None = None,
    fallback_resolver: Resolver | None = None,
    on_status: StatusCallback | None = None,
    max_retries: int = 8,
) -> tuple[ReplayEngine, HttpResolver | None]:
    """Replay ``source`` through an HttpSink on ``client``; the oracle is on when ``oracle_delay_event_s`` is
    given. Returns the finished engine and the oracle's resolver (its ``gap`` says if HTTP could not record
    ``actor=oracle``)."""
    sink = HttpSink(client=client, mode=mode, max_retries=max_retries)
    resolver = oracle = None
    if oracle_delay_event_s is not None:
        resolver = HttpResolver(client, fallback=fallback_resolver)
        oracle = Oracle(resolver, oracle_delay_event_s)
    engine = ReplayEngine(source, sink, speed=speed, batch_max=batch_max, batch_interval_ms=batch_interval_ms,
                          oracle=oracle, on_status=on_status, run_id=run_id)
    await engine.run()
    return engine, resolver


@dataclass(slots=True)
class SseEvent:
    """One received SSE event (``data`` parsed as JSON when possible)."""

    event: str
    id: str | None
    data: Any
    received_at: float  # time.time() on receipt


class SseListener:
    """``GET /v1/stream`` in a daemon thread; keeps every event with its receipt time."""

    def __init__(self, base_url: str, *, connect_timeout_s: float = 5.0) -> None:
        self.url = base_url.rstrip("/") + "/v1/stream"
        self.connect_timeout_s = connect_timeout_s
        self.events: list[SseEvent] = []
        self.error: str | None = None
        self._lock = threading.Lock()
        self._ready = threading.Event()
        self._stop = threading.Event()
        self._client: httpx.Client | None = None
        self._thread = threading.Thread(target=self._run, name="fraudrt-sse-listener", daemon=True)

    def start(self, wait_s: float = 5.0) -> "SseListener":
        """Connect and wait until the first event (the snapshot) arrived."""
        self._thread.start()
        if not self._ready.wait(wait_s):
            raise TimeoutError(f"no SSE event from {self.url} within {wait_s} s ({self.error or 'no error'})")
        return self

    def stop(self, timeout_s: float = 3.0) -> None:
        """Disconnect and join the thread."""
        self._stop.set()
        client = self._client
        if client is not None:
            try:
                client.close()
            except Exception:  # noqa: BLE001 - closing a stream another thread reads from may raise
                pass
        self._thread.join(timeout_s)

    def _run(self) -> None:
        timeout = httpx.Timeout(connect=self.connect_timeout_s, read=None, write=5.0, pool=5.0)
        try:
            with httpx.Client(timeout=timeout) as client:
                self._client = client
                with client.stream("GET", self.url, headers={"Accept": "text/event-stream"}) as resp:
                    event, eid, data = "message", None, []
                    for line in resp.iter_lines():
                        if self._stop.is_set():
                            break
                        if not line:
                            if data:
                                self._dispatch(event, eid, "\n".join(data))
                            event, eid, data = "message", None, []
                        elif line.startswith(":"):
                            continue
                        else:
                            name, _, value = line.partition(":")
                            value = value[1:] if value.startswith(" ") else value
                            if name == "event":
                                event = value
                            elif name == "data":
                                data.append(value)
                            elif name == "id":
                                eid = value
        except Exception as exc:  # noqa: BLE001 - the stream ends on server shutdown or stop()
            if not self._stop.is_set():
                self.error = f"{type(exc).__name__}: {exc}"
        finally:
            self._ready.set()

    def _dispatch(self, event: str, eid: str | None, raw: str) -> None:
        at = time.time()
        try:
            data = json.loads(raw)
        except ValueError:
            data = raw
        with self._lock:
            self.events.append(SseEvent(event, eid, data, at))
        self._ready.set()

    def of(self, event: str, run_id: str | None = None) -> list[SseEvent]:
        """Received events of one type (optionally of one run)."""
        with self._lock:
            evs = [e for e in self.events if e.event == event]
        if run_id is not None:
            evs = [e for e in evs if isinstance(e.data, dict) and e.data.get("run_id") == run_id]
        return evs

    def decision_to_receipt_ms(self, run_id: str | None = None) -> np.ndarray:
        """``alert`` events: receipt time - ``decided_at``, in ms."""
        return np.array(
            [(e.received_at - float(e.data["decided_at"])) * 1000.0 for e in self.of("alert", run_id)
             if isinstance(e.data, dict) and e.data.get("decided_at") is not None],
            dtype=np.float64,
        )

    def counts(self) -> dict[str, int]:
        """Events received per type."""
        with self._lock:
            out: dict[str, int] = {}
            for e in self.events:
                out[e.event] = out.get(e.event, 0) + 1
            return out
