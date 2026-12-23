"""Replay sinks: where replayed transactions go.

* :class:`InProcessSink` (the dashboard's "Start replay" button): calls ``ctx.scoring.score_items`` on the
  event loop, the same code path as ``POST /v1/score/batch`` (strict validation per item, idempotency, the
  whole pipeline). A 503 (writer not accepting, no model) is retried with backoff until the replay stops.
* :class:`HttpSink` (the CLI) on httpx 0.28 ``AsyncClient``: mode ``single`` sends one ``POST /v1/score``
  per transaction (the latency evidence); mode ``batch`` sends the given items as one
  ``POST /v1/score/batch`` (the engine keeps batches at <= ``replay.batch_max`` per
  ``replay.batch_interval_ms``, so one batch blocks the server loop for only a few ms).

Retries (transport errors, 429/502/503/504) resend the *same* payloads, so the same transaction ids: the
server's per-run idempotency makes that safe, and a cached response (``"cached": true``) after a retry is a
success, not an error. A sink never drops a transaction: it returns one :class:`SendResult` per payload or
raises :class:`SinkError` once its retries are exhausted (the engine then stops and reports where).
"""

from __future__ import annotations

import asyncio
import logging
import time
from dataclasses import dataclass
from typing import Any, Callable, Protocol

import httpx

log = logging.getLogger(__name__)

SINGLE, BATCH = "single", "batch"
MODES: tuple[str, ...] = (SINGLE, BATCH)
RETRY_STATUSES = frozenset({429, 502, 503, 504})
SCORE_PATH, BATCH_PATH = "/v1/score", "/v1/score/batch"
USER_AGENT = "fraudrt-replay"


class SinkError(RuntimeError):
    """The sink could not deliver a transaction after its retries (nothing was skipped)."""


@dataclass(slots=True)
class SendResult:
    """Outcome of one transaction: HTTP-style status, the 200 body, or the error detail."""

    status: int
    body: dict | None = None
    detail: Any = None
    client_ms: float | None = None  # loopback client time (single: the request; batch: request time / n)
    attempts: int = 1

    @property
    def ok(self) -> bool:
        return self.status == 200 and self.body is not None


class Sink(Protocol):
    """What the replay engine needs from a sink."""

    mode: str

    async def send(self, payloads: list[dict]) -> list[SendResult]: ...

    async def aclose(self) -> None: ...


def backoff_delay(attempt: int, base_s: float, max_s: float) -> float:
    """Exponential backoff: ``base_s * 2**attempt`` capped at ``max_s``."""
    return min(max_s, base_s * (2.0 ** attempt))


class InProcessSink:
    """Scores in-process through ``ctx.scoring.score_items`` (synchronous, on the event loop)."""

    def __init__(
        self,
        ctx: Any,
        *,
        mode: str = BATCH,
        backoff_s: float = 0.05,
        backoff_max_s: float = 1.0,
        should_stop: Callable[[], bool] = lambda: False,
    ) -> None:
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}, got {mode!r}")
        self.ctx = ctx
        self.mode = mode
        self.backoff_s = backoff_s
        self.backoff_max_s = backoff_max_s
        self.should_stop = should_stop
        self.retries = 0

    async def send(self, payloads: list[dict]) -> list[SendResult]:
        from fraudrt.serving.errors import ServiceUnavailable

        path = SCORE_PATH if self.mode == SINGLE and len(payloads) == 1 else BATCH_PATH
        attempt = 0
        while True:
            t0 = time.perf_counter()
            try:
                results = self.ctx.scoring.score_items(payloads, t_entry=t0, path=path)
            except ServiceUnavailable as exc:
                if self.should_stop():
                    raise SinkError(f"stopped while the service was unavailable: {exc.detail}") from exc
                self.retries += 1
                await asyncio.sleep(backoff_delay(attempt, self.backoff_s, self.backoff_max_s))
                attempt += 1
                continue
            per_tx = (time.perf_counter() - t0) * 1000.0 / max(1, len(payloads))
            return [
                SendResult(status=r["status"], body=r.get("body"), detail=r.get("detail"), client_ms=per_tx, attempts=attempt + 1)
                for r in results
            ]

    async def aclose(self) -> None:
        return None


class HttpSink:
    """POSTs to a running server with httpx ``AsyncClient`` (``single`` or ``batch`` mode)."""

    def __init__(
        self,
        base_url: str | None = None,
        *,
        mode: str = SINGLE,
        client: httpx.AsyncClient | None = None,
        timeout_s: float = 10.0,
        max_retries: int = 8,
        backoff_s: float = 0.05,
        backoff_max_s: float = 2.0,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}, got {mode!r}")
        if client is None and base_url is None:
            raise ValueError("HttpSink needs base_url or client")
        self.mode = mode
        self._own_client = client is None
        self.client = client or httpx.AsyncClient(
            base_url=base_url, timeout=timeout_s, transport=transport, headers={"User-Agent": USER_AGENT}
        )
        self.max_retries = max_retries
        self.backoff_s = backoff_s
        self.backoff_max_s = backoff_max_s
        self.retries = 0
        self.requests = 0

    async def _post(self, path: str, body: Any) -> tuple[httpx.Response, float, int]:
        """POST with retries; returns (response, client ms of the successful attempt, attempts)."""
        last: str = ""
        for attempt in range(self.max_retries + 1):
            if attempt:
                self.retries += 1
                await asyncio.sleep(backoff_delay(attempt - 1, self.backoff_s, self.backoff_max_s))
            t0 = time.perf_counter()
            try:
                self.requests += 1
                resp = await self.client.post(path, json=body)
            except httpx.TransportError as exc:
                last = f"{type(exc).__name__}: {exc}"
                log.warning("POST %s failed (%s); retrying with the same ids", path, last)
                continue
            ms = (time.perf_counter() - t0) * 1000.0
            if resp.status_code in RETRY_STATUSES:
                last = f"HTTP {resp.status_code}: {resp.text[:200]}"
                log.warning("POST %s -> %d; retrying with the same ids", path, resp.status_code)
                continue
            return resp, ms, attempt + 1
        raise SinkError(f"POST {path} failed after {self.max_retries + 1} attempts ({last})")

    async def send(self, payloads: list[dict]) -> list[SendResult]:
        if self.mode == SINGLE:
            out: list[SendResult] = []
            for p in payloads:
                resp, ms, attempts = await self._post(SCORE_PATH, p)
                data = _json(resp)
                if resp.status_code == 200:
                    out.append(SendResult(200, body=data, client_ms=ms, attempts=attempts))
                else:
                    out.append(SendResult(resp.status_code, detail=_detail(data, resp), client_ms=ms, attempts=attempts))
            return out
        resp, ms, attempts = await self._post(BATCH_PATH, {"items": payloads})
        data = _json(resp)
        per_tx = ms / max(1, len(payloads))
        if resp.status_code != 200 or not isinstance(data, dict) or len(data.get("results", ())) != len(payloads):
            detail = _detail(data, resp)
            return [SendResult(resp.status_code, detail=detail, client_ms=per_tx, attempts=attempts) for _ in payloads]
        return [
            SendResult(r["status"], body=r.get("body"), detail=r.get("detail"), client_ms=per_tx, attempts=attempts)
            for r in data["results"]
        ]

    async def aclose(self) -> None:
        if self._own_client:
            await self.client.aclose()


def _json(resp: httpx.Response) -> Any:
    try:
        return resp.json()
    except ValueError:
        return None


def _detail(data: Any, resp: httpx.Response) -> Any:
    if isinstance(data, dict) and "detail" in data:
        return data["detail"]
    return resp.text[:300]
