"""``fraudrt loadtest``: N concurrent clients posting single transactions for S seconds (httpx AsyncClient).

Every request carries a fresh transaction id (``<id>.L<k>``) so each one is scored (a repeated id would be
answered from the idempotency cache, which is not what a load test should measure). Reported: requests and
statuses, throughput (200 responses per wall second), client latency percentiles (loopback, including
client-side queueing at high concurrency) and ``service_time_ms`` percentiles from the responses.
"""

from __future__ import annotations

import asyncio
import itertools
import math
import time
from collections import Counter

import httpx
import numpy as np

from fraudrt.replay.report import dist
from fraudrt.replay.sinks import SCORE_PATH, USER_AGENT

LOADTEST_ID_SEP = ".L"


def unique_payload(base: dict, k: int) -> dict:
    """``base`` with transaction id ``<id>.L<k>`` (within the 64-character id limit)."""
    tid = f"{base['transaction_id'][: 64 - len(LOADTEST_ID_SEP) - 9]}{LOADTEST_ID_SEP}{k}"
    return {**base, "transaction_id": tid}


async def run_loadtest(
    payloads: list[dict],
    *,
    base_url: str | None = None,
    client: httpx.AsyncClient | None = None,
    concurrency: int = 8,
    duration_s: float = 10.0,
    timeout_s: float = 10.0,
) -> dict:
    """Run the load test; returns ``{"requests", "statuses", "throughput_tps", "client_ms", "service_time_ms", ...}``."""
    if not payloads:
        raise ValueError("no payloads")
    if concurrency < 1 or not (duration_s > 0) or math.isinf(duration_s):
        raise ValueError("concurrency must be >= 1 and duration a finite number > 0")
    own = client is None
    if client is None:
        if base_url is None:
            raise ValueError("base_url or client is required")
        limits = httpx.Limits(max_connections=concurrency, max_keepalive_connections=concurrency)
        client = httpx.AsyncClient(base_url=base_url, timeout=timeout_s, limits=limits, headers={"User-Agent": USER_AGENT})
    counter = itertools.count()
    statuses: Counter[str] = Counter()
    client_ms: list[float] = []
    service_ms: list[float] = []
    errors: Counter[str] = Counter()
    t0 = time.perf_counter()
    deadline = t0 + duration_s

    async def worker() -> None:
        while time.perf_counter() < deadline:
            k = next(counter)
            body = unique_payload(payloads[k % len(payloads)], k)
            t = time.perf_counter()
            try:
                resp = await client.post(SCORE_PATH, json=body)
            except httpx.TransportError as exc:
                errors[type(exc).__name__] += 1
                continue
            ms = (time.perf_counter() - t) * 1000.0
            statuses[str(resp.status_code)] += 1
            if resp.status_code == 200:
                client_ms.append(ms)
                service_ms.append(float(resp.json()["service_time_ms"]))

    try:
        await asyncio.gather(*(worker() for _ in range(concurrency)))
    finally:
        if own:
            await client.aclose()
    wall = time.perf_counter() - t0
    ok = statuses.get("200", 0)
    return {
        "concurrency": concurrency,
        "duration_s": duration_s,
        "wall_s": wall,
        "requests": sum(statuses.values()),
        "statuses": dict(statuses),
        "transport_errors": dict(errors),
        "throughput_tps": ok / wall if wall else None,
        "client_ms": dist(np.asarray(client_ms)),
        "service_time_ms": dist(np.asarray(service_ms)),
    }
