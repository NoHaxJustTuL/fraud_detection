"""loadtest against a real uvicorn (synthetic model, port 0), plus the report helpers."""

from __future__ import annotations

import asyncio
import itertools
import math

import httpx
import numpy as np
from fakes import RecordingHub, RecordingMonitor, RecordingWriter

from fraudrt.commands.replay import loadtest_ok
from fraudrt.replay.loadtest import unique_payload, run_loadtest
from fraudrt.replay.report import LOGGED_LABEL, dist, latency_comparison
from fraudrt.serving.schemas import TX_ID_PATTERN
from fraudrt.serving.server import run_server_in_thread


def test_loadtest_scores_fresh_ids(tmp_config, make_tx):
    writer = RecordingWriter()
    handle = run_server_in_thread(tmp_config, writer=writer, hub=RecordingHub(), monitor=RecordingMonitor(),
                                  start_background=False, replay=None)
    try:
        payloads = [make_tx(i) for i in range(20)]
        result = asyncio.run(run_loadtest(payloads, base_url=handle.url, concurrency=4, duration_s=0.5))
    finally:
        handle.stop()
    assert result["requests"] > 20 and result["statuses"] == {"200": result["requests"]}
    assert result["throughput_tps"] > 0 and result["client_ms"]["n"] == result["service_time_ms"]["n"] == result["requests"]
    rows = writer.rows("scored_tx")
    assert len(rows) == result["requests"] and len({r["transaction_id"] for r in rows}) == len(rows)  # every request scored
    assert result["service_time_ms"]["p50"] <= result["client_ms"]["p50"]


def test_transport_errors_fail_the_loadtest():
    n = itertools.count()

    def flaky(request: httpx.Request) -> httpx.Response:
        if next(n) % 3 == 0:
            raise httpx.ReadError("reset", request=request)
        return httpx.Response(200, json={"service_time_ms": 0.1})

    async def run(handler) -> dict:
        async with httpx.AsyncClient(base_url="http://t", transport=httpx.MockTransport(handler)) as c:
            return await run_loadtest([{"transaction_id": "a"}], client=c, concurrency=2, duration_s=0.05)

    bad = asyncio.run(run(flaky))
    assert bad["statuses"] == {"200": bad["requests"]} and bad["transport_errors"] and not loadtest_ok(bad)
    assert loadtest_ok(asyncio.run(run(lambda r: httpx.Response(200, json={"service_time_ms": 0.1}))))


def test_unique_payload_ids_stay_valid():
    import re

    base = {"transaction_id": "X" * 64, "amount": 1.0}
    ids = [unique_payload(base, k)["transaction_id"] for k in (0, 7, 999_999_999)]
    assert len(set(ids)) == 3 and all(re.fullmatch(TX_ID_PATTERN.strip("^$"), t) and len(t) <= 64 for t in ids)
    assert base["transaction_id"] == "X" * 64  # not mutated


def test_dist_and_latency_table():
    d = dist(np.array([1.0, 2.0, 3.0, math.nan, math.inf]))
    assert d["n"] == 3 and d["mean"] == 2.0 and d["p50"] == 2.0 and d["max"] == 3.0
    assert dist([])["n"] == 0 and dist([])["p95"] is None
    rows = latency_comparison({"latency": {"service_time_ms": d}}, {"label": LOGGED_LABEL, "mean": 372.0, "p95": 449.0})
    assert rows[0]["p50"] == 2.0 and rows[-1]["metric"] == LOGGED_LABEL and rows[-1]["mean"] == 372.0
    assert "provenance unverified" in LOGGED_LABEL
