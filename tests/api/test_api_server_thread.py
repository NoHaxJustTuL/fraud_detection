"""run_server_in_thread: a real uvicorn on port 0 (no data needed), stopped via should_exit."""

from __future__ import annotations

import json
import threading
import time

import httpx
from fakes import RecordingHub, RecordingMonitor, RecordingWriter

from fraudrt.serving.server import run_server_in_thread


def test_server_in_thread_serves_and_stops(tmp_config, make_tx):
    writer, monitor = RecordingWriter(), RecordingMonitor()
    hub = RecordingHub(follow=True)  # subscriptions stay open until closed, like the real hub
    handle = run_server_in_thread(tmp_config, writer=writer, hub=hub, monitor=monitor, start_background=False, replay=None)
    try:
        assert handle.port > 0 and handle.url == f"http://127.0.0.1:{handle.port}"
        with httpx.Client(base_url=handle.url, timeout=5.0) as http:
            assert http.get("/healthz").json()["status"] == "ok"
            r = http.post("/v1/score", content=json.dumps(make_tx(0)), headers={"Content-Type": "application/json"})
            assert r.status_code == 200 and r.json()["decision"] in ("ALLOW", "REVIEW", "BLOCK")
            nan = json.dumps(make_tx(1, v1=float("nan")))
            assert http.post("/v1/score", content=nan, headers={"Content-Type": "application/json"}).status_code == 422

        received: list[str] = []

        def listen() -> None:
            with httpx.stream("GET", f"{handle.url}/v1/stream", timeout=10.0) as resp:
                for line in resp.iter_lines():
                    received.append(line)

        listener = threading.Thread(target=listen, daemon=True)
        listener.start()
        deadline = time.monotonic() + 5.0
        while not any(line.startswith("event: snapshot") for line in received) and time.monotonic() < deadline:
            time.sleep(0.01)
        assert any(line.startswith("event: snapshot") for line in received)
    finally:
        t0 = time.monotonic()
        handle.stop(timeout=5.0)
        stop_s = time.monotonic() - t0
    assert not handle.thread.is_alive()
    assert stop_s < 3.0, f"stop took {stop_s:.2f} s with an SSE client attached"
    listener.join(timeout=2.0)
    assert not listener.is_alive()
    assert writer.closed and hub.closed_all >= 1
