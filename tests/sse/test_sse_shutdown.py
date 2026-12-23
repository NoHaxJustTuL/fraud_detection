"""Shutdown with the dashboard open (M9): ``FraudServer`` ends the SSE streams on exit, so uvicorn's graceful
shutdown does not wait ``timeout_graceful_shutdown`` for them; the writer drains in the lifespan shutdown and
the session run is closed in SQLite; ``fraudrt serve`` exits with code 0 on Ctrl-C (SIGINT).
"""

from __future__ import annotations

import asyncio
import json
import os
import re
import signal
import sqlite3
import subprocess
import sys
import threading
import time
from pathlib import Path

import anyio
import httpx
import pytest
from fakes import SseRecorder
from helpers import PROJECT_ROOT

from fraudrt.serving.server import FraudServer

H = {"Content-Type": "application/json"}
URL_LINE = re.compile(r"fraudrt dashboard: (http://127\.0\.0\.1:(\d+))/dashboard/")


def db_rows(db: Path, sql: str) -> list[dict]:
    conn = sqlite3.connect(f"{db.resolve().as_uri()}?mode=ro", uri=True)
    try:
        conn.row_factory = sqlite3.Row
        return [dict(r) for r in conn.execute(sql)]
    finally:
        conn.close()


@pytest.mark.anyio
async def test_handle_exit_closes_streams_and_stops_fast(live_server, make_tx, tmp_config):
    h = live_server()
    assert isinstance(h.server, FraudServer)
    async with SseRecorder(h.url) as a, SseRecorder(h.url) as b, httpx.AsyncClient(base_url=h.url) as http:
        await a.wait_for(lambda e: e.event == "snapshot")
        await b.wait_for(lambda e: e.event == "snapshot")
        assert (await http.post("/v1/score", content=json.dumps(make_tx(0)), headers=H)).status_code == 200
        t0 = time.monotonic()
        h.server.handle_exit(signal.SIGINT, None)  # what Ctrl-C calls (here from a non-main thread: no re-raise)
        await anyio.to_thread.run_sync(h.thread.join, 5.0)
        elapsed = time.monotonic() - t0
        await asyncio.wait_for(a.ended.wait(), 1.0)
        await asyncio.wait_for(b.ended.wait(), 1.0)
    assert not h.thread.is_alive() and elapsed < 1.5, f"shutdown took {elapsed:.2f} s with 2 SSE clients"
    ctx = h.app.state.ctx
    assert ctx.hub.closed and ctx.hub.stats()["clients"] == 0 and not ctx.writer.accepting
    db = Path(tmp_config.paths.db)
    [run] = db_rows(db, "SELECT * FROM runs")
    assert run["kind"] == "session" and run["closed_at"] is not None
    assert len(db_rows(db, "SELECT * FROM scored_tx")) == 1


def start_serve(tmp_path: Path, models_dir: Path) -> tuple[subprocess.Popen, list[str], str, Path]:
    """``fraudrt serve --port 0`` on the synthetic model with a scratch DB; returns (proc, output lines, url, db)."""
    db = tmp_path / "serve" / "fraudrt.sqlite"
    cmd = [sys.executable, "-m", "fraudrt.cli", "serve", "--port", "0", "--models-dir", str(models_dir),
           "--model", "synthetic-latest", "--db", str(db)]
    proc = subprocess.Popen(cmd, cwd=PROJECT_ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                            env={**os.environ, "PYTHONUNBUFFERED": "1"})
    lines: list[str] = []
    found = threading.Event()
    url: list[str] = []

    def pump() -> None:
        for line in proc.stdout:  # type: ignore[union-attr]
            lines.append(line.rstrip("\n"))
            m = URL_LINE.search(line)
            if m and not url:
                url.append(m.group(1))
                found.set()

    threading.Thread(target=pump, daemon=True).start()
    if not found.wait(60.0):
        proc.kill()
        raise AssertionError("fraudrt serve did not print its dashboard URL:\n" + "\n".join(lines))
    return proc, lines, url[0], db


@pytest.mark.anyio
@pytest.mark.parametrize("sig, codes", [(signal.SIGINT, (0,)), (signal.SIGTERM, (0, -signal.SIGTERM))])
async def test_fraudrt_serve_exits_cleanly_with_the_dashboard_open(tmp_path, synthetic_models_dir, make_tx, sig, codes):
    proc, lines, url, db = start_serve(tmp_path, synthetic_models_dir)
    try:
        async with SseRecorder(url) as sse, httpx.AsyncClient(base_url=url, timeout=10) as http:
            snap = await sse.wait_for(lambda e: e.event == "snapshot", timeout=10)
            assert snap.data["model"]["dataset"] == "synthetic"
            assert (await http.get("/readyz")).status_code == 200
            body = (await http.post("/v1/score", content=json.dumps(make_tx(0)), headers=H)).json()
            await sse.wait_for(lambda e: e.event == "tx")
            t0 = time.monotonic()
            proc.send_signal(sig)
            rc = await anyio.to_thread.run_sync(proc.wait, 10.0)
            elapsed = time.monotonic() - t0
            await asyncio.wait_for(sse.ended.wait(), 1.0)
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(5)
    out = "\n".join(lines)
    assert rc in codes, out
    assert elapsed <= 3.0, f"exit took {elapsed:.2f} s:\n{out}"
    assert "Traceback" not in out and "timeout graceful shutdown exceeded" not in out, out
    [run] = db_rows(db, "SELECT * FROM runs")
    assert run["kind"] == "session" and run["closed_at"] is not None and run["model_id"] == body["model_id"]
    [row] = db_rows(db, "SELECT * FROM scored_tx")
    assert row["transaction_id"] == body["transaction_id"] and row["risk"] == body["risk"]
    assert [e["event"] for e in db_rows(db, "SELECT event FROM model_events")] == ["load"]


def test_serving_never_imports_torch_or_xgboost(tmp_config):
    """``fraudrt serve``'s import path (CLI, app with every component, uvicorn server) stays free of torch/xgboost."""
    code = (
        "import sys\n"
        "from fraudrt.cli import build_parser\n"
        "from fraudrt.config import load_config\n"
        "from fraudrt.serving.server import build_server, FraudServer\n"
        "from fraudrt.serving.app import create_app\n"
        "build_parser()\n"
        f"cfg = load_config(overrides={{'paths.models': {str(tmp_config.paths.models)!r}, 'server.model': 'synthetic-latest'}})\n"
        "app = create_app(cfg)\n"
        "assert app.state.ctx.registry.active is not None\n"
        "server = build_server(app, cfg, host='127.0.0.1', port=0)\n"
        "assert isinstance(server, FraudServer) and server.config.workers == 1 and not server.config.reload\n"
        "assert server.config.timeout_graceful_shutdown == 3\n"
        "bad = sorted(m for m in sys.modules if m.split('.')[0] in ('torch', 'xgboost', 'tensorflow'))\n"
        "assert not bad, bad\n"
    )
    r = subprocess.run([sys.executable, "-c", code], cwd=PROJECT_ROOT, capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, r.stderr


def test_forced_exit_still_closes_the_run_and_drains_the_writer(tmp_config, make_tx):
    """A second Ctrl-C makes uvicorn skip the graceful shutdown (``force_exit``): the lifespan cleanup still runs
    when asyncio cancels it, and an ``atexit`` backstop would close the run otherwise; nothing queued is lost."""
    db = Path(tmp_config.paths.db)
    code = (
        "import threading, time\n"
        "import httpx\n"
        "from fraudrt.config import load_config\n"
        "from fraudrt.serving.app import create_app\n"
        "from fraudrt.serving.server import build_server, bound_port\n"
        f"cfg = load_config(overrides={{'paths.models': {str(tmp_config.paths.models)!r}, 'paths.db': {str(db)!r},"
        " 'server.model': 'synthetic-latest'})\n"
        "app = create_app(cfg)\n"
        "server = build_server(app, cfg, host='127.0.0.1', port=0, log_level='critical')\n"
        "def drive():\n"
        "    while not server.started:\n"
        "        time.sleep(0.01)\n"
        "    url = f'http://127.0.0.1:{bound_port(server)}'\n"
        f"    body = {json.dumps(make_tx(0))!r}\n"
        "    assert httpx.post(url + '/v1/score', content=body, headers={'Content-Type': 'application/json'}).status_code == 200\n"
        "    server.force_exit = True\n"
        "    server.should_exit = True\n"
        "threading.Thread(target=drive, daemon=True).start()\n"
        "server.run()\n"
    )
    r = subprocess.run([sys.executable, "-c", code], cwd=PROJECT_ROOT, capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, r.stderr
    [run] = db_rows(db, "SELECT * FROM runs")
    assert run["closed_at"] is not None
    assert len(db_rows(db, "SELECT * FROM scored_tx")) == 1
