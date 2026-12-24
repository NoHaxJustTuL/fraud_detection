"""``fraudrt record-run``: a recorded, reproducible realtime run for the report (notebook 04).

1. Start a real server in a thread (:func:`fraudrt.serving.server.run_server_in_thread`) with the dataset's
   model (``<ds>-latest``) and a fresh, dedicated DB ``var/run_<ds>.sqlite`` (kept for notebook 04).
2. Attach an SSE client (:class:`~fraudrt.replay.remote.SseListener`) that timestamps ``alert`` events.
3. Open a run (``POST /v1/runs``) and replay the slice through ``HttpSink(mode="single")`` (one request per
   transaction, the latency evidence), optionally with the oracle analyst.
4. Wait for the writer to flush, read ``/v1/stats`` and ``/v1/feedback/summary``, query the DB, and check
   online = offline parity on every logged row.
5. A second pass in batch mode (new run, max speed) for the amortized per-transaction time.
6. Write ``reports/metrics/run_<ds>.json``.

All servers, clients and the writer share one process (and its GIL) on one machine; the latency numbers say so.
"""

from __future__ import annotations

import asyncio
import dataclasses
import logging
import math
import platform
import sys
import time
from pathlib import Path
from typing import Any, Callable

import httpx
import numpy as np

from fraudrt.config import Config, canonical_dataset
from fraudrt.replay.engine import ReplayEngine, replay_label
from fraudrt.replay.oracle import threadsafe_resolver
from fraudrt.replay.remote import SseListener, http_replay, open_remote_run
from fraudrt.replay.report import alerts_per_event_hour, dist, logged_response_time, offline_parity, query
from fraudrt.replay.sinks import BATCH, SINGLE
from fraudrt.replay.sources import ReplaySource, load_source, processed_loader

log = logging.getLogger(__name__)

FLUSH_TIMEOUT_S = 120.0


def run_db_path(cfg: Config, dataset: str) -> Path:
    """``var/run_<ds>.sqlite`` (next to the configured service DB)."""
    return Path(cfg.paths.db).parent / f"run_{canonical_dataset(dataset)}.sqlite"


def run_json_path(cfg: Config, dataset: str) -> Path:
    """``reports/metrics/run_<ds>.json``."""
    return Path(cfg.paths.metrics) / f"run_{canonical_dataset(dataset)}.json"


def fresh_db(path: Path) -> None:
    """Delete a previous run DB (and its WAL/SHM files)."""
    for suffix in ("", "-wal", "-shm"):
        Path(f"{path}{suffix}").unlink(missing_ok=True)


def engine_summary(engine: ReplayEngine) -> dict:
    """Counts and client-side latency distributions of one engine pass."""
    st = engine.status()
    ok = engine.status_code == 200
    return {
        "status": st,
        "service_time_ms": dist(engine.service_ms[ok & ~engine.cached]),
        "client_ms": dist(engine.client_ms[ok & ~engine.cached]),
        "lag_s": dist(np.asarray(engine.lags, dtype=np.float64)),
    }


def record_run(
    cfg: Config,
    *,
    dataset: str,
    split: str | None = "test",
    day: str | None = None,
    start: int | None = None,
    limit: int | None = None,
    speed: float = math.inf,
    oracle: bool = True,
    batch_pass: bool = True,
    out_path: Path | None = None,
    db_path: Path | None = None,
    printer: Callable[[str], None] = print,
) -> dict:
    """Run the whole recording (see the module docstring) and write the run JSON; returns it."""
    ds = canonical_dataset(dataset)
    db = Path(db_path) if db_path is not None else run_db_path(cfg, ds)
    out = Path(out_path) if out_path is not None else run_json_path(cfg, ds)
    fresh_db(db)
    model_ref = f"{ds}-latest"
    source = load_source(processed_loader(cfg), dataset=ds, split=split, day=day, start=start, limit=limit)
    run_cfg = cfg.replace(
        paths=dataclasses.replace(cfg.paths, db=db),
        server=dataclasses.replace(cfg.server, model=model_ref, port=0),
        # the monitor's percentiles must cover every request of the run, not its last 10,000
        monitor=dataclasses.replace(cfg.monitor, latency_samples=max(cfg.monitor.latency_samples, len(source))),
    )
    printer(f"record-run: {len(source):,} {ds} transactions ({source.n_frauds} labelled frauds), "
            f"model {model_ref}, DB {db}")

    from fraudrt.serving.server import run_server_in_thread

    handle = run_server_in_thread(run_cfg, port=0, model_ref=model_ref)
    listener = SseListener(handle.url)
    try:
        listener.start()
        report = asyncio.run(_drive(handle, run_cfg, source, speed=speed, oracle=oracle, batch_pass=batch_pass,
                                    listener=listener, db=db, printer=printer))
    finally:
        handle.stop()
        listener.stop()
    report["sse"]["events_received"] = listener.counts()
    from fraudrt.modeling.artifact import dump_json

    dump_json(report, out)
    printer(f"wrote {out}")
    return report


async def _drive(
    handle: Any,
    cfg: Config,
    source: ReplaySource,
    *,
    speed: float,
    oracle: bool,
    batch_pass: bool,
    listener: SseListener,
    db: Path,
    printer: Callable[[str], None],
) -> dict:
    ctx = handle.app.state.ctx
    rcfg = cfg.replay
    ds = source.dataset
    async with httpx.AsyncClient(base_url=handle.url, timeout=30.0, headers={"User-Agent": "fraudrt-record-run"}) as client:
        label = replay_label(ds, source.split, source.day, source.start, source.limit, speed) + " single"
        run = await open_remote_run(client, dataset=ds, split=source.split, speed=speed, label=label, day=source.day)
        run_id = run["run_id"]
        printer(f"run {run_id}: single-request pass ({'max' if math.isinf(speed) else f'{speed:g}x'})")
        t_wall = time.perf_counter()
        engine, resolver = await http_replay(
            client, source, mode=SINGLE, speed=speed, batch_max=rcfg.batch_max, batch_interval_ms=rcfg.batch_interval_ms,
            run_id=run_id, oracle_delay_event_s=rcfg.oracle_delay_event_s if oracle else None,
            fallback_resolver=threadsafe_resolver(ctx), on_status=_progress_printer(printer),
        )
        wall_s = time.perf_counter() - t_wall
        flushed = await asyncio.to_thread(ctx.writer.flush, FLUSH_TIMEOUT_S)
        await asyncio.sleep(0.2)  # let the last SSE alert events arrive
        stats = (await client.get("/v1/stats")).json()
        feedback = (await client.get("/v1/feedback/summary", params={"run_id": run_id})).json()
        single = engine_summary(engine)
        sse_ms = listener.decision_to_receipt_ms(run_id)

        batch: dict | None = None
        if batch_pass:
            blabel = replay_label(ds, source.split, source.day, source.start, source.limit, math.inf) + " batch"
            brun = await open_remote_run(client, dataset=ds, split=source.split, speed=math.inf, label=blabel,
                                         day=source.day)
            printer(f"run {brun['run_id']}: batch pass (<= {rcfg.batch_max} per request, max speed)")
            bt = time.perf_counter()
            bengine, _ = await http_replay(client, source, mode=BATCH, speed=math.inf, batch_max=rcfg.batch_max,
                                           batch_interval_ms=rcfg.batch_interval_ms, run_id=brun["run_id"],
                                           on_status=_progress_printer(printer))
            bwall = time.perf_counter() - bt
            await asyncio.to_thread(ctx.writer.flush, FLUSH_TIMEOUT_S)
            bstats = (await client.get("/v1/stats")).json()
            bsum = engine_summary(bengine)
            batch = {
                "run_id": brun["run_id"],
                "requests": bengine.sends,
                "batch_max": rcfg.batch_max,
                "sent": bengine.sent,
                "statuses": bsum["status"]["statuses"],
                "wall_s": bwall,
                "throughput_tps": bengine.sent / bwall if bwall else None,
                "amortized_service_time_ms_per_tx": bsum["service_time_ms"],
                "amortized_client_ms_per_tx": bsum["client_ms"],
                "monitor_batch_amortized": bstats["monitor"]["latency"].get("batch_amortized"),
                "server_http_batch_ms_per_request": bstats["monitor"]["latency"].get("http_batch"),
                "scored_tx_rows": _count(db, brun["run_id"]),
            }

    monitor = stats["monitor"]
    rows_logged = _count(db, run_id)
    parity = offline_parity(db, cfg, [run_id] + ([batch["run_id"]] if batch else []))
    st = single["status"]
    ht = feedback.get("audit", {}).get("estimate", {})
    decisions_db = {r["decision"]: r["n"] for r in query(db, "SELECT decision, COUNT(*) AS n FROM scored_tx "
                                                            "WHERE run_id = ? GROUP BY decision", (run_id,))}
    alerts_db = {r["kind"]: r["n"] for r in query(db, "SELECT kind, COUNT(*) AS n FROM alerts WHERE run_id = ? "
                                                       "GROUP BY kind", (run_id,))}
    report = {
        "kind": "record-run",
        "created_at": time.time(),
        "run_id": run_id,
        "db": cfg.rel(db),
        "dataset": ds,
        "model_id": stats["model"]["model_id"] if stats.get("model") else None,
        "selection": source.describe(),
        "speed": None if math.isinf(speed) else speed,
        "max_speed": math.isinf(speed),
        "mode": SINGLE,
        "environment": {
            "python": sys.version.split()[0],
            "platform": platform.platform(),
            "machine": platform.machine(),
            "setup": "server (uvicorn, 1 worker), DB writer, SSE listener and the replay client in one process "
                     "on one machine (loopback HTTP); shared GIL",
        },
        "counts": {
            "sent": st["sent"],
            "total": st["total"],
            "statuses": st["statuses"],
            "scored_tx_rows": rows_logged,
            "writer_flushed": bool(flushed) and rows_logged == st["statuses"].get("200", 0),
            "frauds_total": st["frauds_total"],
            "frauds_alerted": st["frauds_alerted"],
            "true_missed_frauds": st["true_missed_frauds"],
        },
        "decisions": decisions_db,
        "alerts_by_kind": alerts_db,
        "alerts_per_1000": (1000.0 * (alerts_db.get("MODEL", 0) + alerts_db.get("OOD", 0)) / rows_logged) if rows_logged else None,
        "expected_alerts_per_1000": (stats.get("model") or {}).get("expected_alerts_per_1000"),
        "latency": {
            "note": "single requests, every request of the run: service_time_ms from the responses, client times from the "
                    "replay client, server_http_ms from the server's monitor",
            "service_time_ms": single["service_time_ms"],
            "server_http_ms": monitor["latency"].get("http"),
            "client_loopback_ms": single["client_ms"],
            "decision_to_sse_ms": dist(sse_ms),
            "monitor_single": monitor["latency"].get("single"),
        },
        "targets_ms": {"service_p95": 2.0, "server_http_p95": 5.0, "client_loopback_p95": 10.0, "decision_to_sse_p95": 50.0},
        "logged_response_time_ms": logged_response_time(cfg),
        "throughput": {
            "wall_s": wall_s,
            "tps": st["sent"] / wall_s if wall_s else None,
            "event_span_s": (source.window[1] - source.window[0]) if source.window else None,
            "effective_speed": ((source.window[1] - source.window[0]) / wall_s) if source.window and wall_s else None,
        },
        "lag": {
            "per_send_s": single["lag_s"],
            "max_s": st["max_lag_s"],
            "gaps_skipped": st["gaps_skipped"],
            "skipped_event_s": st["skipped_event_s"],
            "note": "at max speed there is no schedule, so lag is 0 by definition" if math.isinf(speed) else
                    "wall seconds behind the event-time schedule when each request was sent",
        },
        "alerts_per_event_hour": alerts_per_event_hour(db, run_id),
        "oracle": {
            **(engine.oracle.stats() if engine.oracle else {"enabled": False}),
            "http_gap": resolver.gap if resolver else None,
            "resolved_via": None if resolver is None or resolver.api_supports_actor is None else
                            ("http" if resolver.api_supports_actor else "in-process fallback (API lacks actor)"),
        },
        "feedback": feedback,
        "audit": {
            "ht_estimate_missed_frauds": ht.get("estimate"),
            "ht_se": ht.get("se"),
            "ht_cp_upper_95": ht.get("cp_upper_95"),
            "n_audited": feedback.get("audit", {}).get("selected"),
            "n_resolved": feedback.get("audit", {}).get("resolved"),
            "true_missed_frauds": st["true_missed_frauds"],
            "note": "true count from the held-out replay labels of ALLOW traffic (labels of known frauds only)",
        },
        "parity": parity,
        "sse": {"alert_events": int(sse_ms.size)},
        "server": {"writer": stats.get("writer"), "hub": stats.get("hub"), "scoring": stats.get("scoring"),
                   "drift": _drift_brief(stats.get("drift")), "banners": stats.get("banners")},
        "batch_pass": batch,
    }
    return report


def _count(db: Path, run_id: str) -> int:
    return int(query(db, "SELECT COUNT(*) AS n FROM scored_tx WHERE run_id = ?", (run_id,))[0]["n"])


def _drift_brief(drift: dict | None) -> dict | None:
    if not drift:
        return None
    return {k: drift.get(k) for k in ("n", "score_psi", "psi_state", "alert_rate", "ood_rate")}


def _progress_printer(printer: Callable[[str], None]) -> Callable[[dict, str], None]:
    def show(status: dict, reason: str) -> None:
        printer(format_progress(status))

    return show


def format_progress(st: dict) -> str:
    """One progress line: sent/total, rate, lag, alerts, event time."""
    total = st.get("total") or 0
    pct = 100.0 * st.get("sent", 0) / total if total else 0.0
    tps = st.get("throughput_tps")
    ev = st.get("event_time")
    ev_s = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(ev)) if ev is not None else "-"
    speed = "max" if st.get("max_speed") else f"{st.get('speed'):g}x"
    return (f"[{st.get('state')}] {st.get('sent', 0):,}/{total:,} ({pct:5.1f}%)  "
            f"{(tps or 0):7.1f} tx/s  speed {speed}  lag {st.get('lag_s', 0.0):.2f}s (max {st.get('max_lag_s', 0.0):.2f}s)  "
            f"alerts {st.get('alerts', 0)}  oracle {st.get('oracle_resolved', 0)}  event {ev_s}")
