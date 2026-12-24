"""``fraudrt replay``, ``record-run``, ``report-run`` and ``loadtest``.

* ``replay``: replay a dataset slice over HTTP to a running server (``fraudrt serve``), printing progress and
  lag; ``--run new`` (default) opens a run first, ``--run current`` resends into the current one.
* ``record-run``: start a server in-process with a fresh ``var/run_<ds>.sqlite``, replay with an SSE client
  attached, and write ``reports/metrics/run_<ds>.json`` (see :mod:`fraudrt.replay.record`).
* ``report-run``: single-request latency against the original system's logged ``response_time_ms``;
  ``--check-offline`` recomputes every logged row offline and requires max |diff| = 0; ``--audit-analysis``
  writes ``reports/metrics/audit_sampling.json`` (power table, 10,000-run HT simulation, audit workload; see
  :mod:`fraudrt.replay.audit_report`).
* ``loadtest``: N concurrent clients for S seconds against a running server.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

from fraudrt.config import Config, canonical_dataset

SPLIT_CHOICES = ("train", "val", "test", "all")


def _speed_arg(value: str) -> float:
    from fraudrt.replay.clock import parse_speed

    try:
        speed = parse_speed(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from None
    assert speed is not None
    return speed


def _positive_int(value: str) -> int:
    n = int(value)
    if n < 1:
        raise argparse.ArgumentTypeError(f"must be >= 1, got {n}")
    return n


def _nonnegative_int(value: str) -> int:
    n = int(value)
    if n < 0:
        raise argparse.ArgumentTypeError(f"must be >= 0, got {n}")
    return n


def _add_selection(p: argparse.ArgumentParser, *, speed_default: str) -> None:
    p.add_argument("--dataset", required=True, help="ulb | zenodo_v7 (alias: zenodo)")
    p.add_argument("--split", default="test", choices=SPLIT_CHOICES, help="split to replay (default: test)")
    p.add_argument("--day", default=None, metavar="YYYY-MM-DD", help="only this UTC day (within the split)")
    p.add_argument("--start", type=int, default=None, metavar="N", help="first row (offset within the selection)")
    p.add_argument("--limit", type=_positive_int, default=None, metavar="N", help="number of rows")
    p.add_argument("--speed", type=_speed_arg, default=None, metavar="N|max",
                   help=f"event-time speed factor, or 'max' (default: {speed_default})")


def register(sub: argparse._SubParsersAction) -> None:
    """Add ``replay``, ``record-run``, ``report-run`` and ``loadtest`` to the CLI."""
    r = sub.add_parser(
        "replay",
        help="replay a dataset slice over HTTP to a running server",
        description="Replay processed transactions to a running `fraudrt serve` on their event-time schedule "
        "(720x = 1 day in 2 min). Labels stay on the replay side; --oracle resolves alerts from them "
        "(simulated analyst, actor=oracle).",
    )
    _add_selection(r, speed_default="[replay.speed] for the dataset: zenodo_v7 720, ulb 60")
    r.add_argument("--mode", choices=("single", "batch"), default="single",
                   help="single = one POST /v1/score per transaction; batch = <= batch_max per batch_interval_ms")
    r.add_argument("--url", default=None, help="server base URL (default: http://[server] host:port)")
    r.add_argument("--oracle", action="store_true", help="resolve alerts from the held-out labels after 30 event-minutes")
    r.add_argument("--run", choices=("new", "current"), default="new",
                   help="new = POST /v1/runs first (fresh idempotency scope); current = resend into the current run")
    r.set_defaults(func=cmd_replay)

    rr = sub.add_parser(
        "record-run",
        help="record a realtime run (in-process server, fresh DB) into reports/metrics/run_<ds>.json",
        description="Start a server in-process with the dataset's model and a fresh var/run_<ds>.sqlite, replay "
        "over HTTP (single requests) with an SSE client attached, then a batch-mode pass, and write the run report.",
    )
    _add_selection(rr, speed_default="max")
    rr.add_argument("--oracle", action="store_true", help="simulated analyst resolves alerts from the labels")
    rr.add_argument("--no-batch-pass", action="store_true", help="skip the batch-mode pass")
    rr.add_argument("--out", default=None, help="run JSON path (default: reports/metrics/run_<ds>.json)")
    rr.add_argument("--db", default=None, help="run DB path (default: var/run_<ds>.sqlite; deleted first)")
    rr.set_defaults(func=cmd_record_run)

    rp = sub.add_parser(
        "report-run",
        help="single-request latency vs the logged response_time_ms; --check-offline parity",
        description="Print the recorded single-request latency next to the original system's logged "
        "response_time_ms, and with --check-offline recompute every scored_tx row offline (same artifact) and "
        "report max |diff| of raw score and risk (must be 0) and decision agreement. --audit-analysis runs the "
        "audit-sampling analysis of the report (no server, no data written except its JSON and figures).",
    )
    rp.add_argument("--run-json", default=None, help="run report (default: reports/metrics/run_ulb.json)")
    rp.add_argument("--db", default=None, help="run DB (default: the run JSON's db, else var/run_ulb.sqlite)")
    rp.add_argument("--check-offline", action="store_true", help="recompute every scored_tx row offline")
    rp.add_argument("--json", action="store_true", help="print the result as JSON")
    rp.add_argument("--audit-analysis", action="store_true",
                    help="audit-sampling analysis on the frozen ULB and Zenodo artifacts (power table, simulation over "
                         "--sim-runs run_ids, workload per 1,000, recorded-run check) -> reports/metrics/audit_sampling.json "
                         "and reports/figures/realtime_audit_*.png")
    rp.add_argument("--sim-runs", type=_positive_int, default=10_000, metavar="N",
                    help="run_ids in the audit simulation (default 10000; needs >= 2)")
    rp.add_argument("--exact-runs", type=_nonnegative_int, default=1_000, metavar="N",
                    help="run_ids whose every ALLOW row is hashed (audit counts, CP bound; default 1000)")
    rp.add_argument("--audit-out", default=None, help="audit analysis JSON (default: reports/metrics/audit_sampling.json)")
    rp.set_defaults(func=cmd_report_run)

    lt = sub.add_parser(
        "loadtest",
        help="concurrent single-request load against a running server",
        description="N concurrent httpx clients POST /v1/score with fresh transaction ids for S seconds; "
        "reports throughput and client / service_time_ms percentiles.",
    )
    lt.add_argument("--url", default=None, help="server base URL (default: http://[server] host:port)")
    lt.add_argument("--concurrency", type=_positive_int, default=8, help="concurrent clients (default 8)")
    lt.add_argument("--duration", type=float, default=10.0, help="seconds (default 10)")
    lt.add_argument("--dataset", default=None, help="payload source (default: the active model's dataset)")
    lt.add_argument("--split", default="test", choices=SPLIT_CHOICES, help="payload split (default test)")
    lt.add_argument("--pool", type=_positive_int, default=5000, help="distinct payloads to cycle through (default 5000)")
    lt.add_argument("--run", choices=("new", "current"), default="new",
                    help="new = POST /v1/runs kind=loadtest first (default); current = use the current run")
    lt.add_argument("--out", default=None, help="also write the result JSON here")
    lt.set_defaults(func=cmd_loadtest)


# ------------------------------------------------------------------------------------- replay
def _base_url(cfg: Config, url: str | None) -> str:
    return (url or f"http://{cfg.server.host}:{cfg.server.port}").rstrip("/")


def _split(value: str | None) -> str | None:
    return None if value in (None, "all") else value


def cmd_replay(args: argparse.Namespace, cfg: Config) -> int:
    """``fraudrt replay``: HTTP replay to a running server."""
    import asyncio

    from fraudrt.replay.sources import load_source, processed_loader

    ds = canonical_dataset(args.dataset)
    speed = args.speed if args.speed is not None else cfg.replay.speed_for(ds)
    try:
        source = load_source(processed_loader(cfg), dataset=ds, split=_split(args.split), day=args.day,
                             start=args.start, limit=args.limit)
    except (FileNotFoundError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    return asyncio.run(_replay(args, cfg, source, speed))


async def _replay(args: argparse.Namespace, cfg: Config, source, speed: float) -> int:
    import httpx

    from fraudrt.replay.engine import replay_label, run_mismatch
    from fraudrt.replay.record import format_progress
    from fraudrt.replay.remote import RemoteError, current_remote_run, http_replay, open_remote_run

    url = _base_url(cfg, args.url)
    rcfg = cfg.replay
    async with httpx.AsyncClient(base_url=url, timeout=30.0, headers={"User-Agent": "fraudrt-replay"}) as client:
        try:
            health = await client.get("/healthz")
            health.raise_for_status()
            if args.run == "new":
                label = replay_label(source.dataset, source.split, source.day, source.start, source.limit, speed)
                run = await open_remote_run(client, dataset=source.dataset, split=source.split, speed=speed, label=label,
                                            day=source.day)
            else:
                run = await current_remote_run(client)
                mismatch = run_mismatch(run, source)
                if mismatch:
                    raise RemoteError(mismatch)
            models = (await client.get("/v1/models")).json()
        except (httpx.HTTPError, RemoteError) as exc:
            print(f"error: cannot use the server at {url}: {exc}", file=sys.stderr)
            return 2
        active = next((m for m in models.get("models", []) if m.get("model_id") == models.get("active")), {})
        print(f"replaying {len(source):,} {source.dataset} transactions ({source.n_frauds} labelled frauds) to {url} "
              f"in run {run['run_id']} at {'max speed' if math.isinf(speed) else f'{speed:g}x'} ({args.mode} mode); "
              f"model {models.get('active')}", flush=True)
        if active.get("dataset") and active["dataset"] != source.dataset:
            print(f"note: the active model was trained on {active['dataset']}: thresholds do not transfer "
                  "(the dashboard shows a MODEL_MISMATCH banner)", flush=True)
        engine, resolver = await http_replay(
            client, source, mode=args.mode, speed=speed, batch_max=rcfg.batch_max,
            batch_interval_ms=rcfg.batch_interval_ms, run_id=run["run_id"],
            oracle_delay_event_s=rcfg.oracle_delay_event_s if args.oracle else None,
            on_status=lambda st, reason: print(format_progress(st), flush=True),
        )
    st = engine.status()
    _print_replay_summary(engine, st)
    if resolver is not None and resolver.gap:
        print(f"oracle: {resolver.gap}; alerts were left open (request: accept actor in the resolve body)")
    ok = st["state"] == "finished" and st["statuses"].get("200", 0) == st["total"]
    return 0 if ok else 1


def _print_replay_summary(engine, st: dict) -> None:
    from fraudrt.replay.report import dist

    ok = engine.status_code == 200
    svc = dist(engine.service_ms[ok & ~engine.cached])
    cli = dist(engine.client_ms[ok & ~engine.cached])
    print(f"\n{st['state']}: sent {st['sent']:,}/{st['total']:,} in {st['elapsed_s'] or 0:.1f} s "
          f"({st['throughput_tps'] or 0:.1f} tx/s), statuses {st['statuses']}, cached {st['cached']}, retries {st['retries']}")
    print(f"decisions {st['decisions']}  alerts {st['alerts_by_kind']}")
    print(f"labelled frauds: {st['frauds_sent']} sent, {st['frauds_alerted']} alerted, "
          f"{st['true_missed_frauds']} let through as ALLOW (true missed count)")
    if st["oracle"] or st["oracle_resolved"]:
        print(f"oracle (simulated analyst): {st['oracle_resolved']} resolved, {st['oracle_pending']} pending")
    if svc["n"]:
        print(f"service_time_ms p50 {svc['p50']:.3f} p95 {svc['p95']:.3f} p99 {svc['p99']:.3f}; "
              f"client ms p50 {cli['p50']:.3f} p95 {cli['p95']:.3f}")
    print(f"lag: max {st['max_lag_s']:.2f} s behind schedule; {st['gaps_skipped']} idle gaps skipped "
          f"({st['skipped_event_s']:.0f} event-s)")
    if st["error"]:
        print(f"error: {st['error']}")


# --------------------------------------------------------------------------------- record-run
def cmd_record_run(args: argparse.Namespace, cfg: Config) -> int:
    """``fraudrt record-run``: in-process server + HTTP replay -> run JSON."""
    from fraudrt.replay.record import record_run
    from fraudrt.replay.report import parity_problems, recorded_rows

    ds = canonical_dataset(args.dataset)
    speed = args.speed if args.speed is not None else math.inf
    try:
        report = record_run(
            cfg, dataset=ds, split=_split(args.split), day=args.day, start=args.start, limit=args.limit, speed=speed,
            oracle=args.oracle, batch_pass=not args.no_batch_pass,
            out_path=Path(args.out) if args.out else None, db_path=Path(args.db) if args.db else None,
            printer=lambda s: print(s, flush=True),
        )
    except (FileNotFoundError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    _print_record_summary(report)
    counts = report["counts"]
    problems = parity_problems(report["parity"], recorded_rows(report))
    ok = counts["writer_flushed"] and not problems and counts["statuses"].get("200", 0) == counts["total"]
    return 0 if ok else 1


def _fmt(d: dict | None, key: str) -> str:
    v = (d or {}).get(key)
    return "-" if v is None else f"{v:.3f}"


def _print_record_summary(rep: dict) -> None:
    c, lat = rep["counts"], rep["latency"]
    print(f"\nrun {rep['run_id']} ({rep['dataset']}, model {rep['model_id']}): {c['sent']:,} sent, statuses {c['statuses']}, "
          f"{c['scored_tx_rows']:,} scored_tx rows (writer flushed: {c['writer_flushed']})")
    print(f"decisions {rep['decisions']}  alerts {rep['alerts_by_kind']}  "
          f"({rep['alerts_per_1000'] or 0:.2f} MODEL+OOD per 1000; expected {rep['expected_alerts_per_1000']})")
    for key in ("service_time_ms", "server_http_ms", "client_loopback_ms", "decision_to_sse_ms"):
        d = lat.get(key)
        print(f"  {key:<20} n {((d or {}).get('n') or 0):>7,}  p50 {_fmt(d, 'p50')}  p95 {_fmt(d, 'p95')}  p99 {_fmt(d, 'p99')}  max {_fmt(d, 'max')}")
    tp = rep["throughput"]
    print(f"throughput {tp['tps'] or 0:.0f} tx/s over {tp['wall_s']:.1f} s (effective speed {tp['effective_speed'] or 0:.0f}x)")
    a = rep["audit"]
    est = a["ht_estimate_missed_frauds"]  # None while audits are pending
    ht = "pending" if est is None else f"{est:g} (se {a['ht_se']:.1f})"
    print(f"audit: HT estimate of missed frauds {ht} from {a['n_resolved']}/{a['n_audited']} resolved audits; "
          f"true missed count {a['true_missed_frauds']}")
    p = rep["parity"]
    print(f"online = offline: n {p['n']:,}, max |diff| raw {p['max_abs_diff_raw_score']}, risk {p['max_abs_diff_risk']}, "
          f"bit exact {p['bit_exact']}, decision agreement {p['decision_agreement']}")
    b = rep.get("batch_pass")
    if b:
        print(f"batch pass {b['run_id']}: {b['requests']} requests, amortized service_time_ms per tx "
              f"p50 {_fmt(b['amortized_service_time_ms_per_tx'], 'p50')} mean {_fmt(b['amortized_service_time_ms_per_tx'], 'mean')}, "
              f"{b['throughput_tps'] or 0:.0f} tx/s")


# --------------------------------------------------------------------------------- report-run
def cmd_report_run(args: argparse.Namespace, cfg: Config) -> int:
    """``fraudrt report-run``: latency vs the logged number; ``--check-offline`` parity."""
    from fraudrt.replay.report import (
        latency_comparison, logged_response_time, offline_parity, parity_problems, recorded_rows, single_latency_from_db,
    )

    run_json = Path(args.run_json) if args.run_json else Path(cfg.paths.metrics) / "run_ulb.json"
    run: dict = json.loads(run_json.read_text()) if run_json.is_file() else {}
    db = Path(args.db) if args.db else _recorded_db(run, cfg)
    if args.db and not args.run_json and db.resolve() != _recorded_db(run, cfg).resolve():
        run = {}  # the default run JSON describes another DB than the one asked for
    have_run = bool(run) or db.is_file()
    if not have_run and not args.audit_analysis:
        print(f"error: neither {run_json} nor {db} exists; run `fraudrt record-run --dataset ulb --split test "
              "--speed max --oracle` first", file=sys.stderr)
        return 2
    out: dict = {"run_json": str(run_json) if run else None, "db": str(db) if db.is_file() else None,
                 "run_id": run.get("run_id")}
    logged: dict = {}
    if have_run:
        logged = run.get("logged_response_time_ms") or logged_response_time(cfg)
        if not run:
            run_id, svc = single_latency_from_db(db)
            run = {"run_id": run_id, "latency": {"service_time_ms": svc}}
        out.update(run_id=run.get("run_id"), latency=latency_comparison(run, logged))
    if args.check_offline:
        if not db.is_file():
            print(f"error: {db} not found", file=sys.stderr)
            return 2
        out["parity"] = offline_parity(db, cfg)
        out["parity"]["problems"] = parity_problems(out["parity"], recorded_rows(run))
    audit_ok = True
    if args.audit_analysis:
        doc = _audit_analysis(args, cfg, run, db)
        if doc is None:
            return 2
        audit_ok = bool(doc["ok"])
        out["audit_analysis"] = {"path": doc["path"], "ok": doc["ok"], "honest_scope": doc["honest_scope"]}
    if args.json:
        from fraudrt.modeling.artifact import clean_json

        print(json.dumps(clean_json(out), indent=2))
    else:
        if have_run:
            _print_report(out, logged)
        if args.audit_analysis:
            _print_audit(doc)
    if args.check_offline and out["parity"]["problems"]:
        return 1
    return 0 if audit_ok else 1


def _recorded_db(run: dict, cfg: Config) -> Path:
    """The run JSON's DB, else ``var/run_<ds>.sqlite`` (a run JSON committed from another checkout or machine)."""
    from fraudrt.replay.record import run_db_path

    db = cfg.resolve(run["db"]) if run.get("db") else None
    return db if db is not None and db.is_file() else run_db_path(cfg, run.get("dataset") or "ulb")


def _audit_analysis(args: argparse.Namespace, cfg: Config, run: dict, db: Path) -> dict | None:
    """``report-run --audit-analysis``: write ``audit_sampling.json`` (see :mod:`fraudrt.replay.audit_report`)."""
    from fraudrt.modeling.artifact import dump_json
    from fraudrt.replay.audit_report import audit_analysis

    if args.sim_runs < 2:
        print("error: --sim-runs must be >= 2", file=sys.stderr)
        return None
    stream = sys.stderr if args.json else sys.stdout
    run_dbs = {canonical_dataset(run.get("dataset") or "ulb"): db} if db.is_file() else None
    try:
        doc = audit_analysis(cfg, n_runs=args.sim_runs, exact_runs=args.exact_runs, run_dbs=run_dbs,
                             printer=lambda s: print(s, file=stream, flush=True))
    except FileNotFoundError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return None
    path = Path(args.audit_out) if args.audit_out else Path(cfg.paths.metrics) / "audit_sampling.json"
    doc["path"] = cfg.rel(path)
    dump_json(doc, path)
    print(f"wrote {path}", file=stream, flush=True)
    return doc


def _print_audit(doc: dict) -> None:
    print("\naudit sampling (frozen artifacts, test windows; expected values are analytic at the known labels):")
    for ds, r in doc["datasets"].items():
        w = r["workload"][r["split"]]
        print(f"  {ds} {r['split']}: {w['n_allow']:,} ALLOW rows ({w['n_near_miss']:,} near-miss), expected audits "
              f"{w['expected_audits']:.2f} (sd {w['expected_audits_sd']:.2f}) = {w['audits_per_1000']:.3f} per 1,000 "
              f"(alerts {w['alerts_per_1000']:.2f} per 1,000); true missed {w['true_missed']}, expected found "
              f"{w['expected_found']:.3f}, P(>=1 found) {w['p_at_least_one']:.3f}")
        sim = r.get("simulation")
        if sim:
            e, ex = sim["estimate"], sim["exact_subsample"]
            print(f"    simulation over {sim['n_runs']:,} run_ids: mean HT {e['mean']:.2f} (MC se {e['se_of_mean_design']:.2f}) vs true "
                  f"{sim['true_missed']}; share 0 {e['share_zero']:.3f}; p50 {e['quantiles']['p50']:g} p95 "
                  f"{e['quantiles']['p95']:g} p99.9 {e['quantiles']['p99.9']:g}; normal-CI coverage "
                  f"{sim['normal_ci95_coverage']:.3f}; CP coverage {_fmt(ex['cp_upper_95'], 'coverage')} over "
                  f"{ex['n_runs']:,} exactly hashed runs (median bound {_fmt(ex['cp_upper_95'], 'median')})")
        for rec in r["recorded_runs"]:
            ht = rec["ht_from_labels"]
            print(f"    recorded run {rec['run_id']} ({rec['label']}): audited {rec['audited_db']} (recomputed "
                  f"{rec['audited_recomputed']}, same selection {rec['same_selection']}), found {rec['found']}, HT "
                  f"{ht['estimate']:g} (se {ht['se']:.1f}), true missed {rec['true_missed']}")
    bad = [k for k, c in doc["planning_check"].items() if not c.get("ok")]
    print(f"  planning check: {'all ok' if not bad else 'FAILED: ' + ', '.join(bad)}")
    for line in doc["honest_scope"]:
        print(f"  - {line}")


def _print_report(out: dict, logged: dict) -> None:
    print(f"run {out['run_id']}  (DB {out['db']})")
    print(f"single-request latency, ms{'':<46}{'n':>8} {'mean':>9} {'p50':>9} {'p95':>9} {'p99':>9} {'max':>9}")
    for row in out["latency"]:
        n = row["n"]
        cells = " ".join(f"{'-' if row[k] is None else f'{row[k]:.3f}':>9}" for k in ("mean", "p50", "p95", "p99", "max"))
        print(f"  {row['metric'][:70]:<70} {'-' if n is None else f'{n:,}':>8} {cells}")
    by_name = {r["metric"].split(" ")[0]: r for r in out["latency"]}
    service, client = by_name.get("service", {}), by_name.get("loopback", {})
    if logged.get("p95") and (client.get("p95") or service.get("p95")):
        ours = client if client.get("p95") else service
        print(f"\nlogged p95 {logged['p95']:.0f} ms vs our {ours['metric'].split(' (')[0]} p95 {ours['p95']:.3f} ms "
              f"({logged['p95'] / ours['p95']:,.0f}x). Not like for like: the logged number is the {logged.get('label')}; "
              f"ours is one machine over loopback. Source: {logged.get('source')}.")
    p = out.get("parity")
    if p:
        print(f"\noffline recompute of {p['n']:,} scored_tx rows ({p['method']}):")
        for run in p["runs"].values():
            print(f"  run {run['run_id']} ({run['dataset']}, {run['model_id']}): n {run['n']:,}  max |diff| raw_score "
                  f"{run['max_abs_diff_raw_score']!r}  risk {run['max_abs_diff_risk']!r}  bit exact {run['bit_exact']}  "
                  f"decision agreement {run['decision_agreement']}  model decision "
                  f"{run['model_decision_agreement']}  OOD flags agreement {run['ood_flags_agreement']}  "
                  f"missing {run['missing_in_dataset']}")
        verdict = "MISMATCH" if p["problems"] else "OK"
        print(f"  overall: max |diff| raw_score {p['max_abs_diff_raw_score']!r}, risk {p['max_abs_diff_risk']!r}, "
              f"decision agreement {p['decision_agreement']}: {verdict}")
        for line in p["problems"]:
            print(f"  - {line}")


# ----------------------------------------------------------------------------------- loadtest
def loadtest_ok(result: dict) -> bool:
    """Every request was answered, and with 200."""
    n = result["requests"]
    return n > 0 and result["statuses"].get("200", 0) == n and not result["transport_errors"]


def cmd_loadtest(args: argparse.Namespace, cfg: Config) -> int:
    """``fraudrt loadtest``."""
    import asyncio

    return asyncio.run(_loadtest(args, cfg))


async def _loadtest(args: argparse.Namespace, cfg: Config) -> int:
    import httpx

    from fraudrt.modeling.artifact import clean_json, dump_json
    from fraudrt.replay.loadtest import run_loadtest
    from fraudrt.replay.remote import RemoteError, open_remote_run
    from fraudrt.replay.sources import load_source, processed_loader

    url = _base_url(cfg, args.url)
    limits = httpx.Limits(max_connections=args.concurrency, max_keepalive_connections=args.concurrency)
    async with httpx.AsyncClient(base_url=url, timeout=10.0, limits=limits, headers={"User-Agent": "fraudrt-loadtest"}) as client:
        try:
            models = (await client.get("/v1/models")).json()
            active = next((m for m in models.get("models", []) if m.get("model_id") == models.get("active")), {})
            ds = canonical_dataset(args.dataset or active.get("dataset") or "zenodo_v7")
            source = load_source(processed_loader(cfg), dataset=ds, split=_split(args.split), limit=args.pool)
            if args.run == "new":
                run = await open_remote_run(client, kind="loadtest", dataset=ds, split=_split(args.split),
                                            speed=math.inf, label=f"loadtest c={args.concurrency} d={args.duration:g}s")
                print(f"run {run['run_id']}", flush=True)
        except (httpx.HTTPError, RemoteError, FileNotFoundError, ValueError) as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2
        payloads = source.payloads(0, len(source))
        print(f"loadtest {url}: {args.concurrency} clients x {args.duration:g} s, {len(payloads):,} {ds} payloads "
              f"(fresh ids), model {models.get('active')}", flush=True)
        result = await run_loadtest(payloads, client=client, concurrency=args.concurrency, duration_s=args.duration)
    result.update({"url": url, "dataset": ds, "model_id": models.get("active")})
    c, s = result["client_ms"], result["service_time_ms"]
    print(f"{result['requests']:,} requests in {result['wall_s']:.1f} s: {result['throughput_tps'] or 0:.0f} tx/s; "
          f"statuses {result['statuses']} transport errors {result['transport_errors']}")
    print(f"client ms   p50 {_fmt(c, 'p50')} p95 {_fmt(c, 'p95')} p99 {_fmt(c, 'p99')} max {_fmt(c, 'max')}")
    print(f"service ms  p50 {_fmt(s, 'p50')} p95 {_fmt(s, 'p95')} p99 {_fmt(s, 'p99')} max {_fmt(s, 'max')}")
    if args.out:
        dump_json(clean_json(result), args.out)
        print(f"wrote {args.out}")
    return 0 if loadtest_ok(result) else 1
