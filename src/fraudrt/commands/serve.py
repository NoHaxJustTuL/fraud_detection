"""``fraudrt serve`` and ``fraudrt feedback export``."""

from __future__ import annotations

import argparse
import json
import sqlite3
import sys
import textwrap
from pathlib import Path

from fraudrt.config import Config
from fraudrt.serving.alerts import FEEDBACK_COLUMNS, FEEDBACK_RULES, feedback_csv

EXPORT_RULES = "Rules for using exported feedback (they are part of the data, not advice):\n" + "".join(
    textwrap.fill(rule, width=100, initial_indent=f"  {i}. ", subsequent_indent="     ") + "\n"
    for i, rule in enumerate(FEEDBACK_RULES, 1)
)


def _cwd_path(value: str | None) -> str | None:
    """A path given on the command line, resolved against the working directory (config paths are resolved
    against the project root instead)."""
    return None if value is None else str(Path(value).expanduser().resolve())


def register(sub: argparse._SubParsersAction) -> None:
    """Add ``serve`` and ``feedback export`` to the CLI."""
    s = sub.add_parser(
        "serve",
        help="run the scoring API and dashboard (one uvicorn worker)",
        description="Run the FastAPI scoring service with one uvicorn worker (no reload). "
        "The dashboard is at http://HOST:PORT/dashboard/.",
    )
    s.add_argument("--host", default=None, help="bind address (default: [server] host)")
    s.add_argument("--port", type=int, default=None, help="port (default: [server] port; 0 = any free port)")
    s.add_argument("--model", default=None, help="model id, <dataset>-latest alias or artifact path (default: [server] model)")
    s.add_argument("--models-dir", default=None, help="directory of model artifacts (default: [paths] models)")
    s.add_argument("--db", default=None, help="SQLite database path (default: [paths] db)")
    s.add_argument("--access-log", action="store_true", help="log every request (off by default: it costs latency)")
    s.set_defaults(
        func=cmd_serve,
        overrides=lambda a: {"server.host": a.host, "server.port": a.port, "server.model": a.model,
                             "paths.models": _cwd_path(a.models_dir), "paths.db": _cwd_path(a.db)},
    )

    f = sub.add_parser("feedback", help="analyst feedback (retraining labels)")
    fsub = f.add_subparsers(dest="feedback_command", metavar="ACTION", required=True)
    e = fsub.add_parser(
        "export",
        help="export the feedback table from SQLite (read-only) to CSV or JSON",
        description="Export analyst/oracle feedback from the service database (opened read-only).",
        epilog=EXPORT_RULES,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    e.add_argument("--run-id", default=None, help="only this run (default: every run)")
    e.add_argument("--out", default="-", help="output file (default: stdout)")
    e.add_argument("--format", choices=("csv", "json"), default="csv", help="output format (default csv)")
    e.add_argument("--db", default=None, help="SQLite path (default: [paths] db)")
    e.set_defaults(func=cmd_feedback_export)


def cmd_serve(args: argparse.Namespace, cfg: Config) -> int:
    """``fraudrt serve``: foreground uvicorn (FraudServer, one worker, no reload) until Ctrl-C; exit code 0."""
    from fraudrt.serving.server import serve

    return serve(cfg, access_log=args.access_log)


def read_feedback(db_path: Path, run_id: str | None = None) -> list[dict]:
    """Feedback rows from the SQLite file, opened read-only (``mode=ro``); oldest resolution first."""
    cols = ", ".join(FEEDBACK_COLUMNS)
    sql = f"SELECT {cols} FROM feedback"
    params: tuple = ()
    if run_id is not None:
        sql += " WHERE run_id = ?"
        params = (run_id,)
    sql += " ORDER BY resolved_at, id"
    conn = sqlite3.connect(f"{Path(db_path).resolve().as_uri()}?mode=ro", uri=True)
    try:
        conn.row_factory = sqlite3.Row
        return [dict(r) for r in conn.execute(sql, params)]
    finally:
        conn.close()


def cmd_feedback_export(args: argparse.Namespace, cfg: Config) -> int:
    """``fraudrt feedback export``: write the feedback table as CSV/JSON, then restate the rules on stderr."""
    from collections import Counter

    db = Path(args.db) if args.db else Path(cfg.paths.db)
    if not db.is_file():
        print(f"error: database {db} not found (run `fraudrt serve` and resolve some alerts first)", file=sys.stderr)
        return 1
    try:
        rows = read_feedback(db, args.run_id)
    except sqlite3.Error as exc:
        print(f"error: cannot read feedback from {db}: {exc}", file=sys.stderr)
        return 1
    if args.format == "csv":
        text = feedback_csv(rows)
    else:
        text = json.dumps(
            {"run_id": args.run_id, "n": len(rows), "columns": list(FEEDBACK_COLUMNS),
             "rules": list(FEEDBACK_RULES), "rows": rows},
            indent=2,
            allow_nan=False,
        ) + "\n"
    if args.out == "-":
        sys.stdout.write(text)
    else:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(text)
    by_source = dict(Counter(r["label_source"] for r in rows))
    dest = "stdout" if args.out == "-" else args.out
    print(f"exported {len(rows)} feedback rows {by_source} to {dest}", file=sys.stderr)
    print(EXPORT_RULES, file=sys.stderr, end="")
    return 0
