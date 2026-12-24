"""SQLite persistence: one DbWriter thread doing group commits into a WAL database, off the hot path.

* **Schema.** Eight ``STRICT`` tables (:data:`TABLES`), so a stray numpy scalar (which ``sqlite3`` binds as a
  BLOB) is rejected instead of silently stored. Times are REAL epoch seconds (``time.time()``); JSON columns are
  TEXT. The datetime adapters are never used (deprecated in Python 3.12).
* **Group commit.** ``submit`` appends to an in-memory FIFO and returns. The writer thread wakes on the first
  queued op, waits up to ``flush_ms`` for more, then writes at most ``max_batch`` ops in one transaction
  (consecutive ops with the same table/op/columns go through one ``executemany``).
* **Fail closed.** ``accepting`` is False when the thread is not running, has died, or at least
  ``fail_closed_frac * queue_max`` ops are outstanding. It is the admission gate: a request asks ``accepts(n)``
  for the most ops it can submit before it changes anything (the API maps a refusal to 503), and the headroom
  above the threshold then takes all of them. ``submit`` itself refuses (:class:`WriterUnavailable`) only when the
  thread is gone or the queue is full, so a request that was let in is never written halfway.
* **Row errors** (the ``UNIQUE(run_id, transaction_id)`` backstop, a STRICT type mismatch, a value that cannot be
  bound or encoded, ...) never kill the thread: the batch is rolled back and retried row by row; failing rows are
  counted and logged. Any other sqlite error (disk full, I/O error, a lock held past ``busy_timeout_ms``) is
  fatal: the thread stops and the writer fails closed with ``last_error`` set.
* **Values** are converted defensively in the writer thread: numpy scalars -> Python, bools -> 0/1, non-finite
  floats -> NULL, lists/dicts/arrays -> compact JSON text, aware datetimes -> epoch floats (naive = UTC).
* **Shutdown.** ``close()`` drains everything queued, commits and joins the thread; it is idempotent and also
  registered with ``atexit`` as a backstop.

Reads (``query``) use their own short-lived connection, which WAL lets run alongside the writer.
"""

from __future__ import annotations

import atexit
import itertools
import json
import logging
import math
import sqlite3
import threading
import time
from collections import deque
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from fraudrt.config import WriterConfig
from fraudrt.modeling.artifact import clean_json

logger = logging.getLogger(__name__)

INSERT, UPDATE = "insert", "update"
BUSY_TIMEOUT_MS = 5000
START_TIMEOUT_S = 10.0
# One row is bad, the database is fine. ValueError covers UnicodeEncodeError (a lone surrogate in a str);
# OverflowError is an int beyond 64 bits.
VALUE_ERRORS = (sqlite3.ProgrammingError, sqlite3.InterfaceError, sqlite3.DataError, ValueError, TypeError, OverflowError)

# table -> ((column, declaration), ...); every table is created STRICT.
TABLES: dict[str, tuple[tuple[str, str], ...]] = {
    "runs": (
        ("run_id", "TEXT PRIMARY KEY"), ("kind", "TEXT"), ("dataset", "TEXT"), ("split", "TEXT"),
        ("speed", "REAL"), ("label", "TEXT"), ("model_id", "TEXT"), ("boot_id", "TEXT"),
        ("opened_at", "REAL"), ("closed_at", "REAL"), ("window_start", "REAL"), ("window_end", "REAL"),
    ),
    "scored_tx": (
        ("run_id", "TEXT NOT NULL"), ("transaction_id", "TEXT NOT NULL"), ("event_time", "REAL"),
        ("amount", "REAL"), ("model_id", "TEXT"), ("raw_score", "REAL"), ("risk", "REAL"), ("decision", "TEXT"),
        ("model_decision", "TEXT"), ("ood_flags", "TEXT"), ("audit", "INTEGER"), ("audit_weight", "REAL"),
        ("alert_id", "TEXT"), ("decided_at", "REAL"), ("service_time_ms", "REAL"), ("batch", "INTEGER"),
        ("payload_hash", "TEXT"),
    ),
    "alerts": (
        ("alert_id", "TEXT PRIMARY KEY"), ("run_id", "TEXT"), ("transaction_id", "TEXT"), ("kind", "TEXT"),
        ("state", "TEXT"), ("decision", "TEXT"), ("risk", "REAL"), ("amount", "REAL"), ("event_time", "REAL"),
        ("model_id", "TEXT"), ("reasons", "TEXT"), ("ood_flags", "TEXT"), ("audit_weight", "REAL"),
        ("decided_at", "REAL"), ("created_at", "REAL"), ("updated_at", "REAL"), ("resolution", "TEXT"),
        ("analyst", "TEXT"), ("actor", "TEXT"), ("note", "TEXT"),
    ),
    "alert_events": (
        ("id", "INTEGER PRIMARY KEY"), ("alert_id", "TEXT"), ("run_id", "TEXT"), ("at", "REAL"),
        ("from_state", "TEXT"), ("to_state", "TEXT"), ("analyst", "TEXT"), ("actor", "TEXT"), ("note", "TEXT"),
    ),
    "feedback": (
        ("id", "INTEGER PRIMARY KEY"), ("alert_id", "TEXT UNIQUE"), ("run_id", "TEXT"), ("transaction_id", "TEXT"),
        ("label", "INTEGER"), ("label_source", "TEXT"), ("actor", "TEXT"), ("analyst", "TEXT"),
        ("sampling_weight", "REAL"), ("model_id", "TEXT"), ("kind", "TEXT"), ("decision", "TEXT"),
        ("risk", "REAL"), ("event_time", "REAL"), ("resolved_at", "REAL"), ("run_dataset", "TEXT"),
        ("run_split", "TEXT"), ("window_start", "REAL"), ("window_end", "REAL"),
    ),
    "rejected_requests": (
        ("id", "INTEGER PRIMARY KEY"), ("run_id", "TEXT"), ("at", "REAL"), ("path", "TEXT"),
        ("transaction_id", "TEXT"), ("n_errors", "INTEGER"), ("errors", "TEXT"),
    ),
    "monitor_snapshots": (
        ("id", "INTEGER PRIMARY KEY"), ("run_id", "TEXT"), ("at", "REAL"), ("model_id", "TEXT"), ("n", "INTEGER"),
        ("score_psi", "REAL"), ("psi_state", "TEXT"), ("alert_rate_p", "REAL"), ("ood_rate", "REAL"),
        ("stats", "TEXT"),
    ),
    "model_events": (
        ("id", "INTEGER PRIMARY KEY"), ("at", "REAL"), ("event", "TEXT"), ("model_id", "TEXT"),
        ("prev_model_id", "TEXT"), ("detail", "TEXT"),
    ),
}
TABLE_CONSTRAINTS: dict[str, tuple[str, ...]] = {"scored_tx": ("UNIQUE(run_id, transaction_id)",)}
INDICES: tuple[str, ...] = (
    "CREATE INDEX IF NOT EXISTS ix_scored_tx_run ON scored_tx(run_id)",
    "CREATE INDEX IF NOT EXISTS ix_alerts_run_state ON alerts(run_id, state)",
    "CREATE INDEX IF NOT EXISTS ix_feedback_run ON feedback(run_id)",
)
# Primary keys addressed by op="update".
UPDATE_KEYS: dict[str, str] = {"runs": "run_id", "alerts": "alert_id"}
COLUMNS: dict[str, frozenset[str]] = {t: frozenset(c for c, _ in cols) for t, cols in TABLES.items()}


def table_ddl(table: str) -> str:
    """``CREATE TABLE IF NOT EXISTS ... STRICT`` statement for one table of :data:`TABLES`."""
    parts = [f"{c} {decl}" for c, decl in TABLES[table]] + list(TABLE_CONSTRAINTS.get(table, ()))
    return f"CREATE TABLE IF NOT EXISTS {table} ({', '.join(parts)}) STRICT"


DDL: tuple[str, ...] = tuple(table_ddl(t) for t in TABLES) + INDICES


class WriterUnavailable(RuntimeError):
    """The writer cannot take the ops (not started, dead, closed, or its queue is full)."""


def sql_value(v: Any) -> Any:
    """One Python value -> something ``sqlite3`` binds to the intended STRICT type (never a numpy BLOB)."""
    t = type(v)
    if v is None or t is str or t is int:
        return v
    if t is float:
        return v if math.isfinite(v) else None
    if t is bool or isinstance(v, np.bool_):
        return int(v)
    if isinstance(v, np.integer):
        return int(v)
    if isinstance(v, (float, np.floating)):
        f = float(v)
        return f if math.isfinite(f) else None
    if isinstance(v, str):
        return str(v)
    if isinstance(v, (Mapping, list, tuple, np.ndarray)):
        return json.dumps(clean_json(v), allow_nan=False, separators=(",", ":"))
    if isinstance(v, datetime):
        return (v if v.tzinfo else v.replace(tzinfo=timezone.utc)).timestamp()
    if isinstance(v, Path):
        return str(v)
    return v  # anything else: sqlite3 binds it or raises (counted as a row error)


def _row_values(row: Mapping[str, Any], cols: Sequence[str]) -> tuple[Any, ...]:
    return tuple(sql_value(row[c]) for c in cols)


Op = tuple[str, str, dict[str, Any]]  # (table, op, row)


class DbWriter:
    """Single writer thread with group commit into a WAL SQLite database (see the module docstring)."""

    def __init__(self, db_path: Path, cfg: WriterConfig, *, busy_timeout_ms: int = BUSY_TIMEOUT_MS) -> None:
        self.db_path = Path(db_path)
        self.cfg = cfg
        self._busy_timeout_ms = int(busy_timeout_ms)
        self._max_batch = max(1, int(cfg.max_batch))
        self._flush_s = max(0.0, float(cfg.flush_ms) / 1000.0)
        self._queue_max = max(1, int(cfg.queue_max))
        self._fail_at = float(cfg.fail_closed_frac) * self._queue_max
        self._lock = threading.Lock()
        self._work = threading.Condition(self._lock)  # writer thread waits here
        self._done_cv = threading.Condition(self._lock)  # flush() waits here
        self._buf: deque[Op] = deque()
        self._submitted = 0  # ops accepted by submit (monotonic)
        self._done = 0  # ops processed by the thread: committed or failed (monotonic)
        self._committed_ops = 0
        self._commits = 0
        self._integrity_errors = 0
        self._row_errors = 0
        self._last_error: str | None = None
        self._fatal: str | None = None
        self._flush_requested = False
        self._stopping = False
        self._closed = False
        self._thread: threading.Thread | None = None
        self._ready = threading.Event()
        self._sql_cache: dict[tuple[str, str, tuple[str, ...]], tuple[str, tuple[str, ...]]] = {}  # writer thread

    # ------------------------------------------------------------------------------ lifecycle
    def start(self) -> None:
        """Create the parent directory, start the thread, and wait until it has opened the DB and applied the
        DDL (WAL mode, STRICT tables, indices). Raises if the database cannot be opened. Idempotent."""
        if self._thread is not None:
            if self._closed:
                raise RuntimeError("DbWriter was closed; create a new one")
            return
        self.db_path.parent.mkdir(parents=True, exist_ok=True)  # sqlite3.connect does not create directories
        self._thread = threading.Thread(target=self._run, name="fraudrt-dbwriter", daemon=True)
        self._thread.start()
        if not self._ready.wait(START_TIMEOUT_S):
            raise RuntimeError(f"DbWriter did not open {self.db_path} within {START_TIMEOUT_S:.0f} s")
        if self._fatal is not None:
            self._thread.join(1.0)
            self._closed = True
            raise RuntimeError(f"DbWriter could not open {self.db_path}: {self._fatal}")
        atexit.register(self.close)

    def close(self, timeout: float = 10.0) -> None:
        """Stop accepting work, drain and commit everything queued, and stop the thread. Idempotent."""
        with self._lock:
            if self._closed:
                return
            self._closed = True
            self._stopping = True
            self._work.notify_all()
        atexit.unregister(self.close)
        thread = self._thread
        if thread is not None:
            thread.join(timeout)
            if thread.is_alive():
                logger.error("DbWriter did not drain within %.1f s (%d ops outstanding)", timeout, self.queued)

    # --------------------------------------------------------------------------------- submit
    @property
    def accepting(self) -> bool:
        """Thread alive, no fatal error, not closed, and outstanding ops below ``fail_closed_frac * queue_max``."""
        return self._running() and (self._submitted - self._done) < self._fail_at

    def accepts(self, n_ops: int) -> bool:
        """``accepting``, and the queue has room for ``n_ops`` more: ask before a request that submits up to that
        many ops, so that it is refused as a whole. (Only the event loop submits, so the answer holds until then.)"""
        return self.accepting and (self._submitted - self._done) + n_ops <= self._queue_max

    def _running(self) -> bool:
        t = self._thread
        return t is not None and t.is_alive() and self._fatal is None and not self._closed

    @property
    def queued(self) -> int:
        """Ops submitted but not yet processed by the thread (including an in-flight batch)."""
        return self._submitted - self._done

    def submit(self, table: str, row: dict, op: str = INSERT) -> None:
        """Queue one insert (or update by primary key). Raises :class:`WriterUnavailable` when the
        thread is gone or the queue is full, and ``ValueError`` for an unknown table/column or an update without its key."""
        self._enqueue(table, (row,), op)

    def submit_many(self, table: str, rows: list[dict], op: str = INSERT) -> None:
        """Queue several rows for one table in FIFO order (all or nothing)."""
        self._enqueue(table, rows, op)

    def _enqueue(self, table: str, rows: Sequence[dict], op: str) -> None:
        cols = COLUMNS.get(table)
        if cols is None:
            raise ValueError(f"unknown table {table!r}")
        if op not in (INSERT, UPDATE):
            raise ValueError(f"unknown op {op!r}; expected 'insert' or 'update'")
        key = UPDATE_KEYS.get(table) if op == UPDATE else None
        if op == UPDATE and key is None:
            raise ValueError(f"table {table!r} does not support op='update'")
        ops: list[Op] = []
        for row in rows:
            if not row.keys() <= cols:
                raise ValueError(f"unknown columns for {table}: {sorted(set(row) - cols)}")
            if op == UPDATE and (key not in row or len(row) < 2):
                raise ValueError(f"update of {table} needs {key!r} and at least one other column")
            ops.append((table, op, dict(row)))  # shallow copy: the caller may keep mutating its dict
        if not ops:
            return
        with self._lock:
            if not self._running():
                raise WriterUnavailable(self._unavailable_reason())
            if self._submitted - self._done + len(ops) > self._queue_max:
                raise WriterUnavailable(f"writer queue full ({self._queue_max} ops)")
            was_empty = not self._buf
            self._buf.extend(ops)
            self._submitted += len(ops)
            if was_empty or len(self._buf) >= self._max_batch:
                self._work.notify()

    def _unavailable_reason(self) -> str:
        if self._fatal is not None:
            return f"writer failed: {self._fatal}"
        if self._closed:
            return "writer closed"
        return "writer thread not running"

    def flush(self, timeout: float = 5.0) -> bool:
        """Block until every op submitted before this call is processed (committed, or counted as failed).
        Returns False on timeout or if the thread is dead. Blocks the caller: not for the scoring path."""
        deadline = time.monotonic() + timeout
        with self._lock:
            target = self._submitted
            while self._done < target:
                t = self._thread
                if t is None or not t.is_alive():
                    return False
                self._flush_requested = True
                self._work.notify()
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return False
                self._done_cv.wait(min(remaining, 0.1))
            return True

    # ---------------------------------------------------------------------------------- reads
    def query(self, sql: str, params: tuple = ()) -> list[dict]:
        """Run a read query on a short-lived ``query_only`` connection (WAL readers never block the writer);
        rows as dicts. Sees committed data only: call ``flush()`` first to include everything submitted."""
        uri = self.db_path.resolve().as_uri() + "?mode=rw"  # never create a missing DB from a read
        conn = sqlite3.connect(uri, uri=True, timeout=self._busy_timeout_ms / 1000.0)
        try:
            conn.execute("PRAGMA query_only = ON")
            conn.row_factory = sqlite3.Row
            return [dict(r) for r in conn.execute(sql, params)]
        finally:
            conn.close()

    def stats(self) -> dict:
        """Writer health and counters (``queued`` = submitted but not yet processed)."""
        with self._lock:
            t = self._thread
            return {
                "alive": bool(t is not None and t.is_alive() and self._fatal is None),
                "accepting": self.accepting,
                "queued": self._submitted - self._done,
                "committed_ops": self._committed_ops,
                "commits": self._commits,
                "integrity_errors": self._integrity_errors,
                "row_errors": self._row_errors,
                "last_error": self._last_error,
            }

    # --------------------------------------------------------------------------- writer thread
    def _open(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=self._busy_timeout_ms / 1000.0, isolation_level=None)
        try:
            mode = conn.execute("PRAGMA journal_mode=WAL").fetchone()[0]
            if str(mode).lower() != "wal":
                raise RuntimeError(f"could not enable WAL mode (journal_mode={mode})")
            conn.execute("PRAGMA synchronous=NORMAL")  # durable across application crashes in WAL mode
            for stmt in DDL:
                conn.execute(stmt)
            for table, cols in COLUMNS.items():  # an older DB with another schema would fail on every insert
                have = {r[1] for r in conn.execute(f"PRAGMA table_info({table})")}
                if not cols <= have:
                    raise RuntimeError(
                        f"existing table {table} lacks columns {sorted(cols - have)}; delete {self.db_path}")
        except BaseException:
            conn.close()
            raise
        return conn

    def _run(self) -> None:
        try:
            conn = self._open()
        except BaseException as e:  # noqa: BLE001 - reported to start()
            self._fatal = f"{type(e).__name__}: {e}"
            self._last_error = self._fatal
            self._ready.set()
            return
        self._ready.set()
        try:
            while True:
                batch = self._next_batch()
                if batch is None:
                    break
                ok = self._write_batch(conn, batch)
                with self._lock:
                    self._done += len(batch)
                    self._committed_ops += ok
                    self._done_cv.notify_all()
        except BaseException as e:  # noqa: BLE001 - the writer fails closed; the error is surfaced in stats
            logger.exception("DbWriter thread died; failing closed")
            with self._lock:
                self._fatal = f"{type(e).__name__}: {e}"
                self._last_error = self._fatal
                self._done_cv.notify_all()
        finally:
            try:
                conn.close()
            except sqlite3.Error:
                logger.exception("closing the DbWriter connection failed")

    def _next_batch(self) -> list[Op] | None:
        """Wait for work; then up to ``flush_ms`` for the batch to fill. None once stopping and drained."""
        with self._lock:
            while not self._buf:
                if self._stopping:
                    return None
                self._work.wait()
            deadline = time.monotonic() + self._flush_s
            while len(self._buf) < self._max_batch and not self._stopping and not self._flush_requested:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    break
                self._work.wait(remaining)
            n = min(len(self._buf), self._max_batch)
            batch = [self._buf.popleft() for _ in range(n)]
            if not self._buf:
                self._flush_requested = False
            return batch

    def _write_batch(self, conn: sqlite3.Connection, batch: list[Op]) -> int:
        """Write one batch in one transaction; on a row-level error retry it row by row. Returns rows written."""
        try:
            conn.execute("BEGIN IMMEDIATE")
            for (table, op, cols), group in itertools.groupby(batch, key=lambda o: (o[0], o[1], tuple(o[2]))):
                sql, order = self._statement(table, op, cols)
                conn.executemany(sql, [_row_values(o[2], order) for o in group])
            conn.execute("COMMIT")
        except (sqlite3.IntegrityError, *VALUE_ERRORS) as e:
            conn.execute("ROLLBACK")
            logger.warning("DbWriter batch of %d failed (%s); retrying row by row", len(batch), e)
            return self._write_rows(conn, batch)
        except BaseException:
            if conn.in_transaction:
                conn.execute("ROLLBACK")
            raise
        with self._lock:
            self._commits += 1
        return len(batch)

    def _write_rows(self, conn: sqlite3.Connection, batch: list[Op]) -> int:
        ok = 0
        conn.execute("BEGIN IMMEDIATE")
        for table, op, row in batch:
            sql, order = self._statement(table, op, tuple(row))
            try:
                cur = conn.execute(sql, _row_values(row, order))
            except sqlite3.IntegrityError as e:
                self._record_row_error(table, op, row, e, integrity=True)
                continue
            except VALUE_ERRORS as e:
                self._record_row_error(table, op, row, e, integrity=False)
                continue
            if op == UPDATE and cur.rowcount == 0:
                logger.warning("DbWriter update matched no row: %s %s=%r", table, UPDATE_KEYS[table],
                               row.get(UPDATE_KEYS[table]))
            ok += 1
        conn.execute("COMMIT")
        with self._lock:
            self._commits += 1
        return ok

    def _record_row_error(self, table: str, op: str, row: dict, err: Exception, *, integrity: bool) -> None:
        key = UPDATE_KEYS.get(table) or ("transaction_id" if "transaction_id" in row else None)
        ident = f" {key}={row.get(key)!r}" if key else ""
        msg = f"{type(err).__name__} on {op} {table}{ident}: {err}"
        logger.warning("DbWriter skipped a row: %s", msg)
        with self._lock:
            if integrity:
                self._integrity_errors += 1
            else:
                self._row_errors += 1
            self._last_error = msg

    def _statement(self, table: str, op: str, cols: tuple[str, ...]) -> tuple[str, tuple[str, ...]]:
        """(SQL, parameter column order) for an insert or an update-by-key; cached per column tuple. Table and
        column names were validated against :data:`TABLES` in ``submit``, so formatting them in is safe."""
        key = (table, op, cols)
        hit = self._sql_cache.get(key)
        if hit is not None:
            return hit
        if op == INSERT:
            sql = f"INSERT INTO {table} ({', '.join(cols)}) VALUES ({', '.join('?' * len(cols))})"
            order = cols
        else:
            pk = UPDATE_KEYS[table]
            sets = tuple(c for c in cols if c != pk)
            sql = f"UPDATE {table} SET {', '.join(f'{c} = ?' for c in sets)} WHERE {pk} = ?"
            order = (*sets, pk)
        self._sql_cache[key] = (sql, order)
        return sql, order
