"""DbWriter: WAL + STRICT schema, FIFO group commit, drain/flush, fail-closed, integrity resilience, conversion."""

from __future__ import annotations

import atexit
import json
import sqlite3
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pytest

from fraudrt.config import Config, WriterConfig
from fraudrt.serving.writer import COLUMNS, TABLES, DbWriter, WriterUnavailable, sql_value


def _connect(path: Path) -> sqlite3.Connection:
    conn = sqlite3.connect(str(path))
    conn.row_factory = sqlite3.Row
    return conn


def _tx(i: int, run_id: str = "run-1", **over) -> dict:
    row = {
        "run_id": run_id,
        "transaction_id": f"T{i:05d}",
        "event_time": 1_769_385_600.0 + i,
        "amount": 12.5,
        "model_id": "synthetic-lgbm-x",
        "raw_score": -3.2,
        "risk": 0.01,
        "decision": "ALLOW",
        "model_decision": "ALLOW",
        "ood_flags": [],
        "audit": False,
        "audit_weight": None,
        "alert_id": None,
        "decided_at": time.time(),
        "service_time_ms": 0.4,
        "batch": 0,
        "payload_hash": "abc",
    }
    row.update(over)
    return row


@pytest.fixture
def writer(tmp_config: Config):
    w = DbWriter(tmp_config.paths.db, tmp_config.writer)
    w.start()
    yield w
    w.close()


def _hold_write_lock(path: Path) -> sqlite3.Connection:
    """Another connection holding the database write lock (WAL readers still work)."""
    conn = sqlite3.connect(str(path), isolation_level=None)
    conn.execute("BEGIN IMMEDIATE")
    return conn


def _wait_until(pred, timeout: float = 5.0) -> bool:
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if pred():
            return True
        time.sleep(0.005)
    return pred()


# ------------------------------------------------------------------------------------- schema
def test_start_creates_parent_dirs_wal_strict_tables_and_indices(tmp_config: Config):
    db = tmp_config.paths.db
    assert not db.parent.exists()
    w = DbWriter(db, tmp_config.writer)
    w.start()
    try:
        assert db.is_file()
        conn = _connect(db)
        assert conn.execute("PRAGMA journal_mode").fetchone()[0] == "wal"
        strict = {r["name"]: r["strict"] for r in conn.execute("PRAGMA table_list") if r["schema"] == "main"}
        for table in TABLES:
            assert strict[table] == 1, table
            cols = [r["name"] for r in conn.execute(f"PRAGMA table_info({table})")]
            assert cols == [c for c, _ in TABLES[table]]
        idx = {r["name"]: r["sql"] for r in conn.execute("SELECT name, sql FROM sqlite_master WHERE type = 'index'")}
        assert "ON scored_tx(run_id)" in idx["ix_scored_tx_run"]
        assert "ON alerts(run_id, state)" in idx["ix_alerts_run_state"]
        assert "ON feedback(run_id)" in idx["ix_feedback_run"]
        conn.close()
    finally:
        w.close()


def test_reopen_existing_db_and_reject_old_schema(tmp_path: Path):
    db = tmp_path / "db.sqlite"
    w = DbWriter(db, WriterConfig())
    w.start()
    w.submit("runs", {"run_id": "r1", "kind": "session"})
    w.close()
    w2 = DbWriter(db, WriterConfig())
    w2.start()
    assert w2.query("SELECT run_id FROM runs") == [{"run_id": "r1"}]
    w2.close()

    old = tmp_path / "old.sqlite"
    conn = sqlite3.connect(str(old))
    conn.execute("CREATE TABLE runs (run_id TEXT PRIMARY KEY, kind TEXT) STRICT")
    conn.close()
    w3 = DbWriter(old, WriterConfig())
    with pytest.raises(RuntimeError, match="lacks columns"):
        w3.start()
    assert not w3.accepting
    with pytest.raises(WriterUnavailable):
        w3.submit("runs", {"run_id": "r2"})


# -------------------------------------------------------------------------------- FIFO / commit
def test_fifo_order_across_tables_and_updates(writer: DbWriter):
    writer.submit("alerts", {"alert_id": "A1", "run_id": "run-1", "state": "NEW", "created_at": 1.0})
    writer.submit_many("scored_tx", [_tx(i) for i in range(5)])
    writer.submit("alerts", {"alert_id": "A1", "state": "ACKNOWLEDGED", "updated_at": 2.0}, op="update")
    writer.submit("scored_tx", _tx(5))
    writer.submit("alerts", {"alert_id": "A1", "state": "CONFIRMED_FRAUD", "updated_at": 3.0,
                             "resolution": "CONFIRMED_FRAUD"}, op="update")
    writer.submit_many("scored_tx", [_tx(i) for i in range(6, 10)])
    assert writer.flush()
    ids = [r["transaction_id"] for r in writer.query("SELECT transaction_id FROM scored_tx ORDER BY rowid")]
    assert ids == [f"T{i:05d}" for i in range(10)]
    (a,) = writer.query("SELECT * FROM alerts")
    assert (a["state"], a["updated_at"], a["resolution"], a["created_at"]) == ("CONFIRMED_FRAUD", 3.0,
                                                                                "CONFIRMED_FRAUD", 1.0)
    s = writer.stats()
    assert s["committed_ops"] == 13 and s["queued"] == 0 and s["integrity_errors"] == 0


def test_group_commit_batches_up_to_max_batch(tmp_path: Path):
    w = DbWriter(tmp_path / "db.sqlite", WriterConfig(max_batch=1000, flush_ms=200))
    w.start()
    try:
        for i in range(1000):
            w.submit("scored_tx", _tx(i))
        assert w.flush()
        s = w.stats()
        assert s["committed_ops"] == 1000
        assert s["commits"] <= 3  # one group commit (plus at most a straggler or two)
    finally:
        w.close()

    w = DbWriter(tmp_path / "db2.sqlite", WriterConfig(max_batch=100, flush_ms=200))
    w.start()
    try:
        w.submit_many("scored_tx", [_tx(i) for i in range(1000)])
        assert w.flush()
        assert w.stats()["commits"] >= 10  # never more than max_batch ops per transaction
        assert w.query("SELECT COUNT(*) AS n FROM scored_tx") == [{"n": 1000}]
    finally:
        w.close()


def test_commit_happens_within_flush_ms_without_flush(tmp_path: Path):
    w = DbWriter(tmp_path / "db.sqlite", WriterConfig(max_batch=1000, flush_ms=60))
    w.start()
    try:
        t0 = time.monotonic()
        w.submit("scored_tx", _tx(0))
        assert _wait_until(lambda: w.query("SELECT COUNT(*) AS n FROM scored_tx")[0]["n"] == 1, 3.0)
        elapsed = time.monotonic() - t0
        assert 0.03 <= elapsed < 2.0  # waited for the group-commit window, then committed on its own
    finally:
        w.close()


def test_flush_waits_for_everything_submitted(writer: DbWriter):
    assert writer.flush()  # nothing submitted
    writer.submit_many("scored_tx", [_tx(i) for i in range(2500)])
    assert writer.flush(timeout=10)
    assert writer.query("SELECT COUNT(*) AS n FROM scored_tx") == [{"n": 2500}]
    assert writer.stats()["queued"] == 0


def test_close_drains_queue_and_is_idempotent(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    registered: list = []
    monkeypatch.setattr(atexit, "register", lambda fn: registered.append(fn))
    monkeypatch.setattr(atexit, "unregister", lambda fn: registered.remove(fn))
    db = tmp_path / "db.sqlite"
    w = DbWriter(db, WriterConfig(max_batch=500, flush_ms=1000))
    w.start()
    assert registered == [w.close]  # atexit backstop
    w.submit_many("scored_tx", [_tx(i) for i in range(5000)])
    w.close()  # no flush: close must drain
    assert registered == []
    w.close()
    conn = _connect(db)
    assert conn.execute("SELECT COUNT(*) FROM scored_tx").fetchone()[0] == 5000
    conn.close()
    s = w.stats()
    assert s["alive"] is False and s["queued"] == 0 and s["committed_ops"] == 5000
    assert not w.accepting
    with pytest.raises(WriterUnavailable, match="closed"):
        w.submit("scored_tx", _tx(9999))
    with pytest.raises(RuntimeError):
        w.start()


# --------------------------------------------------------------------------------- fail closed
def test_fail_closed_on_queue_threshold_then_recovers(tmp_path: Path):
    db = tmp_path / "db.sqlite"
    w = DbWriter(db, WriterConfig(max_batch=1, flush_ms=0, queue_max=10, fail_closed_frac=0.5))
    w.start()
    lock = _hold_write_lock(db)  # the writer thread blocks on BEGIN IMMEDIATE (busy timeout 5 s)
    try:
        for i in range(5):
            w.submit("scored_tx", _tx(i))
        assert not w.accepting and not w.accepts(1)  # 5 outstanding >= 0.5 * 10
        w.submit_many("scored_tx", [_tx(i) for i in range(5, 10)])  # a request already let in uses the headroom
        with pytest.raises(WriterUnavailable, match="queue full"):
            w.submit("scored_tx", _tx(10))
        assert w.stats()["alive"] is True
    finally:
        lock.execute("COMMIT")
        lock.close()
    assert w.flush()
    assert w.accepting and w.accepts(10) and not w.accepts(11)  # 11 ops never fit in queue_max = 10
    w.submit("scored_tx", _tx(11))
    assert w.flush()
    assert [r["transaction_id"] for r in w.query("SELECT transaction_id FROM scored_tx ORDER BY rowid")] == [
        *(f"T{i:05d}" for i in range(10)), "T00011"]
    w.close()


def test_submit_many_over_queue_max_is_rejected_whole(tmp_path: Path):
    w = DbWriter(tmp_path / "db.sqlite", WriterConfig(queue_max=10, fail_closed_frac=0.8))
    w.start()
    try:
        with pytest.raises(WriterUnavailable, match="full"):
            w.submit_many("scored_tx", [_tx(i) for i in range(11)])
        assert w.flush()
        assert w.query("SELECT COUNT(*) AS n FROM scored_tx") == [{"n": 0}]
    finally:
        w.close()


def test_fail_closed_when_thread_dies_on_lock_timeout(tmp_path: Path):
    db = tmp_path / "db.sqlite"
    w = DbWriter(db, WriterConfig(flush_ms=0), busy_timeout_ms=50)
    w.start()
    lock = _hold_write_lock(db)
    try:
        w.submit("scored_tx", _tx(0))
        assert _wait_until(lambda: not w.stats()["alive"], 5.0)
    finally:
        lock.execute("COMMIT")
        lock.close()
    s = w.stats()
    assert s["accepting"] is False and "locked" in s["last_error"]
    assert not w.accepting
    with pytest.raises(WriterUnavailable, match="failed"):
        w.submit("scored_tx", _tx(1))
    assert w.flush(timeout=0.5) is False
    w.close()


def test_fail_closed_when_thread_crashes(tmp_path: Path):
    w = DbWriter(tmp_path / "db.sqlite", WriterConfig(flush_ms=0))

    def boom(conn, batch):
        raise RuntimeError("disk on fire")

    w._write_batch = boom  # inject a fatal error inside the writer thread
    w.start()
    w.submit("runs", {"run_id": "r1"})
    assert _wait_until(lambda: not w.accepting, 5.0)
    assert w.stats()["last_error"] == "RuntimeError: disk on fire"
    with pytest.raises(WriterUnavailable):
        w.submit("runs", {"run_id": "r2"})
    w.close()


def test_submit_before_start_is_unavailable(tmp_path: Path):
    w = DbWriter(tmp_path / "db.sqlite", WriterConfig())
    assert not w.accepting
    with pytest.raises(WriterUnavailable, match="not running"):
        w.submit("runs", {"run_id": "r1"})
    assert w.flush() is True  # nothing was accepted


# --------------------------------------------------------------------------- integrity errors
def test_integrity_errors_are_skipped_row_by_row(writer: DbWriter, caplog: pytest.LogCaptureFixture):
    rows = [_tx(i) for i in range(5)] + [_tx(2)] + [_tx(i) for i in range(5, 8)]  # duplicate T00002
    writer.submit_many("scored_tx", rows)
    writer.submit("scored_tx", _tx(8, risk="not-a-number"))  # STRICT: TEXT into a REAL column
    writer.submit("scored_tx", _tx(9))
    writer.submit("feedback", {"alert_id": "A1", "run_id": "run-1", "label": 1})
    writer.submit("feedback", {"alert_id": "A1", "run_id": "run-1", "label": 0})  # one feedback row per alert
    writer.submit("scored_tx", _tx(10, run_id="run-2", transaction_id="T00002"))  # same id, other run: fine
    assert writer.flush()
    s = writer.stats()
    assert s["integrity_errors"] == 3
    assert s["alive"] and writer.accepting
    ids = [(r["run_id"], r["transaction_id"]) for r in writer.query(
        "SELECT run_id, transaction_id FROM scored_tx ORDER BY rowid")]
    assert ids == [("run-1", f"T{i:05d}") for i in (0, 1, 2, 3, 4, 5, 6, 7, 9)] + [("run-2", "T00002")]
    assert writer.query("SELECT label FROM feedback") == [{"label": 1}]
    assert "UNIQUE constraint failed" in caplog.text
    # the thread keeps working afterwards
    writer.submit("scored_tx", _tx(11))
    assert writer.flush()
    assert writer.query("SELECT COUNT(*) AS n FROM scored_tx WHERE transaction_id = 'T00011'") == [{"n": 1}]


@pytest.mark.parametrize("value", [{1, 2}, "\ud800", 2**70, {"k": {1, 2}}],
                         ids=["unbindable", "lone-surrogate", "int-over-64-bits", "not-json"])
def test_bad_value_is_a_row_error_not_fatal(writer: DbWriter, value):
    writer.submit("runs", {"run_id": "r1", "label": value})
    writer.submit("runs", {"run_id": "r2", "label": "ok"})
    assert writer.flush()
    s = writer.stats()
    assert s["row_errors"] == 1 and s["integrity_errors"] == 0 and s["alive"]
    assert writer.query("SELECT run_id FROM runs") == [{"run_id": "r2"}]


def test_submit_validates_table_columns_and_ops(writer: DbWriter):
    with pytest.raises(ValueError, match="unknown table"):
        writer.submit("nope", {"a": 1})
    with pytest.raises(ValueError, match="unknown columns"):
        writer.submit("runs", {"run_id": "r1", "colour": "red"})
    with pytest.raises(ValueError, match="needs 'alert_id'"):
        writer.submit("alerts", {"state": "NEW"}, op="update")
    with pytest.raises(ValueError, match="does not support"):
        writer.submit("scored_tx", _tx(0), op="update")
    with pytest.raises(ValueError, match="unknown op"):
        writer.submit("runs", {"run_id": "r1"}, op="upsert")
    with pytest.raises(ValueError, match="unknown columns"):  # all or nothing
        writer.submit_many("runs", [{"run_id": "r1"}, {"run_id": "r2", "bad": 1}])
    assert writer.flush()
    assert writer.query("SELECT COUNT(*) AS n FROM runs") == [{"n": 0}]


# ------------------------------------------------------------------------------- conversions
def test_sql_value_conversions():
    assert sql_value(np.float32(0.5)) == 0.5 and type(sql_value(np.float32(0.5))) is float
    assert type(sql_value(np.int64(3))) is int and sql_value(np.int64(3)) == 3
    assert sql_value(np.bool_(True)) == 1 and type(sql_value(np.bool_(True))) is int
    assert sql_value(True) == 1 and type(sql_value(False)) is int
    assert sql_value(float("nan")) is None and sql_value(np.float64("inf")) is None
    assert sql_value(["RANGE", np.str_("ZERO_PADDED")]) == '["RANGE","ZERO_PADDED"]'
    assert json.loads(sql_value({"a": np.float64(1.5), "b": float("nan")})) == {"a": 1.5, "b": None}
    assert sql_value(np.array([1, 2])) == "[1,2]"
    assert sql_value(datetime(2026, 1, 26, tzinfo=timezone.utc)) == 1_769_385_600.0
    assert sql_value(datetime(2026, 1, 26)) == 1_769_385_600.0  # naive = UTC
    assert sql_value(np.str_("x")) == "x" and type(sql_value(np.str_("x"))) is str


def test_numpy_values_are_stored_with_strict_types(writer: DbWriter, tmp_config: Config):
    writer.submit("scored_tx", _tx(
        0,
        event_time=np.float64(1_769_385_600.5),
        amount=np.float32(10.25),
        raw_score=np.float64(-1.5),
        risk=np.float32(0.25),
        ood_flags=np.array(["RANGE"]),
        audit=np.bool_(True),
        audit_weight=np.float64(100.0),
        service_time_ms=np.float64("nan"),
        batch=np.int64(1),
    ))
    assert writer.flush()
    assert writer.stats()["integrity_errors"] == 0
    conn = _connect(tmp_config.paths.db)
    r = conn.execute(
        "SELECT typeof(event_time) te, typeof(amount) ta, typeof(risk) tr, typeof(audit) tau, audit, "
        "typeof(batch) tb, batch, ood_flags, service_time_ms, typeof(decided_at) td FROM scored_tx").fetchone()
    conn.close()
    assert (r["te"], r["ta"], r["tr"], r["tau"], r["tb"], r["td"]) == ("real", "real", "real", "integer",
                                                                     "integer", "real")
    assert r["audit"] == 1 and r["batch"] == 1
    assert json.loads(r["ood_flags"]) == ["RANGE"]
    assert r["service_time_ms"] is None  # NaN -> NULL


def test_sqlite3_row_checks_for_every_table(writer: DbWriter, tmp_config: Config):
    now = time.time()
    rows = {
        "runs": {"run_id": "run-1", "kind": "replay", "dataset": "zenodo_v7", "split": "test", "speed": 720.0,
                 "label": "demo", "model_id": "zenodo_v7-lgbm-x", "boot_id": "b00t", "opened_at": now,
                 "closed_at": None, "window_start": 1_769_385_600.0, "window_end": 1_769_472_000.0},
        "scored_tx": _tx(1, decision="BLOCK", model_decision="BLOCK", risk=0.97, alert_id="A1"),
        "alerts": {"alert_id": "A1", "run_id": "run-1", "transaction_id": "T00001", "kind": "MODEL",
                   "state": "NEW", "decision": "BLOCK", "risk": 0.97, "amount": 12.5,
                   "event_time": 1_769_385_601.0, "model_id": "zenodo_v7-lgbm-x",
                   "reasons": [{"feature": "v14", "value": -8.2, "contribution": 2.1, "percentile": 0.001,
                                "text": "v14 = -8.2, lower than 99.9% of legitimate transactions"}],
                   "ood_flags": [], "audit_weight": None, "decided_at": now, "created_at": now, "updated_at": now,
                   "resolution": None, "analyst": None, "actor": None, "note": None},
        "alert_events": {"alert_id": "A1", "run_id": "run-1", "at": now, "from_state": "NEW",
                         "to_state": "ACKNOWLEDGED", "analyst": "ana", "actor": "human", "note": None},
        "feedback": {"alert_id": "A1", "run_id": "run-1", "transaction_id": "T00001", "label": 1,
                     "label_source": "ALERT_REVIEW", "actor": "human", "analyst": "ana", "sampling_weight": None,
                     "model_id": "zenodo_v7-lgbm-x", "kind": "MODEL", "decision": "BLOCK", "risk": 0.97,
                     "event_time": 1_769_385_601.0, "resolved_at": now, "run_dataset": "zenodo_v7",
                     "run_split": "test", "window_start": 1_769_385_600.0, "window_end": 1_769_472_000.0},
        "rejected_requests": {"run_id": "run-1", "at": now, "path": "/v1/score", "transaction_id": None,
                              "n_errors": 1, "errors": [{"loc": ["body", "v1"], "msg": "bad", "type": "x"}]},
        "monitor_snapshots": {"run_id": "run-1", "at": now, "model_id": "zenodo_v7-lgbm-x", "n": 1000,
                              "score_psi": 0.01, "psi_state": "OK", "alert_rate_p": 0.5, "ood_rate": 0.0,
                              "stats": {"n_scored": 1000}},
        "model_events": {"at": now, "event": "activate", "model_id": "ulb-lgbm-x",
                         "prev_model_id": "zenodo_v7-lgbm-x", "detail": {"by": "api"}},
    }
    assert set(rows) == set(TABLES)
    for table, row in rows.items():
        assert set(row) <= COLUMNS[table]
        writer.submit(table, row)
    writer.submit("runs", {"run_id": "run-1", "closed_at": now + 1}, op="update")
    assert writer.flush()
    assert writer.stats()["integrity_errors"] == 0 and writer.stats()["row_errors"] == 0

    conn = _connect(tmp_config.paths.db)
    try:
        for table, row in rows.items():
            got = [dict(r) for r in conn.execute(f"SELECT * FROM {table}")]
            assert len(got) == 1, table
            g = got[0]
            for k, v in row.items():
                if table == "runs" and k == "closed_at":
                    assert g[k] == now + 1
                elif isinstance(v, (list, dict)):
                    assert json.loads(g[k]) == v, (table, k)
                elif isinstance(v, bool):
                    assert g[k] == int(v)
                else:
                    assert g[k] == v, (table, k)
            if "id" in COLUMNS[table]:
                assert isinstance(g["id"], int) and g["id"] >= 1
    finally:
        conn.close()
    # the writer's own read path returns the same rows as dicts
    (a,) = writer.query("SELECT alert_id, state, risk FROM alerts WHERE run_id = ?", ("run-1",))
    assert a == {"alert_id": "A1", "state": "NEW", "risk": 0.97}


def test_query_is_read_only_and_never_creates_a_db(writer: DbWriter, tmp_path: Path):
    with pytest.raises(sqlite3.OperationalError, match="readonly"):
        writer.query("DELETE FROM runs")
    missing = DbWriter(tmp_path / "missing" / "db.sqlite", WriterConfig())
    with pytest.raises(sqlite3.OperationalError):
        missing.query("SELECT 1")
    assert not (tmp_path / "missing" / "db.sqlite").exists()
