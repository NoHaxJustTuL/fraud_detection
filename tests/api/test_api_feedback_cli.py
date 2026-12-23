"""``fraudrt feedback export``: reads the SQLite feedback table read-only and documents the label rules."""

from __future__ import annotations

import csv
import json
import sqlite3
from pathlib import Path

import pytest

from fraudrt.cli import main
from fraudrt.serving.alerts import FEEDBACK_COLUMNS

FEEDBACK_DDL = """CREATE TABLE feedback(id INTEGER PRIMARY KEY, alert_id TEXT UNIQUE, run_id TEXT, transaction_id TEXT,
 label INTEGER, label_source TEXT, actor TEXT, analyst TEXT, sampling_weight REAL, model_id TEXT, kind TEXT,
 decision TEXT, risk REAL, event_time REAL, resolved_at REAL, run_dataset TEXT, run_split TEXT, window_start REAL,
 window_end REAL) STRICT"""


@pytest.fixture
def feedback_db(tmp_path):
    db = tmp_path / "var" / "fraudrt.sqlite"
    db.parent.mkdir()
    conn = sqlite3.connect(db)
    conn.execute(FEEDBACK_DDL)
    rows = [
        ("A-1", "run-a", "t1", 1, "ALERT_REVIEW", "human", "ana", None, "MODEL", 30.0),
        ("A-2", "run-a", "t2", 0, "AUDIT", "oracle", "oracle", 500.0, "AUDIT", 10.0),
        ("A-3", "run-b", "t3", 1, "ALERT_REVIEW", "oracle", "oracle", None, "OOD", 20.0),
    ]
    for alert_id, run_id, tid, label, source, actor, analyst, weight, kind, resolved_at in rows:
        conn.execute(
            "INSERT INTO feedback(alert_id, run_id, transaction_id, label, label_source, actor, analyst, sampling_weight,"
            " model_id, kind, decision, risk, event_time, resolved_at, run_dataset, run_split, window_start, window_end)"
            " VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'm', ?, 'REVIEW', 0.5, 1.0, ?, 'ulb', 'test', 0.0, 10.0)",
            (alert_id, run_id, tid, label, source, actor, analyst, weight, kind, resolved_at),
        )
    conn.commit()
    conn.close()
    return db


def test_export_csv_for_one_run(feedback_db, tmp_path, capsys):
    out = tmp_path / "exports" / "fb.csv"
    rc = main(["feedback", "export", "--db", str(feedback_db), "--run-id", "run-a", "--out", str(out)])
    assert rc == 0
    rows = list(csv.DictReader(out.open()))
    assert [r["alert_id"] for r in rows] == ["A-2", "A-1"]  # ordered by resolved_at
    assert list(rows[0]) == list(FEEDBACK_COLUMNS)
    assert rows[0]["label_source"] == "AUDIT" and rows[0]["sampling_weight"] == "500.0" and rows[1]["sampling_weight"] == ""
    err = capsys.readouterr().err
    assert "exported 2 feedback rows" in err and "model-selected" in err


def test_export_json_all_runs_to_stdout(feedback_db, capsys):
    assert main(["feedback", "export", "--db", str(feedback_db), "--format", "json"]) == 0
    data = json.loads(capsys.readouterr().out)
    assert data["n"] == 3 and data["columns"] == list(FEEDBACK_COLUMNS) and len(data["rules"]) == 4


def test_export_opens_read_only(feedback_db, tmp_path):
    before = feedback_db.read_bytes()
    assert main(["feedback", "export", "--db", str(feedback_db), "--out", str(tmp_path / "x.csv")]) == 0
    assert feedback_db.read_bytes() == before
    assert not (feedback_db.parent / "fraudrt.sqlite-wal").exists()


def test_export_missing_db(tmp_path, capsys):
    assert main(["feedback", "export", "--db", str(tmp_path / "nope.sqlite")]) == 1
    assert "not found" in capsys.readouterr().err


def test_help_documents_the_rules(capsys):
    with pytest.raises(SystemExit) as exc:
        main(["feedback", "export", "--help"])
    assert exc.value.code == 0
    text = " ".join(capsys.readouterr().out.split())
    assert "ALERT_REVIEW labels are model-selected" in text and "biased" in text
    assert "Only AUDIT rows, weighted by sampling_weight = 1/pi, are an unbiased sample" in text
    assert "never trains a model that is evaluated on that window" in text


def test_serve_parser_overrides():
    from fraudrt.cli import build_parser

    args = build_parser().parse_args(["serve", "--host", "0.0.0.0", "--port", "0", "--model", "ulb-latest"])
    assert args.overrides(args) == {"server.host": "0.0.0.0", "server.port": 0, "server.model": "ulb-latest",
                                    "paths.models": None, "paths.db": None}  # None = keep the config value
    args = build_parser().parse_args(["serve", "--db", "x/f.sqlite", "--models-dir", "~/m"])
    over = args.overrides(args)
    assert over["paths.db"] == str(Path("x/f.sqlite").resolve())  # CLI paths: relative to the working dir
    assert over["paths.models"] == str(Path("~/m").expanduser().resolve()) and over["server.port"] is None
