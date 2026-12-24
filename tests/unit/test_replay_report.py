"""record-run -> report-run on the synthetic model (real uvicorn on port 0, no data needed): what the run JSON
stores, and that ``report-run --check-offline`` fails whenever the logged rows are wrong, partial or absent."""

from __future__ import annotations

import dataclasses
import json
import shutil
import sqlite3
from argparse import Namespace
from pathlib import Path
from types import SimpleNamespace

import pytest
from helpers import PROJECT_ROOT

from fraudrt.commands.replay import _print_record_summary, cmd_report_run
from fraudrt.config import DATASET_ALIASES, load_config
from fraudrt.replay.record import record_run
from fraudrt.replay.report import latency_comparison, offline_parity, parity_problems, recorded_rows

DAY, N = "2026-01-26", 120


@pytest.fixture(scope="module")
def recorded(tmp_path_factory, synthetic_models_dir, synthetic_frame):
    """A recorded run in its own project root: ``cfg``, the report, its JSON path and its DB."""
    root = tmp_path_factory.mktemp("project")
    (root / "configs").mkdir()
    shutil.copy(PROJECT_ROOT / "configs" / "default.toml", root / "configs" / "default.toml")
    # fewer monitor samples than requests: record-run must raise them to the size of the run
    cfg = load_config(root / "configs" / "default.toml",
                      overrides={"paths.models": str(synthetic_models_dir), "monitor.latency_samples": 50})

    def load(dataset, cfg, split=None, columns=None):
        if dataset != "synthetic":
            raise FileNotFoundError(dataset)
        df = synthetic_frame if split is None else synthetic_frame[synthetic_frame.split == split]
        return df if columns is None else df.loc[:, columns]

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr("fraudrt.config.DATASET_ALIASES", {**DATASET_ALIASES, "synthetic": "synthetic"})
        mp.setattr("fraudrt.data.loaders.load_processed", load)
        rep = record_run(cfg, dataset="synthetic", day=DAY, limit=N, oracle=True, printer=lambda s: None)
        yield SimpleNamespace(cfg=cfg, root=root, rep=rep, json=root / "reports/metrics/run_synthetic.json",
                              db=root / "var/run_synthetic.sqlite")


def test_run_json_paths_window_and_percentiles(recorded, capsys):
    rep = recorded.rep
    assert json.loads(recorded.json.read_text())["db"] == rep["db"] == rep["parity"]["db"] == "var/run_synthetic.sqlite"
    assert recorded.cfg.resolve(rep["db"]) == recorded.db and recorded.db.is_file()
    http = rep["latency"]["server_http_ms"]
    assert http["n"] == http["n_percentiles"] == N == rep["latency"]["service_time_ms"]["n"]
    assert "last" not in rep["latency"]["note"]
    conn = sqlite3.connect(recorded.db)
    rows = conn.execute("SELECT window_start, window_end FROM runs WHERE kind = 'replay'").fetchall()
    conn.close()
    assert rows == [(1769385600.0, 1769472000.0)] * 2  # the replayed UTC day, for both passes
    _print_record_summary({**rep, "audit": {**rep["audit"], "ht_estimate_missed_frauds": None, "ht_se": None}})
    assert "HT estimate of missed frauds pending" in capsys.readouterr().out


def test_latency_table_names_partial_percentiles():
    d = {"n": 500, "p95": 1.0}
    rows = latency_comparison({"latency": {"server_http_ms": {**d, "n_percentiles": 100}, "client_loopback_ms": d}}, {})
    assert "last 100" in rows[1]["metric"] and "last" not in rows[2]["metric"]


def report_run(cfg, db: Path | None, run_json: Path | None) -> int:
    return cmd_report_run(Namespace(run_json=run_json and str(run_json), db=db and str(db), check_offline=True, json=False,
                                    audit_analysis=False), cfg)


def tampered(recorded, tmp_path: Path, *sql: str) -> Path:
    db = tmp_path / "tampered.sqlite"
    src, dst = sqlite3.connect(recorded.db), sqlite3.connect(db)
    src.backup(dst)
    src.close()
    for s in sql:
        dst.execute(s, {"run": recorded.rep["run_id"], "batch": recorded.rep["batch_pass"]["run_id"]} if ":" in s else {})
    dst.commit()
    dst.close()
    return db


@pytest.mark.parametrize("sql, problem", [
    ("UPDATE scored_tx SET raw_score = raw_score + 1e-9 WHERE rowid = 5", "not bit exact"),
    ("UPDATE scored_tx SET risk = risk + 1e-9 WHERE rowid = 5", "not bit exact"),
    ("UPDATE scored_tx SET decision = 'BLOCK' WHERE decision = 'ALLOW' AND run_id = :run", "decision_agreement"),
    ("UPDATE scored_tx SET model_decision = 'BLOCK' WHERE run_id = :run", "model_decision_agreement"),
    ("UPDATE scored_tx SET ood_flags = '[\"RANGE\"]' WHERE run_id = :run", "ood_flags_agreement"),
    ("UPDATE scored_tx SET transaction_id = 'X' WHERE rowid = 5", "not in the dataset"),
    ("DELETE FROM scored_tx WHERE run_id = :run", f"0 of its {N} recorded rows"),
    ("DELETE FROM scored_tx WHERE run_id = :batch AND rowid % 2", f"of its {N} recorded rows"),
    ("DELETE FROM scored_tx", "no rows compared"),
])
def test_check_offline_fails_on_wrong_partial_or_absent_rows(recorded, tmp_path, capsys, sql, problem):
    assert report_run(recorded.cfg, tampered(recorded, tmp_path, sql), recorded.json) == 1
    out = capsys.readouterr().out
    assert "MISMATCH" in out and problem in out


def test_check_offline_passes_and_finds_the_db(recorded, tmp_path, capsys):
    assert report_run(recorded.cfg, None, recorded.json) == 0
    assert ": OK" in capsys.readouterr().out
    # a run JSON committed from another machine falls back to var/run_<ds>.sqlite of this project
    moved = tmp_path / "run.json"
    moved.write_text(json.dumps({**recorded.rep, "db": "/elsewhere/fraud_detection/var/run_synthetic.sqlite"}))
    assert report_run(recorded.cfg, None, moved) == 0
    parity = offline_parity(recorded.db, recorded.cfg)
    assert parity["n"] == 2 * N and parity_problems(parity, recorded_rows(recorded.rep)) == []


def test_default_run_json_is_not_mixed_with_another_db(recorded, tmp_path, capsys):
    cfg = recorded.cfg.replace(paths=dataclasses.replace(recorded.cfg.paths, reports=tmp_path / "reports"))
    (tmp_path / "reports/metrics").mkdir(parents=True)
    (tmp_path / "reports/metrics/run_ulb.json").write_text(json.dumps({"run_id": "other", "db": "var/run_ulb.sqlite",
                                                                       "counts": {"scored_tx_rows": 7}}))
    assert report_run(cfg, tampered(recorded, tmp_path), None) == 0
    assert recorded.rep["run_id"] in capsys.readouterr().out
