"""M0 smoke tests: package, config, CLI, features guard and the synthetic artifact."""

from __future__ import annotations

import subprocess
import sys

import numpy as np

import fraudrt
from fraudrt.cli import main
from fraudrt.config import canonical_dataset, load_config
from fraudrt.features import (
    ALLOWED_INPUTS,
    FEATURE_ORDER,
    FORBIDDEN_INPUTS,
    build_features,
    features_from_raw,
    raw_row,
)
from fraudrt.modeling.artifact import load_artifact


def test_version_flag(capsys):
    try:
        main(["--version"])
    except SystemExit as exc:
        assert exc.code == 0
    assert fraudrt.__version__ in capsys.readouterr().out


def test_cli_entrypoint_runs():
    out = subprocess.run([sys.executable, "-m", "fraudrt.cli", "--version"], capture_output=True, text=True)
    assert out.returncode == 0 and "fraudrt" in out.stdout


def test_config_defaults_and_overrides(tmp_path):
    cfg = load_config()
    assert cfg.server.timeout_graceful_shutdown == 3
    assert cfg.audit.base_rate_for("ulb") == 0.0001 and cfg.audit.base_rate_for("zenodo") == 0.002
    assert cfg.replay.speed_for("zenodo_v7") == 720 and cfg.monitor.window_n == 1000
    assert cfg.paths.db.is_absolute()
    cfg2 = load_config(overrides={"server.port": 9001, "replay.speed.ulb": 120, "server.host": None})
    assert cfg2.server.port == 9001 and cfg2.replay.speed_for("ulb") == 120 and cfg2.server.host == "127.0.0.1"
    assert canonical_dataset("zenodo") == "zenodo_v7"


def test_leakage_guard_allow_list():
    assert ALLOWED_INPUTS.isdisjoint(FORBIDDEN_INPUTS)
    assert len(FEATURE_ORDER) == 29 and FEATURE_ORDER[-1] == "log1p_amount"


def test_features_ignore_forbidden_columns(synthetic_frame):
    df = synthetic_frame.head(200).copy()
    X1 = build_features(df)
    df["fraud_probability"] = df["label"].astype(float)
    df["meta_fraud_probability"] = df["label"].astype(float)
    X2 = build_features(df)
    assert X1.tobytes() == X2.tobytes()


def test_single_row_matches_frame(synthetic_frame):
    row = synthetic_frame.iloc[5]
    x1 = features_from_raw(raw_row(row.to_dict()))
    x2 = build_features(synthetic_frame.iloc[[5]])
    assert np.array_equal(x1, x2)


def test_synthetic_artifact_roundtrip(synthetic_artifact_path):
    art = load_artifact(synthetic_artifact_path)
    assert art.booster.num_trees() == art.metadata["best_iteration"] == 30
    assert art.dataset == "synthetic" and art.model_id.startswith("synthetic-lgbm-")
    for row in art.metadata["selftest"]:
        x = features_from_raw(raw_row(row["inputs"]))
        raw = art.booster.predict(x, raw_score=True, num_threads=1)
        assert float(raw[0]) == row["raw_score"]
