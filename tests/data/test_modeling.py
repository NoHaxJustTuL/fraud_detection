"""M3a data tests (``pytest -m data``): leakage guard on the real frames, and the trained artifacts:
num_trees == k == best_iteration, golden rows bit-exact on reload, val calibration/policy reproduce exactly,
and training determinism. Skips cleanly when data/processed or models/<ds>-latest is missing."""

from __future__ import annotations

import csv
import json

import lightgbm as lgb
import numpy as np
import pytest

from helpers import PROJECT_ROOT, require_model, require_processed
from fraudrt.data.loaders import load_processed
from fraudrt.features import (
    ALLOWED_INPUTS,
    FEATURE_ORDER,
    FORBIDDEN_INPUTS,
    build_features,
    features_from_raw,
    is_forbidden,
    raw_matrix,
    raw_row,
)
from fraudrt.modeling import lgbm
from fraudrt.modeling.artifact import load_artifact, ood_envelope
from fraudrt.modeling.calibration import Platt, fit_platt
from fraudrt.modeling.policy import Policy, fit_policy
from fraudrt.serving.ood import OodGuard

pytestmark = pytest.mark.data
DATASETS = ("ulb", "zenodo_v7")


@pytest.fixture(scope="module", params=DATASETS)
def trained(request, project_config):
    """(dataset, Artifact, processed frame) for each dataset with a trained <ds>-latest model."""
    ds = request.param
    require_processed(project_config, ds)
    require_model(project_config, f"{ds}-latest")
    art = load_artifact(f"{ds}-latest", project_config.paths.models)
    return ds, art, load_processed(ds, project_config)


# ------------------------------------------------------------------------------------ leakage
@pytest.mark.parametrize("ds", DATASETS)
def test_leakage_guard_features_ignore_forbidden_columns(project_config, ds):
    require_processed(project_config, ds)
    df = load_processed(ds, project_config)
    assert ALLOWED_INPUTS.isdisjoint(FORBIDDEN_INPUTS)
    extra = [c for c in df.columns if c not in ALLOWED_INPUTS]
    assert extra and all(is_forbidden(c) for c in extra), [c for c in extra if not is_forbidden(c)]
    X1 = build_features(df)
    leaky = df.copy()
    leaky["fraud_probability"] = leaky["label"].astype(np.float64)
    for c in [c for c in leaky.columns if c.startswith("meta_")]:
        leaky[c] = leaky["label"]
    leaky["event_time"] = leaky["label"].astype(np.float64)
    leaky["transaction_id"] = leaky["label"].astype(str)
    X2 = build_features(leaky)
    assert X1.shape == (len(df), len(FEATURE_ORDER))
    assert X1.tobytes() == X2.tobytes()


# ----------------------------------------------------------------------------------- artifact
def test_reloaded_num_trees_equals_k(trained):
    ds, art, _ = trained
    meta = art.metadata
    booster = lgb.Booster(model_file=str(art.path / "model.txt"))
    assert booster.num_trees() == meta["num_trees"] == meta["best_iteration"]
    with open(art.path / "grid.csv") as fh:
        rows = list(csv.DictReader(fh))
    chosen = [r for r in rows if r["chosen"] == "True"]
    assert len(chosen) == 1 and int(chosen[0]["k"]) == meta["best_iteration"]
    assert not any("test" in key for key in rows[0])  # grid.csv stores val metrics only
    assert meta["params"] == lgbm.make_params(meta["grid_choice"])
    assert meta["metrics"]["test"] is None
    if not meta["grid"]["quick"]:
        assert len(rows) == 12 and meta["grid"]["max_rounds"] == 1500


def test_golden_rows_bit_exact_on_reload(trained):
    _, art, _ = trained
    meta = art.metadata
    booster = lgb.Booster(model_file=str(art.path / "model.txt"))
    platt = Platt.from_dict(meta["calibration"])
    policy = Policy.from_dict(meta["policy"])
    guard = OodGuard.from_metadata(meta)
    assert len(meta["selftest"]) >= 4
    for row in meta["selftest"]:
        raw = raw_row(row["inputs"])
        r = float(booster.predict(features_from_raw(raw), raw_score=True, num_threads=1)[0])
        p = float(platt(np.array([r]))[0])
        assert r == row["raw_score"] and p == row["p"], row["transaction_id"]
        assert policy.decide(p, bool(guard.is_ood(raw)[0])) == row["decision"]
    assert lgbm.check_selftest(booster, meta) == []


def test_val_calibration_and_policy_reproduce(trained):
    _, art, df = trained
    meta = art.metadata
    tr = df[df["split"] == "train"]
    va = df[df["split"] == "val"]
    assert ood_envelope(raw_matrix(tr)) == meta["ood"]["envelope"]
    raw = art.booster.predict(build_features(va), raw_score=True, num_threads=1)
    y = va["label"].to_numpy()
    platt = fit_platt(raw, y)
    assert platt.to_dict() == meta["calibration"]
    ood = OodGuard.from_metadata(meta).is_ood(raw_matrix(va))
    assert int(ood.sum()) == meta["ood"]["val_ood_rows"]
    assert fit_policy(platt(raw), y, ood).to_dict() == meta["policy"]
    t_review = meta["policy"]["t_review"]
    expected = None if t_review is None else meta["audit"]["near_miss_frac"] * t_review
    assert meta["audit"]["near_miss_threshold"] == expected


def test_training_is_deterministic_on_a_subset(trained):
    _, art, df = trained
    tr = df[df["split"] == "train"].head(20_000)
    X, y = build_features(tr), tr["label"].to_numpy()
    a = lgbm.train_fixed(X, y, art.metadata["grid_choice"], 100).model_to_string()
    b = lgbm.train_fixed(X, y, art.metadata["grid_choice"], 100).model_to_string()
    assert a == b


def test_retraining_chosen_config_reproduces_model_trees(trained):
    """Retraining the chosen config on the full train split for exactly k rounds (no val set) gives the
    artifact's trees bit-for-bit: the val set only observed training, and slicing kept the first k trees."""
    _, art, df = trained
    tr = df[df["split"] == "train"]
    k = art.metadata["best_iteration"]
    fresh = lgbm.train_fixed(build_features(tr), tr["label"].to_numpy(), art.metadata["grid_choice"], k)
    stored = (art.path / "model.txt").read_text()

    def trees(s: str) -> str:
        return s[s.index("Tree=0"):s.index("end of trees")]

    assert fresh.num_trees() == k and trees(fresh.model_to_string()) == trees(stored)


def test_ulb_example_payload_blocks(project_config):
    require_model(project_config, "ulb-latest")
    art = load_artifact("ulb-latest", project_config.paths.models)
    tx = json.loads((PROJECT_ROOT / "examples" / "ulb_test_fraud.json").read_text())
    raw = raw_row(tx)
    assert not bool(OodGuard.from_metadata(art.metadata).is_ood(raw)[0])
    r = float(art.booster.predict(features_from_raw(raw), raw_score=True, num_threads=1)[0])
    p = float(Platt.from_dict(art.metadata["calibration"])(np.array([r]))[0])
    assert Policy.from_dict(art.metadata["policy"]).decide(p) == "BLOCK"
