"""Modeling-rule unit tests (fast, synthetic): exact LightGBM params, the config and iteration rules,
slicing to k trees, the JSON LR baseline, the unsupervised baselines and a tiny end-to-end train/evaluate."""

from __future__ import annotations

import json

import lightgbm as lgb
import numpy as np
import pytest

from fraudrt.features import FEATURE_ORDER, build_features
from fraudrt.modeling import lgbm
from fraudrt.modeling.anomaly import Mahalanobis, unsupervised_scores
from fraudrt.modeling.artifact import load_artifact
from fraudrt.modeling.lgbm import ConfigResult, choose_iteration, select_config
from fraudrt.modeling.logreg import LRBaseline, fit_logreg_grid

PLAN_PARAMS = {
    "objective": "binary",
    "learning_rate": 0.05,
    "feature_fraction": 0.8,
    "bagging_fraction": 0.8,
    "bagging_freq": 1,
    "lambda_l2": 1.0,
    "metric": ["average_precision", "binary_logloss"],
    "deterministic": True,
    "force_row_wise": True,
    "seed": 42,
    "verbose": -1,
}


def _split(df, s):
    part = df[df["split"] == s]
    return build_features(part), part["label"].to_numpy()


# ------------------------------------------------------------------------------- params / grid
def test_base_params_are_exactly_the_plan():
    assert lgbm.BASE_PARAMS == PLAN_PARAMS
    p = lgbm.make_params({"num_leaves": 15, "min_data_in_leaf": 20, "scale_pos_weight": 1})
    assert p == {**PLAN_PARAMS, "num_leaves": 15, "min_data_in_leaf": 20, "scale_pos_weight": 1}
    assert "is_unbalance" not in p and "num_threads" not in p
    p["metric"].append("auc")  # make_params returns a fresh copy
    assert lgbm.BASE_PARAMS["metric"] == ["average_precision", "binary_logloss"]
    with pytest.raises(ValueError):
        lgbm.make_params({"max_depth": 3})


def test_full_grid_is_12_points_in_fixed_order():
    pts = lgbm.grid_points()
    assert len(pts) == 12 and lgbm.MAX_ROUNDS == 1500
    assert pts[0] == {"num_leaves": 15, "min_data_in_leaf": 20, "scale_pos_weight": 1}
    assert pts[-1] == {"num_leaves": 63, "min_data_in_leaf": 100, "scale_pos_weight": 5}
    assert {p["num_leaves"] for p in pts} == {15, 31, 63}
    assert {p["min_data_in_leaf"] for p in pts} == {20, 100} and {p["scale_pos_weight"] for p in pts} == {1, 5}


# ---------------------------------------------------------------------------------- k rule
def test_iteration_rule_lowest_logloss_within_tolerance():
    ap = np.array([0.50, 0.70, 0.774, 0.776, 0.775, 0.7739, 0.771])
    ll = np.array([0.10, 0.05, 0.020, 0.030, 0.025, 0.010, 0.005])
    # best AP 0.776 -> eligible iterations have AP >= 0.774: #3, #4, #5 ; lowest log-loss among them is #3
    assert choose_iteration(ap, ll) == 3


def test_iteration_rule_boundary_is_inclusive_and_ties_go_early():
    ap = [0.80, 0.802, 0.800]
    assert choose_iteration(ap, [0.5, 0.4, 0.3]) == 3  # 0.800 is exactly 0.002 below the best: eligible
    assert choose_iteration([0.9, 0.9, 0.9], [0.2, 0.1, 0.1]) == 2


def test_iteration_rule_runs_to_cap_when_ap_is_flat():
    n = 1500
    assert choose_iteration(np.ones(n), np.linspace(0.1, 0.001, n)) == n  # the Zenodo case


def test_iteration_rule_rejects_bad_curves():
    with pytest.raises(ValueError):
        choose_iteration([], [])
    with pytest.raises(ValueError):
        choose_iteration([0.1, 0.2], [0.3])


# ------------------------------------------------------------------------------ config rule
def _res(leaves, best_ap, min_data=20, spw=1):
    pt = {"num_leaves": leaves, "min_data_in_leaf": min_data, "scale_pos_weight": spw}
    return ConfigResult(point=pt, val_ap=[best_ap - 0.01, best_ap], val_logloss=[0.2, 0.1], seconds=0.0)


def test_config_rule_prefers_smallest_leaves_within_tolerance():
    rs = [_res(63, 0.780), _res(31, 0.779), _res(15, 0.7785), _res(15, 0.7781, min_data=100)]
    assert select_config(rs) == 2  # 15 leaves within 0.002 of 0.780; then the higher AP of the two 15s


def test_config_rule_excludes_configs_outside_tolerance():
    rs = [_res(15, 0.770), _res(31, 0.7795), _res(63, 0.780)]
    assert select_config(rs) == 1  # the 15-leaf config is 0.010 below the best


def test_config_rule_all_equal_takes_first_smallest():
    rs = [_res(31, 1.0), _res(15, 1.0, spw=5), _res(15, 1.0)]
    assert select_config(rs) == 1
    with pytest.raises(ValueError):
        select_config([])


# ---------------------------------------------------------------------------------- slicing
def test_slice_to_k_trees_and_reload(tmp_path, synthetic_frame):
    X, y = _split(synthetic_frame, "train")
    full = lgbm.train_fixed(X, y, {"num_leaves": 7, "min_data_in_leaf": 20, "scale_pos_weight": 1}, 40)
    assert full.num_trees() == 40 and full.best_iteration == 0  # no early stopping: a plain save serves all
    sliced = lgbm.slice_booster(full, 17)
    assert sliced.num_trees() == 17
    Xv, _ = _split(synthetic_frame, "val")
    a = sliced.predict(Xv, raw_score=True, num_threads=1)
    b = full.predict(Xv, raw_score=True, num_iteration=17, num_threads=1)
    assert np.array_equal(a, b)
    sliced.save_model(str(tmp_path / "m.txt"))
    again = lgb.Booster(model_file=str(tmp_path / "m.txt"))
    assert again.num_trees() == 17
    assert np.array_equal(again.predict(Xv, raw_score=True, num_threads=1), a)


def test_run_grid_slices_chosen_config(synthetic_frame):
    X, y = _split(synthetic_frame, "train")
    Xv, yv = _split(synthetic_frame, "val")
    pts = [{"num_leaves": 7, "min_data_in_leaf": 20, "scale_pos_weight": 1},
           {"num_leaves": 15, "min_data_in_leaf": 20, "scale_pos_weight": 5}]
    g = lgbm.run_grid(X, y, Xv, yv, pts, max_rounds=30)
    assert len(g.results) == 2 and all(r.rounds == 30 and r.booster is None for r in g.results)
    assert g.k == g.choice.k and g.booster.num_trees() == g.k
    assert g.chosen == select_config(g.results)
    rows = g.rows()
    assert sum(r["chosen"] for r in rows) == 1
    assert not any("test" in key for r in rows for key in r)  # grid.csv holds val metrics only


def test_training_is_deterministic(synthetic_frame):
    X, y = _split(synthetic_frame, "train")
    pt = {"num_leaves": 15, "min_data_in_leaf": 20, "scale_pos_weight": 1}
    assert lgbm.train_fixed(X, y, pt, 25).model_to_string() == lgbm.train_fixed(X, y, pt, 25).model_to_string()


# ------------------------------------------------------------------------------- LR baseline
def test_logreg_grid_and_json_roundtrip(synthetic_frame):
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler

    X, y = _split(synthetic_frame, "train")
    Xv, yv = _split(synthetic_frame, "val")
    lr = fit_logreg_grid(X, y, Xv, yv)
    assert len(lr.grid) == 8 and {g["class_weight"] for g in lr.grid} == {None, "balanced"}
    assert lr.C in (0.01, 0.1, 1.0, 10.0)
    assert max(g["val_ap"] for g in lr.grid) == next(
        g["val_ap"] for g in lr.grid if g["C"] == lr.C and g["class_weight"] == lr.class_weight)
    d = json.loads(lr.to_json())
    assert d["feature_order"] == list(FEATURE_ORDER) and set(d["scaler"]) == {"mean", "scale"}
    again = LRBaseline.from_dict(d)
    assert np.array_equal(again.decision_function(Xv), lr.decision_function(Xv))
    sc = StandardScaler().fit(X)
    ref = LogisticRegression(C=lr.C, class_weight=lr.class_weight, max_iter=1000).fit(sc.transform(X), y)
    np.testing.assert_allclose(lr.decision_function(Xv), ref.decision_function(sc.transform(Xv)), rtol=1e-10)


# ---------------------------------------------------------------------------- unsupervised
def test_mahalanobis_identity_covariance():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(20000, 3))
    m = Mahalanobis.fit(X)
    pts = np.array([[0.0, 0.0, 0.0], [2.0, 0.0, 0.0]])
    np.testing.assert_allclose(m.score(pts), [0.0, 4.0], atol=0.15)


def test_unsupervised_scores_shapes(synthetic_frame):
    X, _ = _split(synthetic_frame, "train")
    Xv, _ = _split(synthetic_frame, "val")
    s = unsupervised_scores(X, Xv)
    assert set(s) == {"isolation_forest", "mahalanobis"} and all(v.shape == (len(Xv),) for v in s.values())


# ------------------------------------------------------------------- tiny end-to-end pipeline
@pytest.fixture(scope="module")
def tiny_trained(tmp_path_factory, synthetic_frame):
    models = tmp_path_factory.mktemp("m3a_models")
    pts = [{"num_leaves": 7, "min_data_in_leaf": 20, "scale_pos_weight": 1}]
    res = lgbm.train_artifact(
        synthetic_frame, "synthetic", models_dir=models,
        audit={"base_rate": 0.01, "near_miss_rate": 0.05, "near_miss_frac": 0.25},
        data_md5={"x.csv": "0" * 32}, points=pts, max_rounds=40,
    )
    return res, models


def test_pipeline_artifact_is_complete(tiny_trained):
    res, models = tiny_trained
    art = load_artifact("synthetic-latest", models)
    meta = art.metadata
    assert art.booster.num_trees() == meta["best_iteration"] == meta["num_trees"] == res.grid.k
    for key in ("artifact_version", "model_id", "dataset", "created_at", "feature_order", "raw_inputs",
                "input_bounds", "ood", "calibration", "policy", "audit", "reasons", "drift_reference",
                "selftest", "best_iteration", "num_trees", "params", "grid_choice", "metrics", "split",
                "data_md5", "versions", "seed", "notes"):
        assert key in meta, key
    assert meta["params"] == {**PLAN_PARAMS, **meta["grid_choice"]}
    assert meta["metrics"]["test"] is None and "in-sample" in meta["metrics"]["val"]["label"]
    t_review = meta["policy"]["t_review"]
    assert meta["audit"]["near_miss_threshold"] == pytest.approx(0.25 * t_review)
    assert len(meta["drift_reference"]["top_features"]) == 8
    assert set(meta["split"]) == {"train", "val", "test"} and meta["split"]["test"]["rows"] > 0
    assert (art.path / "baseline_lr.json").is_file() and (art.path / "grid.csv").is_file()
    assert lgbm.check_selftest(art.booster, meta) == []
    decisions = {r["decision"] for r in meta["selftest"]}
    assert len(meta["selftest"]) >= 4 and {"ALLOW", "REVIEW"} <= decisions


def test_pipeline_never_reads_test_rows(synthetic_frame, tmp_path):
    # corrupting every test row must not change anything the pipeline produces
    df = synthetic_frame.copy()
    test = df["split"] == "test"
    df.loc[test, "v14"] = 1e6
    df.loc[test, "label"] = 1
    kw = dict(audit={"base_rate": 0.01, "near_miss_rate": 0.05, "near_miss_frac": 0.25},
              points=[{"num_leaves": 7, "min_data_in_leaf": 20, "scale_pos_weight": 1}], max_rounds=15)
    a = lgbm.train_artifact(synthetic_frame, "synthetic", models_dir=tmp_path / "a", **kw)
    b = lgbm.train_artifact(df, "synthetic", models_dir=tmp_path / "b", **kw)
    assert (a.path / "model.txt").read_text() == (b.path / "model.txt").read_text()
    for key in ("calibration", "policy", "selftest", "drift_reference", "ood", "reasons"):
        assert a.metadata[key] == b.metadata[key], key


def test_evaluate_on_frozen_artifact(tiny_trained, synthetic_frame, tmp_path):
    from fraudrt.modeling.evaluate import evaluate_artifact

    _, models = tiny_trained
    art = load_artifact("synthetic-latest", models)
    rep = evaluate_artifact(art, synthetic_frame, B=30, figures_dir=tmp_path / "fig")
    assert rep["selftest_bit_exact"] and rep["n"] == int((synthetic_frame.split == "test").sum())
    ap = rep["ranking"]["lgbm"]["pr_auc"]
    assert ap["B"] == 30 and ap["ci95"][0] <= ap["point"] <= ap["ci95"][1]
    assert rep["ranking"]["lgbm"]["oracle_recall_at_precision_0.9"]["oracle"] is True
    assert "interpretation" in rep["ranking"]["delta_pr_auc_lgbm_minus_lr"]
    pol = rep["policy"]
    assert set(pol["ci95"]) >= {"recall_known_frauds", "net_savings", "net_savings_block_only", "alerts_per_1000"}
    assert sum(v["n"] for v in pol["metrics"]["confusion_by_tier"].values()) == rep["n"]
    assert len(rep["explanations"]["global_mean_abs_shap"]) == 29
    assert set(rep["unsupervised"]) == {"isolation_forest", "mahalanobis", "note"}
    assert rep["incumbent"] is None and rep["random_cv"] is None and rep["limitations"]
    assert all((tmp_path / "fig" / f"model_synthetic_{n}.png").is_file() for n in ("pr", "reliability"))


def test_reasons_are_quantiles_of_legit_training_rows_only(tiny_trained, synthetic_frame):
    from fraudrt.explain import REASON_LEVELS
    from fraudrt.features import raw_matrix
    from fraudrt.modeling.artifact import reason_reference

    df = synthetic_frame
    legit = raw_matrix(df[(df["split"] == "train") & (df["label"] == 0)])
    assert tiny_trained[0].metadata["reasons"] == reason_reference(legit, REASON_LEVELS)


def test_evaluate_escalates_ood_rows(tiny_trained, synthetic_frame):
    from fraudrt.modeling.evaluate import evaluate_artifact

    art = load_artifact("synthetic-latest", tiny_trained[1])
    df = synthetic_frame.copy()
    te = df.index[df["split"] == "test"]
    row = te[np.argmin(lgbm.predict_raw(art.booster, build_features(df.loc[te])))]
    kw = dict(B=5, shap=False, unsupervised=False)
    before = evaluate_artifact(art, df, **kw)["policy"]["metrics"]
    df.loc[row, ["v20", "v21", "v22"]] = 0.0  # ZERO_PADDED; the model alone still says ALLOW
    after = evaluate_artifact(art, df, **kw)["policy"]["metrics"]
    assert after["ood_only_alerts"] == before["ood_only_alerts"] + 1
    assert after["review"]["n"] == before["review"]["n"] + 1 and after["alerts"] == before["alerts"] + 1


def test_incumbent_agreement_counts():
    import pandas as pd

    from fraudrt.modeling.evaluate import incumbent_agreement

    df = pd.DataFrame({"label": [1, 1, 1, 0, 0, 0, 0], "meta_recommendation": ["BLOCK"] * 2 + ["ALLOW"] + ["BLOCK"]
                       + ["ALLOW"] * 3, "meta_fraud_probability": [0.9, 0.8, 0.1, 0.7, 0.3, 0.2, 0.0]})
    inc = incumbent_agreement(df)
    assert (inc["block_tp"], inc["block_fp"], inc["block_fn"], inc["block_tn"]) == (2, 1, 1, 3)
    assert incumbent_agreement(df[["label"]]) is None


def test_reports_store_paths_relative_to_the_project_root(tmp_path):
    from fraudrt.commands.modeling import _write_report
    from fraudrt.config import Config

    cfg = Config(root=tmp_path)
    fig = tmp_path / "reports" / "figures" / "a.png"
    _write_report(cfg, {"artifact": str(tmp_path / "models" / "m"), "figures": [str(fig)]}, tmp_path / "r.json")
    stored = json.loads((tmp_path / "r.json").read_text())
    assert stored == {"artifact": "models/m", "figures": ["reports/figures/a.png"]}
    assert cfg.resolve(stored["figures"][0]) == fig


def test_cli_registers_train_and_evaluate():
    from fraudrt.cli import build_parser

    p = build_parser()
    a = p.parse_args(["train", "--dataset", "ulb", "--quick", "--models-dir", "/tmp/x"])
    assert a.func.__name__ == "cmd_train" and a.quick and a.overrides(a)["paths.models"] == "/tmp/x"
    b = p.parse_args(["evaluate", "--dataset", "zenodo"])
    assert b.func.__name__ == "cmd_evaluate" and b.bootstrap == 1000 and b.cv == "auto" and b.model is None
