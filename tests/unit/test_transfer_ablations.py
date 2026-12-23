"""M3b unit tests on synthetic data (no data/processed, no trained models): the ablation operations (drop,
noise, one-sided flips, shuffles, SMOTE, train-only ranks), the policy sweep, the transfer statistics (PSI
streams, the Poisson alert-rate replay, feature shift, domain classifier, planning checks) and both report
pipelines end to end on tiny synthetic artifacts."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from helpers import build_synthetic_artifact, make_synthetic_frame

from fraudrt.features import FEATURE_ORDER, V_COLS
from fraudrt.modeling import ablations as A
from fraudrt.modeling import transfer as T
from fraudrt.modeling.artifact import clean_json, load_artifact
from fraudrt.modeling.logreg import fit_logreg_grid


# ------------------------------------------------------------------------------------ fixtures
def _artifact_with_baseline(models_dir: Path, df):
    """The synthetic artifact plus a baseline_lr.json (build_synthetic_artifact writes none)."""
    from fraudrt.features import build_features

    path = build_synthetic_artifact(models_dir, df)
    tr, va = df[df["split"] == "train"], df[df["split"] == "val"]
    lr = fit_logreg_grid(build_features(tr), tr["label"].to_numpy(), build_features(va), va["label"].to_numpy())
    (path / "baseline_lr.json").write_text(lr.to_json())
    return load_artifact(path)


def _shifted_frame(seed: int = 1):
    """A second synthetic 'dataset': same generator, features rescaled and shifted (a different domain)."""
    df = make_synthetic_frame(seed=seed)
    for c in V_COLS:
        df[c] = df[c] * 1.6 + 0.3
    df["amount"] = df["amount"] * 3.0
    return df


@pytest.fixture(scope="module")
def frame_a():
    return make_synthetic_frame()


@pytest.fixture(scope="module")
def frame_b():
    return _shifted_frame()


@pytest.fixture(scope="module")
def art_a(tmp_path_factory, frame_a):
    return _artifact_with_baseline(tmp_path_factory.mktemp("models_a"), frame_a)


@pytest.fixture(scope="module")
def art_b(tmp_path_factory, frame_b):
    return _artifact_with_baseline(tmp_path_factory.mktemp("models_b"), frame_b)


@pytest.fixture(scope="module")
def data(frame_a):
    return A.SplitData.from_frame(frame_a)


# ---------------------------------------------------------------------------- ablation operations
def test_split_data_uses_train_and_test_only(frame_a, data):
    assert data.names == tuple(FEATURE_ORDER)
    assert len(data.y_train) == int((frame_a["split"] == "train").sum())
    assert len(data.y_test) == int((frame_a["split"] == "test").sum())
    assert data.train_frauds == int(frame_a.loc[frame_a["split"] == "train", "label"].sum())


def test_drop_removes_named_columns_and_rejects_unknown(data):
    d = data.drop(["v14", "log1p_amount"])
    assert "v14" not in d.names and "log1p_amount" not in d.names
    assert d.X_train.shape[1] == d.X_test.shape[1] == len(d.names) == 27
    j = data.names.index("v15")
    np.testing.assert_array_equal(d.X_test[:, d.names.index("v15")], data.X_test[:, j])
    with pytest.raises(KeyError):
        data.drop(["nope"])


def test_noise_scales_with_train_sd_and_uses_common_random_numbers(data):
    zero = data.with_noise(0.0, seed=3)
    np.testing.assert_array_equal(zero.X_train, data.X_train)
    one, two = data.with_noise(1.0, seed=3), data.with_noise(2.0, seed=3)
    np.testing.assert_allclose(two.X_train - data.X_train, 2.0 * (one.X_train - data.X_train), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(two.X_test - data.X_test, 2.0 * (one.X_test - data.X_test), rtol=1e-12, atol=1e-12)
    ratio = (two.X_train - data.X_train).std(axis=0) / data.X_train.std(axis=0)
    assert np.all(np.abs(ratio - 2.0) < 0.15)
    assert not np.array_equal(data.with_noise(1.0, seed=4).X_train, one.X_train)
    np.testing.assert_array_equal(one.y_train, data.y_train)  # labels untouched


def test_one_sided_flip_only_relabels_frauds_half_up():
    y = np.zeros(1000, dtype=np.int64)
    y[np.arange(0, 1000, 19)[:53]] = 1  # 53 frauds, like Zenodo train
    for frac, expected in ((0.2, 11), (0.5, 27)):
        out, flipped = A.one_sided_flip(y, frac, seed=0)
        assert flipped.size == expected and np.all(y[flipped] == 1)
        assert int(out.sum()) == 53 - expected
        assert np.all(out[y == 0] == 0)  # one-sided: no legit row becomes fraud
        np.testing.assert_array_equal(out, A.one_sided_flip(y, frac, seed=0)[0])
    assert not np.array_equal(A.one_sided_flip(y, 0.5, 0)[1], A.one_sided_flip(y, 0.5, 1)[1])


def test_shuffled_labels_keep_the_fraud_count(data):
    s = A.shuffled_labels(data.y_train, seed=0)
    assert int(s.sum()) == data.train_frauds and not np.array_equal(s, data.y_train)


def test_smote_points_lie_on_segments_between_minority_neighbours():
    X_min = np.array([[0.0, 0.0], [1.0, 0.0], [10.0, 10.0], [11.0, 10.0]])
    new = A.smote(X_min, 500, k=1, seed=0)
    assert new.shape == (500, 2)
    low = (new[:, 1] == 0.0) & (new[:, 0] >= 0.0) & (new[:, 0] <= 1.0)
    high = (new[:, 1] == 10.0) & (new[:, 0] >= 10.0) & (new[:, 0] <= 11.0)
    assert np.all(low | high) and low.any() and high.any()
    assert A.smote(X_min[:1], 10).shape[0] == 0  # needs at least two minority rows


def test_rank_features_is_train_only_and_finds_the_planted_signal(data):
    rank = A.rank_features(data.X_train, data.y_train, data.names)
    assert rank[0]["feature"] == "v14"  # the synthetic frauds shift v14 the most
    seps = [r["separation"] for r in rank]
    assert seps == sorted(seps, reverse=True) and [r["rank"] for r in rank] == list(range(1, 30))
    rank2 = A.rank_features(data.X_train, data.y_train, data.names)
    assert rank == rank2


def test_hour_of_day():
    t = np.array([0.0, 3599.0, 3600.0, 86_399.0, 86_400.0 + 7_200.0])
    np.testing.assert_array_equal(A.hour_of_day(t), [0, 0, 1, 23, 2])


def test_policy_sweep_matches_brute_force():
    rng = np.random.default_rng(0)
    y = (rng.random(5000) < 0.01).astype(int)
    p = np.clip(rng.random(5000) * 0.3 + 0.6 * y, 0, 1)
    p[:50] = 0.5  # ties
    sweep = A.policy_sweep(p, y, thresholds=[0.1, 0.5, 0.7, 2.0])
    for row in sweep:
        m = p >= row["threshold"]
        assert row["alerts"] == int(m.sum()) and row["tp"] == int(y[m].sum())
        assert row["alerts_per_1000"] == pytest.approx(1000 * m.mean())
    assert sweep[-1]["alerts"] == 0 and sweep[-1]["precision"] is None
    default = A.policy_sweep(p, y)
    alerts = [r["alerts"] for r in default]
    assert alerts == sorted(alerts, reverse=True)


def test_default_plan_suites():
    z, zk, u = A.default_plan("zenodo_v7"), A.default_plan("zenodo_v7", "key"), A.default_plan("ulb")
    assert z.families[:2] == ("reference", "key") and "learning_curve" in z.families
    assert zk.families == ("reference", "key")
    assert u.families == A.ULB_FAMILIES and "smote" not in A.default_plan("ulb", "key").families
    assert z.drop_top == tuple(range(4, 21)) and z.flip_fracs == (0.2, 0.5)
    with pytest.raises(ValueError):
        A.default_plan("ulb", "everything")


# ------------------------------------------------------------------------------ ablation pipeline
SMALL = A.Plan(families=A.ZENODO_FAMILIES, drop_top=(2, 4), noise_sd=(1.0, 3.0), noise_seeds=2, shuffle_seeds=1,
               flip_fracs=(0.5,), flip_seeds=2, learning_curve=(1, 5), lc_draws=2, lc_exhaustive_single=False)


def test_run_ablations_stress_suite_on_synthetic(art_a, frame_a, tmp_path):
    rep = A.run_ablations(art_a, frame_a, plan=SMALL, num_threads=1, B=50, figures_dir=tmp_path)
    json.dumps(clean_json(rep), allow_nan=False)
    for key in ("dataset", "model_id", "label", "setup", "feature_rank", "results", "summary", "key_ablations",
                "planning_check", "figures", "first_k_below_0.9"):
        assert key in rep, key
    assert "POST-HOC" in rep["label"] and "TEST" in rep["label"]
    assert rep["setup"]["lgbm"]["rounds"] == art_a.metadata["best_iteration"]
    lr_choice = json.loads((art_a.path / "baseline_lr.json").read_text())["choice"]
    assert (rep["setup"]["lr"]["C"], rep["setup"]["lr"]["class_weight"]) == (lr_choice["C"], lr_choice["class_weight"])
    rows = rep["results"]
    fams = [r["family"] for r in rows]
    assert fams[0] == "reference" and fams[1:5] == ["key"] * 4  # key ablations first
    n_frauds = rows[0]["train_frauds"]
    expected = 1 + 4 + 2 + 2 * 2 + 1 + 2 + (2 + 2 + 1)  # ref, key, drop, noise, shuffle, flip, lc (1, 5, all)
    assert len(rows) == expected
    ref = rows[0]
    assert ref["lgbm_pr_auc"] > 0.5 and ref["lr_pr_auc"] > 0.5 and ref["lgbm_pr_auc_ci95"][0] <= ref["lgbm_pr_auc"]
    shuffle = [r for r in rows if r["name"] == "shuffled labels"]
    assert all(r["lgbm_pr_auc"] < ref["lgbm_pr_auc"] for r in shuffle)
    key = rep["key_ablations"]
    assert [k["name"] for k in key] == ["drop {v12, v14, v17, amount}", "drop top 12", "noise 2 SD", "shuffled labels"]
    assert key[0]["n_features"] == 25 and key[1]["n_features"] == 17
    assert "lgbm_delta_vs_reference" in key[0]  # CI families get paired deltas
    flips = [r for r in rows if r["family"] == "label_flip"]
    assert all(r["train_frauds"] == n_frauds - r["flipped"] for r in flips)
    lc = [r for r in rows if r["family"] == "learning_curve"]
    assert sorted({r["setting"] for r in lc}) == [1, 5, n_frauds]
    assert all(r["train_frauds"] == r["setting"] for r in lc)
    assert {it["setting"] for it in rep["summary"]["noise"]} == {1.0, 3.0}
    assert all(it["n"] == 2 for it in rep["summary"]["noise"])
    assert set(rep["planning_check"]) >= {"drop_top8_lgbm_pr_auc", "first_k_below_0.9_lgbm",
                                          "shuffled_labels_max_lgbm_pr_auc"}
    assert rep["planning_check"]["drop_top8_lgbm_pr_auc"]["ok"] is None  # k = 8 was not in this plan
    for f in rep["figures"]:
        assert Path(f).is_file() and Path(f).name.startswith("ablate_synthetic_")
    assert {Path(f).name for f in rep["figures"]} == {
        "ablate_synthetic_drop_top.png", "ablate_synthetic_noise.png", "ablate_synthetic_learning_curve.png",
        "ablate_synthetic_summary.png"}


def test_run_ablations_ulb_families_on_synthetic(art_a, frame_a):
    plan = replace(A.default_plan("ulb"), flip_seeds=1, flip_fracs=(0.2,), smote_ratio=0.1, rounds=10)
    rep = A.run_ablations(art_a, frame_a, plan=plan, num_threads=1, B=30)
    rows = {r["family"]: r for r in rep["results"]}
    assert list(rows) == ["reference", "label_flip", "is_unbalance", "hour", "smote"]
    assert rows["is_unbalance"]["lr_pr_auc"] is None and rows["is_unbalance"]["lgbm_pr_auc"] is not None
    by_rounds = rows["is_unbalance"]["lgbm_pr_auc_by_rounds"]
    assert list(by_rounds) == ["10"] and by_rounds["10"] == rows["is_unbalance"]["lgbm_pr_auc"]  # capped at rounds
    assert rows["hour"]["n_features"] == 30
    legit = int((rows["reference"]["train_rows"]) - rows["reference"]["train_frauds"])
    assert rows["smote"]["train_frauds"] == round(0.1 * legit)
    assert rows["smote"]["train_rows"] == rows["reference"]["train_rows"] + rows["smote"]["synthetic_rows"]
    for fam in ("label_flip", "hour", "smote"):
        d = rows[fam]["lgbm_delta_vs_reference"]
        assert d["ci95"][0] <= d["point"] <= d["ci95"][1]
    assert "REDUCED" in rep["setup"]["lgbm"]["rounds_note"] and rep["setup"]["lgbm"]["rounds"] == 10
    assert set(rep["planning_check"]) == {"reference_lgbm_pr_auc", "reference_lr_pr_auc",
                                          "is_unbalance_lgbm_pr_auc", "hour_lgbm_pr_auc",
                                          "hour_minus_reference_lgbm"}


def test_run_ablations_rejects_unknown_family(art_a, frame_a):
    with pytest.raises(ValueError):
        A.run_ablations(art_a, frame_a, plan=A.Plan(families=("reference", "bogus")), num_threads=1, B=0)


# ------------------------------------------------------------------------------ transfer pieces
def _reference(p: np.ndarray) -> dict:
    from fraudrt.modeling.drift import bin_fractions, decile_edges

    e = decile_edges(p)
    return {"edges": e.tolist(), "ref_fracs": bin_fractions(p, e).tolist()}


def test_score_psi_stream_quiet_on_same_distribution_and_alarms_on_shift():
    rng = np.random.default_rng(0)
    ref = _reference(rng.beta(1, 50, 20_000))
    same = T.score_psi_stream(rng.beta(1, 50, 5_000), ref, window=1000, min_n_alarm=200)
    assert same["summary"]["n"] == 5 and same["summary"]["max"] < 0.05
    assert same["n_windows_alarm"] == 0 and same["first_alarm_n"] is None
    shifted = T.score_psi_stream(rng.beta(1, 5, 3_000), ref, window=1000, min_n_alarm=200)
    assert shifted["summary"]["min"] >= 0.25 and shifted["n_windows_alarm"] == 3
    assert shifted["first_alarm_n"] == 200 and set(shifted["prefix"]) >= {"100", "500", "1000"}


def test_alert_rate_test_replays_the_monitor_rule():
    steady = np.zeros(20_000, dtype=np.int64)
    steady[::500] = 1  # exactly 2 per 1,000
    res = T.alert_rate_test(steady, 2.0, window=1000, min_n=200, p_alarm=1e-3)
    assert res["every_tx"]["alarms"] == 0 and res["non_overlapping"]["alarms"] == 0
    assert res["non_overlapping"]["n_windows"] == 20 and res["every_tx"]["n_tests"] == 20_000 - 199
    burst = steady.copy()
    burst[10_000:10_100] = 1  # 100 alerts in 100 transactions
    res = T.alert_rate_test(burst, 2.0, window=1000, min_n=200, p_alarm=1e-3)
    assert res["every_tx"]["alarms"] > 0 and res["non_overlapping"]["alarms"] == 1
    assert res["every_tx"]["max_alerts_in_window"] >= 100


def test_feature_shift_ranks_the_shifted_feature_first():
    rng = np.random.default_rng(0)
    a = rng.normal(size=(5000, 3))
    b = rng.normal(size=(5000, 3))
    b[:, 1] = b[:, 1] * 3 + 2
    res = T.feature_shift(a, b, ["x", "y", "z"])
    assert res["features"][0]["feature"] == "y" and res["features"][0]["psi"] > 1.0
    assert res["n_psi_ge_0.25"] == 1 and res["features"][-1]["psi"] < 0.05
    assert res["features"][0]["sd_cur"] == pytest.approx(3.0, rel=0.05)


def test_domain_classifier_separates_variance_shift_that_lr_cannot():
    rng = np.random.default_rng(0)
    a = rng.normal(size=(4000, 29))
    b = rng.normal(size=(2000, 29)) * 2.0  # same centre, larger scale
    res = T.domain_classifier(a, b, rounds=60, num_threads=1)
    assert res["lgbm"]["roc_auc"] > 0.9 and abs(res["lr"]["roc_auc"] - 0.5) < 0.1
    same = T.domain_classifier(a, rng.normal(size=(2000, 29)), rounds=60, num_threads=1)
    assert abs(same["lgbm"]["roc_auc"] - 0.5) < 0.08
    assert "time_split" not in res


def test_check_semantics():
    assert T.check(0.75, {"expected": 0.72, "tolerance": 0.03})["ok"] is True
    assert T.check(0.76, {"expected": 0.72, "tolerance": 0.03})["ok"] is False
    assert T.check(0.004, {"max": 0.01})["ok"] is True and T.check(0.02, {"max": 0.01})["ok"] is False
    assert T.check(10, {"min": 9, "max": 12})["ok"] is True and T.check(13, {"min": 9, "max": 12})["ok"] is False
    assert T.check(None, {"min": 0.6})["ok"] is None


def test_run_transfer_on_two_synthetic_domains(art_a, frame_a, art_b, frame_b, tmp_path):
    rep = T.run_transfer(art_a, frame_a, art_b, frame_b, window=200, min_n_alarm=50, domain_rounds=40,
                         num_threads=1, figures_dir=tmp_path)
    json.dumps(clean_json(rep), allow_nan=False)
    for key in ("models", "ulb_on_zenodo", "zenodo_on_ulb", "feature_shift", "domain_classifier", "drift",
                "ood_false_positives", "planning_check", "figures", "note"):
        assert key in rep, key
    uz = rep["ulb_on_zenodo"]
    assert uz["target_splits"] == "val+test"
    assert uz["alerts"]["n"] == int(frame_b["split"].isin(("val", "test")).sum())
    assert set(uz["by_split"]) == {"test", "val+test", "all"}
    assert uz["ratio_to_expected"] == pytest.approx(
        uz["alerts"]["model_only"]["alerts_per_1000"] / uz["policy"]["expected_alerts_per_1000_val"])
    assert rep["zenodo_on_ulb"]["target_splits"] == "test"
    assert rep["domain_classifier"]["lgbm"]["roc_auc"] > 0.9  # rescaled + shifted features
    assert rep["feature_shift"]["n_features"] == 29 and rep["feature_shift"]["n_psi_ge_0.25"] >= 20
    sp = rep["drift"]["score_psi"]
    assert set(sp) == {"ulb_own_test", "zenodo_own_test", "zenodo_through_ulb_test", "ulb_through_zenodo_test"}
    assert sp["ulb_own_test"]["summary"]["n"] == len(frame_a[frame_a["split"] == "test"]) // 200
    ood = rep["ood_false_positives"]
    assert ood["ulb"]["rows"] == int(frame_a["split"].isin(("val", "test")).sum())
    assert ood["ulb"]["ood"] <= 2  # own val+test rows: a lone log-normal amount may poke out of the envelope
    assert ood["cross"]["zenodo_val_test_under_ulb_envelope"]["ood"] > 10 * max(ood["ulb"]["ood"], 1)
    assert set(rep["planning_check"]) == set(T.PLANNING_EXPECTED)
    assert {Path(f).name for f in rep["figures"]} == {"transfer_feature_shift.png", "transfer_score_psi.png",
                                                      "transfer_alert_rates.png"}
    assert all(Path(f).is_file() for f in rep["figures"])


def test_notebook_plot_helpers_write_pngs(tmp_path):
    rng = np.random.default_rng(0)
    y = (rng.random(4000) < 0.01).astype(int)
    p = np.clip(rng.beta(1, 200, 4000) + 0.7 * y, 0, 1)
    sweep = A.policy_sweep(p, y)
    marks = {"t_block": A.policy_sweep(p, y, [0.6])[0], "t_review": A.policy_sweep(p, y, [0.02])[0],
             "never": A.policy_sweep(p, y, [2.0])[0]}  # a threshold with no alerts is skipped
    f1 = A.plot_policy_sweep(tmp_path / "sweep.png", sweep, marks, "sweep")
    f2 = T.plot_score_distributions(tmp_path / "scores.png", {"legit": p[y == 0], "fraud": p[y == 1]},
                                    {"t_review": 0.02, "t_block": None}, "scores")
    assert f1.is_file() and f1.stat().st_size > 10_000 and f2.is_file() and f2.stat().st_size > 10_000
