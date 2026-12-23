"""Metrics unit tests (fast, synthetic): ranking metrics vs sklearn, the oracle recall, bootstrap shapes and
pairing, policy/cost metrics on hand-checked examples, and the planning check."""

from __future__ import annotations

import math

import numpy as np
import pytest
from sklearn.metrics import average_precision_score, roc_auc_score

from fraudrt.modeling import metrics as M
from fraudrt.modeling.evaluate import alert_rate_check, planning_check
from fraudrt.modeling.policy import ALLOW, BLOCK, REVIEW


def _data(n=3000, seed=0, decimals=2):
    rng = np.random.default_rng(seed)
    y = (rng.random(n) < 0.05).astype(int)
    s = np.round(rng.normal(size=n) + 1.5 * y, decimals)  # rounding creates many ties
    return y, s


@pytest.mark.parametrize("decimals", [1, 2, 6])
def test_average_precision_and_roc_match_sklearn(decimals):
    y, s = _data(decimals=decimals)
    assert M.average_precision(y, s) == pytest.approx(average_precision_score(y, s), abs=1e-12)
    assert M.roc_auc(y, s) == pytest.approx(roc_auc_score(y, s), abs=1e-12)


def test_weighted_metrics_match_sklearn_sample_weight():
    y, s = _data(decimals=1)
    w = next(M.bootstrap_counts(len(y), B=1, seed=3))
    assert (w == 0).any()  # zero-weight rows are present and must not matter
    assert M.average_precision(y, s, w) == pytest.approx(average_precision_score(y, s, sample_weight=w), abs=1e-12)
    assert M.roc_auc(y, s, w) == pytest.approx(roc_auc_score(y, s, sample_weight=w), abs=1e-12)


def test_counts_weights_equal_duplicated_rows():
    y, s = _data(n=500, decimals=1)
    w = next(M.bootstrap_counts(len(y), B=1, seed=7))
    rep = np.repeat(np.arange(len(y)), w.astype(int))
    assert M.average_precision(y, s, w) == pytest.approx(M.average_precision(y[rep], s[rep]), abs=1e-12)


def test_no_positives_gives_nan():
    assert math.isnan(M.average_precision(np.zeros(10, int), np.arange(10.0)))
    assert math.isnan(M.roc_auc(np.ones(10, int), np.arange(10.0)))


def test_non_finite_scores_rejected():
    with pytest.raises(ValueError):
        M.average_precision(np.array([0, 1]), np.array([0.1, np.nan]))


def test_recall_at_precision_is_oracle_and_correct():
    # sorted: 1 1 1 0 1 1 0 0 0 0 ; precision at cut 6 = 5/6 < 0.9, at cut 3 = 1.0, at cut 5 = 4/5
    s = np.arange(10, 0, -1, dtype=float)
    y = np.array([1, 1, 1, 0, 1, 1, 0, 0, 0, 0])
    r = M.recall_at_precision(y, s, 0.9)
    assert r["oracle"] is True and r["n_flagged"] == 3 and r["recall"] == pytest.approx(3 / 5)
    r = M.recall_at_precision(y, s, 0.8)
    assert r["n_flagged"] == 6 and r["recall"] == 1.0
    assert M.recall_at_precision(np.zeros(5, int), np.arange(5.0))["recall"] == 0.0


def test_bootstrap_counts_shapes_and_determinism():
    a = list(M.bootstrap_counts(100, B=5, seed=1))
    b = list(M.bootstrap_counts(100, B=5, seed=1))
    assert len(a) == 5 and all(w.shape == (100,) and w.sum() == 100 for w in a)
    assert all(np.array_equal(x, z) for x, z in zip(a, b))
    assert not np.array_equal(a[0], a[1])


def test_bootstrap_summary_shapes():
    y, s = _data()
    r = M.RankedScores.from_scores(y, s)
    samples = M.bootstrap({"ap": r.average_precision, "roc": r.roc_auc}, len(y), B=50, seed=0)
    assert set(samples) == {"ap", "roc"} and samples["ap"].shape == (50,)
    summ = M.bootstrap_summary({"ap": r.average_precision}, len(y), B=50, seed=0)["ap"]
    assert summ["B"] == 50 and summ["n_nan"] == 0 and len(summ["ci95"]) == 2
    assert summ["ci95"][0] <= summ["point"] <= summ["ci95"][1]
    assert summ["point"] == pytest.approx(average_precision_score(y, s), abs=1e-12)
    np.testing.assert_array_equal(samples["ap"], M.bootstrap({"ap": r.average_precision}, len(y), 50, 0)["ap"])


def test_paired_delta():
    y, s = _data()
    same = M.paired_delta(y, s, s.copy(), B=30)
    assert same["point"] == 0.0 and same["ci95"] == [0.0, 0.0] and not same["ci_excludes_0"]
    rng = np.random.default_rng(5)
    worse = s + rng.normal(scale=3.0, size=len(s))
    d = M.paired_delta(y, s, worse, B=200)
    assert d["point"] > 0 and d["ci_excludes_0"] and d["frac_delta_le_0"] == 0.0
    # pairing: the delta samples are exactly the difference of per-model samples on shared resamples
    ra, rb = M.RankedScores.from_scores(y, s), M.RankedScores.from_scores(y, worse)
    smp = M.bootstrap({"a": ra.average_precision, "b": rb.average_precision}, len(y), 200, 42)
    ref = M.paired_delta_summary(ra.average_precision(), rb.average_precision(), smp["a"], smp["b"])
    assert ref["ci95"] == d["ci95"]


def _policy_example():
    # 10 rows: 3 BLOCK (2 fraud), 2 REVIEW (1 fraud), 5 ALLOW (1 fraud)
    tiers = np.array([BLOCK, BLOCK, BLOCK, REVIEW, REVIEW, ALLOW, ALLOW, ALLOW, ALLOW, ALLOW], dtype=object)
    y = np.array([1, 1, 0, 1, 0, 1, 0, 0, 0, 0])
    amount = np.array([100.0, 50.0, 7.0, 30.0, 9.0, 20.0, 1.0, 1.0, 1.0, 1.0])
    return y, tiers, amount


def test_policy_metrics_hand_checked():
    y, tiers, amount = _policy_example()
    m = M.policy_metrics(y, tiers, amount, window_days=0.5)
    assert m["confusion_by_tier"][BLOCK] == {"n": 3, "frauds": 2, "legit": 1, "fraud_amount": 150.0}
    assert m["confusion_by_tier"][REVIEW] == {"n": 2, "frauds": 1, "legit": 1, "fraud_amount": 30.0}
    assert m["confusion_by_tier"][ALLOW]["frauds"] == 1 and m["missed_known_frauds"] == 1
    assert m["alerts"] == 5 and m["alerts_per_1000"] == 500.0 and m["alerts_per_event_day"] == 10.0
    assert m["block"]["precision"] == pytest.approx(2 / 3) and m["alert_precision"] == pytest.approx(3 / 5)
    assert m["recall_known_frauds"] == pytest.approx(3 / 4) and m["recall_known_frauds_block"] == pytest.approx(0.5)
    assert m["amount_recall"] == pytest.approx(180.0 / 200.0)
    sv = m["savings"]
    # prevented 180 - 5 * 5 alerts - 10 * 1 false block = 145 ; BLOCK-only 150 - 35 = 115
    assert sv["prevented"] == 180.0 and sv["net"] == 145.0 and sv["block_only"]["net"] == 115.0
    assert len(m["cost_sensitivity"]) == len(M.SENSITIVITY_REVIEW_COSTS) * len(M.SENSITIVITY_FALSE_BLOCK_COSTS)
    row = next(r for r in m["cost_sensitivity"] if r["review_cost"] == 5.0 and r["false_block_cost"] == 10.0)
    assert row["net"] == 145.0 and row["net_block_only"] == 115.0


def test_policy_ood_only_alert_count():
    y, tiers, amount = _policy_example()
    model_tiers = tiers.copy()
    model_tiers[4] = ALLOW  # row 4 is REVIEW only because of OOD
    ood = np.zeros(10, bool)
    ood[4] = True
    m = M.policy_metrics(y, tiers, amount, ood=ood, model_tiers=model_tiers)
    assert m["ood_rows"] == 1 and m["ood_only_alerts"] == 1 and m["alerts_per_event_day"] is None


def test_policy_outcome_weights_equal_duplication():
    y, tiers, amount = _policy_example()
    po = M.PolicyOutcome.from_tiers(y, tiers, amount)
    w = np.array([2, 0, 1, 1, 3, 1, 0, 2, 1, 1], dtype=float)
    rep = np.repeat(np.arange(10), w.astype(int))
    pr = M.PolicyOutcome.from_tiers(y[rep], tiers[rep], amount[rep])
    for name, fn in po.bootstrap_stats().items():
        assert fn(w) == pytest.approx(pr.bootstrap_stats()[name](None)), name


def test_policy_unknown_tier_rejected():
    with pytest.raises(ValueError):
        M.PolicyOutcome.from_tiers(np.array([0]), np.array(["HOLD"], dtype=object), np.array([1.0]))


def test_calibration_summary():
    rng = np.random.default_rng(0)
    p = rng.uniform(0, 0.05, 5000)
    y = (rng.random(5000) < p).astype(int)
    c = M.calibration_summary(p, y)
    assert c["observed_frauds"] == int(y.sum()) and c["expected_frauds"] == pytest.approx(p.sum())
    assert c["expected_frauds_ci95"][0] <= c["expected_frauds"] <= c["expected_frauds_ci95"][1]
    assert sum(r["n"] for r in c["reliability"]) == 5000 and 0 < c["brier"] < 0.05


def test_planning_check_and_alert_rate():
    out = planning_check("ulb", {"k": 858, "test_pr_auc": 0.79, "val_pr_auc": None})
    assert out["k"]["ok"] is True and out["test_pr_auc"]["ok"] is False and out["val_pr_auc"]["ok"] is None
    assert planning_check("synthetic", {"k": 1}) == {}
    a = alert_rate_check(10_000, 20, 1.0)
    assert a["expected_alerts"] == 10.0 and a["ratio"] == 2.0 and a["p_upper"] < 0.01


def test_reliability_interval_accepts_zero_observed_at_small_expected():
    from fraudrt.modeling.calibration import poisson_interval, reliability_table

    assert poisson_interval(0.0) == (0.0, 0.0) and poisson_interval(0.5) == (0.0, 2.0)
    lo, hi = poisson_interval(75.48)
    assert lo < 75.48 < hi
    p = np.full(1000, 0.0005)  # expected 0.5 frauds in the first bin, none observed: consistent
    row = next(r for r in reliability_table(p, np.zeros(1000, int)) if r["n"])
    assert row["expected"] == pytest.approx(0.5) and row["observed"] == 0 and row["observed_in_ci"]
    c = M.calibration_summary(p, np.zeros(1000, int))
    assert c["observed_in_ci"] and c["expected_frauds_ci95"] == [0.0, 2.0]
