"""fit_policy unit tests (plan: no-block, 9-in-top-10, ties at both thresholds, perfect separation, floor R)."""

from __future__ import annotations

import math

import numpy as np

from fraudrt.modeling.policy import ALLOW, BLOCK, REVIEW, decide, fit_policy


def _scores(n_legit: int, fraud_scores, legit_hi=0.5, seed=0):
    rng = np.random.default_rng(seed)
    legit = rng.uniform(0.0, legit_hi, size=n_legit)
    s = np.concatenate([np.asarray(fraud_scores, dtype=float), legit])
    y = np.concatenate([np.ones(len(fraud_scores), int), np.zeros(n_legit, int)])
    return s, y


def test_no_block_when_no_signal():
    rng = np.random.default_rng(1)
    s = rng.uniform(size=5000)
    y = (rng.uniform(size=5000) < 0.01).astype(int)
    pol = fit_policy(s, y)
    assert pol.k_star == 0 and pol.t_block is None
    assert pol.review_slots == 5 and pol.t_review is not None


def test_nine_of_top_ten_and_none_below_gives_no_block():
    top = np.linspace(0.99, 0.90, 10)
    y_top = np.array([1] * 9 + [0])
    rest = np.linspace(0.5, 0.0, 1990)
    s = np.concatenate([top, rest])
    y = np.concatenate([y_top, np.zeros(1990, int)])
    pol = fit_policy(s, y)
    assert pol.k_star == 0 and pol.t_block is None


def test_perfect_separation_blocks_at_lowest_fraud():
    fr = np.linspace(0.999, 0.95, 30)
    s, y = _scores(12000, fr)
    pol = fit_policy(s, y)
    assert pol.k_star == 30 and pol.tp_at_k == 30
    assert pol.t_block == float(fr.min())
    assert pol.review_slots == 12  # floor(12030 / 1000)
    assert pol.decide(float(fr.min())) == BLOCK


def test_review_slots_use_floor():
    s, y = _scores(1999 - 20, np.linspace(0.99, 0.9, 20))
    assert fit_policy(s, y).review_slots == 1  # floor(1999/1000)
    s, y = _scores(999 - 20, np.linspace(0.99, 0.9, 20))
    assert fit_policy(s, y).review_slots == 0


def test_ties_at_both_thresholds_are_all_in_or_all_out():
    # 20 frauds at 0.95, a tie group at 0.80 of 3 frauds + 2 legit, then a tie group at 0.40 of 6 legit
    s = np.concatenate([np.full(20, 0.95), np.full(5, 0.80), np.full(6, 0.40), np.linspace(0.3, 0.0, 3000)])
    y = np.concatenate([np.ones(20, int), [1, 1, 1, 0, 0], np.zeros(6, int), np.zeros(3000, int)])
    pol = fit_policy(s, y)
    # cut 25: prec 23/25 = 0.92 >= 0.9 -> K* = 25 (last TP lies inside the 0.80 group)
    assert pol.k_star == 25 and pol.t_block == 0.80
    blocked = (s >= pol.t_block).sum()
    assert blocked == 25  # whole tie group in
    # R = floor(3031/1000) = 3 -> largest cut point <= 28 is 25 (the 0.40 group of 6 would overflow)
    assert pol.review_slots == 3 and pol.review_cut == 25 and pol.t_review == 0.80


def test_snap_back_to_last_true_positive():
    # 12 frauds, then 1 legit (prec 12/13 = 0.923 >= 0.9) -> K* snaps back to 12
    s = np.concatenate([np.linspace(0.99, 0.9, 12), [0.85], np.linspace(0.5, 0.0, 3000)])
    y = np.concatenate([np.ones(12, int), [0], np.zeros(3000, int)])
    pol = fit_policy(s, y)
    assert pol.k_star == 12 and math.isclose(pol.t_block, 0.9)


def test_precision_must_hold_at_every_cut_above_k_star():
    # 10 frauds, 3 legit (precision dips to 10/13), then 30 frauds: precision is back at 40/43 = 0.93 at cut 43
    y = np.concatenate([np.ones(10, int), np.zeros(3, int), np.ones(30, int), np.zeros(3000, int)])
    pol = fit_policy(np.linspace(1.0, 0.0, len(y)), y)
    assert pol.k_star == 10 and pol.tp_at_k == 10


def test_decide_and_ood_escalation():
    assert decide(0.9, 0.8, 0.1) == BLOCK
    assert decide(0.2, 0.8, 0.1) == REVIEW
    assert decide(0.05, 0.8, 0.1) == ALLOW
    assert decide(0.05, 0.8, 0.1, ood=True) == REVIEW
    assert decide(0.99, math.inf, math.inf) == ALLOW


def test_expected_alerts_count_ood():
    s, y = _scores(5000, np.linspace(0.99, 0.95, 15))
    ood = np.zeros(len(s), bool)
    ood[-10:] = True
    a = fit_policy(s, y)
    b = fit_policy(s, y, ood)
    assert b.expected_alerts_per_1000 > a.expected_alerts_per_1000
