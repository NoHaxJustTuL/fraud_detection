"""Audit sampler: deterministic hash selection, strata, Horvitz-Thompson estimate, power table, simulation."""

from __future__ import annotations

import hashlib
import math

import numpy as np
import pytest
from scipy import stats

from fraudrt.config import load_config
from fraudrt.serving.audit_sampler import (
    AuditSampler,
    clopper_pearson_upper,
    ht_estimate,
    power_table,
    selection_u,
    simulate_ht,
)


def test_selection_u_is_the_documented_hash():
    digest = hashlib.sha256(b"run-1:T-1").hexdigest()
    assert selection_u("run-1", "T-1") == int(digest[:16], 16) / 2**64
    assert selection_u("run-1", "T-1") == selection_u("run-1", "T-1") != selection_u("run-2", "T-1")
    u = np.array([selection_u("run-x", f"T-{i}") for i in range(20_000)])
    assert u.min() >= 0.0 and u.max() < 1.0
    assert stats.kstest(u, "uniform").pvalue > 1e-3


def test_strata_and_weights():
    s = AuditSampler(base_rate=0.002, near_miss_rate=0.05, near_miss_threshold=0.1)
    assert s.inclusion_prob(0.0999) == 0.002 and s.inclusion_prob(0.1) == 0.05
    assert AuditSampler(0.002, 0.05, None).inclusion_prob(0.99) == 0.002
    picks = [s.select("run-1", f"T-{i}", 0.5) for i in range(20_000)]
    rate = np.mean([p for p, _ in picks])
    assert abs(rate - 0.05) < 4 * math.sqrt(0.05 * 0.95 / 20_000)
    assert {w for p, w in picks if p} == {20.0} and {w for p, w in picks if not p} == {None}
    assert AuditSampler(0.0, 0.0, None).select("r", "t", 0.0) == (False, None)
    with pytest.raises(ValueError):
        AuditSampler(1.5, 0.05, None)


def test_from_metadata_prefers_metadata_then_config():
    cfg = load_config().audit
    meta = {"audit": {"base_rate": 0.01, "near_miss_rate": 0.2, "near_miss_threshold": 0.05}, "policy": {"t_review": 0.4}}
    s = AuditSampler.from_metadata(meta, cfg, "ulb")
    assert (s.base_rate, s.near_miss_rate, s.near_miss_threshold) == (0.01, 0.2, 0.05)
    s = AuditSampler.from_metadata({"policy": {"t_review": 0.4}}, cfg, "zenodo")
    assert (s.base_rate, s.near_miss_rate) == (0.002, 0.05) and s.near_miss_threshold == pytest.approx(0.1)
    s = AuditSampler.from_metadata({"policy": {"t_review": None}}, cfg, "ulb")
    assert s.base_rate == 0.0001 and s.near_miss_threshold is None


def test_ht_estimate_by_hand():
    est = ht_estimate(np.array([1, 0, 1]), np.array([0.5, 0.5, 0.1]))
    assert est["estimate"] == pytest.approx(2.0 + 10.0)
    assert est["variance"] == pytest.approx(0.5 / 0.25 + 0.9 / 0.01)
    assert est["se"] == pytest.approx(math.sqrt(92.0))
    assert (est["n_audited"], est["n_found"]) == (3, 2)
    by_pi = {s["pi"]: s for s in est["strata"]}
    assert by_pi[0.5]["n_population"] == 4.0 and by_pi[0.5]["population_estimated"] is True
    assert est["cp_upper_95"] >= est["estimate"] * 0.5


def test_ht_estimate_with_populations_and_no_audits():
    empty = ht_estimate(np.array([]), np.array([]), n_population={0.001: 50_000})
    assert empty["estimate"] == 0.0 and empty["n_audited"] == 0
    assert empty["cp_upper_95"] == 50_000.0  # nothing audited: no information
    est = ht_estimate(np.zeros(30), np.full(30, 0.001), n_population={0.001: 30_000, 0.05: 400})
    assert est["estimate"] == 0.0
    strata = {s["stratum"]: s for s in est["strata"]}
    # the near-miss stratum had no audits, so its bound is its population
    assert strata[0.05]["cp_upper"] == 400.0
    assert strata[0.001]["cp_upper"] == pytest.approx(clopper_pearson_upper(0, 30, 0.025) * 30_000)
    assert est["cp_upper_95"] == pytest.approx(strata[0.001]["cp_upper"] + 400.0)
    named = ht_estimate(np.array([1]), np.array([0.2]), stratum=np.array(["near_miss"]), n_population={"near_miss": 10})
    assert named["strata"][0]["stratum"] == "near_miss" and named["estimate"] == 5.0
    with pytest.raises(ValueError):
        ht_estimate(np.array([1]), np.array([0.0]))


def test_clopper_pearson_upper():
    assert clopper_pearson_upper(0, 0) == 1.0 and clopper_pearson_upper(5, 5) == 1.0
    assert clopper_pearson_upper(0, 100) == pytest.approx(1 - 0.05 ** (1 / 100))
    assert clopper_pearson_upper(3, 100) > 0.03


def test_power_table():
    rows = power_table([0.0001, 0.002, 0.05], n_allow=60_000, expected_missed=15)
    assert [r["expected_audits"] for r in rows] == pytest.approx([6.0, 120.0, 3000.0])
    assert rows[0]["p_at_least_one"] == pytest.approx(1 - (1 - 0.0001) ** 15)
    p_any = [r["p_at_least_one"] for r in rows]
    width = [r["ci95_width"] for r in rows]
    assert p_any == sorted(p_any) and width == sorted(width, reverse=True)
    assert rows[1]["ht_se"] == pytest.approx(math.sqrt(15 * 0.998 / 0.002))


def test_ht_is_unbiased_over_run_ids():
    """Mean HT estimate over many run_ids equals the true missed count (both strata), via the real hash."""
    rng = np.random.default_rng(3)
    n = 4000
    scores = rng.uniform(0.0, 0.2, n)
    labels = np.zeros(n, dtype=int)
    labels[rng.choice(n, 24, replace=False)] = 1
    tids = [f"ULB-{i:06d}" for i in range(n)]
    sampler = AuditSampler(base_rate=0.05, near_miss_rate=0.25, near_miss_threshold=0.15)
    sim = simulate_ht(tids, labels, scores, sampler, n_runs=4000, run_prefix="unbiased")
    assert sim["true_missed"] == 24
    assert abs(sim["bias"]) < 4 * sim["se_of_mean"], sim
    assert sim["expected_audits"] == pytest.approx(sum(sampler.inclusion_prob(s) for s in scores))
    # the per-run variance estimator matches the spread of the estimates on average
    pis = np.array([sampler.inclusion_prob(s) for s in scores[labels == 1]])
    true_var = float(np.sum((1 - pis) / pis))
    assert sim["sd_estimate"] ** 2 == pytest.approx(true_var, rel=0.15)


def test_ht_estimate_matches_select_end_to_end():
    """Selecting with AuditSampler.select and estimating with ht_estimate recovers the truth on average."""
    rng = np.random.default_rng(11)
    n = 1500
    scores = rng.uniform(0.0, 0.1, n)
    labels = (rng.random(n) < 0.01).astype(int)
    tids = [f"T{i}" for i in range(n)]
    sampler = AuditSampler(base_rate=0.1, near_miss_rate=0.4, near_miss_threshold=0.08)
    estimates = []
    for r in range(600):
        picked = [(labels[i], sampler.inclusion_prob(scores[i])) for i in range(n) if sampler.select(f"run-{r}", tids[i], scores[i])[0]]
        y, pi = (np.array(v) for v in zip(*picked)) if picked else (np.array([]), np.array([]))
        estimates.append(ht_estimate(y, pi)["estimate"])
    estimates = np.array(estimates)
    assert abs(estimates.mean() - labels.sum()) < 4 * estimates.std(ddof=1) / math.sqrt(len(estimates))
