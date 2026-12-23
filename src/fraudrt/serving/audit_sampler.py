"""Audit sample over ALLOW traffic: the label-bias mechanism, and its Horvitz-Thompson estimator.

Only BLOCK/REVIEW rows reach an analyst, so their labels are model-selected (biased) and ALLOW rows are
never checked. A small deterministic random sample of ALLOW traffic is turned into AUDIT alerts (the
customer decision stays ALLOW); each audited row carries weight ``1/pi``, so the weighted sum of audited
frauds estimates the frauds the policy let through, unbiased in expectation.

* **Selection** ``u = sha256(f"{run_id}:{transaction_id}")[:16] / 2**64``, selected iff ``u < pi``. It is a
  Poisson sample (independent Bernoulli per row), reproducible per run, and a resend of the same id in the
  same run gets the same answer.
* **Inclusion probability** ``pi``: the base rate from the model metadata ``audit`` block (ULB 0.01%,
  Zenodo 0.2%), or ``near_miss_rate`` (5%) for scores ``s >= near_miss_frac * t_review`` (the near-miss
  stratum).
* **Estimate** ``T = sum(y_i / pi_i)`` over audited rows, variance ``sum((1 - pi_i) y_i / pi_i**2)`` (the
  unbiased Poisson-sampling estimator), and a one-sided 95% Clopper-Pearson upper bound per stratum
  (Bonferroni over strata) scaled by the stratum's ALLOW population.

At demo rates the sample is far too small to estimate anything precise; :func:`power_table` and
:func:`simulate_ht` quantify that honestly, and :mod:`fraudrt.replay.audit_report` builds the report's
power table and 10,000-run simulation on the frozen artifacts (``reports/metrics/audit_sampling.json``).
:func:`selection_us` and :meth:`AuditSampler.inclusion_probs` are the vectorized forms of the selection rule
and of ``pi`` (bit-identical to the scalar ones the service uses).
"""

from __future__ import annotations

import hashlib
import math
from typing import Any, Mapping, Sequence

import numpy as np
from scipy import stats

_TWO64 = float(2**64)
Z95 = 1.959963984540054


def selection_u(run_id: str, transaction_id: str) -> float:
    """Deterministic uniform in [0, 1) for (run_id, transaction_id)."""
    digest = hashlib.sha256(f"{run_id}:{transaction_id}".encode()).hexdigest()
    return int(digest[:16], 16) / _TWO64


def selection_us(run_id: str, transaction_ids: Sequence[str]) -> np.ndarray:
    """:func:`selection_u` for many ids of one run (bit-identical values; the ``run_id:`` prefix is hashed once
    and the digest state copied per id, which is what makes 10,000-run simulations affordable)."""
    prefix = hashlib.sha256(f"{run_id}:".encode())
    out = np.empty(len(transaction_ids), dtype=np.float64)
    for i, tid in enumerate(transaction_ids):
        h = prefix.copy()
        h.update(tid.encode())
        out[i] = int.from_bytes(h.digest()[:8], "big") / _TWO64
    return out


class AuditSampler:
    """Two-stratum Poisson sampler over ALLOW rows (base and near-miss)."""

    def __init__(self, base_rate: float, near_miss_rate: float, near_miss_threshold: float | None) -> None:
        for name, rate in (("base_rate", base_rate), ("near_miss_rate", near_miss_rate)):
            if not 0.0 <= float(rate) <= 1.0:
                raise ValueError(f"{name} must be in [0, 1], got {rate}")
        self.base_rate = float(base_rate)
        self.near_miss_rate = float(near_miss_rate)
        self.near_miss_threshold = None if near_miss_threshold is None else float(near_miss_threshold)

    @classmethod
    def from_metadata(cls, meta: Mapping[str, Any], audit_cfg: Any, dataset: str) -> "AuditSampler":
        """Rates from ``meta["audit"]``; the config's ``[audit]`` section is the fallback for missing keys."""
        a = dict(meta.get("audit") or {})
        base = a["base_rate"] if a.get("base_rate") is not None else audit_cfg.base_rate_for(dataset)
        rate = a["near_miss_rate"] if a.get("near_miss_rate") is not None else audit_cfg.near_miss_rate
        if "near_miss_threshold" in a:
            thr = a["near_miss_threshold"]
        else:
            t_review = (meta.get("policy") or {}).get("t_review")
            frac = a.get("near_miss_frac", audit_cfg.near_miss_frac)
            thr = None if t_review is None else float(frac) * float(t_review)
        return cls(float(base), float(rate), thr)

    def inclusion_prob(self, s: float) -> float:
        """pi for an ALLOW row with calibrated score ``s``."""
        if self.near_miss_threshold is not None and s >= self.near_miss_threshold:
            return self.near_miss_rate
        return self.base_rate

    def inclusion_probs(self, scores: np.ndarray) -> np.ndarray:
        """:meth:`inclusion_prob` over an array of calibrated scores (same comparison, vectorized)."""
        s = np.asarray(scores, dtype=np.float64).reshape(-1)
        pi = np.full(s.shape, self.base_rate, dtype=np.float64)
        if self.near_miss_threshold is not None:
            pi[s >= self.near_miss_threshold] = self.near_miss_rate
        return pi

    def with_base_rate(self, base_rate: float) -> "AuditSampler":
        """The same strata with another base rate (power analysis)."""
        return AuditSampler(base_rate, self.near_miss_rate, self.near_miss_threshold)

    def select(self, run_id: str, transaction_id: str, s: float) -> tuple[bool, float | None]:
        """(selected, weight = 1/pi if selected else None)."""
        pi = self.inclusion_prob(s)
        if pi > 0.0 and selection_u(run_id, transaction_id) < pi:
            return True, 1.0 / pi
        return False, None

    def to_dict(self) -> dict:
        """The sampler's rates and near-miss threshold."""
        return {
            "base_rate": self.base_rate,
            "near_miss_rate": self.near_miss_rate,
            "near_miss_threshold": self.near_miss_threshold,
        }


def clopper_pearson_upper(k: int, n: int, alpha: float = 0.05) -> float:
    """One-sided (1 - alpha) Clopper-Pearson upper bound on a binomial rate; 1.0 when n == 0 or k == n."""
    if n <= 0 or k >= n:
        return 1.0
    return float(stats.beta.ppf(1.0 - alpha, k + 1, n - k))


def ht_estimate(
    labels: np.ndarray,
    pis: np.ndarray,
    *,
    stratum: np.ndarray | None = None,
    n_population: Mapping[Any, int] | None = None,
) -> dict:
    """Horvitz-Thompson estimate of missed frauds in ALLOW traffic from the audited rows.

    ``labels`` (0/1) and ``pis`` describe the audited rows only. Strata default to the distinct ``pi``
    values. ``n_population[stratum]`` is the stratum's ALLOW row count (a stratum may appear there with no
    audited row); when absent it is estimated as ``n_h / pi_h``. ``cp_upper_95`` sums per-stratum one-sided
    Clopper-Pearson rate bounds at level ``0.05 / n_strata`` times the stratum population (None when a
    stratum has neither audits nor a known population).
    """
    y = np.asarray(labels, dtype=np.float64).reshape(-1)
    pi = np.asarray(pis, dtype=np.float64).reshape(-1)
    if y.shape != pi.shape:
        raise ValueError("labels and pis differ in length")
    if np.any((pi <= 0) | (pi > 1)):
        raise ValueError("inclusion probabilities must be in (0, 1]")
    keys = pi.tolist() if stratum is None else list(np.asarray(stratum, dtype=object).reshape(-1))
    if len(keys) != len(y):
        raise ValueError("stratum and labels differ in length")
    estimate = float(np.sum(y / pi))
    variance = float(np.sum((1.0 - pi) * y / pi**2))
    se = math.sqrt(variance)
    pop = dict(n_population or {})
    strata_keys = list(dict.fromkeys([*keys, *pop]))
    alpha_h = 0.05 / max(len(strata_keys), 1)
    strata: list[dict] = []
    upper: float | None = 0.0 if strata_keys else None
    for key in strata_keys:
        m = np.array([k == key for k in keys], dtype=bool).reshape(-1)
        n_h, k_h = int(m.sum()), int(y[m].sum())
        pi_h = float(pi[m][0]) if n_h else (float(key) if stratum is None else None)
        n_pop = float(pop[key]) if key in pop else (n_h / pi_h if n_h else None)
        ub = None if n_pop is None else clopper_pearson_upper(k_h, n_h, alpha_h) * n_pop
        upper = None if upper is None or ub is None else upper + ub
        strata.append(
            {
                "stratum": key,
                "pi": pi_h,
                "n_audited": n_h,
                "n_found": k_h,
                "n_population": n_pop,
                "population_estimated": key not in pop,
                "estimate": float(np.sum(y[m] / pi[m])),
                "cp_upper": ub,
            }
        )
    return {
        "estimate": estimate,
        "variance": variance,
        "se": se,
        "ci95_normal": [max(0.0, estimate - Z95 * se), estimate + Z95 * se],
        "n_audited": int(len(y)),
        "n_found": int(y.sum()),
        "cp_upper_95": upper,
        "strata": strata,
        "method": "Horvitz-Thompson (Poisson sampling); one-sided Clopper-Pearson upper bound, Bonferroni over strata",
    }


def power_table(pis: Sequence[float], n_allow: int, expected_missed: float) -> list[dict]:
    """For each inclusion probability: expected audits, P(>= 1 missed fraud found), HT se and 95% CI width.

    ``expected_missed`` frauds are spread over ``n_allow`` ALLOW rows; each fraud is audited independently
    with probability ``pi``.
    """
    rows = []
    F = float(expected_missed)
    for p in pis:
        p = float(p)
        se = math.sqrt(F * (1.0 - p) / p) if p > 0 else math.inf
        rows.append(
            {
                "pi": p,
                "expected_audits": p * n_allow,
                "expected_found": p * F,
                "p_at_least_one": 1.0 - (1.0 - p) ** F,
                "ht_se": se,
                "ci95_width": 2.0 * Z95 * se,
                "ci95_width_rel": (2.0 * Z95 * se / F) if F > 0 else None,
            }
        )
    return rows


def simulate_ht(
    transaction_ids: Sequence[str],
    labels: np.ndarray,
    scores: np.ndarray,
    sampler: AuditSampler,
    *,
    n_runs: int = 10_000,
    run_prefix: str = "sim",
) -> dict:
    """Replay the real hash selection over ``n_runs`` run_ids on fixed ALLOW traffic.

    Only fraud rows enter the HT sum, so only they are hashed per run; the expected audit count uses
    all rows. The mean estimate should equal the true missed count (``labels.sum()``).
    """
    y = np.asarray(labels).astype(bool).reshape(-1)
    pis_all = sampler.inclusion_probs(scores)
    fraud_idx = np.flatnonzero(y)
    tids = [transaction_ids[i] for i in fraud_idx]
    fp = pis_all[fraud_idx]
    est = np.zeros(n_runs)
    found = np.zeros(n_runs, dtype=np.int64)
    for r in range(n_runs):
        sel = selection_us(f"{run_prefix}-{r}", tids) < fp
        found[r] = int(sel.sum())
        est[r] = float(np.sum(1.0 / fp[sel])) if found[r] else 0.0
    true = int(y.sum())
    return {
        "n_runs": int(n_runs),
        "true_missed": true,
        "mean_estimate": float(est.mean()),
        "sd_estimate": float(est.std(ddof=1)) if n_runs > 1 else 0.0,
        "se_of_mean": float(est.std(ddof=1) / math.sqrt(n_runs)) if n_runs > 1 else 0.0,
        "bias": float(est.mean() - true),
        "p_found_any": float((found > 0).mean()),
        "mean_found": float(found.mean()),
        "expected_audits": float(pis_all.sum()),
    }
