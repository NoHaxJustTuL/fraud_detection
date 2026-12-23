"""Audit-sampling analysis for the report: ``reports/metrics/audit_sampling.json``
(``fraudrt report-run --audit-analysis``).

PLAN.md "Audit sample (the label-bias mechanism)": the service audits a deterministic Poisson sample of ALLOW
traffic (``sha256(run_id:transaction_id) < pi``; base rate ULB 0.01% / Zenodo 0.2%, a near-miss stratum at 5%
for ``s >= 0.25 * t_review``) and estimates the missed frauds with Horvitz-Thompson (HT). "Honest scope": the
mechanism removes the bias in expectation, but at demo rates the sample is too small to estimate anything.
This module quantifies both claims on the frozen artifacts (``<ds>-latest``, never retrained):

* :func:`traffic_from_frame`: a window (val or test) scored offline exactly as the service decides
  (``predict(raw_score=True, num_threads=1)`` -> Platt -> policy with OOD escalation) and reduced to its ALLOW
  rows, the only rows the sampler can pick. The known labels give the **true missed count**: labelled frauds
  decided ALLOW (the replay engine's definition), so it counts *known* frauds only.
* :func:`design_moments`, :func:`power_rows`: analytic, design-based moments of Poisson sampling at the truth:
  expected audits ``sum(pi)`` (sd ``sqrt(sum(pi (1 - pi)))``), expected frauds among the audits
  ``sum_missed(pi)``, ``P(>= 1 found) = 1 - prod_missed(1 - pi)``, the HT standard error
  ``sqrt(sum_missed((1 - pi) / pi))`` and the approximate (normal) 95% CI width ``2 * 1.96 * se``, plus the
  Clopper-Pearson bound that a *clean* audit (nothing found, the expected number of audits per stratum, rounded)
  would certify.
* :func:`simulate_runs`: the real selection rule over ``n_runs`` run_ids (``audit-sim-00000`` ...). Only
  missed-fraud rows enter the HT numerator, so they alone are hashed for every run: the estimate, its variance
  estimate and the normal CI are exact per run. The audit counts, and the per-run Clopper-Pearson bound that
  needs them, require hashing every ALLOW row; that is done for the first ``exact_runs`` run_ids (a hashed
  subsample) and compared with the analytic Poisson-binomial mean and sd. On those runs the service's own
  estimator (:func:`~fraudrt.serving.audit_sampler.ht_estimate`) must agree with the vectorized estimate.
* :func:`recorded_runs`: for each run in a run DB (``var/run_<ds>.sqlite``), recompute the selection with that
  run_id and check that it equals the rows the service audited; the HT estimate from the held-out labels and
  from the DB feedback (when every audit was resolved).
* :func:`analyse_dataset`, :func:`audit_analysis`: all of the above per dataset, the audit workload per 1,000
  (test and val) against the planning numbers with an explanation, and the honest-scope conclusions;
  :func:`plot_power`, :func:`plot_simulation` draw the two report figures.

Everything is deterministic: there is no random number generator anywhere, only the hash.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np

from fraudrt.serving.audit_sampler import (
    Z95,
    AuditSampler,
    clopper_pearson_upper,
    ht_estimate,
    selection_us,
)

DATASETS = ("ulb", "zenodo_v7")
BASE_RATE_GRID = (0.0001, 0.0005, 0.001, 0.002, 0.005, 0.01, 0.05)
N_RUNS = 10_000
EXACT_RUNS = 1_000
RUN_PREFIX = "audit-sim"
ALPHA = 0.05
QUANTILES = (2.5, 5, 25, 50, 75, 95, 97.5, 99, 99.9)
TERMINAL = ("CONFIRMED_FRAUD", "FALSE_POSITIVE")

# PLAN.md "Honest scope" / "Audit workload" (rounded planning numbers) and the tolerances they are checked with.
PLANNING: dict[str, dict[str, dict[str, float]]] = {
    "ulb": {
        "expected_audits": {"expected": 12.0, "tolerance": 1.5},
        "expected_found": {"expected": 0.15, "tolerance": 0.03},
        "audits_per_1000": {"expected": 0.2, "tolerance": 0.03},
        "true_missed": {"expected": 15.0, "tolerance": 2.0},
    },
    "zenodo_v7": {
        "expected_audits": {"expected": 29.0, "tolerance": 2.0},
        "expected_found": {"expected": 0.0, "tolerance": 1e-9},
        "audits_per_1000": {"expected": 2.3, "tolerance": 0.15},
        "true_missed": {"expected": 0.0, "tolerance": 0.0},
    },
}

Printer = Callable[[str], None]


# ------------------------------------------------------------------------------------- traffic
@dataclass
class AllowTraffic:
    """The ALLOW rows of one scored window, with their calibrated scores, known labels and the sampler."""

    dataset: str
    split: str
    model_id: str
    sampler: AuditSampler
    t_review: float | None
    n_window: int  # every scored row of the window
    n_alerts: int  # decision >= REVIEW after OOD escalation (MODEL + OOD alerts)
    n_ood: int
    known_frauds: int  # labelled frauds in the whole window
    transaction_ids: list[str]  # ALLOW rows only, in window order
    labels: np.ndarray  # known labels of the ALLOW rows (1 = a missed known fraud)
    scores: np.ndarray  # calibrated scores of the ALLOW rows

    @property
    def n_allow(self) -> int:
        """ALLOW rows (the audit population)."""
        return len(self.transaction_ids)

    @property
    def true_missed(self) -> int:
        """Known frauds decided ALLOW (what HT estimates)."""
        return int(np.asarray(self.labels).sum())

    def pis(self) -> np.ndarray:
        """Inclusion probability of every ALLOW row under the configured sampler."""
        return self.sampler.inclusion_probs(self.scores)

    def near_miss(self) -> np.ndarray:
        """Mask of the near-miss stratum (``s >= near_miss_frac * t_review``)."""
        thr = self.sampler.near_miss_threshold
        s = np.asarray(self.scores, dtype=np.float64)
        return np.zeros(s.shape, dtype=bool) if thr is None else s >= thr


def score_window(art: Any, df: Any) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``(calibrated p, decision after OOD escalation, ood mask)`` exactly as the service decides."""
    from fraudrt.features import build_features, raw_matrix
    from fraudrt.modeling.calibration import Platt
    from fraudrt.modeling.lgbm import predict_raw
    from fraudrt.modeling.policy import Policy
    from fraudrt.serving.ood import OodGuard

    meta = art.metadata
    raw = predict_raw(art.booster, build_features(df))
    p = Platt.from_dict(meta["calibration"])(raw)
    ood = OodGuard.from_metadata(meta).is_ood(raw_matrix(df))
    return p, Policy.from_dict(meta["policy"]).decide_many(p, ood), ood


def traffic_from_frame(art: Any, df: Any, audit_cfg: Any, *, split: str) -> AllowTraffic:
    """Score a canonical frame with the artifact and keep its ALLOW rows (see the module docstring)."""
    from fraudrt.modeling.policy import ALLOW

    p, decision, ood = score_window(art, df)
    allow = decision == ALLOW
    y = df["label"].to_numpy().astype(np.int64)
    tids = df["transaction_id"].astype(str).tolist()
    idx = np.flatnonzero(allow)
    return AllowTraffic(
        dataset=art.dataset,
        split=split,
        model_id=art.model_id,
        sampler=AuditSampler.from_metadata(art.metadata, audit_cfg, art.dataset),
        t_review=(art.metadata.get("policy") or {}).get("t_review"),
        n_window=int(len(df)),
        n_alerts=int((~allow).sum()),
        n_ood=int(np.asarray(ood).sum()),
        known_frauds=int(y.sum()),
        transaction_ids=[tids[i] for i in idx],
        labels=y[idx],
        scores=np.asarray(p, dtype=np.float64)[idx],
    )


# ------------------------------------------------------------------------------ design moments
def population(pis: np.ndarray) -> dict[float, int]:
    """ALLOW rows per distinct inclusion probability (the strata, keyed like ``ht_estimate``'s default)."""
    vals, counts = np.unique(np.asarray(pis, dtype=np.float64), return_counts=True)
    return {float(v): int(c) for v, c in zip(vals, counts)}


def design_moments(pis: np.ndarray, labels: np.ndarray) -> dict:
    """Moments of Poisson sampling with inclusion probabilities ``pis`` over rows with known ``labels``."""
    pi = np.asarray(pis, dtype=np.float64).reshape(-1)
    y = np.asarray(labels).astype(bool).reshape(-1)
    if pi.shape != y.shape:
        raise ValueError("pis and labels differ in length")
    pm = pi[y]
    with np.errstate(divide="ignore"):
        var = float(np.sum((1.0 - pm) / pm)) if pm.size else 0.0
    se = math.sqrt(var)
    return {
        "expected_audits": float(pi.sum()),
        "expected_audits_sd": math.sqrt(float(np.sum(pi * (1.0 - pi)))),
        "true_missed": int(y.sum()),
        "expected_found": float(pm.sum()),
        "p_at_least_one": float(1.0 - np.prod(1.0 - pm)) if pm.size else 0.0,
        "ht_se": se,
        "ci95_width": 2.0 * Z95 * se,
        "ci95_width_rel": (2.0 * Z95 * se / pm.size) if pm.size else None,
    }


def cp_upper_if_clean(pis: np.ndarray, alpha: float = ALPHA) -> float:
    """The one-sided Clopper-Pearson bound on missed frauds (Bonferroni over strata, as in ``ht_estimate``) when
    every stratum gets its expected number of audits (rounded half up) and none of them is a fraud."""
    pop = population(pis)
    alpha_h = alpha / max(len(pop), 1)
    return float(sum(clopper_pearson_upper(0, int(math.floor(pi * n + 0.5)), alpha_h) * n for pi, n in pop.items()))


def frauds_for_detection(q: float, pi: float) -> int | None:
    """Smallest number of missed frauds, each audited with probability ``pi``, for P(>= 1 audited) >= ``q``."""
    if pi <= 0.0:
        return None
    if pi >= 1.0:
        return 1
    return int(math.ceil(math.log(1.0 - q) / math.log(1.0 - pi) - 1e-12))


def rate_for_detection(q: float, n_missed: int) -> float | None:
    """Smallest uniform ``pi`` with P(>= 1 of ``n_missed`` frauds audited) >= ``q``."""
    return None if n_missed <= 0 else 1.0 - (1.0 - q) ** (1.0 / n_missed)


def power_rows(traffic: AllowTraffic, base_rates: Sequence[float] = BASE_RATE_GRID,
               designs: Sequence[str] = ("stratified", "uniform")) -> list[dict]:
    """The power table for one window: per design and base rate, the :func:`design_moments` at the truth.

    ``stratified`` keeps the configured near-miss stratum (its rate and threshold) and varies the base rate;
    ``uniform`` samples every ALLOW row at the base rate (no near-miss stratum).
    """
    rows = []
    for design in designs:
        if design not in ("stratified", "uniform"):
            raise ValueError(f"unknown design {design!r}")
        for b in base_rates:
            b = float(b)
            if design == "stratified":
                pi = traffic.sampler.with_base_rate(b).inclusion_probs(traffic.scores)
            else:
                pi = np.full(traffic.n_allow, b, dtype=np.float64)
            m = design_moments(pi, traffic.labels)
            rows.append({
                "dataset": traffic.dataset,
                "split": traffic.split,
                "design": design,
                "base_rate": b,
                "near_miss_rate": traffic.sampler.near_miss_rate if design == "stratified" else None,
                "configured": design == "stratified" and b == traffic.sampler.base_rate,
                "n_window": traffic.n_window,
                "n_allow": traffic.n_allow,
                **m,
                "audits_per_1000": 1000.0 * m["expected_audits"] / traffic.n_window if traffic.n_window else None,
                "cp_upper_if_none_found": cp_upper_if_clean(pi),
                "missed_frauds_for_p50_at_base_rate": frauds_for_detection(0.5, b),
                "missed_frauds_for_p95_at_base_rate": frauds_for_detection(0.95, b),
            })
    return rows


def workload(traffic: AllowTraffic) -> dict:
    """Expected audit workload of one window under the configured sampler, by stratum, next to the alert load."""
    pis, nm = traffic.pis(), traffic.near_miss()
    m = design_moments(pis, traffic.labels)
    n = traffic.n_window
    y = np.asarray(traffic.labels).astype(bool)
    return {
        "split": traffic.split,
        "model_id": traffic.model_id,
        "n_window": n,
        "n_allow": traffic.n_allow,
        "n_base": int((~nm).sum()),
        "n_near_miss": int(nm.sum()),
        "base_rate": traffic.sampler.base_rate,
        "near_miss_rate": traffic.sampler.near_miss_rate,
        "near_miss_threshold": traffic.sampler.near_miss_threshold,
        "t_review": traffic.t_review,
        **m,
        "expected_audits_base": float(pis[~nm].sum()),
        "expected_audits_near_miss": float(pis[nm].sum()),
        "audits_per_1000": 1000.0 * m["expected_audits"] / n if n else None,
        "alerts_model_ood": traffic.n_alerts,
        "alerts_per_1000": 1000.0 * traffic.n_alerts / n if n else None,
        "audits_per_alert": m["expected_audits"] / traffic.n_alerts if traffic.n_alerts else None,
        "ood_rows": traffic.n_ood,
        "known_frauds": traffic.known_frauds,
        "true_missed_base": int((y & ~nm).sum()),
        "true_missed_near_miss": int((y & nm).sum()),
        "cp_upper_if_none_found": cp_upper_if_clean(pis),
    }


# ---------------------------------------------------------------------------------- simulation
def _summary(v: np.ndarray) -> dict:
    v = np.asarray(v, dtype=np.float64)
    if not v.size:
        return {"n": 0}
    q = np.percentile(v, (5, 50, 95))
    return {"n": int(v.size), "mean": float(v.mean()), "sd": float(v.std(ddof=1)) if v.size > 1 else 0.0,
            "min": float(v.min()), "p5": float(q[0]), "p50": float(q[1]), "p95": float(q[2]), "max": float(v.max())}


def _checkpoints(n: int, k: int = 120) -> np.ndarray:
    return np.unique(np.round(np.geomspace(1, n, k)).astype(np.int64)) if n else np.zeros(0, dtype=np.int64)


def simulate_runs(traffic: AllowTraffic, *, n_runs: int = N_RUNS, exact_runs: int = EXACT_RUNS,
                  run_prefix: str = RUN_PREFIX, printer: Printer | None = None) -> dict:
    """The HT estimate over ``n_runs`` run_ids with the service's selection rule (see the module docstring)."""
    if n_runs < 2:
        raise ValueError("n_runs must be >= 2")
    pis, nm = traffic.pis(), traffic.near_miss()
    labels = np.asarray(traffic.labels).astype(np.int64)
    y = labels.astype(bool)
    true = int(y.sum())
    run_ids = [f"{run_prefix}-{r:05d}" for r in range(n_runs)]
    fidx = np.flatnonzero(y)
    ftids = [traffic.transaction_ids[i] for i in fidx]
    fpi = pis[fidx]
    sel = np.zeros((n_runs, fidx.size), dtype=bool)
    if fidx.size:
        for r, rid in enumerate(run_ids):
            sel[r] = selection_us(rid, ftids) < fpi
    w = 1.0 / fpi
    est = sel.astype(np.float64) @ w if fidx.size else np.zeros(n_runs)
    var_hat = sel.astype(np.float64) @ ((1.0 - fpi) / fpi**2) if fidx.size else np.zeros(n_runs)
    se_hat = np.sqrt(var_hat)
    found = sel.sum(axis=1)
    lo, hi = np.maximum(0.0, est - Z95 * se_hat), est + Z95 * se_hat
    design_var = float(np.sum((1.0 - fpi) / fpi))
    sd = float(est.std(ddof=1))
    se_mean = sd / math.sqrt(n_runs)
    # The Monte Carlo SE of the mean from the known design SD: the empirical SD understates it whenever the rare
    # base-stratum finds (each worth 1/base_rate) are under-represented among the run_ids.
    se_design = math.sqrt(design_var / n_runs)
    vals, counts = np.unique(np.round(est, 6), return_counts=True)
    cps = _checkpoints(n_runs)
    running = np.cumsum(est)[cps - 1] / cps

    strata = []
    fnm = nm[fidx]
    for name, pmask, fmask, rate in (("base", ~nm, ~fnm, traffic.sampler.base_rate),
                                     ("near_miss", nm, fnm, traffic.sampler.near_miss_rate)):
        e_h = sel[:, fmask].astype(np.float64) @ w[fmask] if fmask.any() else np.zeros(n_runs)
        strata.append({
            "stratum": name,
            "pi": rate,
            "n_population": int(pmask.sum()),
            "true_missed": int(fmask.sum()),
            "expected_found_per_run": float(fpi[fmask].sum()),
            "mean_found_per_run": float(sel[:, fmask].sum(axis=1).mean()) if fmask.any() else 0.0,
            "mean_estimate": float(e_h.mean()),
            "se_of_mean": float(e_h.std(ddof=1) / math.sqrt(n_runs)),
            "design_sd": math.sqrt(float(np.sum((1.0 - fpi[fmask]) / fpi[fmask]))) if fmask.any() else 0.0,
        })
        strata[-1]["se_of_mean_design"] = strata[-1]["design_sd"] / math.sqrt(n_runs)

    out = {
        "dataset": traffic.dataset,
        "split": traffic.split,
        "model_id": traffic.model_id,
        "n_runs": n_runs,
        "run_ids": f"{run_ids[0]} .. {run_ids[-1]}",
        "selection": "sha256(f'{run_id}:{transaction_id}')[:16 hex] / 2**64 < pi: the service's rule, bit-identical",
        "hashed_per_run": f"the {fidx.size} missed known frauds (the only rows in the HT numerator)",
        "n_allow": traffic.n_allow,
        "true_missed": true,
        "estimate": {
            "mean": float(est.mean()),
            "sd": sd,
            "se_of_mean": se_mean,
            "se_of_mean_design": se_design,
            "mean_ci95_monte_carlo": [float(est.mean() - Z95 * se_design), float(est.mean() + Z95 * se_design)],
            "bias": float(est.mean() - true),
            "bias_in_se_of_mean": float((est.mean() - true) / se_design) if se_design > 0 else 0.0,
            "design_sd": math.sqrt(design_var),
            "quantiles": {f"p{q:g}": float(x) for q, x in zip(QUANTILES, np.percentile(est, QUANTILES))},
            "min": float(est.min()),
            "max": float(est.max()),
            "share_zero": float(np.mean(est == 0.0)),
        },
        "estimate_values": [{"value": float(v), "runs": int(c), "share": float(c / n_runs)} for v, c in zip(vals, counts)],
        "running_mean": {"runs": cps.tolist(), "mean": running.tolist()},
        "found": {
            "mean": float(found.mean()),
            "expected": float(fpi.sum()),
            "p_at_least_one": float(np.mean(found > 0)),
            "p_at_least_one_analytic": float(1.0 - np.prod(1.0 - fpi)) if fidx.size else 0.0,
            "distribution": {str(k): int(c) for k, c in zip(*np.unique(found, return_counts=True))},
        },
        "variance_estimator": {"mean_of_var_hat": float(var_hat.mean()), "design_variance": design_var,
                               "note": "the HT variance estimator is unbiased for the design variance"},
        "normal_ci95_coverage": float(np.mean((lo <= true) & (true <= hi))),
        "strata": strata,
    }
    out["exact_subsample"] = _exact_subsample(traffic, run_ids[:min(exact_runs, n_runs)], pis, nm, labels, fidx,
                                              sel, est, se_hat, printer)
    return out


def _exact_subsample(traffic: AllowTraffic, run_ids: list[str], pis: np.ndarray, nm: np.ndarray, labels: np.ndarray,
                     fidx: np.ndarray, sel: np.ndarray, est: np.ndarray, se_hat: np.ndarray,
                     printer: Printer | None) -> dict:
    """Every ALLOW row hashed for each of ``run_ids``: audit counts, ``ht_estimate`` and its CP bound per run."""
    R = len(run_ids)
    true = int(labels.sum())
    pop = population(pis)
    audits = np.zeros(R, dtype=np.int64)
    audits_nm = np.zeros(R, dtype=np.int64)
    cp = np.full(R, np.nan)
    covered = np.zeros(R, dtype=bool)
    selection_ok = estimate_ok = True
    t0 = time.perf_counter()
    for r, rid in enumerate(run_ids):
        m = selection_us(rid, traffic.transaction_ids) < pis
        selection_ok &= bool(np.array_equal(m[fidx], sel[r]))
        res = ht_estimate(labels[m], pis[m], n_population=pop)
        estimate_ok &= math.isclose(res["estimate"], float(est[r]), rel_tol=1e-12, abs_tol=1e-9) and \
            math.isclose(res["se"], float(se_hat[r]), rel_tol=1e-12, abs_tol=1e-9)
        audits[r], audits_nm[r] = int(m.sum()), int((m & nm).sum())
        if res["cp_upper_95"] is not None:
            cp[r] = res["cp_upper_95"]
        covered[r] = bool(res["cp_upper_95"] is not None and res["cp_upper_95"] >= true)
        if printer is not None and (r + 1) % 250 == 0:
            printer(f"  {traffic.dataset}: exact subsample {r + 1:,}/{R:,} runs ({time.perf_counter() - t0:.0f} s)")
    cps = cp[np.isfinite(cp)]
    cp_q = np.percentile(cps, (5, 50)) if cps.size else [None, None]
    return {
        "n_runs": R,
        "run_ids": f"{run_ids[0]} .. {run_ids[-1]}" if R else None,
        "method": "every ALLOW row hashed per run (a hashed subsample of the run_ids); the remaining runs use the "
                  "analytic audit-count expectation",
        "audits": _summary(audits),
        "analytic_audits_mean": float(pis.sum()),
        "analytic_audits_sd": math.sqrt(float(np.sum(pis * (1.0 - pis)))),
        "audits_near_miss_mean": float(audits_nm.mean()) if R else None,
        "analytic_near_miss_mean": float(pis[nm].sum()),
        "selection_agrees_with_fraud_hashes": selection_ok,
        "ht_estimate_agrees": estimate_ok,
        "cp_upper_95": {
            "coverage": float(covered.mean()) if R else None,
            "min": float(cps.min()) if cps.size else None,
            "p5": float(cp_q[0]) if cps.size else None,
            "median": float(cp_q[1]) if cps.size else None,
            "max": float(cps.max()) if cps.size else None,
            "median_share_of_allow_rows": float(cp_q[1] / traffic.n_allow) if cps.size and traffic.n_allow else None,
            "median_over_true_missed": float(cp_q[1] / true) if cps.size and true else None,
        },
        "seconds": time.perf_counter() - t0,
    }


# -------------------------------------------------------------------------------- recorded runs
def recorded_runs(db_path: str | Path, traffic: AllowTraffic, sim: Mapping[str, Any] | None = None) -> list[dict]:
    """Each run of a run DB with this dataset: the service's audit selection vs the recomputed one, and the HT
    estimate from the held-out labels (any run) and from the DB feedback (when every audit was resolved)."""
    from fraudrt.modeling.policy import ALLOW
    from fraudrt.replay.report import query

    pis = traffic.pis()
    labels = np.asarray(traffic.labels).astype(np.int64)
    tids = np.asarray(traffic.transaction_ids, dtype=object)
    pi_of = dict(zip(traffic.transaction_ids, pis.tolist()))
    values = {round(v["value"], 6): v["share"] for v in (sim or {}).get("estimate_values", [])}
    out = []
    runs = query(db_path, "SELECT run_id, kind, label, split, opened_at FROM runs WHERE dataset = ? ORDER BY opened_at",
                 (traffic.dataset,))
    for run in runs:
        rows = query(db_path, "SELECT transaction_id, decision, audit FROM scored_tx WHERE run_id = ?", (run["run_id"],))
        if not rows:
            continue
        scored = {r["transaction_id"] for r in rows}
        allow_db = {r["transaction_id"] for r in rows if r["decision"] == ALLOW}
        audited_db = {r["transaction_id"] for r in rows if r["audit"]}
        present = np.array([t in scored for t in traffic.transaction_ids], dtype=bool)
        m = np.zeros(traffic.n_allow, dtype=bool)
        m[present] = selection_us(run["run_id"], list(tids[present])) < pis[present]
        recomputed = set(tids[m].tolist())
        pop = population(pis[present])
        res = ht_estimate(labels[m], pis[m], n_population=pop)
        alerts = query(db_path, "SELECT transaction_id, state, audit_weight FROM alerts WHERE run_id = ? AND kind = 'AUDIT'",
                       (run["run_id"],))
        resolved = [a for a in alerts if a["state"] in TERMINAL]
        db_res = None
        if alerts and len(resolved) == len(alerts):
            db_res = ht_estimate([1 if a["state"] == "CONFIRMED_FRAUD" else 0 for a in resolved],
                                 [pi_of.get(a["transaction_id"], 1.0 / a["audit_weight"]) for a in resolved],
                                 n_population=pop)
        out.append({
            "run_id": run["run_id"],
            "label": run["label"],
            "split": run["split"],
            "scored": len(rows),
            "allow_rows_db": len(allow_db),
            "allow_rows_match_offline": allow_db == set(tids[present].tolist()),
            "audited_db": len(audited_db),
            "audited_recomputed": int(m.sum()),
            "same_selection": recomputed == audited_db,
            "true_missed": int(labels[present].sum()),
            "found": res["n_found"],
            "ht_from_labels": {k: res[k] for k in ("estimate", "se", "ci95_normal", "cp_upper_95")},
            "audits_resolved": f"{len(resolved)}/{len(alerts)}",
            "ht_from_db_feedback": None if db_res is None else {k: db_res[k] for k in ("estimate", "se", "ci95_normal",
                                                                                         "cp_upper_95")},
            "share_of_simulated_runs_with_this_estimate": values.get(round(res["estimate"], 6), 0.0) if sim else None,
        })
    return out


# ------------------------------------------------------------------------------------ analysis
def planning_comparison(dataset: str, wl: Mapping[str, Any]) -> dict:
    """Planning check of a test-window workload against :data:`PLANNING` (empty for other datasets)."""
    spec = PLANNING.get(dataset, {})
    return {f"{dataset}_test_{k}": _check_value(wl.get(k), s) for k, s in spec.items()}


def explain_workload(dataset: str, wl: Mapping[str, Any], checks: Mapping[str, Any]) -> str:
    """Plain-language decomposition of the test-window workload and how it compares with the plan."""
    plan = {k: v["expected"] for k, v in PLANNING.get(dataset, {}).items()}
    parts = [
        f"{wl['expected_audits']:.2f} expected audits = {wl['expected_audits_base']:.2f} from the base stratum "
        f"({wl['n_base']:,} ALLOW rows x {wl['base_rate']:g}) + {wl['expected_audits_near_miss']:.2f} from the "
        f"near-miss stratum ({wl['n_near_miss']:,} ALLOW rows with s >= {wl['near_miss_threshold']:.3g} = 0.25 x "
        f"t_review, x {wl['near_miss_rate']:g}); {wl['audits_per_1000']:.3f} audits per 1,000 transactions against "
        f"{wl['alerts_per_1000']:.2f} MODEL+OOD alerts per 1,000."
    ]
    if wl["true_missed"]:
        parts.append(
            f"Of the {wl['true_missed']} missed known frauds, {wl['true_missed_near_miss']} sit in the near-miss stratum "
            f"and {wl['true_missed_base']} in the base stratum, so {wl['expected_found']:.3f} frauds are expected "
            f"among the audits (P(>= 1) = {wl['p_at_least_one']:.3f}); almost all of it comes from the near-miss "
            "stratum, which is why it exists.")
    else:
        parts.append(
            f"All {wl['known_frauds']} known frauds of the window are decided REVIEW/BLOCK, so there is no known missed "
            "fraud to find. The ALLOW labels themselves are largely unverified (the dataset README says ALLOWs were "
            "auto-labelled 0; see the data audit), so this 0 is relative to the logged labels only.")
    if wl["alerts_per_1000"] and wl["audits_per_1000"] > wl["alerts_per_1000"]:
        parts.append("The audit queue is larger than the alert queue here, which is why audit workload is budgeted "
                     "separately from REVIEW capacity.")
    if plan:
        ok = all(c.get("ok") for c in checks.values())
        parts.append(
            f"Planning said ~{plan['expected_audits']:g} audits, ~{plan['expected_found']:g} expected frauds among them and "
            f"~{plan['audits_per_1000']:g} per 1,000; "
            + ("the differences are within the rounding of those numbers (the plan's figures were rounded and came "
               "from the planning environment's LightGBM build)." if ok else
               "at least one number is outside the planning tolerance: see planning_check."))
    return " ".join(parts)


def analyse_dataset(art: Any, frames: Mapping[str, Any], audit_cfg: Any, *, base_rates: Sequence[float] = BASE_RATE_GRID,
                    n_runs: int = N_RUNS, exact_runs: int = EXACT_RUNS, run_prefix: str = RUN_PREFIX,
                    simulate: bool = True, run_db: str | Path | None = None, printer: Printer | None = None) -> dict:
    """Workload (every split in ``frames``), power table and simulation (``test``, else the last split) for one
    artifact; recorded runs when ``run_db`` exists."""
    traffic = {split: traffic_from_frame(art, df, audit_cfg, split=split) for split, df in frames.items()}
    main = traffic["test"] if "test" in traffic else list(traffic.values())[-1]
    wl = {split: workload(t) for split, t in traffic.items()}
    checks = planning_comparison(art.dataset, wl[main.split]) if main.split == "test" else {}
    sim = None
    if simulate:
        if printer is not None:
            printer(f"{art.dataset} {main.split}: simulating {n_runs:,} run_ids ({exact_runs:,} exactly hashed)")
        sim = simulate_runs(main, n_runs=n_runs, exact_runs=exact_runs, run_prefix=run_prefix, printer=printer)
    rec = recorded_runs(run_db, main, sim) if run_db is not None and Path(run_db).is_file() else []
    return {
        "dataset": art.dataset,
        "model_id": art.model_id,
        "split": main.split,
        "sampler": main.sampler.to_dict(),
        "workload": wl,
        "planning_check": checks,
        "explanation": explain_workload(art.dataset, wl[main.split], checks),
        "power_table": power_rows(main, base_rates),
        "simulation": sim,
        "run_db": str(run_db) if run_db is not None and Path(run_db).is_file() else None,
        "recorded_runs": rec,
    }


def honest_scope(results: Mapping[str, Mapping[str, Any]]) -> list[str]:
    """The report's conclusions, computed from :func:`analyse_dataset` results."""
    lines = []
    for ds, r in results.items():
        wl = r["workload"][r["split"]]
        sim = r.get("simulation")
        if sim and sim["true_missed"]:
            e, ex = sim["estimate"], sim["exact_subsample"]
            nm = next(s for s in sim["strata"] if s["stratum"] == "near_miss")
            base = next(s for s in sim["strata"] if s["stratum"] == "base")
            lines.append(
                f"{ds} {r['split']}: unbiased in expectation. Over {sim['n_runs']:,} run_ids the mean HT estimate is "
                f"{e['mean']:.1f} (Monte Carlo 95% interval {e['mean_ci95_monte_carlo'][0]:.1f} to "
                f"{e['mean_ci95_monte_carlo'][1]:.1f}) against the true {sim['true_missed']} missed known frauds; by "
                f"stratum {nm['mean_estimate']:.2f} vs {nm['true_missed']} (near-miss) and {base['mean_estimate']:.1f} "
                f"vs {base['true_missed']} (base).")
            lines.append(
                f"{ds} {r['split']}: but one run says almost nothing. The audit finds at least one missed fraud in "
                f"{sim['found']['p_at_least_one']:.1%} of runs, so the estimate is 0 in {e['share_zero']:.1%} of them; a "
                f"near-miss find gives {1 / nm['pi']:g} and a base-stratum find {1 / base['pi']:,.0f}. The design SD "
                f"of one run's estimate is {e['design_sd']:,.0f} for a truth of {sim['true_missed']}, and the normal "
                f"95% CI covers the truth in only {sim['normal_ci95_coverage']:.1%} of runs.")
            cp = ex["cp_upper_95"]
            if cp["median"] is not None:
                lines.append(
                    f"{ds} {r['split']}: the one-sided 95% Clopper-Pearson bound covers the truth in {cp['coverage']:.1%} "
                    f"of {ex['n_runs']:,} exactly hashed runs, but its median is {cp['median']:,.0f} missed frauds "
                    f"({cp['median_share_of_allow_rows']:.0%} of the ALLOW rows): valid, and uninformative.")
            need = rate_for_detection(0.95, sim["true_missed"])
            if need is not None:
                lines.append(
                    f"{ds} {r['split']}: a 95% chance of finding even one of the {sim['true_missed']} missed frauds needs "
                    f"a uniform rate of {need:.1%}, about {need * wl['n_allow']:,.0f} audits in this window "
                    f"({1000 * need * wl['n_allow'] / wl['n_window']:,.0f} per 1,000 transactions).")
        elif sim is not None and sim["exact_subsample"]["cp_upper_95"]["median"] is not None:
            cp = sim["exact_subsample"]["cp_upper_95"]
            lines.append(
                f"{ds} {r['split']}: no known missed fraud to find, so every run's estimate is 0; "
                f"{wl['expected_audits']:.1f} clean audits per run only certify (95% CP, median over "
                f"{sim['exact_subsample']['n_runs']:,} runs) at most {cp['median']:,.0f} missed frauds among "
                f"{wl['n_allow']:,} ALLOW rows.")
    lines.append("The audit sample demonstrates the mechanism and removes the label bias in expectation; at demo rates "
                 "it is far too small to estimate the missed-fraud count of a single run.")
    return lines


def audit_analysis(cfg: Any, *, datasets: Sequence[str] = DATASETS, base_rates: Sequence[float] = BASE_RATE_GRID,
                   n_runs: int = N_RUNS, exact_runs: int = EXACT_RUNS, run_prefix: str = RUN_PREFIX,
                   run_dbs: Mapping[str, str | Path] | None = None, figures: bool = True,
                   printer: Printer | None = print) -> dict:
    """The whole ``audit_sampling.json`` document for the frozen ``<ds>-latest`` artifacts (test window; val for
    the workload comparison). ``run_dbs`` defaults to ``var/run_<ds>.sqlite`` where it exists."""
    from fraudrt.config import canonical_dataset
    from fraudrt.data.loaders import load_processed
    from fraudrt.modeling.artifact import load_artifact

    t0 = time.perf_counter()
    results: dict[str, dict] = {}
    for ds in (canonical_dataset(d) for d in datasets):
        art = load_artifact(f"{ds}-latest", cfg.paths.models)
        df = load_processed(ds, cfg, split=("val", "test"))
        frames = {s: df[df["split"] == s].reset_index(drop=True) for s in ("val", "test")}
        db = (run_dbs or {}).get(ds, Path(cfg.paths.db).parent / f"run_{ds}.sqlite")
        if printer is not None:
            printer(f"{ds}: model {art.model_id}; val {len(frames['val']):,} / test {len(frames['test']):,} rows")
        results[ds] = analyse_dataset(art, frames, cfg.audit, base_rates=base_rates, n_runs=n_runs,
                                      exact_runs=exact_runs, run_prefix=run_prefix, run_db=db, printer=printer)
    checks = {k: v for r in results.values() for k, v in r["planning_check"].items()}
    for ds, r in results.items():
        sim = r["simulation"]
        if sim:
            e = sim["estimate"]
            checks[f"{ds}_simulation_mean_minus_true_in_se"] = _check_value(e["bias_in_se_of_mean"], {"min": -4.0, "max": 4.0})
            checks[f"{ds}_simulation_exact_agrees"] = _check_value(
                float(sim["exact_subsample"]["ht_estimate_agrees"] and sim["exact_subsample"]["selection_agrees_with_fraud_hashes"]),
                {"min": 1.0})
        for run in r["recorded_runs"]:
            checks[f"{ds}_{run['run_id']}_same_selection"] = _check_value(float(run["same_selection"]), {"min": 1.0})
    doc = {
        "kind": "audit-sampling",
        "generated_at": time.time(),
        "command": "fraudrt report-run --audit-analysis",
        "method": {
            "traffic": "the frozen <ds>-latest artifact scores the window offline exactly as the service decides "
                       "(predict raw_score num_threads=1 -> Platt -> policy with OOD escalation); only ALLOW rows "
                       "can be audited; true missed = known frauds decided ALLOW (known labels only)",
            "selection": "sha256(f'{run_id}:{transaction_id}')[:16 hex] / 2**64 < pi (fraudrt.serving.audit_sampler)",
            "strata": "pi = near_miss_rate for s >= near_miss_frac * t_review, else the base rate (artifact metadata)",
            "estimator": "Horvitz-Thompson sum(y / pi) over audited rows; variance sum((1 - pi) y / pi^2); one-sided "
                         "95% Clopper-Pearson bound per stratum, Bonferroni over strata, times the stratum's ALLOW rows",
            "power_table": "analytic at the truth (known labels): expected audits sum(pi) (sd sqrt(sum(pi(1-pi)))), "
                           "expected frauds found sum_missed(pi), P(>=1) = 1 - prod_missed(1 - pi), se = "
                           "sqrt(sum_missed((1 - pi) / pi)), approximate 95% CI width 2 * 1.96 * se (normal); "
                           "cp_upper_if_none_found = the CP bound with the expected audits per stratum (rounded) and 0 "
                           "found. 'stratified' keeps the configured near-miss stratum and varies the base rate; "
                           "'uniform' samples every ALLOW row at the base rate",
            "simulation": f"{n_runs:,} run_ids {run_prefix}-00000..; only the missed-fraud rows enter the HT numerator, "
                          "so only they are hashed for every run (estimate, variance estimate and normal CI exact per "
                          f"run). Audit counts and the CP bound need every ALLOW row hashed: done for the first "
                          f"{exact_runs:,} run_ids (a hashed subsample) and compared with the analytic Poisson-binomial "
                          "audit count; no random number generator is used",
        },
        "base_rate_grid": list(base_rates),
        "datasets": results,
        "power_table": [row for r in results.values() for row in r["power_table"]],
        "honest_scope": honest_scope(results),
        "planning_check": checks,
        "ok": all(c.get("ok") for c in checks.values()),
        "figures": [],
    }
    for r in results.values():
        r["run_db"] = cfg.rel(r["run_db"]) if r["run_db"] else None
    if figures:
        fig_dir = Path(cfg.paths.figures)
        doc["figures"] = [str(plot_power(fig_dir / "realtime_audit_power.png", doc["power_table"]))]
        sim_ds = next((ds for ds, r in results.items() if r["simulation"] and r["simulation"]["true_missed"]), None)
        if sim_ds:
            doc["figures"].append(str(plot_simulation(fig_dir / "realtime_audit_simulation.png",
                                                      results[sim_ds]["simulation"], results[sim_ds]["recorded_runs"])))
        doc["figures"] = [cfg.rel(f) for f in doc["figures"]]
    doc["seconds"] = time.perf_counter() - t0
    return doc


def _check_value(observed: float | None, spec: dict[str, float]) -> dict:
    from fraudrt.modeling.transfer import check

    return check(observed, spec)


# ------------------------------------------------------------------------------------- figures
def _plt():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    return plt


DS_NAMES = {"ulb": "ULB test", "zenodo_v7": "Zenodo test"}
GRID_FILL = "#dbe9fa"  # light tint of the LightGBM blue (Monte Carlo band)


def plot_power(path: str | Path, rows: Sequence[Mapping[str, Any]]) -> Path:
    """Left: expected audits per 1,000 transactions vs the base rate (stratified design, each dataset).
    Right: P(>= 1 missed known fraud audited) vs the base rate, stratified and uniform, for datasets with misses."""
    from fraudrt.modeling.evaluate import INK, INK2, PALETTE, _axes_style

    plt = _plt()
    colors = {"ulb": PALETTE["lgbm"], "zenodo_v7": PALETTE["lr"]}
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.6, 3.9), dpi=150)
    for ds in dict.fromkeys(r["dataset"] for r in rows):
        st = [r for r in rows if r["dataset"] == ds and r["design"] == "stratified"]
        x = [r["base_rate"] for r in st]
        ax1.plot(x, [r["audits_per_1000"] for r in st], color=colors.get(ds, INK2), linewidth=2, marker="o", markersize=4,
                 label=DS_NAMES.get(ds, ds))
        for r in st:
            if r["configured"]:
                ax1.plot([r["base_rate"]], [r["audits_per_1000"]], marker="o", markersize=9, color=colors.get(ds, INK2),
                         markeredgecolor="white", markeredgewidth=2, linestyle="none", zorder=5)
                ax1.annotate(f"{DS_NAMES.get(ds, ds)} configured: {r['expected_audits']:.1f} audits\n"
                             f"({r['audits_per_1000']:.2f} per 1,000)", (r["base_rate"], r["audits_per_1000"]),
                             textcoords="offset points", xytext=(10, -6), fontsize=7, color=INK, va="top")
        if not any(r["true_missed"] for r in st):
            ax2.text(0.02, 0.62 - 0.06 * len(ax2.texts), f"{DS_NAMES.get(ds, ds)}: no known missed fraud, so P = 0 at every rate",
                     transform=ax2.transAxes, fontsize=7, color=INK)
        else:
            for design, style in (("stratified", "-"), ("uniform", "--")):
                rr = [r for r in rows if r["dataset"] == ds and r["design"] == design]
                ax2.plot([r["base_rate"] for r in rr], [r["p_at_least_one"] for r in rr], color=colors.get(ds, INK2),
                         linewidth=2, linestyle=style, marker="o" if design == "stratified" else "s", markersize=4,
                         label=f"{DS_NAMES.get(ds, ds)}, {design}" + (" (5% near-miss stratum)" if design == "stratified" else ""))
                conf = [r for r in rr if r["configured"]]
                for r in conf:
                    ax2.annotate(f"configured: P = {r['p_at_least_one']:.2f}\n(true missed {r['true_missed']})",
                                 (r["base_rate"], r["p_at_least_one"]), textcoords="offset points", xytext=(8, 6),
                                 fontsize=7, color=INK)
    per1000 = [r["audits_per_1000"] for r in rows if r["design"] == "stratified" and r["audits_per_1000"]]
    ax1.set_xscale("log")
    ax1.set_yscale("log")
    if per1000:
        ax1.set_ylim(min(per1000) * 0.3, max(per1000) * 2.0)
    ax1.set_xlabel("base inclusion probability (log)")
    ax1.set_ylabel("expected audits per 1,000 transactions (log)")
    ax1.set_title("Audit workload (test window, near-miss stratum at 5%)", fontsize=9, color=INK, loc="left")
    ax2.set_xscale("log")
    ax2.set_ylim(-0.02, 1.02)
    ax2.set_xlabel("base inclusion probability (log)")
    ax2.set_ylabel("P(audit finds >= 1 missed known fraud)")
    ax2.set_title("Power to find a missed fraud (one run)", fontsize=9, color=INK, loc="left")
    for ax in (ax1, ax2):
        _axes_style(ax)
        ax.legend(frameon=False, fontsize=7, loc="upper left", labelcolor=INK)
    fig.tight_layout()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)
    return path


def plot_simulation(path: str | Path, sim: Mapping[str, Any], recorded: Sequence[Mapping[str, Any]] = ()) -> Path:
    """Left: share of simulated runs per HT estimate value (log). Right: running mean of the estimate over the
    run_ids, with the true missed count and a +-2 Monte Carlo SE band."""
    from fraudrt.modeling.evaluate import INK, INK2, PALETTE, _axes_style

    plt = _plt()
    vals = sim["estimate_values"]
    shown = vals[:6]
    other = sum(v["share"] for v in vals[6:])
    labels = [f"{v['value']:,.0f}" for v in shown] + (["other"] if other else [])
    shares = [v["share"] for v in shown] + ([other] if other else [])
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.6, 3.9), dpi=150)
    xs = np.arange(len(labels))
    ax1.bar(xs, shares, width=0.6, color=PALETTE["lgbm"], edgecolor="white", linewidth=2)
    for x, s in zip(xs, shares):
        ax1.annotate(f"{s:.2%}" if s >= 0.0001 else f"{s:.3%}", (x, s), textcoords="offset points", xytext=(0, 3),
                     ha="center", fontsize=7, color=INK)
    ax1.set_xticks(xs, labels)
    ax1.set_yscale("log")
    ax1.set_xlabel("HT estimate of missed frauds in one run")
    ax1.set_ylabel(f"share of {sim['n_runs']:,} run_ids (log)")
    rec = [r for r in recorded if r.get("ht_from_labels")]
    note = f"true missed = {sim['true_missed']}: no single run returns it"
    if rec:
        note += "\nrecorded runs' estimates: " + ", ".join(f"{r['ht_from_labels']['estimate']:,.0f}" for r in rec)
    ax1.text(0.98, 0.80, note, transform=ax1.transAxes, ha="right", va="top", fontsize=7, color=INK)
    ax1.set_title(f"{DS_NAMES.get(sim['dataset'], sim['dataset'])}: the estimate per run", fontsize=9, color=INK, loc="left")
    runs = np.asarray(sim["running_mean"]["runs"], dtype=np.float64)
    mean = np.asarray(sim["running_mean"]["mean"], dtype=np.float64)
    band = 2.0 * sim["estimate"]["design_sd"] / np.sqrt(runs)
    true = sim["true_missed"]
    ax2.fill_between(runs, np.maximum(true - band, 0.0), true + band, color=GRID_FILL, linewidth=0,
                     label="true ± 2 Monte Carlo SE (design SD / √runs)")
    ax2.plot(runs, mean, color=PALETTE["lgbm"], linewidth=2, label="running mean of the HT estimate")
    ax2.axhline(true, color=INK2, linewidth=1)
    ax2.annotate(f"true missed = {true}", (runs[0], true), textcoords="offset points", xytext=(4, 4), ha="left",
                 fontsize=7, color=INK)
    late = mean[runs >= min(100, runs[-1])]
    ax2.set_xscale("log")
    ax2.set_ylim(0.0, max(4.0 * true, 1.15 * float(late.max())) if late.size else None)
    ax2.set_xlabel("number of run_ids (log)")
    ax2.set_ylabel("mean HT estimate so far")
    ax2.set_title(f"Unbiased in expectation: mean {sim['estimate']['mean']:.1f} after {sim['n_runs']:,} runs "
                  f"(MC se {sim['estimate']['se_of_mean_design']:.1f})", fontsize=9, color=INK, loc="left")
    for ax in (ax1, ax2):
        _axes_style(ax)
    ax2.legend(frameon=False, fontsize=7, loc="upper right", labelcolor=INK)
    fig.tight_layout()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)
    return path

