"""Evaluation metrics: ranking (PR-AUC primary, ROC-AUC), the oracle recall, policy and cost metrics, and
bootstrap confidence intervals.

Ranking metrics accept optional per-row weights, so a bootstrap resample is just a count vector over the
original rows (``np.bincount`` of resampled indices). With unit weights they equal scikit-learn's
``average_precision_score`` / ``roc_auc_score`` (tested); with count weights they equal sklearn's
``sample_weight`` versions. The sort is done once per score vector (:class:`RankedScores`).

Conventions (PLAN.md "Evaluation"):

* recall is always "recall of *known* frauds" (labels on ALLOW rows are partly unverified on Zenodo);
* recall at precision >= 0.9 picks its threshold on the evaluated set itself, so it is an **oracle** metric;
* policy-metric CIs are conditional on the val-fitted thresholds (only the test rows are resampled);
* cost model: $5 per alert reviewed (REVIEW and BLOCK) and $10 per false block. REVIEW is assumed to hold
  the payment until an analyst decides, so frauds in REVIEW or BLOCK count as prevented; the BLOCK-only
  variant counts only BLOCKed frauds as prevented and keeps the same costs.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Mapping

import numpy as np

from fraudrt.modeling.policy import ALLOW, BLOCK, REVIEW, TIERS

REVIEW_COST = 5.0
FALSE_BLOCK_COST = 10.0
SENSITIVITY_REVIEW_COSTS: tuple[float, ...] = (1.0, 2.0, 5.0, 10.0, 20.0, 50.0)
SENSITIVITY_FALSE_BLOCK_COSTS: tuple[float, ...] = (0.0, 10.0, 25.0, 50.0, 100.0)
ORACLE_PRECISION = 0.90
COST_ASSUMPTIONS = (
    "net = prevented fraud amount - review_cost x alerts (REVIEW + BLOCK) - false_block_cost x legit BLOCKs; "
    "REVIEW holds the payment until an analyst decides, so frauds in REVIEW or BLOCK count as prevented. "
    "block_only counts only BLOCKed frauds as prevented, with the same costs. Amounts are the dataset's "
    "'amount' units; fraud labels are known labels only."
)


# ----------------------------------------------------------------------------------- ranking
@dataclass(frozen=True)
class RankedScores:
    """Scores sorted once (descending, stable) with the end index of every distinct-score group."""

    order: np.ndarray  # argsort of -s (stable)
    y_sorted: np.ndarray  # float64 labels in sorted order
    group_ends: np.ndarray  # 0-based index of the last row of each tie group, in sorted order

    @classmethod
    def from_scores(cls, y: np.ndarray, s: np.ndarray) -> "RankedScores":
        s = np.asarray(s, dtype=np.float64)
        y = np.asarray(y).astype(np.float64)
        if s.shape != y.shape or s.ndim != 1:
            raise ValueError("labels and scores must be 1-D and equally long")
        if not np.all(np.isfinite(s)):
            raise ValueError("non-finite scores")
        order = np.argsort(-s, kind="stable")
        ss = s[order]
        ends = np.concatenate([np.flatnonzero(ss[1:] != ss[:-1]), [len(ss) - 1]]).astype(np.int64)
        return cls(order=order, y_sorted=y[order], group_ends=ends)

    def counts(self, w: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
        """(weighted) cumulative TP and FP at the end of each distinct-score group."""
        if w is None:
            tp = np.cumsum(self.y_sorted)
            fp = np.cumsum(1.0 - self.y_sorted)
        else:
            ws = np.asarray(w, dtype=np.float64)[self.order]
            tp = np.cumsum(ws * self.y_sorted)
            fp = np.cumsum(ws * (1.0 - self.y_sorted))
        return tp[self.group_ends], fp[self.group_ends]

    def average_precision(self, w: np.ndarray | None = None) -> float:
        """sum_i (R_i - R_{i-1}) P_i over distinct thresholds (sklearn's definition); nan without positives."""
        tp, fp = self.counts(w)
        if tp[-1] <= 0:
            return float("nan")
        denom = tp + fp
        prec = np.divide(tp, denom, out=np.zeros_like(tp), where=denom > 0)
        recall = tp / tp[-1]
        return float(np.sum(np.diff(recall, prepend=0.0) * prec))

    def roc_auc(self, w: np.ndarray | None = None) -> float:
        """Trapezoidal area under the ROC curve; nan when one class is absent."""
        tp, fp = self.counts(w)
        if tp[-1] <= 0 or fp[-1] <= 0:
            return float("nan")
        tpr = np.concatenate([[0.0], tp / tp[-1]])
        fpr = np.concatenate([[0.0], fp / fp[-1]])
        return float(np.sum(np.diff(fpr) * (tpr[1:] + tpr[:-1]) / 2.0))

    def recall_at_precision(self, min_precision: float = ORACLE_PRECISION) -> dict:
        """Highest recall over distinct-score cut points whose precision is >= ``min_precision`` (oracle)."""
        tp, fp = self.counts(None)
        prec = tp / (tp + fp)
        ok = prec >= min_precision
        if tp[-1] <= 0 or not ok.any():
            return {"recall": 0.0, "precision": None, "n_flagged": 0, "oracle": True}
        idx = np.flatnonzero(ok)
        j = idx[np.argmax(tp[idx])]  # tp is non-decreasing, so this is the deepest qualifying cut
        return {
            "recall": float(tp[j] / tp[-1]),
            "precision": float(prec[j]),
            "n_flagged": int(self.group_ends[j] + 1),
            "oracle": True,
        }


def average_precision(y: np.ndarray, s: np.ndarray, w: np.ndarray | None = None) -> float:
    """PR-AUC as average precision (equals sklearn's ``average_precision_score``)."""
    return RankedScores.from_scores(y, s).average_precision(w)


def roc_auc(y: np.ndarray, s: np.ndarray, w: np.ndarray | None = None) -> float:
    """ROC-AUC (equals sklearn's ``roc_auc_score``)."""
    return RankedScores.from_scores(y, s).roc_auc(w)


def recall_at_precision(y: np.ndarray, s: np.ndarray, min_precision: float = ORACLE_PRECISION) -> dict:
    """ORACLE metric: the threshold is chosen on the evaluated rows themselves."""
    return RankedScores.from_scores(y, s).recall_at_precision(min_precision)


def ranking_metrics(y: np.ndarray, s: np.ndarray) -> dict:
    """PR-AUC (primary), ROC-AUC and the oracle recall at precision >= 0.9."""
    r = RankedScores.from_scores(y, s)
    return {
        "pr_auc": r.average_precision(),
        "roc_auc": r.roc_auc(),
        "oracle_recall_at_precision_0.9": r.recall_at_precision(ORACLE_PRECISION),
    }


def calibration_summary(p: np.ndarray, y: np.ndarray) -> dict:
    """Brier, log-loss, the reliability table and expected (sum of p) vs observed frauds, with the central 95%
    Poisson interval of the count around the expected value."""
    from fraudrt.modeling.calibration import brier, log_loss, poisson_interval, reliability_table

    p = np.asarray(p, dtype=np.float64)
    observed = int(np.sum(y))
    expected = float(np.sum(p))
    lo, hi = poisson_interval(expected)
    return {
        "brier": brier(p, y),
        "log_loss": log_loss(p, y),
        "expected_frauds": expected,
        "expected_frauds_ci95": [lo, hi],
        "observed_frauds": observed,
        "observed_in_ci": bool(lo <= observed <= hi),
        "reliability": reliability_table(p, y),
    }


# --------------------------------------------------------------------------------- bootstrap
def bootstrap_counts(n: int, B: int = 1000, seed: int = 42):
    """Yield ``B`` resample count vectors (length ``n``, summing to ``n``) from ``default_rng(seed)``."""
    rng = np.random.default_rng(seed)
    for _ in range(int(B)):
        yield np.bincount(rng.integers(0, n, size=n), minlength=n).astype(np.float64)


def bootstrap(
    stats: Mapping[str, Callable[[np.ndarray | None], float]],
    n: int,
    B: int = 1000,
    seed: int = 42,
) -> dict[str, np.ndarray]:
    """Evaluate every statistic on the same ``B`` row resamples. Each ``stats[name](w)`` takes a count
    vector (``None`` = the original sample) and returns a float. Returns ``{name: (B,) samples}``."""
    out = {name: np.empty(int(B), dtype=np.float64) for name in stats}
    for b, w in enumerate(bootstrap_counts(n, B, seed)):
        for name, fn in stats.items():
            out[name][b] = fn(w)
    return out


def summarize(point: float, samples: np.ndarray, alpha: float = 0.05) -> dict:
    """Point estimate with a percentile bootstrap CI (nan resamples are ignored and counted)."""
    s = np.asarray(samples, dtype=np.float64)
    finite = s[np.isfinite(s)]
    lo, hi = (np.quantile(finite, [alpha / 2, 1 - alpha / 2]) if finite.size else (np.nan, np.nan))
    return {
        "point": float(point),
        "ci95": [float(lo), float(hi)],
        "se": float(np.std(finite, ddof=1)) if finite.size > 1 else None,
        "B": int(s.size),
        "n_nan": int(s.size - finite.size),
    }


def bootstrap_summary(
    stats: Mapping[str, Callable[[np.ndarray | None], float]],
    n: int,
    B: int = 1000,
    seed: int = 42,
) -> dict[str, dict]:
    """``summarize`` for every statistic: point on the original rows, CI from shared resamples."""
    samples = bootstrap(stats, n, B, seed)
    return {name: summarize(fn(None), samples[name]) for name, fn in stats.items()}


def paired_delta_summary(point_a: float, point_b: float, samples_a: np.ndarray, samples_b: np.ndarray) -> dict:
    """Paired-bootstrap summary of ``a - b`` from samples drawn on the *same* resampled rows."""
    samples = np.asarray(samples_a, dtype=np.float64) - np.asarray(samples_b, dtype=np.float64)
    res = summarize(point_a - point_b, samples)
    finite = samples[np.isfinite(samples)]
    res["frac_delta_le_0"] = float(np.mean(finite <= 0)) if finite.size else None
    res["ci_excludes_0"] = bool(res["ci95"][0] > 0 or res["ci95"][1] < 0)
    return res


def paired_delta(
    y: np.ndarray, s_a: np.ndarray, s_b: np.ndarray, B: int = 1000, seed: int = 42, metric: str = "average_precision"
) -> dict:
    """Paired bootstrap of ``metric(a) - metric(b)``: both models are scored on the same resampled rows."""
    ra, rb = RankedScores.from_scores(y, s_a), RankedScores.from_scores(y, s_b)
    fa, fb = getattr(ra, metric), getattr(rb, metric)
    samples = bootstrap({"a": fa, "b": fb}, len(y), B, seed)
    res = paired_delta_summary(fa(), fb(), samples["a"], samples["b"])
    res["metric"] = metric
    return res


# ------------------------------------------------------------------------------------ policy
def _wsum(x: np.ndarray, w: np.ndarray | None) -> float:
    return float(x.sum()) if w is None else float(np.dot(x, w))


@dataclass(frozen=True)
class PolicyOutcome:
    """Tiers applied to a labelled set, with the per-row masks used by the metrics and the bootstrap."""

    y: np.ndarray  # float64 known labels
    amount: np.ndarray  # float64
    is_block: np.ndarray  # float64 0/1
    is_alert: np.ndarray  # float64 0/1 (REVIEW or BLOCK)
    window_days: float | None

    @classmethod
    def from_tiers(
        cls, y: np.ndarray, tiers: np.ndarray, amount: np.ndarray, window_days: float | None = None
    ) -> "PolicyOutcome":
        t = np.asarray(tiers, dtype=object)
        bad = set(np.unique(t)) - set(TIERS)
        if bad:
            raise ValueError(f"unknown tiers {sorted(bad)}")
        return cls(
            y=np.asarray(y).astype(np.float64),
            amount=np.asarray(amount, dtype=np.float64),
            is_block=(t == BLOCK).astype(np.float64),
            is_alert=(t != ALLOW).astype(np.float64),
            window_days=window_days,
        )

    # each metric takes an optional bootstrap count vector
    def n(self, w: np.ndarray | None = None) -> float:
        return float(len(self.y)) if w is None else float(w.sum())

    def recall_known(self, w: np.ndarray | None = None) -> float:
        f = _wsum(self.y, w)
        return _wsum(self.y * self.is_alert, w) / f if f > 0 else float("nan")

    def recall_known_block(self, w: np.ndarray | None = None) -> float:
        f = _wsum(self.y, w)
        return _wsum(self.y * self.is_block, w) / f if f > 0 else float("nan")

    def block_precision(self, w: np.ndarray | None = None) -> float:
        nb = _wsum(self.is_block, w)
        return _wsum(self.y * self.is_block, w) / nb if nb > 0 else float("nan")

    def alert_precision(self, w: np.ndarray | None = None) -> float:
        na = _wsum(self.is_alert, w)
        return _wsum(self.y * self.is_alert, w) / na if na > 0 else float("nan")

    def alerts_per_1000(self, w: np.ndarray | None = None) -> float:
        return 1000.0 * _wsum(self.is_alert, w) / self.n(w)

    def amount_recall(self, w: np.ndarray | None = None) -> float:
        fa = _wsum(self.y * self.amount, w)
        return _wsum(self.y * self.amount * self.is_alert, w) / fa if fa > 0 else float("nan")

    def net_savings(
        self,
        w: np.ndarray | None = None,
        review_cost: float = REVIEW_COST,
        false_block_cost: float = FALSE_BLOCK_COST,
        block_only: bool = False,
    ) -> float:
        caught = self.is_block if block_only else self.is_alert
        prevented = _wsum(self.y * self.amount * caught, w)
        cost = review_cost * _wsum(self.is_alert, w) + false_block_cost * _wsum((1.0 - self.y) * self.is_block, w)
        return prevented - cost

    def bootstrap_stats(self) -> dict[str, Callable[[np.ndarray | None], float]]:
        """The policy statistics that get CIs (conditional on the fixed, val-fitted thresholds)."""
        return {
            "recall_known_frauds": self.recall_known,
            "recall_known_frauds_block": self.recall_known_block,
            "block_precision": self.block_precision,
            "alert_precision": self.alert_precision,
            "alerts_per_1000": self.alerts_per_1000,
            "amount_recall": self.amount_recall,
            "net_savings": self.net_savings,
            "net_savings_block_only": lambda w: self.net_savings(w, block_only=True),
        }


def confusion_by_tier(y: np.ndarray, tiers: np.ndarray, amount: np.ndarray) -> dict[str, dict]:
    """Rows, known frauds, legit rows and fraud amount per tier."""
    y = np.asarray(y).astype(np.int64)
    t = np.asarray(tiers, dtype=object)
    a = np.asarray(amount, dtype=np.float64)
    out = {}
    for tier in (BLOCK, REVIEW, ALLOW):
        m = t == tier
        out[tier] = {
            "n": int(m.sum()),
            "frauds": int(y[m].sum()),
            "legit": int((1 - y[m]).sum()),
            "fraud_amount": float(a[m & (y == 1)].sum()),
        }
    return out


def savings_breakdown(
    po: PolicyOutcome, review_cost: float = REVIEW_COST, false_block_cost: float = FALSE_BLOCK_COST
) -> dict:
    """Prevented amount, costs and net savings (REVIEW holds the payment) plus the BLOCK-only variant."""
    alerts = _wsum(po.is_alert, None)
    false_blocks = _wsum((1.0 - po.y) * po.is_block, None)
    cost = review_cost * alerts + false_block_cost * false_blocks
    prevented = _wsum(po.y * po.amount * po.is_alert, None)
    prevented_block = _wsum(po.y * po.amount * po.is_block, None)
    total_fraud = _wsum(po.y * po.amount, None)
    return {
        "review_cost_per_alert": review_cost,
        "false_block_cost": false_block_cost,
        "known_fraud_amount": total_fraud,
        "prevented": prevented,
        "review_cost": review_cost * alerts,
        "false_block_cost_total": false_block_cost * false_blocks,
        "net": prevented - cost,
        "block_only": {"prevented": prevented_block, "net": prevented_block - cost},
        "assumptions": COST_ASSUMPTIONS,
    }


def cost_sensitivity(
    po: PolicyOutcome,
    review_costs: tuple[float, ...] = SENSITIVITY_REVIEW_COSTS,
    false_block_costs: tuple[float, ...] = SENSITIVITY_FALSE_BLOCK_COSTS,
) -> list[dict]:
    """Net savings (and the BLOCK-only variant) over a grid of review and false-block costs."""
    return [
        {
            "review_cost": rc,
            "false_block_cost": fc,
            "net": po.net_savings(None, rc, fc),
            "net_block_only": po.net_savings(None, rc, fc, block_only=True),
        }
        for rc in review_costs
        for fc in false_block_costs
    ]


def policy_metrics(
    y: np.ndarray,
    tiers: np.ndarray,
    amount: np.ndarray,
    *,
    window_days: float | None = None,
    ood: np.ndarray | None = None,
    model_tiers: np.ndarray | None = None,
) -> dict:
    """Point policy metrics for tiers applied to a labelled set (thresholds fixed beforehand).

    ``window_days`` is the evaluated window length in event days (for alerts per event-day). ``model_tiers``
    are the tiers before OOD escalation, to count OOD-only alerts.
    """
    po = PolicyOutcome.from_tiers(y, tiers, amount, window_days)
    conf = confusion_by_tier(y, tiers, amount)
    n = len(po.y)
    alerts = conf[BLOCK]["n"] + conf[REVIEW]["n"]
    out = {
        "n": n,
        "known_frauds": int(po.y.sum()),
        "confusion_by_tier": conf,
        "alerts": alerts,
        "alerts_per_1000": po.alerts_per_1000(),
        "alerts_per_event_day": (alerts / window_days) if window_days else None,
        "window_event_days": window_days,
        "block": {"n": conf[BLOCK]["n"], "tp": conf[BLOCK]["frauds"], "fp": conf[BLOCK]["legit"],
                  "precision": po.block_precision()},
        "review": {"n": conf[REVIEW]["n"], "tp": conf[REVIEW]["frauds"], "fp": conf[REVIEW]["legit"]},
        "alert_precision": po.alert_precision(),
        "recall_known_frauds": po.recall_known(),
        "recall_known_frauds_block": po.recall_known_block(),
        "missed_known_frauds": conf[ALLOW]["frauds"],
        "amount_recall": po.amount_recall(),
        "savings": savings_breakdown(po),
        "cost_sensitivity": cost_sensitivity(po),
    }
    if ood is not None:
        o = np.asarray(ood, dtype=bool)
        out["ood_rows"] = int(o.sum())
        if model_tiers is not None:
            mt = np.asarray(model_tiers, dtype=object)
            out["ood_only_alerts"] = int((o & (mt == ALLOW)).sum())
    return out
