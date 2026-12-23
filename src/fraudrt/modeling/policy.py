"""ALLOW / REVIEW / BLOCK alert policy, fitted on val and applied unchanged to test and live traffic.

fit_policy (val calibrated scores ``s``, labels ``y``):

1. Sort ``s`` descending. Evaluate only at distinct-score cut points (tied rows are all in or all out).
   ``prec(c) = TP(c) / c``.
2. ``K*`` is the largest cut point ``c >= min_k`` whose running-minimum precision over the cut points in
   ``[min_k, c]`` is ``>= target_precision``. Then snap ``K*`` back to the cut point ending at its last true
   positive, so the threshold never sits on a legitimate row's score. If no such ``c`` exists, or
   ``TP(K*) < min_k``, then ``K* = 0`` and ``t_block = +inf`` (stored as null): nothing is auto-blocked.
3. ``t_block`` is the score at ``K*``. There are ``R = floor(review_per_1000 * n_val / 1000)`` review slots;
   ``t_review`` is the score at the largest cut point ``<= K* + R`` (null = +inf when there is none).
4. BLOCK if ``s >= t_block``, REVIEW if ``s >= t_review``, otherwise ALLOW. OOD escalates ALLOW to REVIEW.
5. ``expected_alerts_per_1000`` is computed on val with the same OOD escalation; it counts MODEL and OOD
   alerts (decisions >= REVIEW) only, never AUDIT.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import numpy as np

ALLOW, REVIEW, BLOCK = "ALLOW", "REVIEW", "BLOCK"
TIERS: tuple[str, ...] = (ALLOW, REVIEW, BLOCK)
TIER_RANK = {ALLOW: 0, REVIEW: 1, BLOCK: 2}


@dataclass(frozen=True)
class Policy:
    t_block: float | None  # None = +inf (no auto-block)
    t_review: float | None  # None = +inf (no review tier)
    k_star: int
    tp_at_k: int
    precision_at_k: float | None
    review_slots: int
    review_cut: int  # number of val rows with s >= t_review
    n_val: int
    expected_alerts_per_1000: float
    target_precision: float = 0.90
    min_k: int = 10
    review_per_1000: float = 1.0

    @property
    def t_block_f(self) -> float:
        return math.inf if self.t_block is None else float(self.t_block)

    @property
    def t_review_f(self) -> float:
        return math.inf if self.t_review is None else float(self.t_review)

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "Policy":
        fields = cls.__dataclass_fields__
        return cls(**{k: d[k] for k in fields if k in d})

    def decide(self, s: float, ood: bool = False) -> str:
        return decide(s, self.t_block_f, self.t_review_f, ood)

    def decide_many(self, s: np.ndarray, ood: np.ndarray | None = None) -> np.ndarray:
        return decide_many(s, self.t_block_f, self.t_review_f, ood)


def decide(s: float, t_block: float, t_review: float, ood: bool = False) -> str:
    """Tier for one calibrated score (+inf thresholds disable a tier). OOD escalates ALLOW to REVIEW."""
    if s >= t_block:
        return BLOCK
    if s >= t_review or ood:
        return REVIEW
    return ALLOW


def decide_many(s: np.ndarray, t_block: float, t_review: float, ood: np.ndarray | None = None) -> np.ndarray:
    s = np.asarray(s, dtype=np.float64)
    out = np.full(s.shape, ALLOW, dtype=object)
    review = s >= t_review
    if ood is not None:
        review = review | np.asarray(ood, dtype=bool)
    out[review] = REVIEW
    out[s >= t_block] = BLOCK
    return out


def _cut_points(s_sorted_desc: np.ndarray) -> np.ndarray:
    """Cut points c (1-based counts) at the end of each distinct-score group of a descending array."""
    n = len(s_sorted_desc)
    if n == 0:
        return np.zeros(0, dtype=np.int64)
    ends = np.flatnonzero(s_sorted_desc[1:] != s_sorted_desc[:-1]) + 1
    return np.concatenate([ends, [n]]).astype(np.int64)


def fit_policy(
    scores_val: np.ndarray,
    y_val: np.ndarray,
    ood_val: np.ndarray | None = None,
    *,
    target_precision: float = 0.90,
    min_k: int = 10,
    review_per_1000: float = 1.0,
) -> Policy:
    s = np.asarray(scores_val, dtype=np.float64)
    y = np.asarray(y_val).astype(np.int64)
    if s.shape != y.shape:
        raise ValueError("scores and labels differ in shape")
    if not np.all(np.isfinite(s)):
        raise ValueError("non-finite val scores")
    n = len(s)
    order = np.argsort(-s, kind="stable")
    ss, yy = s[order], y[order]
    cum_tp = np.cumsum(yy)
    cuts = _cut_points(ss)  # counts
    tp_at = cum_tp[cuts - 1] if len(cuts) else np.zeros(0, dtype=np.int64)
    prec = tp_at / cuts if len(cuts) else np.zeros(0)

    k_star = 0
    eligible = cuts >= min_k
    if eligible.any():
        e_idx = np.flatnonzero(eligible)
        running_min = np.minimum.accumulate(prec[e_idx])
        ok = running_min >= target_precision
        if ok.any():
            last_ok = e_idx[np.flatnonzero(ok)[-1]]
            k = int(cuts[last_ok])
            tp_k = int(tp_at[last_ok])
            if tp_k > 0:
                # snap back to the cut point whose tie group contains the last TP within the top k
                last_tp_pos = int(np.flatnonzero(yy[:k])[-1])  # 0-based position
                k = int(cuts[np.searchsorted(cuts, last_tp_pos + 1, side="left")])
            if tp_k >= min_k:
                k_star = k
    tp_k_star = int(cum_tp[k_star - 1]) if k_star > 0 else 0
    if k_star > 0 and tp_k_star < min_k:
        k_star, tp_k_star = 0, 0
    t_block = float(ss[k_star - 1]) if k_star > 0 else None

    slots = int(math.floor(review_per_1000 * n / 1000.0))
    limit = k_star + slots
    valid = cuts[cuts <= limit]
    if len(valid) and valid[-1] > 0:
        review_cut = int(valid[-1])
        t_review = float(ss[review_cut - 1])
    else:
        review_cut = 0
        t_review = None
    if t_block is not None and t_review is not None and t_review > t_block:  # pragma: no cover (defensive)
        t_review = t_block

    tb = math.inf if t_block is None else t_block
    tr = math.inf if t_review is None else t_review
    tiers = decide_many(s, tb, tr, ood_val)
    alerts = int((tiers != ALLOW).sum())
    return Policy(
        t_block=t_block,
        t_review=t_review,
        k_star=int(k_star),
        tp_at_k=tp_k_star,
        precision_at_k=(tp_k_star / k_star) if k_star else None,
        review_slots=slots,
        review_cut=review_cut,
        n_val=int(n),
        expected_alerts_per_1000=1000.0 * alerts / n if n else 0.0,
        target_precision=float(target_precision),
        min_k=int(min_k),
        review_per_1000=float(review_per_1000),
    )
