"""Drift statistics shared by offline analysis and the live monitor.

PSI uses 10 bins defined by reference deciles (9 interior edges), with ``eps = 1e-4`` added to empty-bin
fractions. Bin assignment is ``np.searchsorted(edges, x, side="right")`` so bins are ``(-inf, e1)``,
``[e1, e2)``, ..., ``[e9, +inf)``; reference fractions are measured with the same rule, which handles ties.
"""

from __future__ import annotations

import numpy as np
from scipy import stats

PSI_EPS = 1e-4
N_BINS = 10


def decile_edges(x: np.ndarray) -> np.ndarray:
    """9 interior decile edges of ``x`` (deduplicated; may be fewer than 9 for heavily tied data)."""
    x = np.asarray(x, dtype=np.float64)
    q = np.quantile(x, np.linspace(0.1, 0.9, 9))
    return np.unique(q)


def bin_counts(x: np.ndarray, edges: np.ndarray) -> np.ndarray:
    idx = np.searchsorted(np.asarray(edges, dtype=np.float64), np.asarray(x, dtype=np.float64), side="right")
    return np.bincount(idx, minlength=len(edges) + 1).astype(np.int64)


def bin_fractions(x: np.ndarray, edges: np.ndarray) -> np.ndarray:
    c = bin_counts(x, edges)
    return c / max(int(c.sum()), 1)


def psi_from_fractions(ref: np.ndarray, cur: np.ndarray, eps: float = PSI_EPS) -> float:
    ref = np.maximum(np.asarray(ref, dtype=np.float64), eps)
    cur = np.maximum(np.asarray(cur, dtype=np.float64), eps)
    return float(np.sum((cur - ref) * np.log(cur / ref)))


def psi(ref_fracs: np.ndarray, x: np.ndarray, edges: np.ndarray, eps: float = PSI_EPS) -> float:
    """PSI of sample ``x`` against reference fractions on the same ``edges``."""
    return psi_from_fractions(ref_fracs, bin_fractions(x, edges), eps)


def psi_samples(ref: np.ndarray, cur: np.ndarray, eps: float = PSI_EPS) -> float:
    """PSI of ``cur`` vs ``ref`` using deciles of ``ref``."""
    edges = decile_edges(ref)
    return psi(bin_fractions(ref, edges), cur, edges, eps)


def ks(ref: np.ndarray, cur: np.ndarray) -> tuple[float, float]:
    r = stats.ks_2samp(np.asarray(ref, dtype=np.float64), np.asarray(cur, dtype=np.float64))
    return float(r.statistic), float(r.pvalue)


def windowed_psi(ref_fracs: np.ndarray, edges: np.ndarray, stream: np.ndarray, window: int = 1000) -> np.ndarray:
    """PSI over consecutive non-overlapping windows of a score stream (offline drift analysis)."""
    s = np.asarray(stream, dtype=np.float64)
    out = [psi(ref_fracs, s[i : i + window], edges) for i in range(0, len(s) - window + 1, window)]
    return np.asarray(out)
