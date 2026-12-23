"""Platt calibration on the val raw scores: ``p = sigmoid(a * raw + b)``.

Isotonic regression is rejected: it overfits the 55 ULB val frauds. The fit is scikit-learn's default
L2-regularised logistic regression (C = 1, lbfgs) on the 1-D raw margin, which stays finite under the
perfect separation seen on Zenodo. (``CalibratedClassifierCV(cv="prefit")`` was removed in sklearn 1.9.)
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import stats


@dataclass(frozen=True)
class Platt:
    a: float
    b: float

    def __call__(self, raw: np.ndarray) -> np.ndarray:
        z = self.a * np.asarray(raw, dtype=np.float64) + self.b
        return 1.0 / (1.0 + np.exp(-z))

    def scalar(self, raw: float) -> float:
        """Calibrated probability of one raw score; bit-identical to ``self(np.array([raw]))[0]``."""
        return float(self(np.array([raw], dtype=np.float64))[0])

    def to_dict(self) -> dict:
        return {"method": "platt", "a": float(self.a), "b": float(self.b)}

    @classmethod
    def from_dict(cls, d: dict) -> "Platt":
        if d.get("method", "platt") != "platt":
            raise ValueError(f"unsupported calibration method {d.get('method')!r}")
        return cls(a=float(d["a"]), b=float(d["b"]))


def fit_platt(raw_val: np.ndarray, y_val: np.ndarray) -> Platt:
    from sklearn.linear_model import LogisticRegression
    from threadpoolctl import threadpool_limits  # a scikit-learn dependency

    x = np.asarray(raw_val, dtype=np.float64).reshape(-1, 1)
    y = np.asarray(y_val).astype(int)
    lr = LogisticRegression(C=1.0, max_iter=1000)
    with threadpool_limits(limits=1, user_api="blas"):  # threaded BLAS sums differ in the last bits
        lr.fit(x, y)
    return Platt(a=float(lr.coef_[0, 0]), b=float(lr.intercept_[0]))


def brier(p: np.ndarray, y: np.ndarray) -> float:
    p = np.asarray(p, dtype=np.float64)
    return float(np.mean((p - np.asarray(y, dtype=np.float64)) ** 2))


def log_loss(p: np.ndarray, y: np.ndarray, eps: float = 1e-15) -> float:
    p = np.clip(np.asarray(p, dtype=np.float64), eps, 1 - eps)
    y = np.asarray(y, dtype=np.float64)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def poisson_ci(k: float, alpha: float = 0.05) -> tuple[float, float]:
    """Exact (Garwood) two-sided CI for a Poisson mean given expected count ``k`` treated as the mean."""
    lo = 0.0 if k <= 0 else float(stats.chi2.ppf(alpha / 2, 2 * k) / 2)
    hi = float(stats.chi2.ppf(1 - alpha / 2, 2 * (k + 1)) / 2)
    return lo, hi


def poisson_interval(mu: float, alpha: float = 0.05) -> tuple[float, float]:
    """Central ``1 - alpha`` prediction interval for a count drawn from Poisson(``mu``) (integer bounds).

    This is the interval to compare an observed count against an expected one: unlike :func:`poisson_ci`
    applied to a fractional expected count, it contains 0 whenever ``P(X = 0)`` is large (small ``mu``).
    """
    if mu <= 0:
        return 0.0, 0.0
    return float(stats.poisson.ppf(alpha / 2, mu)), float(stats.poisson.ppf(1 - alpha / 2, mu))


def reliability_table(p: np.ndarray, y: np.ndarray, edges: tuple[float, ...] | None = None) -> list[dict]:
    """Expected vs observed fraud counts per score bin, with a 95% Poisson interval on the expected count
    (:func:`poisson_interval`: the central 95% range of a Poisson count with mean = expected).

    Default bins are log-spaced for the rare-event regime: [0, 1e-4, 1e-3, 1e-2, 0.1, 0.5, 0.9, 1].
    """
    p = np.asarray(p, dtype=np.float64)
    y = np.asarray(y).astype(int)
    edges = edges or (0.0, 1e-4, 1e-3, 1e-2, 0.1, 0.5, 0.9, 1.0 + 1e-12)
    rows = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (p >= lo) & (p < hi)
        n = int(m.sum())
        expected = float(p[m].sum())
        observed = int(y[m].sum())
        ci = poisson_interval(expected)
        rows.append(
            {
                "bin": f"[{lo:g}, {min(hi, 1.0):g})",
                "n": n,
                "mean_p": float(p[m].mean()) if n else None,
                "expected": expected,
                "observed": observed,
                "expected_ci95": [ci[0], ci[1]],
                "observed_in_ci": bool(ci[0] <= observed <= ci[1]),
            }
        )
    return rows
