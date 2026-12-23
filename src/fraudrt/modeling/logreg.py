"""Baseline: StandardScaler + LogisticRegression, stored as JSON (``baseline_lr.json``; no pickles).

Grid ``C in {0.01, 0.1, 1, 10} x class_weight in {None, "balanced"}``, picked by val average precision
(train/val only). scikit-learn 1.9: never pass ``penalty=`` or ``n_jobs=`` (the default is L2 / lbfgs).
Scoring from the stored JSON is pure numpy, so evaluation reads the frozen artifact only.
"""

from __future__ import annotations

import itertools
import json
import warnings
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from fraudrt.features import FEATURE_ORDER

C_GRID: tuple[float, ...] = (0.01, 0.1, 1.0, 10.0)
CLASS_WEIGHTS: tuple[str | None, ...] = (None, "balanced")
MAX_ITER = 1000


@dataclass(frozen=True)
class LRBaseline:
    """A fitted StandardScaler + LogisticRegression, held as plain arrays."""

    mean: np.ndarray  # (29,) scaler mean
    scale: np.ndarray  # (29,) scaler scale
    coef: np.ndarray  # (29,) on standardised features
    intercept: float
    C: float
    class_weight: str | None
    grid: list[dict] = field(default_factory=list)  # [{"C", "class_weight", "val_ap", "n_iter"}]

    def decision_function(self, X: np.ndarray) -> np.ndarray:
        """Raw logit for each row of a FEATURE_ORDER matrix."""
        Z = (np.asarray(X, dtype=np.float64) - self.mean) / self.scale
        return Z @ self.coef + self.intercept

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """P(fraud) for each row (uncalibrated; balanced class weights inflate it)."""
        return 1.0 / (1.0 + np.exp(-self.decision_function(X)))

    def to_dict(self) -> dict[str, Any]:
        return {
            "model": "StandardScaler+LogisticRegression",
            "feature_order": list(FEATURE_ORDER),
            "scaler": {"mean": self.mean.tolist(), "scale": self.scale.tolist()},
            "coef": self.coef.tolist(),
            "intercept": float(self.intercept),
            "choice": {"C": float(self.C), "class_weight": self.class_weight},
            "grid": self.grid,
            "selection": "highest val average precision (val is in-sample to selection)",
        }

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), indent=2, allow_nan=False) + "\n"

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "LRBaseline":
        if list(d.get("feature_order", FEATURE_ORDER)) != list(FEATURE_ORDER):
            raise ValueError("baseline_lr.json feature order differs from FEATURE_ORDER")
        return cls(
            mean=np.asarray(d["scaler"]["mean"], dtype=np.float64),
            scale=np.asarray(d["scaler"]["scale"], dtype=np.float64),
            coef=np.asarray(d["coef"], dtype=np.float64),
            intercept=float(d["intercept"]),
            C=float(d["choice"]["C"]),
            class_weight=d["choice"]["class_weight"],
            grid=list(d.get("grid", [])),
        )


def fit_logreg_grid(X_tr: np.ndarray, y_tr: np.ndarray, X_va: np.ndarray, y_va: np.ndarray) -> LRBaseline:
    """Fit the scaler on train, every grid point on train, and keep the one with the highest val AP
    (ties: the earlier grid point)."""
    from sklearn.exceptions import ConvergenceWarning
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import average_precision_score
    from sklearn.preprocessing import StandardScaler
    from threadpoolctl import threadpool_limits  # a scikit-learn dependency

    scaler = StandardScaler().fit(np.asarray(X_tr, dtype=np.float64))
    Z_tr = scaler.transform(X_tr)
    Z_va = scaler.transform(X_va)
    y_tr = np.asarray(y_tr).astype(int)
    y_va = np.asarray(y_va).astype(int)
    grid: list[dict] = []
    best: tuple[float, Any, float, str | None] | None = None
    for C, cw in itertools.product(C_GRID, CLASS_WEIGHTS):
        # one BLAS thread: threaded sums differ in the last bits, so the fit would depend on the thread count
        with warnings.catch_warnings(record=True) as caught, threadpool_limits(limits=1, user_api="blas"):
            warnings.simplefilter("always", ConvergenceWarning)
            lr = LogisticRegression(C=C, class_weight=cw, max_iter=MAX_ITER).fit(Z_tr, y_tr)
        ap = float(average_precision_score(y_va, lr.decision_function(Z_va)))
        converged = not any(issubclass(w.category, ConvergenceWarning) for w in caught)
        grid.append({"C": float(C), "class_weight": cw, "val_ap": ap, "n_iter": int(lr.n_iter_[0]),
                     "converged": converged})
        if best is None or ap > best[0]:
            best = (ap, lr, C, cw)
    assert best is not None
    _, lr, C, cw = best
    return LRBaseline(
        mean=np.asarray(scaler.mean_, dtype=np.float64),
        scale=np.asarray(scaler.scale_, dtype=np.float64),
        coef=np.asarray(lr.coef_[0], dtype=np.float64),
        intercept=float(lr.intercept_[0]),
        C=float(C),
        class_weight=cw,
        grid=grid,
    )
