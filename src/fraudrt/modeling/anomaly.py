"""Unsupervised baselines, reported only: IsolationForest and Mahalanobis distance.

Both are fitted on the training features without labels and score the evaluated rows (higher = more
anomalous). They never feed the alert policy. On ULB they reach a PR-AUC of roughly 0.04, far below the
supervised models; on Zenodo every method separates the classes.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

SEED = 42
IFOREST_TREES = 200


@dataclass(frozen=True)
class Mahalanobis:
    """Squared Mahalanobis distance to the training mean (pseudo-inverse covariance)."""

    mean: np.ndarray
    precision: np.ndarray

    @classmethod
    def fit(cls, X: np.ndarray) -> "Mahalanobis":
        X = np.asarray(X, dtype=np.float64)
        mean = X.mean(axis=0)
        cov = np.cov(X, rowvar=False)
        return cls(mean=mean, precision=np.linalg.pinv(cov))

    def score(self, X: np.ndarray) -> np.ndarray:
        D = np.asarray(X, dtype=np.float64) - self.mean
        return np.einsum("ij,jk,ik->i", D, self.precision, D)


def isolation_forest_scores(X_train: np.ndarray, X_eval: np.ndarray, seed: int = SEED) -> np.ndarray:
    """Fit an IsolationForest on ``X_train``; anomaly score of ``X_eval`` (negated ``score_samples``)."""
    from sklearn.ensemble import IsolationForest

    forest = IsolationForest(n_estimators=IFOREST_TREES, random_state=seed).fit(np.asarray(X_train, dtype=np.float64))
    return -forest.score_samples(np.asarray(X_eval, dtype=np.float64))


def unsupervised_scores(X_train: np.ndarray, X_eval: np.ndarray, seed: int = SEED) -> dict[str, np.ndarray]:
    """Anomaly scores of ``X_eval`` from both unsupervised models fitted on ``X_train`` (labels unused)."""
    return {
        "isolation_forest": isolation_forest_scores(X_train, X_eval, seed),
        "mahalanobis": Mahalanobis.fit(X_train).score(X_eval),
    }
