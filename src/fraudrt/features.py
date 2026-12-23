"""The one shared feature builder for training and serving, with the leakage guard.

Features (29, in FEATURE_ORDER): ``v1..v28`` as-is and ``log1p(amount)``. They are built only from the
allow-listed raw inputs ``v1..v28, amount``; a forbidden set (incumbent outputs, ids, labels, times, ...)
is asserted disjoint from that allow-list. There is no time/hour feature and no entity feature.

LightGBM accepts a wrong column order silently, so every matrix is built in FEATURE_ORDER here.
"""

from __future__ import annotations

from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import pandas as pd

V_COLS: tuple[str, ...] = tuple(f"v{i}" for i in range(1, 29))
# Raw model inputs, in the order used for raw matrices (OOD envelope, drift, reasons).
RAW_INPUTS: tuple[str, ...] = (*V_COLS, "amount")
# Model features, in the exact column order the booster was trained on.
FEATURE_ORDER: tuple[str, ...] = (*V_COLS, "log1p_amount")
N_FEATURES = len(FEATURE_ORDER)
AMOUNT_IDX = RAW_INPUTS.index("amount")

ALLOWED_INPUTS: frozenset[str] = frozenset(RAW_INPUTS)
FORBIDDEN_INPUTS: frozenset[str] = frozenset(
    {
        # incumbent-system outputs (Zenodo)
        "fraud_probability",
        "risk_level",
        "confidence",
        "recommendation",
        "response_time_ms",
        # identifiers / network
        "transaction_id",
        "id",
        "ip",
        "ip_address",
        # time
        "timestamp",
        "time_value",
        "time",
        "event_time",
        "test_date",
        "hour",
        # labels / bookkeeping
        "label",
        "is_fraud",
        "class",
        "split",
    }
)
assert ALLOWED_INPUTS.isdisjoint(FORBIDDEN_INPUTS), "leakage guard: allow-list overlaps forbidden set"


def is_forbidden(column: str) -> bool:
    c = column.lower()
    return c in FORBIDDEN_INPUTS or c.startswith("meta_")


def raw_matrix(data: pd.DataFrame | Mapping[str, Any]) -> np.ndarray:
    """(n, 29) float64 C-contiguous matrix of the raw inputs in RAW_INPUTS order (a fresh, writable copy).

    Only allow-listed columns are read, so any extra columns (meta_*, label, ...) cannot leak.
    """
    if isinstance(data, pd.DataFrame):
        missing = [c for c in RAW_INPUTS if c not in data.columns]
        if missing:
            raise KeyError(f"missing raw inputs: {missing}")
        return np.ascontiguousarray(data.loc[:, list(RAW_INPUTS)].to_numpy(dtype=np.float64, copy=True))
    cols = [np.asarray(data[c], dtype=np.float64).reshape(-1) for c in RAW_INPUTS]
    return np.ascontiguousarray(np.column_stack(cols))


def features_from_raw(raw: np.ndarray) -> np.ndarray:
    """Raw-input matrix (RAW_INPUTS order) -> feature matrix (FEATURE_ORDER). Returns a new array."""
    raw = np.asarray(raw, dtype=np.float64)
    if raw.ndim == 1:
        raw = raw.reshape(1, -1)
    if raw.shape[1] != len(RAW_INPUTS):
        raise ValueError(f"expected {len(RAW_INPUTS)} raw inputs, got {raw.shape[1]}")
    X = np.array(raw, dtype=np.float64, order="C", copy=True)
    X[:, AMOUNT_IDX] = np.log1p(X[:, AMOUNT_IDX])
    return X


def build_features(data: pd.DataFrame | Mapping[str, Any]) -> np.ndarray:
    """The shared feature builder: canonical frame (or column mapping) -> (n, 29) float64 in FEATURE_ORDER."""
    return features_from_raw(raw_matrix(data))


def raw_row(tx: Any) -> np.ndarray:
    """One transaction (pydantic model, dataclass or mapping) -> (1, 29) raw-input row."""
    if isinstance(tx, Mapping):
        vals = [tx[c] for c in RAW_INPUTS]
    else:
        vals = [getattr(tx, c) for c in RAW_INPUTS]
    return np.array([vals], dtype=np.float64)


def raw_rows(txs: Sequence[Any] | Iterable[Any]) -> np.ndarray:
    """Many transactions -> (n, 29) raw-input matrix."""
    rows = [
        [tx[c] for c in RAW_INPUTS] if isinstance(tx, Mapping) else [getattr(tx, c) for c in RAW_INPUTS]
        for tx in txs
    ]
    return np.array(rows, dtype=np.float64).reshape(-1, len(RAW_INPUTS))
