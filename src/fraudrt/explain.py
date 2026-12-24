"""Explanations from LightGBM ``pred_contrib`` (exact TreeSHAP; the last column is the bias).

Only computed for REVIEW, BLOCK, OOD and audit rows (≈ 0.45 ms per row). Each reason is one of the top-3
positive contributions, phrased against legitimate-training percentiles of the raw input, e.g.
``"v14 = -8.2, lower than 99.9% of legitimate transactions"``.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from fraudrt.features import FEATURE_ORDER, RAW_INPUTS

# feature name -> raw input it is computed from (only log1p_amount differs)
FEATURE_TO_RAW = {f: ("amount" if f == "log1p_amount" else f) for f in FEATURE_ORDER}

# Quantile levels stored in metadata["reasons"]: 5-point steps, finer in the tails. With linear interpolation
# between them, the stated percentages of flagged rows stay within 1 point of the exact share.
REASON_LEVELS: tuple[float, ...] = (
    0.0, 0.001, 0.005, 0.01, 0.025, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5,
    0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95, 0.975, 0.99, 0.995, 0.999, 1.0,
)


def contributions(booster: Any, X: np.ndarray) -> np.ndarray:
    """(n, 30) SHAP contributions in raw-margin units; column 29 is the bias."""
    return np.asarray(booster.predict(np.asarray(X, dtype=np.float64), pred_contrib=True, num_threads=1))


def percentile_of(value: float, levels: list[float], values: list[float]) -> float:
    """Fraction of legitimate training values below ``value`` (interpolated on the stored quantile grid)."""
    q = np.asarray(values, dtype=np.float64)
    lv = np.asarray(levels, dtype=np.float64)
    if value <= q[0]:
        return 0.0
    if value >= q[-1]:
        return 1.0
    # np.interp needs increasing xp: collapse ties by taking the mean level of each tie group
    uq, inv = np.unique(q, return_inverse=True)
    ul = np.bincount(inv, weights=lv) / np.bincount(inv)
    return float(np.interp(value, uq, ul))


def phrase(name: str, value: float, pct: float, lo: float, hi: float) -> str:
    """``lo`` / ``hi`` are the legitimate training minimum and maximum: "every" needs a value strictly outside
    them, and inside them the percentage is capped at 99.9 (never "100.0%")."""
    if value < lo:
        rel = "lower than every legitimate training transaction"
    elif value > hi:
        rel = "higher than every legitimate training transaction"
    elif value == lo:
        rel = "equal to the lowest legitimate training value"
    elif value == hi:
        rel = "equal to the highest legitimate training value"
    elif pct < 0.5:
        rel = f"lower than {min(100 * (1 - pct), 99.9):.1f}% of legitimate transactions"
    else:
        rel = f"higher than {min(100 * pct, 99.9):.1f}% of legitimate transactions"
    return f"{name} = {value:.4g}, {rel}"


def top_reasons(contrib_row: np.ndarray, raw_row: np.ndarray, reasons_ref: dict, top: int = 3) -> list[dict]:
    """Top-``top`` positive contributions of one row as dicts {feature, value, contribution, percentile, text}."""
    c = np.asarray(contrib_row, dtype=np.float64)[: len(FEATURE_ORDER)]
    raw = np.asarray(raw_row, dtype=np.float64).reshape(-1)
    order = np.argsort(-c, kind="stable")
    out: list[dict] = []
    levels = reasons_ref["levels"]
    for j in order[:top]:
        if c[j] <= 0:
            break
        rname = FEATURE_TO_RAW[FEATURE_ORDER[j]]
        value = float(raw[RAW_INPUTS.index(rname)])
        quantiles = reasons_ref["values"][rname]
        pct = percentile_of(value, levels, quantiles)
        out.append(
            {
                "feature": rname,
                "value": value,
                "contribution": float(c[j]),
                "percentile": pct,
                "text": phrase(rname, value, pct, quantiles[0], quantiles[-1]),
            }
        )
    return out


def explain_rows(booster: Any, X: np.ndarray, raw: np.ndarray, reasons_ref: dict, top: int = 3) -> list[list[dict]]:
    if len(X) == 0:
        return []
    C = contributions(booster, X)
    return [top_reasons(C[i], raw[i], reasons_ref, top) for i in range(len(X))]


def global_mean_abs_shap(booster: Any, X: np.ndarray) -> dict[str, float]:
    """Global importance: mean |SHAP| per feature (bias excluded), sorted descending."""
    C = contributions(booster, X)[:, : len(FEATURE_ORDER)]
    m = np.abs(C).mean(axis=0)
    order = np.argsort(-m, kind="stable")
    return {FEATURE_ORDER[i]: float(m[i]) for i in order}
