"""Time splits (half-open intervals on ``event_time``) with the row and fraud counts asserted.

| dataset | train | val | test |
|---|---|---|---|
| ULB (by Time)     | 0-33 h: 167,622 / 360 | 33-40 h: 57,243 / 55 | 40-48 h: 59,942 / 77 |
| Zenodo (UTC days) | Jan 1-17: 31,395 / 53 | Jan 18-24: 12,826 / 26 | Jan 25-31: 12,741 / 19 |
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from fraudrt.config import canonical_dataset

SPLITS: tuple[str, ...] = ("train", "val", "test")

# Nominal anchor for ULB: event_time = ULB_EPOCH_ANCHOR + Time (2013-09-01T00:00:00Z, documented as nominal).
ULB_EPOCH_ANCHOR = 1_377_993_600
_H = 3600
_D = 86_400
ZENODO_JAN1 = 1_767_225_600  # 2026-01-01T00:00:00Z

# [start, end) in event_time (epoch seconds, UTC)
SPLIT_BOUNDS: dict[str, dict[str, tuple[float, float]]] = {
    "ulb": {
        "train": (ULB_EPOCH_ANCHOR + 0 * _H, ULB_EPOCH_ANCHOR + 33 * _H),
        "val": (ULB_EPOCH_ANCHOR + 33 * _H, ULB_EPOCH_ANCHOR + 40 * _H),
        "test": (ULB_EPOCH_ANCHOR + 40 * _H, ULB_EPOCH_ANCHOR + 48 * _H),
    },
    "zenodo_v7": {
        "train": (ZENODO_JAN1, ZENODO_JAN1 + 17 * _D),  # Jan 1-17
        "val": (ZENODO_JAN1 + 17 * _D, ZENODO_JAN1 + 24 * _D),  # Jan 18-24
        "test": (ZENODO_JAN1 + 24 * _D, ZENODO_JAN1 + 31 * _D),  # Jan 25-31
    },
}

# (rows, frauds) per split
EXPECTED_COUNTS: dict[str, dict[str, tuple[int, int]]] = {
    "ulb": {"train": (167_622, 360), "val": (57_243, 55), "test": (59_942, 77)},
    "zenodo_v7": {"train": (31_395, 53), "val": (12_826, 26), "test": (12_741, 19)},
}


def assign_splits(df: pd.DataFrame, dataset: str, *, check: bool = True) -> pd.DataFrame:
    """Return a copy of ``df`` with a ``split`` column; every row must fall in exactly one interval."""
    ds = canonical_dataset(dataset)
    t = df["event_time"].to_numpy(dtype=np.float64)
    split = np.full(len(df), "", dtype=object)
    for name, (lo, hi) in SPLIT_BOUNDS[ds].items():
        split[(t >= lo) & (t < hi)] = name
    if (split == "").any():
        bad = int((split == "").sum())
        raise ValueError(f"{ds}: {bad} rows fall outside every split interval")
    out = df.copy()
    out["split"] = pd.Series(split, index=df.index, dtype="str")
    if check:
        check_counts(out, ds)
    return out


def split_counts(df: pd.DataFrame) -> dict[str, tuple[int, int]]:
    g = df.groupby("split", sort=False)["label"]
    return {str(k): (int(v.size), int(v.sum())) for k, v in g}


def check_counts(df: pd.DataFrame, dataset: str) -> None:
    ds = canonical_dataset(dataset)
    got = split_counts(df)
    want = EXPECTED_COUNTS[ds]
    if {k: got.get(k) for k in SPLITS} != want:
        raise AssertionError(f"{ds} split counts {got} != expected {want}")


def day_bounds(dataset: str, day: str) -> tuple[float, float]:
    """[start, end) epoch seconds of a UTC calendar day ``YYYY-MM-DD`` (for replay ``--day``)."""
    start = pd.Timestamp(day, tz="UTC")
    lo = start.timestamp()
    return float(lo), float(lo + _D)
