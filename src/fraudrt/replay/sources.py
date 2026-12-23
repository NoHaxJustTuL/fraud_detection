"""Replay sources: the processed parquet files, sliced by split, UTC day and row offsets.

A :class:`ReplaySource` is the ordered selection of transactions to replay. The labels stay on the replay
side (the oracle analyst and the true missed-fraud count use them); payloads are built with
:func:`fraudrt.data.fixtures.payload_from_row` and never carry the label or any ``meta_*`` column.

Selection order: the split (``None`` = every split), then the UTC day (``YYYY-MM-DD``, half-open
``[00:00, 24:00)`` from :func:`fraudrt.data.splits.day_bounds`), then ``start`` / ``limit`` as row offsets
within that selection. Rows are stably sorted by event time (the processed files already are).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable

import numpy as np
import pandas as pd

from fraudrt.config import Config
from fraudrt.data.fixtures import payload_from_row
from fraudrt.data.splits import day_bounds
from fraudrt.features import RAW_INPUTS

# Columns a replay needs (labels stay here, never in a payload).
SOURCE_COLUMNS: tuple[str, ...] = ("transaction_id", "event_time", *RAW_INPUTS, "label", "split")

FrameLoader = Callable[[str, str | None], pd.DataFrame]


def processed_loader(cfg: Config) -> FrameLoader:
    """``loader(dataset, split)`` reading ``data/processed/<dataset>.parquet`` (FileNotFoundError if missing)."""
    from fraudrt.data.loaders import load_processed

    def load(dataset: str, split: str | None) -> pd.DataFrame:
        return load_processed(dataset, cfg, split=split, columns=list(SOURCE_COLUMNS))

    return load


@dataclass(frozen=True)
class ReplaySource:
    """The transactions of one replay, in event-time order, with their held-out labels."""

    dataset: str
    split: str | None
    day: str | None
    start: int
    limit: int | None
    transaction_id: list[str]
    event_time: np.ndarray  # float64 epoch seconds, non-decreasing
    labels: np.ndarray  # int8, never sent
    raw: np.ndarray  # (n, 29) float64 in RAW_INPUTS order
    selection_size: int  # rows in the split/day selection before start/limit
    _index: dict[str, int] = field(default_factory=dict, repr=False, compare=False)

    def __len__(self) -> int:
        return len(self.transaction_id)

    @property
    def n_frauds(self) -> int:
        """Labelled frauds in the replayed slice."""
        return int(self.labels.sum())

    @property
    def window(self) -> tuple[float, float] | None:
        """(first, last) event time of the slice, or None when empty."""
        if not len(self):
            return None
        return float(self.event_time[0]), float(self.event_time[-1])

    def payload(self, i: int) -> dict:
        """Request body of row ``i``: ``{transaction_id, event_time, amount, v1..v28}`` (no label)."""
        row: dict[str, Any] = {"transaction_id": self.transaction_id[i], "event_time": self.event_time[i]}
        row.update(zip(RAW_INPUTS, self.raw[i].tolist()))
        return payload_from_row(row)

    def payloads(self, lo: int, hi: int) -> list[dict]:
        """Request bodies of rows ``lo:hi``."""
        return [self.payload(i) for i in range(lo, min(hi, len(self)))]

    def label(self, i: int) -> int:
        """Held-out label of row ``i`` (replay side only)."""
        return int(self.labels[i])

    def index_of(self, transaction_id: str) -> int | None:
        """Row index of a transaction id in this slice, or None."""
        if not self._index:
            self._index.update((t, i) for i, t in enumerate(self.transaction_id))
        return self._index.get(transaction_id)

    def describe(self) -> dict:
        """JSON-ready summary of the selection."""
        win = self.window
        return {
            "dataset": self.dataset,
            "split": self.split,
            "day": self.day,
            "start": self.start,
            "limit": self.limit,
            "rows": len(self),
            "frauds": self.n_frauds,
            "selection_rows": self.selection_size,
            "event_time_first": win[0] if win else None,
            "event_time_last": win[1] if win else None,
        }


def select_frame(
    df: pd.DataFrame,
    *,
    dataset: str,
    split: str | None = None,
    day: str | None = None,
    start: int | None = None,
    limit: int | None = None,
) -> ReplaySource:
    """Build a :class:`ReplaySource` from a canonical frame (split filter, day filter, then row offsets)."""
    if start is not None and start < 0:
        raise ValueError(f"start must be >= 0, got {start}")
    if limit is not None and limit < 1:
        raise ValueError(f"limit must be >= 1, got {limit}")
    sel = df
    if split is not None and "split" in sel.columns:
        sel = sel[sel["split"] == split]
    if day is not None:
        lo, hi = day_bounds(dataset, day)
        t = sel["event_time"].to_numpy(dtype=np.float64)
        sel = sel[(t >= lo) & (t < hi)]
        if sel.empty:
            where = f"the {split} split of {dataset}" if split else dataset
            raise ValueError(f"no transactions of {where} on {day} (UTC)")
    sel = sel.sort_values("event_time", kind="stable")
    n_sel = len(sel)
    offset = int(start or 0)
    if n_sel and offset >= n_sel:
        raise ValueError(f"start {offset} is past the end of the selection ({n_sel} rows)")
    stop = n_sel if limit is None else min(n_sel, offset + int(limit))
    sel = sel.iloc[offset:stop]
    if sel.empty:
        raise ValueError(f"empty replay selection for {dataset} (split={split}, day={day})")
    return ReplaySource(
        dataset=dataset,
        split=split,
        day=day,
        start=offset,
        limit=limit,
        transaction_id=[str(x) for x in sel["transaction_id"].tolist()],
        event_time=sel["event_time"].to_numpy(dtype=np.float64, copy=True),
        labels=sel["label"].to_numpy(dtype=np.int8, copy=True),
        raw=np.ascontiguousarray(sel.loc[:, list(RAW_INPUTS)].to_numpy(dtype=np.float64, copy=True)),
        selection_size=n_sel,
    )


def load_source(
    loader: FrameLoader,
    *,
    dataset: str,
    split: str | None = "test",
    day: str | None = None,
    start: int | None = None,
    limit: int | None = None,
) -> ReplaySource:
    """Load the dataset with ``loader(dataset, split)`` and select the replay slice."""
    return select_frame(loader(dataset, split), dataset=dataset, split=split, day=day, start=start, limit=limit)
