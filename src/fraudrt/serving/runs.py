"""Runs: the scope of idempotency, monitor windows and KPIs.

The server opens a ``session`` run at start; each replay opens a new run unless it continues the current
one (``fresh: false``). A run records what traffic it carries (dataset, split, speed) and its event-time
window (the split bounds when dataset and split are known), which the feedback export carries so that
"feedback from a window never trains a model evaluated on that window" can be enforced downstream.

This module is pure state; :class:`fraudrt.serving.app.ServiceContext.open_run` does the side effects
(writer row, idempotency reset, monitor reset, ``reset`` event, banners).
"""

from __future__ import annotations

import secrets
import time
from dataclasses import dataclass
from typing import Callable

from fraudrt.config import DATASET_ALIASES, canonical_dataset
from fraudrt.data.splits import SPLIT_BOUNDS, day_bounds

RUN_KEYS: tuple[str, ...] = (
    "run_id", "kind", "dataset", "split", "speed", "label", "model_id", "opened_at", "boot_id",
)


def normalize_dataset(dataset: str | None) -> str | None:
    """Canonical dataset name for known aliases (``zenodo`` -> ``zenodo_v7``); other names pass through."""
    if dataset is None:
        return None
    return canonical_dataset(dataset) if dataset.strip().lower() in DATASET_ALIASES else dataset


def run_window(dataset: str | None, split: str | None, day: str | None = None) -> tuple[float | None, float | None]:
    """[start, end) event-time window of a run: a UTC day if given, else the split bounds, else unknown."""
    if day is not None and dataset is not None:
        return day_bounds(dataset, day)
    bounds = SPLIT_BOUNDS.get(dataset or "", {}).get(split or "")
    return (float(bounds[0]), float(bounds[1])) if bounds else (None, None)


@dataclass
class Run:
    """One run: what traffic it carries and its event-time window."""

    run_id: str
    kind: str
    dataset: str | None
    split: str | None
    speed: float | None
    label: str | None
    model_id: str | None
    opened_at: float
    boot_id: str
    window_start: float | None = None
    window_end: float | None = None
    closed_at: float | None = None

    def to_dict(self) -> dict:
        """RunDict (SSE payloads)."""
        return {k: getattr(self, k) for k in RUN_KEYS}

    def to_row(self) -> dict:
        """A ``runs`` table row: RunDict plus the event-time window and close time (also the REST form)."""
        return {**self.to_dict(), "window_start": self.window_start, "window_end": self.window_end, "closed_at": self.closed_at}


def new_run_id(kind: str, now: float) -> str:
    """``<kind>-<UTC timestamp>-<6 hex>``, unique across restarts."""
    return f"{kind}-{time.strftime('%Y%m%dT%H%M%S', time.gmtime(now))}-{secrets.token_hex(3)}"


class RunManager:
    """Holds the current run and every run opened by this process (feedback rows need their windows)."""

    def __init__(self, boot_id: str, clock: Callable[[], float] = time.time) -> None:
        self.boot_id = boot_id
        self.clock = clock
        self.current: Run | None = None
        self._runs: dict[str, Run] = {}

    def open(
        self,
        *,
        kind: str,
        dataset: str | None,
        split: str | None,
        speed: float | None,
        label: str | None,
        model_id: str | None,
        day: str | None = None,
    ) -> tuple[Run, Run | None]:
        """Open a new current run; returns (new run, the previous run which is now closed)."""
        now = self.clock()
        ds = normalize_dataset(dataset)
        start, end = run_window(ds, split, day)
        run = Run(
            run_id=new_run_id(kind, now),
            kind=kind,
            dataset=ds,
            split=split,
            speed=None if speed is None else float(speed),
            label=label,
            model_id=model_id,
            opened_at=now,
            boot_id=self.boot_id,
            window_start=start,
            window_end=end,
        )
        prev = self.close_current(now)
        self.current = run
        self._runs[run.run_id] = run
        return run, prev

    def close_current(self, now: float | None = None) -> Run | None:
        """Mark the current run closed (it stays retrievable); returns it."""
        prev = self.current
        if prev is not None and prev.closed_at is None:
            prev.closed_at = self.clock() if now is None else now
        self.current = None
        return prev

    def get(self, run_id: str) -> Run | None:
        """A run opened by this process (open or closed), or None."""
        return self._runs.get(run_id)
