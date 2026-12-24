"""Replay clock: event time runs at ``speed`` x wall time (720x = 1 event-day in 2 wall-minutes).

The clock maps event time to wall time through an anchor ``(anchor_wall, anchor_event)``: while running,
``event_now = anchor_event + (wall_now - anchor_wall) * speed``. Every control re-anchors at the current
position, so event time is continuous across them:

* **pause / resume**: event time freezes while paused and continues from the same point;
* **set_speed**: takes effect immediately (also while paused);
* **gap skipping**: when the next transaction is more than ``max_idle_s`` wall seconds away *and* the hole is an
  idle one (more than ``min_gap_event_s`` event seconds), the clock jumps forward to it (``skip_to``), so a hole
  in the data does not stall a demo. Ordinary spacing is never skipped, however slow the replay (Zenodo's mean
  spacing is 47 s: a 1x replay really runs at 1x). Skipped event seconds are counted;
* **max speed** (``speed=math.inf``, CLI only): nothing waits; event time is the last released transaction;
* **lag**: how far (wall seconds) the sender is behind the schedule, ``wall_now - due_wall(event_time)``.

The clock never drops anything: it only says when a transaction is due. Waiting is asyncio-based and wakes
early on any control change, so pause, speed and stop act within one wake-up.
"""

from __future__ import annotations

import asyncio
import math
import time
from typing import Callable

MAX_IDLE_WALL_S = 2.0  # skip gaps longer than this (wall seconds at the current speed) ...
MIN_GAP_EVENT_S = 600.0  # ... that are idle: longer than any ordinary spacing in the data (event seconds)
_POLL_S = 0.25  # upper bound on one sleep, so schedule changes from other threads are noticed


def parse_speed(value: str | float | None) -> float | None:
    """``"max"`` -> ``math.inf``; a positive finite number -> float; None -> None (use the dataset default)."""
    if value is None:
        return None
    if isinstance(value, str) and value.strip().lower() == "max":
        return math.inf
    speed = float(value)
    if not (speed > 0) or math.isnan(speed):
        raise ValueError(f"speed must be > 0 or 'max', got {value!r}")
    return speed


class ReplayClock:
    """Event-time schedule with pause/resume, speed changes, gap skipping and lag reporting."""

    def __init__(
        self,
        start_event: float,
        speed: float,
        *,
        max_idle_s: float = MAX_IDLE_WALL_S,
        min_gap_event_s: float = MIN_GAP_EVENT_S,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if not (speed > 0):
            raise ValueError(f"speed must be > 0, got {speed}")
        self._now = clock
        self.speed = float(speed)
        self.max_idle_s = float(max_idle_s)
        self.min_gap_event_s = float(min_gap_event_s)
        self._anchor_wall = clock()
        self._anchor_event = float(start_event)
        self._released = float(start_event)  # event time of the last released (sent) transaction
        self.paused = False
        self.stopped = False
        self.gaps_skipped = 0
        self.skipped_event_s = 0.0
        self._changed: asyncio.Event | None = None

    # ------------------------------------------------------------------------------ reading
    @property
    def is_max(self) -> bool:
        """True at max speed (no waiting)."""
        return math.isinf(self.speed)

    def event_now(self) -> float:
        """Scheduled event time now (frozen while paused; the last released event at max speed)."""
        if self.is_max:
            return self._released
        if self.paused:
            return self._anchor_event
        return self._anchor_event + (self._now() - self._anchor_wall) * self.speed

    def due_in(self, event_time: float) -> float:
        """Wall seconds until ``event_time`` is due (<= 0: due now); +inf while paused or stopped."""
        if self.stopped or self.paused:
            return math.inf
        if self.is_max:
            return 0.0
        return (float(event_time) - self.event_now()) / self.speed

    def lag_s(self, event_time: float) -> float:
        """Wall seconds the sender is behind schedule for a transaction at ``event_time`` (0 when not late,
        at max speed, or while paused)."""
        if self.is_max or self.paused:
            return 0.0
        return max(0.0, (self.event_now() - float(event_time)) / self.speed)

    # ----------------------------------------------------------------------------- controls
    def _rebase(self) -> None:
        self._anchor_event = self.event_now()
        self._anchor_wall = self._now()

    def pause(self) -> None:
        """Freeze event time."""
        if not self.paused:
            self._rebase()
            self.paused = True
            self._notify()

    def resume(self) -> None:
        """Continue from the frozen event time."""
        if self.paused:
            self.paused = False
            self._anchor_wall = self._now()
            self._notify()

    def set_speed(self, speed: float) -> None:
        """Change the speed factor now (event time stays continuous)."""
        if not (speed > 0):
            raise ValueError(f"speed must be > 0, got {speed}")
        if self.is_max:
            self._anchor_event = self._released
            self._anchor_wall = self._now()
        else:
            self._rebase()
        self.speed = float(speed)
        self._notify()

    def skip_to(self, event_time: float) -> None:
        """Jump the schedule forward so ``event_time`` is due now (gap skipping)."""
        now_event = self.event_now()
        if event_time > now_event:
            self.skipped_event_s += float(event_time) - now_event
            self.gaps_skipped += 1
            self._anchor_event = float(event_time)
            self._anchor_wall = self._now()

    def release(self, event_time: float) -> None:
        """Record that the transaction at ``event_time`` was sent (drives event time at max speed)."""
        self._released = max(self._released, float(event_time))

    def stop(self) -> None:
        """Wake every waiter; ``wait_for`` returns immediately from now on."""
        self.stopped = True
        self._notify()

    # ------------------------------------------------------------------------------ waiting
    def _notify(self) -> None:
        if self._changed is not None:
            self._changed.set()

    async def _sleep(self, timeout: float | None) -> None:
        if self._changed is None:
            self._changed = asyncio.Event()
        self._changed.clear()
        try:
            await asyncio.wait_for(self._changed.wait(), timeout=timeout)
        except TimeoutError:
            pass

    async def wait_for(self, event_time: float) -> bool:
        """Wait until ``event_time`` is due (skipping a long idle gap). Returns False if stopped."""
        while not self.stopped:
            if self.paused:
                await self._sleep(_POLL_S)
                continue
            wait = self.due_in(event_time)
            if wait <= 0:
                return True
            if wait > self.max_idle_s and event_time - self.event_now() > self.min_gap_event_s:
                self.skip_to(event_time)
                return True
            await self._sleep(min(wait, _POLL_S))
        return False

    async def sleep_wall(self, seconds: float) -> bool:
        """Sleep ``seconds`` of wall time (early on stop); returns False if stopped."""
        deadline = self._now() + seconds
        while not self.stopped:
            left = deadline - self._now()
            if left <= 0:
                return True
            await self._sleep(min(left, _POLL_S))
        return False
