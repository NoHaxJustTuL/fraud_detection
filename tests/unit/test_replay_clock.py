"""ReplayClock: speed factor, pause/resume, speed change, gap skipping, max speed and lag."""

from __future__ import annotations

import asyncio
import math
import time

import pytest

from fraudrt.replay.clock import ReplayClock, parse_speed

T0 = 1_769_385_600.0


class FakeTime:
    def __init__(self) -> None:
        self.now = 100.0

    def __call__(self) -> float:
        return self.now


@pytest.fixture
def ft() -> FakeTime:
    return FakeTime()


def test_event_time_runs_at_speed(ft):
    clock = ReplayClock(T0, 720.0, clock=ft)
    assert clock.event_now() == T0
    ft.now += 120.0  # 2 wall minutes at 720x = 1 event day
    assert clock.event_now() == pytest.approx(T0 + 86_400)
    assert clock.due_in(T0 + 86_400 + 720) == pytest.approx(1.0)
    assert clock.due_in(T0 + 3600) < 0


def test_pause_freezes_and_resume_continues(ft):
    clock = ReplayClock(T0, 10.0, clock=ft)
    ft.now += 5.0
    clock.pause()
    frozen = clock.event_now()
    assert frozen == pytest.approx(T0 + 50)
    ft.now += 1000.0
    assert clock.event_now() == frozen and clock.paused
    assert clock.due_in(frozen + 1) == math.inf and clock.lag_s(T0) == 0.0
    clock.resume()
    assert clock.event_now() == pytest.approx(frozen)
    ft.now += 2.0
    assert clock.event_now() == pytest.approx(frozen + 20)


def test_speed_change_keeps_event_time_continuous(ft):
    clock = ReplayClock(T0, 10.0, clock=ft)
    ft.now += 3.0
    clock.set_speed(100.0)
    assert clock.event_now() == pytest.approx(T0 + 30)
    ft.now += 1.0
    assert clock.event_now() == pytest.approx(T0 + 130)
    clock.pause()
    clock.set_speed(1000.0)  # also while paused
    assert clock.paused and clock.event_now() == pytest.approx(T0 + 130)
    clock.resume()
    ft.now += 1.0
    assert clock.event_now() == pytest.approx(T0 + 1130)
    with pytest.raises(ValueError):
        clock.set_speed(0.0)


def test_lag_reports_how_far_behind_schedule(ft):
    clock = ReplayClock(T0, 60.0, clock=ft)
    ft.now += 10.0  # schedule is at T0 + 600
    assert clock.lag_s(T0) == pytest.approx(10.0)
    assert clock.lag_s(T0 + 300) == pytest.approx(5.0)
    assert clock.lag_s(T0 + 900) == 0.0  # not due yet


def test_gap_skip_jumps_forward_and_counts(ft):
    clock = ReplayClock(T0, 60.0, max_idle_s=2.0, clock=ft)
    clock.skip_to(T0 + 3600)
    assert clock.event_now() == T0 + 3600 and clock.due_in(T0 + 3600) == 0
    assert clock.gaps_skipped == 1 and clock.skipped_event_s == pytest.approx(3600)
    clock.skip_to(T0)  # never backwards
    assert clock.gaps_skipped == 1 and clock.event_now() == T0 + 3600


def test_max_speed_never_waits(ft):
    clock = ReplayClock(T0, math.inf, clock=ft)
    assert clock.is_max and clock.due_in(T0 + 10**9) == 0.0 and clock.lag_s(T0) == 0.0
    clock.release(T0 + 500)
    assert clock.event_now() == T0 + 500
    clock.set_speed(10.0)  # leaving max speed continues from the last released event
    ft.now += 1.0
    assert clock.event_now() == pytest.approx(T0 + 510)


def test_parse_speed():
    assert parse_speed("max") == math.inf and parse_speed("MAX") == math.inf
    assert parse_speed("720") == 720.0 and parse_speed(None) is None
    for bad in ("0", "-3", "nan", "fast"):
        with pytest.raises(ValueError):
            parse_speed(bad)


@pytest.mark.anyio
@pytest.mark.parametrize("speed", [1.0, 5.0, 20.0])
async def test_slow_replay_does_not_skip_ordinary_spacing(speed):
    clock = ReplayClock(T0, speed)
    waiting = asyncio.create_task(clock.wait_for(T0 + 47.0))  # Zenodo's mean spacing: > 2 wall seconds away
    await asyncio.sleep(0.05)
    assert not waiting.done() and clock.gaps_skipped == 0 and clock.event_now() < T0 + 47.0
    clock.stop()
    assert await waiting is False


@pytest.mark.anyio
async def test_wait_for_paces_skips_gaps_and_stops():
    clock = ReplayClock(T0, 100.0, max_idle_s=0.5)
    t = time.monotonic()
    assert await clock.wait_for(T0 + 10)  # 0.1 s at 100x
    assert 0.07 <= time.monotonic() - t < 1.0
    t = time.monotonic()
    assert await clock.wait_for(T0 + 10 + 3600)  # 36 s away: skipped, no wait
    assert time.monotonic() - t < 0.1 and clock.gaps_skipped == 1

    clock.pause()

    async def resume_later() -> None:
        await asyncio.sleep(0.15)
        clock.resume()

    t = time.monotonic()
    task = asyncio.create_task(resume_later())
    assert await clock.wait_for(clock.event_now() + 1)  # waits for the resume, then 0.01 s
    assert time.monotonic() - t >= 0.14
    await task

    async def stop_later() -> None:
        await asyncio.sleep(0.05)
        clock.stop()

    task = asyncio.create_task(stop_later())
    assert await clock.wait_for(clock.event_now() + 40) is False  # 0.4 s away; stop wakes it early
    assert await clock.sleep_wall(10.0) is False
    await task
