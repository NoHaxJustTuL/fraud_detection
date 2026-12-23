"""Replay engine and the in-process replay controller.

:class:`ReplayEngine` sends a :class:`~fraudrt.replay.sources.ReplaySource` to a sink on the
:class:`~fraudrt.replay.clock.ReplayClock` schedule:

* mode ``single``: one transaction per send, at its due time (each awaited before the next);
* mode ``batch``: everything due, up to ``batch_max`` items, at most one batch per ``batch_interval_ms``
  (at max speed: full batches back to back).

It never drops a transaction: a sink retries with the same ids or raises, and then the engine stops and
reports how far it got (resume with ``--start``). It also stops when the server answers from another run than
``run_id`` (someone opened a new run mid-replay), rather than spread the slice over two runs. It records every
response (status, decision, scores, service and client time, alert), the lag behind schedule, and, from the
held-out labels, the frauds alerted and the **true** number of missed frauds (labelled frauds the service let
through as ALLOW), which reports show beside the Horvitz-Thompson audit estimate. An optional
:class:`~fraudrt.replay.oracle.Oracle` resolves alerts after its event-time delay. ``on_status(status,
reason)`` is called on every state change and about once a second while running (``reason`` = ``"state"`` /
``"progress"``).

:class:`ReplayController` is what the app's ``/v1/replay/*`` endpoints drive (``ctx.replay``): it loads the
slice off the event loop, opens a run (``ctx.open_run(kind="replay", ...)``, unless ``fresh=False`` reuses the
current one), scores through :class:`~fraudrt.replay.sinks.InProcessSink` (the same code path as
``POST /v1/score/batch``) and publishes ``replay`` status events on ``ctx.hub``.
"""

from __future__ import annotations

import asyncio
import logging
import math
import time
from collections import Counter
from typing import Any, Callable

import numpy as np

from fraudrt.replay.clock import MAX_IDLE_WALL_S, ReplayClock
from fraudrt.replay.oracle import Oracle, inprocess_resolver
from fraudrt.replay.sinks import BATCH, MODES, InProcessSink, Sink, SinkError
from fraudrt.replay.sources import FrameLoader, ReplaySource, load_source, processed_loader

log = logging.getLogger(__name__)

IDLE, RUNNING, PAUSED, FINISHED, STOPPED = "idle", "running", "paused", "finished", "stopped"
ACTIVE_STATES = frozenset({RUNNING, PAUSED})
PROGRESS_INTERVAL_S = 1.0
DEFAULT_SPEED = 60.0  # datasets without a configured speed (e.g. the synthetic test data)
STOP_TIMEOUT_S = 5.0
ALLOW = "ALLOW"

StatusCallback = Callable[[dict, str], None]


def idle_status() -> dict:
    """ReplayStatus before any replay ran."""
    return {
        "state": IDLE, "run_id": None, "dataset": None, "split": None, "day": None, "speed": None, "mode": None,
        "sent": 0, "total": 0, "alerts": 0, "lag_s": 0.0, "max_lag_s": 0.0, "event_time": None, "oracle": False,
        "oracle_resolved": 0, "oracle_pending": 0, "true_missed_frauds": 0, "frauds_sent": 0, "frauds_alerted": 0,
        "started_at": None, "finished_at": None, "error": None,
    }


class ReplayEngine:
    """Sends one replay slice through a sink on the replay clock; records every response."""

    def __init__(
        self,
        source: ReplaySource,
        sink: Sink,
        *,
        speed: float,
        batch_max: int = 200,
        batch_interval_ms: float = 100.0,
        oracle: Oracle | None = None,
        on_status: StatusCallback | None = None,
        run_id: str | None = None,
        drain_oracle: bool = True,
        max_idle_s: float = MAX_IDLE_WALL_S,
        progress_interval_s: float = PROGRESS_INTERVAL_S,
        yield_each_send: bool = False,
    ) -> None:
        if not len(source):
            raise ValueError("empty replay source")
        if sink.mode not in MODES:
            raise ValueError(f"sink mode must be one of {MODES}")
        self.source = source
        self.sink = sink
        self.mode = sink.mode
        self.batch_max = max(1, int(batch_max))
        self.batch_interval_s = max(0.0, float(batch_interval_ms) / 1000.0)
        self.oracle = oracle
        self.on_status = on_status
        self.run_id = run_id
        self.drain_oracle = drain_oracle
        self.progress_interval_s = progress_interval_s
        self.yield_each_send = yield_each_send
        self.clock = ReplayClock(float(source.event_time[0]), speed, max_idle_s=max_idle_s)
        self.state = IDLE
        self.error: str | None = None
        self.stop_requested = False
        self.started_at: float | None = None
        self.finished_at: float | None = None
        self._t0: float | None = None
        self._t_end: float | None = None
        self._last_progress = 0.0
        self._last_send: float | None = None
        n = len(source)
        self.total = n
        self.sent = 0  # rows [0, sent) have a result
        self.status_code = np.zeros(n, dtype=np.int16)
        self.raw_score = np.full(n, np.nan)
        self.risk = np.full(n, np.nan)
        self.service_ms = np.full(n, np.nan)
        self.client_ms = np.full(n, np.nan)
        self.decided_at = np.full(n, np.nan)
        self.cached = np.zeros(n, dtype=bool)
        self.decision: list[str | None] = [None] * n
        self.alert_id: list[str | None] = [None] * n
        self.alert_kind: list[str | None] = [None] * n
        self.details: dict[int, Any] = {}  # row -> error detail (non-200)
        self.lags: list[float] = []  # lag (wall s) of the oldest row of each send
        self.sends = 0
        self.statuses: Counter[int] = Counter()
        self.decisions: Counter[str] = Counter()
        self.alert_kinds: Counter[str] = Counter()  # alerts this replay raised, by kind
        self._counted_alerts: set[str | None] = set()
        self.alerts_total = 0
        self.n_cached = 0
        self.frauds_sent = 0
        self.frauds_alerted = 0
        self.true_missed = 0

    # ------------------------------------------------------------------------------ controls
    @property
    def active(self) -> bool:
        return self.state in ACTIVE_STATES

    def begin(self) -> None:
        """Mark the replay running (called by ``run`` unless the controller already did)."""
        if self.state == IDLE:
            self.state = RUNNING
            self.started_at = time.time()
            self._t0 = time.perf_counter()
            self._emit("state")

    def pause(self) -> None:
        if self.state == RUNNING:
            self.clock.pause()
            self.state = PAUSED
            self._emit("state")

    def resume(self) -> None:
        if self.state == PAUSED:
            self.clock.resume()
            self.state = RUNNING
            self._emit("state")

    def set_speed(self, speed: float) -> None:
        self.clock.set_speed(speed)
        self._emit("state")

    def request_stop(self) -> None:
        """Stop after the send in flight (if any); the state becomes ``stopped``."""
        self.stop_requested = True
        self.clock.stop()

    # ---------------------------------------------------------------------------------- run
    async def run(self) -> dict:
        """Replay the whole slice (or until stopped); returns the final status."""
        self.begin()
        t = self.source.event_time
        n = self.total
        i = self.sent
        try:
            while i < n and not self.stop_requested:
                if not await self.clock.wait_for(t[i]):
                    break
                if self.mode == BATCH and not self.clock.is_max and self._last_send is not None:
                    pause_left = self._last_send + self.batch_interval_s - time.monotonic()
                    if pause_left > 0 and not await self.clock.sleep_wall(pause_left):
                        break
                    if not await self.clock.wait_for(t[i]):  # a pause during the interval
                        break
                j = self._batch_end(i) if self.mode == BATCH else i + 1
                lag = self.clock.lag_s(t[i])
                results = await self.sink.send(self.source.payloads(i, j))
                self._last_send = time.monotonic()
                self._record(i, j, results, lag)
                i = j
                self.clock.release(t[j - 1])
                if self.oracle is not None:
                    await self.oracle.tick(float(t[j - 1]))
                self._maybe_progress()
                if self.yield_each_send:
                    await asyncio.sleep(0)
            if i >= n and self.oracle is not None and self.drain_oracle:
                await self.oracle.drain()
            self.state = FINISHED if i >= n else STOPPED
        except SinkError as exc:
            self.error = str(exc)
            self.state = STOPPED
            log.error("replay stopped at row %d of %d: %s", i, n, exc)
        except asyncio.CancelledError:
            self.state = STOPPED
            self.error = self.error or "cancelled"
            raise
        except Exception as exc:
            self.error = f"{type(exc).__name__}: {exc}"
            self.state = STOPPED
            log.exception("replay failed at row %d of %d", i, n)
        finally:
            self.finished_at = time.time()
            self._t_end = time.perf_counter()
            self._emit("state")
        return self.status()

    def _batch_end(self, i: int) -> int:
        """End (exclusive) of the batch starting at ``i``: every due row, at most ``batch_max``."""
        t = self.source.event_time
        limit = min(self.total, i + self.batch_max)
        j = i + 1
        while j < limit and self.clock.due_in(t[j]) <= 0:
            j += 1
        return j

    def _record(self, i: int, j: int, results: list, lag: float) -> None:
        if len(results) != j - i:
            raise SinkError(f"sink returned {len(results)} results for {j - i} transactions")
        self.sends += 1
        self.lags.append(lag)
        for res in results:
            rid = (res.body or {}).get("run_id")
            if self.run_id is not None and rid is not None and rid != self.run_id:
                raise SinkError(f"the server's current run changed from {self.run_id} to {rid}: another run was "
                                "opened during this replay")
        labels = self.source.labels
        for k, res in zip(range(i, j), results):
            self.status_code[k] = res.status
            self.statuses[res.status] += 1
            if res.client_ms is not None:
                self.client_ms[k] = res.client_ms
            body = res.body
            if res.status != 200 or body is None:
                self.details[k] = res.detail
                continue
            decision = body.get("decision")
            self.decision[k] = decision
            self.decisions[decision] += 1
            self.raw_score[k] = body.get("raw_score", np.nan)
            self.risk[k] = body.get("risk", np.nan)
            self.service_ms[k] = body.get("service_time_ms", np.nan)
            self.decided_at[k] = body.get("decided_at", np.nan)
            cached = bool(body.get("cached"))
            self.cached[k] = cached
            self.n_cached += cached
            alert = body.get("alert")
            if alert:
                self.alert_id[k] = alert.get("alert_id")
                self.alert_kind[k] = alert.get("kind")
                # a cached answer to a retry: the first attempt raised the alert but its response was lost
                if (not cached or res.attempts > 1) and alert.get("alert_id") not in self._counted_alerts:
                    self._counted_alerts.add(alert.get("alert_id"))
                    self.alerts_total += 1
                    self.alert_kinds[alert.get("kind")] += 1
                if self.oracle is not None:
                    self.oracle.observe(alert["alert_id"], alert.get("kind"), float(self.source.event_time[k]), int(labels[k]))
            if labels[k] == 1:
                self.frauds_sent += 1
                if decision == ALLOW:
                    self.true_missed += 1
                else:
                    self.frauds_alerted += 1
        self.sent = j

    # ------------------------------------------------------------------------------- status
    def current_lag_s(self) -> float:
        """Wall seconds the next unsent row is behind schedule (0 when idle, done, paused or at max)."""
        if self.state != RUNNING or self.sent >= self.total:
            return 0.0
        return self.clock.lag_s(self.source.event_time[self.sent])

    def elapsed_s(self) -> float | None:
        """Wall seconds since the start (until the end once finished)."""
        if self._t0 is None:
            return None
        return (self._t_end or time.perf_counter()) - self._t0

    def status(self) -> dict:
        """ReplayStatus (contract keys plus counters)."""
        src = self.source
        elapsed = self.elapsed_s()
        oracle = self.oracle
        return {
            "state": self.state,
            "run_id": self.run_id,
            "dataset": src.dataset,
            "split": src.split,
            "day": src.day,
            "start": src.start,
            "limit": src.limit,
            "speed": None if self.clock.is_max else self.clock.speed,
            "max_speed": self.clock.is_max,
            "mode": self.mode,
            "sent": self.sent,
            "total": self.total,
            "alerts": self.alerts_total,
            "alerts_by_kind": dict(self.alert_kinds),
            "decisions": dict(self.decisions),
            "statuses": {str(k): v for k, v in sorted(self.statuses.items())},
            "cached": self.n_cached,
            "lag_s": self.current_lag_s(),
            "max_lag_s": max(self.lags, default=0.0),
            "event_time": float(src.event_time[self.sent - 1]) if self.sent else None,
            "gaps_skipped": self.clock.gaps_skipped,
            "skipped_event_s": self.clock.skipped_event_s,
            "retries": getattr(self.sink, "retries", 0),
            "oracle": oracle is not None and oracle.enabled,
            "oracle_resolved": oracle.resolved if oracle else 0,
            "oracle_pending": oracle.pending if oracle else 0,
            "frauds_total": src.n_frauds,
            "frauds_sent": self.frauds_sent,
            "frauds_alerted": self.frauds_alerted,
            "true_missed_frauds": self.true_missed,
            "throughput_tps": (self.sent / elapsed) if elapsed else None,
            "elapsed_s": elapsed,
            "started_at": self.started_at,
            "finished_at": self.finished_at,
            "error": self.error,
        }

    def _emit(self, reason: str) -> None:
        if self.on_status is None:
            return
        self._last_progress = time.monotonic()
        try:
            self.on_status(self.status(), reason)
        except Exception:  # noqa: BLE001 - a status consumer must not stop the replay
            log.exception("replay status callback failed")

    def _maybe_progress(self) -> None:
        if self.on_status is not None and time.monotonic() - self._last_progress >= self.progress_interval_s:
            self._emit("progress")


def replay_label(dataset: str, split: str | None, day: str | None, start: int | None, limit: int | None, speed: float) -> str:
    """Human-readable run label, e.g. ``replay zenodo_v7 test 2026-01-26 rows 0+300 @3600x``."""
    parts = ["replay", dataset, split or "all"]
    if day:
        parts.append(day)
    if start or limit:
        parts.append(f"rows {start or 0}+{limit if limit is not None else 'rest'}")
    parts.append("@max" if math.isinf(speed) else f"@{speed:g}x")
    return " ".join(parts)


def run_mismatch(run: dict, source: ReplaySource) -> str | None:
    """Why ``source`` must not be replayed into the existing ``run`` (a ``runs`` row), or None if it may: the run's
    dataset drives the model <-> dataset badge, and its window is exported with every feedback row."""
    rid = run.get("run_id")
    if run.get("dataset") != source.dataset:
        return f"run {rid} is declared as {run.get('dataset') or 'no dataset'}, not {source.dataset}: open a new run"
    lo, hi, win = run.get("window_start"), run.get("window_end"), source.window
    if win is not None and ((lo is not None and win[0] < lo) or (hi is not None and win[1] >= hi)):
        return f"the slice lies outside the event-time window of run {rid}: open a new run"
    return None


def default_speed(cfg: Any, dataset: str) -> float:
    """``cfg.replay.speed_for(dataset)``, or :data:`DEFAULT_SPEED` for datasets without one."""
    try:
        return float(cfg.replay.speed_for(dataset))
    except (KeyError, ValueError):
        return DEFAULT_SPEED


class ReplayController:
    """In-process replay behind ``/v1/replay/*`` (``ctx.replay``); one replay at a time."""

    def __init__(self, ctx: Any, *, loader: FrameLoader | None = None, mode: str = BATCH) -> None:
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}, got {mode!r}")
        self.ctx = ctx
        self.mode = mode
        self._loader = loader
        self.engine: ReplayEngine | None = None
        self._task: asyncio.Task | None = None
        self._starting = False

    def status(self) -> dict:
        """ReplayStatus of the current (or last) replay."""
        return idle_status() if self.engine is None else self.engine.status()

    async def start(
        self,
        *,
        dataset: str,
        split: str = "test",
        day: str | None = None,
        speed: float | None = None,
        oracle: bool = False,
        fresh: bool = True,
        start: int | None = None,
        limit: int | None = None,
    ) -> dict:
        """Load the slice, open a run (unless ``fresh=False``) and start replaying in a background task.

        Raises ConflictError (409) while a replay runs or when ``fresh=False`` and the current run carries other
        traffic (:func:`run_mismatch`), ValueError (422) for a bad selection or speed and
        FileNotFoundError (503) when the processed data is missing."""
        from fraudrt.serving.errors import ConflictError
        from fraudrt.serving.runs import normalize_dataset

        if self._starting or (self.engine is not None and self.engine.active):
            raise ConflictError("a replay is already running")
        if speed is not None and not (math.isfinite(speed) and speed > 0):
            raise ValueError(f"speed must be a finite number > 0, got {speed}")
        self._starting = True
        try:
            ds = normalize_dataset(dataset) or dataset
            loader = self._loader or processed_loader(self.ctx.cfg)
            source = await asyncio.to_thread(load_source, loader, dataset=ds, split=split, day=day, start=start, limit=limit)
            speed_f = default_speed(self.ctx.cfg, ds) if speed is None else float(speed)
            if fresh or self.ctx.runs.current is None:
                run = self.ctx.open_run(kind="replay", dataset=ds, split=split, speed=speed_f,
                                        label=replay_label(ds, split, day, start, limit, speed_f), day=day)
            else:
                run = self.ctx.runs.current
                mismatch = run_mismatch(run.to_row(), source)
                if mismatch:
                    raise ConflictError(mismatch)
            rcfg = self.ctx.cfg.replay
            oracle_obj = Oracle(inprocess_resolver(self.ctx), rcfg.oracle_delay_event_s) if oracle else None
            sink = InProcessSink(self.ctx, mode=self.mode, should_stop=lambda: engine.stop_requested)
            engine = ReplayEngine(
                source,
                sink,
                speed=speed_f,
                batch_max=rcfg.batch_max,
                batch_interval_ms=rcfg.batch_interval_ms,
                oracle=oracle_obj,
                on_status=self._publish,
                run_id=run.run_id,
                yield_each_send=True,
            )
            self.engine = engine
            engine.begin()
            self._task = asyncio.create_task(engine.run(), name="fraudrt-replay")
            self._task.add_done_callback(_log_task_error)
        finally:
            self._starting = False
        return self.status()

    def pause(self) -> dict:
        """Pause the replay clock (no-op unless running)."""
        if self.engine is not None:
            self.engine.pause()
        return self.status()

    def resume(self) -> dict:
        """Resume a paused replay (no-op unless paused)."""
        if self.engine is not None:
            self.engine.resume()
        return self.status()

    def set_speed(self, speed: float) -> dict:
        """Change the speed factor of the running/paused replay (finite, > 0)."""
        if not (math.isfinite(speed) and speed > 0):
            raise ValueError(f"speed must be a finite number > 0, got {speed}")
        if self.engine is not None and self.engine.active:
            self.engine.set_speed(float(speed))
        return self.status()

    async def stop(self) -> dict:
        """Stop the replay and wait for its task (the send in flight completes)."""
        engine, task = self.engine, self._task
        if engine is not None and engine.active:
            engine.request_stop()
        if task is not None and not task.done():
            try:
                await asyncio.wait_for(asyncio.shield(task), timeout=STOP_TIMEOUT_S)
            except TimeoutError:
                log.error("replay task did not stop within %.1f s; cancelling it", STOP_TIMEOUT_S)
                task.cancel()
        return self.status()

    def _publish(self, status: dict, reason: str) -> None:
        self.ctx.hub.publish("replay", status)


def _log_task_error(task: asyncio.Task) -> None:
    if not task.cancelled() and task.exception() is not None:
        log.error("replay task failed", exc_info=task.exception())
