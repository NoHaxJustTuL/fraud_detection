"""Live monitoring: latency, throughput, alert rate, score/feature PSI and banners, per run.

* **Window.** Ring buffers of the last ``window_n`` scored transactions: calibrated scores, the top-8 drift
  features, and per-row alert (MODEL/OOD, never AUDIT) and OOD flags. ``observe`` only appends (O(n) numpy slice
  writes, no allocation beyond the incoming rows); every statistic is computed in ``check`` / ``stats``.
* **Score PSI** of the window against the active model's val reference (``model_meta["drift_reference"]
  ["score"]``, :func:`fraudrt.modeling.drift.psi`): ``ALARM`` at >= ``psi_alarm`` once n >= ``min_n_alarm``;
  ``WARN`` at >= ``psi_warn`` only on a full window; ``INSUFFICIENT`` below ``min_n_alarm``; else ``OK``.
  Top-8 feature PSI (training reference) is informational only: raw-feature PSI on ULB exceeds 0.25 in every
  window because of the time of day.
* **Alert-rate test.** MODEL+OOD alerts in the window against Poisson(``expected_alerts_per_1000 * n / 1000``);
  upper-tail p < ``poisson_p`` (n >= ``min_n_alarm``) raises ``ALERT_RATE``.
* **OOD rate** in the window above 1% (n >= ``min_n_alarm``) raises ``OOD_RATE``. (The app owns the
  ``WRITER`` and ``MODEL_MISMATCH`` banners.)
* **Latency.** Three tracks: ``single`` (``service_time_ms`` of single requests), ``batch_amortized`` (batch
  time / n, weighted by n transactions) and ``http`` (server HTTP time of ``POST /v1/score`` from the
  middleware; ``POST /v1/score/batch`` goes to ``http_batch``). Each keeps n, max and a histogram on fixed
  log-spaced bins (:data:`LATENCY_EDGES_MS`, values clamped into the end bins) since the last reset, and
  p50/p95/p99 over its last ``latency_samples`` samples (``n_percentiles`` = the part of ``n`` they cover).
* **Reset.** KPIs are per run, drift is per (run, model). A run start clears everything: windows, counters,
  throughput, latency and the PSI history. A model activation swaps the reference and the expected alert rate
  and clears the drift windows (score/feature/alert/OOD rings), but keeps the run's counters, throughput,
  latency and the PSI history (so the sparkline shows the jump). Either reset retires the monitor's active
  banners: each is published once more with ``active: false`` (the window it described is gone); the next
  ``check()`` raises them again if the new window warrants it.
* **run(stop)** publishes ``stats`` every second and, every ``snapshot_s``, runs ``check()``, publishes
  ``drift`` and each changed ``banner``, and writes a ``monitor_snapshots`` row.
"""

from __future__ import annotations

import asyncio
import json
import logging
import math
import time
from bisect import bisect_right
from collections import deque
from typing import Any, Callable

import numpy as np
from scipy import stats as sps

from fraudrt.config import MonitorConfig
from fraudrt.features import FEATURE_ORDER
from fraudrt.modeling.artifact import clean_json
from fraudrt.modeling.drift import psi

logger = logging.getLogger(__name__)

OK, WARN, ALARM, INSUFFICIENT = "OK", "WARN", "ALARM", "INSUFFICIENT"
DRIFT_ALARM, DRIFT_WARN, ALERT_RATE, OOD_RATE = "DRIFT_ALARM", "DRIFT_WARN", "ALERT_RATE", "OOD_RATE"
BANNER_LEVELS = {DRIFT_ALARM: "alarm", DRIFT_WARN: "warn", ALERT_RATE: "alarm", OOD_RATE: "warn"}
OOD_RATE_MAX = 0.01
N_TOP_FEATURES = 8
HISTORY_LEN = 60
LATENCY_EDGES_MS: tuple[float, ...] = tuple(float(x) for x in 10.0 ** np.linspace(-2.0, 4.0, 25))  # 10 us .. 10 s
THROUGHPUT_WINDOW_S = 10
EVENT_SPAN_MIN_S = 600.0  # alerts per event-hour needs >= 10 event-minutes of traffic
HTTP_TRACKS = {"/v1/score": "http", "/v1/score/batch": "http_batch"}


class LatencyTrack:
    """n, max and a fixed log-binned histogram since reset, plus a ring of recent (value, weight) samples for
    weighted inverted-CDF percentiles."""

    def __init__(self, samples: int, edges: tuple[float, ...] = LATENCY_EDGES_MS) -> None:
        self._edges = edges
        self._values = np.zeros(samples, dtype=np.float64)
        self._weights = np.zeros(samples, dtype=np.int64)
        self._pos = 0
        self._len = 0
        self.counts = [0] * (len(edges) - 1)
        self.n = 0
        self.max: float | None = None

    def add(self, ms: float, weight: int = 1) -> None:
        if not math.isfinite(ms) or weight <= 0:
            return
        size = len(self._values)
        self._values[self._pos] = ms
        self._weights[self._pos] = weight
        self._pos = (self._pos + 1) % size
        self._len = min(self._len + 1, size)
        b = min(max(bisect_right(self._edges, ms) - 1, 0), len(self.counts) - 1)
        self.counts[b] += weight
        self.n += weight
        if self.max is None or ms > self.max:
            self.max = ms

    def summary(self) -> dict:
        p50 = p95 = p99 = None
        covered = int(self._weights[: self._len].sum())
        if self._len:
            v, w = self._values[: self._len], self._weights[: self._len]
            order = np.argsort(v, kind="stable")
            cw = np.cumsum(w[order])
            idx = np.searchsorted(cw, np.array([0.50, 0.95, 0.99]) * cw[-1], side="left")
            p50, p95, p99 = (float(x) for x in v[order][np.minimum(idx, self._len - 1)])
        return {"n": self.n, "n_percentiles": covered, "p50": p50, "p95": p95, "p99": p99, "max": self.max,
                "hist": {"edges": list(self._edges), "counts": list(self.counts)}}


class Monitor:
    """Per-run monitor fed by the scoring pipeline (see the module docstring). Event-loop only, no locks."""

    def __init__(
        self,
        cfg: MonitorConfig,
        hub: Any,
        writer: Any = None,
        clock: Callable[[], float] = time.time,
        *,
        stats_interval_s: float = 1.0,
    ) -> None:
        self.cfg = cfg
        self.hub = hub
        self.writer = writer
        self._clock = clock
        self._stats_interval = float(stats_interval_s)
        self._window = max(1, int(cfg.window_n))
        self._banners: dict[str, dict] = {}
        self._history: deque[dict] = deque(maxlen=HISTORY_LEN)
        self._extra_stats: Callable[[], dict] | None = None
        self._configure(run_id=None, model_meta={})

    # -------------------------------------------------------------------------------- reset
    def reset(self, *, run_id: str, model_meta: dict, reason: str) -> None:
        """Take the drift reference and expected alert rate from ``model_meta`` and clear the drift windows.
        ``reason`` ``"run_start"`` also clears the run's counters, latency and PSI history; ``"model_activate"``
        keeps them (same run). Active banners are retired either way (published with ``active: false``)."""
        self._retire_banners()
        if reason == "model_activate" and run_id == self.run_id:
            self._set_reference(model_meta)
            self._clear_window()
            return
        self._history.clear()
        self._configure(run_id=run_id, model_meta=model_meta)

    def _retire_banners(self) -> None:
        at = self._clock()
        for code, banner in self._banners.items():
            if banner["active"]:
                off = {"code": code, "level": banner["level"], "message": f"{code} cleared: monitor reset",
                       "active": False, "at": at}
                self._banners[code] = off
                if self.hub is not None:
                    self.hub.publish("banner", dict(off))

    def _configure(self, *, run_id: str | None, model_meta: dict) -> None:
        self.run_id = run_id
        self._set_reference(model_meta)
        self._clear_window()
        self.n_scored = 0
        self.alerts_total = 0
        self.audits_total = 0
        self.ood_total = 0
        self._event_first: float | None = None
        self._event_last: float | None = None
        self._t_first: float | None = None
        self._buckets: deque[list[int]] = deque()  # [epoch second, tx count]
        samples = max(1, int(self.cfg.latency_samples))
        self._latency = {k: LatencyTrack(samples) for k in ("single", "batch_amortized", "http", "http_batch")}

    def _set_reference(self, model_meta: dict) -> None:
        """The active model's score/feature references and expected alert rate."""
        ref = model_meta.get("drift_reference") or {}
        score = ref.get("score") or {}
        self.model_id = model_meta.get("model_id")
        self._score_edges = np.asarray(score["edges"], dtype=np.float64) if "edges" in score else None
        self._score_ref = np.asarray(score["ref_fracs"], dtype=np.float64) if "ref_fracs" in score else None
        feats = ref.get("features") or {}
        names = [f for f in (ref.get("top_features") or [])[:N_TOP_FEATURES] if f in feats and f in FEATURE_ORDER]
        self._feat_names = names
        self._feat_idx = [FEATURE_ORDER.index(f) for f in names]
        self._feat_ref = [(np.asarray(feats[f]["edges"], dtype=np.float64),
                           np.asarray(feats[f]["ref_fracs"], dtype=np.float64)) for f in names]
        policy = model_meta.get("policy") or {}
        exp = policy.get("expected_alerts_per_1000")
        self._expected_per_1000 = None if exp is None else float(exp)

    def _clear_window(self) -> None:
        """Empty the drift rings (scores, top-8 features, alert and OOD flags) of the last ``window_n`` tx."""
        w = self._window
        self._scores = np.zeros(w, dtype=np.float64)
        self._feats = np.zeros((w, len(self._feat_names)), dtype=np.float64)
        self._alert = np.zeros(w, dtype=np.int8)
        self._ood = np.zeros(w, dtype=np.int8)
        self._pos = 0
        self._count = 0
        self._version = 0  # bumped by observe(); lets drift_state() reuse the last check()
        self._last_drift: dict | None = None
        self._last_drift_version = -1

    def set_extra_stats(self, fn: Callable[[], dict] | None) -> None:
        """``fn()`` -> extra keys merged into ``stats()`` (e.g. ``{"open_alerts": n}`` from the AlertManager)."""
        self._extra_stats = fn

    # ------------------------------------------------------------------------------ observe
    def observe(
        self,
        *,
        p: np.ndarray,
        X: np.ndarray,
        n_alerts: int,
        n_ood: int,
        service_ms_total: float,
        batch: bool,
        n_audits: int = 0,
        event_time: Any = None,
        alert_mask: np.ndarray | None = None,
        ood_mask: np.ndarray | None = None,
    ) -> None:
        """Record one scored request/batch (hot path: appends only).

        ``p``: (n,) calibrated scores; ``X``: (n, 29) features in FEATURE_ORDER; ``n_alerts``: MODEL/OOD alerts
        (not AUDIT); ``n_ood``: OOD-flagged rows; ``service_ms_total``: handler time of the request, or
        the n rows' share of the batch's. Optional: ``n_audits`` (AUDIT alerts), ``event_time`` (scalar or (n,) array, for alerts per event-hour),
        ``alert_mask`` / ``ood_mask`` ((n,) bools, exact per-row flags; otherwise the counts are attributed to the
        first rows of the batch, which only matters when a batch straddles the window edge)."""
        p = np.asarray(p, dtype=np.float64).reshape(-1)
        n = p.shape[0]
        if n == 0:
            return
        now = self._clock()
        self._version += 1
        self.n_scored += n
        self.alerts_total += int(n_alerts)
        self.audits_total += int(n_audits)
        self.ood_total += int(n_ood)

        # window ring buffers
        if alert_mask is not None:
            alert = np.asarray(alert_mask, dtype=np.int8).reshape(-1)
        else:
            alert = np.zeros(n, dtype=np.int8)
            alert[: int(n_alerts)] = 1
        if ood_mask is not None:
            ood = np.asarray(ood_mask, dtype=np.int8).reshape(-1)
        else:
            ood = np.zeros(n, dtype=np.int8)
            ood[: int(n_ood)] = 1
        feats = None
        if self._feat_idx:
            Xa = np.asarray(X, dtype=np.float64)
            feats = (Xa.reshape(1, -1) if Xa.ndim == 1 else Xa)[:, self._feat_idx]
        self._append(p, feats, alert, ood)

        # latency
        if batch:
            self._latency["batch_amortized"].add(float(service_ms_total) / n, n)
        else:
            self._latency["single"].add(float(service_ms_total), 1)

        # throughput (per-second buckets) and event-time span
        if self._t_first is None:
            self._t_first = now
        sec = int(now)
        if self._buckets and self._buckets[-1][0] == sec:
            self._buckets[-1][1] += n
        else:
            self._buckets.append([sec, n])
            while self._buckets[0][0] <= sec - THROUGHPUT_WINDOW_S:
                self._buckets.popleft()
        if event_time is not None:
            if np.ndim(event_time):
                et = np.asarray(event_time, dtype=np.float64)
                lo, hi = float(et.min()), float(et.max())
            else:
                lo = hi = float(event_time)
            self._event_first = lo if self._event_first is None else min(self._event_first, lo)
            self._event_last = hi if self._event_last is None else max(self._event_last, hi)

    def _append(self, p: np.ndarray, feats: np.ndarray | None, alert: np.ndarray, ood: np.ndarray) -> None:
        w = self._window
        n = p.shape[0]
        if n >= w:  # keep the newest w rows
            sl = slice(n - w, n)
            self._scores[:] = p[sl]
            if feats is not None:
                self._feats[:] = feats[sl]
            self._alert[:] = alert[sl]
            self._ood[:] = ood[sl]
            self._pos, self._count = 0, w
            return
        a = self._pos
        k = min(n, w - a)  # rows before wrapping
        self._scores[a : a + k] = p[:k]
        self._alert[a : a + k] = alert[:k]
        self._ood[a : a + k] = ood[:k]
        if feats is not None:
            self._feats[a : a + k] = feats[:k]
        if k < n:
            r = n - k
            self._scores[:r] = p[k:]
            self._alert[:r] = alert[k:]
            self._ood[:r] = ood[k:]
            if feats is not None:
                self._feats[:r] = feats[k:]
        self._pos = (a + n) % w
        self._count = min(self._count + n, w)

    def observe_http(self, path: str, ms: float) -> None:
        """Server HTTP time from the ASGI middleware; only the scoring endpoints are tracked."""
        track = HTTP_TRACKS.get(path.rstrip("/"))
        if track is not None:
            self._latency[track].add(float(ms), 1)

    # -------------------------------------------------------------------------------- stats
    def stats(self) -> dict:
        """Run counters, throughput, window OOD rate and latency summaries (published at 1 Hz)."""
        now = self._clock()
        sec = int(now)
        recent = sum(c for s, c in self._buckets if s > sec - THROUGHPUT_WINDOW_S)
        tps = 0.0
        if self._t_first is not None and recent:
            span = min(float(THROUGHPUT_WINDOW_S), max(1.0, now - self._t_first))
            tps = recent / span
        n = self._count
        span_ev = None if self._event_first is None else self._event_last - self._event_first
        out = {
            "run_id": self.run_id,
            "model_id": self.model_id,
            "at": now,
            "n_scored": self.n_scored,
            "window_n": n,
            "throughput_tps": tps,
            "alerts_total": self.alerts_total,
            "alerts_per_1000": (1000.0 * self.alerts_total / self.n_scored) if self.n_scored else None,
            "audits": self.audits_total,
            "ood_total": self.ood_total,
            "ood_rate": float(self._ood[:n].sum()) / n if n else None,
            "alerts_per_event_hour": (3600.0 * self.alerts_total / span_ev)
            if span_ev is not None and span_ev >= EVENT_SPAN_MIN_S else None,
            "event_time_last": self._event_last,
            "latency": {k: t.summary() for k, t in self._latency.items()},
        }
        if self._extra_stats is not None:
            try:
                out.update(self._extra_stats())
            except Exception:  # noqa: BLE001 - stats must keep flowing
                logger.exception("extra stats provider failed")
        return out

    # -------------------------------------------------------------------------------- drift
    def _compute_drift(self) -> dict:
        cfg = self.cfg
        n = self._count
        scores = self._scores[:n]
        score_psi = None
        if n and self._score_edges is not None and self._score_ref is not None:
            score_psi = psi(self._score_ref, scores, self._score_edges)
        if score_psi is None or n < cfg.min_n_alarm:
            state = INSUFFICIENT
        elif score_psi >= cfg.psi_alarm:
            state = ALARM
        elif n >= self._window and score_psi >= cfg.psi_warn:
            state = WARN
        else:
            state = OK
        feature_psi = {}
        if n:
            for j, (name, (edges, ref)) in enumerate(zip(self._feat_names, self._feat_ref)):
                feature_psi[name] = psi(ref, self._feats[:n, j], edges)
        observed = int(self._alert[:n].sum())
        expected = p_value = None
        ar_state = INSUFFICIENT
        if self._expected_per_1000 is not None and n:
            expected = self._expected_per_1000 * n / 1000.0
            if observed == 0:
                p_value = 1.0
            elif expected <= 0.0:
                p_value = 0.0  # a model expected never to alert, alerting
            else:
                p_value = float(sps.poisson.sf(observed - 1, expected))  # P(X >= observed)
            if n >= cfg.min_n_alarm:
                ar_state = ALARM if p_value < cfg.poisson_p else OK
        ood_rate = float(self._ood[:n].sum()) / n if n else None
        return {
            "run_id": self.run_id,
            "model_id": self.model_id,
            "at": self._clock(),
            "n": n,
            "window_n": self._window,
            "score_psi": score_psi,
            "psi_state": state,
            "thresholds": {"psi_warn": cfg.psi_warn, "psi_alarm": cfg.psi_alarm, "min_n_alarm": cfg.min_n_alarm,
                           "poisson_p": cfg.poisson_p, "ood_rate": OOD_RATE_MAX},
            "feature_psi": feature_psi,
            "alert_rate": {"observed": observed, "expected": expected, "p_value": p_value, "state": ar_state},
            "ood_rate": ood_rate,
        }

    def drift_state(self) -> dict:
        """Current drift summary (recomputed if anything was observed since the last ``check``)."""
        if self._last_drift is None or self._last_drift_version != self._version:
            self._last_drift = self._compute_drift()
            self._last_drift_version = self._version
        return {**self._last_drift, "history": list(self._history)}

    def check(self) -> list[dict]:
        """Recompute drift, append to the PSI history and return the banner transitions (BannerDicts whose
        ``active`` flag changed) since the previous check."""
        d = self._compute_drift()
        self._last_drift, self._last_drift_version = d, self._version
        if d["score_psi"] is not None:
            self._history.append({"at": d["at"], "score_psi": d["score_psi"]})
        return self._update_banners(self._banner_conditions(d), d["at"])

    def _banner_conditions(self, d: dict) -> dict[str, str | None]:
        """code -> message when the condition holds, None when it does not."""
        cfg = self.cfg
        n, s = d["n"], d["score_psi"]
        conds: dict[str, str | None] = dict.fromkeys(BANNER_LEVELS)
        if d["psi_state"] == ALARM:
            conds[DRIFT_ALARM] = (f"Score PSI {s:.3f} >= {cfg.psi_alarm:g} over the last {n} transactions: "
                                  f"model {self.model_id} sees a different score distribution than on validation")
        elif d["psi_state"] == WARN:
            conds[DRIFT_WARN] = f"Score PSI {s:.3f} >= {cfg.psi_warn:g} over the last {n} transactions"
        ar = d["alert_rate"]
        if ar["state"] == ALARM:
            conds[ALERT_RATE] = (f"{ar['observed']} alerts in the last {n} transactions vs {ar['expected']:.1f} "
                                 f"expected (Poisson p = {ar['p_value']:.1e})")
        if n >= cfg.min_n_alarm and d["ood_rate"] is not None and d["ood_rate"] > OOD_RATE_MAX:
            conds[OOD_RATE] = f"{100 * d['ood_rate']:.1f}% of the last {n} transactions are out of distribution"
        return conds

    def _update_banners(self, conds: dict[str, str | None], at: float) -> list[dict]:
        out = []
        for code, msg in conds.items():
            active = msg is not None
            prev = self._banners.get(code)
            if prev is not None and prev["active"] == active:
                if active:
                    prev["message"] = msg  # keep the latest numbers without a transition
                continue
            if prev is None and not active:
                continue
            banner = {"code": code, "level": BANNER_LEVELS[code], "message": msg or f"{code} cleared",
                      "active": active, "at": at}
            self._banners[code] = banner
            out.append(dict(banner))
        return out

    def active_banners(self) -> list[dict]:
        """Currently active BannerDicts (for the SSE snapshot)."""
        return [dict(b) for b in self._banners.values() if b["active"]]

    # ---------------------------------------------------------------------------------- loop
    def drift_tick(self) -> list[dict]:
        """One snapshot tick: ``check()``, publish ``drift`` and each changed ``banner``, write a
        ``monitor_snapshots`` row (``stats`` column = JSON ``{"stats": ..., "drift": ...}``). Returns the
        transitions."""
        transitions = self.check()
        drift = self.drift_state()
        if self.hub is not None:
            self.hub.publish("drift", drift)
            for b in transitions:
                self.hub.publish("banner", b)
        if self.writer is not None and self.run_id is not None:
            drift_row = {k: v for k, v in drift.items() if k != "history"}
            row = {
                "run_id": self.run_id,
                "at": drift["at"],
                "model_id": self.model_id,
                "n": drift["n"],
                "score_psi": drift["score_psi"],
                "psi_state": drift["psi_state"],
                "alert_rate_p": drift["alert_rate"]["p_value"],
                "ood_rate": drift["ood_rate"],
                "stats": json.dumps(clean_json({"stats": self.stats(), "drift": drift_row}), allow_nan=False,
                                    separators=(",", ":")),
            }
            try:
                self.writer.submit("monitor_snapshots", row)
            except Exception as e:  # noqa: BLE001 - WriterUnavailable: the app's WRITER banner reports it
                logger.warning("monitor snapshot not written: %s", e)
        return transitions

    async def run(self, stop: asyncio.Event) -> None:
        """Until ``stop`` is set: publish ``stats`` every ``stats_interval_s`` (1 s) and run ``drift_tick``
        every ``cfg.snapshot_s``. Errors in a tick are logged, never fatal."""
        loop = asyncio.get_running_loop()
        snap_s = max(0.001, float(self.cfg.snapshot_s))
        next_stats = loop.time() + self._stats_interval
        next_snap = loop.time() + snap_s
        while not stop.is_set():
            delay = max(0.0, min(next_stats, next_snap) - loop.time())
            try:
                await asyncio.wait_for(stop.wait(), timeout=delay)
                break
            except TimeoutError:
                pass
            now = loop.time()
            try:
                if now >= next_stats:
                    next_stats = now + self._stats_interval
                    if self.hub is not None:
                        self.hub.publish("stats", self.stats())
                if now >= next_snap:
                    next_snap = now + snap_s
                    self.drift_tick()
            except Exception:  # noqa: BLE001 - the monitor must outlive a bad tick
                logger.exception("monitor tick failed")
