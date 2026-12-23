"""Replay: event-time clock, engine, sinks (in-process / HTTP) and the oracle analyst.

* :mod:`~fraudrt.replay.sources`: processed-parquet slices (split, UTC day, start/limit); labels stay here.
* :mod:`~fraudrt.replay.clock`: event time x speed, pause/resume, speed change, gap skipping, max speed, lag.
* :mod:`~fraudrt.replay.sinks`: ``InProcessSink`` (dashboard button) and ``HttpSink`` (CLI; single/batch, retries).
* :mod:`~fraudrt.replay.oracle`: the simulated analyst resolving alerts from labels after an event-time delay.
* :mod:`~fraudrt.replay.engine`: ``ReplayEngine`` and the app's ``ReplayController`` (``/v1/replay/*``).
* :mod:`~fraudrt.replay.remote`: HTTP replays, run control and the SSE listener.
* :mod:`~fraudrt.replay.record`, :mod:`~fraudrt.replay.report`, :mod:`~fraudrt.replay.loadtest`: ``record-run``,
  ``report-run`` (offline parity) and ``loadtest``.
"""
