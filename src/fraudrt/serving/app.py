"""FastAPI app: one process, one uvicorn worker; the event loop owns all mutable state (no locks).

``create_app(cfg, ...)`` builds a fresh app (tests build one per test). Components not injected are created
lazily: :class:`~fraudrt.serving.writer.DbWriter`, :class:`~fraudrt.serving.hub.Hub`,
:class:`~fraudrt.serving.monitor.Monitor` and the in-process replay controller
(``fraudrt.replay.engine.ReplayController``). A :class:`ServiceContext` on ``app.state.ctx`` holds them and
does the cross-cutting work (opening runs, hot-swapping models, banners, the SSE snapshot).

FastAPI's default validation handler returns 500 when the body holds NaN (the error echoes the input), so
the custom handler, which uses :func:`~fraudrt.serving.errors.sanitize`, is registered here, inside
``create_app``.

Endpoints (v1): ``POST /v1/score``, ``POST /v1/score/batch``, ``POST /v1/runs``, ``GET /v1/runs/current``,
``GET /v1/stream``, ``GET /v1/alerts``, ``GET /v1/alerts/{id}``, ``POST /v1/alerts/{id}/ack``,
``POST /v1/alerts/{id}/resolve``, ``GET /v1/feedback/export``, ``GET /v1/feedback/summary``,
``GET /v1/models``, ``POST /v1/models/{id}/activate``, ``POST /v1/replay/{start,pause,resume,stop,speed}``,
``GET /v1/replay/status``, ``GET /v1/stats``, ``/healthz``, ``/readyz`` and the static UI at ``/dashboard/``.
"""

from __future__ import annotations

import asyncio
import atexit
import json
import logging
import secrets
import time
from collections import Counter
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Annotated, Any, AsyncIterator, Literal

from fastapi import FastAPI, Header, HTTPException, Path as PathParam, Query, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, RedirectResponse, Response
from fastapi.sse import EventSourceResponse, ServerSentEvent
from fastapi.staticfiles import StaticFiles

from fraudrt import __version__
from fraudrt.config import Config
from fraudrt.serving.alerts import (
    CONFIRMED_FRAUD,
    FEEDBACK_COLUMNS,
    FEEDBACK_RULES,
    KINDS,
    PRECISION_KPI,
    QUEUES,
    SOURCE_ALERT_REVIEW,
    STATES,
    TERMINAL_STATES,
    AlertManager,
    feedback_csv,
)
from fraudrt.serving.audit_sampler import ht_estimate
from fraudrt.serving.errors import ApiError, sanitize, submit_quietly
from fraudrt.serving.idempotency import IdempotencyStore
from fraudrt.serving.registry import LoadedModel, ModelNotFound, ModelRegistry
from fraudrt.serving.runs import Run, RunManager
from fraudrt.serving.schemas import BATCH_MAX, AckIn, BatchIn, ReplayStartIn, ResolveIn, RunIn, SpeedIn, TransactionIn
from fraudrt.serving.scoring import ScoringService, item_transaction_id

log = logging.getLogger(__name__)

STATIC_DIR = Path(__file__).resolve().parents[1] / "web" / "static"
STREAM_PATH = "/v1/stream"
REPLAY_ACTIVE_STATES = frozenset({"running", "paused"})
AUTO = "auto"
SHUTDOWN_TASK_TIMEOUT_S = 5.0
RUN_ID_PATTERN = r"^[A-Za-z0-9_.:-]{1,128}$"  # goes into the CSV export's Content-Disposition header
MODEL_ID_PATTERN = r"^[A-Za-z0-9_][A-Za-z0-9_.-]{0,127}$"
# FastAPI's native OpenTelemetry "logs" hook records validation failures with their raw input values, and with
# opentelemetry-api 1.46 its "is a provider configured?" probe misreads the default proxy logger provider, so it
# wraps every request (~10 us each). Off: inputs are never echoed (see errors.sanitize). Tracing and metrics stay
# on only if an OpenTelemetry SDK is configured.
TELEMETRY = {"logs": False}


def new_boot_id() -> str:
    """Random id of this server process (SSE event ids are ``f"{boot_id}:{seq}"``)."""
    return secrets.token_hex(4)


@dataclass(eq=False)
class ServiceContext:
    """The app's components plus the operations that touch several of them."""

    cfg: Config
    registry: ModelRegistry
    runs: RunManager
    idempotency: IdempotencyStore
    alerts: AlertManager
    scoring: ScoringService
    writer: Any
    hub: Any
    monitor: Any
    boot_id: str
    replay: Any = None
    banners: dict[str, dict] = field(default_factory=dict)
    loop: asyncio.AbstractEventLoop | None = None  # set in lifespan; lets other threads close SSE streams

    @property
    def sampler(self) -> Any:
        """The active model's audit sampler (rates come from its metadata)."""
        model = self.registry.active
        return model.sampler if model is not None else None

    # --------------------------------------------------------------------------------- runs
    def replay_active(self) -> bool:
        """True while the replay controller is running or paused."""
        return self.replay is not None and self.replay.status().get("state") in REPLAY_ACTIVE_STATES

    def open_run(
        self,
        *,
        kind: str,
        dataset: str | None = None,
        split: str | None = None,
        speed: float | None = None,
        label: str | None = None,
        day: str | None = None,
    ) -> Run:
        """Open a run: persist it, reset the idempotency scope and the monitor, publish ``reset``."""
        model = self.registry.active
        run, prev = self.runs.open(
            kind=kind,
            dataset=dataset,
            split=split,
            speed=speed,
            label=label,
            model_id=model.model_id if model else None,
            day=day,
        )
        if prev is not None:
            submit_quietly(self.writer, "runs", {"run_id": prev.run_id, "closed_at": prev.closed_at}, op="update")
        submit_quietly(self.writer, "runs", run.to_row())
        self.idempotency.reset(run.run_id)
        # KPIs are per run even without a model (no reference: drift reads INSUFFICIENT until one is activated)
        self.monitor.reset(run_id=run.run_id, model_meta=model.metadata if model else {}, reason="run_start")
        self.hub.publish("reset", {"reason": "run_start", "run": run.to_dict()})
        self._check_model_mismatch()
        log.info("opened run %s (%s, dataset=%s, split=%s)", run.run_id, kind, run.dataset, split)
        return run

    def close_run(self) -> None:
        """Close the current run and persist its closing time (shutdown)."""
        prev = self.runs.close_current()
        if prev is not None:
            submit_quietly(self.writer, "runs", {"run_id": prev.run_id, "closed_at": prev.closed_at}, op="update")

    # ------------------------------------------------------------------------------- models
    def activate_model(self, ref: str | Path) -> dict:
        """Hot-swap the active model (selftest first); resets the monitor's windows and reference."""
        model, prev = self.registry.activate(ref)
        if prev is model:
            return {"changed": False, "model_id": model.model_id, "dataset": model.dataset,
                    "prev_model_id": model.model_id, "activated_at": None, "model": model.summary()}
        at = time.time()
        event = {
            "model_id": model.model_id,
            "dataset": model.dataset,
            "prev_model_id": prev.model_id if prev else None,
            "activated_at": at,
        }
        self.record_model_event("activate", model, prev, at)
        self.hub.publish("model", event)
        run = self.runs.current
        if run is not None:
            self.monitor.reset(run_id=run.run_id, model_meta=model.metadata, reason="model_activate")
            self.hub.publish("reset", {"reason": "model_activate", "run": run.to_dict()})
        self._check_model_mismatch()
        log.info("activated model %s (previous %s)", model.model_id, event["prev_model_id"])
        return {**event, "changed": True, "model": model.summary()}

    def record_model_event(self, event: str, model: LoadedModel, prev: LoadedModel | None, at: float) -> None:
        """A ``model_events`` row (``load`` at startup, ``activate`` on a hot swap)."""
        run = self.runs.current
        detail = {"dataset": model.dataset, "path": str(model.path), "num_trees": int(model.booster.num_trees()),
                  "run_id": run.run_id if run else None}
        submit_quietly(
            self.writer,
            "model_events",
            {"at": at, "event": event, "model_id": model.model_id,
             "prev_model_id": prev.model_id if prev else None, "detail": json.dumps(detail)},
        )

    # ------------------------------------------------------------------------------ banners
    def set_banner(self, code: str, *, active: bool, level: str = "warn", message: str = "") -> None:
        """Publish a ``banner`` event when a banner turns on, changes, or turns off."""
        prev = self.banners.get(code)
        if not active and (prev is None or not prev["active"]):
            return
        if prev is not None and prev["active"] == active and prev["message"] == message:
            return
        banner = {"code": code, "level": level, "message": message, "active": active, "at": time.time()}
        self.banners[code] = banner
        self.hub.publish("banner", banner)

    def active_banners(self) -> list[dict]:
        """Active app banners (MODEL_MISMATCH, WRITER) plus the monitor's, if it exposes ``active_banners()``."""
        own = [b for b in self.banners.values() if b["active"]]
        monitor_banners = getattr(self.monitor, "active_banners", None)
        return own + (list(monitor_banners()) if callable(monitor_banners) else [])

    def refresh_writer_banner(self) -> bool:
        """Raise or clear the WRITER banner; returns ``writer.accepting``."""
        ok = bool(self.writer.accepting)
        self.set_banner("WRITER", active=not ok, level="alarm",
                        message="database writer not accepting: scoring fails closed (503)")
        return ok

    def _check_model_mismatch(self) -> None:
        model, run = self.registry.active, self.runs.current
        if model is not None and run is not None and run.dataset is not None and run.dataset != model.dataset:
            self.set_banner(
                "MODEL_MISMATCH",
                active=True,
                level="warn",
                message=(f"model {model.model_id} was trained on {model.dataset} but run {run.run_id} carries "
                         f"{run.dataset} traffic: its calibration and thresholds do not transfer"),
            )
        else:
            self.set_banner("MODEL_MISMATCH", active=False, level="info", message="model and run dataset agree")

    # ----------------------------------------------------------------------------- read side
    def snapshot(self) -> dict:
        """The SSE ``snapshot`` payload (registered as the hub's snapshot provider)."""
        run, model = self.runs.current, self.registry.active
        return {
            "boot_id": self.boot_id,
            "run": run.to_dict() if run else None,
            "model": model.summary() if model else None,
            "alerts": self.alerts.snapshot(run.run_id if run else None),
            "stats": self.monitor.stats(),
            "drift": self.monitor.drift_state(),
            "banners": self.active_banners(),
            "replay": self.replay.status() if self.replay is not None else None,
            "server_time": time.time(),
        }

    def feedback_summary(self, run_id: str | None) -> dict:
        """Counts by source/actor, analyst-confirmed precision and the HT audit estimate for one run.

        A pending audit would enter the HT sum as "no fraud" and bias it low, so the point estimates (overall and per
        stratum) and their spread are null until every audit is resolved (``estimate.complete``). The
        Clopper-Pearson bound uses the resolved audits only and stays."""
        rows = self.alerts.feedback(run_id)
        review = [r for r in rows if r["label_source"] == SOURCE_ALERT_REVIEW]
        confirmed = sum(r["label"] for r in review)
        audits = self.alerts.audit_alerts(run_id)
        resolved = [a for a in audits if a.state in TERMINAL_STATES]
        pis = [a.audit_pi if a.audit_pi is not None else 1.0 / a.audit_weight for a in resolved]
        labels = [1 if a.state == CONFIRMED_FRAUD else 0 for a in resolved]
        population = self.scoring.allow_population(run_id) if run_id else {}
        complete = len(resolved) == len(audits)
        estimate = {**ht_estimate(labels, pis, n_population=population), "complete": complete}
        if not complete:
            estimate.update(dict.fromkeys(("estimate", "variance", "se", "ci95_normal")))
            estimate["strata"] = [{**s, "estimate": None} for s in estimate["strata"]]
        return {
            "run_id": run_id,
            "n_feedback": len(rows),
            "by_source": dict(Counter(r["label_source"] for r in rows)),
            "by_actor": dict(Counter(r["actor"] for r in rows)),
            "by_source_actor": dict(Counter(f"{r['label_source']}/{r['actor']}" for r in rows)),
            "analyst_confirmed_precision": {
                "name": PRECISION_KPI,
                "value": confirmed / len(review) if review else None,
                "confirmed": confirmed,
                "false_positive": len(review) - confirmed,
                "n": len(review),
                "n_oracle": sum(r["actor"] == "oracle" for r in review),
            },
            "audit": {
                "selected": len(audits),
                "resolved": len(resolved),
                "complete": complete,
                "allow_population": [{"pi": pi, "n": n} for pi, n in population.items()],
                "estimate": estimate,
            },
            "rules": list(FEEDBACK_RULES),
        }

    def extra_monitor_stats(self) -> dict:
        """Keys merged into ``Monitor.stats()`` when the monitor supports ``set_extra_stats``: unresolved alerts
        of the current run (``open_alerts``, every kind) and per dashboard queue (``open_by_queue``: ``open`` =
        MODEL/OOD, ``audit`` = AUDIT)."""
        run = self.runs.current
        by_queue = self.alerts.open_counts(run.run_id if run else None)
        return {"open_alerts": by_queue["open"] + by_queue["audit"], "open_by_queue": by_queue}

    def stats(self) -> dict:
        """``GET /v1/stats``: every component's counters in one document."""
        run, model = self.runs.current, self.registry.active
        return {
            "boot_id": self.boot_id,
            "run": run.to_dict() if run else None,
            "model": model.summary() if model else None,
            "monitor": self.monitor.stats(),
            "drift": self.monitor.drift_state(),
            "scoring": self.scoring.stats(),
            "alerts": self.alerts.counts(run.run_id if run else None),
            "writer": self.writer.stats(),
            "hub": self.hub.stats(),
            "banners": self.active_banners(),
            "replay": self.replay.status() if self.replay is not None else None,
            "server_time": time.time(),
        }


class HttpTimingMiddleware:
    """Pure ASGI middleware: server HTTP time (routing, validation, handler, serialization, send) per
    request, reported to ``monitor.observe_http``. The long-lived SSE stream is skipped."""

    def __init__(self, app: Any, monitor: Any) -> None:
        self.app = app
        self.monitor = monitor

    async def __call__(self, scope: dict, receive: Any, send: Any) -> None:
        if scope["type"] != "http" or scope["path"] == STREAM_PATH:
            await self.app(scope, receive, send)
            return
        t0 = time.perf_counter()
        path = scope["path"]

        async def timed_send(message: dict) -> None:
            await send(message)
            if message["type"] == "http.response.body" and not message.get("more_body", False):
                self.monitor.observe_http(path, (time.perf_counter() - t0) * 1000.0)

        await self.app(scope, receive, timed_send)


def _make_replay(ctx: ServiceContext) -> Any:
    try:
        from fraudrt.replay.engine import ReplayController
    except ModuleNotFoundError as exc:
        if exc.name != "fraudrt.replay.engine":
            raise
        log.info("fraudrt.replay.engine not available: replay endpoints return 503")
        return None
    return ReplayController(ctx)


def create_app(
    cfg: Config,
    *,
    model_ref: str | None = None,
    writer: Any = None,
    hub: Any = None,
    monitor: Any = None,
    start_background: bool = True,
    replay: Any = AUTO,
) -> FastAPI:
    """Build the app. ``writer``/``hub``/``monitor`` replace the real components when given; ``replay`` is
    ``"auto"`` (build ``fraudrt.replay.engine.ReplayController(ctx)`` if that module exists), ``None``
    (replay endpoints answer 503) or a controller instance. ``start_background=False`` skips the monitor
    ticker and the writer watchdog (tests drive them by hand)."""
    boot_id = getattr(hub, "boot_id", None) or new_boot_id()
    if hub is None:
        from fraudrt.serving.hub import Hub

        hub = Hub(cfg.sse, boot_id=boot_id)
    if writer is None:
        from fraudrt.serving.writer import DbWriter

        writer = DbWriter(Path(cfg.paths.db), cfg.writer)
    if monitor is None:
        from fraudrt.serving.monitor import Monitor

        monitor = Monitor(cfg.monitor, hub, writer)

    registry = ModelRegistry(cfg.paths.models, cfg.audit)
    ref = model_ref or cfg.server.model
    try:
        registry.activate(ref)
    except ModelNotFound as exc:
        log.warning("no model loaded (%s): /readyz and scoring answer 503 until one is activated", exc.detail)
    runs = RunManager(boot_id)
    idempotency = IdempotencyStore()
    alerts = AlertManager(writer=writer, hub=hub, runs=runs, boot_id=boot_id)
    scoring = ScoringService(registry=registry, runs=runs, idempotency=idempotency, alerts=alerts,
                             hub=hub, monitor=monitor, writer=writer)
    ctx = ServiceContext(cfg=cfg, registry=registry, runs=runs, idempotency=idempotency, alerts=alerts,
                         scoring=scoring, writer=writer, hub=hub, monitor=monitor, boot_id=boot_id)
    ctx.replay = _make_replay(ctx) if replay == AUTO else replay
    hub.set_snapshot_provider(ctx.snapshot)
    if callable(getattr(monitor, "set_extra_stats", None)):
        monitor.set_extra_stats(ctx.extra_monitor_stats)

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        ctx.loop = asyncio.get_running_loop()
        ctx.writer.start()
        if ctx.registry.active is not None:
            ctx.record_model_event("load", ctx.registry.active, None, time.time())
        ctx.open_run(kind="session", label="session")
        # Backstop for a forced exit (a second Ctrl-C makes uvicorn skip this lifespan's shutdown): atexit runs
        # LIFO, so this closes the run before the DbWriter's own atexit hook (registered by start) drains it.
        atexit.register(ctx.close_run)
        stop = asyncio.Event()
        tasks: list[asyncio.Task] = []
        if start_background:
            tasks.append(asyncio.create_task(ctx.monitor.run(stop), name="fraudrt-monitor"))
            tasks.append(asyncio.create_task(_watch_writer(ctx, stop), name="fraudrt-writer-watch"))
        try:
            yield
        finally:
            await _shutdown(ctx, stop, tasks)

    app = FastAPI(title="fraudrt", version=__version__, lifespan=lifespan, telemetry=TELEMETRY)
    app.state.ctx = ctx
    app.add_middleware(HttpTimingMiddleware, monitor=monitor)
    _add_error_handlers(app, ctx)
    _add_scoring_routes(app, ctx)
    _add_run_and_model_routes(app, ctx)
    _add_alert_routes(app, ctx)
    _add_replay_routes(app, ctx)
    _add_ops_routes(app, ctx)
    return app


async def _watch_writer(ctx: ServiceContext, stop: asyncio.Event) -> None:
    """Once a second: raise or clear the WRITER banner."""
    while not stop.is_set():
        ctx.refresh_writer_banner()
        try:
            await asyncio.wait_for(stop.wait(), timeout=1.0)
        except TimeoutError:
            pass


async def _shutdown(ctx: ServiceContext, stop: asyncio.Event, tasks: list[asyncio.Task]) -> None:
    """Lifespan shutdown: stop the replay, end SSE streams, stop background tasks, close the run, drain the writer."""
    if ctx.replay_active():
        try:
            await ctx.replay.stop()
        except Exception:  # shutdown must continue
            log.exception("replay stop failed during shutdown")
    ctx.hub.close_all()
    stop.set()
    if tasks:
        # asyncio.wait never raises for a task's own error or cancellation (on a forced exit asyncio cancels
        # every task at once, these included): the run must still be closed and the writer drained below.
        done, pending = await asyncio.wait(tasks, timeout=SHUTDOWN_TASK_TIMEOUT_S)
        for task in pending:
            log.error("background task %s did not stop in time; cancelling it", task.get_name())
            task.cancel()
        for task in done:
            if not task.cancelled() and task.exception() is not None:
                log.error("background task %s failed", task.get_name(), exc_info=task.exception())
    atexit.unregister(ctx.close_run)
    ctx.close_run()
    ctx.writer.close()


# ----------------------------------------------------------------------------------- routes
def _add_error_handlers(app: FastAPI, ctx: ServiceContext) -> None:
    async def on_validation_error(request: Request, exc: RequestValidationError) -> JSONResponse:
        errors = exc.errors()
        detail = sanitize(errors)
        path = request.url.path
        if path.startswith("/v1/score"):
            ctx.scoring.reject(path, item_transaction_id(exc.body), detail, n_errors=len(errors))
        return JSONResponse({"detail": detail}, status_code=422)

    async def on_api_error(request: Request, exc: ApiError) -> JSONResponse:
        if exc.status_code == 503:
            ctx.refresh_writer_banner()
        return JSONResponse({"detail": exc.detail}, status_code=exc.status_code)

    app.add_exception_handler(RequestValidationError, on_validation_error)
    app.add_exception_handler(ApiError, on_api_error)


def _add_scoring_routes(app: FastAPI, ctx: ServiceContext) -> None:
    @app.post("/v1/score")
    async def score(tx: TransactionIn) -> Response:
        """Score one transaction."""
        t_entry = time.perf_counter()
        return JSONResponse(ctx.scoring.score_one(tx, t_entry=t_entry))

    @app.post("/v1/score/batch")
    async def score_batch(batch: BatchIn) -> Response:
        """Score up to 500 transactions in one vectorized pass, with a status per item."""
        t_entry = time.perf_counter()
        if len(batch.items) > BATCH_MAX:
            raise HTTPException(413, f"batch of {len(batch.items)} items exceeds the limit of {BATCH_MAX}")
        results = ctx.scoring.score_items(batch.items, t_entry=t_entry)
        return JSONResponse(
            {
                "run_id": ctx.runs.current.run_id,
                "n": len(results),
                "results": results,
                "service_time_ms": (time.perf_counter() - t_entry) * 1000.0,
            }
        )

    @app.get(STREAM_PATH, response_class=EventSourceResponse)
    async def stream(last_event_id: Annotated[str | None, Header()] = None) -> AsyncIterator[ServerSentEvent]:
        """Server-Sent Events for the dashboard (snapshot first unless resuming via Last-Event-ID)."""
        subscription = ctx.hub.subscribe(last_event_id)
        try:
            async for event in subscription:
                yield event
        finally:
            subscription.close()


def _add_run_and_model_routes(app: FastAPI, ctx: ServiceContext) -> None:
    @app.post("/v1/runs", status_code=201)
    async def open_run(body: RunIn) -> Response:
        """Open a new run (409 while a replay runs)."""
        if ctx.replay_active():
            raise HTTPException(409, "a replay is running: stop it before opening a new run")
        run = ctx.open_run(kind=body.kind, dataset=body.dataset, split=body.split, speed=body.speed, label=body.label,
                           day=body.day)
        return JSONResponse(run.to_row(), status_code=201)

    @app.get("/v1/runs/current")
    async def current_run() -> Response:
        """The current run (RunDict plus window and close time)."""
        run = ctx.runs.current
        if run is None:
            raise HTTPException(404, "no open run")
        return JSONResponse(run.to_row())

    @app.get("/v1/models")
    async def models() -> dict:
        """Artifacts in the models directory, with the active flag."""
        active = ctx.registry.active
        return {"active": active.model_id if active else None, "models": ctx.registry.list_models()}

    @app.post("/v1/models/{model_id}/activate")
    async def activate(model_id: Annotated[str, PathParam(pattern=MODEL_ID_PATTERN)]) -> dict:
        """Hot-swap to a model id or ``<dataset>-latest`` alias under the models directory."""
        return ctx.activate_model(Path(ctx.registry.models_dir) / model_id)


def _add_alert_routes(app: FastAPI, ctx: ServiceContext) -> None:
    @app.get("/v1/alerts")
    async def list_alerts(
        state: Literal[STATES] | None = None,  # type: ignore[valid-type]
        kind: Literal[KINDS] | None = None,  # type: ignore[valid-type]
        queue: Literal[QUEUES] | None = None,  # type: ignore[valid-type]
        run_id: str | None = None,
        limit: Annotated[int, Query(ge=1, le=5000)] = 200,
    ) -> dict:
        """Alerts of a run (default: the current run), newest first."""
        rid = run_id or (ctx.runs.current.run_id if ctx.runs.current else None)
        alerts = ctx.alerts.list_alerts(run_id=rid, state=state, kind=kind, queue=queue, limit=limit)
        return {"run_id": rid, "n": len(alerts), "alerts": alerts}

    @app.get("/v1/alerts/{alert_id}")
    async def get_alert(alert_id: str) -> dict:
        """One alert with its event history."""
        return {**ctx.alerts.get(alert_id).to_dict(), "events": ctx.alerts.events(alert_id)}

    @app.post("/v1/alerts/{alert_id}/ack")
    async def ack(alert_id: str, body: AckIn) -> dict:
        """NEW -> ACKNOWLEDGED (repeat: no change; resolved: 409)."""
        alert, _ = ctx.alerts.ack(alert_id, analyst=body.analyst, note=body.note)
        return alert

    @app.post("/v1/alerts/{alert_id}/resolve")
    async def resolve(alert_id: str, body: ResolveIn) -> dict:
        """CONFIRMED_FRAUD / FALSE_POSITIVE (same again: no change; different: 409); writes one feedback row."""
        alert, _ = ctx.alerts.resolve(
            alert_id, body.resolution, analyst=body.analyst, note=body.note, actor=body.actor
        )
        return alert

    @app.get("/v1/feedback/export")
    async def feedback_export(
        run_id: Annotated[str | None, Query(pattern=RUN_ID_PATTERN)] = None,
        fmt: Annotated[Literal["json", "csv"], Query(alias="format")] = "json",
    ) -> Response:
        """Retraining labels with their provenance (see ``rules``); all runs of this process by default."""
        rows = ctx.alerts.feedback(run_id)
        if fmt == "csv":
            name = f"feedback-{run_id}.csv" if run_id else "feedback.csv"
            return Response(feedback_csv(rows), media_type="text/csv",
                            headers={"Content-Disposition": f'attachment; filename="{name}"'})
        return JSONResponse({"run_id": run_id, "n": len(rows), "columns": list(FEEDBACK_COLUMNS),
                             "rules": list(FEEDBACK_RULES), "rows": rows})

    @app.get("/v1/feedback/summary")
    async def feedback_summary(run_id: str | None = None) -> dict:
        """Counts by source/actor, analyst-confirmed precision (simulated/manual), HT audit estimate."""
        rid = run_id or (ctx.runs.current.run_id if ctx.runs.current else None)
        return ctx.feedback_summary(rid)


def _add_replay_routes(app: FastAPI, ctx: ServiceContext) -> None:
    def controller() -> Any:
        """The replay controller, or 503 when the app has none."""
        if ctx.replay is None:
            raise HTTPException(503, "replay unavailable")
        return ctx.replay

    @app.post("/v1/replay/start")
    async def replay_start(body: ReplayStartIn) -> Any:
        """Start an in-process replay (409 while one runs)."""
        rc = controller()
        if ctx.replay_active():
            raise HTTPException(409, "a replay is already running")
        try:
            return await rc.start(**body.model_dump())
        except ValueError as exc:
            return JSONResponse({"detail": sanitize([{"loc": ["body"], "msg": str(exc), "type": "value_error"}])},
                                status_code=422)
        except FileNotFoundError as exc:
            raise HTTPException(503, f"replay data unavailable: {exc}") from exc

    @app.post("/v1/replay/pause")
    async def replay_pause() -> Any:
        """Pause the replay clock."""
        return controller().pause()

    @app.post("/v1/replay/resume")
    async def replay_resume() -> Any:
        """Resume the replay clock."""
        return controller().resume()

    @app.post("/v1/replay/stop")
    async def replay_stop() -> Any:
        """Stop the replay."""
        return await controller().stop()

    @app.post("/v1/replay/speed")
    async def replay_speed(body: SpeedIn) -> Any:
        """Change the replay speed factor."""
        return controller().set_speed(body.speed)

    @app.get("/v1/replay/status")
    async def replay_status() -> Any:
        """ReplayStatus."""
        return controller().status()


def _add_ops_routes(app: FastAPI, ctx: ServiceContext) -> None:
    @app.get("/v1/stats")
    async def stats() -> Response:
        """Counters, latency, drift, writer and hub state."""
        ctx.refresh_writer_banner()
        return JSONResponse(ctx.stats())

    @app.get("/healthz")
    async def healthz() -> dict:
        """Liveness: the process answers."""
        return {"status": "ok", "boot_id": ctx.boot_id}

    @app.get("/readyz")
    async def readyz() -> Response:
        """Readiness: a model is loaded and the DB writer accepts rows (else 503)."""
        writer_ok = ctx.refresh_writer_banner()
        model = ctx.registry.active
        body = {"writer_accepting": writer_ok, "model_id": model.model_id if model else None}
        if not writer_ok:
            return JSONResponse({"detail": "db writer not accepting", **body}, status_code=503)
        if model is None:
            return JSONResponse({"detail": "no model loaded", **body}, status_code=503)
        return JSONResponse({"ready": True, **body})

    @app.get("/", include_in_schema=False)
    async def root() -> Response:
        """Redirect to the dashboard."""
        return RedirectResponse("/dashboard/")

    if STATIC_DIR.is_dir():
        app.mount("/dashboard", StaticFiles(directory=STATIC_DIR, html=True), name="dashboard")
