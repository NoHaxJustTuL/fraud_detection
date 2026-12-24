"""Alert lifecycle, analyst feedback and the feedback-export rules.

An alert is created when the decision is >= REVIEW (kind ``MODEL``, or ``OOD`` when only the OOD guard
escalated an ALLOW) or when an ALLOW row is audit-selected (kind ``AUDIT``; the customer decision stays
ALLOW).

States: ``NEW -> ACKNOWLEDGED -> CONFIRMED_FRAUD | FALSE_POSITIVE``.

* resolving straight from NEW is allowed and records an implicit ACK event first;
* repeating the same terminal resolution returns the alert unchanged (200, no new event or feedback);
* changing a terminal state is a conflict (409); acknowledging a resolved alert is a conflict too;
* unknown ids are 404;
* exactly one feedback row per resolved alert: ``label`` 1 for CONFIRMED_FRAUD and 0 for FALSE_POSITIVE,
  ``label_source`` ALERT_REVIEW (MODEL/OOD alerts) or AUDIT, ``actor`` human or oracle (the replay's
  simulated analyst), ``sampling_weight`` 1/pi for AUDIT rows (null otherwise) and the run's dataset, split
  and event-time window.

State lives in memory (the event loop owns it); every change is also written through the DbWriter
(``alerts`` insert/update, ``alert_events``, ``feedback``) and published on the hub (``alert`` on create,
``alert_update`` on change). Changes are refused with 503 while the writer is not accepting, so memory
and the database cannot disagree about a label.
"""

from __future__ import annotations

import csv
import io
import json
import time
from dataclasses import dataclass
from typing import Any, Callable, Iterable

from fraudrt.serving.errors import ConflictError, NotFoundError, ServiceUnavailable, submit_quietly

NEW, ACKNOWLEDGED, CONFIRMED_FRAUD, FALSE_POSITIVE = "NEW", "ACKNOWLEDGED", "CONFIRMED_FRAUD", "FALSE_POSITIVE"
STATES: tuple[str, ...] = (NEW, ACKNOWLEDGED, CONFIRMED_FRAUD, FALSE_POSITIVE)
OPEN_STATES = frozenset({NEW, ACKNOWLEDGED})
TERMINAL_STATES = frozenset({CONFIRMED_FRAUD, FALSE_POSITIVE})
KIND_MODEL, KIND_OOD, KIND_AUDIT = "MODEL", "OOD", "AUDIT"
KINDS: tuple[str, ...] = (KIND_MODEL, KIND_OOD, KIND_AUDIT)
ACTOR_HUMAN, ACTOR_ORACLE = "human", "oracle"
ACTORS = frozenset({ACTOR_HUMAN, ACTOR_ORACLE})
SOURCE_ALERT_REVIEW, SOURCE_AUDIT = "ALERT_REVIEW", "AUDIT"
QUEUES: tuple[str, ...] = ("open", "audit", "resolved")
SNAPSHOT_RESOLVED = 50
RESOLVE_OPS = 4  # most writer ops of one change: implicit ACK event + event + feedback + alerts update

ALERT_KEYS: tuple[str, ...] = (
    "alert_id", "run_id", "transaction_id", "kind", "state", "decision", "risk", "amount", "event_time",
    "model_id", "reasons", "ood_flags", "audit_weight", "decided_at", "created_at", "updated_at",
    "resolution", "analyst", "actor", "note",
)
FEEDBACK_COLUMNS: tuple[str, ...] = (
    "alert_id", "run_id", "transaction_id", "label", "label_source", "actor", "analyst", "sampling_weight",
    "model_id", "kind", "decision", "risk", "event_time", "resolved_at", "run_dataset", "run_split",
    "window_start", "window_end",
)
FEEDBACK_RULES: tuple[str, ...] = (
    "ALERT_REVIEW labels are model-selected (only alerted rows were reviewed), and therefore biased: "
    "never treat them as a random sample of traffic.",
    "Only AUDIT rows, weighted by sampling_weight = 1/pi, are an unbiased sample of ALLOW traffic.",
    "Feedback from a run's event-time window (window_start, window_end) never trains a model that is "
    "evaluated on that window.",
    "actor = oracle rows are simulated (replay labels), not analyst judgements.",
)
PRECISION_KPI = "analyst-confirmed precision (simulated/manual)"


def feedback_csv(rows: Iterable[dict]) -> str:
    """Feedback rows as CSV text (FEEDBACK_COLUMNS order; null -> empty field)."""
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=list(FEEDBACK_COLUMNS), lineterminator="\n")
    writer.writeheader()
    for row in rows:
        writer.writerow({k: ("" if row.get(k) is None else row.get(k)) for k in FEEDBACK_COLUMNS})
    return buf.getvalue()


@dataclass(slots=True, eq=False)
class Alert:
    """One alert and its current state (see AlertDict for the exported form)."""

    alert_id: str
    run_id: str
    transaction_id: str
    kind: str
    state: str
    decision: str
    risk: float
    amount: float
    event_time: float
    model_id: str
    reasons: list
    ood_flags: list
    audit_weight: float | None
    decided_at: float
    created_at: float
    updated_at: float
    resolution: str | None = None
    analyst: str | None = None
    actor: str | None = None
    note: str | None = None
    audit_pi: float | None = None  # internal: exact inclusion probability (HT estimate), not exported

    def to_dict(self) -> dict:
        """AlertDict (SSE ``alert`` / ``alert_update`` and REST)."""
        return {k: getattr(self, k) for k in ALERT_KEYS}

    def to_row(self) -> dict:
        """An ``alerts`` table row (json columns as TEXT)."""
        row = self.to_dict()
        row["reasons"] = json.dumps(self.reasons, allow_nan=False)
        row["ood_flags"] = json.dumps(self.ood_flags)
        return row


class AlertManager:
    """In-memory alert store with the lifecycle rules above; persists and publishes every change."""

    def __init__(self, *, writer: Any, hub: Any, runs: Any, boot_id: str, clock: Callable[[], float] = time.time) -> None:
        self.writer = writer
        self.hub = hub
        self.runs = runs
        self.boot_id = boot_id
        self.clock = clock
        self._seq = 0
        self._alerts: dict[str, Alert] = {}
        self._by_run: dict[str, list[str]] = {}
        self._events: dict[str, list[dict]] = {}
        self._feedback: dict[str, dict] = {}

    # ------------------------------------------------------------------------------- creation
    def create(
        self,
        *,
        run_id: str,
        transaction_id: str,
        kind: str,
        decision: str,
        risk: float,
        amount: float,
        event_time: float,
        model_id: str,
        reasons: list,
        ood_flags: list,
        decided_at: float,
        audit_weight: float | None = None,
        audit_pi: float | None = None,
    ) -> Alert:
        """Create a NEW alert (called from the synchronous scoring path; the writer was checked there)."""
        if kind not in KINDS:
            raise ValueError(f"unknown alert kind {kind!r}")
        self._seq += 1
        now = self.clock()
        alert = Alert(
            alert_id=f"A-{self.boot_id}-{self._seq:06d}",
            run_id=run_id,
            transaction_id=transaction_id,
            kind=kind,
            state=NEW,
            decision=decision,
            risk=risk,
            amount=amount,
            event_time=event_time,
            model_id=model_id,
            reasons=reasons,
            ood_flags=ood_flags,
            audit_weight=audit_weight,
            decided_at=decided_at,
            created_at=now,
            updated_at=now,
            audit_pi=audit_pi,
        )
        self._alerts[alert.alert_id] = alert
        self._by_run.setdefault(run_id, []).append(alert.alert_id)
        self._events[alert.alert_id] = []
        submit_quietly(self.writer, "alerts", alert.to_row())
        self._event(alert, None, NEW, None, None, None, now)
        self.hub.publish("alert", alert.to_dict())
        return alert

    # ------------------------------------------------------------------------------- queries
    def get(self, alert_id: str) -> Alert:
        """The alert, or NotFoundError (404)."""
        try:
            return self._alerts[alert_id]
        except KeyError:
            raise NotFoundError(f"alert {alert_id!r} not found") from None

    def events(self, alert_id: str) -> list[dict]:
        """State-change history of one alert, oldest first."""
        self.get(alert_id)
        return list(self._events[alert_id])

    def _iter(self, run_id: str | None) -> Iterable[Alert]:
        ids = self._alerts.keys() if run_id is None else self._by_run.get(run_id, [])
        return (self._alerts[i] for i in reversed(list(ids)))

    def list_alerts(
        self,
        *,
        run_id: str | None = None,
        state: str | None = None,
        kind: str | None = None,
        queue: str | None = None,
        limit: int = 200,
    ) -> list[dict]:
        """Newest first. ``queue``: open (MODEL/OOD not yet resolved), audit (AUDIT not yet resolved), resolved."""
        out: list[dict] = []
        for a in self._iter(run_id):
            if state is not None and a.state != state:
                continue
            if kind is not None and a.kind != kind:
                continue
            if queue == "open" and (a.state not in OPEN_STATES or a.kind == KIND_AUDIT):
                continue
            if queue == "audit" and (a.state not in OPEN_STATES or a.kind != KIND_AUDIT):
                continue
            if queue == "resolved" and a.state not in TERMINAL_STATES:
                continue
            out.append(a.to_dict())
            if len(out) >= limit:
                break
        return out

    def snapshot(self, run_id: str | None) -> list[dict]:
        """Open alerts plus the 50 most recently resolved ones of a run (SSE snapshot)."""
        if run_id is None:
            return []
        alerts = [self._alerts[i] for i in self._by_run.get(run_id, [])]
        open_ = [a.to_dict() for a in reversed(alerts) if a.state in OPEN_STATES]
        resolved = sorted((a for a in alerts if a.state in TERMINAL_STATES), key=lambda a: a.updated_at, reverse=True)
        return open_ + [a.to_dict() for a in resolved[:SNAPSHOT_RESOLVED]]

    def counts(self, run_id: str | None) -> dict:
        """Alert totals by kind and by state for a run (all runs when None)."""
        by_kind = {k: 0 for k in KINDS}
        by_state = {s: 0 for s in STATES}
        for a in self._iter(run_id):
            by_kind[a.kind] += 1
            by_state[a.state] += 1
        return {"total": sum(by_kind.values()), "by_kind": by_kind, "by_state": by_state}

    def open_counts(self, run_id: str | None) -> dict[str, int]:
        """Unresolved alerts of a run per dashboard queue: ``open`` (MODEL/OOD) and ``audit`` (AUDIT)."""
        out = {"open": 0, "audit": 0}
        if run_id is None:
            return out
        for alert_id in self._by_run.get(run_id, ()):
            a = self._alerts[alert_id]
            if a.state in OPEN_STATES:
                out["audit" if a.kind == KIND_AUDIT else "open"] += 1
        return out

    def audit_alerts(self, run_id: str | None) -> list[Alert]:
        """AUDIT alerts of a run, newest first (resolved or not)."""
        return [a for a in self._iter(run_id) if a.kind == KIND_AUDIT]

    def feedback(self, run_id: str | None = None) -> list[dict]:
        """Feedback rows in resolution order (all runs of this process when ``run_id`` is None)."""
        return [dict(r) for r in self._feedback.values() if run_id is None or r["run_id"] == run_id]

    # ----------------------------------------------------------------------------- transitions
    def ack(self, alert_id: str, *, analyst: str, note: str | None = None, actor: str = ACTOR_HUMAN) -> tuple[dict, bool]:
        """NEW -> ACKNOWLEDGED; (alert, changed). Acknowledging again is a no-op; a resolved alert is 409."""
        alert = self.get(alert_id)
        self._check_actor(actor)
        if alert.state == ACKNOWLEDGED:
            return alert.to_dict(), False
        if alert.state in TERMINAL_STATES:
            raise ConflictError(f"alert {alert_id} is already resolved as {alert.state}")
        self._require_writer()
        now = self.clock()
        self._event(alert, NEW, ACKNOWLEDGED, analyst, actor, note, now)
        alert.state, alert.analyst, alert.actor, alert.updated_at = ACKNOWLEDGED, analyst, actor, now
        if note is not None:
            alert.note = note
        self._persist_update(alert)
        return alert.to_dict(), True

    def resolve(
        self,
        alert_id: str,
        resolution: str,
        *,
        analyst: str,
        note: str | None = None,
        actor: str = ACTOR_HUMAN,
    ) -> tuple[dict, bool]:
        """Resolve as CONFIRMED_FRAUD / FALSE_POSITIVE; (alert, changed). The replay oracle passes actor='oracle'."""
        if resolution not in TERMINAL_STATES:
            raise ValueError(f"resolution must be one of {sorted(TERMINAL_STATES)}, got {resolution!r}")
        alert = self.get(alert_id)
        self._check_actor(actor)
        if alert.state in TERMINAL_STATES:
            if alert.state == resolution:
                return alert.to_dict(), False
            raise ConflictError(f"alert {alert_id} is already resolved as {alert.state}; cannot change it to {resolution}")
        self._require_writer()
        now = self.clock()
        if alert.state == NEW:
            self._event(alert, NEW, ACKNOWLEDGED, analyst, actor, "implicit acknowledge on resolve", now)
        self._event(alert, ACKNOWLEDGED, resolution, analyst, actor, note, now)
        alert.state = alert.resolution = resolution
        alert.analyst, alert.actor, alert.updated_at = analyst, actor, now
        if note is not None:
            alert.note = note
        row = self._feedback_row(alert, now)
        self._feedback[alert.alert_id] = row
        submit_quietly(self.writer, "feedback", row)
        self._persist_update(alert)
        return alert.to_dict(), True

    # ------------------------------------------------------------------------------- helpers
    def _require_writer(self) -> None:
        if not self.writer.accepts(RESOLVE_OPS):
            raise ServiceUnavailable("db writer not accepting; alert not changed")

    @staticmethod
    def _check_actor(actor: str) -> None:
        if actor not in ACTORS:
            raise ValueError(f"actor must be one of {sorted(ACTORS)}, got {actor!r}")

    def _event(self, alert: Alert, src: str | None, dst: str, analyst: str | None, actor: str | None, note: str | None, at: float) -> None:
        ev = {
            "alert_id": alert.alert_id,
            "run_id": alert.run_id,
            "at": at,
            "from_state": src,
            "to_state": dst,
            "analyst": analyst,
            "actor": actor,
            "note": note,
        }
        self._events[alert.alert_id].append(ev)
        submit_quietly(self.writer, "alert_events", ev)

    def _persist_update(self, alert: Alert) -> None:
        submit_quietly(
            self.writer,
            "alerts",
            {
                "alert_id": alert.alert_id,
                "state": alert.state,
                "resolution": alert.resolution,
                "analyst": alert.analyst,
                "actor": alert.actor,
                "note": alert.note,
                "updated_at": alert.updated_at,
            },
            op="update",
        )
        self.hub.publish("alert_update", alert.to_dict())

    def _feedback_row(self, alert: Alert, resolved_at: float) -> dict:
        run = self.runs.get(alert.run_id)
        audit = alert.kind == KIND_AUDIT
        return {
            "alert_id": alert.alert_id,
            "run_id": alert.run_id,
            "transaction_id": alert.transaction_id,
            "label": 1 if alert.resolution == CONFIRMED_FRAUD else 0,
            "label_source": SOURCE_AUDIT if audit else SOURCE_ALERT_REVIEW,
            "actor": alert.actor,
            "analyst": alert.analyst,
            "sampling_weight": alert.audit_weight if audit else None,
            "model_id": alert.model_id,
            "kind": alert.kind,
            "decision": alert.decision,
            "risk": alert.risk,
            "event_time": alert.event_time,
            "resolved_at": resolved_at,
            "run_dataset": run.dataset if run else None,
            "run_split": run.split if run else None,
            "window_start": run.window_start if run else None,
            "window_end": run.window_end if run else None,
        }
