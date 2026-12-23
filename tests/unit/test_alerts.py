"""AlertManager: state machine, feedback rows (one per resolved alert), persistence and events."""

from __future__ import annotations

import csv
import io
import json

import pytest
from fakes import RecordingHub, RecordingWriter

from fraudrt.data.splits import SPLIT_BOUNDS
from fraudrt.serving.alerts import FEEDBACK_COLUMNS, SNAPSHOT_RESOLVED, AlertManager, feedback_csv
from fraudrt.serving.errors import ConflictError, NotFoundError, ServiceUnavailable
from fraudrt.serving.runs import RunManager


@pytest.fixture
def env():
    writer, hub = RecordingWriter(), RecordingHub()
    runs = RunManager("boot1")
    run, _ = runs.open(kind="replay", dataset="ulb", split="test", speed=60.0, label=None, model_id="m1")
    clock = iter(range(1000, 100000)).__next__
    alerts = AlertManager(writer=writer, hub=hub, runs=runs, boot_id="boot1", clock=lambda: float(clock()))
    return alerts, writer, hub, run


def make(alerts: AlertManager, run_id: str, kind: str = "MODEL", tid: str = "T-1", **kw):
    args = dict(run_id=run_id, transaction_id=tid, kind=kind, decision="ALLOW" if kind == "AUDIT" else "BLOCK",
                risk=0.9, amount=10.0, event_time=1.0, model_id="m1", reasons=[{"feature": "v14"}], ood_flags=[],
                decided_at=999.0)
    args.update(kw)
    return alerts.create(**args)


def test_create(env):
    alerts, writer, hub, run = env
    a = make(alerts, run.run_id)
    assert a.state == "NEW" and a.alert_id == "A-boot1-000001" and a.created_at == a.updated_at
    [row] = writer.rows("alerts", op="insert")
    assert json.loads(row["reasons"]) == [{"feature": "v14"}] and row["ood_flags"] == "[]"
    [ev] = writer.rows("alert_events")
    assert (ev["from_state"], ev["to_state"]) == (None, "NEW")
    [pub] = hub.of("alert")
    assert pub == a.to_dict() and "audit_pi" not in pub
    with pytest.raises(ValueError):
        make(alerts, run.run_id, kind="OTHER")


def test_full_path_and_terminal_rules(env):
    alerts, writer, hub, run = env
    a = make(alerts, run.run_id)
    out, changed = alerts.ack(a.alert_id, analyst="ana")
    assert changed and out["state"] == "ACKNOWLEDGED" and out["actor"] == "human"
    assert alerts.ack(a.alert_id, analyst="ana") == (out, False)
    out, changed = alerts.resolve(a.alert_id, "CONFIRMED_FRAUD", analyst="ana", note="n")
    assert changed and out["state"] == out["resolution"] == "CONFIRMED_FRAUD" and out["note"] == "n"
    n_ops, n_events = len(writer.ops), len(hub.events)
    again, changed = alerts.resolve(a.alert_id, "CONFIRMED_FRAUD", analyst="other", actor="oracle")
    assert not changed and again == out and (len(writer.ops), len(hub.events)) == (n_ops, n_events)
    with pytest.raises(ConflictError):
        alerts.resolve(a.alert_id, "FALSE_POSITIVE", analyst="ana")
    with pytest.raises(ConflictError):
        alerts.ack(a.alert_id, analyst="ana")
    assert [(e["from_state"], e["to_state"]) for e in alerts.events(a.alert_id)] == [
        (None, "NEW"), ("NEW", "ACKNOWLEDGED"), ("ACKNOWLEDGED", "CONFIRMED_FRAUD")]
    assert [u["state"] for u in hub.of("alert_update")] == ["ACKNOWLEDGED", "CONFIRMED_FRAUD"]
    assert len(alerts.feedback()) == 1 and len(writer.rows("feedback")) == 1


def test_resolve_from_new_records_implicit_ack(env):
    alerts, writer, _, run = env
    a = make(alerts, run.run_id)
    alerts.resolve(a.alert_id, "FALSE_POSITIVE", analyst="bo")
    events = alerts.events(a.alert_id)
    assert [e["to_state"] for e in events] == ["NEW", "ACKNOWLEDGED", "FALSE_POSITIVE"]
    assert events[1]["note"] == "implicit acknowledge on resolve" and events[1]["analyst"] == "bo"
    assert len(writer.rows("alert_events")) == 3


def test_errors(env):
    alerts, writer, _, run = env
    with pytest.raises(NotFoundError):
        alerts.resolve("nope", "FALSE_POSITIVE", analyst="a")
    with pytest.raises(NotFoundError):
        alerts.ack("nope", analyst="a")
    a = make(alerts, run.run_id)
    with pytest.raises(ValueError):
        alerts.resolve(a.alert_id, "ACKNOWLEDGED", analyst="a")
    with pytest.raises(ValueError):
        alerts.resolve(a.alert_id, "FALSE_POSITIVE", analyst="a", actor="robot")
    writer.accepting = False
    with pytest.raises(ServiceUnavailable):
        alerts.resolve(a.alert_id, "FALSE_POSITIVE", analyst="a")
    with pytest.raises(ServiceUnavailable):
        alerts.ack(a.alert_id, analyst="a")
    assert alerts.get(a.alert_id).state == "NEW" and alerts.feedback() == []


def test_feedback_rows(env):
    alerts, writer, _, run = env
    model = make(alerts, run.run_id, tid="T-1")
    ood = make(alerts, run.run_id, kind="OOD", tid="T-2", decision="REVIEW", ood_flags=["RANGE"])
    audit = make(alerts, run.run_id, kind="AUDIT", tid="T-3", risk=0.001, audit_weight=10_000.0, audit_pi=0.0001)
    alerts.resolve(model.alert_id, "CONFIRMED_FRAUD", analyst="ana")
    alerts.resolve(ood.alert_id, "FALSE_POSITIVE", analyst="oracle", actor="oracle")
    alerts.resolve(audit.alert_id, "CONFIRMED_FRAUD", analyst="ana")
    rows = {r["transaction_id"]: r for r in alerts.feedback(run.run_id)}
    assert rows["T-1"]["label"] == 1 and rows["T-1"]["label_source"] == "ALERT_REVIEW" and rows["T-1"]["sampling_weight"] is None
    assert rows["T-2"]["label"] == 0 and rows["T-2"]["label_source"] == "ALERT_REVIEW" and rows["T-2"]["actor"] == "oracle"
    assert rows["T-3"]["label_source"] == "AUDIT" and rows["T-3"]["sampling_weight"] == 10_000.0
    for r in rows.values():
        assert set(r) == set(FEEDBACK_COLUMNS)
        assert (r["run_dataset"], r["run_split"]) == ("ulb", "test")
        assert (r["window_start"], r["window_end"]) == SPLIT_BOUNDS["ulb"]["test"]
    assert writer.rows("feedback") == list(rows.values())
    assert alerts.feedback("other-run") == []
    parsed = list(csv.DictReader(io.StringIO(feedback_csv(alerts.feedback()))))
    assert [p["transaction_id"] for p in parsed] == ["T-1", "T-2", "T-3"] and parsed[0]["sampling_weight"] == ""


def test_queries(env):
    alerts, _, _, run = env
    a1 = make(alerts, run.run_id, tid="T-1")
    a2 = make(alerts, run.run_id, kind="AUDIT", tid="T-2", audit_weight=5.0, audit_pi=0.2)
    a3 = make(alerts, run.run_id, kind="OOD", tid="T-3")
    alerts.resolve(a3.alert_id, "FALSE_POSITIVE", analyst="a")
    ids = lambda xs: [x["alert_id"] for x in xs]  # noqa: E731
    assert ids(alerts.list_alerts(run_id=run.run_id)) == [a3.alert_id, a2.alert_id, a1.alert_id]
    assert ids(alerts.list_alerts(queue="open")) == [a1.alert_id]
    assert ids(alerts.list_alerts(queue="audit")) == [a2.alert_id]
    assert ids(alerts.list_alerts(queue="resolved")) == [a3.alert_id]
    assert ids(alerts.list_alerts(kind="AUDIT")) == [a2.alert_id] and ids(alerts.list_alerts(state="NEW", limit=1)) == [a2.alert_id]
    assert alerts.list_alerts(run_id="other") == []
    counts = alerts.counts(run.run_id)
    assert counts["total"] == 3 and counts["by_kind"] == {"MODEL": 1, "OOD": 1, "AUDIT": 1}
    assert [a.alert_id for a in alerts.audit_alerts(run.run_id)] == [a2.alert_id]


def test_snapshot_keeps_open_and_recent_resolved(env):
    alerts, _, _, run = env
    created = [make(alerts, run.run_id, tid=f"T-{i}") for i in range(SNAPSHOT_RESOLVED + 10)]
    for a in created[:-2]:
        alerts.resolve(a.alert_id, "FALSE_POSITIVE", analyst="a")
    snap = alerts.snapshot(run.run_id)
    assert [s["state"] for s in snap[:2]] == ["NEW", "NEW"]
    resolved = snap[2:]
    assert len(resolved) == SNAPSHOT_RESOLVED
    assert resolved[0]["alert_id"] == created[-3].alert_id  # most recently resolved first
    assert alerts.snapshot(None) == []


def test_open_counts_per_dashboard_queue(env):
    alerts, writer, hub, run = env
    assert alerts.open_counts(run.run_id) == {"open": 0, "audit": 0} == alerts.open_counts(None)
    model = make(alerts, run.run_id, tid="T-1")
    make(alerts, run.run_id, kind="OOD", tid="T-2", decision="REVIEW")
    audit = make(alerts, run.run_id, kind="AUDIT", tid="T-3", audit_weight=500.0)
    alerts.ack(model.alert_id, analyst="ana")  # acknowledged is still open
    assert alerts.open_counts(run.run_id) == {"open": 2, "audit": 1}
    alerts.resolve(model.alert_id, "FALSE_POSITIVE", analyst="ana")
    alerts.resolve(audit.alert_id, "FALSE_POSITIVE", analyst="ana")
    assert alerts.open_counts(run.run_id) == {"open": 1, "audit": 0}
    assert alerts.open_counts("other-run") == {"open": 0, "audit": 0}
