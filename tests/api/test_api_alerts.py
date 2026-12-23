"""Alert lifecycle over HTTP, feedback rows, export/summary and audit-sample alerts."""

from __future__ import annotations

import csv
import dataclasses
import io

import pytest

from fraudrt.serving.alerts import FEEDBACK_COLUMNS
from fraudrt.serving.audit_sampler import AuditSampler, selection_u


@pytest.fixture
def block_alert(post, make_tx, offline) -> dict:
    """A NEW MODEL alert from scoring the first BLOCK row."""
    out = post("/v1/score", make_tx(offline.first("BLOCK"))).json()
    assert out["alert"]["kind"] == "MODEL"
    return out


def test_list_and_get(client, block_alert, ctx):
    alert_id = block_alert["alert"]["alert_id"]
    listing = client.get("/v1/alerts").json()
    assert listing["run_id"] == ctx.runs.current.run_id and listing["n"] == 1
    assert listing["alerts"][0]["alert_id"] == alert_id
    assert client.get("/v1/alerts", params={"queue": "open"}).json()["n"] == 1
    assert client.get("/v1/alerts", params={"queue": "resolved"}).json()["n"] == 0
    assert client.get("/v1/alerts", params={"kind": "AUDIT"}).json()["n"] == 0
    assert client.get("/v1/alerts", params={"queue": "bogus"}).status_code == 422
    one = client.get(f"/v1/alerts/{alert_id}").json()
    assert one["state"] == "NEW" and one["decided_at"] == block_alert["decided_at"]
    assert [(e["from_state"], e["to_state"]) for e in one["events"]] == [(None, "NEW")]
    assert client.get("/v1/alerts/nope").status_code == 404


def test_ack_then_resolve(client, post, block_alert, writer, hub):
    alert_id = block_alert["alert"]["alert_id"]
    r = post(f"/v1/alerts/{alert_id}/ack", {"analyst": "ana"})
    assert r.status_code == 200 and r.json()["state"] == "ACKNOWLEDGED" and r.json()["actor"] == "human"
    assert post(f"/v1/alerts/{alert_id}/ack", {"analyst": "ana"}).json()["state"] == "ACKNOWLEDGED"
    r = post(f"/v1/alerts/{alert_id}/resolve", {"resolution": "CONFIRMED_FRAUD", "analyst": "ana", "note": "called customer"})
    alert = r.json()
    assert r.status_code == 200 and alert["state"] == alert["resolution"] == "CONFIRMED_FRAUD" and alert["note"] == "called customer"
    events = client.get(f"/v1/alerts/{alert_id}").json()["events"]
    assert [(e["from_state"], e["to_state"]) for e in events] == [(None, "NEW"), ("NEW", "ACKNOWLEDGED"), ("ACKNOWLEDGED", "CONFIRMED_FRAUD")]
    [fb] = writer.rows("feedback")
    assert fb["label"] == 1 and fb["label_source"] == "ALERT_REVIEW" and fb["actor"] == "human"
    assert fb["sampling_weight"] is None and fb["analyst"] == "ana" and fb["kind"] == "MODEL"
    assert [u["state"] for u in hub.of("alert_update")] == ["ACKNOWLEDGED", "CONFIRMED_FRAUD"]
    assert [r["state"] for r in writer.rows("alerts", op="update")] == ["ACKNOWLEDGED", "CONFIRMED_FRAUD"]


def test_resolve_rules(client, post, block_alert, writer, hub):
    alert_id = block_alert["alert"]["alert_id"]
    first = post(f"/v1/alerts/{alert_id}/resolve", {"resolution": "FALSE_POSITIVE", "analyst": "bo"})
    assert first.status_code == 200
    events = client.get(f"/v1/alerts/{alert_id}").json()["events"]
    assert [e["to_state"] for e in events] == ["NEW", "ACKNOWLEDGED", "FALSE_POSITIVE"]
    assert events[1]["note"] == "implicit acknowledge on resolve"
    n_ops, n_events = len(writer.ops), len(hub.events)
    same = post(f"/v1/alerts/{alert_id}/resolve", {"resolution": "FALSE_POSITIVE", "analyst": "someone else"})
    assert same.status_code == 200 and same.json() == first.json()
    assert (len(writer.ops), len(hub.events)) == (n_ops, n_events)
    changed = post(f"/v1/alerts/{alert_id}/resolve", {"resolution": "CONFIRMED_FRAUD", "analyst": "bo"})
    assert changed.status_code == 409 and "already resolved" in changed.json()["detail"]
    assert post(f"/v1/alerts/{alert_id}/ack", {"analyst": "bo"}).status_code == 409
    [fb] = writer.rows("feedback")
    assert fb["label"] == 0
    assert post("/v1/alerts/nope/resolve", {"resolution": "FALSE_POSITIVE", "analyst": "bo"}).status_code == 404
    assert post(f"/v1/alerts/{alert_id}/resolve", {"resolution": "MAYBE", "analyst": "bo"}).status_code == 422
    assert post(f"/v1/alerts/{alert_id}/resolve", {"resolution": "FALSE_POSITIVE"}).status_code == 422


def test_resolve_fails_closed_when_writer_down(client, post, block_alert, writer):
    writer.accepting = False
    alert_id = block_alert["alert"]["alert_id"]
    r = post(f"/v1/alerts/{alert_id}/resolve", {"resolution": "FALSE_POSITIVE", "analyst": "bo"})
    assert r.status_code == 503
    assert client.get(f"/v1/alerts/{alert_id}").json()["state"] == "NEW"


def test_feedback_export_and_summary(client, post, make_tx, offline, ctx):
    run = ctx.runs.current
    ids = []
    for i in [i for i, d in enumerate(offline.decision) if d != "ALLOW"][:3]:
        ids.append(post("/v1/score", make_tx(i)).json()["alert"]["alert_id"])
    post(f"/v1/alerts/{ids[0]}/resolve", {"resolution": "CONFIRMED_FRAUD", "analyst": "a"})
    post(f"/v1/alerts/{ids[1]}/resolve", {"resolution": "FALSE_POSITIVE", "analyst": "a"})
    ctx.alerts.resolve(ids[2], "CONFIRMED_FRAUD", analyst="oracle", actor="oracle")
    data = client.get("/v1/feedback/export").json()
    assert data["n"] == 3 and data["columns"] == list(FEEDBACK_COLUMNS) and len(data["rules"]) >= 3
    assert [r["alert_id"] for r in data["rows"]] == ids
    assert [r["actor"] for r in data["rows"]] == ["human", "human", "oracle"]
    assert {r["run_id"] for r in data["rows"]} == {run.run_id}
    assert all(set(r) == set(FEEDBACK_COLUMNS) for r in data["rows"])
    r = client.get("/v1/feedback/export", params={"format": "csv", "run_id": run.run_id})
    assert r.status_code == 200 and r.headers["content-type"].startswith("text/csv")
    rows = list(csv.DictReader(io.StringIO(r.text)))
    assert len(rows) == 3 and list(rows[0]) == list(FEEDBACK_COLUMNS) and rows[0]["sampling_weight"] == ""
    assert client.get("/v1/feedback/export", params={"run_id": "other"}).json()["n"] == 0
    for bad in ("\u65e5", 'a"\r\nX-Injected: 1', ""):  # run_id goes into the Content-Disposition header
        assert client.get("/v1/feedback/export", params={"format": "csv", "run_id": bad}).status_code == 422
    summary = client.get("/v1/feedback/summary").json()
    assert summary["run_id"] == run.run_id and summary["n_feedback"] == 3
    assert summary["by_source"] == {"ALERT_REVIEW": 3} and summary["by_actor"] == {"human": 2, "oracle": 1}
    prec = summary["analyst_confirmed_precision"]
    assert prec["name"] == "analyst-confirmed precision (simulated/manual)"
    assert prec["value"] == pytest.approx(2 / 3) and prec["n_oracle"] == 1
    assert summary["audit"]["estimate"]["n_audited"] == 0


def test_audit_alerts_and_their_feedback(client, post, make_tx, test_rows, ctx, offline, monitor):
    """Every ALLOW row whose hash falls under pi becomes an AUDIT alert (the customer decision stays ALLOW)."""
    run_id = ctx.runs.current.run_id
    sampler = ctx.sampler
    assert sampler.base_rate == 0.01  # the synthetic model's metadata audit block
    results = []
    for start in range(0, len(test_rows), 500):
        out = post("/v1/score/batch", {"items": [make_tx(i) for i in range(start, min(start + 500, len(test_rows)))]}).json()
        results += [x["body"] for x in out["results"]]
    expected = [
        b["transaction_id"] for b in results
        if b["decision"] == "ALLOW" and selection_u(run_id, b["transaction_id"]) < sampler.inclusion_prob(b["risk"])
    ]
    audits = [b for b in results if b["audit"]["selected"]]
    assert [b["transaction_id"] for b in audits] == expected and len(audits) >= 1
    for b in audits:
        assert b["decision"] == "ALLOW" and b["alert"]["kind"] == "AUDIT"
        assert b["audit"]["weight"] == 1.0 / sampler.inclusion_prob(b["risk"])
        assert b["reasons"] is not None
    queue = client.get("/v1/alerts", params={"queue": "audit", "limit": 5000}).json()
    assert queue["n"] == len(audits)
    target = audits[0]
    post(f"/v1/alerts/{target['alert']['alert_id']}/resolve", {"resolution": "FALSE_POSITIVE", "analyst": "aud"})
    [fb] = client.get("/v1/feedback/export").json()["rows"]
    assert fb["label_source"] == "AUDIT" and fb["sampling_weight"] == target["audit"]["weight"] and fb["label"] == 0
    est = client.get("/v1/feedback/summary").json()["audit"]
    assert est["selected"] == len(audits) and est["resolved"] == 1
    assert est["estimate"]["n_audited"] == 1
    n_allow = sum(b["decision"] == "ALLOW" for b in results)
    assert sum(s["n"] for s in est["allow_population"]) == n_allow
    # audits are not alerts to the monitor (its Poisson alert-rate test covers MODEL and OOD alerts only)
    n_alerts = len(results) - n_allow
    assert sum(o["n_alerts"] for o in monitor.observations) == n_alerts
    assert sum(int(o["alert_mask"].sum()) for o in monitor.observations) == n_alerts
    assert sum(o["n_audits"] for o in monitor.observations) == len(audits)


def test_audit_estimate_is_null_until_every_audit_is_resolved(client, post, make_tx, ctx):
    pi = 0.052  # 1 / (1 / pi) != pi: the strata must be keyed by the exact inclusion probability
    assert 1.0 / (1.0 / pi) != pi
    ctx.registry.active = dataclasses.replace(ctx.registry.active, sampler=AuditSampler(pi, pi, None))
    out = post("/v1/score/batch", {"items": [make_tx(i) for i in range(500)]}).json()
    n_allow = sum(x["body"]["decision"] == "ALLOW" for x in out["results"])
    audits = [x["body"]["alert"]["alert_id"] for x in out["results"] if x["body"]["audit"]["selected"]]
    assert len(audits) >= 2
    post(f"/v1/alerts/{audits[0]}/resolve", {"resolution": "CONFIRMED_FRAUD", "analyst": "aud"})
    audit = client.get("/v1/feedback/summary").json()["audit"]
    est = audit["estimate"]
    assert audit["complete"] is False and est["complete"] is False
    assert [est[k] for k in ("estimate", "variance", "se", "ci95_normal")] == [None] * 4
    assert (est["n_audited"], est["n_found"]) == (1, 1) and est["cp_upper_95"] > 0
    assert [(s["estimate"], s["n_population"]) for s in est["strata"]] == [(None, n_allow)]
    for alert_id in audits[1:]:
        post(f"/v1/alerts/{alert_id}/resolve", {"resolution": "FALSE_POSITIVE", "analyst": "aud"})
    audit = client.get("/v1/feedback/summary").json()["audit"]
    est = audit["estimate"]
    assert audit["complete"] is True and est["complete"] is True
    assert est["estimate"] == pytest.approx(1 / pi) and est["se"] == pytest.approx((1 - pi) ** 0.5 / pi)
    [stratum] = est["strata"]
    assert (stratum["pi"], stratum["n_population"], stratum["n_audited"]) == (pi, n_allow, len(audits))
    assert stratum["estimate"] == est["estimate"]
