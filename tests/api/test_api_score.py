"""POST /v1/score: input layer 1 (422), layer 2 (OOD), idempotency, fail-closed, response contract."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from fraudrt.data.fixtures import fixture_payloads
from fraudrt.serving.alerts import KIND_MODEL, KIND_OOD

FIXTURE = Path(__file__).resolve().parents[1] / "fixtures" / "zenodo_v5_extras.csv"
BODY_KEYS = {
    "transaction_id", "decision", "model_decision", "risk", "raw_score", "thresholds", "reasons", "ood", "alert",
    "audit", "model_id", "run_id", "decided_at", "service_time_ms", "cached",
}
TX_EVENT_KEYS = {
    "transaction_id", "run_id", "event_time", "amount", "risk", "decision", "model_decision", "ood_flags", "audit",
    "alert_id", "decided_at", "service_time_ms",
}
H = {"Content-Type": "application/json"}


def _assert_sanitized(detail: list) -> None:
    assert detail, "422 body must list the errors"
    for err in detail:
        assert set(err) == {"loc", "msg", "type"}, err


def test_score_response_and_side_effects(client, post, make_tx, ctx, writer, hub, monitor):
    body = make_tx(0)
    r = post("/v1/score", body)
    assert r.status_code == 200
    out = r.json()
    assert set(out) == BODY_KEYS
    assert out["transaction_id"] == body["transaction_id"] and out["cached"] is False
    assert out["run_id"] == ctx.runs.current.run_id and out["model_id"] == ctx.registry.active.model_id
    assert out["decision"] in ("ALLOW", "REVIEW", "BLOCK") and 0.0 <= out["risk"] <= 1.0
    assert set(out["thresholds"]) == {"t_block", "t_review"}
    assert set(out["ood"]) == {"flags", "features"} and set(out["audit"]) == {"selected", "weight"}
    assert 0.0 < out["service_time_ms"] < 1000.0
    [row] = writer.rows("scored_tx")
    assert row["transaction_id"] == body["transaction_id"] and row["risk"] == out["risk"] and row["batch"] == 0
    [tx] = hub.of("tx")
    assert set(tx) == TX_EVENT_KEYS and tx["risk"] == out["risk"]
    [obs] = monitor.observations
    assert obs["batch"] is False and len(obs["p"]) == 1 and obs["X"].shape == (1, 29)


@pytest.mark.parametrize("token", ["NaN", "Infinity", "-Infinity"])
def test_non_finite_json_gives_422_not_500(client, make_tx, writer, hub, token):
    text = json.dumps(make_tx(1, v4=float(token)))  # json.dumps writes NaN / Infinity / -Infinity tokens
    assert f'"v4": {token}' in text
    r = client.post("/v1/score", content=text, headers=H)
    assert r.status_code == 422, r.text
    detail = r.json()["detail"]
    _assert_sanitized(detail)
    assert any(err["loc"] == ["body", "v4"] and err["type"] == "finite_number" for err in detail)
    assert writer.rows("scored_tx") == []
    [rej] = writer.rows("rejected_requests")
    assert rej["path"] == "/v1/score" and rej["transaction_id"] == make_tx(1)["transaction_id"]
    [event] = hub.of("rejected")
    assert event["errors"] == detail


@pytest.mark.parametrize(
    "overrides, err_type",
    [
        ({"fraud_probability": 0.9}, "extra_forbidden"),
        ({"label": 1}, "extra_forbidden"),
        ({"amount": True}, "float_type"),
        ({"v3": "1.5"}, "float_type"),
        ({"transaction_id": "has space"}, "string_pattern_mismatch"),
        ({"transaction_id": "x" * 65}, "string_pattern_mismatch"),
        ({"transaction_id": "abc\n"}, "string_pattern_mismatch"),
        ({"transaction_id": 123}, "string_type"),
        ({"event_time": 1.0}, "greater_than_equal"),
        ({"event_time": 4_102_444_801.0}, "less_than_equal"),
        ({"amount": -0.01}, "greater_than_equal"),
        ({"amount": 1e7 + 1}, "less_than_equal"),
        ({"v28": 1000.5}, "less_than_equal"),
        ({"v1": -1001}, "greater_than_equal"),
    ],
)
def test_invalid_inputs_give_422(client, post, make_tx, writer, overrides, err_type):
    r = post("/v1/score", make_tx(2, **overrides))
    assert r.status_code == 422, r.text
    detail = r.json()["detail"]
    _assert_sanitized(detail)
    assert err_type in {e["type"] for e in detail}
    assert writer.rows("scored_tx") == [] and len(writer.rows("rejected_requests")) == 1


def test_missing_field_and_malformed_json(client, post, make_tx):
    body = make_tx(3)
    del body["v17"]
    r = post("/v1/score", body)
    assert r.status_code == 422 and {"loc": ["body", "v17"], "msg": "Field required", "type": "missing"} in r.json()["detail"]
    r = client.post("/v1/score", content='{"transaction_id": "a", ', headers=H)
    assert r.status_code == 422
    _assert_sanitized(r.json()["detail"])


def test_integers_are_accepted_for_floats(client, post, make_tx):
    body = make_tx(4, amount=12, v1=0, event_time=1_769_400_000)
    r = post("/v1/score", body)
    assert r.status_code == 200, r.text


def test_v5_fixture_as_is_is_432_x_422(client, post, writer):
    payloads = fixture_payloads(FIXTURE)
    assert len(payloads) == 432
    statuses = [post("/v1/score", p).status_code for p in payloads]
    assert statuses == [422] * 432
    assert writer.rows("scored_tx") == [] and len(writer.rows("rejected_requests")) == 432
    r = post("/v1/score/batch", {"items": payloads})
    assert r.status_code == 200
    assert [x["status"] for x in r.json()["results"]] == [422] * 432
    assert writer.rows("scored_tx") == []


def test_resend_is_cached_with_no_side_effects(client, post, make_tx, ctx, offline, writer, hub, monitor):
    i = offline.first("BLOCK")  # an alerting row, so a repeat could wrongly create a second alert
    first = post("/v1/score", make_tx(i)).json()
    assert first["alert"] is not None
    n_ops, n_events, n_obs = len(writer.ops), len(hub.events), len(monitor.observations)
    n_alerts = len(ctx.alerts.list_alerts())
    again = post("/v1/score", make_tx(i))
    assert again.status_code == 200
    second = again.json()
    assert second["cached"] is True
    assert {**second, "cached": False} == first
    assert (len(writer.ops), len(hub.events), len(monitor.observations)) == (n_ops, n_events, n_obs)
    assert len(ctx.alerts.list_alerts()) == n_alerts


def test_changed_payload_is_409(client, post, make_tx, writer):
    assert post("/v1/score", make_tx(5)).status_code == 200
    n_ops = len(writer.ops)
    r = post("/v1/score", make_tx(5, amount=make_tx(5)["amount"] + 1.0))
    assert r.status_code == 409 and "different payload" in r.json()["detail"]
    assert len(writer.ops) == n_ops


def test_zero_padded_row_is_ood_review(client, post, make_tx, offline):
    i = int(np.argmin(offline.p))  # the most clearly legitimate row
    r = post("/v1/score", make_tx(i, v1=0.0, v2=0.0, v3=0.0))
    out = r.json()
    assert r.status_code == 200 and out["decision"] == "REVIEW"
    assert out["ood"]["flags"] == ["ZERO_PADDED"]
    assert out["alert"]["kind"] == (KIND_OOD if out["model_decision"] == "ALLOW" else KIND_MODEL)
    assert out["reasons"], "OOD rows get reasons"


def test_out_of_range_row_is_ood_review(client, post, make_tx, offline, hub):
    i = int(np.argmin(offline.p))
    r = post("/v1/score", make_tx(i, v5=900.0))
    out = r.json()
    assert out["decision"] in ("REVIEW", "BLOCK")
    assert out["ood"] == {"flags": ["RANGE"], "features": ["v5"]}
    if out["model_decision"] == "ALLOW":
        assert out["decision"] == "REVIEW" and out["alert"]["kind"] == KIND_OOD
    [alert] = hub.of("alert")
    assert alert["ood_flags"] == ["RANGE"] and alert["transaction_id"] == out["transaction_id"]


def test_block_row_creates_model_alert_with_reasons(client, post, make_tx, offline, hub, writer):
    i = offline.first("BLOCK")
    out = post("/v1/score", make_tx(i)).json()
    assert out["decision"] == "BLOCK" and out["alert"]["kind"] == KIND_MODEL and out["alert"]["state"] == "NEW"
    assert 1 <= len(out["reasons"]) <= 3
    assert set(out["reasons"][0]) == {"feature", "value", "contribution", "percentile", "text"}
    [alert] = hub.of("alert")
    assert alert["alert_id"] == out["alert"]["alert_id"] and alert["decided_at"] == out["decided_at"]
    [row] = writer.rows("alerts", op="insert")
    assert row["alert_id"] == alert["alert_id"] and json.loads(row["reasons"]) == out["reasons"]


def test_allow_rows_skip_reasons(client, post, make_tx, offline):
    i = int(np.argmin(offline.p))
    out = post("/v1/score", make_tx(i)).json()
    if not out["audit"]["selected"]:
        assert out["decision"] == "ALLOW" and out["reasons"] == [] and out["alert"] is None


def test_many_unknown_keys_give_a_bounded_422(client, post, make_tx, writer, hub):
    r = post("/v1/score", {**make_tx(0), **{f"k{i}": 1 for i in range(10_000)}})
    assert r.status_code == 422 and len(r.json()["detail"]) == 50
    [row] = writer.rows("rejected_requests")
    assert row["n_errors"] == 10_000 and len(json.loads(row["errors"])) == 50
    assert len(hub.of("rejected")[0]["errors"]) == 50


def test_writer_not_accepting_fails_closed(client, post, make_tx, writer, hub):
    writer.accepting = False
    r = post("/v1/score", make_tx(6))
    assert r.status_code == 503 and "writer" in r.json()["detail"]
    assert writer.rows("scored_tx") == [] and hub.of("tx") == []
    r = post("/v1/score/batch", {"items": [make_tx(7)]})
    assert r.status_code == 503
    assert [b["code"] for b in hub.of("banner") if b["active"]] == ["WRITER"]
    writer.accepting = True
    assert post("/v1/score", make_tx(6)).status_code == 200


def test_no_model_gives_503(make_app, make_tx, monitor, hub):
    app = make_app(model_ref="missing-latest")
    with TestClient(app) as c:
        assert c.get("/readyz").status_code == 503
        r = c.post("/v1/score", content=json.dumps(make_tx(0)), headers=H)
        assert r.status_code == 503 and r.json() == {"detail": "no model loaded"}
        r = c.post("/v1/score/batch", content=json.dumps({"items": [make_tx(0)]}), headers=H)
        assert r.status_code == 503 and r.json() == {"detail": "no model loaded"}
        run_id = app.state.ctx.runs.current.run_id
        assert monitor.resets == [{"run_id": run_id, "model_id": None, "reason": "run_start"}]  # KPIs per run anyway
        snap = hub.snapshot_provider()
        assert snap["model"] is None and snap["run"]["run_id"] == run_id
        # recovery: activating a model makes the service ready, in the same run
        assert c.post("/v1/models/synthetic-latest/activate").json()["changed"] is True
        assert monitor.resets[-1]["reason"] == "model_activate" and hub.of("model")[-1]["prev_model_id"] is None
        assert c.get("/readyz").status_code == 200
        body = c.post("/v1/score", content=json.dumps(make_tx(0)), headers=H).json()
        assert body["run_id"] == run_id and body["model_id"].startswith("synthetic-lgbm-")


def test_single_request_latency_sanity(client, post, make_tx):
    times = []
    for i in range(300):
        r = post("/v1/score", make_tx(i))
        assert r.status_code == 200
        times.append(r.json()["service_time_ms"])
    p95 = float(np.percentile(times, 95))
    assert p95 < 5.0, f"service p95 {p95:.3f} ms on the synthetic model"
