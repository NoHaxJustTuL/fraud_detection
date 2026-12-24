"""POST /v1/score/batch: per-item statuses, 413, in-batch idempotency, order and bit-exactness."""

from __future__ import annotations

import numpy as np


def test_good_and_nan_items_give_200_and_422(client, post, make_tx, writer, hub):
    r = post("/v1/score/batch", {"items": [make_tx(0), make_tx(1, v2=float("nan"))]})
    assert r.status_code == 200
    out = r.json()
    assert set(out) == {"run_id", "n", "results", "service_time_ms"} and out["n"] == 2
    assert [x["status"] for x in out["results"]] == [200, 422]
    assert out["results"][0]["body"]["transaction_id"] == make_tx(0)["transaction_id"]
    detail = out["results"][1]["detail"]
    assert all(set(e) == {"loc", "msg", "type"} for e in detail)
    assert {"loc": ["v2"], "msg": "Input should be a finite number", "type": "finite_number"} in detail
    assert len(writer.rows("scored_tx")) == 1 and len(writer.rows("rejected_requests")) == 1
    assert hub.of("rejected")[0]["transaction_id"] == make_tx(1)["transaction_id"]


def test_mixed_invalid_items(client, post, make_tx):
    items = [make_tx(0, extra=1), 42, "x", None, {"transaction_id": "a b"}, make_tx(1, amount=True), make_tx(2)]
    out = post("/v1/score/batch", {"items": items}).json()
    assert [x["status"] for x in out["results"]] == [422] * 6 + [200]


def test_more_than_500_items_is_413(client, post, make_tx, writer):
    r = post("/v1/score/batch", {"items": [make_tx(i) for i in range(501)]})
    assert r.status_code == 413 and "500" in r.json()["detail"]
    assert writer.rows("scored_tx") == []
    r = post("/v1/score/batch", {"items": [make_tx(i) for i in range(500)]})
    assert r.status_code == 200 and [x["status"] for x in r.json()["results"]] == [200] * 500


def test_bad_batch_envelope_is_422(client, post, make_tx):
    assert post("/v1/score/batch", {"items": make_tx(0)}).status_code == 422
    assert post("/v1/score/batch", {"items": [], "extra": 1}).status_code == 422
    assert post("/v1/score/batch", [make_tx(0)]).status_code == 422
    r = post("/v1/score/batch", {"items": []})
    assert r.status_code == 200 and r.json()["results"] == []


def test_order_preserved_and_batch_equals_single(client, post, make_tx, offline, monitor, writer):
    idx = list(dict.fromkeys([offline.first("BLOCK"), 30, offline.first("REVIEW"), 10, 0, 7]))  # distinct rows
    batch = post("/v1/score/batch", {"items": [make_tx(i) for i in idx]}).json()
    bodies = [x["body"] for x in batch["results"]]
    assert [b["transaction_id"] for b in bodies] == [make_tx(i)["transaction_id"] for i in idx]
    assert all(b["service_time_ms"] > 0 for b in bodies)
    obs = monitor.observations[-1]
    assert obs["batch"] is True and len(obs["p"]) == len(idx)
    assert obs["n_alerts"] == sum(b["decision"] != "ALLOW" for b in bodies)
    assert {r["batch"] for r in writer.rows("scored_tx")} == {1}
    # the same rows scored one by one in a fresh run are bit-identical
    assert post("/v1/runs", {"kind": "manual"}).status_code == 201
    for i, b in zip(idx, bodies):
        single = post("/v1/score", make_tx(i)).json()
        for key in ("raw_score", "risk", "decision", "model_decision", "ood", "thresholds"):
            assert single[key] == b[key], (i, key)
        # audit selection hashes the run_id, and audited ALLOW rows get reasons: compare like with like
        if single["audit"]["selected"] == b["audit"]["selected"]:
            assert single["reasons"] == b["reasons"], i
        assert single["audit"]["selected"] == (single["alert"] is not None and single["alert"]["kind"] == "AUDIT")


def test_duplicates_inside_a_batch(client, post, make_tx, ctx, hub, writer):
    a, a_changed, b = make_tx(4), make_tx(4, v9=1.25), make_tx(5)
    out = post("/v1/score/batch", {"items": [a, b, a, a_changed]}).json()
    statuses = [x["status"] for x in out["results"]]
    assert statuses == [200, 200, 200, 409]
    first, repeat = out["results"][0]["body"], out["results"][2]["body"]
    assert first["cached"] is False and repeat["cached"] is True
    assert {**repeat, "cached": False} == first
    assert "different payload" in out["results"][3]["detail"]
    assert len(writer.rows("scored_tx")) == 2 and len(hub.of("tx")) == 2
    # across requests: the batch's items are cached for single requests too
    again = post("/v1/score", a).json()
    assert again["cached"] is True and again["risk"] == first["risk"]
    assert post("/v1/score", a_changed).status_code == 409


def test_batch_amortized_time_is_small(client, post, make_tx):
    out = post("/v1/score/batch", {"items": [make_tx(i) for i in range(200)]}).json()
    per_tx = [x["body"]["service_time_ms"] for x in out["results"]]
    assert len(set(per_tx)) == 1, "every item carries the batch's amortized time"
    assert per_tx[0] * 200 <= out["service_time_ms"] + 1e-9
    assert float(np.median(per_tx)) < 1.0


def test_batch_time_is_spread_over_cached_and_rejected_items_too(client, post, make_tx, monitor):
    old = [make_tx(i) for i in range(98)]
    post("/v1/score/batch", {"items": old})
    out = post("/v1/score/batch", {"items": [*old, {"transaction_id": "bad"}, make_tx(98)]}).json()
    new = out["results"][-1]["body"]
    assert new["cached"] is False and 0 < new["service_time_ms"] * 100 <= out["service_time_ms"] + 1e-9
    assert monitor.observations[-1]["service_ms_total"] == new["service_time_ms"]  # one new row: one share
