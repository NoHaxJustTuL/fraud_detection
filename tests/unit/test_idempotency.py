"""Idempotency: (run_id, transaction_id) keys, exact payload fingerprints, conflicts and per-run scope."""

from __future__ import annotations

import pytest

from fraudrt.serving.errors import IdempotencyConflict
from fraudrt.serving.idempotency import IdempotencyStore, payload_hash
from fraudrt.serving.schemas import TransactionIn


def tx(**overrides) -> TransactionIn:
    b = {"transaction_id": "T-1", "event_time": 1_769_385_600.0, "amount": 12.5}
    b.update({f"v{i}": 0.5 for i in range(1, 29)})
    b.update(overrides)
    return TransactionIn(**b)


def test_payload_hash_is_exact():
    base = payload_hash(tx())
    assert payload_hash(tx()) == base
    assert payload_hash(tx(amount=12.5)) == base and payload_hash(tx(amount=5)) == payload_hash(tx(amount=5.0))
    changed = [tx(transaction_id="T-2"), tx(event_time=1_769_385_601.0), tx(amount=12.500000000000002), tx(v28=0.25)]
    assert len({payload_hash(t) for t in changed} | {base}) == 5
    assert payload_hash(tx(v1=0.0)) != payload_hash(tx(v1=-0.0))


def test_store_rules():
    store = IdempotencyStore()
    store.reset("run-1")
    h = payload_hash(tx())
    assert store.lookup("run-1", "T-1", h) is None
    body = {"transaction_id": "T-1", "risk": 0.1, "cached": False}
    store.put("run-1", "T-1", h, body)
    hit = store.lookup("run-1", "T-1", h)
    assert hit == {**body, "cached": True} and body["cached"] is False  # the stored body is not mutated
    with pytest.raises(IdempotencyConflict) as exc:
        store.lookup("run-1", "T-1", payload_hash(tx(amount=1.0)))
    assert exc.value.status_code == 409 and "different payload" in exc.value.detail
    assert store.lookup("run-2", "T-1", h) is None  # the key includes the run
    assert len(store) == 1
    store.reset("run-2")
    assert len(store) == 0 and store.run_id == "run-2" and store.lookup("run-1", "T-1", h) is None
