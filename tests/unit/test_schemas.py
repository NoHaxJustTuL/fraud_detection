"""Input layer 1: the strict TransactionIn schema and sanitize()."""

from __future__ import annotations

import json
import math

import pytest
from pydantic import ValidationError

from fraudrt.serving.errors import MAX_ERRORS, MAX_LOC_LEN, sanitize
from fraudrt.serving.schemas import (
    EVENT_TIME_MAX,
    EVENT_TIME_MIN,
    TRANSACTION_ADAPTER,
    ResolveIn,
    RunIn,
    TransactionIn,
)


def body(**overrides) -> dict:
    b = {"transaction_id": "ULB-000123", "event_time": 1_769_385_600.0, "amount": 12.5}
    b.update({f"v{i}": 0.1 * i for i in range(1, 29)})
    b.update(overrides)
    return b


@pytest.mark.parametrize("tid", ["ULB-000123", "f3a9c0d1e2b4a59", "txn_1776065445136_4", "d414da96", "a.b:c-d_e", "x" * 64])
def test_accepted_ids(tid):
    assert TransactionIn(**body(transaction_id=tid)).transaction_id == tid


@pytest.mark.parametrize("tid", ["", "x" * 65, "has space", "abc\n", "ä", "a/b", "a#b"])
def test_rejected_ids(tid):
    with pytest.raises(ValidationError):
        TransactionIn(**body(transaction_id=tid))


def test_bounds_are_inclusive():
    TransactionIn(**body(amount=0.0, v1=-1000.0, v28=1000.0, event_time=EVENT_TIME_MIN))
    TransactionIn(**body(amount=1e7, event_time=EVENT_TIME_MAX))
    for bad in ({"amount": -1e-9}, {"amount": 1e7 * (1 + 1e-12)}, {"v5": 1000.0001}, {"event_time": EVENT_TIME_MIN - 1}):
        with pytest.raises(ValidationError):
            TransactionIn(**body(**bad))


def test_strict_types_and_frozen():
    tx = TRANSACTION_ADAPTER.validate_python(body(amount=5, v1=0))
    assert isinstance(tx.amount, float) and tx.amount == 5.0 and isinstance(tx.v1, float)
    for bad in ({"amount": True}, {"v1": "0.5"}, {"v2": None}, {"event_time": [1]}):
        with pytest.raises(ValidationError):
            TRANSACTION_ADAPTER.validate_python(body(**bad))
    with pytest.raises(ValidationError):
        tx.amount = 3.0


@pytest.mark.parametrize("value", [math.nan, math.inf, -math.inf])
def test_non_finite_rejected_and_sanitized(value):
    with pytest.raises(ValidationError) as exc:
        TRANSACTION_ADAPTER.validate_python(body(v7=value, extra_field=value))
    raw = exc.value.errors()
    assert any("input" in e for e in raw)  # pydantic echoes the NaN back ...
    clean = sanitize(raw)
    assert {e["type"] for e in clean} == {"finite_number", "extra_forbidden"}
    assert all(set(e) == {"loc", "msg", "type"} for e in clean)
    json.dumps(clean, allow_nan=False)  # ... sanitize() never does


def test_sanitize_normalizes_loc_and_truncates():
    out = sanitize([{"loc": ("body", 3, True, None), "msg": "m" * 1000, "type": "t", "ctx": {"x": math.nan}, "url": "u"}])
    assert out == [{"loc": ["body", 3, "True", "None"], "msg": "m" * 300, "type": "t"}]


def test_sanitize_caps_errors_and_client_chosen_keys():
    out = sanitize({"loc": ("body", f"{i}-" + "k" * 1000), "msg": "m", "type": "t"} for i in range(10_000))
    assert len(out) == MAX_ERRORS == 50 and all(len(e["loc"][1]) == MAX_LOC_LEN for e in out)


def test_other_bodies():
    with pytest.raises(ValidationError):
        ResolveIn(resolution="ESCALATE", analyst="a")
    with pytest.raises(ValidationError):
        ResolveIn(resolution="FALSE_POSITIVE", analyst="")
    assert RunIn().kind == "manual"
    with pytest.raises(ValidationError):
        RunIn(speed=math.inf)
