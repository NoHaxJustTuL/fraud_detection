"""Reason texts: every stated percentage must be true of the legitimate training rows."""

from __future__ import annotations

import re

import numpy as np
import pytest

from fraudrt.explain import REASON_LEVELS, percentile_of, phrase, top_reasons
from fraudrt.features import RAW_INPUTS
from fraudrt.modeling.artifact import reason_reference


def _text(value: float, q: np.ndarray) -> str:
    return phrase("x", value, percentile_of(value, list(REASON_LEVELS), list(q)), q[0], q[-1])


def test_every_is_reserved_for_values_outside_the_training_range():
    x = np.concatenate([np.zeros(50), np.linspace(0.01, 100.0, 9950)])  # like amount: many exact zeros
    q = np.quantile(x, REASON_LEVELS)
    assert _text(-0.1, q) == "x = -0.1, lower than every legitimate training transaction"
    assert _text(100.1, q) == "x = 100.1, higher than every legitimate training transaction"
    assert _text(0.0, q) == "x = 0, equal to the lowest legitimate training value"
    assert _text(100.0, q) == "x = 100, equal to the highest legitimate training value"


def test_percentages_are_true_and_never_100():
    x = np.sort(np.random.default_rng(0).standard_t(4, 50_000))
    q = np.quantile(x, REASON_LEVELS)
    for value in np.concatenate([x[1:40], x[-40:-1], np.linspace(-4, 4, 400)]):
        text = _text(float(value), q)
        m = re.fullmatch(r"x = \S+, (lower|higher) than ([\d.]+)% of legitimate transactions", text)
        assert m and float(m[2]) <= 99.9, text
        true = np.mean(x > value) if m[1] == "lower" else np.mean(x < value)
        assert true >= 0.49 and abs(float(m[2]) - 100 * true) < 1.0, (text, true)


def test_top_reasons_use_the_raw_amount_and_positive_contributions_only():
    rng = np.random.default_rng(1)
    raw = rng.normal(size=(5000, len(RAW_INPUTS)))
    raw[:, -1] = np.abs(raw[:, -1])
    ref = reason_reference(raw, REASON_LEVELS)
    row = np.zeros(29)
    row[-1] = 50.0  # amount
    c = np.zeros(30)
    c[28], c[3], c[4], c[29] = 2.0, 1.0, -5.0, 9.0  # log1p_amount, v4, v5 (negative), bias
    out = top_reasons(c, row, ref)
    assert [r["feature"] for r in out] == ["amount", "v4"] and out[0]["value"] == 50.0
    assert out[0]["text"] == "amount = 50, higher than every legitimate training transaction"
    assert out[1]["percentile"] == pytest.approx(0.5, abs=0.03)
