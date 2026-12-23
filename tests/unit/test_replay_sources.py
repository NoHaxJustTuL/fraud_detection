"""Replay sources: split / day / start+limit selection, payloads without labels."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from helpers import SYNTH_DT, SYNTH_T0, require_processed

from fraudrt.features import RAW_INPUTS, V_COLS
from fraudrt.replay.sources import load_source, processed_loader, select_frame
from fraudrt.serving.schemas import TransactionIn

DAY_S = 86_400


def test_split_and_slices(synthetic_frame: pd.DataFrame):
    test = synthetic_frame[synthetic_frame.split == "test"]
    src = select_frame(synthetic_frame, dataset="synthetic", split="test")
    assert len(src) == len(test) == src.selection_size and src.n_frauds == int(test.label.sum())
    assert src.transaction_id == list(test.transaction_id) and np.all(np.diff(src.event_time) >= 0)

    sl = select_frame(synthetic_frame, dataset="synthetic", split="test", start=100, limit=50)
    assert len(sl) == 50 and sl.selection_size == len(test)
    assert sl.transaction_id == list(test.transaction_id.iloc[100:150])
    tail = select_frame(synthetic_frame, dataset="synthetic", split="test", start=len(test) - 5, limit=100)
    assert len(tail) == 5
    assert len(select_frame(synthetic_frame, dataset="synthetic", split=None)) == len(synthetic_frame)
    for kwargs in ({"start": len(test)}, {"start": -1}, {"limit": 0}):
        with pytest.raises(ValueError):
            select_frame(synthetic_frame, dataset="synthetic", split="test", **kwargs)


def test_day_selection(synthetic_frame: pd.DataFrame):
    # synthetic rows start at 2026-01-26T00:00Z, one every 10 s: 8,640 per day, so all 6,000 fall on Jan 26
    src = select_frame(synthetic_frame, dataset="synthetic", split="val", day="2026-01-26")
    assert len(src) == int((synthetic_frame.split == "val").sum())
    assert SYNTH_T0 <= src.event_time[0] and src.event_time[-1] < SYNTH_T0 + DAY_S
    shifted = synthetic_frame.assign(event_time=SYNTH_T0 - DAY_S / 2 + SYNTH_DT * np.arange(len(synthetic_frame)))
    jan25 = select_frame(shifted, dataset="synthetic", split=None, day="2026-01-25")
    assert len(jan25) == DAY_S / 2 / SYNTH_DT and jan25.event_time[-1] < SYNTH_T0
    with pytest.raises(ValueError, match="no transactions of the test split of synthetic on 2026-02-01"):
        select_frame(synthetic_frame, dataset="synthetic", split="test", day="2026-02-01")


def test_payloads_carry_inputs_only(synthetic_frame: pd.DataFrame):
    src = select_frame(synthetic_frame, dataset="synthetic", split="test", limit=20)
    row = synthetic_frame[synthetic_frame.split == "test"].iloc[3]
    body = src.payload(3)
    assert set(body) == {"transaction_id", "event_time", "amount", *V_COLS}
    assert "label" not in body and body["transaction_id"] == row.transaction_id
    assert body["event_time"] == row.event_time and all(body[c] == row[c] for c in RAW_INPUTS)
    assert all(type(v) is float for k, v in body.items() if k != "transaction_id")
    TransactionIn.model_validate(body)  # a valid API request as-is
    assert [p["transaction_id"] for p in src.payloads(18, 99)] == src.transaction_id[18:20]
    assert src.label(3) == int(row.label) and src.index_of(row.transaction_id) == 3
    assert src.describe()["rows"] == 20


@pytest.mark.data
def test_zenodo_e2e_day(project_config):
    require_processed(project_config, "zenodo_v7")
    src = load_source(processed_loader(project_config), dataset="zenodo_v7", split="test", day="2026-01-26")
    assert len(src) == 1900 and src.n_frauds == 8
