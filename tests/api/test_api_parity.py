"""Online = offline, bit-exact: API scores equal booster.predict + Platt on the same rows (single and batch)."""

from __future__ import annotations

import numpy as np

from fraudrt.modeling.calibration import Platt

N_SINGLE = 300


def test_single_requests_match_offline_bit_exactly(client, post, make_tx, offline):
    raw, risk, decisions, model_decisions = [], [], [], []
    for i in range(N_SINGLE):
        out = post("/v1/score", make_tx(i)).json()
        raw.append(out["raw_score"])
        risk.append(out["risk"])
        decisions.append(out["decision"])
        model_decisions.append(out["model_decision"])
    assert np.array_equal(np.array(raw), offline.raw_score[:N_SINGLE])
    assert np.array_equal(np.array(risk), offline.p[:N_SINGLE])
    assert decisions == list(offline.decision[:N_SINGLE])
    assert model_decisions == list(offline.model_decision[:N_SINGLE])


def test_batches_match_offline_bit_exactly(client, post, make_tx, offline, test_rows):
    n = len(test_rows)
    raw, risk, decisions = [], [], []
    for start in range(0, n, 500):
        items = [make_tx(i) for i in range(start, min(start + 500, n))]
        out = post("/v1/score/batch", {"items": items}).json()
        assert {x["status"] for x in out["results"]} == {200}
        for x in out["results"]:
            raw.append(x["body"]["raw_score"])
            risk.append(x["body"]["risk"])
            decisions.append(x["body"]["decision"])
    assert len(raw) == n
    assert np.array_equal(np.array(raw), offline.raw_score)
    assert np.array_equal(np.array(risk), offline.p)
    assert decisions == list(offline.decision)


def test_vectorized_platt_on_one_row_equals_full_vector(offline):
    """The single path calls Platt on a 1-element array; it must equal the offline full-vector call."""
    platt = Platt.from_dict(offline.artifact.metadata["calibration"])
    one_by_one = np.array([platt(offline.raw_score[i : i + 1])[0] for i in range(len(offline.raw_score))])
    assert np.array_equal(one_by_one, offline.p)
