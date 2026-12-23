"""v5 fixture behaviour against the trained Zenodo model (``pytest -m data``).

* as-is: all 432 rows are 422 (event_time is seconds since 0, not an epoch in 2000-2100);
* with event_time repaired into January 2026: 422 rows are still 422 (|v| > 1000), the v2 = v3 = 181
  PaySim row is scored but OOD (RANGE + ZERO_PADDED) -> REVIEW, and the 9 rounded copies of ULB row 0
  score normally as ALLOW. Their "fraud" label is never counted as a miss: they are copies of a ULB row,
  not Zenodo traffic;
* no other row is ever a 200 ALLOW without an OOD flag.
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import pytest
from fakes import RecordingHub, RecordingMonitor, RecordingWriter
from fastapi.testclient import TestClient

from helpers import require_model
from fraudrt.data.fixtures import fixture_payloads, load_fixture
from fraudrt.serving.app import create_app

pytestmark = pytest.mark.data

FIXTURE = Path(__file__).resolve().parents[1] / "fixtures" / "zenodo_v5_extras.csv"
H = {"Content-Type": "application/json"}


@pytest.fixture
def zenodo_client(project_config):
    require_model(project_config, "zenodo_v7-latest")
    app = create_app(project_config, model_ref="zenodo_v7-latest", writer=RecordingWriter(), hub=RecordingHub(),
                     monitor=RecordingMonitor(), start_background=False, replay=None)
    with TestClient(app) as client:
        assert app.state.ctx.registry.active.dataset == "zenodo_v7"
        yield client


@pytest.fixture(scope="module")
def ulb_copy_ids() -> set[str]:
    df = load_fixture(FIXTURE)
    return set(df.loc[~df["transaction_id"].str.startswith("txn_"), "transaction_id"])


def score_all(client: TestClient, payloads: list[dict], mode: str) -> list[dict]:
    """[{"status", "body"|"detail"}] per payload, through single requests or one batch."""
    if mode == "batch":
        r = client.post("/v1/score/batch", content=json.dumps({"items": payloads}), headers=H)
        assert r.status_code == 200
        return r.json()["results"]
    out = []
    for p in payloads:
        r = client.post("/v1/score", content=json.dumps(p), headers=H)
        data = r.json()
        out.append({"status": 200, "body": data} if r.status_code == 200 else {"status": r.status_code, "detail": data["detail"]})
    return out


@pytest.mark.parametrize("mode", ["single", "batch"])
def test_fixture_as_is_is_all_422(zenodo_client, mode):
    results = score_all(zenodo_client, fixture_payloads(FIXTURE), mode)
    assert len(results) == 432 and Counter(r["status"] for r in results) == {422: 432}


@pytest.mark.parametrize("mode", ["single", "batch"])
def test_repaired_fixture(zenodo_client, ulb_copy_ids, mode):
    payloads = fixture_payloads(FIXTURE, repaired=True)
    results = score_all(zenodo_client, payloads, mode)
    assert Counter(r["status"] for r in results) == {422: 422, 200: 10}
    for p, r in zip(payloads, results):
        if r["status"] == 422:
            assert any(e["type"] in ("less_than_equal", "greater_than_equal") and e["loc"][-1].startswith("v") for e in r["detail"])
    scored = [r["body"] for r in results if r["status"] == 200]
    ood = [b for b in scored if b["ood"]["flags"]]
    assert len(ood) == 1
    [row] = ood
    assert row["decision"] == "REVIEW" and set(row["ood"]["flags"]) == {"RANGE", "ZERO_PADDED"}
    assert row["alert"]["kind"] == "OOD" and row["model_decision"] == "ALLOW"
    allowed = [b for b in scored if b["decision"] == "ALLOW"]
    assert {b["transaction_id"] for b in allowed} == ulb_copy_ids and len(allowed) == 9
    # no row other than the 9 ULB copies is ever a 200 ALLOW without an OOD flag
    assert all(b["transaction_id"] in ulb_copy_ids for b in scored if b["decision"] == "ALLOW" and not b["ood"]["flags"])
