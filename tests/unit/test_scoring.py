"""ScoringService without HTTP: pipeline semantics, flagged-only explanations, alert kinds, fail-closed."""

from __future__ import annotations

import dataclasses
import time
from types import SimpleNamespace

import numpy as np
import pytest
from fakes import RecordingHub, RecordingMonitor, RecordingWriter

from fraudrt.config import load_config
from fraudrt.features import V_COLS, build_features
from fraudrt.modeling.artifact import load_artifact
from fraudrt.modeling.calibration import Platt
from fraudrt.modeling.policy import Policy
from fraudrt.serving.alerts import AlertManager
from fraudrt.serving.errors import IdempotencyConflict, ServiceUnavailable
from fraudrt.serving.idempotency import IdempotencyStore
from fraudrt.serving.registry import ModelRegistry
from fraudrt.serving.runs import RunManager
from fraudrt.serving.schemas import TransactionIn
from fraudrt.serving.scoring import ScoringService


class CountingBooster:
    """Wraps a Booster and records how many rows each pred_contrib call explains."""

    def __init__(self, booster) -> None:
        self.booster = booster
        self.contrib_rows: list[int] = []

    def predict(self, X, **kwargs):
        if kwargs.get("pred_contrib"):
            self.contrib_rows.append(len(X))
        return self.booster.predict(X, **kwargs)

    def num_trees(self) -> int:
        return self.booster.num_trees()


@pytest.fixture
def env(synthetic_models_dir):
    registry = ModelRegistry(synthetic_models_dir, load_config().audit)
    model, _ = registry.activate("synthetic-latest")
    counting = CountingBooster(model.booster)
    registry.active = dataclasses.replace(model, booster=counting)
    runs = RunManager("boot")
    run, _ = runs.open(kind="test", dataset=None, split=None, speed=None, label=None, model_id=model.model_id)
    idem = IdempotencyStore()
    idem.reset(run.run_id)
    writer, hub, monitor = RecordingWriter(), RecordingHub(), RecordingMonitor()
    alerts = AlertManager(writer=writer, hub=hub, runs=runs, boot_id="boot")
    svc = ScoringService(registry=registry, runs=runs, idempotency=idem, alerts=alerts, hub=hub, monitor=monitor, writer=writer)
    return SimpleNamespace(svc=svc, registry=registry, runs=runs, run=run, writer=writer, hub=hub, monitor=monitor,
                           alerts=alerts, booster=counting, model=registry.active)


@pytest.fixture(scope="module")
def test_rows(synthetic_frame):
    return synthetic_frame[synthetic_frame.split == "test"].reset_index(drop=True)


@pytest.fixture(scope="module")
def offline(synthetic_artifact_path, test_rows):
    """Offline calibrated scores and decisions (no OOD) of the synthetic test rows."""
    art = load_artifact(synthetic_artifact_path)
    p = Platt.from_dict(art.metadata["calibration"])(
        art.booster.predict(build_features(test_rows), raw_score=True, num_threads=1)
    )
    decision = Policy.from_dict(art.metadata["policy"]).decide_many(p)
    return SimpleNamespace(p=p, first=lambda value: int(np.flatnonzero(decision == value)[0]))


def tx_of(make_tx, i: int, **overrides) -> TransactionIn:
    return TransactionIn(**make_tx(i, **overrides))


def test_explanations_only_for_flagged_rows(env, make_tx, test_rows):
    bodies = []
    for start in range(0, len(test_rows), 400):
        items = [make_tx(i) for i in range(start, min(start + 400, len(test_rows)))]
        bodies += [r["body"] for r in env.svc.score_items(items, t_entry=time.perf_counter())]
    flagged = [b for b in bodies if b["decision"] != "ALLOW" or b["audit"]["selected"]]
    assert sum(env.booster.contrib_rows) == len(flagged) > 0
    assert all(b["reasons"] for b in flagged if b["decision"] != "ALLOW")
    assert all(b["reasons"] == [] for b in bodies if b not in flagged)
    env.booster.contrib_rows.clear()
    allow = next(i for i, b in enumerate(bodies) if b["decision"] == "ALLOW" and not b["audit"]["selected"])
    env.runs.open(kind="test", dataset=None, split=None, speed=None, label=None, model_id=None)
    env.svc.idempotency.reset(env.runs.current.run_id)
    out = env.svc.score_one(tx_of(make_tx, allow), t_entry=time.perf_counter())
    if not out["audit"]["selected"]:
        assert env.booster.contrib_rows == []


def test_hot_path_builds_no_pandas_objects(env, make_tx, offline, monkeypatch):
    """Single requests and batches (alerting and ALLOW rows, with reasons) score from numpy rows only."""
    import pandas as pd

    items = [make_tx(i) for i in range(100)] + [make_tx(offline.first("BLOCK"), transaction_id="HOT-BLOCK")]
    txs = [tx_of(make_tx, offline.first("BLOCK"), transaction_id="HOT-1"), tx_of(make_tx, 1, transaction_id="HOT-2")]

    def forbidden(*args, **kwargs):
        raise AssertionError("pandas object built on the scoring hot path")

    for cls in (pd.DataFrame, pd.Series, pd.Index):
        monkeypatch.setattr(cls, "__init__", forbidden)
    bodies = [env.svc.score_one(tx, t_entry=time.perf_counter()) for tx in txs]
    bodies += [r["body"] for r in env.svc.score_items(items, t_entry=time.perf_counter())]
    assert {b["decision"] for b in bodies} >= {"ALLOW", "BLOCK"} and any(b["reasons"] for b in bodies)


def test_alert_kinds_with_ood(env, make_tx, offline):
    block = offline.first("BLOCK")
    out = env.svc.score_one(tx_of(make_tx, block, v5=900.0), t_entry=time.perf_counter())
    assert out["decision"] == "BLOCK" and out["alert"]["kind"] == "MODEL" and out["ood"]["flags"] == ["RANGE"]
    calm = int(np.argmin(offline.p))
    zeros = {c: 0.0 for c in V_COLS[:4]}
    out = env.svc.score_one(tx_of(make_tx, calm, **zeros), t_entry=time.perf_counter())
    assert out["ood"]["flags"] == ["ZERO_PADDED"] and out["decision"] == "REVIEW"
    if out["model_decision"] == "ALLOW":
        assert out["alert"]["kind"] == "OOD"
        assert env.alerts.get(out["alert"]["alert_id"]).ood_flags == ["ZERO_PADDED"]
    obs = env.monitor.observations[-1]
    assert obs["n_ood"] == 1 and obs["n_alerts"] == 1 and obs["batch"] is False


def test_ready_fails_closed(env, make_tx):
    tx = tx_of(make_tx, 0)
    env.writer.accepting = False
    with pytest.raises(ServiceUnavailable, match="writer"):
        env.svc.score_one(tx, t_entry=time.perf_counter())
    with pytest.raises(ServiceUnavailable):
        env.svc.score_items([make_tx(0)], t_entry=time.perf_counter())
    env.writer.accepting = True
    env.runs.close_current()
    with pytest.raises(ServiceUnavailable, match="run"):
        env.svc.score_one(tx, t_entry=time.perf_counter())
    env.registry.active = None
    with pytest.raises(ServiceUnavailable, match="model"):
        env.svc.score_one(tx, t_entry=time.perf_counter())
    assert env.writer.ops == [] and env.hub.events == []


def test_idempotency_inside_the_service(env, make_tx):
    first = env.svc.score_one(tx_of(make_tx, 1), t_entry=time.perf_counter())
    again = env.svc.score_one(tx_of(make_tx, 1), t_entry=time.perf_counter())
    assert again == {**first, "cached": True}
    with pytest.raises(IdempotencyConflict):
        env.svc.score_one(tx_of(make_tx, 1, v3=9.0), t_entry=time.perf_counter())
    assert env.svc.stats()["cached"] == 1 and env.svc.stats()["conflicts"] == 1 and env.svc.stats()["scored"] == 1


def test_rows_and_events_are_consistent(env, make_tx, offline):
    idx = [offline.first("BLOCK"), 0, 1, 2]
    results = env.svc.score_items([make_tx(i) for i in idx] + [{"transaction_id": "bad"}], t_entry=time.perf_counter())
    bodies = [r["body"] for r in results[:-1]]
    assert results[-1]["status"] == 422
    rows = env.writer.rows("scored_tx")
    assert [r["transaction_id"] for r in rows] == [b["transaction_id"] for b in bodies]
    for row, body in zip(rows, bodies):
        assert row["risk"] == body["risk"] and row["raw_score"] == body["raw_score"] and row["batch"] == 1
        assert row["alert_id"] == (body["alert"]["alert_id"] if body["alert"] else None)
        assert row["service_time_ms"] == body["service_time_ms"] > 0
    obs = env.monitor.observations[-1]
    assert np.array_equal(obs["p"], np.array([b["risk"] for b in bodies]))
    assert [e["transaction_id"] for e in env.hub.of("tx")] == [b["transaction_id"] for b in bodies]
    [rej] = env.writer.rows("rejected_requests")
    assert rej["run_id"] == env.run.run_id and rej["transaction_id"] == "bad" and rej["n_errors"] >= 28


def test_allow_population_per_stratum(env, make_tx, test_rows):
    items = [make_tx(i) for i in range(400)]
    bodies = [r["body"] for r in env.svc.score_items(items, t_entry=time.perf_counter())]
    pop = env.svc.allow_population(env.run.run_id)
    sampler = env.model.sampler
    assert sum(pop.values()) == sum(b["decision"] == "ALLOW" for b in bodies)
    assert set(pop) <= {sampler.base_rate, sampler.near_miss_rate}
    near = sum(1 for b in bodies if b["decision"] == "ALLOW" and b["risk"] >= sampler.near_miss_threshold)
    assert pop.get(sampler.near_miss_rate, 0) == near
    assert env.svc.allow_population("other") == {}
