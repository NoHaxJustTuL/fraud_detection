"""API test fixtures: a fresh app per test on the synthetic model, with recording fakes injected.

Plain helpers live in ``tests/helpers.py`` (``from helpers import ...``); shared fixtures in ``tests/conftest.py``.
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable, Iterator

import pandas as pd
import pytest
from fakes import RecordingHub, RecordingMonitor, RecordingWriter
from helpers import require_model
from fastapi.testclient import TestClient

from fraudrt.config import Config
from fraudrt.features import build_features, raw_matrix
from fraudrt.modeling.artifact import load_artifact
from fraudrt.modeling.calibration import Platt
from fraudrt.modeling.policy import Policy
from fraudrt.serving.app import create_app
from fraudrt.serving.ood import OodGuard

JSON_HEADERS = {"Content-Type": "application/json"}




@pytest.fixture
def writer() -> RecordingWriter:
    return RecordingWriter()


@pytest.fixture
def hub() -> RecordingHub:
    return RecordingHub()


@pytest.fixture
def monitor() -> RecordingMonitor:
    return RecordingMonitor()


@pytest.fixture
def make_app(tmp_config: Config, writer: RecordingWriter, hub: RecordingHub, monitor: RecordingMonitor):
    """``make_app(**create_app_kwargs)``: the fakes, no background tasks and no replay unless overridden."""

    def _make(**kwargs: Any):
        kwargs.setdefault("writer", writer)
        kwargs.setdefault("hub", hub)
        kwargs.setdefault("monitor", monitor)
        kwargs.setdefault("start_background", False)
        kwargs.setdefault("replay", None)
        return create_app(kwargs.pop("cfg", tmp_config), **kwargs)

    return _make


@pytest.fixture
def app(make_app):
    return make_app()


@pytest.fixture
def client(app) -> Iterator[TestClient]:
    with TestClient(app) as c:
        yield c


@pytest.fixture
def ctx(app, client):
    """The running app's ServiceContext (lifespan has started)."""
    return app.state.ctx


@pytest.fixture
def post(client: TestClient) -> Callable[..., Any]:
    """``post(path, body)``: POST a JSON body (NaN/Infinity allowed, as a client could send them)."""

    def _post(path: str, body: Any):
        return client.post(path, content=json.dumps(body), headers=JSON_HEADERS)

    return _post


@pytest.fixture(scope="session")
def test_rows(synthetic_frame: pd.DataFrame) -> pd.DataFrame:
    """The synthetic test split (the rows ``make_tx(i)`` builds payloads from)."""
    return synthetic_frame[synthetic_frame.split == "test"].reset_index(drop=True)


@pytest.fixture(scope="session")
def offline(synthetic_artifact_path, test_rows: pd.DataFrame) -> SimpleNamespace:
    """Offline reference for the synthetic test rows: booster.predict + vectorized Platt + policy + OOD."""
    art = load_artifact(synthetic_artifact_path)
    raw_score = art.booster.predict(build_features(test_rows), raw_score=True, num_threads=1)
    platt = Platt.from_dict(art.metadata["calibration"])
    policy = Policy.from_dict(art.metadata["policy"])
    p = platt(raw_score)
    ood = OodGuard.from_metadata(art.metadata).is_ood(raw_matrix(test_rows))
    decision = policy.decide_many(p, ood)

    def first(value: str) -> int:
        """Index of the first test row whose offline decision is ``value``."""
        hits = [i for i, d in enumerate(decision) if d == value]
        assert hits, f"no synthetic test row is {value}"
        return hits[0]

    return SimpleNamespace(
        artifact=art,
        raw_score=raw_score,
        p=p,
        policy=policy,
        ood=ood,
        model_decision=policy.decide_many(p),
        decision=decision,
        first=first,
    )

