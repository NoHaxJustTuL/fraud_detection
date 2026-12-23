"""Fixtures for SSE tests against a real uvicorn (``run_server_in_thread`` on port 0) with the real DbWriter,
Hub and Monitor on the synthetic model. Plain helpers are in ``tests/fakes.py`` (``SseRecorder``, ``config_with``).
"""

from __future__ import annotations

from typing import Any, Iterator

import pandas as pd
import pytest
from fakes import config_with

from fraudrt.config import Config
from fraudrt.features import build_features, raw_matrix
from fraudrt.modeling.artifact import load_artifact
from fraudrt.modeling.calibration import Platt
from fraudrt.modeling.policy import ALLOW, Policy
from fraudrt.serving.ood import OodGuard
from fraudrt.serving.server import ServerHandle, run_server_in_thread

@pytest.fixture
def live_server(tmp_config: Config) -> Iterator[Any]:
    """``live_server(overrides=None, cfg=None, **create_app_kwargs) -> ServerHandle``: a real uvicorn in a thread
    with the real components (monitor ticker on, no replay unless given). Every server is stopped at teardown."""
    handles: list[ServerHandle] = []

    def _start(overrides: dict[str, Any] | None = None, cfg: Config | None = None, **kwargs: Any) -> ServerHandle:
        c = cfg or tmp_config
        if overrides:
            c = config_with(c, overrides)
        kwargs.setdefault("replay", None)
        handle = run_server_in_thread(c, **kwargs)
        handles.append(handle)
        return handle

    yield _start
    for h in handles:
        h.stop(timeout=5.0)


@pytest.fixture(scope="session")
def synthetic_test_rows(synthetic_frame: pd.DataFrame) -> pd.DataFrame:
    """The synthetic test split (``make_tx(i)`` builds payloads from row ``i``)."""
    return synthetic_frame[synthetic_frame.split == "test"].reset_index(drop=True)


@pytest.fixture(scope="session")
def alerting_rows(synthetic_artifact_path, synthetic_test_rows: pd.DataFrame) -> list[int]:
    """Indices of synthetic test rows the synthetic model alerts on (decision >= REVIEW), computed offline."""
    art = load_artifact(synthetic_artifact_path)
    p = Platt.from_dict(art.metadata["calibration"])(
        art.booster.predict(build_features(synthetic_test_rows), raw_score=True, num_threads=1))
    ood = OodGuard.from_metadata(art.metadata).is_ood(raw_matrix(synthetic_test_rows))
    decisions = Policy.from_dict(art.metadata["policy"]).decide_many(p, ood)
    hits = [i for i, d in enumerate(decisions) if d != ALLOW]
    assert len(hits) >= 12, "the synthetic model should alert on a dozen test rows"
    return hits
