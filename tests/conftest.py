"""Shared fixtures. Plain ``pytest`` needs no data or network: serving/SSE/unit tests use a tiny synthetic
LightGBM artifact built here with the real artifact helpers (same metadata schema as ``fraudrt train``).

Tests marked ``data`` / ``e2e`` skip with a clear message when data/processed or trained models are missing.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest
from helpers import PROJECT_ROOT, build_synthetic_artifact, make_synthetic_frame, tx_payload

from fraudrt.config import Config, load_config


# ------------------------------------------------------------------------------------- anyio
@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


# ------------------------------------------------------------------------------------ config
@pytest.fixture(scope="session")
def project_config() -> Config:
    """The repo's real config (configs/default.toml), for data/e2e tests."""
    return load_config(PROJECT_ROOT / "configs" / "default.toml")


@pytest.fixture
def tmp_config(tmp_path: Path, synthetic_models_dir: Path) -> Config:
    """A config rooted in tmp_path whose models dir holds the synthetic artifact and whose DB is fresh."""
    cfg = load_config(
        PROJECT_ROOT / "configs" / "default.toml",
        overrides={
            "server.model": "synthetic-latest",
            "server.port": 0,
            "paths.models": str(synthetic_models_dir),
            "paths.db": str(tmp_path / "var" / "fraudrt.sqlite"),
            "paths.reports": str(tmp_path / "reports"),
            "paths.processed": str(PROJECT_ROOT / "data" / "processed"),
            "paths.raw": str(PROJECT_ROOT / "data" / "raw"),
        },
    )
    return cfg


# ------------------------------------------------------------------------- synthetic dataset
@pytest.fixture(scope="session")
def synthetic_frame() -> pd.DataFrame:
    return make_synthetic_frame()


@pytest.fixture(scope="session")
def synthetic_models_dir(tmp_path_factory: pytest.TempPathFactory, synthetic_frame: pd.DataFrame) -> Path:
    d = tmp_path_factory.mktemp("models")
    build_synthetic_artifact(d, synthetic_frame)
    return d


@pytest.fixture(scope="session")
def synthetic_artifact_path(synthetic_models_dir: Path) -> Path:
    return (synthetic_models_dir / "synthetic-latest").resolve()


# --------------------------------------------------------------------------------- payloads
@pytest.fixture
def make_tx(synthetic_frame: pd.DataFrame):
    """``make_tx(i=0, **overrides)`` -> a valid request body built from synthetic test-split row ``i``."""
    test = synthetic_frame[synthetic_frame.split == "test"].reset_index(drop=True)

    def _make(i: int = 0, **overrides) -> dict:
        return tx_payload(test.iloc[i % len(test)], **overrides)

    return _make
