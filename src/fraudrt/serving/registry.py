"""Model registry: load artifacts, run the selftest, hold the active model, hot-swap.

A model is only activated after its **selftest** passes: every golden row in ``metadata["selftest"]`` is
recomputed with the serving code path (``raw_row -> features_from_raw -> booster.predict(raw_score=True,
num_threads=1)``, one row at a time and as one matrix) and the raw score must equal the stored value
bit-for-bit; the calibrated score (within 1e-12) and the model-alone decision must match too. A mismatch
means the binary, library build or feature code differs from training, and the model is refused.

Calibration on the hot path is the vectorized :class:`Platt` call (also for single rows, on a 1-element
array, ~1.4 us), because ``Platt.scalar`` differs from it in the last bit on many rows and online scores
must equal offline ones exactly.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from lightgbm.basic import LightGBMError

from fraudrt.features import features_from_raw, raw_rows
from fraudrt.modeling.artifact import list_artifacts, load_artifact
from fraudrt.modeling.calibration import Platt
from fraudrt.modeling.policy import Policy
from fraudrt.serving.audit_sampler import AuditSampler
from fraudrt.serving.errors import ConflictError, NotFoundError
from fraudrt.serving.ood import OodGuard

log = logging.getLogger(__name__)

P_TOLERANCE = 1e-12
# What a damaged artifact directory raises while it is read (invalid JSON is a ValueError).
BROKEN_ARTIFACT = (AssertionError, AttributeError, KeyError, TypeError, ValueError, OSError, LightGBMError)


class ModelNotFound(NotFoundError):
    """No artifact under that id, alias or path."""


class SelftestError(ConflictError):
    """The artifact does not reproduce its golden rows (or is malformed): refuse to activate it."""


@dataclass(frozen=True, eq=False)
class LoadedModel:
    """Everything the scoring path needs from one artifact."""

    model_id: str
    dataset: str
    path: Path
    booster: Any  # lightgbm.Booster
    metadata: dict
    platt: Platt
    policy: Policy
    ood: OodGuard
    sampler: AuditSampler
    loaded_at: float

    @property
    def t_block_f(self) -> float:
        """BLOCK threshold (+inf when the policy never auto-blocks)."""
        return self.policy.t_block_f

    @property
    def t_review_f(self) -> float:
        """REVIEW threshold (+inf when there is no review tier)."""
        return self.policy.t_review_f

    @property
    def reasons_ref(self) -> dict:
        """Legitimate-training quantiles used to phrase reasons."""
        return self.metadata["reasons"]

    def thresholds(self) -> dict:
        """``{"t_block", "t_review"}``; null means +inf (tier disabled)."""
        return {"t_block": self.policy.t_block, "t_review": self.policy.t_review}

    def summary(self) -> dict:
        """ModelSummary (SSE snapshot / ``model`` payloads)."""
        return {
            "model_id": self.model_id,
            "dataset": self.dataset,
            "num_trees": int(self.booster.num_trees()),
            "t_block": self.policy.t_block,
            "t_review": self.policy.t_review,
            "expected_alerts_per_1000": float(self.policy.expected_alerts_per_1000),
            "created_at": self.metadata.get("created_at"),
        }


def run_selftest(booster: Any, meta: dict, platt: Platt, policy: Policy) -> int:
    """Recompute the golden rows; raise :class:`SelftestError` on any mismatch. Returns the row count."""
    rows = meta.get("selftest") or []
    if not rows:
        raise SelftestError(f"{meta.get('model_id')}: metadata has no selftest rows")
    raw = raw_rows([r["inputs"] for r in rows])
    X = features_from_raw(raw)
    whole = booster.predict(X, raw_score=True, num_threads=1)
    problems: list[str] = []
    for i, row in enumerate(rows):
        single = booster.predict(X[i : i + 1], raw_score=True, num_threads=1)
        want = float(row["raw_score"])
        got1, gotn = float(single[0]), float(whole[i])
        if got1 != want or gotn != want:
            problems.append(f"{row.get('transaction_id')}: raw_score {got1!r}/{gotn!r} != {want!r}")
            continue
        p = float(platt(single)[0])
        if abs(p - float(row["p"])) > P_TOLERANCE:
            problems.append(f"{row.get('transaction_id')}: p {p!r} != {row['p']!r}")
        if "decision" in row and policy.decide(p) != row["decision"]:
            problems.append(f"{row.get('transaction_id')}: decision {policy.decide(p)} != {row['decision']}")
    if problems:
        raise SelftestError(f"{meta.get('model_id')}: selftest failed: " + "; ".join(problems[:5]))
    return len(rows)


def build_loaded_model(artifact: Any, audit_cfg: Any) -> LoadedModel:
    """Wrap a :class:`fraudrt.modeling.artifact.Artifact` after its selftest passes."""
    meta = artifact.metadata
    try:
        platt = Platt.from_dict(meta["calibration"])
        policy = Policy.from_dict(meta["policy"])
        ood = OodGuard.from_metadata(meta)
        sampler = AuditSampler.from_metadata(meta, audit_cfg, artifact.dataset)
        if "levels" not in meta["reasons"]:  # needed by the first alert: fail at load, not then
            raise KeyError("reasons.levels")
    except (KeyError, TypeError, ValueError) as exc:
        raise SelftestError(f"{artifact.model_id}: malformed metadata ({exc!r})") from exc
    run_selftest(artifact.booster, meta, platt, policy)
    return LoadedModel(
        model_id=artifact.model_id,
        dataset=artifact.dataset,
        path=Path(artifact.path),
        booster=artifact.booster,
        metadata=meta,
        platt=platt,
        policy=policy,
        ood=ood,
        sampler=sampler,
        loaded_at=time.time(),
    )


class ModelRegistry:
    """Loads models from ``models_dir`` (ids or ``<dataset>-latest`` aliases) and holds the active one."""

    def __init__(self, models_dir: str | Path, audit_cfg: Any) -> None:
        self.models_dir = Path(models_dir)
        self.audit_cfg = audit_cfg
        self.active: LoadedModel | None = None
        self._loaded: dict[str, LoadedModel] = {}

    def load(self, ref: str | Path) -> LoadedModel:
        """Load (and selftest) a model, cached by model_id. Raises ModelNotFound / SelftestError."""
        try:
            art = load_artifact(ref, self.models_dir)
        except FileNotFoundError as exc:
            raise ModelNotFound(str(exc)) from exc
        except BROKEN_ARTIFACT as exc:
            raise SelftestError(f"invalid artifact {str(ref)!r}: {exc!r}") from exc
        cached = self._loaded.get(art.model_id)
        if cached is not None and cached.path == Path(art.path):
            return cached
        try:
            model = build_loaded_model(art, self.audit_cfg)
        except BROKEN_ARTIFACT as exc:  # e.g. selftest rows without inputs
            raise SelftestError(f"invalid artifact {str(ref)!r}: {exc!r}") from exc
        self._loaded[model.model_id] = model
        log.info("loaded model %s (%s, %d trees)", model.model_id, model.dataset, model.booster.num_trees())
        return model

    def activate(self, ref: str | Path) -> tuple[LoadedModel, LoadedModel | None]:
        """Make ``ref`` the active model; returns (new, previous). The previous stays active on failure."""
        model = self.load(ref)
        prev, self.active = self.active, model
        return model, prev

    def list_models(self) -> list[dict]:
        """Artifacts under ``models_dir`` plus the active one, each with an ``active`` flag."""
        active_id = self.active.model_id if self.active else None
        out = [{**m, "active": m["model_id"] == active_id} for m in list_artifacts(self.models_dir)]
        if self.active is not None and not any(m["active"] for m in out):
            s = self.active.summary()
            out.append({**s, "path": str(self.active.path), "latest_alias": None, "active": True})
        return out
