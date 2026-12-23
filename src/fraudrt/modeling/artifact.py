"""Model artifacts: ``models/<dataset>-lgbm-<timestamp>/`` plus a ``<dataset>-latest`` symlink. No pickles.

Directory contents::

    model.txt          LightGBM model with exactly k trees (sliced before anything else)
    metadata.json      see METADATA KEYS below
    baseline_lr.json   StandardScaler + LogisticRegression baseline (coefficients as JSON)
    grid.csv           grid-search results (val metrics only)

METADATA KEYS (metadata.json; written by the modeling pipeline, read by fraudrt.serving.registry)::

    artifact_version   int (1)
    model_id           "<dataset>-lgbm-<YYYYmmddTHHMMSSZ>" (directory name)
    dataset            "ulb" | "zenodo_v7" | "synthetic" (tests)
    created_at         epoch seconds (float)
    feature_order      list[29]  == fraudrt.features.FEATURE_ORDER
    raw_inputs         list[29]  == fraudrt.features.RAW_INPUTS
    input_bounds       {"amount": [0, 1e7], "v_abs_max": 1000, "event_time": [946684800, 4102444800]}
    ood                {"envelope": {raw_input: [lo, hi]}, "margin": 0.25, "zero_padded_min": 3}
                       envelope = train min/max -/+ 25% of the train range, on raw inputs (v1..v28, amount)
    calibration        {"method": "platt", "a": float, "b": float}   p = sigmoid(a * raw_margin + b)
    policy             fraudrt.modeling.policy.Policy.to_dict(); t_block / t_review null = +inf
    audit              {"base_rate": float, "near_miss_rate": float, "near_miss_frac": float,
                        "near_miss_threshold": near_miss_frac * t_review (null if t_review is null)}
    reasons            {"levels": [quantile levels], "values": {raw_input: [legit-train quantiles]}}
    drift_reference    {"score": {"edges": [...], "ref_fracs": [...]},            (val calibrated scores)
                        "features": {feature: {"edges": [...], "ref_fracs": [...]}}, (train features)
                        "top_features": [8 feature names by gain importance]}
    selftest           [{"transaction_id", "event_time", "inputs": {raw_input: float}, "raw_score", "p",
                         "decision"}]  (golden rows; recomputed on load and compared bit-exactly)
    best_iteration     k (int)       num_trees == best_iteration == k
    num_trees          k (int)
    model_md5          md5 of model.txt, checked before LightGBM parses it (absent in older artifacts)
    params             LightGBM params used
    grid_choice        {"num_leaves", "min_data_in_leaf", "scale_pos_weight"}
    metrics            {"val": {...}, "test": {...} | null}  (val in-sample to selection, labelled)
    split              {split: {"rows", "frauds", "start", "end"}}
    data_md5           {raw filename: md5}
    versions           {"python", "lightgbm", "numpy", "pandas", "sklearn", "fraudrt"}
    seed               42
    notes              list[str] (e.g. separability warning on Zenodo)
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import platform
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

import numpy as np

from fraudrt.features import FEATURE_ORDER, RAW_INPUTS

log = logging.getLogger(__name__)

ARTIFACT_VERSION = 1
INPUT_BOUNDS = {"amount": [0.0, 1e7], "v_abs_max": 1000.0, "event_time": [946_684_800.0, 4_102_444_800.0]}
OOD_MARGIN = 0.25
ZERO_PADDED_MIN = 3
REASON_LEVELS: tuple[float, ...] = (
    0.0, 0.001, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95, 0.975, 0.99, 0.995, 0.999, 1.0,
)


def clean_json(obj: Any) -> Any:
    """numpy scalars/arrays -> Python values; non-finite floats -> None (JSON null)."""
    if isinstance(obj, Mapping):
        return {str(k): clean_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [clean_json(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return [clean_json(v) for v in obj.tolist()]
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        f = float(obj)
        return f if math.isfinite(f) else None
    if isinstance(obj, Path):
        return str(obj)
    return obj


def dump_json(obj: Any, path: str | Path) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + ".part")
    tmp.write_text(json.dumps(clean_json(obj), indent=2, allow_nan=False) + "\n")
    tmp.replace(p)


# ----------------------------------------------------------------------------- metadata builders
def ood_envelope(train_raw: np.ndarray, margin: float = OOD_MARGIN) -> dict[str, list[float]]:
    """Per raw input: [min - margin*range, max + margin*range] over the training rows."""
    raw = np.asarray(train_raw, dtype=np.float64)
    lo, hi = raw.min(axis=0), raw.max(axis=0)
    span = hi - lo
    return {c: [float(lo[i] - margin * span[i]), float(hi[i] + margin * span[i])] for i, c in enumerate(RAW_INPUTS)}


def reason_reference(legit_train_raw: np.ndarray, levels: tuple[float, ...] = REASON_LEVELS) -> dict:
    """Quantiles of each raw input over legitimate training rows, for "lower than 99.9% of legit" phrasing."""
    raw = np.asarray(legit_train_raw, dtype=np.float64)
    q = np.quantile(raw, levels, axis=0)  # (len(levels), 29)
    return {"levels": list(levels), "values": {c: [float(v) for v in q[:, i]] for i, c in enumerate(RAW_INPUTS)}}


def drift_reference(
    train_features: np.ndarray,
    val_scores: np.ndarray,
    top_features: list[str],
) -> dict:
    from fraudrt.modeling.drift import bin_fractions, decile_edges

    X = np.asarray(train_features, dtype=np.float64)
    s_edges = decile_edges(val_scores)
    feats = {}
    for i, name in enumerate(FEATURE_ORDER):
        e = decile_edges(X[:, i])
        feats[name] = {"edges": e.tolist(), "ref_fracs": bin_fractions(X[:, i], e).tolist()}
    return {
        "score": {"edges": s_edges.tolist(), "ref_fracs": bin_fractions(val_scores, s_edges).tolist()},
        "features": feats,
        "top_features": list(top_features)[:8],
    }


def library_versions() -> dict[str, str]:
    import lightgbm
    import pandas
    import sklearn

    import fraudrt

    return {
        "python": platform.python_version(),
        "lightgbm": lightgbm.__version__,
        "numpy": np.__version__,
        "pandas": pandas.__version__,
        "sklearn": sklearn.__version__,
        "fraudrt": fraudrt.__version__,
    }


# ----------------------------------------------------------------------------------- save / load
@dataclass
class Artifact:
    path: Path
    model_id: str
    dataset: str
    booster: Any  # lightgbm.Booster
    metadata: dict


def _timestamp() -> str:
    return time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())


def save_artifact(
    models_dir: str | Path,
    dataset: str,
    booster: Any,
    metadata: dict,
    files: Mapping[str, str | bytes] | None = None,
    *,
    update_latest: bool = True,
    timestamp: str | None = None,
) -> Path:
    """Write the artifact directory and (atomically) repoint ``<dataset>-latest`` at it."""
    models = Path(models_dir)
    models.mkdir(parents=True, exist_ok=True)
    base = f"{dataset}-lgbm-{timestamp or _timestamp()}"
    name, n = base, 1
    while (models / name).exists():
        n += 1
        name = f"{base}-{n}"
    out = models / name
    out.mkdir(parents=True)
    k = int(booster.num_trees())
    meta = dict(metadata)
    meta.setdefault("artifact_version", ARTIFACT_VERSION)
    meta["model_id"] = name
    meta["dataset"] = dataset
    meta.setdefault("created_at", time.time())
    meta.setdefault("feature_order", list(FEATURE_ORDER))
    meta.setdefault("raw_inputs", list(RAW_INPUTS))
    meta.setdefault("input_bounds", INPUT_BOUNDS)
    meta["num_trees"] = k
    if int(meta.get("best_iteration", k)) != k:
        raise AssertionError(f"best_iteration {meta.get('best_iteration')} != num_trees {k}")
    meta["best_iteration"] = k
    booster.save_model(str(out / "model.txt"))
    meta["model_md5"] = hashlib.md5((out / "model.txt").read_bytes()).hexdigest()
    dump_json(meta, out / "metadata.json")
    for fname, content in (files or {}).items():
        mode = "wb" if isinstance(content, bytes) else "w"
        with open(out / fname, mode) as fh:
            fh.write(content)
    if update_latest:
        link = models / f"{dataset}-latest"
        tmp = models / f".{dataset}-latest.tmp"
        tmp.unlink(missing_ok=True)
        os.symlink(name, tmp)
        os.replace(tmp, link)
    return out


def resolve_ref(ref: str | Path, models_dir: str | Path | None = None) -> Path:
    """Resolve a model reference: an existing path, or a name under ``models_dir`` (id or ``<ds>-latest``)."""
    p = Path(ref).expanduser()
    if p.is_dir() and (p / "metadata.json").is_file():
        return p.resolve()
    if models_dir is not None:
        q = Path(models_dir) / str(ref)
        if q.is_dir() and (q / "metadata.json").is_file():
            return q.resolve()
    raise FileNotFoundError(f"model {ref!r} not found (models dir: {models_dir}); run `fraudrt train`")


def read_metadata(path: str | Path) -> dict:
    return json.loads((Path(path) / "metadata.json").read_text())


def read_model_text(path: Path, meta: Mapping[str, Any]) -> str:
    """``model.txt``, verified whole. LightGBM's native parser crashes the process on a truncated file (SIGSEGV or
    SIGABRT, no Python exception), so it must never see one. Artifacts without ``model_md5`` get a weaker check:
    the ``end of trees`` line, which follows the last tree."""
    try:
        data = (path / "model.txt").read_bytes()
    except FileNotFoundError:
        raise AssertionError(f"{path.name}: model.txt is missing") from None
    want = meta.get("model_md5")
    if want is not None:
        whole = hashlib.md5(data).hexdigest() == want
    else:
        whole = b"\nend of trees\n" in data
    if not whole:
        raise AssertionError(f"{path.name}: model.txt is truncated or modified")
    return data.decode()


def load_artifact(ref: str | Path, models_dir: str | Path | None = None) -> Artifact:
    import lightgbm as lgb

    path = resolve_ref(ref, models_dir)
    meta = read_metadata(path)
    booster = lgb.Booster(model_str=read_model_text(path, meta))
    if booster.num_trees() != int(meta["num_trees"]) or int(meta["best_iteration"]) != booster.num_trees():
        raise AssertionError(f"{path.name}: num_trees {booster.num_trees()} != metadata {meta['num_trees']}")
    if list(meta["feature_order"]) != list(FEATURE_ORDER):
        raise AssertionError(f"{path.name}: feature order differs from fraudrt.features.FEATURE_ORDER")
    return Artifact(path=path, model_id=meta["model_id"], dataset=meta["dataset"], booster=booster, metadata=meta)


def list_artifacts(models_dir: str | Path) -> list[dict]:
    models = Path(models_dir)
    if not models.is_dir():
        return []
    latest = {}
    for link in models.glob("*-latest"):
        if link.is_symlink():
            latest[os.readlink(link)] = link.name
    out = []
    for d in sorted(models.iterdir()):
        if d.is_symlink() or not d.is_dir() or not (d / "metadata.json").is_file():
            continue
        try:
            meta = read_metadata(d)
            if not isinstance(meta, dict):
                raise ValueError("not a JSON object")
        except (OSError, ValueError) as exc:
            log.warning("skipping %s: unreadable metadata.json (%s)", d, exc)
            continue
        out.append(
            {
                "model_id": meta.get("model_id", d.name),
                "dataset": meta.get("dataset"),
                "created_at": meta.get("created_at"),
                "num_trees": meta.get("num_trees"),
                "path": str(d),
                "latest_alias": latest.get(d.name),
            }
        )
    return out
