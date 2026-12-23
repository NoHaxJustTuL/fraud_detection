"""Plain (non-fixture) test helpers, importable from any test module as ``from helpers import ...``.

They live here rather than in ``conftest.py`` because, in pytest's prepend import mode, ``from conftest import``
resolves to whichever ``conftest.py`` was imported last (a sub-directory conftest can shadow the root one).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from fraudrt.config import Config
from fraudrt.features import FEATURE_ORDER, RAW_INPUTS, V_COLS, build_features, raw_matrix

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SYNTH_T0 = 1_769_385_600.0  # 2026-01-26T00:00:00Z
SYNTH_DT = 10.0


def make_synthetic_frame(n: int = 6000, fraud_rate: float = 0.02, seed: int = 0) -> pd.DataFrame:
    """Canonical-frame synthetic data: frauds shift v14 / v12 / v17 and amount; not perfectly separable."""
    rng = np.random.default_rng(seed)
    y = (rng.random(n) < fraud_rate).astype(np.int8)
    V = rng.normal(0.0, 1.0, size=(n, 28))
    shift = np.zeros(28)
    shift[13], shift[11], shift[16] = -3.0, -2.0, -1.5  # v14, v12, v17
    V[y == 1] += shift + rng.normal(0.0, 1.2, size=(int(y.sum()), 28))
    amount = np.round(np.exp(rng.normal(3.0, 1.2, size=n)), 2)
    amount[y == 1] *= 1.5
    df = pd.DataFrame({"transaction_id": [f"SYN-{i:06d}" for i in range(n)]})
    df["transaction_id"] = df["transaction_id"].astype("str")
    df["event_time"] = SYNTH_T0 + SYNTH_DT * np.arange(n, dtype=np.float64)
    df["amount"] = amount
    for i, c in enumerate(V_COLS):
        df[c] = V[:, i]
    df["label"] = y
    cut1, cut2 = int(0.6 * n), int(0.8 * n)
    split = np.array(["train"] * cut1 + ["val"] * (cut2 - cut1) + ["test"] * (n - cut2))
    df["split"] = pd.Series(split, dtype="str")
    return df


def build_synthetic_artifact(models_dir: Path, df: pd.DataFrame | None = None) -> Path:
    """Train a tiny LightGBM on synthetic data and save it with the real artifact schema (dataset='synthetic')."""
    import lightgbm as lgb

    from fraudrt.modeling import artifact as art
    from fraudrt.modeling.calibration import fit_platt
    from fraudrt.modeling.logreg import fit_logreg_grid
    from fraudrt.modeling.policy import fit_policy

    df = make_synthetic_frame() if df is None else df
    tr, va = df[df.split == "train"], df[df.split == "val"]
    params = {
        "objective": "binary",
        "learning_rate": 0.1,
        "num_leaves": 7,
        "min_data_in_leaf": 20,
        "feature_fraction": 0.8,
        "bagging_fraction": 0.8,
        "bagging_freq": 1,
        "lambda_l2": 1.0,
        "deterministic": True,
        "force_row_wise": True,
        "seed": 42,
        "verbose": -1,
        "num_threads": 1,
    }
    k = 30
    dtrain = lgb.Dataset(build_features(tr), label=tr["label"].to_numpy(), feature_name=list(FEATURE_ORDER))
    bst = lgb.train(params, dtrain, num_boost_round=k)
    bst = lgb.Booster(model_str=bst.model_to_string(num_iteration=k))
    raw_va = bst.predict(build_features(va), raw_score=True, num_threads=1)
    platt = fit_platt(raw_va, va["label"].to_numpy())
    p_va = platt(raw_va)
    pol = fit_policy(p_va, va["label"].to_numpy())
    train_raw = raw_matrix(tr)
    legit_raw = raw_matrix(tr[tr.label == 0])
    gain = bst.feature_importance(importance_type="gain")
    top = [FEATURE_ORDER[i] for i in np.argsort(-gain, kind="stable")[:8]]
    sel = va.iloc[np.argsort(-p_va, kind="stable")[[0, 1, len(va) // 2, len(va) - 1]]]
    raw_sel = bst.predict(build_features(sel), raw_score=True, num_threads=1)
    selftest = []
    for (_, row), r in zip(sel.iterrows(), raw_sel):
        p = float(platt(np.array([r]))[0])
        selftest.append(
            {
                "transaction_id": row["transaction_id"],
                "event_time": float(row["event_time"]),
                "inputs": {c: float(row[c]) for c in RAW_INPUTS},
                "raw_score": float(r),
                "p": p,
                "decision": pol.decide(p),
            }
        )
    t_review = pol.t_review
    meta = {
        "ood": {"envelope": art.ood_envelope(train_raw), "margin": art.OOD_MARGIN, "zero_padded_min": art.ZERO_PADDED_MIN},
        "calibration": platt.to_dict(),
        "policy": pol.to_dict(),
        "audit": {
            "base_rate": 0.01,
            "near_miss_rate": 0.2,
            "near_miss_frac": 0.25,
            "near_miss_threshold": None if t_review is None else 0.25 * t_review,
        },
        "reasons": art.reason_reference(legit_raw),
        "drift_reference": art.drift_reference(build_features(tr), p_va, top),
        "selftest": selftest,
        "best_iteration": k,
        "params": params,
        "grid_choice": {"num_leaves": 7, "min_data_in_leaf": 20, "scale_pos_weight": 1},
        "metrics": {"val": {}, "test": None},
        "split": {s: {"rows": int((df.split == s).sum()), "frauds": int(df[df.split == s].label.sum())} for s in ("train", "val", "test")},
        "data_md5": {},
        "versions": art.library_versions(),
        "seed": 42,
        "notes": ["synthetic test model"],
    }
    baseline = fit_logreg_grid(build_features(tr), tr["label"].to_numpy(), build_features(va), va["label"].to_numpy())
    files = {"grid.csv": "num_leaves,val_ap\n7,0\n", "baseline_lr.json": baseline.to_json()}
    return art.save_artifact(models_dir, "synthetic", bst, meta, files)


def tx_payload(row: pd.Series | dict, **overrides) -> dict:
    """API request body from a canonical-frame row."""
    get = row.get if isinstance(row, dict) else row.__getitem__
    body = {"transaction_id": str(get("transaction_id")), "event_time": float(get("event_time")), "amount": float(get("amount"))}
    for c in V_COLS:
        body[c] = float(get(c))
    body.update(overrides)
    return body


def require_processed(cfg: Config, dataset: str) -> Path:
    from fraudrt.data.loaders import processed_path

    p = processed_path(cfg, dataset)
    if not p.is_file():
        pytest.skip(f"{p} missing: run `fraudrt data download && fraudrt data prepare`")
    return p


def require_model(cfg: Config, ref: str) -> Path:
    p = Path(cfg.paths.models) / ref
    if not (p / "metadata.json").is_file():
        pytest.skip(f"model {ref} missing in {cfg.paths.models}: run `fraudrt train --dataset {ref.split('-')[0]}`")
    return p.resolve()


def require_current(model_id: str, art, target: str) -> None:
    """Skip unless a committed report was made with ``art``: numbers from another model can't be compared."""
    if model_id != art.model_id:
        pytest.skip(f"committed report is for {model_id}, but {art.dataset}-latest is {art.model_id}: run `make {target}`")
