"""LightGBM main model: the fixed parameter set, the grid, the config/iteration selection rules and slicing.

Protocol (PLAN.md "Modeling"): every choice uses train/val only.

* Native ``lgb.train`` with exactly :data:`BASE_PARAMS` plus one grid point
  (``num_leaves`` x ``min_data_in_leaf`` x ``scale_pos_weight``), up to 1,500 rounds, no early stopping;
  the per-iteration val average precision and log-loss are recorded with ``lgb.record_evaluation``.
* **Config rule** (:func:`select_config`): among configurations whose best val AP is within 0.002 of the
  best over the grid, pick the smallest ``num_leaves``, then the highest val AP (then grid order).
* **Iteration rule** (:func:`choose_iteration`): ``k`` is the iteration with the lowest val log-loss among
  iterations whose val AP is within 0.002 of that configuration's best val AP. Plain AP early stopping
  yields a 1-tree Zenodo model and log-loss early stopping stops ULB too early. On Zenodo the rule runs
  to the round cap (AP is 1.0 throughout, log-loss keeps falling); this is reported, not tuned.
* **Slice before anything else** (:func:`slice_booster`): ``lgb.train`` without early stopping leaves
  ``best_iteration = 0``, so a plain save would serve every tree. All downstream numbers (val/test metrics,
  Platt, thresholds, drift reference, selftest rows) come from the sliced booster only.

``bagging_fraction`` only takes effect with ``bagging_freq >= 1`` (without it a different model comes out).
"""

from __future__ import annotations

import csv
import io
import itertools
import logging
import time
from dataclasses import dataclass, field
from typing import Any, Sequence

import numpy as np

from fraudrt.features import FEATURE_ORDER

log = logging.getLogger(__name__)

# Exactly the plan's parameter set; the grid adds num_leaves, min_data_in_leaf and scale_pos_weight.
BASE_PARAMS: dict[str, Any] = {
    "objective": "binary",
    "learning_rate": 0.05,
    "feature_fraction": 0.8,
    "bagging_fraction": 0.8,
    "bagging_freq": 1,
    "lambda_l2": 1.0,
    "metric": ["average_precision", "binary_logloss"],
    "deterministic": True,
    "force_row_wise": True,
    "seed": 42,
    "verbose": -1,
}
GRID_KEYS: tuple[str, ...] = ("num_leaves", "min_data_in_leaf", "scale_pos_weight")
FULL_GRID_VALUES: dict[str, tuple] = {
    "num_leaves": (15, 31, 63),
    "min_data_in_leaf": (20, 100),
    "scale_pos_weight": (1, 5),
}
# --quick smoke runs only: one grid point (the expected ULB pick) and a low round cap.
QUICK_GRID_VALUES: dict[str, tuple] = {"num_leaves": (15,), "min_data_in_leaf": (20,), "scale_pos_weight": (1,)}
MAX_ROUNDS = 1500
QUICK_MAX_ROUNDS = 200
CONFIG_TOL = 0.002
ITERATION_TOL = 0.002
# Absorbs floating-point noise so that "within 0.002" is inclusive at the boundary.
_EPS = 1e-12
VAL_NAME = "val"


def grid_points(values: dict[str, Sequence] | None = None) -> list[dict[str, Any]]:
    """Cartesian product of the grid in a fixed order (num_leaves, then min_data_in_leaf, then scale_pos_weight)."""
    values = FULL_GRID_VALUES if values is None else values
    return [dict(zip(GRID_KEYS, combo)) for combo in itertools.product(*(values[k] for k in GRID_KEYS))]


def make_params(point: dict[str, Any]) -> dict[str, Any]:
    """BASE_PARAMS plus one grid point (a fresh dict; the metric list is copied)."""
    params = {k: (list(v) if isinstance(v, list) else v) for k, v in BASE_PARAMS.items()}
    unknown = set(point) - set(GRID_KEYS)
    if unknown:
        raise ValueError(f"unknown grid keys {sorted(unknown)}")
    params.update(point)
    return params


def choose_iteration(ap: Sequence[float], logloss: Sequence[float], tol: float = ITERATION_TOL) -> int:
    """The iteration rule. Returns ``k`` (1-based): lowest val log-loss among iterations with val AP within
    ``tol`` of the best val AP; ties go to the earliest iteration."""
    ap_a = np.asarray(ap, dtype=np.float64)
    ll = np.asarray(logloss, dtype=np.float64)
    if ap_a.shape != ll.shape or ap_a.size == 0:
        raise ValueError("ap and logloss curves must be non-empty and of equal length")
    ok = ap_a >= ap_a.max() - tol - _EPS
    masked = np.where(ok, ll, np.inf)
    return int(np.argmin(masked)) + 1


@dataclass
class ConfigResult:
    """One grid point: its params, per-iteration val curves and the iteration chosen by the k rule."""

    point: dict[str, Any]
    val_ap: list[float]
    val_logloss: list[float]
    seconds: float
    booster: Any = field(default=None, repr=False)  # full (unsliced) lightgbm.Booster

    @property
    def best_val_ap(self) -> float:
        return float(np.max(self.val_ap))

    @property
    def best_ap_iteration(self) -> int:
        return int(np.argmax(self.val_ap)) + 1

    @property
    def k(self) -> int:
        return choose_iteration(self.val_ap, self.val_logloss)

    @property
    def rounds(self) -> int:
        return len(self.val_ap)

    def row(self) -> dict[str, Any]:
        """Val-only summary row for grid.csv (no test metric ever appears here)."""
        k = self.k
        return {
            **self.point,
            "rounds": self.rounds,
            "best_val_ap": self.best_val_ap,
            "best_ap_iteration": self.best_ap_iteration,
            "k": k,
            "val_ap_at_k": float(self.val_ap[k - 1]),
            "val_logloss_at_k": float(self.val_logloss[k - 1]),
            "min_val_logloss": float(np.min(self.val_logloss)),
            "k_at_cap": bool(k == self.rounds),
        }


def select_config(results: Sequence[ConfigResult], tol: float = CONFIG_TOL) -> int:
    """The config rule. Index of the chosen result: among configs whose best val AP is within ``tol`` of the
    grid's best, the smallest ``num_leaves``, then the highest best val AP, then the earliest in grid order."""
    if not results:
        raise ValueError("empty grid")
    best = np.array([r.best_val_ap for r in results])
    cand = [i for i in range(len(results)) if best[i] >= best.max() - tol - _EPS]
    min_leaves = min(results[i].point["num_leaves"] for i in cand)
    cand = [i for i in cand if results[i].point["num_leaves"] == min_leaves]
    return max(cand, key=lambda i: (best[i], -i))


def make_datasets(X_tr: np.ndarray, y_tr: np.ndarray, X_va: np.ndarray, y_va: np.ndarray) -> tuple[Any, Any]:
    """LightGBM train/val Datasets in FEATURE_ORDER (val binned with the train reference)."""
    import lightgbm as lgb

    names = list(FEATURE_ORDER)
    dtrain = lgb.Dataset(np.asarray(X_tr, dtype=np.float64), label=np.asarray(y_tr), feature_name=names,
                         free_raw_data=False)
    dval = lgb.Dataset(np.asarray(X_va, dtype=np.float64), label=np.asarray(y_va), feature_name=names,
                       reference=dtrain, free_raw_data=False)
    return dtrain, dval


def train_config(dtrain: Any, dval: Any, point: dict[str, Any], max_rounds: int = MAX_ROUNDS) -> ConfigResult:
    """Train one grid point for ``max_rounds`` rounds, recording the per-iteration val AP and log-loss."""
    import lightgbm as lgb

    hist: dict[str, dict[str, list[float]]] = {}
    t0 = time.perf_counter()
    bst = lgb.train(
        make_params(point),
        dtrain,
        num_boost_round=int(max_rounds),
        valid_sets=[dval],
        valid_names=[VAL_NAME],
        callbacks=[lgb.record_evaluation(hist)],
    )
    secs = time.perf_counter() - t0
    curves = hist[VAL_NAME]
    return ConfigResult(
        point=dict(point),
        val_ap=[float(v) for v in curves["average_precision"]],
        val_logloss=[float(v) for v in curves["binary_logloss"]],
        seconds=secs,
        booster=bst,
    )


def slice_booster(booster: Any, k: int) -> Any:
    """A new Booster holding exactly the first ``k`` trees (``model_to_string(num_iteration=k)``)."""
    import lightgbm as lgb

    sliced = lgb.Booster(model_str=booster.model_to_string(num_iteration=int(k)))
    if sliced.num_trees() != int(k):
        raise AssertionError(f"sliced booster has {sliced.num_trees()} trees, expected {k}")
    return sliced


@dataclass
class GridSearch:
    """Outcome of the grid: every config's val curves, the chosen index, its k and the sliced booster."""

    results: list[ConfigResult]
    chosen: int
    k: int
    booster: Any  # sliced to k trees
    max_rounds: int

    @property
    def choice(self) -> ConfigResult:
        return self.results[self.chosen]

    @property
    def params(self) -> dict[str, Any]:
        return make_params(self.choice.point)

    def rows(self) -> list[dict[str, Any]]:
        out = []
        for i, r in enumerate(self.results):
            row = r.row()
            row["chosen"] = i == self.chosen
            out.append(row)
        return out


def run_grid(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_va: np.ndarray,
    y_va: np.ndarray,
    points: Sequence[dict[str, Any]] | None = None,
    max_rounds: int = MAX_ROUNDS,
) -> GridSearch:
    """Train every grid point, apply the config and iteration rules, and slice the chosen booster to k trees.

    Full boosters of non-chosen configs are released once the choice is made.
    """
    dtrain, dval = make_datasets(X_tr, y_tr, X_va, y_va)
    results: list[ConfigResult] = []
    for point in points if points is not None else grid_points():
        r = train_config(dtrain, dval, point, max_rounds)
        log.info("grid %s: best val AP %.4f @%d, k=%d (%.1fs)", point, r.best_val_ap, r.best_ap_iteration, r.k,
                 r.seconds)
        results.append(r)
    chosen = select_config(results)
    k = results[chosen].k
    booster = slice_booster(results[chosen].booster, k)
    for r in results:
        r.booster = None
    return GridSearch(results=results, chosen=chosen, k=k, booster=booster, max_rounds=int(max_rounds))


def predict_raw(booster: Any, X: np.ndarray) -> np.ndarray:
    """Raw margin scores in FEATURE_ORDER with ``num_threads=1`` (the serving path)."""
    return np.asarray(booster.predict(np.asarray(X, dtype=np.float64), raw_score=True, num_threads=1))


def gain_importance(booster: Any) -> dict[str, float]:
    """Total gain per feature, sorted descending (stable on ties)."""
    gain = np.asarray(booster.feature_importance(importance_type="gain"), dtype=np.float64)
    order = np.argsort(-gain, kind="stable")
    return {FEATURE_ORDER[i]: float(gain[i]) for i in order}


def train_fixed(X: np.ndarray, y: np.ndarray, point: dict[str, Any], rounds: int) -> Any:
    """Train one config for a fixed number of rounds without a validation set (determinism and CV checks)."""
    import lightgbm as lgb

    params = make_params(point)
    dtrain = lgb.Dataset(np.asarray(X, dtype=np.float64), label=np.asarray(y), feature_name=list(FEATURE_ORDER))
    return lgb.train(params, dtrain, num_boost_round=int(rounds))


# ================================================================== training pipeline -> frozen artifact
SEPARABILITY_AP = 0.999
SELFTEST_NOTE = (
    "selftest rows: raw_score = booster.predict(features_from_raw(raw_row(inputs)), raw_score=True, "
    "num_threads=1)[0]; p = Platt.__call__ on a 1-element float64 array; decision = Policy.decide(p, ood)"
)
VAL_LABEL = (
    "in-sample to selection: val chose the grid config, the iteration k, the Platt parameters and the "
    "policy thresholds, so these val metrics are optimistic"
)


@dataclass
class TrainResult:
    """What ``train_artifact`` produced: the saved artifact, its metadata and the train-report content."""

    path: Any  # pathlib.Path of the artifact directory
    metadata: dict
    grid: GridSearch
    baseline: Any  # fraudrt.modeling.logreg.LRBaseline
    report: dict  # content of reports/metrics/train_<ds>.json


def window_days(dataset: str, split: str, event_time: np.ndarray | None = None) -> float:
    """Length of a split window in event days (SPLIT_BOUNDS; observed span for unknown datasets)."""
    from fraudrt.data.splits import SPLIT_BOUNDS

    if dataset in SPLIT_BOUNDS:
        lo, hi = SPLIT_BOUNDS[dataset][split]
        return float(hi - lo) / 86_400.0
    t = np.asarray(event_time, dtype=np.float64)
    return float(t.max() - t.min()) / 86_400.0 if t.size > 1 else 0.0


def split_info(df: Any, dataset: str) -> dict:
    """{split: {"rows", "frauds", "start", "end"}} with half-open [start, end) epoch bounds."""
    from fraudrt.data.splits import SPLIT_BOUNDS, SPLITS

    out = {}
    for s in SPLITS:
        part = df[df["split"] == s]
        if dataset in SPLIT_BOUNDS:
            lo, hi = SPLIT_BOUNDS[dataset][s]
        else:
            t = part["event_time"].to_numpy(dtype=np.float64)
            lo, hi = (float(t.min()), float(t.max())) if len(t) else (None, None)
        out[s] = {"rows": int(len(part)), "frauds": int(part["label"].sum()), "start": lo, "end": hi}
    return out


def audit_block(base_rate: float, near_miss_rate: float, near_miss_frac: float, t_review: float | None) -> dict:
    """metadata["audit"]: near_miss_threshold = near_miss_frac * t_review (null when t_review is null)."""
    return {
        "base_rate": float(base_rate),
        "near_miss_rate": float(near_miss_rate),
        "near_miss_frac": float(near_miss_frac),
        "near_miss_threshold": None if t_review is None else float(near_miss_frac) * float(t_review),
    }


def select_selftest_rows(p: np.ndarray, ood: np.ndarray, policy: Any) -> list[int]:
    """Deterministic golden rows spanning the tiers (non-OOD val rows only): the top score, the lowest BLOCK,
    the highest and lowest REVIEW, the highest ALLOW (near miss), the median and the lowest score."""
    p = np.asarray(p, dtype=np.float64)
    order = np.argsort(-p, kind="stable")
    order = order[~np.asarray(ood, dtype=bool)[order]]
    if order.size == 0:
        return []
    tiers = policy.decide_many(p[order])
    picks = [int(order[0])]
    for tier in ("BLOCK", "REVIEW", "ALLOW"):
        idx = np.flatnonzero(tiers == tier)
        if idx.size:
            picks += [int(order[idx[0]]), int(order[idx[-1]])]
    picks.append(int(order[order.size // 2]))
    seen: dict[int, None] = {}
    for i in picks:
        seen.setdefault(i, None)
    return list(seen)


def selftest_record(booster: Any, platt: Any, policy: Any, guard: Any, row: Any) -> dict:
    """One golden row, computed exactly the way the online path does (single-row predict, num_threads=1)."""
    from fraudrt.features import RAW_INPUTS, features_from_raw, raw_row

    inputs = {c: float(row[c]) for c in RAW_INPUTS}
    raw = raw_row(inputs)
    raw_score = float(predict_raw(booster, features_from_raw(raw))[0])
    p = float(platt(np.array([raw_score], dtype=np.float64))[0])
    ood = bool(guard.is_ood(raw)[0])
    return {
        "transaction_id": str(row["transaction_id"]),
        "event_time": float(row["event_time"]),
        "inputs": inputs,
        "raw_score": raw_score,
        "p": p,
        "decision": policy.decide(p, ood),
    }


def check_selftest(booster: Any, metadata: dict) -> list[str]:
    """Recompute every golden row from its inputs; returns mismatch descriptions (empty = bit-exact)."""
    from fraudrt.features import features_from_raw, raw_row
    from fraudrt.modeling.calibration import Platt
    from fraudrt.modeling.policy import Policy
    from fraudrt.serving.ood import OodGuard

    platt = Platt.from_dict(metadata["calibration"])
    policy = Policy.from_dict(metadata["policy"])
    guard = OodGuard.from_metadata(metadata)
    bad = []
    for row in metadata["selftest"]:
        raw = raw_row(row["inputs"])
        r = float(predict_raw(booster, features_from_raw(raw))[0])
        p = float(platt(np.array([r], dtype=np.float64))[0])
        d = policy.decide(p, bool(guard.is_ood(raw)[0]))
        if r != row["raw_score"] or p != row["p"] or d != row["decision"]:
            bad.append(f"{row['transaction_id']}: raw {r!r} vs {row['raw_score']!r}, p {p!r} vs {row['p']!r}, "
                       f"{d} vs {row['decision']}")
    return bad


def train_artifact(
    df: Any,
    dataset: str,
    *,
    models_dir: Any,
    audit: dict,
    data_md5: dict | None = None,
    points: Sequence[dict[str, Any]] | None = None,
    max_rounds: int = MAX_ROUNDS,
    quick: bool = False,
    update_latest: bool = True,
    extra: dict | None = None,
) -> TrainResult:
    """Fit the LR baseline and the LightGBM grid on train/val, slice to k trees, calibrate, fit the policy,
    build every metadata block and save the artifact. Test rows are dropped on entry and never touched.

    ``audit`` holds ``base_rate``, ``near_miss_rate`` and ``near_miss_frac`` (from ``cfg.audit``).
    ``extra`` is merged into the metadata (e.g. processed-file md5s).
    """
    from fraudrt.features import FEATURE_ORDER as FO, RAW_INPUTS, build_features, raw_matrix
    from fraudrt.modeling import artifact as art
    from fraudrt.modeling.calibration import fit_platt
    from fraudrt.modeling.logreg import fit_logreg_grid
    from fraudrt.modeling.metrics import calibration_summary, policy_metrics, ranking_metrics
    from fraudrt.modeling.policy import fit_policy
    from fraudrt.serving.ood import OodGuard

    t_start = time.perf_counter()
    splits = split_info(df, dataset)  # row/fraud counts and window bounds only (fixed by the split table)
    df = df[df["split"].isin(("train", "val"))]  # the protocol: train/val only, test never enters
    tr = df[df["split"] == "train"].reset_index(drop=True)
    va = df[df["split"] == "val"].reset_index(drop=True)
    X_tr, y_tr = build_features(tr), tr["label"].to_numpy().astype(np.int64)
    X_va, y_va = build_features(va), va["label"].to_numpy().astype(np.int64)

    baseline = fit_logreg_grid(X_tr, y_tr, X_va, y_va)
    grid = run_grid(X_tr, y_tr, X_va, y_va, points, max_rounds)
    booster = grid.booster  # sliced to k trees: everything below uses only this booster
    k = grid.k

    raw_va = predict_raw(booster, X_va)
    platt = fit_platt(raw_va, y_va)
    p_va = platt(raw_va)
    train_raw = raw_matrix(tr)
    envelope = art.ood_envelope(train_raw)
    guard = OodGuard.from_envelope(envelope, art.ZERO_PADDED_MIN)
    ood_va = guard.is_ood(raw_matrix(va))
    policy = fit_policy(p_va, y_va, ood_va)
    tiers_va = policy.decide_many(p_va, ood_va)

    gains = gain_importance(booster)
    top8 = list(gains)[:8]
    drift = art.drift_reference(X_tr, p_va, top8)
    reasons = art.reason_reference(raw_matrix(tr[tr["label"] == 0]))
    selftest = [selftest_record(booster, platt, policy, guard, va.iloc[i])
                for i in select_selftest_rows(p_va, ood_va, policy)]

    val_lgbm = ranking_metrics(y_va, raw_va)
    val_lr = ranking_metrics(y_va, baseline.decision_function(X_va))
    val_metrics = {
        "label": VAL_LABEL,
        "lgbm": val_lgbm,
        "baseline_lr": val_lr,
        "calibration": calibration_summary(p_va, y_va),
        "policy": policy_metrics(y_va, tiers_va, va["amount"].to_numpy(), window_days=window_days(
            dataset, "val", va["event_time"].to_numpy()), ood=ood_va, model_tiers=policy.decide_many(p_va)),
    }

    notes: list[str] = []
    if quick:
        notes.append(f"QUICK RUN (--quick): reduced grid {len(grid.results)} config(s), max {max_rounds} rounds; "
                     "not the plan's full grid, do not report these numbers")
    if max(grid.choice.best_val_ap, val_lgbm["pr_auc"]) >= SEPARABILITY_AP:
        notes.append(
            f"SEPARABILITY WARNING: val PR-AUC = {val_lgbm['pr_auc']:.3f} (in-sample to selection). The classes "
            "are (near-)perfectly separable on this dataset, consistent with the audit (single features reach "
            "AUC 1.000); these metrics are not evidence of model quality and the grid/iteration choices carry "
            "no information."
        )
    if k == grid.max_rounds:
        notes.append(f"k hit the {grid.max_rounds}-round cap: val AP stays within {ITERATION_TOL} of its best "
                     "while val log-loss keeps falling (reported, not tuned)")
    if policy.t_block is None:
        notes.append("no BLOCK tier: no val cut point reached precision >= 0.90 with >= 10 frauds")
    notes.append(SELFTEST_NOTE)
    notes.append("metrics.test is null by design: test is scored once after freezing by `fraudrt evaluate` "
                 f"(reports/metrics/eval_{dataset}.json); nothing flows back into the artifact")

    params = make_params(grid.choice.point)
    meta: dict[str, Any] = {
        "artifact_version": art.ARTIFACT_VERSION,
        "created_at": time.time(),
        "feature_order": list(FO),
        "raw_inputs": list(RAW_INPUTS),
        "input_bounds": art.INPUT_BOUNDS,
        "ood": {"envelope": envelope, "margin": art.OOD_MARGIN, "zero_padded_min": art.ZERO_PADDED_MIN,
                "val_ood_rows": int(ood_va.sum())},
        "calibration": platt.to_dict(),
        "policy": policy.to_dict(),
        "audit": audit_block(audit["base_rate"], audit["near_miss_rate"], audit["near_miss_frac"], policy.t_review),
        "reasons": reasons,
        "drift_reference": drift,
        "selftest": selftest,
        "best_iteration": k,
        "params": params,
        "grid_choice": dict(grid.choice.point),
        "grid": {
            "values": {key: sorted({r.point[key] for r in grid.results}) for key in GRID_KEYS},
            "n_configs": len(grid.results),
            "max_rounds": grid.max_rounds,
            "config_rule": f"within {CONFIG_TOL} of the best val AP: smallest num_leaves, then highest val AP",
            "iteration_rule": f"lowest val log-loss among iterations within {ITERATION_TOL} of the best val AP",
            "quick": bool(quick),
        },
        "metrics": {"val": val_metrics, "test": None},
        "baseline_lr": {"C": baseline.C, "class_weight": baseline.class_weight,
                        "val_ap": val_lr["pr_auc"], "file": "baseline_lr.json"},
        "gain_importance": gains,
        "split": splits,
        "data_md5": dict(data_md5 or {}),
        "versions": art.library_versions(),
        "seed": int(BASE_PARAMS["seed"]),
        "notes": notes,
    }
    meta.update(extra or {})

    rows = grid.rows()
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    path = art.save_artifact(models_dir, dataset, booster, meta,
                             {"baseline_lr.json": baseline.to_json(), "grid.csv": buf.getvalue()},
                             update_latest=update_latest)
    meta = art.read_metadata(path)
    report = {
        "dataset": dataset,
        "model_id": meta["model_id"],
        "artifact": str(path),
        "created_at": meta["created_at"],
        "quick": bool(quick),
        "protocol": "every choice uses train/val only; test is scored once by `fraudrt evaluate` after freezing",
        "split": meta["split"],
        "features": list(FO),
        "lgbm": {
            "base_params": BASE_PARAMS,
            "grid": rows,
            "choice": meta["grid_choice"],
            "k": k,
            "k_at_cap": k == grid.max_rounds,
            "max_rounds": grid.max_rounds,
            "chosen_best_val_ap": grid.choice.best_val_ap,
            "chosen_val_ap_at_k_lgb_metric": float(grid.choice.val_ap[k - 1]),
            "rules": {"config": meta["grid"]["config_rule"], "iteration": meta["grid"]["iteration_rule"]},
            "gain_importance": gains,
            "top_features": top8,
            "grid_seconds": float(sum(r.seconds for r in grid.results)),
        },
        "baseline_lr": {"choice": {"C": baseline.C, "class_weight": baseline.class_weight}, "grid": baseline.grid},
        "calibration": meta["calibration"],
        "policy": meta["policy"],
        "audit": meta["audit"],
        "ood": {k_: v for k_, v in meta["ood"].items() if k_ != "envelope"},
        "metrics_val": meta["metrics"]["val"],
        "selftest_rows": len(selftest),
        "notes": notes,
        "seconds": time.perf_counter() - t_start,
    }
    return TrainResult(path=path, metadata=meta, grid=grid, baseline=baseline, report=report)
