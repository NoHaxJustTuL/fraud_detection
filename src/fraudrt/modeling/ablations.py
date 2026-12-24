"""Post-hoc stress tests and ablations (``fraudrt ablate --dataset zenodo_v7|ulb`` ->
``reports/metrics/ablate_<ds>.json`` + ``reports/figures/ablate_<ds>_*.png``).

**These are post-hoc stress tests, not model selection.** Every variant is trained on the TRAIN split with
the FROZEN configuration of the dataset's artifact (LightGBM: the grid choice and exactly ``k`` rounds;
LR: the C / class_weight stored in ``baseline_lr.json``) and evaluated on the TEST split, as planning did.
Nothing here feeds back into the frozen artifacts. Feature ranks come from the TRAIN split only
(univariate separation ``max(AUC, 1 - AUC)``, :func:`fraudrt.data.audit.univariate_auc`).

Zenodo stress suite (PLAN.md "Experiments"); the four key ablations run first:

1. drop {v12, v14, v17, amount} (amount enters the model as ``log1p_amount``);
2. drop the top 12 features;
3. add 2 SD Gaussian noise (to every feature of the train AND test rows, SD = the feature's train SD);
4. shuffle the training labels (a pipeline sanity check: test AP should collapse towards the fraud base rate).

Then: drop the top 4 through top 20; noise 0.5 to 4 SD (several seeds, common random numbers across SDs);
one-sided label flips (20% and 50% of training frauds relabelled 0; legit rows are never touched); and a
learning curve from 1 to all training frauds (all legit train rows kept; k = 1 exhaustively).

ULB: the same flip test; ``is_unbalance`` (LightGBM only); an hour-of-day feature (``(event_time mod 86400)
// 3600``; the ULB clock is nominal, and planning looked at the test window in this check); and a manual
SMOTE (sklearn ``NearestNeighbors``; imblearn is not installed) balancing the train frauds. ULB rows also get
bootstrap CIs and a paired-bootstrap difference against the frozen-config refit.

:func:`policy_sweep` (alerts vs precision / recall of known frauds over thresholds) backs notebook 03.
"""

from __future__ import annotations

import logging
import time
import warnings
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Callable, Iterable, Sequence

import numpy as np

from fraudrt.modeling import metrics as M

log = logging.getLogger(__name__)

SEED = 42
NUM_THREADS = 4
BOOTSTRAP_B = 1000
NAMED_DROP: tuple[str, ...] = ("v12", "v14", "v17", "log1p_amount")
MODELS: tuple[str, ...] = ("lgbm", "lr")

POST_HOC_LABEL = (
    "POST-HOC STRESS TESTS: every variant is trained on the train split with the frozen configuration "
    "(LightGBM grid choice and k rounds; LR choice from baseline_lr.json) and evaluated on the TEST split, as in "
    "planning. They probe the data and the pipeline; they did not choose anything and do not feed back into "
    "the frozen artifacts."
)

ZENODO_FAMILIES: tuple[str, ...] = ("reference", "key", "drop_top", "noise", "shuffle", "label_flip",
                                    "learning_curve")
ULB_FAMILIES: tuple[str, ...] = ("reference", "label_flip", "is_unbalance", "hour", "smote")
KEY_SUITES: dict[str, tuple[str, ...]] = {
    "zenodo": ("reference", "key"),
    "ulb": ("reference", "label_flip", "is_unbalance", "hour"),
}


# ------------------------------------------------------------------------------------- plan
@dataclass(frozen=True)
class Plan:
    """Which families run (in order) and their settings. Defaults are the PLAN.md suite."""

    families: tuple[str, ...] = ZENODO_FAMILIES
    named_drop: tuple[str, ...] = NAMED_DROP
    key_top: int = 12
    key_noise_sd: float = 2.0
    drop_top: tuple[int, ...] = tuple(range(4, 21))
    noise_sd: tuple[float, ...] = (0.5, 1.0, 1.5, 2.0, 3.0, 4.0)
    noise_seeds: int = 3
    shuffle_seeds: int = 3
    flip_fracs: tuple[float, ...] = (0.2, 0.5)
    flip_seeds: int = 5
    learning_curve: tuple[int, ...] = (1, 2, 3, 5, 10, 20, 30, 40)  # all train frauds is always added
    lc_draws: int = 10
    lc_exhaustive_single: bool = True
    smote_k: int = 5
    smote_ratio: float = 1.0  # synthetic frauds until frauds = ratio x legit (imblearn's default "auto" = 1)
    ci_families: tuple[str, ...] = ("reference", "key", "drop_top")
    rounds: int | None = None  # None = the artifact's k
    checks: str = "zenodo_v7"  # which planning expectations apply: "zenodo_v7" | "ulb"

    def describe(self) -> dict:
        return {k: (list(v) if isinstance(v, tuple) else v) for k, v in self.__dict__.items()}


def default_plan(dataset: str, suite: str = "full") -> Plan:
    """The PLAN.md suite for a dataset: the Zenodo stress suite, or the ULB flip / is_unbalance / hour / SMOTE
    set. ``suite="key"`` keeps the cut-list-friendly part (Zenodo: the four key ablations)."""
    if suite not in ("full", "key"):
        raise ValueError(f"unknown suite {suite!r}")
    if dataset == "ulb":
        fams = KEY_SUITES["ulb"] if suite == "key" else ULB_FAMILIES
        return Plan(families=fams, flip_seeds=3, ci_families=ULB_FAMILIES, checks="ulb")
    return Plan(families=KEY_SUITES["zenodo"] if suite == "key" else ZENODO_FAMILIES)


# ------------------------------------------------------------------------------------- data
@dataclass(frozen=True)
class SplitData:
    """Train and test matrices for one variant (columns named by ``names``)."""

    X_train: np.ndarray
    y_train: np.ndarray
    X_test: np.ndarray
    y_test: np.ndarray
    names: tuple[str, ...]

    @classmethod
    def from_frame(cls, df: Any) -> "SplitData":
        """The canonical frame's train and test splits in FEATURE_ORDER (val is not used: config and k are frozen)."""
        from fraudrt.features import FEATURE_ORDER, build_features

        tr, te = df[df["split"] == "train"], df[df["split"] == "test"]
        return cls(build_features(tr), tr["label"].to_numpy().astype(np.int64),
                   build_features(te), te["label"].to_numpy().astype(np.int64), tuple(FEATURE_ORDER))

    @property
    def train_frauds(self) -> int:
        return int(self.y_train.sum())

    def drop(self, features: Iterable[str]) -> "SplitData":
        """Remove the named columns from train and test."""
        gone = set(features)
        unknown = gone - set(self.names)
        if unknown:
            raise KeyError(f"unknown features {sorted(unknown)}")
        keep = [j for j, n in enumerate(self.names) if n not in gone]
        return replace(self, X_train=self.X_train[:, keep], X_test=self.X_test[:, keep],
                       names=tuple(self.names[j] for j in keep))

    def with_noise(self, sd: float, seed: int) -> "SplitData":
        """Add N(0, (sd x train SD_j)^2) to every column j of train and test. The standard-normal draws depend
        only on ``seed``, so the same seed gives common random numbers across ``sd``."""
        rng = np.random.default_rng(seed)
        scale = float(sd) * self.X_train.std(axis=0)
        return replace(self, X_train=self.X_train + rng.standard_normal(self.X_train.shape) * scale,
                       X_test=self.X_test + rng.standard_normal(self.X_test.shape) * scale)

    def with_train_labels(self, y: np.ndarray) -> "SplitData":
        y = np.asarray(y).astype(np.int64)
        if y.shape != self.y_train.shape:
            raise ValueError("label vector length differs from the train rows")
        return replace(self, y_train=y)

    def with_train_rows(self, idx: np.ndarray) -> "SplitData":
        idx = np.asarray(idx, dtype=np.int64)
        return replace(self, X_train=self.X_train[idx], y_train=self.y_train[idx])

    def with_feature(self, name: str, train_col: np.ndarray, test_col: np.ndarray) -> "SplitData":
        """Append one column to train and test."""
        return replace(self, X_train=np.column_stack([self.X_train, np.asarray(train_col, dtype=np.float64)]),
                       X_test=np.column_stack([self.X_test, np.asarray(test_col, dtype=np.float64)]),
                       names=(*self.names, name))

    def with_extra_train(self, X_new: np.ndarray, y_new: np.ndarray) -> "SplitData":
        """Append synthetic training rows (e.g. SMOTE); test is untouched."""
        return replace(self, X_train=np.vstack([self.X_train, np.asarray(X_new, dtype=np.float64)]),
                       y_train=np.concatenate([self.y_train, np.asarray(y_new).astype(np.int64)]))


# ---------------------------------------------------------------------------------- operations
def rank_features(X_train: np.ndarray, y_train: np.ndarray, names: Sequence[str]) -> list[dict]:
    """Features ranked by univariate separation ``max(AUC, 1 - AUC)`` on the TRAIN rows (stable on ties)."""
    from fraudrt.data.audit import separation, univariate_auc

    auc = univariate_auc(X_train, y_train)
    sep = separation(auc)
    order = np.argsort(-sep, kind="stable")
    return [{"rank": r + 1, "feature": names[j], "auc": float(auc[j]), "separation": float(sep[j])}
            for r, j in enumerate(order)]


def one_sided_flip(y: np.ndarray, frac: float, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Relabel ``round(frac x n_frauds)`` (half up) randomly chosen frauds as 0; legit labels never change.
    Returns (new labels, flipped row indices)."""
    y = np.asarray(y).astype(np.int64)
    frauds = np.flatnonzero(y == 1)
    n_flip = int(np.floor(float(frac) * frauds.size + 0.5))
    flipped = np.sort(np.random.default_rng(seed).choice(frauds, size=n_flip, replace=False))
    out = y.copy()
    out[flipped] = 0
    return out, flipped


def shuffled_labels(y: np.ndarray, seed: int) -> np.ndarray:
    """A random permutation of the labels (same fraud count, no relation to the features)."""
    return np.random.default_rng(seed).permutation(np.asarray(y).astype(np.int64))


def smote(X_min: np.ndarray, n_new: int, k: int = 5, seed: int = SEED) -> np.ndarray:
    """Manual SMOTE: each synthetic row is ``x + u (x_nn - x)`` with ``x`` a random minority row, ``x_nn`` one
    of its ``k`` nearest minority neighbours (Euclidean, sklearn NearestNeighbors) and ``u ~ U(0, 1)``."""
    from sklearn.neighbors import NearestNeighbors

    X_min = np.asarray(X_min, dtype=np.float64)
    if len(X_min) < 2 or n_new <= 0:
        return np.zeros((0, X_min.shape[1]))
    k = min(int(k), len(X_min) - 1)
    nbrs = NearestNeighbors(n_neighbors=k + 1).fit(X_min).kneighbors(X_min, return_distance=False)[:, 1:]
    rng = np.random.default_rng(seed)
    base = rng.integers(0, len(X_min), size=int(n_new))
    nb = nbrs[base, rng.integers(0, k, size=int(n_new))]
    gap = rng.random((int(n_new), 1))
    return X_min[base] + gap * (X_min[nb] - X_min[base])


def hour_of_day(event_time: np.ndarray) -> np.ndarray:
    """UTC hour of day ``(t mod 86400) // 3600`` (for ULB: hours since the nominal midnight anchor)."""
    return np.floor(np.mod(np.asarray(event_time, dtype=np.float64), 86_400.0) / 3_600.0)


# ------------------------------------------------------------------------------------ fitting
@dataclass(frozen=True)
class Frozen:
    """The frozen configuration every variant is trained with."""

    point: dict
    rounds: int
    lr_C: float
    lr_class_weight: str | None
    num_threads: int = NUM_THREADS

    @classmethod
    def from_artifact(cls, art: Any, *, num_threads: int = NUM_THREADS, rounds: int | None = None) -> "Frozen":
        from fraudrt.modeling.evaluate import load_baseline

        lr = load_baseline(art.path)
        return cls(point=dict(art.metadata["grid_choice"]), rounds=int(rounds or art.metadata["best_iteration"]),
                   lr_C=float(lr.C), lr_class_weight=lr.class_weight, num_threads=int(num_threads))

    def describe(self, k: int) -> dict:
        from fraudrt.modeling.lgbm import make_params

        return {
            "lgbm": {"params": {**make_params(self.point), "num_threads": self.num_threads},
                     "rounds": self.rounds, "artifact_k": int(k),
                     "rounds_note": "the artifact's k (frozen)" if self.rounds == int(k)
                     else f"REDUCED: {self.rounds} rounds instead of the artifact's k = {k}"},
            "lr": {"C": self.lr_C, "class_weight": self.lr_class_weight, "max_iter": 1000,
                   "source": "baseline_lr.json choice (StandardScaler refitted on each variant's train rows)"},
        }


def fit_lgbm(data: SplitData, frozen: Frozen, overrides: dict | None = None) -> Any:
    """LightGBM with the frozen params (+ ``overrides``) for ``frozen.rounds`` rounds on the train rows."""
    import lightgbm as lgb

    from fraudrt.modeling.lgbm import make_params

    params = make_params(frozen.point)
    params["num_threads"] = frozen.num_threads
    params.update(overrides or {})
    if params.get("is_unbalance"):
        params.pop("scale_pos_weight", None)  # LightGBM refuses both together
    ds = lgb.Dataset(np.asarray(data.X_train, dtype=np.float64), label=data.y_train, feature_name=list(data.names))
    return lgb.train(params, ds, num_boost_round=int(frozen.rounds))


def fit_lr(data: SplitData, frozen: Frozen) -> tuple[Any, bool]:
    """StandardScaler + LogisticRegression with the frozen C / class_weight; (model, converged)."""
    from sklearn.exceptions import ConvergenceWarning
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler

    from fraudrt.modeling.logreg import MAX_ITER, LRBaseline

    scaler = StandardScaler().fit(data.X_train)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ConvergenceWarning)
        lr = LogisticRegression(C=frozen.lr_C, class_weight=frozen.lr_class_weight, max_iter=MAX_ITER).fit(
            scaler.transform(data.X_train), data.y_train)
    converged = not any(issubclass(w.category, ConvergenceWarning) for w in caught)
    model = LRBaseline(mean=np.asarray(scaler.mean_, dtype=np.float64), scale=np.asarray(scaler.scale_),
                       coef=np.asarray(lr.coef_[0], dtype=np.float64), intercept=float(lr.intercept_[0]),
                       C=frozen.lr_C, class_weight=frozen.lr_class_weight)
    return model, converged


def variant_scores(data: SplitData, frozen: Frozen, models: Sequence[str] = MODELS,
                   lgbm_overrides: dict | None = None,
                   checkpoints: Sequence[int] = ()) -> tuple[dict[str, np.ndarray], dict]:
    """Fit the requested models on the variant's train rows; their test scores and fit facts. ``checkpoints``
    adds the LightGBM test PR-AUC after fewer rounds (same booster, ``num_iteration``) as a fact."""
    scores: dict[str, np.ndarray] = {}
    facts: dict[str, Any] = {}
    if "lgbm" in models:
        bst = fit_lgbm(data, frozen, lgbm_overrides)
        scores["lgbm"] = np.asarray(bst.predict(data.X_test, raw_score=True, num_threads=frozen.num_threads))
        if checkpoints:
            facts["lgbm_pr_auc_by_rounds"] = {
                str(k): M.average_precision(data.y_test, bst.predict(data.X_test, raw_score=True, num_iteration=k,
                                                                     num_threads=frozen.num_threads))
                for k in sorted({int(c) for c in checkpoints if 0 < int(c) <= frozen.rounds} | {frozen.rounds})}
    if "lr" in models:
        lr, converged = fit_lr(data, frozen)
        scores["lr"] = lr.decision_function(data.X_test)
        facts["lr_converged"] = converged
    return scores, facts


# ------------------------------------------------------------------------------------- runner
@dataclass
class _Runner:
    """Runs variants, collects flat result rows and (for CI families) bootstrap summaries."""

    base: SplitData
    frozen: Frozen
    plan: Plan
    B: int
    seed: int
    rows: list[dict] = field(default_factory=list)
    _ref_samples: dict[str, np.ndarray] = field(default_factory=dict)
    _ref_point: dict[str, float] = field(default_factory=dict)

    def run(self, family: str, name: str, data: SplitData, *, setting: Any = None, seed: int | None = None,
            models: Sequence[str] = MODELS, lgbm_overrides: dict | None = None, checkpoints: Sequence[int] = (),
            **extra: Any) -> dict:
        t0 = time.perf_counter()
        scores, facts = variant_scores(data, self.frozen, models, lgbm_overrides, checkpoints)
        y = data.y_test
        row: dict[str, Any] = {"family": family, "name": name, "setting": setting, "seed": seed,
                               "n_features": len(data.names), "train_rows": int(len(data.y_train)),
                               "train_frauds": data.train_frauds}
        for m in MODELS:
            s = scores.get(m)
            row[f"{m}_pr_auc"] = M.average_precision(y, s) if s is not None else None
            row[f"{m}_roc_auc"] = M.roc_auc(y, s) if s is not None else None
        row.update(facts)
        if family in self.plan.ci_families and self.B > 0:
            self._add_ci(row, scores, y, is_reference=family == "reference")
        row.update(extra)
        row["seconds"] = time.perf_counter() - t0
        self.rows.append(row)
        log.info("ablate %-14s %-40s lgbm %s lr %s (%.1fs)", family, name, _fmt(row["lgbm_pr_auc"]),
                 _fmt(row["lr_pr_auc"]), row["seconds"])
        return row

    def _add_ci(self, row: dict, scores: dict[str, np.ndarray], y: np.ndarray, *, is_reference: bool) -> None:
        for m, s in scores.items():
            r = M.RankedScores.from_scores(y, s)
            samples = M.bootstrap({m: r.average_precision}, len(y), self.B, self.seed)[m]
            row[f"{m}_pr_auc_ci95"] = M.summarize(row[f"{m}_pr_auc"], samples)["ci95"]
            if is_reference:
                self._ref_samples[m], self._ref_point[m] = samples, row[f"{m}_pr_auc"]
            elif m in self._ref_samples:
                d = M.paired_delta_summary(row[f"{m}_pr_auc"], self._ref_point[m], samples, self._ref_samples[m])
                row[f"{m}_delta_vs_reference"] = {"point": d["point"], "ci95": d["ci95"],
                                                  "ci_excludes_0": d["ci_excludes_0"]}


def _fmt(x: float | None) -> str:
    return "  -   " if x is None or not np.isfinite(x) else f"{x:.4f}"


# ---------------------------------------------------------------------------------- families
def _reference(r: _Runner, **_: Any) -> None:
    r.run("reference", "frozen config, all features (refit)", r.base)


def _key(r: _Runner, top: list[str], **_: Any) -> None:
    p, d = r.plan, r.base
    named = [f for f in p.named_drop if f in d.names]
    r.run("key", "drop {" + ", ".join("amount" if f == "log1p_amount" else f for f in named) + "}",
          d.drop(named), setting=named)
    r.run("key", f"drop top {p.key_top}", d.drop(top[:p.key_top]), setting=p.key_top, dropped=top[:p.key_top])
    r.run("key", f"noise {p.key_noise_sd:g} SD", d.with_noise(p.key_noise_sd, 0), setting=p.key_noise_sd, seed=0)
    r.run("key", "shuffled labels", d.with_train_labels(shuffled_labels(d.y_train, 0)), seed=0)


def _drop_top(r: _Runner, top: list[str], **_: Any) -> None:
    for k in r.plan.drop_top:
        if k < len(top):
            r.run("drop_top", f"drop top {k}", r.base.drop(top[:k]), setting=int(k), dropped=top[:k])


def _noise(r: _Runner, **_: Any) -> None:
    for sd in r.plan.noise_sd:
        for s in range(r.plan.noise_seeds):
            r.run("noise", f"noise {sd:g} SD", r.base.with_noise(sd, s), setting=float(sd), seed=s)


def _shuffle(r: _Runner, **_: Any) -> None:
    for s in range(r.plan.shuffle_seeds):
        r.run("shuffle", "shuffled labels", r.base.with_train_labels(shuffled_labels(r.base.y_train, s)), seed=s)


def _label_flip(r: _Runner, **_: Any) -> None:
    for frac in r.plan.flip_fracs:
        for s in range(r.plan.flip_seeds):
            y, flipped = one_sided_flip(r.base.y_train, frac, s)
            r.run("label_flip", f"flip {frac:.0%} of train frauds to 0", r.base.with_train_labels(y),
                  setting=float(frac), seed=s, flipped=int(flipped.size))


def _learning_curve(r: _Runner, **_: Any) -> None:
    y = r.base.y_train
    frauds, legit = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    sizes = sorted({min(int(k), frauds.size) for k in r.plan.learning_curve if k >= 1} | {int(frauds.size)})
    rng = np.random.default_rng(SEED)
    for k in sizes:
        if k == frauds.size:
            subsets = [frauds]
        elif k == 1 and r.plan.lc_exhaustive_single:
            subsets = [frauds[[i]] for i in range(frauds.size)]
        else:
            subsets = [rng.choice(frauds, size=k, replace=False) for _ in range(r.plan.lc_draws)]
        for draw, pick in enumerate(subsets):
            idx = np.sort(np.concatenate([legit, pick]))
            r.run("learning_curve", f"{k} train fraud{'' if k == 1 else 's'}", r.base.with_train_rows(idx),
                  setting=int(k), seed=draw)


def _is_unbalance(r: _Runner, **_: Any) -> None:
    r.run("is_unbalance", "LightGBM is_unbalance=True", r.base, models=("lgbm",),
          lgbm_overrides={"is_unbalance": True}, checkpoints=(50, 100, 200, 400),
          note="AP of an is_unbalance model depends strongly on the round count (see lgbm_pr_auc_by_rounds); "
               "the frozen k was chosen for the unweighted model")


def _hour(r: _Runner, hours: tuple[np.ndarray, np.ndarray] | None = None, **_: Any) -> None:
    if hours is None:
        return
    r.run("hour", "+ hour-of-day feature", r.base.with_feature("hour", *hours),
          note="planning looked at the ULB test window in this check")


def _smote(r: _Runner, **_: Any) -> None:
    y = r.base.y_train
    n_new = int(round(r.plan.smote_ratio * int((y == 0).sum()))) - int(y.sum())
    X_new = smote(r.base.X_train[y == 1], n_new, r.plan.smote_k, SEED)
    r.run("smote", f"SMOTE k={r.plan.smote_k} to {r.plan.smote_ratio:g}:1", r.base.with_extra_train(
        X_new, np.ones(len(X_new), dtype=np.int64)), setting=float(r.plan.smote_ratio), synthetic_rows=len(X_new))


FAMILIES: dict[str, Callable[..., None]] = {
    "reference": _reference, "key": _key, "drop_top": _drop_top, "noise": _noise, "shuffle": _shuffle,
    "label_flip": _label_flip, "learning_curve": _learning_curve, "is_unbalance": _is_unbalance, "hour": _hour,
    "smote": _smote,
}


# ---------------------------------------------------------------------------------- summaries
def summarize_rows(rows: list[dict]) -> dict:
    """{family: [{"setting", "n", "<model>": {"mean", "min", "max", "median"}}]} of test PR-AUC per setting."""
    out: dict[str, list[dict]] = {}
    for fam in dict.fromkeys(r["family"] for r in rows):
        groups: dict[str, list[dict]] = {}
        for r in rows:
            if r["family"] == fam:
                groups.setdefault(repr(r["setting"]) + "|" + r["name"], []).append(r)
        items = []
        for grp in groups.values():
            item: dict[str, Any] = {"name": grp[0]["name"], "setting": grp[0]["setting"], "n": len(grp)}
            for m in MODELS:
                v = np.array([g[f"{m}_pr_auc"] for g in grp if g[f"{m}_pr_auc"] is not None], dtype=np.float64)
                item[m] = ({"mean": float(v.mean()), "median": float(np.median(v)), "min": float(v.min()),
                            "max": float(v.max())} if v.size else None)
            items.append(item)
        out[fam] = items
    return out


def first_drop_below(rows: list[dict], model: str, threshold: float = 0.9) -> int | None:
    """Smallest k in the drop-top sweep whose test PR-AUC is below ``threshold``."""
    ks = sorted((r["setting"], r[f"{model}_pr_auc"]) for r in rows if r["family"] == "drop_top")
    return next((k for k, ap in ks if ap is not None and ap < threshold), None)


def _row(rows: list[dict], family: str, setting: Any = None, name: str | None = None) -> dict | None:
    for r in rows:
        if r["family"] != family:
            continue
        if (setting is None or r["setting"] == setting) and (name is None or r["name"] == name):
            return r
    return None


def planning_checks(checks: str, rows: list[dict]) -> dict:
    """Planning expectations (PLAN.md) for ``checks`` ("ulb" or "zenodo_v7") against the observed rows;
    rows that did not run give ``ok: None``."""
    from fraudrt.modeling.transfer import check

    def get(family: str, model: str, setting: Any = None) -> float | None:
        r = _row(rows, family, setting)
        return None if r is None else r[f"{model}_pr_auc"]

    if checks == "ulb":
        ref, hour = get("reference", "lgbm"), get("hour", "lgbm")
        return {
            "reference_lgbm_pr_auc": check(ref, {"expected": 0.801, "tolerance": 0.01}),
            "reference_lr_pr_auc": check(get("reference", "lr"), {"expected": 0.75, "tolerance": 0.01}),
            "is_unbalance_lgbm_pr_auc": check(get("is_unbalance", "lgbm"), {"expected": 0.35, "tolerance": 0.1}),
            "hour_lgbm_pr_auc": check(hour, {"expected": 0.802, "tolerance": 0.01}),
            "hour_minus_reference_lgbm": {**check(None if hour is None or ref is None else hour - ref,
                                                  {"min": -0.01, "max": 0.01}),
                                          "planning": "0.8014 vs 0.8020 (no gain)"},
        }
    sh = [r["lgbm_pr_auc"] for r in rows if r["family"] in ("key", "shuffle") and r["name"] == "shuffled labels"]
    return {
        "reference_lgbm_pr_auc": check(get("reference", "lgbm"), {"expected": 1.0, "tolerance": 0.001}),
        "reference_lr_pr_auc": check(get("reference", "lr"), {"expected": 1.0, "tolerance": 0.001}),
        "drop_top8_lgbm_pr_auc": check(get("drop_top", "lgbm", 8), {"min": 0.96}),
        "drop_top8_lr_pr_auc": check(get("drop_top", "lr", 8), {"min": 0.96}),
        "drop_top12_lgbm_pr_auc": check(get("drop_top", "lgbm", 12), {"max": 0.9}),
        "drop_top12_lr_pr_auc": check(get("drop_top", "lr", 12), {"max": 0.9}),
        "first_k_below_0.9_lgbm": check(first_drop_below(rows, "lgbm"), {"min": 9, "max": 12}),
        "first_k_below_0.9_lr": check(first_drop_below(rows, "lr"), {"min": 9, "max": 12}),
        "shuffled_labels_max_lgbm_pr_auc": check(max(sh) if sh else None, {"max": 0.05}),
    }


# ------------------------------------------------------------------------------------ figures
def _plt():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    return plt


def plot_curves(path: Path, summary: list[dict], xlabel: str, title: str, *, refs: Sequence[tuple[float, str]] = (),
                logx: bool = False) -> Path:
    """Test PR-AUC vs a sweep setting: one 2px line per model (mean), min-max band when seeds repeat."""
    from fraudrt.modeling.evaluate import INK, INK2, PALETTE, SERIES_NAMES, _axes_style

    plt = _plt()
    fig, ax = plt.subplots(figsize=(6.4, 4.2), dpi=150)
    items = sorted(summary, key=lambda it: it["setting"])
    x = np.array([it["setting"] for it in items], dtype=np.float64)
    for m, marker, size in (("lr", "s", 8), ("lgbm", "o", 5)):  # LightGBM on top: the lines often coincide
        pts = [(xi, it[m]) for xi, it in zip(x, items) if it[m] is not None]
        if not pts:
            continue
        xs = np.array([p[0] for p in pts])
        mean = np.array([p[1]["mean"] for p in pts])
        lo = np.array([p[1]["min"] for p in pts])
        hi = np.array([p[1]["max"] for p in pts])
        color = PALETTE["lgbm" if m == "lgbm" else "lr"]
        if np.any(hi > lo):
            ax.fill_between(xs, lo, hi, color=color, alpha=0.15, linewidth=0)
        ax.plot(xs, mean, color=color, linewidth=2, marker=marker, markersize=size, markeredgecolor="white",
                label=SERIES_NAMES[m] + (" (mean; band = min-max over seeds/draws)" if np.any(hi > lo) else ""))
    for yv, label in refs:
        ax.axhline(yv, color=INK2, linewidth=1, linestyle="--")
        ax.text(1.0, yv, f" {label}", transform=ax.get_yaxis_transform(), fontsize=7, color=INK, va="center")
    if logx:
        ax.set_xscale("log")
        ax.set_xticks(x, [f"{v:g}" for v in x])
        ax.minorticks_off()
    ax.set_ylim(-0.02, 1.04)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("test PR-AUC")
    ax.set_title(title, fontsize=9, color=INK, loc="left")
    _axes_style(ax)
    handles, labels = ax.get_legend_handles_labels()
    ax.legend(handles[::-1], labels[::-1], frameon=False, fontsize=8, loc="lower left", labelcolor=INK)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)
    return path


def plot_dots(path: Path, items: list[dict], title: str, *, ref: dict | None = None) -> Path:
    """One row per variant: test PR-AUC of LightGBM and LR (dots; 95% bootstrap CI or min-max whiskers)."""
    from fraudrt.modeling.evaluate import INK, INK2, PALETTE, SERIES_NAMES, _axes_style

    plt = _plt()
    fig, ax = plt.subplots(figsize=(7.2, 0.42 * len(items) + 1.6), dpi=150)
    y = np.arange(len(items))[::-1]
    for m, off, marker in (("lgbm", 0.13, "o"), ("lr", -0.13, "s")):
        color = PALETTE["lgbm" if m == "lgbm" else "lr"]
        first = True
        for yi, it in zip(y, items):
            v = it.get(m)
            if v is None:
                continue
            ax.hlines(yi + off, v["lo"], v["hi"], color=color, linewidth=2, alpha=0.5)
            ax.plot([v["point"]], [yi + off], marker=marker, markersize=7, color=color, markeredgecolor="white",
                    markeredgewidth=1.5, linestyle="none", label=SERIES_NAMES[m] if first else None)
            ax.text(min(v["hi"], 1.0) + 0.01, yi + off, f"{v['point']:.3f}", fontsize=6.5, color=INK, va="center")
            first = False
    if ref:
        for m in ("lgbm", "lr"):
            if ref.get(m) is not None:
                ax.axvline(ref[m], color=PALETTE["lgbm" if m == "lgbm" else "lr"], linewidth=1, linestyle=":")
    ax.set_yticks(y, [it["label"] for it in items], fontsize=7.5)
    ax.set_xlim(-0.02, 1.12)
    ax.set_xlabel("test PR-AUC\nwhiskers: 95% bootstrap CI (single runs) or min-max (n > 1 seeds/draws)",
                  fontsize=8)
    ax.set_title(title, fontsize=9, color=INK, loc="left")
    _axes_style(ax)
    ax.grid(False, axis="y")
    ax.tick_params(axis="y", colors=INK2)
    ax.legend(frameon=False, fontsize=8, loc="lower left", labelcolor=INK)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)
    return path


def _dot_items(rows: list[dict], summary: dict, families: Sequence[str]) -> list[dict]:
    """Rows with a CI become one dot each; multi-seed settings become one dot (mean) with min-max whiskers."""
    items = []
    for fam in families:
        if fam not in summary:
            continue
        for it in summary[fam]:
            label = it["name"] + (f"  (n={it['n']})" if it["n"] > 1 else "")
            entry: dict[str, Any] = {"label": label}
            row = _row(rows, fam, it["setting"], it["name"]) if it["n"] == 1 else None
            for m in MODELS:
                if it[m] is None:
                    entry[m] = None
                elif row is not None and row.get(f"{m}_pr_auc_ci95"):
                    lo, hi = row[f"{m}_pr_auc_ci95"]
                    entry[m] = {"point": it[m]["mean"], "lo": lo, "hi": hi}
                else:
                    entry[m] = {"point": it[m]["mean"], "lo": it[m]["min"], "hi": it[m]["max"]}
            items.append(entry)
    return items


def make_figures(dataset: str, rows: list[dict], summary: dict, figures_dir: Path) -> list[str]:
    """The ablation figures for one dataset (only for families that ran)."""
    figs = Path(figures_dir)
    out: list[Path] = []
    ref = _row(rows, "reference")
    refd = {m: ref[f"{m}_pr_auc"] for m in MODELS} if ref else None
    if "drop_top" in summary:
        out.append(plot_curves(figs / f"ablate_{dataset}_drop_top.png", summary["drop_top"],
                               "top-k features dropped (ranked by univariate separation on TRAIN)",
                               f"{dataset}: drop the top-k separating features (post-hoc, test split)",
                               refs=((0.96, "0.96"), (0.9, "0.9"))))
    if "noise" in summary:
        out.append(plot_curves(figs / f"ablate_{dataset}_noise.png", summary["noise"],
                               "Gaussian noise added to train and test (multiples of each feature's train SD)",
                               f"{dataset}: noise stress test (post-hoc, test split)"))
    if "learning_curve" in summary:
        out.append(plot_curves(figs / f"ablate_{dataset}_learning_curve.png", summary["learning_curve"],
                               "training frauds kept (all legit train rows kept; log scale)",
                               f"{dataset}: learning curve (post-hoc, test split)", logx=True))
    dot_fams = [f for f in ("reference", "key", "shuffle", "label_flip", "is_unbalance", "hour", "smote")
                if f in summary]
    if len(dot_fams) > 1:
        out.append(plot_dots(figs / f"ablate_{dataset}_summary.png", _dot_items(rows, summary, dot_fams),
                             f"{dataset}: post-hoc stress tests on the test split\n"
                             "dotted lines: the frozen-config refit (reference)",
                             ref=refd))
    return [str(p) for p in out]


# ----------------------------------------------------------------------------------- pipeline
def run_ablations(
    art: Any,
    df: Any,
    *,
    suite: str = "full",
    plan: Plan | None = None,
    num_threads: int = NUM_THREADS,
    B: int = BOOTSTRAP_B,
    seed: int = SEED,
    figures_dir: Path | None = None,
) -> dict:
    """Run the dataset's stress suite with the artifact's frozen configuration; returns the ablate report."""
    t0 = time.perf_counter()
    plan = plan or default_plan(art.dataset, suite)
    unknown = set(plan.families) - set(FAMILIES)
    if unknown:
        raise ValueError(f"unknown ablation families {sorted(unknown)}")
    frozen = Frozen.from_artifact(art, num_threads=num_threads, rounds=plan.rounds)
    base = SplitData.from_frame(df)
    rank = rank_features(base.X_train, base.y_train, base.names)
    top = [r["feature"] for r in rank]
    hours = None
    if "hour" in plan.families:
        hours = (hour_of_day(df.loc[df["split"] == "train", "event_time"].to_numpy()),
                 hour_of_day(df.loc[df["split"] == "test", "event_time"].to_numpy()))
    runner = _Runner(base=base, frozen=frozen, plan=plan, B=B, seed=seed)
    for fam in plan.families:
        FAMILIES[fam](runner, top=top, hours=hours)
    rows = runner.rows
    summary = summarize_rows(rows)
    k = int(art.metadata["best_iteration"])
    report: dict[str, Any] = {
        "dataset": art.dataset,
        "model_id": art.model_id,
        "generated_at": time.time(),
        "label": POST_HOC_LABEL,
        "suite": suite,
        "plan": plan.describe(),
        "setup": {
            **frozen.describe(k),
            "train": {"rows": int(len(base.y_train)), "frauds": base.train_frauds},
            "test": {"rows": int(len(base.y_test)), "frauds": int(base.y_test.sum()),
                     "base_rate": float(base.y_test.mean())},
            "noise": "N(0, (sd x train SD_j)^2) added to every feature of train AND test rows",
            "label_flip": "one-sided: round(frac x train frauds) frauds relabelled 0; legit labels untouched",
            "learning_curve": "all legit train rows + k train frauds; k = 1 exhaustive, other k random draws",
            "bootstrap": {"B": int(B), "seed": int(seed), "families": list(plan.ci_families),
                          "method": "test-row resampling; deltas vs the reference refit are paired"},
        },
        "feature_rank": {"method": "univariate separation max(AUC, 1 - AUC) on the TRAIN split (stable on ties)",
                         "ranking": rank},
        "results": rows,
        "summary": summary,
        "key_ablations": [r for r in rows if r["family"] == "key"],
        "first_k_below_0.9": {m: first_drop_below(rows, m) for m in MODELS} if "drop_top" in summary else None,
        "planning_check": planning_checks(plan.checks, rows),
    }
    if figures_dir is not None:
        report["figures"] = make_figures(art.dataset, rows, summary, Path(figures_dir))
    report["seconds"] = time.perf_counter() - t0
    return report


# ------------------------------------------------------------------------------- policy sweep
def policy_sweep(p: np.ndarray, y: np.ndarray, thresholds: Sequence[float] | None = None, *,
                 n_points: int = 80) -> list[dict]:
    """Operating points of a calibrated score: for each threshold t, alerts (s >= t), alerts per 1,000,
    precision and recall of known frauds. Default thresholds are log-spaced from the 1st-percentile score
    to the maximum (val is in-sample to the policy fit when ``p`` are val scores)."""
    p = np.asarray(p, dtype=np.float64)
    y = np.asarray(y).astype(np.int64)
    if thresholds is None:
        lo = max(float(np.quantile(p, 0.01)), 1e-12)
        thresholds = np.geomspace(lo, float(p.max()), n_points)
    order = np.sort(p)[::-1]
    cum_tp = np.concatenate([[0], np.cumsum(y[np.argsort(-p, kind="stable")])])
    frauds = int(y.sum())
    out = []
    for t in np.asarray(thresholds, dtype=np.float64):
        n_alert = int(np.searchsorted(-order, -t, side="right"))  # rows with s >= t
        tp = int(cum_tp[n_alert])
        out.append({"threshold": float(t), "alerts": n_alert, "alerts_per_1000": 1000.0 * n_alert / len(p),
                    "tp": tp, "precision": tp / n_alert if n_alert else None,
                    "recall_known_frauds": tp / frauds if frauds else None})
    return out



def plot_policy_sweep(path: Path, sweep: list[dict], marks: dict[str, dict], title: str) -> Path:
    """Precision and recall of known frauds (one shared 0-1 axis) against alerts per 1,000 (log). ``marks``
    maps a label (e.g. "t_block") to its :func:`policy_sweep` row, drawn as a dashed line at its alert rate."""
    from fraudrt.modeling.evaluate import INK, INK2, PALETTE, _axes_style

    plt = _plt()
    pts = [r for r in sweep if r["alerts"] > 0]
    x = np.array([r["alerts_per_1000"] for r in pts])
    fig, ax = plt.subplots(figsize=(6.4, 4.0), dpi=150)
    series = (("precision", "precision", PALETTE["lgbm"], "o"),
              ("recall_known_frauds", "recall of known frauds", PALETTE["lr"], "s"))
    for key, label, color, marker in series:
        y = np.array([r[key] for r in pts], dtype=np.float64)
        ax.plot(x, y, color=color, linewidth=2, label=label)
    shown = sorted((r["alerts_per_1000"], name, r) for name, r in marks.items() if r and r["alerts"])
    for i, (rate, name, r) in enumerate(shown):
        ax.axvline(rate, color=INK2, linewidth=1, linestyle="--")
        left = i % 2 == 0  # alternate sides so neighbouring labels never overlap
        ax.text(rate, 0.02, f"{name} ({rate:.2f}/1000) " if left else f" {name} ({rate:.2f}/1000)", fontsize=7,
                color=INK, va="bottom", ha="right" if left else "left", transform=ax.get_xaxis_transform())
        for key, _, color, marker in series:
            ax.plot([rate], [r[key]], marker=marker, markersize=8, color=color,
                    markeredgecolor="white", markeredgewidth=2, linestyle="none", zorder=5)
            ax.annotate(f"{r[key]:.2f}", (r["alerts_per_1000"], r[key]), textcoords="offset points",
                        xytext=(-8 if i % 2 == 0 else 6, -3), ha="right" if i % 2 == 0 else "left", fontsize=7,
                        color=INK)
    ax.set_xscale("log")
    ax.set_ylim(-0.02, 1.04)
    ax.set_xlabel("alerts per 1,000 transactions (score >= threshold; log scale)")
    ax.set_ylabel("proportion")
    ax.set_title(title, fontsize=9, color=INK, loc="left")
    _axes_style(ax)
    ax.legend(frameon=False, fontsize=8, loc="upper left", bbox_to_anchor=(0.0, 0.62), labelcolor=INK)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)
    return path
