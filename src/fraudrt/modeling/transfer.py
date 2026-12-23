"""Transfer between the two datasets and the offline drift evidence (``fraudrt transfer`` ->
``reports/metrics/transfer.json`` + ``reports/figures/transfer_*.png``).

Everything here reads the two FROZEN artifacts (``models/ulb-latest``, ``models/zenodo_v7-latest``) and the
processed frames; nothing is retrained into, or written back to, an artifact. Pieces (PLAN.md "Experiments"
and the "What planning experiments established" table):

* **Cross-scoring.** The ULB model on Zenodo (val+test by default; per-split rates too): ranking PR-AUC /
  ROC-AUC, and the alert rate under the ULB policy against the policy's val-expected rate and its own ULB
  test rate ("thresholds don't transfer"). The Zenodo model (LightGBM and its ``baseline_lr.json``) on ULB test.
* **Feature shift.** Per-feature PSI (deciles of the reference dataset, eps 1e-4, :mod:`fraudrt.modeling.drift`)
  and the two-sample KS statistic between the datasets, plus each feature's SD in both.
* **Domain classifier.** LightGBM (base params, frozen-style config) and a linear LR telling ULB rows from
  Zenodo rows on the 29 features, scored on held-out rows.
* **Drift signal.** Calibrated-score PSI against each model's val reference over consecutive 1,000-tx windows
  of a time-ordered test stream (own model and cross model), the prefix PSI after 100-1,000 transactions, the
  Poisson alert-rate test on the own test stream (the monitor's rule, evaluated after every transaction),
  and raw-feature PSI against the training deciles (informational only).
* **OOD envelope false positives** of :class:`fraudrt.serving.ood.OodGuard` on each dataset's val+test
  (and the cross-dataset rates for context).
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from fraudrt.modeling import drift as D
from fraudrt.modeling import metrics as M

SEED = 42
WINDOW = 1000
PREFIX_NS: tuple[int, ...] = (100, 200, 300, 400, 500, 750, 1000)
DOMAIN_ROUNDS = 300
DOMAIN_HOLDOUT = 0.3
DOMAIN_POINT: dict[str, Any] = {"num_leaves": 15, "min_data_in_leaf": 20, "scale_pos_weight": 1}
NUM_THREADS = 4

# Planning numbers (PLAN.md table) and tolerances; "max"/"min" entries are one-sided bounds.
PLANNING_EXPECTED: dict[str, dict[str, float]] = {
    "ulb_on_zenodo_pr_auc": {"expected": 1.0, "tolerance": 0.001},
    "ulb_on_zenodo_alerts_per_1000": {"expected": 5.42, "tolerance": 0.5},
    "ulb_on_zenodo_ratio_to_expected": {"expected": 3.0, "tolerance": 0.4},
    "ulb_on_zenodo_ratio_to_own_test": {"expected": 2.8, "tolerance": 0.3},
    "zenodo_on_ulb_lgbm_pr_auc": {"expected": 0.72, "tolerance": 0.03},
    "zenodo_on_ulb_lr_pr_auc": {"expected": 0.76, "tolerance": 0.03},
    "domain_classifier_roc_auc": {"expected": 0.9997, "tolerance": 0.001},
    "ulb_own_score_psi_p50": {"expected": 0.025, "tolerance": 0.01},
    "ulb_own_score_psi_max": {"expected": 0.087, "tolerance": 0.03},
    "zenodo_own_score_psi_max": {"max": 0.01},
    "zenodo_through_ulb_score_psi_first_window": {"expected": 0.79, "tolerance": 0.06},
    "zenodo_through_ulb_prefix_psi_min_100_500": {"min": 0.6},
    "zenodo_through_ulb_prefix_psi_max_100_500": {"max": 0.9},
    "ulb_own_alert_rate_false_alarms": {"expected": 0, "tolerance": 0},
    "ulb_feature_psi_frac_windows_gt_alarm": {"expected": 1.0, "tolerance": 0.0},
    "ood_fp_ulb_val_test": {"expected": 1, "tolerance": 1},
    "ood_fp_zenodo_val_test": {"expected": 0, "tolerance": 0},
}

POST_HOC_NOTE = (
    "Offline analysis with the frozen artifacts: cross-dataset scoring, shift statistics and drift windows. "
    "Nothing here was used to choose a model, a threshold or a monitor setting, and nothing flows back into "
    "an artifact."
)


# ----------------------------------------------------------------------------------- scoring
@dataclass(frozen=True)
class Scored:
    """One artifact applied to one frame, exactly as the online path would score it (OOD escalation included)."""

    y: np.ndarray  # int64 known labels
    raw: np.ndarray  # LightGBM raw margin
    p: np.ndarray  # Platt-calibrated score
    lr: np.ndarray  # LR baseline logit (from baseline_lr.json)
    ood: np.ndarray  # bool, OodGuard of the artifact
    tiers_model: np.ndarray  # tiers before OOD escalation
    tiers: np.ndarray  # tiers after OOD escalation (the served decision)
    X: np.ndarray  # FEATURE_ORDER matrix (for feature PSI)

    @property
    def n(self) -> int:
        return int(len(self.y))


def score_frame(art: Any, df: Any) -> Scored:
    """Score ``df`` (canonical frame, in its stored time order) with the artifact's booster, Platt, policy,
    OOD guard and LR baseline."""
    from fraudrt.features import build_features, raw_matrix
    from fraudrt.modeling.calibration import Platt
    from fraudrt.modeling.evaluate import load_baseline
    from fraudrt.modeling.lgbm import predict_raw
    from fraudrt.modeling.policy import Policy
    from fraudrt.serving.ood import OodGuard

    meta = art.metadata
    X = build_features(df)
    raw = predict_raw(art.booster, X)
    p = Platt.from_dict(meta["calibration"])(raw)
    policy = Policy.from_dict(meta["policy"])
    ood = OodGuard.from_metadata(meta).is_ood(raw_matrix(df))
    return Scored(
        y=df["label"].to_numpy().astype(np.int64),
        raw=raw,
        p=p,
        lr=load_baseline(art.path).decision_function(X),
        ood=ood,
        tiers_model=policy.decide_many(p),
        tiers=policy.decide_many(p, ood),
        X=X,
    )


def ranking(sc: Scored) -> dict:
    """PR-AUC / ROC-AUC of the LightGBM margin and of the LR baseline (None without both classes)."""
    out = {}
    for name, s in (("lgbm", sc.raw), ("baseline_lr", sc.lr)):
        if 0 < sc.y.sum() < sc.n:
            out[name] = {"pr_auc": M.average_precision(sc.y, s), "roc_auc": M.roc_auc(sc.y, s)}
        else:
            out[name] = {"pr_auc": None, "roc_auc": None}
    return out


def alert_summary(sc: Scored) -> dict:
    """Alerts under the artifact's policy: model-only and with OOD escalation, with tier confusion."""
    from fraudrt.modeling.policy import ALLOW, BLOCK

    model_alerts = int((sc.tiers_model != ALLOW).sum())
    alerts = int((sc.tiers != ALLOW).sum())
    conf = M.confusion_by_tier(sc.y, sc.tiers, np.zeros(sc.n))
    for tier in conf.values():
        tier.pop("fraud_amount", None)
    frauds = int(sc.y.sum())
    caught = int((sc.y[sc.tiers != ALLOW]).sum())
    blocks = int((sc.tiers == BLOCK).sum())
    return {
        "n": sc.n,
        "known_frauds": frauds,
        "model_only": {"alerts": model_alerts, "alerts_per_1000": 1000.0 * model_alerts / sc.n if sc.n else None},
        "with_ood": {"alerts": alerts, "alerts_per_1000": 1000.0 * alerts / sc.n if sc.n else None,
                     "ood_rows": int(sc.ood.sum()),
                     "ood_only_alerts": int((sc.ood & (sc.tiers_model == ALLOW)).sum())},
        "confusion_by_tier": conf,
        "recall_known_frauds": caught / frauds if frauds else None,
        "block_precision": int(sc.y[sc.tiers == BLOCK].sum()) / blocks if blocks else None,
    }


def cross_scoring(src: Any, target: Any, target_splits: Sequence[str], own_test: Scored) -> dict:
    """``src`` artifact on ``target`` rows of ``target_splits`` (time order kept): ranking, alert rate vs the
    src policy's val-expected rate and vs the src model's own test rate, and per-split rates."""
    meta = src.metadata
    expected = float(meta["policy"]["expected_alerts_per_1000"])
    own_rate = alert_summary(own_test)["model_only"]["alerts_per_1000"]
    sub = target[target["split"].isin(tuple(target_splits))]
    sc = score_frame(src, sub)
    al = alert_summary(sc)
    rate = al["model_only"]["alerts_per_1000"]
    by_split = {}
    for name, splits in (("test", ("test",)), ("val+test", ("val", "test")), ("all", ("train", "val", "test"))):
        part = target[target["split"].isin(splits)]
        if len(part):
            s = alert_summary(score_frame(src, part))
            by_split[name] = {"n": s["n"], "alerts_per_1000_model_only": s["model_only"]["alerts_per_1000"],
                              "alerts_per_1000_with_ood": s["with_ood"]["alerts_per_1000"]}
    return {
        "model_id": src.model_id,
        "model_dataset": src.dataset,
        "target_splits": "+".join(target_splits),
        "ranking": ranking(sc),
        "alerts": al,
        "policy": {"t_block": meta["policy"]["t_block"], "t_review": meta["policy"]["t_review"],
                   "expected_alerts_per_1000_val": expected},
        "own_test_alerts_per_1000": own_rate,
        "ratio_to_expected": rate / expected if expected else None,
        "ratio_to_own_test": rate / own_rate if own_rate else None,
        "by_split": by_split,
        "rate_note": "ratios use the model-only alert rate (before OOD escalation); with_ood adds rows outside "
                     "the source model's training envelope",
    }


# ------------------------------------------------------------------------------ feature shift
def feature_shift(X_ref: np.ndarray, X_cur: np.ndarray, names: Sequence[str]) -> dict:
    """Per-feature PSI (deciles of ``X_ref``, eps 1e-4) and KS statistic, with both SDs, sorted by PSI."""
    rows = []
    for j, name in enumerate(names):
        ks_stat, ks_p = D.ks(X_ref[:, j], X_cur[:, j])
        rows.append({"feature": name, "psi": D.psi_samples(X_ref[:, j], X_cur[:, j]), "ks": ks_stat,
                     "ks_pvalue": ks_p, "sd_ref": float(np.std(X_ref[:, j], ddof=1)),
                     "sd_cur": float(np.std(X_cur[:, j], ddof=1))})
    rows.sort(key=lambda r: -r["psi"])
    psi = np.array([r["psi"] for r in rows])
    return {
        "features": rows,
        "n_features": len(rows),
        "n_psi_ge_0.25": int((psi >= 0.25).sum()),
        "median_psi": float(np.median(psi)) if psi.size else None,
        "max_psi": float(psi.max()) if psi.size else None,
        "min_psi": float(psi.min()) if psi.size else None,
        "max_ks": float(max(r["ks"] for r in rows)) if rows else None,
    }


# -------------------------------------------------------------------------- domain classifier
def _fit_lgbm(X: np.ndarray, y: np.ndarray, rounds: int, num_threads: int) -> Any:
    import lightgbm as lgb

    from fraudrt.features import FEATURE_ORDER
    from fraudrt.modeling.lgbm import make_params

    params = make_params(DOMAIN_POINT)
    params["num_threads"] = int(num_threads)
    ds = lgb.Dataset(np.asarray(X, dtype=np.float64), label=np.asarray(y), feature_name=list(FEATURE_ORDER))
    return lgb.train(params, ds, num_boost_round=int(rounds))


def _lr_scores(X_fit: np.ndarray, y_fit: np.ndarray, X_eval: np.ndarray) -> np.ndarray:
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler

    sc = StandardScaler().fit(X_fit)
    lr = LogisticRegression(C=1.0, max_iter=2000).fit(sc.transform(X_fit), y_fit)
    return lr.decision_function(sc.transform(X_eval))


def domain_classifier(
    X_a: np.ndarray,
    X_b: np.ndarray,
    split_a: np.ndarray | None = None,
    split_b: np.ndarray | None = None,
    *,
    rounds: int = DOMAIN_ROUNDS,
    holdout: float = DOMAIN_HOLDOUT,
    seed: int = SEED,
    num_threads: int = NUM_THREADS,
) -> dict:
    """How well can a classifier tell dataset ``b`` rows (label 1) from dataset ``a`` rows (label 0)?

    Primary protocol: a stratified random split (``holdout`` held out, ``seed``); LightGBM (base params,
    num_leaves 15, min_data_in_leaf 20, ``rounds`` rounds) and StandardScaler + LR (C = 1). When split columns
    are given, a time-split variant fits on both train splits and scores both val+test splits.
    """
    from sklearn.model_selection import train_test_split

    X = np.vstack([np.asarray(X_a, dtype=np.float64), np.asarray(X_b, dtype=np.float64)])
    d = np.concatenate([np.zeros(len(X_a), dtype=np.int64), np.ones(len(X_b), dtype=np.int64)])
    t0 = time.perf_counter()
    idx_fit, idx_ho = train_test_split(np.arange(len(d)), test_size=holdout, stratify=d, random_state=seed)
    s_lgbm = _fit_lgbm(X[idx_fit], d[idx_fit], rounds, num_threads).predict(X[idx_ho], raw_score=True)
    s_lr = _lr_scores(X[idx_fit], d[idx_fit], X[idx_ho])
    out: dict[str, Any] = {
        "protocol": f"label 1 = dataset b rows; stratified random {1 - holdout:.0%}/{holdout:.0%} split "
                    f"(random_state={seed}); LightGBM base params {DOMAIN_POINT}, {rounds} rounds, "
                    f"num_threads={num_threads}; StandardScaler + LogisticRegression(C=1); scored on held-out rows",
        "rows": {"a": int(len(X_a)), "b": int(len(X_b)), "held_out": int(len(idx_ho))},
        "lgbm": {"roc_auc": M.roc_auc(d[idx_ho], s_lgbm), "pr_auc": M.average_precision(d[idx_ho], s_lgbm)},
        "lr": {"roc_auc": M.roc_auc(d[idx_ho], s_lr), "pr_auc": M.average_precision(d[idx_ho], s_lr)},
        "lr_note": "a linear boundary barely separates the datasets: both are roughly centred, and they differ "
                   "in scale and shape (variance profile), which trees pick up",
    }
    if split_a is not None and split_b is not None:
        spl = np.concatenate([np.asarray(split_a).astype(str), np.asarray(split_b).astype(str)])
        fit, ho = spl == "train", spl != "train"
        s_t = _fit_lgbm(X[fit], d[fit], rounds, num_threads).predict(X[ho], raw_score=True)
        out["time_split"] = {
            "protocol": "fit on both train splits, score both val+test splits",
            "lgbm": {"roc_auc": M.roc_auc(d[ho], s_t)},
            "lr": {"roc_auc": M.roc_auc(d[ho], _lr_scores(X[fit], d[fit], X[ho]))},
        }
    out["seconds"] = time.perf_counter() - t0
    return out


# ------------------------------------------------------------------------------- drift signal
def _summary(x: np.ndarray) -> dict:
    x = np.asarray(x, dtype=np.float64)
    if x.size == 0:
        return {"n": 0, "min": None, "p50": None, "max": None, "mean": None}
    return {"n": int(x.size), "min": float(x.min()), "p50": float(np.median(x)), "max": float(x.max()),
            "mean": float(x.mean())}


def score_psi_stream(
    p: np.ndarray,
    reference: dict,
    *,
    window: int = WINDOW,
    psi_warn: float = 0.10,
    psi_alarm: float = 0.25,
    min_n_alarm: int = 200,
    prefix_ns: Sequence[int] = PREFIX_NS,
) -> dict:
    """Calibrated-score PSI of a time-ordered stream against a model's val score reference
    (``metadata["drift_reference"]["score"]``): consecutive non-overlapping ``window``-tx windows, the PSI of
    the first ``n`` transactions, and the first ``n >= min_n_alarm`` at which the prefix PSI reaches ALARM."""
    edges = np.asarray(reference["edges"], dtype=np.float64)
    ref = np.asarray(reference["ref_fracs"], dtype=np.float64)
    p = np.asarray(p, dtype=np.float64)
    w = D.windowed_psi(ref, edges, p, window)
    prefix = {str(n): D.psi(ref, p[:n], edges) for n in prefix_ns if n <= len(p)}
    first_alarm = None
    for n in range(int(min_n_alarm), min(len(p), window) + 1):
        if D.psi(ref, p[:n], edges) >= psi_alarm:
            first_alarm = n
            break
    return {
        "n_tx": int(len(p)),
        "window": int(window),
        "windows": [float(v) for v in w],
        "summary": _summary(w),
        "first_window": float(w[0]) if w.size else None,
        "n_windows_warn": int(((w >= psi_warn) & (w < psi_alarm)).sum()),
        "n_windows_alarm": int((w >= psi_alarm).sum()),
        "prefix": prefix,
        "first_alarm_n": first_alarm,
    }


def alert_rate_test(
    alerts: np.ndarray,
    expected_per_1000: float,
    *,
    window: int = WINDOW,
    min_n: int = 200,
    p_alarm: float = 1e-3,
) -> dict:
    """The monitor's Poisson alert-rate test replayed offline on a 0/1 alert stream.

    ``every_tx``: after every transaction, the last ``min(i, window)`` transactions are tested (from
    ``i >= min_n``) against Poisson(``expected_per_1000 * n / 1000``); an alarm is an upper-tail p below
    ``p_alarm``. This is stricter than the live monitor, which tests every few seconds. ``non_overlapping``:
    consecutive full windows only.
    """
    from scipy import stats

    a = np.asarray(alerts, dtype=np.int64)
    cs = np.concatenate([[0], np.cumsum(a)])
    i = np.arange(1, len(a) + 1)
    i = i[i >= min_n]
    n = np.minimum(i, window)
    counts = cs[i] - cs[i - n]
    pv = stats.poisson.sf(counts - 1, expected_per_1000 * n / 1000.0) if i.size else np.zeros(0)
    full = len(a) // window
    wc = a[: full * window].reshape(full, window).sum(axis=1) if full else np.zeros(0, dtype=np.int64)
    wp = stats.poisson.sf(wc - 1, expected_per_1000 * window / 1000.0) if full else np.zeros(0)
    return {
        "expected_per_1000": float(expected_per_1000),
        "p_alarm": float(p_alarm),
        "window": int(window),
        "min_n": int(min_n),
        "every_tx": {"n_tests": int(i.size), "alarms": int((pv < p_alarm).sum()),
                     "max_alerts_in_window": int(counts.max()) if counts.size else 0,
                     "min_p": float(pv.min()) if pv.size else None},
        "non_overlapping": {"n_windows": int(full), "alarms": int((wp < p_alarm).sum()),
                            "max_alerts_in_window": int(wc.max()) if wc.size else 0,
                            "min_p": float(wp.min()) if wp.size else None},
    }


def feature_psi_windows(X: np.ndarray, reference: dict, *, window: int = WINDOW, psi_alarm: float = 0.25) -> dict:
    """Raw-feature PSI of consecutive ``window``-tx windows against the training feature deciles
    (``metadata["drift_reference"]``): per window the max over all features and over the top-8 monitor features."""
    from fraudrt.features import FEATURE_ORDER

    feats = reference["features"]
    top = list(reference.get("top_features", []))
    X = np.asarray(X, dtype=np.float64)
    full = len(X) // window
    max_all, max_top, worst = [], [], {}
    for w in range(full):
        xs = X[w * window:(w + 1) * window]
        vals = {f: D.psi(np.asarray(feats[f]["ref_fracs"]), xs[:, j], np.asarray(feats[f]["edges"]))
                for j, f in enumerate(FEATURE_ORDER)}
        name = max(vals, key=vals.get)
        worst[name] = worst.get(name, 0) + 1
        max_all.append(vals[name])
        max_top.append(max((vals[f] for f in top), default=float("nan")))
    a, t = np.asarray(max_all), np.asarray(max_top)
    return {
        "window": int(window),
        "n_windows": int(full),
        "max_over_all_features": {**_summary(a), "frac_windows_ge_alarm": float((a >= psi_alarm).mean()) if full
                                  else None},
        "max_over_top8": {**_summary(t), "frac_windows_ge_alarm": float((t >= psi_alarm).mean()) if full else None},
        "top8": top,
        "worst_feature_counts": dict(sorted(worst.items(), key=lambda kv: -kv[1])),
        "note": "informational only: within-dataset raw-feature PSI against the training deciles is large in every "
                "window (time-of-day effects; the ULB test window is one evening), so it never raises a banner",
    }


def ood_false_positives(art: Any, df: Any, splits: Sequence[str] = ("val", "test")) -> dict:
    """Rows of ``splits`` that the artifact's OOD envelope flags (none of them is out of distribution by
    construction when ``df`` is the artifact's own dataset)."""
    from fraudrt.features import raw_matrix
    from fraudrt.serving.ood import OodGuard

    sub = df[df["split"].isin(tuple(splits))]
    r, z, _ = OodGuard.from_metadata(art.metadata).masks(raw_matrix(sub))
    flagged = r | z
    return {"model_id": art.model_id, "splits": "+".join(splits), "rows": int(len(sub)), "ood": int(flagged.sum()),
            "range": int(r.sum()), "zero_padded": int(z.sum()),
            "rate": float(flagged.mean()) if len(sub) else None}


# ------------------------------------------------------------------------------ planning check
def check(observed: float | None, spec: dict[str, float]) -> dict:
    """``spec``: {"expected", "tolerance"} (two-sided) or {"min"} / {"max"} (one-sided)."""
    out: dict[str, Any] = {**spec, "observed": None if observed is None else float(observed), "ok": None}
    if observed is None:
        return out
    ok = True
    if "expected" in spec:
        out["diff"] = float(observed) - spec["expected"]
        ok = abs(out["diff"]) <= spec.get("tolerance", 0.0) + 1e-12
    if "min" in spec:
        ok = ok and float(observed) >= spec["min"] - 1e-12
    if "max" in spec:
        ok = ok and float(observed) <= spec["max"] + 1e-12
    out["ok"] = bool(ok)
    return out


# ----------------------------------------------------------------------------------- figures
def _fmt(x: float | None, digits: int) -> str:
    """A threshold for a title: null thresholds are +inf (tier disabled)."""
    return "+inf" if x is None else f"{x:.{digits}f}"


def plot_feature_shift(path: Path, shift: dict, title: str) -> Path:
    """Per-feature PSI between the datasets (horizontal bars, log scale) with the 0.25 alarm line."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from fraudrt.modeling.evaluate import INK, INK2, PALETTE, _axes_style

    rows = list(reversed(shift["features"]))  # largest at the top
    y = np.arange(len(rows))
    vals = np.array([max(r["psi"], 1e-4) for r in rows])
    fig, ax = plt.subplots(figsize=(6.4, 6.8), dpi=150)
    ax.barh(y, vals, height=0.7, color=PALETTE["lgbm"], edgecolor="white", linewidth=1)
    ax.axvline(0.25, color=INK2, linewidth=1, linestyle="--")
    ax.text(0.25, 0.005, " PSI 0.25", transform=ax.get_xaxis_transform(), fontsize=8, color=INK, va="bottom")
    ax.set_xscale("log")
    ax.set_yticks(y, [r["feature"] for r in rows], fontsize=7)
    for yi, r in zip(y, rows):
        ax.text(max(r["psi"], 1e-4) * 1.08, yi, f"KS {r['ks']:.2f}", fontsize=6, color=INK2, va="center")
    ax.set_xlabel("PSI (10 deciles of the reference dataset, eps 1e-4; log scale)")
    ax.set_title(title, fontsize=9, color=INK, loc="left")
    _axes_style(ax)
    ax.grid(False, axis="y")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_score_psi(path: Path, streams: dict[str, dict], prefix: dict[str, float], psi_warn: float,
                   psi_alarm: float, title: str) -> Path:
    """Left: score PSI per 1,000-tx window for up to three streams (log scale, warn/alarm lines). Right: the
    cross-model stream's PSI after its first n transactions."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from fraudrt.modeling.evaluate import INK, INK2, PALETTE, _axes_style

    colors = [PALETTE["lgbm"], PALETTE["lr"], PALETTE["incumbent"]]
    markers = ["o", "s", "D"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.6, 4.2), dpi=150, gridspec_kw={"width_ratios": [2.2, 1]})
    for (label, st), c, mk in zip(list(streams.items())[:3], colors, markers):
        w = np.maximum(np.asarray(st["windows"], dtype=np.float64), 1e-4)
        x = np.arange(1, len(w) + 1)
        ax1.plot(x, w, color=c, linewidth=2, marker=mk, markersize=4, label=label)
        if len(w):
            ax1.annotate(f"p50 {np.median(w):.3f}", (x[-1], w[-1]), textcoords="offset points", xytext=(4, 0),
                         fontsize=7, color=INK, va="center")
    for v, name in ((psi_warn, "WARN"), (psi_alarm, "ALARM")):
        ax1.axhline(v, color=INK2, linewidth=1, linestyle="--")
        ax1.text(0.01, v, f" {name} {v:g}", transform=ax1.get_yaxis_transform(), fontsize=7, color=INK,
                 va="bottom")
    ax1.set_yscale("log")
    ax1.set_xlabel("1,000-transaction window of the test stream (time order)")
    ax1.set_ylabel("calibrated-score PSI vs the model's val reference")
    ax1.legend(frameon=False, fontsize=8, loc="lower right", labelcolor=INK)
    ax1.set_title(title, fontsize=9, color=INK, loc="left")
    ns = [int(k) for k in prefix]
    ax2.plot(ns, [prefix[str(n)] for n in ns], color=colors[2], linewidth=2, marker="D", markersize=6,
             markeredgecolor="white")
    for n in ns:
        ax2.annotate(f"{prefix[str(n)]:.2f}", (n, prefix[str(n)]), textcoords="offset points", xytext=(0, 7),
                     ha="center", fontsize=7, color=INK)
    ax2.axhline(psi_alarm, color=INK2, linewidth=1, linestyle="--")
    ax2.set_ylim(0, max(1.0, max(prefix.values(), default=0) * 1.15))
    ax2.set_xlabel("first n transactions")
    ax2.set_ylabel("score PSI")
    ax2.set_title(f"{list(streams)[2] if len(streams) > 2 else ''}: prefix PSI", fontsize=8, color=INK, loc="left")
    for ax in (ax1, ax2):
        _axes_style(ax)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)
    return path


def plot_alert_rates(path: Path, bars: list[tuple[str, float]], title: str) -> Path:
    """Alerts per 1,000 under one policy: val-expected, own test and the other dataset (one series)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from fraudrt.modeling.evaluate import INK, PALETTE, _axes_style

    fig, ax = plt.subplots(figsize=(6.4, 3.0), dpi=150)
    y = np.arange(len(bars))[::-1]
    vals = [v for _, v in bars]
    ax.barh(y, vals, height=0.6, color=PALETTE["lgbm"], edgecolor="white", linewidth=1)
    for yi, v in zip(y, vals):
        ax.text(v, yi, f" {v:.2f}", va="center", fontsize=8, color=INK)
    ax.set_yticks(y, [b for b, _ in bars], fontsize=8)
    ax.set_xlim(0, max(vals) * 1.2 if vals else 1)
    ax.set_xlabel("alerts per 1,000 transactions (REVIEW + BLOCK, model only)")
    ax.set_title(title, fontsize=9, color=INK, loc="left")
    _axes_style(ax)
    ax.grid(False, axis="y")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)
    return path


def plot_score_distributions(path: Path, groups: dict[str, np.ndarray], thresholds: dict[str, float | None],
                             title: str, floor: float = 1e-7) -> Path:
    """Step histograms of calibrated scores (log10 axis, scores clipped at ``floor``), each group normalised to
    its own row count (up to three groups), with dashed threshold lines."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from fraudrt.modeling.evaluate import INK, INK2, PALETTE, _axes_style

    colors = [PALETTE["lgbm"], PALETTE["lr"], PALETTE["incumbent"]]
    bins = np.linspace(np.log10(floor), 0.0, 57)
    fig, ax = plt.subplots(figsize=(6.4, 3.8), dpi=150)
    for (label, s), c in zip(list(groups.items())[:3], colors):
        x = np.log10(np.clip(np.asarray(s, dtype=np.float64), floor, 1.0))
        if x.size:
            ax.hist(x, bins=bins, weights=np.full(x.size, 1.0 / x.size), histtype="step", linewidth=2, color=c,
                    label=f"{label} (n={x.size:,})")
    for name, t in thresholds.items():
        if t is not None and t > 0:
            ax.axvline(np.log10(t), color=INK2, linewidth=1, linestyle="--")
            ax.text(np.log10(t), 0.02, f"{name} ", transform=ax.get_xaxis_transform(), fontsize=7, color=INK,
                    va="bottom", rotation=90, ha="right")
    ax.set_yscale("log")
    ax.set_xlabel(f"calibrated score, log10 (clipped at {floor:g})")
    ax.set_ylabel("fraction of the group's rows (log)")
    ax.set_title(title, fontsize=9, color=INK, loc="left")
    _axes_style(ax)
    ax.legend(frameon=False, fontsize=8, loc="upper left", bbox_to_anchor=(0.0, -0.16), labelcolor=INK)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


# ----------------------------------------------------------------------------------- pipeline
def run_transfer(
    ulb_art: Any,
    ulb_df: Any,
    zen_art: Any,
    zen_df: Any,
    *,
    target_splits: Sequence[str] = ("val", "test"),
    window: int = WINDOW,
    psi_warn: float = 0.10,
    psi_alarm: float = 0.25,
    min_n_alarm: int = 200,
    poisson_p: float = 1e-3,
    domain_rounds: int = DOMAIN_ROUNDS,
    num_threads: int = NUM_THREADS,
    figures_dir: Path | None = None,
) -> dict:
    """The full transfer report. ``ulb_*`` is the benchmark side, ``zen_*`` the Zenodo side (any two
    artifacts with their processed frames work; the roles only name the report keys)."""
    from fraudrt.features import FEATURE_ORDER, build_features

    t0 = time.perf_counter()
    u_test = ulb_df[ulb_df["split"] == "test"]
    z_test = zen_df[zen_df["split"] == "test"]
    u_own = score_frame(ulb_art, u_test)
    z_own = score_frame(zen_art, z_test)
    z_through_u = score_frame(ulb_art, z_test)
    u_through_z = score_frame(zen_art, u_test)

    ulb_on_zen = cross_scoring(ulb_art, zen_df, target_splits, u_own)
    zen_on_ulb = cross_scoring(zen_art, ulb_df, ("test",), z_own)
    ulb_on_zen["conclusion"] = (
        "the ULB model's ranking carries over, but its val-fitted thresholds do not: it alerts at "
        f"{ulb_on_zen['alerts']['model_only']['alerts_per_1000']:.2f} per 1,000 on Zenodo against "
        f"{ulb_on_zen['policy']['expected_alerts_per_1000_val']:.2f} expected "
        f"({ulb_on_zen['ratio_to_expected']:.1f}x; {ulb_on_zen['ratio_to_own_test']:.1f}x its ULB test rate)"
    )

    X_u, X_z = build_features(ulb_df), build_features(zen_df)
    shift = feature_shift(X_u, X_z, FEATURE_ORDER)
    shift["reference"] = f"{ulb_art.dataset} (all {len(X_u):,} rows)"
    shift["current"] = f"{zen_art.dataset} (all {len(X_z):,} rows)"
    domain = domain_classifier(X_u, X_z, ulb_df["split"].to_numpy(), zen_df["split"].to_numpy(),
                               rounds=domain_rounds, num_threads=num_threads)
    domain["labels"] = {"a (0)": ulb_art.dataset, "b (1)": zen_art.dataset}

    kw = {"window": window, "psi_warn": psi_warn, "psi_alarm": psi_alarm, "min_n_alarm": min_n_alarm}
    u_ref = ulb_art.metadata["drift_reference"]["score"]
    z_ref = zen_art.metadata["drift_reference"]["score"]
    streams = {
        "ulb_own_test": {"model_id": ulb_art.model_id, "stream": f"{ulb_art.dataset} test",
                         **score_psi_stream(u_own.p, u_ref, **kw)},
        "zenodo_own_test": {"model_id": zen_art.model_id, "stream": f"{zen_art.dataset} test",
                            **score_psi_stream(z_own.p, z_ref, **kw)},
        "zenodo_through_ulb_test": {"model_id": ulb_art.model_id, "stream": f"{zen_art.dataset} test",
                                    **score_psi_stream(z_through_u.p, u_ref, **kw)},
        "ulb_through_zenodo_test": {"model_id": zen_art.model_id, "stream": f"{ulb_art.dataset} test",
                                    **score_psi_stream(u_through_z.p, z_ref, **kw)},
    }
    from fraudrt.modeling.policy import ALLOW

    alert_tests = {
        "ulb_own_test": alert_rate_test((u_own.tiers != ALLOW).astype(np.int64),
                                        float(ulb_art.metadata["policy"]["expected_alerts_per_1000"]),
                                        window=window, min_n=min_n_alarm, p_alarm=poisson_p),
        "zenodo_own_test": alert_rate_test((z_own.tiers != ALLOW).astype(np.int64),
                                           float(zen_art.metadata["policy"]["expected_alerts_per_1000"]),
                                           window=window, min_n=min_n_alarm, p_alarm=poisson_p),
        "zenodo_through_ulb_test": alert_rate_test((z_through_u.tiers != ALLOW).astype(np.int64),
                                                   float(ulb_art.metadata["policy"]["expected_alerts_per_1000"]),
                                                   window=window, min_n=min_n_alarm, p_alarm=poisson_p),
    }
    feat_psi = {
        "ulb_own_test": feature_psi_windows(u_own.X, ulb_art.metadata["drift_reference"], window=window,
                                            psi_alarm=psi_alarm),
        "zenodo_own_test": feature_psi_windows(z_own.X, zen_art.metadata["drift_reference"], window=window,
                                               psi_alarm=psi_alarm),
    }
    ood = {
        "ulb": ood_false_positives(ulb_art, ulb_df),
        "zenodo_v7": ood_false_positives(zen_art, zen_df),
        "cross": {
            "zenodo_val_test_under_ulb_envelope": ood_false_positives(ulb_art, zen_df),
            "ulb_val_test_under_zenodo_envelope": ood_false_positives(zen_art, ulb_df),
        },
        "note": "own-dataset val+test rows are in distribution by construction, so every flag is a false "
                "positive; the cross rows are context (rows outside the other model's training envelope)",
    }

    zp = streams["zenodo_through_ulb_test"]["prefix"]
    early = [v for n, v in zp.items() if 100 <= int(n) <= 500]
    observed = {
        "ulb_on_zenodo_pr_auc": ulb_on_zen["ranking"]["lgbm"]["pr_auc"],
        "ulb_on_zenodo_alerts_per_1000": ulb_on_zen["alerts"]["model_only"]["alerts_per_1000"],
        "ulb_on_zenodo_ratio_to_expected": ulb_on_zen["ratio_to_expected"],
        "ulb_on_zenodo_ratio_to_own_test": ulb_on_zen["ratio_to_own_test"],
        "zenodo_on_ulb_lgbm_pr_auc": zen_on_ulb["ranking"]["lgbm"]["pr_auc"],
        "zenodo_on_ulb_lr_pr_auc": zen_on_ulb["ranking"]["baseline_lr"]["pr_auc"],
        "domain_classifier_roc_auc": domain["lgbm"]["roc_auc"],
        "ulb_own_score_psi_p50": streams["ulb_own_test"]["summary"]["p50"],
        "ulb_own_score_psi_max": streams["ulb_own_test"]["summary"]["max"],
        "zenodo_own_score_psi_max": streams["zenodo_own_test"]["summary"]["max"],
        "zenodo_through_ulb_score_psi_first_window": streams["zenodo_through_ulb_test"]["first_window"],
        "zenodo_through_ulb_prefix_psi_min_100_500": min(early) if early else None,
        "zenodo_through_ulb_prefix_psi_max_100_500": max(early) if early else None,
        "ulb_own_alert_rate_false_alarms": alert_tests["ulb_own_test"]["every_tx"]["alarms"],
        "ulb_feature_psi_frac_windows_gt_alarm":
            feat_psi["ulb_own_test"]["max_over_all_features"]["frac_windows_ge_alarm"],
        "ood_fp_ulb_val_test": ood["ulb"]["ood"],
        "ood_fp_zenodo_val_test": ood["zenodo_v7"]["ood"],
    }
    report: dict[str, Any] = {
        "generated_at": time.time(),
        "note": POST_HOC_NOTE,
        "models": {
            "ulb": {"model_id": ulb_art.model_id, "dataset": ulb_art.dataset,
                    "num_trees": ulb_art.booster.num_trees(), "policy": ulb_art.metadata["policy"]},
            "zenodo_v7": {"model_id": zen_art.model_id, "dataset": zen_art.dataset,
                          "num_trees": zen_art.booster.num_trees(), "policy": zen_art.metadata["policy"]},
        },
        "ulb_on_zenodo": ulb_on_zen,
        "zenodo_on_ulb": zen_on_ulb,
        "feature_shift": shift,
        "domain_classifier": domain,
        "drift": {
            "settings": {"window": window, "psi_warn": psi_warn, "psi_alarm": psi_alarm,
                         "min_n_alarm": min_n_alarm, "poisson_p": poisson_p, "psi_bins": D.N_BINS,
                         "psi_eps": D.PSI_EPS},
            "score_psi": streams,
            "alert_rate_test": alert_tests,
            "feature_psi": feat_psi,
        },
        "ood_false_positives": ood,
        "planning_check": {name: check(observed.get(name), spec) for name, spec in PLANNING_EXPECTED.items()},
    }
    if figures_dir is not None:
        figs = Path(figures_dir)
        report["figures"] = [
            str(plot_feature_shift(figs / "transfer_feature_shift.png", shift,
                                   f"Per-feature shift, reference = {shift['reference']}\n"
                                   f"current = {shift['current']}; domain classifier ROC-AUC "
                                   f"{domain['lgbm']['roc_auc']:.4f} (held out)")),
            str(plot_score_psi(figs / "transfer_score_psi.png",
                               {f"{ulb_art.dataset} test, own model": streams["ulb_own_test"],
                                f"{zen_art.dataset} test, own model": streams["zenodo_own_test"],
                                f"{zen_art.dataset} test, {ulb_art.dataset} model":
                                    streams["zenodo_through_ulb_test"]},
                               zp, psi_warn, psi_alarm, "Score PSI over 1,000-tx windows (offline replay)")),
            str(plot_alert_rates(figs / "transfer_alert_rates.png", [
                (f"{ulb_art.dataset} val (expected)", ulb_on_zen["policy"]["expected_alerts_per_1000_val"]),
                (f"{ulb_art.dataset} test", ulb_on_zen["own_test_alerts_per_1000"]),
                (f"{zen_art.dataset} {ulb_on_zen['target_splits']}",
                 ulb_on_zen["alerts"]["model_only"]["alerts_per_1000"]),
            ], f"{ulb_art.dataset} policy (t_block {_fmt(ulb_on_zen['policy']['t_block'], 3)}, t_review "
               f"{_fmt(ulb_on_zen['policy']['t_review'], 4)}): thresholds don't transfer")),
        ]
    report["seconds"] = time.perf_counter() - t0
    return report
