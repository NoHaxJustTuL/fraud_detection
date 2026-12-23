"""Test evaluation of a frozen artifact (``fraudrt evaluate`` -> ``reports/metrics/eval_<ds>.json``) and the
report figures.

The artifact is loaded from disk (``model.txt``, ``metadata.json``, ``baseline_lr.json``) and its golden
rows are re-checked first; nothing computed here flows back into the artifact. Test is scored once.

Reported (PLAN.md "Evaluation"):

* PR-AUC (primary) and ROC-AUC for LightGBM and the LR baseline, with bootstrap 95% CIs (B = 1,000) and a
  paired bootstrap of the PR-AUC difference; recall at precision >= 0.9 as an **oracle** metric.
* Calibration on test: Brier, log-loss, reliability table, expected vs observed frauds with a Poisson CI.
* Policy metrics with the val-fitted thresholds (CIs conditional on them): confusion by tier, alerts per
  1,000 and per event-day, recall of known frauds, amount recall, net savings + sensitivity + BLOCK-only.
* Global mean |SHAP|; unsupervised IsolationForest / Mahalanobis (reported only); a random 5-fold CV
  optimism check (ULB); for Zenodo, the incumbent's agreement with the logged labels.
"""

from __future__ import annotations

import json
import logging
import time
from pathlib import Path
from typing import Any

import numpy as np

from fraudrt.modeling import metrics as M

log = logging.getLogger(__name__)

BOOTSTRAP_B = 1000
SEED = 42
CV_FOLDS = 5

# Planning numbers (PLAN.md) and the tolerance within which a rebuild is considered to reproduce them.
PLANNING_EXPECTED: dict[str, dict[str, tuple[float, float]]] = {
    "ulb": {
        "num_leaves": (15, 0),
        "k": (858, 0),
        "val_pr_auc": (0.775, 0.01),
        "test_pr_auc": (0.801, 0.01),
        "test_roc_auc": (0.98, 0.01),
        "lr_test_pr_auc": (0.75, 0.01),
        "delta_pr_auc": (0.05, 0.01),
        "platt_a": (0.671, 0.02),
        "platt_b": (-0.051, 0.02),
        "t_block": (0.584, 0.02),
        "t_review": (0.024, 0.005),
        "test_alerts": (115, 10),
        "test_alerts_per_1000": (1.9, 0.2),
        "test_block": (64, 6),
        "test_block_precision": (0.91, 0.03),
        "test_recall_known_frauds": (0.80, 0.03),
        "val_expected_alerts_per_1000": (1.76, 0.1),
        "unsupervised_best_pr_auc": (0.04, 0.03),
        "random_cv_pr_auc": (0.86, 0.02),
    },
    "zenodo_v7": {
        "k": (1500, 0),
        "val_pr_auc": (1.0, 0.001),
        "test_pr_auc": (1.0, 0.001),
        "test_block_tp": (19, 0),
        "t_block": (0.99, 0.01),
        "test_review_legit": (6, 3),
        "incumbent_tp": (18, 0),
        "incumbent_fp": (3, 0),
        "incumbent_fn": (1, 0),
        "incumbent_ap": (0.937, 0.001),
    },
}

LIMITATIONS: dict[str, list[str]] = {
    "common": [
        "No entity features: there are no customer, card or merchant ids, so no velocity features.",
        "Recall is recall of KNOWN frauds; frauds that were never labelled cannot be counted.",
        "Policy-metric CIs are conditional on the val-fitted thresholds (threshold uncertainty excluded).",
        "Cost model is illustrative: $5 per alert reviewed, $10 per false block; REVIEW is assumed to hold the "
        "payment until an analyst decides (the BLOCK-only variant drops that assumption).",
        "Val metrics are in-sample to selection (val chose the config, k, Platt and thresholds).",
    ],
    "ulb": [
        "The ULB test set is a single 8-hour evening window (hours 40-48) with 77 frauds: CIs are wide and "
        "one evening may not represent other times of day.",
        "Planning looked at the ULB test window (e.g. the hour-feature check), so the test window is not "
        "pristine even though every choice in this pipeline used train/val only.",
    ],
    "zenodo_v7": [
        "Zenodo is (near-)perfectly separable (single features reach AUC 1.000): its metrics are not "
        "evidence of model quality and cannot tell models apart.",
        "Zenodo labels are biased: the dataset README says only the incumbent's BLOCKs were reviewed (11 ALLOW "
        "rows labelled fraud contradict it: audit claim C08), so labels on ALLOW rows are largely unverified; "
        "REVIEW alerts on rows labelled legit may be unlabelled frauds or false alarms.",
        "The data shows properties inconsistent with production PCA features (see the audit); we do not claim "
        "to know how it was produced.",
    ],
}

PALETTE = {"lgbm": "#257de0", "lr": "#f47230", "incumbent": "#00b894"}
SERIES_NAMES = {"lgbm": "LightGBM", "lr": "LR baseline", "incumbent": "incumbent fraud_probability (logged)"}
INK, INK2, GRID_INK = "#191919", "#666666", "#e6e6e6"


# --------------------------------------------------------------------------------------- pieces
def load_baseline(path: Path):
    """The LR baseline from the artifact's ``baseline_lr.json``."""
    from fraudrt.modeling.logreg import LRBaseline

    return LRBaseline.from_dict(json.loads((Path(path) / "baseline_lr.json").read_text()))


def incumbent_agreement(test: Any) -> dict | None:
    """Zenodo: the incumbent's logged recommendation/probability vs the logged labels on test.

    Framed as agreement with logged labels, NOT a model comparison: by the dataset README the labels came from
    reviewing the incumbent's BLOCKs (audit claim C08 finds exceptions), so they are biased towards it.
    """
    if "meta_recommendation" not in test.columns or "meta_fraud_probability" not in test.columns:
        return None
    y = test["label"].to_numpy().astype(np.int64)
    block = (test["meta_recommendation"].astype(str).to_numpy() == "BLOCK")
    tp, fp = int((block & (y == 1)).sum()), int((block & (y == 0)).sum())
    fn, tn = int((~block & (y == 1)).sum()), int((~block & (y == 0)).sum())
    prob = test["meta_fraud_probability"].to_numpy(dtype=np.float64)
    return {
        "framing": "agreement with logged labels, not a model comparison: the dataset README says the labels came "
                   "from reviewing the incumbent's BLOCKs (audit claim C08 finds 11 exceptions), so they are biased "
                   "towards the incumbent",
        "block_tp": tp, "block_fp": fp, "block_fn": fn, "block_tn": tn,
        "block_precision": tp / (tp + fp) if tp + fp else None,
        "recall_known_frauds": tp / (tp + fn) if tp + fn else None,
        "pr_auc_fraud_probability": M.average_precision(y, prob),
        "roc_auc_fraud_probability": M.roc_auc(y, prob),
    }


def random_cv_check(df: Any, point: dict, k: int, folds: int = CV_FOLDS, seed: int = SEED) -> dict:
    """Optimism check: random stratified K-fold CV over ALL rows with the frozen config and k (reported only).

    Random folds mix time windows, so this is expected to be optimistic against the time split.
    """
    from sklearn.model_selection import StratifiedKFold

    from fraudrt.features import build_features
    from fraudrt.modeling.lgbm import predict_raw, train_fixed

    X = build_features(df)
    y = df["label"].to_numpy().astype(np.int64)
    aps = []
    t0 = time.perf_counter()
    for tr_idx, te_idx in StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed).split(X, y):
        bst = train_fixed(X[tr_idx], y[tr_idx], point, k)
        aps.append(M.average_precision(y[te_idx], predict_raw(bst, X[te_idx])))
    return {
        "method": f"StratifiedKFold({folds}, shuffle=True, random_state={seed}) over all {len(y)} rows; frozen "
                  f"config {point} and k={k}; reported only",
        "fold_pr_auc": aps,
        "mean_pr_auc": float(np.mean(aps)),
        "sd_pr_auc": float(np.std(aps, ddof=1)),
        "seconds": time.perf_counter() - t0,
    }


def alert_rate_check(n: int, alerts: int, expected_per_1000: float) -> dict:
    """Observed test alerts vs the val-expected rate (two-sided Poisson tail probabilities)."""
    from scipy import stats

    mu = expected_per_1000 * n / 1000.0
    return {
        "expected_alerts": mu,
        "observed_alerts": int(alerts),
        "ratio": alerts / mu if mu > 0 else None,
        "p_upper": float(stats.poisson.sf(alerts - 1, mu)) if mu > 0 else None,
        "p_lower": float(stats.poisson.cdf(alerts, mu)) if mu > 0 else None,
    }


def planning_check(dataset: str, observed: dict[str, float | None]) -> dict:
    """Compare observed numbers against the planning expectations; ``ok`` is |diff| <= tolerance."""
    out = {}
    for name, (expected, tol) in PLANNING_EXPECTED.get(dataset, {}).items():
        obs = observed.get(name)
        if obs is None:
            out[name] = {"expected": expected, "observed": None, "tolerance": tol, "ok": None}
            continue
        diff = float(obs) - float(expected)
        out[name] = {"expected": expected, "observed": float(obs), "diff": diff, "tolerance": tol,
                     "ok": bool(abs(diff) <= tol + 1e-12)}
    return out


# ------------------------------------------------------------------------------------- figures
def _axes_style(ax: Any) -> None:
    ax.grid(True, color=GRID_INK, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(INK2)
    ax.tick_params(colors=INK2, labelsize=9)
    ax.xaxis.label.set_color(INK)
    ax.yaxis.label.set_color(INK)


def _pr_curve(y: np.ndarray, s: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    r = M.RankedScores.from_scores(y, s)
    tp, fp = r.counts()
    return np.concatenate([[0.0], tp / tp[-1]]), np.concatenate([[1.0], tp / (tp + fp)])


def plot_pr(path: Path, y: np.ndarray, curves: dict[str, tuple[np.ndarray, float]], title: str,
            operating_points: dict[str, tuple[float, float]] | None = None) -> Path:
    """Test precision-recall curves (one 2px line per model, AP in the legend) and policy operating points."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6.4, 4.6), dpi=150)
    for name, (s, ap) in curves.items():
        rec, prec = _pr_curve(y, s)
        ax.step(rec, prec, where="post", linewidth=2, color=PALETTE.get(name, INK2),
                label=f"{SERIES_NAMES.get(name, name)}  AP {ap:.3f}", zorder=3 if name == "lgbm" else 2)
    for label, (rec, prec) in (operating_points or {}).items():
        ax.plot([rec], [prec], marker="o", markersize=8, color=PALETTE["lgbm"], markeredgecolor="white",
                markeredgewidth=2, linestyle="none", zorder=5)
        ax.annotate(label, (rec, prec), textcoords="offset points", xytext=(-8, -14), ha="right", fontsize=8,
                    color=INK)
    ax.set_xlim(0, 1.02)
    ax.set_ylim(0, 1.02)
    ax.set_xlabel("recall of known frauds")
    ax.set_ylabel("precision")
    ax.set_title(title, fontsize=10, color=INK, loc="left")
    _axes_style(ax)
    ax.legend(frameon=False, fontsize=9, loc="lower left", labelcolor=INK)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)
    return path


def plot_reliability(path: Path, table: list[dict], title: str) -> Path:
    """Expected (with 95% Poisson CI) vs observed fraud counts per calibrated-score bin."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = [r for r in table if r["n"] > 0]
    x = np.arange(len(rows))
    exp = np.array([r["expected"] for r in rows])
    lo = np.array([r["expected_ci95"][0] for r in rows])
    hi = np.array([r["expected_ci95"][1] for r in rows])
    obs = np.array([r["observed"] for r in rows])
    fig, ax = plt.subplots(figsize=(6.4, 4.2), dpi=150)
    ax.vlines(x - 0.08, lo, hi, color=PALETTE["lgbm"], linewidth=2, alpha=0.45)
    ax.plot(x - 0.08, exp, "o", markersize=8, color=PALETTE["lgbm"], markeredgecolor="white", markeredgewidth=2,
            label="expected frauds (sum of p), 95% Poisson interval")
    ax.plot(x + 0.08, obs, "D", markersize=7, color=PALETTE["lr"], markeredgecolor="white", markeredgewidth=2,
            label="observed known frauds")
    ax.set_yscale("symlog", linthresh=1.0)
    ax.set_xticks(x, [f"{r['bin']}\nn={r['n']:,}" for r in rows], fontsize=7, rotation=30, ha="right")
    ax.set_xlabel("calibrated score bin")
    ax.set_ylabel("fraud count (symlog)")
    ax.set_title(title, fontsize=10, color=INK, loc="left")
    _axes_style(ax)
    ax.legend(frameon=False, fontsize=8, loc="upper left", labelcolor=INK)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)
    return path


def plot_iterations(path: Path, grid: Any, title: str) -> Path:
    """Val AP (top) and val log-loss (bottom, log scale) per boosting iteration for the chosen config, with k
    marked; the other grid configs are thin grey context lines. Two panels, one y-axis each."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(6.4, 5.6), dpi=150, sharex=True)
    chosen = grid.choice
    for r in grid.results:
        if r is chosen:
            continue
        it = np.arange(1, r.rounds + 1)
        ax1.plot(it, r.val_ap, color="#c8c8c8", linewidth=0.8)
        ax2.plot(it, r.val_logloss, color="#c8c8c8", linewidth=0.8)
    it = np.arange(1, chosen.rounds + 1)
    ax1.plot(it, chosen.val_ap, color=PALETTE["lgbm"], linewidth=2)
    ax2.plot(it, chosen.val_logloss, color=PALETTE["lgbm"], linewidth=2)
    ap = np.asarray(chosen.val_ap)
    settled = ap[max(1, chosen.rounds // 20):]
    lo = max(0.0, float(settled.min()) - 0.02) if settled.size else 0.0
    ax1.set_ylim(lo, min(1.0, float(ap.max())) + 0.01)
    ax2.set_yscale("log")
    for ax in (ax1, ax2):
        ax.axvline(grid.k, color=INK2, linewidth=1, linestyle="--")
        _axes_style(ax)
    ax1.text(grid.k, 0.97, f" k = {grid.k}", transform=ax1.get_xaxis_transform(), fontsize=8, color=INK,
             va="top", ha="left")
    ax1.set_ylabel("val average precision")
    ax2.set_ylabel("val log-loss (log scale)")
    ax2.set_xlabel("boosting iteration")
    pt = chosen.point
    cfg = f"leaves {pt['num_leaves']}, min_data {pt['min_data_in_leaf']}, spw {pt['scale_pos_weight']}"
    ax1.set_title(f"{title}\nblue: chosen config ({cfg}); grey: the other grid configs", fontsize=9,
                  color=INK, loc="left")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)
    return path


# ---------------------------------------------------------------------------------- evaluation
def evaluate_artifact(
    art: Any,
    df: Any,
    *,
    B: int = BOOTSTRAP_B,
    seed: int = SEED,
    cv: bool = False,
    shap: bool = True,
    unsupervised: bool = True,
    figures_dir: Path | None = None,
) -> dict:
    """Score the test split once with the frozen artifact ``art`` and return the eval report.

    ``df`` is the processed frame (all splits): train rows are used only to fit the unsupervised
    baselines (no labels) and, with ``cv=True``, all rows feed the random-CV optimism check.
    """
    from fraudrt.explain import global_mean_abs_shap
    from fraudrt.features import build_features, raw_matrix
    from fraudrt.modeling.calibration import Platt
    from fraudrt.modeling.lgbm import check_selftest, predict_raw, window_days
    from fraudrt.modeling.policy import Policy
    from fraudrt.serving.ood import OodGuard

    t0 = time.perf_counter()
    meta = art.metadata
    ds = art.dataset
    mismatches = check_selftest(art.booster, meta)
    if mismatches:
        raise AssertionError(f"{art.model_id}: golden rows differ on reload: {mismatches[:3]}")

    te = df[df["split"] == "test"].reset_index(drop=True)
    y = te["label"].to_numpy().astype(np.int64)
    X = build_features(te)
    raw = predict_raw(art.booster, X)
    platt = Platt.from_dict(meta["calibration"])
    p = platt(raw)
    lr = load_baseline(art.path)
    s_lr = lr.decision_function(X)

    policy = Policy.from_dict(meta["policy"])
    guard = OodGuard.from_metadata(meta)
    ood = guard.is_ood(raw_matrix(te))
    model_tiers = policy.decide_many(p)
    tiers = policy.decide_many(p, ood)
    amount = te["amount"].to_numpy(dtype=np.float64)
    days = window_days(ds, "test", te["event_time"].to_numpy())
    pol = M.policy_metrics(y, tiers, amount, window_days=days, ood=ood, model_tiers=model_tiers)
    po = M.PolicyOutcome.from_tiers(y, tiers, amount, days)

    r_lgbm, r_lr = M.RankedScores.from_scores(y, raw), M.RankedScores.from_scores(y, s_lr)
    stats = {
        "lgbm.pr_auc": r_lgbm.average_precision,
        "lgbm.roc_auc": r_lgbm.roc_auc,
        "lr.pr_auc": r_lr.average_precision,
        "lr.roc_auc": r_lr.roc_auc,
        **{f"policy.{k}": fn for k, fn in po.bootstrap_stats().items()},
    }
    samples = M.bootstrap(stats, len(y), B, seed)
    ci = {name: M.summarize(fn(None), samples[name]) for name, fn in stats.items()}
    delta = M.paired_delta_summary(ci["lgbm.pr_auc"]["point"], ci["lr.pr_auc"]["point"], samples["lgbm.pr_auc"],
                                   samples["lr.pr_auc"])
    delta["metric"] = "pr_auc"
    delta["interpretation"] = (
        "statistically established (paired 95% CI excludes 0)" if delta["ci_excludes_0"]
        else "numerically better, not statistically established (paired 95% CI includes 0)"
    ) if delta["point"] > 0 else "LightGBM is not numerically better than the LR baseline"

    ranking = {
        "lgbm": {"pr_auc": ci["lgbm.pr_auc"], "roc_auc": ci["lgbm.roc_auc"],
                 "oracle_recall_at_precision_0.9": r_lgbm.recall_at_precision(M.ORACLE_PRECISION)},
        "baseline_lr": {"pr_auc": ci["lr.pr_auc"], "roc_auc": ci["lr.roc_auc"],
                        "oracle_recall_at_precision_0.9": r_lr.recall_at_precision(M.ORACLE_PRECISION),
                        "choice": {"C": lr.C, "class_weight": lr.class_weight}},
        "delta_pr_auc_lgbm_minus_lr": delta,
        "oracle_note": "recall at precision >= 0.9 picks its threshold on test itself: an ORACLE metric, not "
                       "an operating point",
    }

    report: dict[str, Any] = {
        "dataset": ds,
        "model_id": art.model_id,
        "artifact": str(art.path),
        "evaluated_at": time.time(),
        "protocol": "test scored once with the frozen artifact (model.txt, metadata.json, baseline_lr.json); "
                    "nothing flows back",
        "selftest_bit_exact": True,
        "split": "test",
        "n": int(len(y)),
        "known_frauds": int(y.sum()),
        "window_event_days": days,
        "best_iteration": int(meta["best_iteration"]),
        "grid_choice": meta["grid_choice"],
        "ranking": ranking,
        "calibration": {"platt": meta["calibration"], **M.calibration_summary(p, y)},
        "policy": {
            "thresholds": {"t_block": policy.t_block, "t_review": policy.t_review},
            "fitted_on": "val calibrated scores with val OOD escalation; applied unchanged",
            "metrics": pol,
            "ci95": {k.split(".", 1)[1]: v for k, v in ci.items() if k.startswith("policy.")},
            "ci_note": "bootstrap over test rows, conditional on the val-fitted thresholds",
            "expected_alerts_per_1000_val": policy.expected_alerts_per_1000,
            "alert_rate_check": alert_rate_check(len(y), pol["alerts"], policy.expected_alerts_per_1000),
        },
        "bootstrap": {"B": int(B), "seed": int(seed), "method": "row resampling (percentile CI), the same "
                      "resamples for every statistic, so model differences are paired"},
        "notes": list(meta.get("notes", [])),
    }

    if shap:
        report["explanations"] = {
            "global_mean_abs_shap": global_mean_abs_shap(art.booster, X),
            "rows": int(len(X)),
            "units": "raw margin (log-odds), exact TreeSHAP via pred_contrib on the test rows",
        }
    if unsupervised:
        from fraudrt.modeling.anomaly import unsupervised_scores

        tr = df[df["split"] == "train"]
        scores = unsupervised_scores(build_features(tr), X, seed)
        report["unsupervised"] = {
            name: {"pr_auc": M.average_precision(y, s), "roc_auc": M.roc_auc(y, s)} for name, s in scores.items()
        }
        report["unsupervised"]["note"] = "fitted on train features without labels; reported only"
    report["random_cv"] = random_cv_check(df, meta["grid_choice"], int(meta["best_iteration"]), seed=seed) if cv \
        else None
    inc = incumbent_agreement(te)
    if inc is not None:
        block = tiers == "BLOCK"
        inc_block = te["meta_recommendation"].astype(str).to_numpy() == "BLOCK"
        inc["vs_model_tiers"] = {
            tier: {"incumbent_block": int(((tiers == tier) & inc_block).sum()),
                   "incumbent_allow": int(((tiers == tier) & ~inc_block).sum())}
            for tier in ("BLOCK", "REVIEW", "ALLOW")
        }
        inc["model_block_and_incumbent_block"] = int((block & inc_block).sum())
    report["incumbent"] = inc
    report["limitations"] = LIMITATIONS["common"] + LIMITATIONS.get(ds, [])

    observed = {
        "num_leaves": meta["grid_choice"].get("num_leaves"),
        "k": meta["best_iteration"],
        "val_pr_auc": meta["metrics"]["val"]["lgbm"]["pr_auc"],
        "test_pr_auc": ci["lgbm.pr_auc"]["point"],
        "test_roc_auc": ci["lgbm.roc_auc"]["point"],
        "lr_test_pr_auc": ci["lr.pr_auc"]["point"],
        "delta_pr_auc": delta["point"],
        "platt_a": platt.a,
        "platt_b": platt.b,
        "t_block": policy.t_block,
        "t_review": policy.t_review,
        "test_alerts": pol["alerts"],
        "test_alerts_per_1000": pol["alerts_per_1000"],
        "test_block": pol["block"]["n"],
        "test_block_precision": pol["block"]["precision"],
        "test_block_tp": pol["block"]["tp"],
        "test_review_legit": pol["review"]["fp"],
        "test_recall_known_frauds": pol["recall_known_frauds"],
        "val_expected_alerts_per_1000": policy.expected_alerts_per_1000,
        "unsupervised_best_pr_auc": max((v["pr_auc"] for k, v in report.get("unsupervised", {}).items()
                                         if isinstance(v, dict)), default=None),
        "random_cv_pr_auc": report["random_cv"]["mean_pr_auc"] if report["random_cv"] else None,
        "incumbent_tp": inc["block_tp"] if inc else None,
        "incumbent_fp": inc["block_fp"] if inc else None,
        "incumbent_fn": inc["block_fn"] if inc else None,
        "incumbent_ap": inc["pr_auc_fraud_probability"] if inc else None,
    }
    report["planning_check"] = planning_check(ds, observed)

    if figures_dir is not None:
        figs = Path(figures_dir)
        curves = {"lgbm": (raw, ci["lgbm.pr_auc"]["point"]), "lr": (s_lr, ci["lr.pr_auc"]["point"])}
        if inc is not None:
            curves["incumbent"] = (te["meta_fraud_probability"].to_numpy(dtype=np.float64),
                                   inc["pr_auc_fraud_probability"])
        ops = {}
        if pol["block"]["n"]:
            ops["BLOCK"] = (pol["recall_known_frauds_block"], pol["block"]["precision"])
        if pol["alerts"]:
            ops["REVIEW+BLOCK"] = (pol["recall_known_frauds"], pol["alert_precision"])
        report["figures"] = [
            str(plot_pr(figs / f"model_{ds}_pr.png", y, curves,
                        f"{ds} test PR curves; dots = the val-fitted policy\n{art.model_id}", ops)),
            str(plot_reliability(figs / f"model_{ds}_reliability.png", report["calibration"]["reliability"],
                                 f"{ds} test calibration (Platt fitted on val)")),
        ]
    report["seconds"] = time.perf_counter() - t0
    return report
