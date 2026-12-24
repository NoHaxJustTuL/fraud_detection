"""Data audit: the Zenodo deposit (v5 and v7) against its two READMEs and the ULB benchmark.

``fraudrt audit`` writes ``reports/metrics/audit.json`` and ``reports/figures/audit_*.png``; notebook 01 reads them.

The report has three parts:

* ``claims``: a 19-row "README claim vs observed" table. Each claim carries the README phrases it rests on
  (``quotes``, checked against both README texts after whitespace normalisation, which gives ``source``),
  the data files its check reads (``data``), an ``observed`` sentence with numbers, a computed ``verdict``
  (CONSISTENT | INCONSISTENT | UNVERIFIABLE) and an ``evidence`` dict with the key numbers. A v7-only check
  also covers v5's January rows (``checks.versions``: same rows, apart from 23 ``risk_level`` labels), but not
  v5's 432 extra rows.
* ``checks``: the supporting computations the claims are judged from (v5 == v7 proof, moment profile vs ULB,
  class shifts, univariate AUCs, single-fraud learning curve, incumbent-score R^2, hourly tests, IP counts,
  the 20% stratified ULB split, the not-a-ULB-row checks, labels, response times, ...).
* ``meta`` / ``summary``: inputs (raw md5s), parameters, library versions, verdict counts.

Wording stays factual: observed properties are reported as consistent or inconsistent with the README; we
don't claim to know how the data was produced. IP addresses are only counted and categorised; no address is
ever written to an output.
"""

from __future__ import annotations

import ipaddress
import logging
import re
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Iterable, Mapping, Sequence

import numpy as np
import pandas as pd

from fraudrt.data.loaders import V_COLS, raw_md5s, read_ulb_raw, read_zenodo_raw
from fraudrt.data.sources import SOURCES, require
from fraudrt.data.splits import SPLIT_BOUNDS, ULB_EPOCH_ANCHOR
from fraudrt.features import FEATURE_ORDER, build_features

if TYPE_CHECKING:  # pragma: no cover
    from matplotlib.figure import Figure

    from fraudrt.config import Config

log = logging.getLogger(__name__)

SCHEMA_VERSION = 1
VERDICTS: tuple[str, ...] = ("CONSISTENT", "INCONSISTENT", "UNVERIFIABLE")
WORDING = (
    "Each row compares a README statement with properties observed in the data. 'INCONSISTENT' means the "
    "observed properties are inconsistent with the statement; we don't claim to know how the data was produced."
)
README_FILES: Mapping[str, str] = {"v7": "zenodo_v7_README.txt", "v5": "zenodo_v5_README.txt"}
SEED = 42
DEFAULT_NN_SAMPLE = 5000
ULB_REF_SAMPLE = 2000
ROUND_DECIMALS = 2  # the v5 copies of ULB row 0 are rounded to 2 decimals

# Approximate per-day volumes from the v7 README's "DAILY TRANSACTION DISTRIBUTION" table (Jan 1..31).
README_DAILY_V7: tuple[int, ...] = (
    1750, 1810, 1820, 1830, 1850, 1840, 1860, 1870, 1880, 1850, 1840, 1830, 1820, 1850, 1860, 1870,
    1840, 1820, 1830, 1850, 1860, 1840, 1820, 1830, 1850, 1870, 1840, 1820, 1830, 1850, 1782,
)  # fmt: skip

# Inputs used for the class-shift / AUC / R^2 / learning-curve checks (the model's 29 features).
AUDIT_INPUTS: tuple[str, ...] = FEATURE_ORDER  # v1..v28, log1p_amount

# Figure styling (reference palette: categorical slots 1-2, recessive chrome; static PNG, light surface).
C_ZENODO = "#257de0"
C_ULB = "#f47230"
INK = "#191919"
INK_2 = "#666666"
GRID = "#e7e7e7"
AXIS = "#c2c2c2"


# =============================================================================================== inputs
@dataclass(frozen=True)
class AuditInputs:
    """Raw frames exactly as read from ``data/raw`` (Zenodo frames still hold ``ip_address``)."""

    v7: pd.DataFrame  # raw v7 CSV (39 columns)
    v5: pd.DataFrame  # raw v5 CSV (40 columns)
    ulb: pd.DataFrame  # raw ULB CSV (Time, V1..V28, Amount, Class)
    readmes: Mapping[str, str]  # {"v5": text, "v7": text}


def read_readmes(raw_dir: str | Path) -> dict[str, str]:
    """Both README texts (UTF-8; CRLF normalised). Raises FileNotFoundError with a hint if one is missing."""
    out: dict[str, str] = {}
    for version, name in README_FILES.items():
        path = Path(raw_dir) / name
        if not path.is_file():
            raise FileNotFoundError(f"{path} not found; run `fraudrt data download`")
        out[version] = require(path, SOURCES[name]).read_text(encoding="utf-8").replace("\r\n", "\n")
    return out


def load_inputs(raw_dir: str | Path) -> AuditInputs:
    """Read the five raw files through :mod:`fraudrt.data.loaders` (v5/v7 with incumbent columns and IPs)."""
    return AuditInputs(
        v7=read_zenodo_raw(raw_dir, "v7"),
        v5=read_zenodo_raw(raw_dir, "v5"),
        ulb=read_ulb_raw(raw_dir),
        readmes=read_readmes(raw_dir),
    )


# ===================================================================================== pure helpers
def normalize_text(text: str) -> str:
    """Collapse every run of whitespace (incl. newlines) into one space, so README phrases match across lines."""
    return " ".join(text.split())


def quotes_found(readmes: Mapping[str, str], quotes: Sequence[str]) -> dict[str, bool]:
    """Per README version: are *all* ``quotes`` present in its whitespace-normalised text?"""
    out = {}
    for version, text in readmes.items():
        norm = normalize_text(text)
        out[version] = bool(quotes) and all(normalize_text(q) in norm for q in quotes)
    return out


def summary_stats(x: Iterable[float], percentiles: Sequence[float] = (1, 5, 25, 50, 75, 95, 99)) -> dict:
    """n, missing, min, max, mean, SD (ddof=1), median and percentiles of a numeric vector (NaN-aware)."""
    a = pd.to_numeric(pd.Series(x if hasattr(x, "__len__") else list(x)), errors="coerce").to_numpy(dtype=np.float64)
    ok = a[np.isfinite(a)]
    if ok.size == 0:
        return {"n": 0, "missing": int(a.size)}
    return {
        "n": int(ok.size),
        "missing": int(a.size - ok.size),
        "min": float(ok.min()),
        "max": float(ok.max()),
        "mean": float(ok.mean()),
        "std": float(ok.std(ddof=1)) if ok.size > 1 else 0.0,
        "median": float(np.median(ok)),
        "percentiles": {str(p): float(v) for p, v in zip(percentiles, np.percentile(ok, percentiles))},
    }


def moment_profile(X: np.ndarray) -> dict[str, list[float]]:
    """Per column: mean, SD (ddof=1), bias-corrected skewness and excess kurtosis (pandas' definitions)."""
    from scipy import stats

    X = np.asarray(X, dtype=np.float64)
    return {
        "mean": X.mean(axis=0).tolist(),
        "std": X.std(axis=0, ddof=1).tolist(),
        "skew": stats.skew(X, axis=0, bias=False).tolist(),
        "kurtosis": stats.kurtosis(X, axis=0, fisher=True, bias=False).tolist(),
    }


def max_abs_offdiag_corr(X: np.ndarray) -> float:
    """Largest absolute Pearson correlation between two different columns."""
    C = np.corrcoef(np.asarray(X, dtype=np.float64), rowvar=False)
    np.fill_diagonal(C, 0.0)
    return float(np.nanmax(np.abs(C)))


def spearman(x: Sequence[float], y: Sequence[float]) -> float:
    from scipy import stats

    return float(stats.spearmanr(x, y).statistic)


def standardized_shift(X: np.ndarray, y: np.ndarray) -> np.ndarray:
    """(mean over frauds - mean over legit) / SD over legit (ddof=1), per column."""
    X = np.asarray(X, dtype=np.float64)
    pos = np.asarray(y).astype(bool)
    return (X[pos].mean(axis=0) - X[~pos].mean(axis=0)) / X[~pos].std(axis=0, ddof=1)


def univariate_auc(X: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Per column ROC-AUC of the raw value as a score (P(fraud value > legit value); 0.5 = no signal)."""
    from sklearn.metrics import roc_auc_score

    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y).astype(int)
    return np.array([roc_auc_score(y, X[:, j]) for j in range(X.shape[1])])


def separation(auc: np.ndarray) -> np.ndarray:
    """Direction-free univariate separation: max(AUC, 1 - AUC)."""
    a = np.asarray(auc, dtype=np.float64)
    return np.maximum(a, 1.0 - a)


def hourly_profile(seconds: np.ndarray, y: np.ndarray) -> dict:
    """Hour of day = (t mod 86400) // 3600. Chi^2 of volume vs uniform and of fraud rate vs hour (24x2 table)."""
    from scipy import stats

    t = np.asarray(seconds, dtype=np.float64)
    lab = np.asarray(y).astype(bool)
    hour = (np.mod(t, 86_400) // 3_600).astype(int)
    counts = np.bincount(hour, minlength=24)
    frauds = np.bincount(hour, weights=lab.astype(float), minlength=24).astype(int)
    vol = stats.chisquare(counts)
    table = np.column_stack([counts - frauds, frauds])
    table = table[counts > 0]
    if table[:, 1].sum() > 0 and table.shape[0] > 1:
        chi2, p, dof, _ = stats.chi2_contingency(table)
    else:
        chi2, p, dof = float("nan"), float("nan"), 0
    rate = np.divide(frauds, counts, out=np.zeros(24), where=counts > 0)
    return {
        "counts": counts.tolist(),
        "frauds": frauds.tolist(),
        "share": (counts / max(counts.sum(), 1)).tolist(),
        "fraud_rate": rate.tolist(),
        "volume_chi2": float(vol.statistic),
        "volume_p": float(vol.pvalue),
        "fraud_rate_chi2": float(chi2),
        "fraud_rate_p": float(p),
        "fraud_rate_dof": int(dof),
        "peak_to_trough": float(counts.max() / counts.min()) if counts.min() > 0 else None,
    }


_RFC1918 = tuple(ipaddress.ip_network(n) for n in ("10.0.0.0/8", "172.16.0.0/12", "192.168.0.0/16"))
_CGNAT = ipaddress.ip_network("100.64.0.0/10")
_THIS_NET = ipaddress.ip_network("0.0.0.0/8")
_MASK_RE = re.compile(r"[xX*]")
IP_CATEGORIES: tuple[str, ...] = (
    "this_network",
    "loopback",
    "link_local",
    "multicast",
    "reserved",
    "private_rfc1918",
    "shared_cgnat",
    "other_special",
    "global",
)


def ip_summary(ips: Iterable[Any]) -> dict:
    """Counts only (never an address): validity, uniqueness, disjoint address categories, masking patterns.

    Categories are assigned in the order of ``IP_CATEGORIES`` (first match wins). ``cannot_be_internet_source``
    = this-network + loopback + multicast + reserved (addresses that are not valid source addresses of
    traffic arriving over the public Internet).
    """
    values = ["" if v is None or (isinstance(v, float) and np.isnan(v)) else str(v).strip() for v in ips]
    n = len(values)
    cats = dict.fromkeys(IP_CATEGORIES, 0)
    n_v4 = n_v6 = invalid = masked = last0 = last255 = 0
    first_octets: set[int] = set()
    for s in values:
        if _MASK_RE.search(s):
            masked += 1
        try:
            addr = ipaddress.ip_address(s)
        except ValueError:
            invalid += 1
            continue
        if addr.version == 6:
            n_v6 += 1
            continue
        n_v4 += 1
        octets = s.split(".")
        first_octets.add(int(octets[0]))
        last = int(octets[-1])
        last0 += last == 0
        last255 += last == 255
        if addr in _THIS_NET:
            cats["this_network"] += 1
        elif addr.is_loopback:
            cats["loopback"] += 1
        elif addr.is_link_local:
            cats["link_local"] += 1
        elif addr.is_multicast:
            cats["multicast"] += 1
        elif addr.is_reserved:
            cats["reserved"] += 1
        elif any(addr in net for net in _RFC1918):
            cats["private_rfc1918"] += 1
        elif addr in _CGNAT:
            cats["shared_cgnat"] += 1
        elif not addr.is_global:
            cats["other_special"] += 1
        else:
            cats["global"] += 1
    nonempty = [s for s in values if s]
    n_unique = len(set(nonempty))
    return {
        "n": n,
        "missing": n - len(nonempty),
        "n_unique": n_unique,
        "n_repeated_rows": len(nonempty) - n_unique,
        "valid_ipv4": n_v4,
        "valid_ipv6": n_v6,
        "invalid": invalid - (n - len(nonempty)),
        "masked_pattern": masked,  # contains x / X / *
        "last_octet_zero": last0,
        "last_octet_255": last255,
        "anonymised_last_octet_zero_frac": (last0 / n_v4) if n_v4 else None,
        "distinct_first_octets": len(first_octets),
        "categories": cats,
        "cannot_be_internet_source": cats["this_network"] + cats["loopback"] + cats["multicast"] + cats["reserved"],
        "non_global": n_v4 - cats["global"],
    }


def rounded_row_keys(A: np.ndarray, decimals: int = ROUND_DECIMALS) -> list[bytes]:
    """Hashable key per row after rounding (``-0.0`` folded into ``0.0``)."""
    R = np.round(np.asarray(A, dtype=np.float64), decimals)
    R[R == 0] = 0.0
    R = np.ascontiguousarray(R)
    return [row.tobytes() for row in R]


def row_matches(Q: np.ndarray, R: np.ndarray, decimals: int = ROUND_DECIMALS) -> np.ndarray:
    """Boolean per row of ``Q``: equals some row of ``R`` after rounding both to ``decimals``."""
    ref = set(rounded_row_keys(R, decimals))
    return np.array([k in ref for k in rounded_row_keys(Q, decimals)], dtype=bool)


def nearest_distances(Q: np.ndarray, R: np.ndarray, *, exclude_self: bool = False, k: int = 1) -> tuple[np.ndarray, np.ndarray]:
    """Exact Euclidean nearest-neighbour distances (brute force). ``exclude_self``: Q rows are rows of R."""
    from sklearn.neighbors import NearestNeighbors

    n_neighbors = k + int(exclude_self)
    nn = NearestNeighbors(n_neighbors=n_neighbors, algorithm="brute").fit(np.asarray(R, dtype=np.float64))
    dist, idx = nn.kneighbors(np.asarray(Q, dtype=np.float64))
    if exclude_self:
        dist, idx = dist[:, 1:], idx[:, 1:]
    return dist, idx


def distance_summary(d: np.ndarray) -> dict:
    d = np.asarray(d, dtype=np.float64).ravel()
    q = np.percentile(d, [1, 50, 99]) if d.size else [np.nan] * 3
    return {"n": int(d.size), "min": float(d.min()) if d.size else None, "p1": float(q[0]), "median": float(q[1]),
            "p99": float(q[2]), "n_zero": int((d == 0).sum())}  # fmt: skip


def stratified_test_counts(y: np.ndarray, test_size: float = 0.2, seed: int = SEED) -> tuple[int, int]:
    """(rows, positives) in the test part of ``train_test_split(test_size, stratify=y)`` (sizes are seed-free)."""
    from sklearn.model_selection import train_test_split

    y = np.asarray(y).astype(int)
    _, test_idx = train_test_split(np.arange(len(y)), test_size=test_size, stratify=y, random_state=seed)
    return int(len(test_idx)), int(y[test_idx].sum())


def _lr_pipeline():
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    return make_pipeline(StandardScaler(), LogisticRegression(C=1.0, class_weight="balanced", max_iter=5000))


def learning_curve(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_te: np.ndarray,
    y_te: np.ndarray,
    ks: Sequence[int],
    *,
    draws: int = 10,
    exhaustive_single_max: int = 60,
    seed: int = SEED,
) -> list[dict]:
    """Test PR-AUC of StandardScaler + balanced LR trained on all train legit rows + ``k`` train frauds.

    For k = 1 every train fraud is tried on its own when there are at most ``exhaustive_single_max`` of them;
    for k >= the number of train frauds there is one fit; otherwise ``draws`` random subsets.
    """
    from sklearn.metrics import average_precision_score

    y_tr = np.asarray(y_tr).astype(bool)
    y_te = np.asarray(y_te).astype(int)
    frauds, legit = np.flatnonzero(y_tr), np.flatnonzero(~y_tr)
    if frauds.size == 0 or y_te.sum() == 0:
        return []
    rng = np.random.default_rng(seed)
    out = []
    for k in sorted({min(int(k), len(frauds)) for k in ks if k >= 1}):
        if k >= len(frauds):
            subsets = [frauds]
        elif k == 1 and len(frauds) <= exhaustive_single_max:
            subsets = [frauds[[i]] for i in range(len(frauds))]
        else:
            subsets = [rng.choice(frauds, size=k, replace=False) for _ in range(draws)]
        aps = []
        for pick in subsets:
            idx = np.concatenate([legit, pick])
            model = _lr_pipeline().fit(X_tr[idx], y_tr[idx])
            aps.append(float(average_precision_score(y_te, model.predict_proba(X_te)[:, 1])))
        a = np.array(aps)
        out.append({"k": int(k), "n_fits": int(a.size), "ap_min": float(a.min()), "ap_median": float(np.median(a)),
                    "ap_mean": float(a.mean()), "ap_max": float(a.max())})  # fmt: skip
    return out


def linear_r2(X_fit: np.ndarray, y_fit: np.ndarray, X_eval: np.ndarray, y_eval: np.ndarray) -> float:
    """Held-out R^2 of ordinary least squares."""
    from sklearn.linear_model import LinearRegression
    from sklearn.metrics import r2_score

    model = LinearRegression().fit(X_fit, y_fit)
    return float(r2_score(y_eval, model.predict(X_eval)))


def lgbm_r2(
    X_tr: np.ndarray, y_tr: np.ndarray, X_va: np.ndarray, y_va: np.ndarray, X_te: np.ndarray, y_te: np.ndarray
) -> dict:
    """Small LightGBM regressor: fit on train, early-stop on val (patience 50, <= 1000 rounds), R^2 on test."""
    import lightgbm as lgb
    from sklearn.metrics import r2_score

    params = {
        "objective": "regression", "learning_rate": 0.05, "num_leaves": 15, "min_data_in_leaf": 50,
        "feature_fraction": 0.8, "bagging_fraction": 0.8, "bagging_freq": 1, "lambda_l2": 1.0,
        "seed": SEED, "deterministic": True, "force_row_wise": True, "verbose": -1, "num_threads": 1,
    }  # fmt: skip
    dtr = lgb.Dataset(X_tr, label=y_tr)
    dva = lgb.Dataset(X_va, label=y_va, reference=dtr)
    bst = lgb.train(params, dtr, num_boost_round=1000, valid_sets=[dva],
                    callbacks=[lgb.early_stopping(50, verbose=False)])  # fmt: skip
    k = int(bst.best_iteration) or int(bst.num_trees())
    return {
        "r2_test": float(r2_score(y_te, bst.predict(X_te, num_iteration=k, num_threads=1))),
        "r2_val": float(r2_score(y_va, bst.predict(X_va, num_iteration=k, num_threads=1))),
        "best_iteration": k,
        "params": {key: params[key] for key in ("learning_rate", "num_leaves", "min_data_in_leaf")},
    }


def confidence_formula_matches(p: np.ndarray, conf: np.ndarray) -> dict:
    """Rows where confidence == |p - 0.43| / 0.57 x 100 (within 0.5 points), also tried on a 0-1 scale."""
    p = np.asarray(p, dtype=np.float64)
    c = np.asarray(conf, dtype=np.float64)
    formula = np.abs(p - 0.43) / 0.57 * 100.0
    ok = np.isfinite(p) & np.isfinite(c)
    return {
        "n_compared": int(ok.sum()),
        "matches_0_100": int((np.abs(formula - c)[ok] <= 0.5).sum()),
        "matches_0_1": int((np.abs(formula / 100.0 - c)[ok] <= 0.005).sum()),
        "corr_with_distance": float(np.corrcoef(c[ok], np.abs(p[ok] - 0.43))[0, 1]) if ok.sum() > 2 else None,
    }


def _split_masks(t: np.ndarray, dataset: str) -> dict[str, np.ndarray]:
    t = np.asarray(t, dtype=np.float64)
    return {name: (t >= lo) & (t < hi) for name, (lo, hi) in SPLIT_BOUNDS[dataset].items()}


def _epoch_s(ts: pd.Series) -> np.ndarray:
    """tz-aware datetimes -> float epoch seconds (NaT -> NaN); resolution-independent (pandas 3 uses us)."""
    return ((ts - pd.Timestamp("1970-01-01", tz="UTC")) / pd.Timedelta(seconds=1)).to_numpy(dtype=np.float64)


def _utc(t: float) -> str:
    return datetime.fromtimestamp(float(t), tz=timezone.utc).strftime("%Y-%m-%d %H:%M:%S")


def _range(s: pd.Series) -> list[float] | None:
    s = pd.to_numeric(s, errors="coerce").dropna()
    return [float(s.min()), float(s.max())] if len(s) else None


def _ulb_work(ulb: pd.DataFrame) -> pd.DataFrame:
    """Raw ULB -> v1..v28, amount, label, t (seconds since the first transaction)."""
    out = pd.DataFrame({c: ulb[c.upper()].to_numpy(dtype=np.float64) for c in V_COLS})
    out["amount"] = ulb["Amount"].to_numpy(dtype=np.float64)
    out["label"] = ulb["Class"].to_numpy().astype(np.int8)
    out["t"] = ulb["Time"].to_numpy(dtype=np.float64)
    return out


def _zenodo_label(df: pd.DataFrame) -> np.ndarray:
    return pd.to_numeric(df["is_fraud"], errors="coerce").fillna(0).to_numpy().astype(bool)


# ============================================================================================ checks
def _check_versions(v7: pd.DataFrame, v5: pd.DataFrame) -> tuple[dict, pd.DataFrame, pd.DataFrame]:
    """v5 == v7 proof on the shared January rows. Returns (check, v5 January rows, v5-only rows)."""
    ids7 = v7["transaction_id"].astype(str)
    in7 = v5["transaction_id"].astype(str).isin(set(ids7))
    jan, extras = v5[in7], v5[~in7].reset_index(drop=True)
    aligned = jan.set_index(jan["transaction_id"].astype(str)).reindex(ids7.to_numpy())
    equal: dict[str, int] = {}
    max_diff: dict[str, float] = {}
    common = [c for c in v7.columns if c in v5.columns and c not in ("transaction_id", "timestamp")]
    for c in common:
        a, b = aligned[c], v7[c].set_axis(aligned.index)
        if pd.api.types.is_numeric_dtype(a) and pd.api.types.is_numeric_dtype(b):
            x, y = a.to_numpy(dtype=np.float64), b.to_numpy(dtype=np.float64)
            same = (x == y) | (np.isnan(x) & np.isnan(y))
            equal[c] = int(same.sum())
            diff = np.abs(x - y)
            max_diff[c] = float(np.nanmax(diff)) if np.isfinite(diff).any() else 0.0
        else:
            equal[c] = int((a.astype(str).to_numpy() == b.astype(str).to_numpy()).sum())
    rl5, rl7 = aligned["risk_level"].astype(str).to_numpy(), v7["risk_level"].astype(str).to_numpy()
    rdiff = rl5 != rl7
    t7 = v7["time_value"].to_numpy(dtype=np.float64)
    ts7 = pd.to_datetime(v7["timestamp"], format="%m/%d/%Y %H:%M", errors="coerce", utc=True)
    ts5 = pd.to_datetime(aligned["timestamp"], format="%Y-%m-%d %H:%M:%S", errors="coerce", utc=True)
    check = {
        "v7_rows": int(len(v7)),
        "v5_rows": int(len(v5)),
        "v5_january_rows": int(len(jan)),
        "v5_extra_rows": int(len(extras)),
        "v5_ids_unique": bool(v5["transaction_id"].is_unique),
        "same_ids": bool(len(jan) == len(v7) == jan["transaction_id"].nunique() == ids7.nunique()),
        "columns_only_in_v5": [c for c in v5.columns if c not in v7.columns],
        "columns_only_in_v7": [c for c in v7.columns if c not in v5.columns],
        "rows_equal_by_column": equal,
        "max_abs_diff_numeric": max_diff,
        "numeric_columns_identical": bool(all(v == len(v7) for c, v in equal.items() if c in max_diff)),
        "risk_level_differences": {
            "n": int(rdiff.sum()),
            "v5_values": pd.Series(rl5[rdiff]).value_counts().to_dict(),
            "v7_values": pd.Series(rl7[rdiff]).value_counts().to_dict(),
            "fraud_probability_range": _range(v7["fraud_probability"][rdiff]),
        },
        "v5_risk_levels": pd.Series(rl5).value_counts().to_dict(),
        "timestamp": {
            "v5_format_yyyy_mm_dd_hh_mm_ss": int(aligned["timestamp"].astype(str).str.fullmatch(r"\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}").sum()),
            "v7_format_m_d_yyyy_h_mm": int(v7["timestamp"].astype(str).str.fullmatch(r"\d{1,2}/\d{1,2}/\d{4} \d{1,2}:\d{2}").sum()),
            "v7_equals_time_value_to_minute": int((_epoch_s(ts7) == np.floor(t7 / 60) * 60).sum()),
            "v5_equals_time_value_to_second": int((_epoch_s(ts5) == t7).sum()),
        },
    }  # fmt: skip
    if "test_date" in aligned.columns:
        check["v5_test_date_equals_timestamp_date"] = int(
            (aligned["test_date"].astype(str).to_numpy() == aligned["timestamp"].astype(str).str[:10].to_numpy()).sum()
        )
    return check, jan, extras


def _check_v5_extras(extras: pd.DataFrame, ulb_v: np.ndarray, ulb_amount: np.ndarray, ulb_label: np.ndarray) -> dict:
    """The v5-only rows: PaySim-style layout vs rounded ULB copies (verified against the ULB rows themselves)."""
    if extras.empty:
        return {"n": 0}
    Vx = extras[list(V_COLS)].to_numpy(dtype=np.float64)
    paysim = (extras["v2"].to_numpy(dtype=np.float64) == extras["amount"].to_numpy(dtype=np.float64)) & (
        Vx[:, 6:] == 0
    ).all(axis=1)
    copy = row_matches(Vx, ulb_v, ROUND_DECIMALS)
    ts = pd.to_datetime(extras["timestamp"], format="%Y-%m-%d %H:%M:%S", errors="coerce")
    ids = extras["transaction_id"].astype(str)
    out: dict[str, Any] = {
        "n": int(len(extras)),
        "timestamp_range": [str(ts.min()), str(ts.max())] if ts.notna().any() else None,
        "time_value_range": _range(extras["time_value"]),
        "labels": pd.Series(_zenodo_label(extras).astype(int)).value_counts().sort_index().to_dict(),
        "fraud_probability_range": _range(extras["fraud_probability"]),
        "recommendation_not_block_or_allow": int((~extras["recommendation"].isin(("BLOCK", "ALLOW"))).sum()),
        "recommendation_values": extras["recommendation"].astype(str).value_counts().to_dict(),
        "distinct_ips": ip_summary(extras["ip_address"])["n_unique"] if "ip_address" in extras else None,
        "max_abs_v": float(np.abs(Vx).max()),
        "paysim_layout": {
            "n": int(paysim.sum()),
            "rule": "v2 == amount and v7..v28 all exactly 0 (v1 = step, v2 = amount, v3..v6 = PaySim balances)",
            "id_prefix_txn": int(ids[paysim].str.startswith("txn_").sum()),
            "labels": pd.Series(_zenodo_label(extras[paysim]).astype(int)).value_counts().sort_index().to_dict(),
        },
        "other": int((~paysim & ~copy).sum()),
    }
    if copy.any():
        d, idx = nearest_distances(Vx[copy], ulb_v, k=2)
        rows = sorted({int(i) for i in idx[:, 0]})
        out["ulb_copies"] = {
            "n": int(copy.sum()),
            "rule": f"v1..v28 equal a ULB row after rounding the ULB row to {ROUND_DECIMALS} decimals",
            "ulb_rows": rows,
            "id_hex8": int(ids[copy].str.fullmatch(r"[0-9a-f]{8}").sum()),
            "distance_to_ulb_row": distance_summary(d[:, 0]),
            "second_nearest_ulb_distance_min": float(d[:, 1].min()),
            "amounts": sorted({float(a) for a in extras.loc[copy, "amount"]}),
            "ulb_amounts": [float(ulb_amount[r]) for r in rows],
            "labels": pd.Series(_zenodo_label(extras[copy]).astype(int)).value_counts().sort_index().to_dict(),
            "ulb_labels": [int(ulb_label[r]) for r in rows],
        }
    else:
        out["ulb_copies"] = {"n": 0}
    return out


def _check_labels(v7: pd.DataFrame) -> dict:
    y = _zenodo_label(v7)
    rec = v7["recommendation"].astype(str).to_numpy()
    p = pd.to_numeric(v7["fraud_probability"], errors="coerce").to_numpy(dtype=np.float64)
    block, allow = rec == "BLOCK", rec == "ALLOW"
    fn_p = np.sort(p[allow & y])
    fp_p = np.sort(p[block & ~y])
    ct = pd.crosstab(pd.Series(rec, name="recommendation"), pd.Series(y.astype(int), name="is_fraud"))
    return {
        "n": int(len(v7)),
        "n_fraud": int(y.sum()),
        "n_legit": int((~y).sum()),
        "fraud_rate": float(y.mean()),
        "crosstab": {str(r): {str(k): int(v) for k, v in row.items()} for r, row in ct.iterrows()},
        "n_block": int(block.sum()),
        "n_allow": int(allow.sum()),
        "tp": int((block & y).sum()),
        "fp": int((block & ~y).sum()),
        "fn": int((allow & y).sum()),
        "tn": int((allow & ~y).sum()),
        "fn_fraud_probability": fn_p.tolist(),
        "fn_in_030_042": int(((fn_p >= 0.30) & (fn_p <= 0.42)).sum()),
        "fp_fraud_probability_range": [float(fp_p.min()), float(fp_p.max())] if fp_p.size else None,
        "block_p_range": _range(pd.Series(p[block])),
        "allow_p_range": _range(pd.Series(p[allow])),
        "rule_violations_block_le_043": int((block & (p <= 0.43)).sum()),
        "rule_violations_allow_gt_043": int((allow & (p > 0.43)).sum()),
    }


def _check_risk_levels(v7: pd.DataFrame) -> dict:
    lvl = v7["risk_level"].astype(str).to_numpy()
    rec = v7["recommendation"].astype(str).to_numpy()
    p = pd.to_numeric(v7["fraud_probability"], errors="coerce").to_numpy(dtype=np.float64)
    ct = pd.crosstab(pd.Series(lvl, name="risk_level"), pd.Series(rec, name="recommendation"))
    by = {}
    for name in sorted(set(lvl)):
        m = lvl == name
        by[name] = {"n": int(m.sum()), "p_range": [float(np.nanmin(p[m])), float(np.nanmax(p[m]))],
                    "block": int((m & (rec == "BLOCK")).sum()), "allow": int((m & (rec == "ALLOW")).sum())}  # fmt: skip
    band = (p >= 0.30) & (p <= 0.43)
    return {
        "crosstab": {str(r): {str(k): int(v) for k, v in row.items()} for r, row in ct.iterrows()},
        "by_level": by,
        "low_with_p_ge_030": int(((lvl == "LOW") & (p >= 0.30)).sum()),
        "rows_with_p_in_030_043": int(band.sum()),
        "rows_with_p_in_030_043_by_level": pd.Series(lvl[band]).value_counts().to_dict(),
        "medium_outside_030_043": int(((lvl == "MEDIUM") & ~band).sum()),
        "high_with_p_le_043": int(((lvl == "HIGH") & (p <= 0.43)).sum()),
        "n_medium": int((lvl == "MEDIUM").sum()),
        "medium_block": int(((lvl == "MEDIUM") & (rec == "BLOCK")).sum()),
        "n_high": int((lvl == "HIGH").sum()),
        "high_block": int(((lvl == "HIGH") & (rec == "BLOCK")).sum()),
    }


def _check_incumbent_score(v7: pd.DataFrame) -> dict:
    from scipy import stats
    from sklearn.metrics import roc_auc_score

    p = pd.to_numeric(v7["fraud_probability"], errors="coerce").to_numpy(dtype=np.float64)
    y = _zenodo_label(v7)
    rec = v7["recommendation"].astype(str).to_numpy()
    cents = np.round(p * 100).astype(int)
    al = (rec == "ALLOW") & ~y
    vals, counts = np.unique(cents[al], return_counts=True)
    interior = counts[1:-1] if counts.size > 2 else counts
    out = summary_stats(p)
    out.update({
        "two_decimal_values": bool(np.allclose(p, np.round(p, 2), atol=1e-9, rtol=0)),
        "n_distinct": int(np.unique(p).size),
        "auc_vs_label": float(roc_auc_score(y.astype(int), p)) if 0 < y.sum() < len(y) else None,
        "legit_allow": {
            "n": int(al.sum()),
            "values_cents": vals.tolist(),
            "counts": counts.tolist(),
            "range": [float(vals.min()) / 100, float(vals.max()) / 100] if vals.size else None,
            "interior_count_range": [int(interior.min()), int(interior.max())] if interior.size else None,
            "interior_chi2_uniform_p": float(stats.chisquare(interior).pvalue) if interior.size > 1 else None,
        },
        "fraud_counts_cents": dict(zip(*[a.tolist() for a in np.unique(cents[y], return_counts=True)])),
        "legit_counts_cents": dict(zip(*[a.tolist() for a in np.unique(cents[~y], return_counts=True)])),
    })  # fmt: skip
    return out


def _check_incumbent_r2(v7: pd.DataFrame) -> dict:
    """Can fraud_probability be predicted from the inputs? Time-split protocol (train / val / test as in splits)."""
    p = pd.to_numeric(v7["fraud_probability"], errors="coerce").to_numpy(dtype=np.float64)
    y = _zenodo_label(v7)
    X = build_features(v7)
    t = v7["time_value"].to_numpy(dtype=np.float64)
    X30 = np.column_stack([X, t])
    m = _split_masks(t, "zenodo_v7")
    tr, va, te = m["train"], m["val"], m["test"]
    fit = tr | va
    lgb29 = lgbm_r2(X[tr], p[tr], X[va], p[va], X[te], p[te])
    lgb30 = lgbm_r2(X30[tr], p[tr], X30[va], p[va], X30[te], p[te])
    lg = ~y
    lgb29_legit = lgbm_r2(X[tr & lg], p[tr & lg], X[va & lg], p[va & lg], X[te & lg], p[te & lg])
    from sklearn.metrics import r2_score

    class_mean = np.where(y, p[fit & y].mean() if (fit & y).any() else 0.0, p[fit & ~y].mean())
    return {
        "protocol": (
            "target fraud_probability; inputs = the 29 model features (v1..v28, log1p(amount)), '30' adds time_value; "
            "linear: OLS fit on train+val (Jan 1-24), R^2 on test (Jan 25-31); LightGBM: fit on train (Jan 1-17), "
            "early-stopped on val (Jan 18-24), R^2 on test"
        ),
        "n_fit": int(fit.sum()),
        "n_test": int(te.sum()),
        "linear_29": linear_r2(X[fit], p[fit], X[te], p[te]),
        "linear_30": linear_r2(X30[fit], p[fit], X30[te], p[te]),
        "lgbm_29": lgb29,
        "lgbm_30": lgb30,
        "linear_29_legit_only": linear_r2(X[fit & lg], p[fit & lg], X[te & lg], p[te & lg]),
        "lgbm_29_legit_only": lgb29_legit,
        "label_only_class_mean": float(r2_score(p[te], class_mean[te])),
    }


def _check_learning_curves(v7: pd.DataFrame, ulb_w: pd.DataFrame, seed: int) -> dict:
    zX, zy = build_features(v7), _zenodo_label(v7)
    zm = _split_masks(v7["time_value"].to_numpy(dtype=np.float64), "zenodo_v7")
    uX, uy = build_features(ulb_w), ulb_w["label"].to_numpy().astype(bool)
    um = _split_masks(ulb_w["t"].to_numpy() + ULB_EPOCH_ANCHOR, "ulb")
    z_frauds, u_frauds = int(zy[zm["train"]].sum()), int(uy[um["train"]].sum())
    return {
        "protocol": (
            "StandardScaler + LogisticRegression(C=1, class_weight='balanced') on all train-split legit rows + k "
            "train-split frauds; PR-AUC (average precision) on the test split. k = 1: every train fraud on its own "
            "(Zenodo) or 5 random draws (ULB); other k: 10 (Zenodo) / 5 (ULB) random draws; k = all: one fit."
        ),
        "zenodo": {
            "train_frauds": z_frauds,
            "test_rows": int(zm["test"].sum()),
            "test_frauds": int(zy[zm["test"]].sum()),
            "curve": learning_curve(zX[zm["train"]], zy[zm["train"]], zX[zm["test"]], zy[zm["test"]],
                                    (1, 2, 3, 5, 10, 20, z_frauds), draws=10, seed=seed),
        },
        "ulb": {
            "train_frauds": u_frauds,
            "test_rows": int(um["test"].sum()),
            "test_frauds": int(uy[um["test"]].sum()),
            "curve": learning_curve(uX[um["train"]], uy[um["train"]], uX[um["test"]], uy[um["test"]],
                                    (1, 2, 5, 10, 20, 50, 100, u_frauds), draws=5, exhaustive_single_max=0, seed=seed),
        },
    }  # fmt: skip


def _check_not_ulb_rows(zV: np.ndarray, zy: np.ndarray, uV: np.ndarray, nn_sample: int, seed: int) -> dict:
    rng = np.random.default_rng(seed)
    n = len(zV)
    sample = np.arange(n) if nn_sample <= 0 or nn_sample >= n else np.sort(rng.choice(n, nn_sample, replace=False))
    d_z, _ = nearest_distances(zV[sample], uV)
    d_f, _ = nearest_distances(zV[np.flatnonzero(zy)], uV) if zy.any() else (np.array([]), None)
    ref = np.sort(rng.choice(len(uV), min(ULB_REF_SAMPLE, len(uV)), replace=False))
    d_u, _ = nearest_distances(uV[ref], uV, exclude_self=True)
    zs = (zV - zV.mean(axis=0)) / zV.std(axis=0)
    us = (uV - uV.mean(axis=0)) / uV.std(axis=0)
    d_s, _ = nearest_distances(zs[sample], us)
    return {
        "exact_match": {
            "decimals": ROUND_DECIMALS,
            "zenodo_rows": int(n),
            "zenodo_rows_matching_a_ulb_row": int(row_matches(zV, uV, ROUND_DECIMALS).sum()),
        },
        "nearest_neighbour": {
            "space": "v1..v28 as given (Euclidean)",
            "sample": int(len(sample)),
            "seed": seed,
            "zenodo_to_ulb": distance_summary(d_z[:, 0]),
            "zenodo_frauds_to_ulb": distance_summary(d_f[:, 0]) if len(d_f) else None,
            "ulb_to_other_ulb_rows": distance_summary(d_u[:, 0]),
            "standardized_zenodo_to_ulb": distance_summary(d_s[:, 0]),
            "rounding_bound": float(np.sqrt(len(V_COLS)) * 0.5 * 10.0**-ROUND_DECIMALS),
        },
    }


def compute_checks(inputs: AuditInputs, *, nn_sample: int = DEFAULT_NN_SAMPLE, seed: int = SEED) -> dict:
    """All supporting checks (JSON-ready dict). Pure: reads only ``inputs``; never returns an IP address."""
    from sklearn.metrics import roc_auc_score

    v7, v5 = inputs.v7, inputs.v5
    ulb_w = _ulb_work(inputs.ulb)
    zV = v7[list(V_COLS)].to_numpy(dtype=np.float64)
    uV = ulb_w[list(V_COLS)].to_numpy(dtype=np.float64)
    zy = _zenodo_label(v7)
    uy = ulb_w["label"].to_numpy().astype(bool)
    checks: dict[str, Any] = {}

    checks["files"] = {
        "v7": {"rows": int(len(v7)), "columns": int(v7.shape[1]), "column_names": list(map(str, v7.columns))},
        "v5": {"rows": int(len(v5)), "columns": int(v5.shape[1]), "column_names": list(map(str, v5.columns))},
        "ulb": {"rows": int(len(ulb_w)), "frauds": int(uy.sum()), "columns": int(inputs.ulb.shape[1])},
    }
    checks["versions"], v5_jan, extras = _check_versions(v7, v5)
    checks["v5_extras"] = _check_v5_extras(extras, uV, ulb_w["amount"].to_numpy(), ulb_w["label"].to_numpy())

    ids = v7["transaction_id"].astype(str)
    checks["transaction_id"] = {
        "n": int(len(ids)),
        "n_unique": int(ids.nunique()),
        "duplicates": int(ids.duplicated().sum()),
        "length_counts": {str(k): int(v) for k, v in ids.str.len().value_counts().sort_index().items()},
        "txn_plus_12_alnum": int(ids.str.fullmatch(r"TXN[A-Z0-9]{12}").sum()),
        "hex8": int(ids.str.fullmatch(r"[0-9a-fA-F]{8}").sum()),
    }

    t = v7["time_value"].to_numpy(dtype=np.float64)
    checks["time"] = {
        "time_value_min": float(t.min()),
        "time_value_max": float(t.max()),
        "min_utc": _utc(t.min()),
        "max_utc": _utc(t.max()),
        "ulb_time_range": [float(ulb_w["t"].min()), float(ulb_w["t"].max())],
        "tied_time_values": int(pd.Series(t).duplicated().sum()),
        "newest_first": bool(pd.Series(t).is_monotonic_decreasing),
    }
    day = pd.to_datetime(t, unit="s", utc=True).strftime("%Y-%m-%d")
    dc = pd.Series(day).value_counts().sort_index()
    daily: dict[str, Any] = {"counts": {str(k): int(v) for k, v in dc.items()}, "n_days": int(len(dc)),
                             "mean": float(dc.mean()), "min": int(dc.min()), "max": int(dc.max()),
                             "dispersion_index": float(dc.var(ddof=1) / dc.mean()) if len(dc) > 1 else None}  # fmt: skip
    if len(dc) == len(README_DAILY_V7):
        approx = np.array(README_DAILY_V7, dtype=float)
        dev = np.abs(dc.to_numpy() - approx)
        daily.update({"readme_approx": list(README_DAILY_V7), "max_abs_dev_vs_readme": float(dev.max()),
                      "max_rel_dev_vs_readme": float((dev / approx).max()),
                      "corr_with_readme": float(np.corrcoef(dc.to_numpy(), approx)[0, 1])})  # fmt: skip
    checks["daily"] = daily

    amt = v7["amount"].to_numpy(dtype=np.float64)
    checks["amount"] = {
        "zenodo": summary_stats(amt),
        "zenodo_fraud_median": float(np.median(amt[zy])) if zy.any() else None,
        "zenodo_legit_median": float(np.median(amt[~zy])),
        "zenodo_auc": float(roc_auc_score(zy.astype(int), amt)) if 0 < zy.sum() < len(zy) else None,
        "ulb": summary_stats(ulb_w["amount"]),
        "ulb_min_positive": float(ulb_w["amount"][ulb_w["amount"] > 0].min()),
    }

    zl = zV[~zy]
    zp, up = moment_profile(zV), moment_profile(uV)
    checks["moments"] = {
        "columns": list(V_COLS),
        "zenodo": zp,
        "zenodo_legit_std": zl.std(axis=0, ddof=1).tolist(),
        "ulb": up,
        "summary": {
            "zenodo_std_range": [min(zp["std"]), max(zp["std"])],
            "zenodo_legit_std_range": [float(zl.std(axis=0, ddof=1).min()), float(zl.std(axis=0, ddof=1).max())],
            "ulb_std_range": [min(up["std"]), max(up["std"])],
            "ulb_v1_std": up["std"][0],
            "ulb_v28_std": up["std"][-1],
            "spearman_index_std_zenodo": spearman(range(28), zp["std"]),
            "spearman_index_std_ulb": spearman(range(28), up["std"]),
            "zenodo_max_abs_skew": float(np.max(np.abs(zp["skew"]))),
            "ulb_max_abs_skew": float(np.max(np.abs(up["skew"]))),
            "zenodo_max_kurtosis": float(np.max(zp["kurtosis"])),
            "ulb_max_kurtosis": float(np.max(up["kurtosis"])),
            "zenodo_max_abs_corr": max_abs_offdiag_corr(zV),
            "zenodo_legit_max_abs_corr": max_abs_offdiag_corr(zl),
            "ulb_max_abs_corr": max_abs_offdiag_corr(uV),
        },
    }

    zX, uX = build_features(v7), build_features(ulb_w)
    zs, us = standardized_shift(zX, zy), standardized_shift(uX, uy)
    checks["class_shift"] = {
        "definition": "(mean over frauds - mean over legit) / SD over legit, per model input",
        "inputs": list(AUDIT_INPUTS),
        "zenodo": zs.tolist(),
        "ulb": us.tolist(),
        "zenodo_n_gt_1sd": int((np.abs(zs) > 1).sum()),
        "corr_with_ulb_v1_v28": float(np.corrcoef(zs[: len(V_COLS)], us[: len(V_COLS)])[0, 1]),
        "ulb_n_gt_1sd": int((np.abs(us) > 1).sum()),
        "zenodo_gt_1sd": [c for c, s in zip(AUDIT_INPUTS, zs) if abs(s) > 1],
    }
    za, ua = univariate_auc(zX, zy), univariate_auc(uX, uy)
    zsep, usep = separation(za), separation(ua)
    checks["univariate_auc"] = {
        "definition": "ROC-AUC of each input alone as a score; separation = max(AUC, 1 - AUC)",
        "inputs": list(AUDIT_INPUTS),
        "zenodo_auc": za.tolist(),
        "ulb_auc": ua.tolist(),
        "zenodo_separation": zsep.tolist(),
        "ulb_separation": usep.tolist(),
        "zenodo_perfect": [c for c, s in zip(AUDIT_INPUTS, zsep) if round(float(s), 3) == 1.0],
        "zenodo_ge_099": [c for c, s in zip(AUDIT_INPUTS, zsep) if s >= 0.99],
        "zenodo_best": {"input": AUDIT_INPUTS[int(np.argmax(zsep))], "separation": float(zsep.max())},
        "ulb_best": {"input": AUDIT_INPUTS[int(np.argmax(usep))], "separation": float(usep.max())},
    }
    checks["learning_curve"] = _check_learning_curves(v7, ulb_w, seed)
    checks["incumbent_r2"] = _check_incumbent_r2(v7)
    checks["incumbent_score"] = _check_incumbent_score(v7)
    checks["labels"] = _check_labels(v7)
    checks["risk_levels"] = _check_risk_levels(v7)
    checks["confidence"] = {
        **summary_stats(v7["confidence"]),
        "n_distinct": int(v7["confidence"].nunique()),
        **confidence_formula_matches(v7["fraud_probability"].to_numpy(), v7["confidence"].to_numpy()),
    }
    if "response_time_ms" in v7.columns:
        rt = pd.to_numeric(v7["response_time_ms"], errors="coerce")
        checks["response_time"] = {
            **summary_stats(rt),
            "integer_valued": bool((rt.dropna() % 1 == 0).all()),
            "present_in_v5": "response_time_ms" in v5.columns,
            "provenance": "logged by the original system; includes network/DB time per the README; provenance unverified",
        }
    else:
        checks["response_time"] = {"n": 0, "present_in_v5": "response_time_ms" in v5.columns}
    checks["missing"] = {
        "v7_total": int(v7.isna().sum().sum()),
        "v7_by_column": {str(c): int(n) for c, n in v7.isna().sum().items() if n},
        "v5_january_total": int(v5_jan.isna().sum().sum()),
        "v5_extras_by_column": {str(c): int(n) for c, n in extras.isna().sum().items() if n},
    }
    ip7 = ip_summary(v7["ip_address"]) if "ip_address" in v7.columns else {"n": 0}
    checks["ip"] = {
        "v7": ip7,
        "v5_january_equal_to_v7": checks["versions"]["rows_equal_by_column"].get("ip_address"),
        "v5_extras": ip_summary(extras["ip_address"]) if "ip_address" in extras.columns and len(extras) else {"n": 0},
        "note": "counts only; no address is written to any output",
    }
    checks["hourly"] = {
        "definition": "hour = (t mod 86400) // 3600; Zenodo t = time_value (UTC epoch), ULB t = Time (s since first tx)",
        "zenodo": hourly_profile(t, zy),
        "ulb": hourly_profile(ulb_w["t"].to_numpy(), uy),
    }
    n_test, n_test_pos = stratified_test_counts(uy.astype(int), 0.2, seed)
    checks["ulb_split"] = {
        "method": "sklearn train_test_split(test_size=0.2, stratify=Class) on ULB (sizes do not depend on the seed)",
        "ulb_rows": int(len(uy)),
        "ulb_frauds": int(uy.sum()),
        "test_rows": n_test,
        "test_frauds": n_test_pos,
        "zenodo_rows": int(len(v7)),
        "zenodo_frauds": int(zy.sum()),
        "matches_zenodo": bool(n_test == len(v7) and n_test_pos == int(zy.sum())),
        "ulb_fraud_rate": float(uy.mean()),
        "zenodo_fraud_rate": float(zy.mean()),
    }
    checks["not_ulb_rows"] = _check_not_ulb_rows(zV, zy, uV, nn_sample, seed)
    return checks


# ============================================================================================ claims
@dataclass(frozen=True)
class ClaimSpec:
    """One README claim: what it says, the README phrases it rests on, and how it is judged from the checks."""

    id: str
    section: str
    claim: str
    quotes: tuple[str, ...]
    data: tuple[str, ...]
    judge: Callable[[dict], tuple[str, str, dict]]  # checks -> (verdict, observed, evidence)


def _v(ok: bool) -> str:
    return "CONSISTENT" if ok else "INCONSISTENT"


def _close(obs: float | None, claimed: float, rel: float, abs_: float = 0.0) -> bool:
    return obs is not None and abs(obs - claimed) <= max(abs_, rel * abs(claimed))


def _j_overview(c: dict) -> tuple[str, str, dict]:
    f, lab, d, t = c["files"]["v7"], c["labels"], c["daily"], c["time"]
    rel = d.get("max_rel_dev_vs_readme")
    ok = (
        f["rows"] == 56_962 and f["columns"] == 39 and lab["n_fraud"] == 98 and lab["n_legit"] == 56_864
        and round(100 * lab["fraud_rate"], 3) == 0.172 and t["min_utc"][:10] == "2026-01-01"
        and t["max_utc"][:10] == "2026-01-31" and d["n_days"] == 31 and abs(d["mean"] - 1837) < 1
        and rel is not None and rel <= 0.10
    )  # fmt: skip
    obs = (
        f"v7: {f['rows']:,} rows x {f['columns']} columns; {lab['n_fraud']} frauds / {lab['n_legit']:,} legit "
        f"({lab['fraud_rate']:.3%}); {t['min_utc']} to {t['max_utc']} UTC over {d['n_days']} days, "
        f"{d['mean']:,.1f} rows/day (daily {d['min']:,}-{d['max']:,}"
        + (f", within {rel:.1%} of the README's approximate daily table)" if rel is not None else ")")
    )
    ev = {"rows": f["rows"], "columns": f["columns"], "frauds": lab["n_fraud"], "legit": lab["n_legit"],
          "fraud_rate": lab["fraud_rate"], "first_utc": t["min_utc"], "last_utc": t["max_utc"],
          "mean_per_day": d["mean"], "daily_max_rel_dev_vs_readme": rel,
          "daily_corr_with_readme": d.get("corr_with_readme")}  # fmt: skip
    return _v(ok), obs, ev


def _j_v5_deposit(c: dict) -> tuple[str, str, dict]:
    f, x, ver = c["files"]["v5"], c["v5_extras"], c["versions"]
    cp, ps = x.get("ulb_copies", {"n": 0}), x.get("paysim_layout", {"n": 0})
    ok = f["rows"] == 56_962 and f["columns"] == 38 and x["n"] == 0 and "response_time_ms" in f["column_names"]
    crit = ver["v5_risk_levels"].get("CRITICAL", 0)
    dates = x.get("timestamp_range") or ["?", "?"]
    obs = (
        f"v5 file: {f['rows']:,} rows x {f['columns']} columns (adds {', '.join(ver['columns_only_in_v5']) or '-'}; "
        f"lacks {', '.join(ver['columns_only_in_v7']) or '-'}); the README header says 38 columns but lists 39 names. "
        f"{x['n']} extra rows dated {dates[0][:10]} to {dates[1][:10]}: {ps['n']} PaySim-style rows and {cp['n']} "
        f"copies of ULB row {', '.join(map(str, cp.get('ulb_rows', []))) or '-'} rounded to {ROUND_DECIMALS} decimals"
    )
    if cp["n"]:
        obs += (f" ({cp['labels'].get(1, 0)} of {cp['n']} labelled fraud; the ULB row's Class is "
                f"{', '.join(map(str, cp['ulb_labels']))})")  # fmt: skip
    obs += f"; risk_level has an undocumented CRITICAL level ({crit} January rows; HIGH in v7)"
    ev = {"rows": f["rows"], "columns": f["columns"], "columns_only_in_v5": ver["columns_only_in_v5"],
          "columns_only_in_v7": ver["columns_only_in_v7"], "extra_rows": x["n"], "paysim_rows": ps["n"],
          "ulb_copy_rows": cp["n"], "critical_rows": crit}  # fmt: skip
    return _v(ok), obs, ev


def _j_transaction_id(c: dict) -> tuple[str, str, dict]:
    x = c["transaction_id"]
    ok = x["duplicates"] == 0 and x["hex8"] == x["n"]
    lens = ", ".join(f"{k} characters: {v:,}" for k, v in x["length_counts"].items())
    obs = (f"{x['n_unique']:,} unique ids ({x['duplicates']} duplicates), but none is 8-character hex "
           f"({x['hex8']}); lengths {lens}; {x['txn_plus_12_alnum']:,} are 'TXN' + 12 upper-case alphanumerics")  # fmt: skip
    return _v(ok), obs, {k: x[k] for k in ("n", "n_unique", "duplicates", "length_counts", "txn_plus_12_alnum", "hex8")}


def _j_time_value(c: dict) -> tuple[str, str, dict]:
    t, ver = c["time"], c["versions"]["timestamp"]
    ok = t["time_value_min"] >= 0 and t["time_value_max"] <= 172_792
    obs = (
        f"time_value is a Unix epoch: {t['time_value_min']:,.0f}-{t['time_value_max']:,.0f} "
        f"({t['min_utc']} to {t['max_utc']} UTC), equal to the timestamp column (v7 to the minute in "
        f"{ver['v7_equals_time_value_to_minute']:,} rows, v5 to the second in {ver['v5_equals_time_value_to_second']:,}); "
        f"0-172,792 is exactly ULB's Time range {t['ulb_time_range'][0]:,.0f}-{t['ulb_time_range'][1]:,.0f}; "
        f"v7's timestamp is written 'M/D/YYYY H:MM', not 'YYYY-MM-DD HH:MM:SS'"
    )
    ev = {"min": t["time_value_min"], "max": t["time_value_max"], "claimed": [0, 172_792],
          "ulb_time_range": t["ulb_time_range"], **ver}  # fmt: skip
    return _v(ok), obs, ev


README_AMOUNT = {"min": 0.01, "max": 25_691.16, "mean": 134.27, "std": 312.84, "median": 49.88}


def _j_amount(c: dict) -> tuple[str, str, dict]:
    a, u = c["amount"]["zenodo"], c["amount"]["ulb"]
    ok = (round(a["min"], 2) == README_AMOUNT["min"] and round(a["max"], 2) == README_AMOUNT["max"]
          and all(_close(a[k], README_AMOUNT[k], 0.05) for k in ("mean", "std", "median")))  # fmt: skip
    obs = (
        f"min {a['min']:,.2f}, max {a['max']:,.2f}, median {a['median']:,.2f}, mean {a['mean']:,.2f}, "
        f"SD {a['std']:,.2f} (README {README_AMOUNT['min']}-{README_AMOUNT['max']:,}, median {README_AMOUNT['median']}, "
        f"mean {README_AMOUNT['mean']}, SD {README_AMOUNT['std']}); the README maximum equals ULB's maximum Amount "
        f"({u['max']:,.2f}); fraud median {c['amount']['zenodo_fraud_median']:,.2f} vs legit "
        f"{c['amount']['zenodo_legit_median']:,.2f}"
    )
    ev = {"observed": {k: a[k] for k in README_AMOUNT}, "claimed": README_AMOUNT,
          "ulb": {k: u[k] for k in README_AMOUNT}, "amount_auc": c["amount"]["zenodo_auc"]}  # fmt: skip
    return _v(ok), obs, ev


def _j_pca(c: dict) -> tuple[str, str, dict]:
    s = c["moments"]["summary"]
    ok = s["spearman_index_std_zenodo"] <= -0.8  # PCA scores are ordered by variance (ULB: -1.00)
    obs = (
        f"SDs of v1..v28 are flat at {s['zenodo_std_range'][0]:.2f}-{s['zenodo_std_range'][1]:.2f} "
        f"(legit rows {s['zenodo_legit_std_range'][0]:.3f}-{s['zenodo_legit_std_range'][1]:.3f}), not decreasing with "
        f"the component index (Spearman {s['spearman_index_std_zenodo']:+.2f}) as PCA components do (ULB V1 "
        f"{s['ulb_v1_std']:.2f} down to V28 {s['ulb_v28_std']:.2f}, Spearman {s['spearman_index_std_ulb']:+.2f}); "
        f"max |skew| {s['zenodo_max_abs_skew']:.2f} vs ULB {s['ulb_max_abs_skew']:.1f}; max excess kurtosis "
        f"{s['zenodo_max_kurtosis']:.1f} vs ULB {s['ulb_max_kurtosis']:.0f}"
    )
    return _v(ok), obs, dict(s)


def _j_not_ulb(c: dict) -> tuple[str, str, dict]:
    nu, sp, x = c["not_ulb_rows"], c["ulb_split"], c["v5_extras"]
    em, nn = nu["exact_match"], nu["nearest_neighbour"]
    control = x.get("ulb_copies", {"n": 0})
    ok = em["zenodo_rows_matching_a_ulb_row"] == 0 and nn["zenodo_to_ulb"]["min"] > 10 * nn["rounding_bound"]
    obs = (
        f"{em['zenodo_rows_matching_a_ulb_row']} of {em['zenodo_rows']:,} rows equal a ULB row at {em['decimals']}-decimal "
        f"rounding (positive control: {control['n']} v5 copies of ULB row 0 match); nearest-ULB-row distance "
        f"(sample {nn['sample']:,}) min {nn['zenodo_to_ulb']['min']:.2f}, median {nn['zenodo_to_ulb']['median']:.2f} vs "
        f"ULB-to-ULB median {nn['ulb_to_other_ulb_rows']['median']:.2f}; yet the counts equal a 20% stratified ULB "
        f"split ({sp['test_rows']:,} / {sp['test_frauds']}). In v5, {control['n']} April-May rows are rounded "
        f"copies of ULB row 0 (see C02)"
    )
    ev = {"exact_matches": em["zenodo_rows_matching_a_ulb_row"], "positive_control_rows": control["n"],
          "nn_min": nn["zenodo_to_ulb"]["min"], "nn_median": nn["zenodo_to_ulb"]["median"],
          "ulb_self_nn_median": nn["ulb_to_other_ulb_rows"]["median"], "ulb_20pct_split": [sp["test_rows"], sp["test_frauds"]],
          "v5_note": "v5's 9 April-May rows are rounded copies of ULB row 0 (see C02)"}  # fmt: skip
    return _v(ok), obs, ev


def _j_verification(c: dict) -> tuple[str, str, dict]:
    lab = c["labels"]
    ok = lab["fn"] == 0
    obs = (
        f"{lab['fn']} ALLOW rows carry is_fraud = 1, which cannot happen if ALLOWs were auto-labelled 0 "
        f"(usage note 4 calls them 'confirmed false negatives'); {lab['fp']} of {lab['n_block']} BLOCK rows are "
        f"labelled 0; BLOCK count {lab['n_block']} vs fraud count {lab['n_fraud']} (FP = {lab['fp']}, FN = {lab['fn']})"
    )
    if lab["n_block"] == lab["n_fraud"] and lab["fp"] == lab["fn"]:
        obs += f": the BLOCK count equals the fraud count exactly, with FP = FN = {lab['fp']}"
    ev = {k: lab[k] for k in ("crosstab", "n_block", "n_fraud", "tp", "fp", "fn", "tn")}
    return _v(ok), obs, ev


def _j_false_negatives(c: dict) -> tuple[str, str, dict]:
    lab = c["labels"]
    fn_p = lab["fn_fraud_probability"]
    ok = lab["fn"] == 12 and lab["fn_in_030_042"] == lab["fn"]
    rng = f"{min(fn_p):.2f}-{max(fn_p):.2f}" if fn_p else "-"
    obs = f"{lab['fn']} false negatives (ALLOW, is_fraud = 1) with fraud_probability {rng}; {lab['fn_in_030_042']} lie in 0.30-0.42"
    return _v(ok), obs, {"fn": lab["fn"], "claimed": 12, "fn_fraud_probability": fn_p, "in_030_042": lab["fn_in_030_042"]}


def _j_block_rule(c: dict) -> tuple[str, str, dict]:
    lab, rl = c["labels"], c["risk_levels"]
    viol = lab["rule_violations_block_le_043"] + lab["rule_violations_allow_gt_043"]
    ok = viol == 0 and rl["high_block"] == rl["n_high"]
    b, a = lab["block_p_range"] or [None, None], lab["allow_p_range"] or [None, None]
    obs = (
        f"{viol} violations: BLOCK rows have fraud_probability {b[0]:.2f}-{b[1]:.2f} ({lab['n_block']}), ALLOW rows "
        f"{a[0]:.2f}-{a[1]:.2f} ({lab['n_allow']:,}); HIGH -> BLOCK {rl['high_block']}/{rl['n_high']}; the cut gives "
        f"BLOCK count = fraud count = {lab['n_block']} with FP = {lab['fp']}, FN = {lab['fn']}"
    )
    x = c["v5_extras"]
    other = x.get("recommendation_not_block_or_allow", 0)
    if other:
        obs += (f". This verdict covers v7 (and v5's January rows) only: {other} of v5's {x['n']} extra rows "
                f"carry a recommendation that is neither BLOCK nor ALLOW, with fraud_probability up to "
                f"{x['fraud_probability_range'][1]:.2f}")  # fmt: skip
    ev = {"v5_extras_not_block_or_allow": other,
          "violations": viol, "block_p_range": b, "allow_p_range": a, "high_block": rl["high_block"], "n_high": rl["n_high"],
          "n_block": lab["n_block"], "n_fraud": lab["n_fraud"], "fp": lab["fp"], "fn": lab["fn"]}  # fmt: skip
    return _v(ok), obs, ev


def _j_risk_bands(c: dict) -> tuple[str, str, dict]:
    rl = c["risk_levels"]
    by = rl["by_level"]
    ok = rl["low_with_p_ge_030"] == 0 and rl["medium_outside_030_043"] == 0 and rl["high_with_p_le_043"] == 0

    def r(name: str) -> str:
        return f"{by[name]['p_range'][0]:.2f}-{by[name]['p_range'][1]:.2f} (n = {by[name]['n']:,})" if name in by else "absent"

    obs = (
        f"observed fraud_probability by level: LOW {r('LOW')}, MEDIUM {r('MEDIUM')}, HIGH {r('HIGH')}; "
        f"{rl['low_with_p_ge_030']:,} LOW rows have p >= 0.30 and all {rl['rows_with_p_in_030_043']:,} rows with p in "
        f"0.30-0.43 are {', '.join(rl['rows_with_p_in_030_043_by_level']) or '-'}"
    )
    ev = {"by_level": by, "low_with_p_ge_030": rl["low_with_p_ge_030"], "medium_outside_030_043": rl["medium_outside_030_043"],
          "high_with_p_le_043": rl["high_with_p_le_043"]}  # fmt: skip
    return _v(ok), obs, ev


def _j_medium(c: dict) -> tuple[str, str, dict]:
    rl = c["risk_levels"]
    ok = rl["medium_block"] == 0
    obs = f"{rl['medium_block']} of {rl['n_medium']} MEDIUM rows are BLOCK"
    if rl["n_medium"] and rl["medium_block"] == rl["n_medium"]:
        obs += " (none is ALLOW): MEDIUM is BLOCK, not ALLOW"
    return _v(ok), obs, {"n_medium": rl["n_medium"], "medium_block": rl["medium_block"], "crosstab": rl["crosstab"]}


README_PROB = {"min": 0.0, "max": 1.0, "mean": 0.043, "std": 0.142, "median": 0.008}


def _j_prob_stats(c: dict) -> tuple[str, str, dict]:
    s = c["incumbent_score"]
    la = s["legit_allow"]
    ok = s["min"] >= 0 and s["max"] <= 1 and all(_close(s[k], README_PROB[k], 0.10, 0.005) for k in ("mean", "std", "median"))
    obs = (
        f"range {s['min']:.2f}-{s['max']:.2f} ({s['n_distinct']} distinct 2-decimal values), mean {s['mean']:.3f}, "
        f"SD {s['std']:.3f}, median {s['median']:.3f} (README mean {README_PROB['mean']}, SD {README_PROB['std']}, "
        f"median {README_PROB['median']}); the {la['n']:,} legit ALLOW scores are near-uniform on "
        f"{la['range'][0]:.2f}-{la['range'][1]:.2f} (interior 0.01 bins hold {la['interior_count_range'][0]:,}-"
        f"{la['interior_count_range'][1]:,} rows, chi^2 vs uniform p = {la['interior_chi2_uniform_p']:.2f})"
    )
    ev = {"observed": {k: s[k] for k in README_PROB}, "claimed": README_PROB, "n_distinct": s["n_distinct"],
          "legit_allow_range": la["range"], "legit_allow_uniform_p": la["interior_chi2_uniform_p"]}  # fmt: skip
    return _v(ok), obs, ev


def _j_sigmoid(c: dict) -> tuple[str, str, dict]:
    r = c["incumbent_r2"]
    best = max(r["linear_29"], r["linear_30"], r["lgbm_29"]["r2_test"], r["lgbm_30"]["r2_test"])
    verdict = "INCONSISTENT" if best < 0.10 else ("CONSISTENT" if best >= 0.50 else "UNVERIFIABLE")
    obs = (
        f"fraud_probability is barely predictable from the logged inputs: held-out R^2 {r['linear_29']:.3f} (linear) / "
        f"{r['lgbm_29']['r2_test']:.3f} (LightGBM) on the 29 inputs, {r['lgbm_30']['r2_test']:.3f} with time_value; "
        f"legit rows only {r['linear_29_legit_only']:.3f} / {r['lgbm_29_legit_only']['r2_test']:.3f}; the label alone gives "
        f"{r['label_only_class_mean']:.3f}. Inconsistent with a deterministic score of these inputs unless the model "
        f"used inputs or state that were not logged"
    )
    ev = {"linear_29": r["linear_29"], "linear_30": r["linear_30"], "lgbm_29": r["lgbm_29"]["r2_test"],
          "lgbm_30": r["lgbm_30"]["r2_test"], "linear_29_legit_only": r["linear_29_legit_only"],
          "lgbm_29_legit_only": r["lgbm_29_legit_only"]["r2_test"], "label_only": r["label_only_class_mean"],
          "rule": "INCONSISTENT if the best held-out R^2 < 0.10, CONSISTENT if >= 0.50, else UNVERIFIABLE"}  # fmt: skip
    return verdict, obs, ev


README_CONF = {"min": 0.0, "max": 100.0, "mean": 11.8, "std": 19.4, "median": 4.3}


def _j_confidence(c: dict) -> tuple[str, str, dict]:
    s = c["confidence"]
    ok = s["matches_0_100"] >= 0.99 * s["n_compared"] and all(_close(s[k], README_CONF[k], 0.10, 0.5) for k in ("mean", "std", "median"))
    obs = (
        f"confidence ranges {s['min']:.2f}-{s['max']:.2f} ({s['n_distinct']} distinct values), mean {s['mean']:.3f}, "
        f"SD {s['std']:.3f}, median {s['median']:.2f} (README mean {README_CONF['mean']}, SD {README_CONF['std']}, "
        f"median {README_CONF['median']}); the formula reproduces {s['matches_0_100']} of {s['n_compared']:,} rows "
        f"({s['matches_0_1']} even on a 0-1 scale); corr(confidence, |p - 0.43|) = {s['corr_with_distance']:+.3f}"
    )
    ev = {"observed": {k: s[k] for k in README_CONF}, "claimed": README_CONF, "formula_matches": s["matches_0_100"],
          "formula_matches_0_1": s["matches_0_1"], "corr_with_distance": s["corr_with_distance"]}  # fmt: skip
    return _v(ok), obs, ev


README_RT = {"min": 42, "max": 893, "mean": 372, "median": 371, "std": 47}
README_RT_PCT = {"5": 48, "25": 350, "75": 395, "95": 450, "99": 650}


def _j_response_time(c: dict) -> tuple[str, str, dict]:
    s = c["response_time"]
    if not s.get("n"):
        return "INCONSISTENT", "response_time_ms is absent from the data", {}
    summary_ok = (s["min"] == README_RT["min"] and s["max"] == README_RT["max"]
                  and all(_close(s[k], README_RT[k], 0.0, 2.0) for k in ("mean", "median", "std")))  # fmt: skip
    pct = s["percentiles"]
    pct_ok = {k: _close(pct[k], v, 0.10) for k, v in README_RT_PCT.items()}
    bad = [k for k, good in pct_ok.items() if not good]
    obs = (
        f"v7: range {s['min']:.0f}-{s['max']:.0f}, mean {s['mean']:.1f}, median {s['median']:.0f}, SD {s['std']:.1f} "
        f"({'match' if summary_ok else 'differ'}); percentiles p5 {pct['5']:.0f}, p25 {pct['25']:.0f}, "
        f"p75 {pct['75']:.0f}, p95 {pct['95']:.0f}, p99 {pct['99']:.0f}"
    )
    if bad:
        obs += "; " + ", ".join(f"p{k} {pct[k]:.0f} vs README ~{README_RT_PCT[k]}" for k in bad) + " do not match"
    obs += (
        f"; {s['missing']} missing value(s); the column is {'present' if s['present_in_v5'] else 'absent'} in v5 "
        f"(whose README describes it); provenance unverified"
    )
    ev = {"observed": {k: s[k] for k in README_RT}, "claimed": README_RT, "percentiles": pct,
          "claimed_percentiles": README_RT_PCT, "percentile_match": pct_ok, "summary_match": summary_ok,
          "missing": s["missing"], "present_in_v5": s["present_in_v5"]}  # fmt: skip
    return _v(summary_ok and not bad), obs, ev


def _j_missing(c: dict) -> tuple[str, str, dict]:
    m = c["missing"]
    ok = m["v7_total"] == 0 and m["v5_january_total"] == 0 and not m["v5_extras_by_column"]
    v7cols = ", ".join(f"{k} {v}" for k, v in m["v7_by_column"].items()) or "none"
    v5x = ", ".join(f"{k} {v}" for k, v in m["v5_extras_by_column"].items()) or "none"
    obs = (f"v7 has {m['v7_total']} missing value(s) ({v7cols}); v5 January rows {m['v5_january_total']}; "
           f"v5 extra rows: {v5x}")  # fmt: skip
    return _v(ok), obs, dict(m)


def _j_ip(c: dict) -> tuple[str, str, dict]:
    ip = c["ip"]["v7"]
    cats = ip["categories"]
    ok = ip["valid_ipv4"] > 0 and ip["last_octet_zero"] == ip["valid_ipv4"]
    obs = (
        f"{ip['valid_ipv4']:,} valid IPv4 addresses, {ip['n_unique']:,} distinct; {ip['last_octet_zero']} end in .0 "
        f"and {ip['masked_pattern']} contain a mask character, so none is anonymised as described; "
        f"{ip['cannot_be_internet_source']:,} cannot be Internet source addresses (multicast {cats['multicast']:,}, "
        f"reserved {cats['reserved']:,}, loopback {cats['loopback']:,}, 0/8 {cats['this_network']:,}); addresses are "
        f"counted, never written out"
    )
    ev = {k: ip[k] for k in ("valid_ipv4", "n_unique", "last_octet_zero", "masked_pattern", "cannot_be_internet_source",
                             "categories", "distinct_first_octets")}  # fmt: skip
    return _v(ok), obs, ev


def _j_provenance(c: dict) -> tuple[str, str, dict]:
    hz, hu = c["hourly"]["zenodo"], c["hourly"]["ulb"]
    ip, d = c["ip"], c["daily"]
    x_ips = c["v5_extras"].get("distinct_ips")
    obs = (
        f"not verifiable from the data. Observed: hourly volume is flat (chi^2 {_p(hz['volume_p'])}, peak/trough "
        f"{hz['peak_to_trough']:.2f}) vs ULB's day/night cycle ({_p(hu['volume_p'])}, {hu['peak_to_trough']:.1f}x); "
        f"no hourly fraud-rate effect ({_p(hz['fraud_rate_p'])}; ULB {_p(hu['fraud_rate_p'])}); daily counts "
        f"are Poisson-like (dispersion {d['dispersion_index']:.2f}); all {ip['v7']['n_unique']:,} source IPs are "
        f"distinct, while v5's {c['v5_extras']['n']} April-May demo rows come from {x_ips} IPs. These properties "
        f"are atypical of human-submitted traffic; we don't claim to know how the data was produced"
    )
    ev = {"zenodo_hourly_volume_p": hz["volume_p"], "zenodo_hourly_fraud_rate_p": hz["fraud_rate_p"],
          "ulb_hourly_volume_p": hu["volume_p"], "ulb_hourly_fraud_rate_p": hu["fraud_rate_p"],
          "zenodo_peak_to_trough": hz["peak_to_trough"], "ulb_peak_to_trough": hu["peak_to_trough"],
          "daily_dispersion_index": d["dispersion_index"], "distinct_ips": ip["v7"]["n_unique"],
          "v5_extras_distinct_ips": x_ips}  # fmt: skip
    return "UNVERIFIABLE", obs, ev


CLAIMS: tuple[ClaimSpec, ...] = (
    ClaimSpec("C01", "Dataset overview",
              "56,962 records logged over 31 days (1-31 Jan 2026), 39 columns, 98 frauds / 56,864 legit (0.172%), ~1,837 per day",
              ("Total records : 56,962 rows", "Total columns : 39", "Fraud cases : 98 (is_fraud = 1)",
               "Legitimate records: 56,864 (is_fraud = 0)", "Fraud rate : 0.172%",
               "from 01 January 2026 to 31 January 2026", "Average per day: ~1,837"),
              ("v7",), _j_overview),
    ClaimSpec("C02", "v5 Dataset overview; Column descriptions",
              "The v5 deposit is the same 56,962-row January table with 38 columns (as listed, incl. response_time_ms)",
              ("Total records : 56,962 rows", "Total columns : 38", "COLUMN DESCRIPTIONS (38 COLUMNS)",
               "GROUP B — Model Outputs and Metadata (8 columns)", "response_time_ms Integer 42 – 893 ms"),
              ("v5",), _j_v5_deposit),
    ClaimSpec("C03", "Column descriptions; Duplicate check report",
              "transaction_id is a unique 8-character hexadecimal identifier",
              ("Unique 8-character hexadecimal identifier", "Duplicate transaction_id values: ZERO (0)",
               "Every row has a unique 8-character hexadecimal transaction identifier."),
              ("v7",), _j_transaction_id),
    ClaimSpec("C04", "Column descriptions",
              "time_value ranges 0-172,792: seconds elapsed from the first transaction (ULB convention)",
              ("0 – 172,792", "Seconds elapsed from the first transaction in the dataset",
               "Consistent with the ULB benchmark convention"),
              ("v5", "v7"), _j_time_value),
    ClaimSpec("C05", "Column descriptions; Descriptive statistics",
              "amount ranges 0.01-25,691.16 USD, median 49.88, mean 134.27, SD 312.84",
              ("0.01 – 25,691.16", "Median: $49.88, Mean: $134.27", "amount 56,962 0.01 25,691.16 134.27 312.84 49.88"),
              ("v7",), _j_amount),
    ClaimSpec("C06", "Column descriptions; Usage note 5 (Feature origin)",
              "V1-V28 are PCA-transformed features with the same PCA structure as the ULB benchmark",
              ("28 PCA-transformed features sharing the same schema as the ULB/Kaggle",
               "V1-V28 share the same PCA-transformed structure as the ULB Credit Card Fraud Detection benchmark"),
              ("v7",), _j_pca),
    ClaimSpec("C07", "Usage note 5 (Feature origin)",
              "No records were copied or replayed from the ULB dataset; only the schema is compatible",
              ("No records were copied or replayed from the ULB dataset; only the feature schema is compatible",),
              ("v7",), _j_not_ulb),
    ClaimSpec("C08", "Column descriptions (is_fraud: VERIFICATION BIAS)",
              "Only BLOCK-flagged transactions were manually reviewed; ALLOWs were automatically labelled is_fraud = 0",
              ("Only BLOCK-flagged transactions (fraud_probability > 0.43) were manually reviewed",
               "ALLOW transactions were automatically assigned is_fraud = 0 without individual review"),
              ("v7",), _j_verification),
    ClaimSpec("C09", "Usage note 4 (False negative risk)",
              "12 confirmed false negatives (is_fraud = 1 despite ALLOW), fraud_probability 0.30-0.42",
              ("12 confirmed false negatives are included (is_fraud = 1 despite ALLOW recommendation, "
               "fraud_probability in range 0.30-0.42)",),
              ("v7",), _j_false_negatives),
    ClaimSpec("C10", "Column descriptions (recommendation); Decision threshold logic",
              "recommendation is BLOCK iff fraud_probability > 0.43 (else ALLOW); HIGH risk is always BLOCK",
              ("BLOCK if prob > 0.43", "ALLOW if prob <= 0.43", "HIGH always = BLOCK."),
              ("v7",), _j_block_rule),
    ClaimSpec("C11", "Column descriptions (risk_level); Decision threshold logic",
              "risk_level bands: LOW p < 0.30, MEDIUM 0.30-0.43, HIGH p > 0.43",
              ("LOW = prob < 0.30", "MEDIUM = 0.30 to 0.43", "HIGH = prob > 0.43"),
              ("v7",), _j_risk_bands),
    ClaimSpec("C12", "Column descriptions; Decision threshold logic",
              "MEDIUM risk is always ALLOW; no MEDIUM-risk transaction is BLOCKed",
              ("MEDIUM always = ALLOW.", "MEDIUM-risk transactions always receive ALLOW.",
               "There are no cases where a MEDIUM-risk transaction is BLOCKed."),
              ("v7",), _j_medium),
    ClaimSpec("C13", "Column descriptions; Descriptive statistics",
              "fraud_probability ranges 0.000-1.000 with mean 0.043, SD 0.142, median 0.008",
              ("fraud_probability Float 0.000 – 1.000", "fraud_probability 56,962 0.000 1.000 0.043 0.142 0.008"),
              ("v7",), _j_prob_stats),
    ClaimSpec("C14", "Column descriptions; System architecture summary",
              "fraud_probability is the raw sigmoid output of the CNN-LSTM applied to the 30 posted inputs",
              ("Raw sigmoid output from the CNN-LSTM model", "Input : JSON with 30 features (time_value, V1-V28, amount)"),
              ("v7",), _j_sigmoid),
    ClaimSpec("C15", "Column descriptions; Descriptive statistics",
              "confidence = |fraud_probability - 0.43| / 0.57 x 100, range 0-100, mean 11.8, SD 19.4, median 4.3",
              ("confidence Float 0.00 – 100.00", "|fraud_probability - 0.43| divided by 0.57 x 100",
               "confidence 56,962 0.00 100.00 11.8 19.4 4.3"),
              ("v7",), _j_confidence),
    ClaimSpec("C16", "Column descriptions; Descriptive statistics (response time percentiles)",
              "response_time_ms: integer 42-893 ms, mean 372, median 371, SD 47; p5 ~48, p25 ~350, p75 ~395, p95 ~450, p99 ~650",
              ("response_time_ms Integer 42 – 893 ms", "Mean: 372 ms Median: 371 ms Std Dev: 47 ms",
               "5th : ~48 ms 25th: ~350 ms 50th: 371 ms 75th : ~395 ms 95th: ~450 ms 99th: ~650 ms Max: 893 ms"),
              ("v7",), _j_response_time),
    ClaimSpec("C17", "Missing value report",
              "No column contains any missing value",
              ("Missing values: ZERO (0)", "No column contains any null, NaN, or empty values."),
              ("v5", "v7"), _j_missing),
    ClaimSpec("C18", "Column descriptions (ip_address); Ethics and privacy",
              "IP addresses are anonymised: last octet replaced by 0",
              ("IPv4 (anonymised)", "Source IP address with last octet replaced by 0",
               "IP addresses are partially anonymised (last octet replaced with 0)."),
              ("v7",), _j_ip),
    ClaimSpec("C19", "Dataset overview (Nature of deployment)",
              "Rows are live-logged API submissions by members of the public and the authors to a demo interface",
              ("automatically logged by a live cloud-deployed fraud detection system",
               "The transactions represent API submissions by members of the public and by the authors during testing."),
              ("v5", "v7"), _j_provenance),
)  # fmt: skip


def evaluate_claims(checks: dict, readmes: Mapping[str, str]) -> list[dict]:
    """Judge every claim from the checks; ``source`` = README versions containing all of its quotes."""
    rows = []
    for spec in CLAIMS:
        found = quotes_found(readmes, spec.quotes)
        verdict, observed, evidence = spec.judge(checks)
        if verdict not in VERDICTS:  # pragma: no cover - guards the judges
            raise ValueError(f"{spec.id}: bad verdict {verdict!r}")
        rows.append({
            "id": spec.id,
            "section": spec.section,
            "claim": f"{spec.claim} ({spec.section})",
            "quotes": list(spec.quotes),
            "quotes_found": found,
            "source": [v for v in ("v5", "v7") if found.get(v)],
            "data": list(spec.data),
            "observed": observed,
            "verdict": verdict,
            "evidence": evidence,
        })  # fmt: skip
    return rows


# ============================================================================================ report
def compute_report(inputs: AuditInputs, *, nn_sample: int = DEFAULT_NN_SAMPLE, seed: int = SEED) -> dict:
    """Checks + claims + summary (JSON-ready). Pure: no file is read or written."""
    t0 = time.perf_counter()
    checks = compute_checks(inputs, nn_sample=nn_sample, seed=seed)
    claims = evaluate_claims(checks, inputs.readmes)
    counts = {v: sum(r["verdict"] == v for r in claims) for v in VERDICTS}
    return {
        "schema_version": SCHEMA_VERSION,
        "wording": WORDING,
        "summary": {
            "n_claims": len(claims),
            "verdicts": counts,
            "inconsistent": [r["id"] for r in claims if r["verdict"] == "INCONSISTENT"],
            "consistent": [r["id"] for r in claims if r["verdict"] == "CONSISTENT"],
            "unverifiable": [r["id"] for r in claims if r["verdict"] == "UNVERIFIABLE"],
            "quotes_missing": [r["id"] for r in claims if not r["source"]],
        },
        "claims": claims,
        "checks": checks,
        "meta": {"params": {"nn_sample": nn_sample, "seed": seed, "round_decimals": ROUND_DECIMALS},
                 "compute_s": round(time.perf_counter() - t0, 2)},  # fmt: skip
    }


def run_audit(
    cfg: Config,
    *,
    out: str | Path | None = None,
    figures_dir: str | Path | None = None,
    figures: bool = True,
    nn_sample: int = DEFAULT_NN_SAMPLE,
    seed: int = SEED,
) -> dict:
    """Load the raw files, compute the report, write the figures and ``audit.json``; returns the report."""
    from fraudrt import __version__
    from fraudrt.modeling.artifact import dump_json, library_versions

    t0 = time.perf_counter()
    inputs = load_inputs(cfg.paths.raw)
    report = compute_report(inputs, nn_sample=nn_sample, seed=seed)
    report["meta"].update({
        "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "fraudrt": __version__,
        "versions": library_versions(),
        "raw_md5": raw_md5s(cfg.paths.raw),
    })  # fmt: skip
    out_path = Path(out) if out is not None else Path(cfg.paths.metrics) / "audit.json"
    if figures:
        fig_dir = Path(figures_dir) if figures_dir is not None else Path(cfg.paths.figures)
        written = write_figures(report, fig_dir)
        report["figures"] = [cfg.rel(p) for p in written]
    report["meta"]["runtime_s"] = round(time.perf_counter() - t0, 2)
    dump_json(report, out_path)
    log.info("wrote %s", out_path)
    return report


def claims_table(report: Mapping[str, Any]) -> pd.DataFrame:
    """The claims as a DataFrame (id, claim, source, verdict, observed) for notebooks and the CLI."""
    rows = [{"id": r["id"], "claim": r["claim"], "source": "+".join(r["source"]) or "-",
             "verdict": r["verdict"], "observed": r["observed"]} for r in report["claims"]]  # fmt: skip
    return pd.DataFrame(rows)


def claims_markdown(report: Mapping[str, Any]) -> str:
    """The claims table as GitHub-flavoured Markdown."""
    lines = ["| id | README claim (section) | source | observed | verdict |", "|---|---|---|---|---|"]
    for r in report["claims"]:
        cells = [r["id"], r["claim"], "+".join(r["source"]) or "-", r["observed"], f"**{r['verdict']}**"]
        lines.append("| " + " | ".join(str(c).replace("|", "\\|") for c in cells) + " |")
    return "\n".join(lines)


# =========================================================================================== figures
def _new_figure(w: float, h: float, nrows: int = 1, ncols: int = 1, **kw: Any) -> tuple["Figure", Any]:
    """Pyplot-free figure on the Agg canvas (headless; does not change the global backend)."""
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    fig = Figure(figsize=(w, h), layout="constrained")
    FigureCanvasAgg(fig)
    axes = fig.subplots(nrows, ncols, squeeze=False, **kw)
    for ax in axes.ravel():
        _style(ax)
    return fig, axes


def _style(ax: Any) -> None:
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS)
        ax.spines[side].set_linewidth(1.0)
    ax.tick_params(colors=INK_2, labelsize=8, length=3, color=AXIS)
    ax.grid(True, color=GRID, linewidth=0.8, linestyle="-")
    ax.set_axisbelow(True)
    ax.title.set_color(INK)
    ax.xaxis.label.set_color(INK_2)
    ax.yaxis.label.set_color(INK_2)


def _legend(ax: Any, **kw: Any) -> None:
    leg = ax.legend(frameon=False, fontsize=8, labelcolor=INK_2, **kw)
    if leg is not None:
        leg.set_zorder(5)


def _header(fig: "Figure", title: str, subtitle: str) -> None:
    """Title (figure) + subtitle (first panel), both left-aligned; constrained layout reserves the space."""
    fig.suptitle(title, x=0.01, ha="left", fontsize=11, color=INK, fontweight="bold")
    fig.axes[0].set_title(subtitle, loc="left", fontsize=8.5, color=INK_2, pad=8)


def _p(p: float | None) -> str:
    """p-value for labels: 'p < 0.0001' for tiny values, else two decimals."""
    if p is None or not np.isfinite(p):
        return "p = n/a"
    return "p < 0.0001" if p < 1e-4 else f"p = {p:.2f}"


def plot_moment_profile(report: Mapping[str, Any]) -> "Figure":
    """SD, skewness and excess kurtosis of v1..v28: Zenodo (flat) vs ULB (PCA-ordered)."""
    m = report["checks"]["moments"]
    idx = np.arange(1, len(m["columns"]) + 1)
    fig, axes = _new_figure(8.0, 7.2, 3, 1, sharex=True)
    panels = (("std", "Standard deviation", "linear"), ("skew", "Skewness", "linear"),
              ("kurtosis", "Excess kurtosis (symlog)", "symlog"))  # fmt: skip
    for ax, (key, label, scale) in zip(axes[:, 0], panels):
        ax.plot(idx, m["ulb"][key], color=C_ULB, lw=2, marker="o", ms=4, label="ULB (real PCA components)")
        ax.plot(idx, m["zenodo"][key], color=C_ZENODO, lw=2, marker="o", ms=4, label="Zenodo v7")
        if scale == "symlog":
            ax.set_yscale("symlog", linthresh=1.0)
        if key == "skew":
            ax.axhline(0, color=INK_2, lw=1.0, ls=(0, (6, 4)))
        ax.set_ylabel(label, fontsize=8.5)
    axes[0, 0].annotate(f"Zenodo {min(m['zenodo']['std']):.2f}-{max(m['zenodo']['std']):.2f}", (28, m["zenodo"]["std"][-1]),
                        xytext=(-4, 10), textcoords="offset points", ha="right", fontsize=8, color=INK)  # fmt: skip
    axes[0, 0].annotate(f"ULB V1 {m['ulb']['std'][0]:.2f}", (1, m["ulb"]["std"][0]), xytext=(6, 0),
                        textcoords="offset points", va="center", fontsize=8, color=INK)  # fmt: skip
    axes[0, 0].annotate(f"V28 {m['ulb']['std'][-1]:.2f}", (28, m["ulb"]["std"][-1]), xytext=(-8, -2),
                        textcoords="offset points", ha="right", va="top", fontsize=8, color=INK)  # fmt: skip
    axes[0, 0].set_ylim(bottom=0)
    _legend(axes[0, 0], loc="upper center", ncols=2)
    axes[-1, 0].set_xticks(idx, [f"v{i}" for i in idx], fontsize=7, rotation=90)
    axes[-1, 0].set_xlabel("Component (v1..v28)", fontsize=8.5)
    _header(fig, "The 'PCA' features have a flat variance profile",
            "PCA components shrink with their index (ULB); Zenodo's 28 features all have SD ~1.2 and near-Gaussian shape")
    return fig


def plot_hourly(report: Mapping[str, Any]) -> "Figure":
    """Share of volume and fraud rate by hour of day: Zenodo vs ULB."""
    h = report["checks"]["hourly"]
    hz, hu = h["zenodo"], h["ulb"]
    hours = np.arange(24)
    fig, axes = _new_figure(8.0, 5.6, 2, 1, sharex=True)
    ax = axes[0, 0]
    ax.plot(hours, 100 * np.array(hu["share"]), color=C_ULB, lw=2, marker="o", ms=4,
            label=f"ULB (hour of Time; chi² {_p(hu['volume_p'])})")  # fmt: skip
    ax.plot(hours, 100 * np.array(hz["share"]), color=C_ZENODO, lw=2, marker="o", ms=4,
            label=f"Zenodo v7 (UTC hour; chi² {_p(hz['volume_p'])})")  # fmt: skip
    ax.axhline(100 / 24, color=INK_2, lw=1.5, ls=(0, (6, 4)))
    ax.annotate("uniform 4.17%", (0, 100 / 24), xytext=(2, -6), textcoords="offset points", ha="left", va="top",
                fontsize=7.5, color=INK_2)  # fmt: skip
    ax.set_ylabel("Share of transactions (%)", fontsize=8.5)
    _legend(ax, loc="upper left")
    ax = axes[1, 0]
    ax.plot(hours, 100 * np.array(hu["fraud_rate"]), color=C_ULB, lw=2, marker="o", ms=4,
            label=f"ULB (chi² {_p(hu['fraud_rate_p'])})")  # fmt: skip
    ax.plot(hours, 100 * np.array(hz["fraud_rate"]), color=C_ZENODO, lw=2, marker="o", ms=4,
            label=f"Zenodo v7 (chi² {_p(hz['fraud_rate_p'])})")  # fmt: skip
    ax.set_ylabel("Fraud rate (%)", fontsize=8.5)
    ax.set_xticks(hours[::2])
    ax.set_xlabel("Hour of day", fontsize=8.5)
    _legend(ax, loc="upper right")
    _header(fig, "Zenodo traffic shows no day/night cycle",
            "ULB (real card data) has a strong daily cycle in volume and fraud rate; Zenodo is flat in both")
    return fig


def _dot_plot(report: Mapping[str, Any], key_z: str, key_u: str, section: str, xlabel: str, title: str,
              subtitle: str, refs: Sequence[float]) -> "Figure":  # fmt: skip
    c = report["checks"][section]
    names = list(c["inputs"])
    z, u = np.array(c[key_z]), np.array(c[key_u])
    order = np.argsort(-np.abs(z), kind="stable")[::-1]
    y = np.arange(len(names))
    fig, axes = _new_figure(7.2, 7.6)
    ax = axes[0, 0]
    for r in refs:
        ax.axvline(r, color=INK_2, lw=1.5, ls=(0, (6, 4)), zorder=1)
    ax.hlines(y, np.minimum(z[order], u[order]), np.maximum(z[order], u[order]), color=GRID, lw=1.5, zorder=2)
    ax.scatter(u[order], y, s=36, color=C_ULB, edgecolor="white", linewidth=1.2, zorder=3, label="ULB")
    ax.scatter(z[order], y, s=36, color=C_ZENODO, edgecolor="white", linewidth=1.2, zorder=4, label="Zenodo v7")
    ax.set_yticks(y, [names[i] for i in order], fontsize=7.5)
    ax.set_xlabel(xlabel, fontsize=8.5)
    ax.grid(axis="y", visible=False)
    _legend(ax, loc="lower right")
    _header(fig, title, subtitle)
    return fig


def plot_class_shift(report: Mapping[str, Any]) -> "Figure":
    c = report["checks"]["class_shift"]
    return _dot_plot(report, "zenodo", "ulb", "class_shift", "(fraud mean - legit mean) / legit SD",
                     f"{c['zenodo_n_gt_1sd']} of 29 inputs shift by more than 1 SD between classes",
                     f"Zenodo v7 vs ULB ({c['ulb_n_gt_1sd']} of 29); dashed lines at ±1 SD", (-1.0, 1.0))  # fmt: skip


def plot_univariate_auc(report: Mapping[str, Any]) -> "Figure":
    c = report["checks"]["univariate_auc"]
    perfect = ", ".join(c["zenodo_perfect"]) or "none"
    return _dot_plot(report, "zenodo_separation", "ulb_separation", "univariate_auc",
                     "Single-input ROC-AUC, max(AUC, 1 - AUC)",
                     f"One input alone separates Zenodo's frauds perfectly ({perfect})",
                     f"Univariate separation per model input; best ULB input {c['ulb_best']['input']} "
                     f"= {c['ulb_best']['separation']:.3f}", (0.5, 1.0))  # fmt: skip


def plot_learning_curve(report: Mapping[str, Any]) -> "Figure":
    lc = report["checks"]["learning_curve"]
    fig, axes = _new_figure(7.6, 4.6)
    ax = axes[0, 0]
    for key, color, name in (("ulb", C_ULB, "ULB"), ("zenodo", C_ZENODO, "Zenodo v7")):
        cur = lc[key]["curve"]
        k = np.array([r["k"] for r in cur])
        ax.fill_between(k, [r["ap_min"] for r in cur], [r["ap_max"] for r in cur], color=color, alpha=0.12, lw=0)
        ax.plot(k, [r["ap_median"] for r in cur], color=color, lw=2, marker="o", ms=5,
                label=f"{name} (test {lc[key]['test_frauds']} frauds / {lc[key]['test_rows']:,} rows)")  # fmt: skip
        last = cur[-1]
        ax.annotate(f"{last['ap_median']:.3f}", (last["k"], last["ap_median"]), xytext=(6, 0),
                    textcoords="offset points", va="center", fontsize=8, color=INK)  # fmt: skip
    first = lc["zenodo"]["curve"][0]
    ax.annotate(f"1 fraud: min {first['ap_min']:.3f} over {first['n_fits']} fits", (1, first["ap_min"]),
                xytext=(6, -14), textcoords="offset points", fontsize=8, color=INK)  # fmt: skip
    ax.set_xscale("log")
    ax.set_ylim(0, 1.05)
    ax.set_xlabel("Training frauds (all legit train rows kept), log scale", fontsize=8.5)
    ax.set_ylabel("Test PR-AUC (median; band = min-max)", fontsize=8.5)
    _legend(ax, loc="lower right")
    _header(fig, "On Zenodo, logistic regression trained on a single fraud is already perfect",
            "Balanced LR on v1..v28 + log1p(amount), time splits; the same protocol on ULB needs ~20 frauds to be useful")
    return fig


def plot_incumbent_score(report: Mapping[str, Any]) -> "Figure":
    s = report["checks"]["incumbent_score"]
    r = report["checks"]["incumbent_r2"]
    fig, axes = _new_figure(7.6, 4.4)
    ax = axes[0, 0]
    leg = {int(k): v for k, v in s["legit_counts_cents"].items()}
    fr = {int(k): v for k, v in s["fraud_counts_cents"].items()}
    xs = np.array(sorted(leg)) / 100
    ax.bar(xs - 0.0022, [leg[k] for k in sorted(leg)], width=0.0044, color=C_ZENODO, label="is_fraud = 0", zorder=3)
    xf = np.array(sorted(fr)) / 100
    ax.bar(xf + 0.0022, [fr[k] for k in sorted(fr)], width=0.0044, color=C_ULB, label="is_fraud = 1", zorder=4)
    ax.set_yscale("log")
    ax.axvline(0.43, color=INK_2, lw=1.5, ls=(0, (6, 4)), zorder=5)
    ax.annotate("BLOCK threshold 0.43", (0.43, ax.get_ylim()[1]), xytext=(4, -10), textcoords="offset points",
                fontsize=8, color=INK_2, va="top")  # fmt: skip
    ax.set_xlabel("fraud_probability (logged by the incumbent system)", fontsize=8.5)
    ax.set_ylabel("Rows per 0.01 value (log scale)", fontsize=8.5)
    _legend(ax, loc="upper right")
    _header(fig, "The incumbent's fraud_probability is flat on 0.00-0.38 for legit rows",
            f"README median 0.008; held-out R² from the 29 inputs: {r['linear_29']:.3f} (linear), "
            f"{r['lgbm_29']['r2_test']:.3f} (LightGBM)")  # fmt: skip
    return fig


FIGURES: Mapping[str, Callable[[Mapping[str, Any]], "Figure"]] = {
    "audit_moment_profile.png": plot_moment_profile,
    "audit_hourly.png": plot_hourly,
    "audit_class_shift.png": plot_class_shift,
    "audit_univariate_auc.png": plot_univariate_auc,
    "audit_learning_curve.png": plot_learning_curve,
    "audit_incumbent_score.png": plot_incumbent_score,
}


def write_figures(report: Mapping[str, Any], fig_dir: str | Path, dpi: int = 150) -> list[Path]:
    """Render every audit figure to ``fig_dir/audit_*.png`` (parents created); returns the paths."""
    out_dir = Path(fig_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    written = []
    for name, plot in FIGURES.items():
        fig = plot(report)
        path = out_dir / name
        fig.savefig(path, dpi=dpi, facecolor="white")
        written.append(path)
    return written


__all__ = [
    "CLAIMS",
    "FIGURES",
    "VERDICTS",
    "WORDING",
    "AuditInputs",
    "ClaimSpec",
    "claims_markdown",
    "claims_table",
    "compute_checks",
    "compute_report",
    "evaluate_claims",
    "hourly_profile",
    "ip_summary",
    "learning_curve",
    "load_inputs",
    "moment_profile",
    "nearest_distances",
    "normalize_text",
    "quotes_found",
    "row_matches",
    "run_audit",
    "standardized_shift",
    "stratified_test_counts",
    "summary_stats",
    "univariate_auc",
    "write_figures",
]
