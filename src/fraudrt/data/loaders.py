"""Loaders: raw files -> the canonical frame, ``prepare`` -> ``data/processed/*.parquet``.

Canonical frame (both datasets)::

    transaction_id (str), event_time (float64 epoch s, UTC), amount (float64), v1..v28 (float64), label (int8)

plus ``split`` after :func:`fraudrt.data.splits.assign_splits`. Zenodo-only ``meta_*`` columns (the
incumbent system's outputs) are kept for the audit and the incumbent comparison but never reach the
features (see :mod:`fraudrt.features`). Zenodo's ``ip_address`` is dropped on load.
"""

from __future__ import annotations

import io
import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd

from fraudrt.config import Config, canonical_dataset
from fraudrt.data import sources
from fraudrt.data.splits import ULB_EPOCH_ANCHOR, assign_splits, split_counts

log = logging.getLogger(__name__)

V_COLS: tuple[str, ...] = tuple(f"v{i}" for i in range(1, 29))
CANONICAL_COLS: tuple[str, ...] = ("transaction_id", "event_time", "amount", *V_COLS, "label")
ULB_CSV_COLS: tuple[str, ...] = ("Time", *(f"V{i}" for i in range(1, 29)), "Amount", "Class")
ULB_N_ROWS, ULB_N_FRAUD = 284_807, 492
ZENODO_N_ROWS, ZENODO_N_FRAUD = 56_962, 98

# Zenodo columns that are outputs of the incumbent system (or identifiers): kept as meta_* only.
ZENODO_META_COLS: tuple[str, ...] = (
    "fraud_probability",
    "risk_level",
    "confidence",
    "recommendation",
    "response_time_ms",
    "timestamp",
)

PROCESSED_FILES = {"ulb": "ulb.parquet", "zenodo_v7": "zenodo_v7.parquet"}


# --------------------------------------------------------------------------------------------- ULB
def read_ulb_arff(path: str | Path) -> pd.DataFrame:
    """Parse the OpenML ARFF fallback from ``@data`` with ``quotechar="'"`` and check its content."""
    text = Path(path).read_text()
    head, _, body = text.partition("@data")
    if not body:
        head, _, body = text.partition("@DATA")
    names = [
        line.split()[1].strip("'\"")
        for line in head.splitlines()
        if line.strip().lower().startswith("@attribute")
    ]
    df = pd.read_csv(io.StringIO(body), header=None, names=names, quotechar="'", comment="%")
    df.columns = [c if c in ULB_CSV_COLS else c.capitalize() for c in df.columns]
    if tuple(df.columns) != ULB_CSV_COLS:
        raise ValueError(f"ARFF columns {tuple(df.columns)} != CSV column order {ULB_CSV_COLS}")
    df["Class"] = df["Class"].astype(str).str.strip("'\"").astype(int)
    _check_ulb(df)
    return df


def _check_ulb(df: pd.DataFrame) -> None:
    if len(df) != ULB_N_ROWS or int(df["Class"].sum()) != ULB_N_FRAUD:
        raise ValueError(f"ULB content check failed: {len(df)} rows / {int(df['Class'].sum())} frauds")


def ulb_raw_path(raw_dir: str | Path) -> Path:
    """The ULB file to read: the CSV if its md5 verifies, else the ARFF fallback."""
    csv = Path(raw_dir) / "ulb_creditcard.csv"
    arff = Path(raw_dir) / sources.ULB_ARFF_FALLBACK.name
    ok, msg = sources.verify(csv, sources.SOURCES[csv.name])
    if ok:
        return csv
    if sources.verify(arff, sources.ULB_ARFF_FALLBACK)[0]:
        log.warning("%s: %s; reading the ARFF fallback", csv, msg)
        return arff
    if not csv.is_file():
        raise FileNotFoundError(f"ULB data not found in {raw_dir}; run `fraudrt data download`")
    raise sources.VerificationError(f"{csv}: {msg}; run `fraudrt data download`")


def read_ulb_raw(raw_dir: str | Path) -> pd.DataFrame:
    path = ulb_raw_path(raw_dir)
    if path.name == sources.ULB_ARFF_FALLBACK.name:
        return read_ulb_arff(path)
    df = pd.read_csv(path)
    if tuple(df.columns) != ULB_CSV_COLS:
        raise ValueError(f"unexpected ULB columns {tuple(df.columns)}")
    _check_ulb(df)
    return df


def load_raw_ulb(raw_dir: str | Path) -> pd.DataFrame:
    """ULB -> canonical frame. ``transaction_id = ULB-{row:06d}``; ``event_time = 1377993600 + Time``."""
    src = read_ulb_raw(raw_dir)
    out = pd.DataFrame(
        {
            "transaction_id": pd.Series([f"ULB-{i:06d}" for i in range(len(src))], dtype="str"),
            "event_time": src["Time"].to_numpy(dtype=np.float64) + float(ULB_EPOCH_ANCHOR),
            "amount": src["Amount"].to_numpy(dtype=np.float64),
        }
    )
    for i in range(1, 29):
        out[f"v{i}"] = src[f"V{i}"].to_numpy(dtype=np.float64)
    out["label"] = src["Class"].to_numpy().astype(np.int8)
    if not out["event_time"].is_monotonic_increasing:
        out = out.sort_values(["event_time", "transaction_id"], kind="stable").reset_index(drop=True)
    return out


# ------------------------------------------------------------------------------------------ Zenodo
def read_zenodo_raw(raw_dir: str | Path, version: str = "v7") -> pd.DataFrame:
    path = Path(raw_dir) / f"zenodo_{version}.csv"
    if not path.is_file():
        raise FileNotFoundError(f"{path} not found; run `fraudrt data download`")
    return pd.read_csv(sources.require(path, sources.SOURCES[path.name]))


def _zenodo_canonical(src: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(
        {
            "transaction_id": src["transaction_id"].astype("str"),
            "event_time": src["time_value"].to_numpy(dtype=np.float64),
            "amount": src["amount"].to_numpy(dtype=np.float64),
        },
        index=src.index,
    )
    for c in V_COLS:
        out[c] = src[c].to_numpy(dtype=np.float64)
    out["label"] = src["is_fraud"].to_numpy().astype(np.int8)
    for c in ZENODO_META_COLS:
        if c in src.columns:
            out[f"meta_{c}"] = src[c]
    return out


def load_raw_zenodo(raw_dir: str | Path, version: str = "v7") -> pd.DataFrame:
    """Zenodo -> canonical frame (+ ``meta_*``), stable-sorted by (event_time, transaction_id).

    The file is newest-first and has 562 tied times, hence the explicit two-key stable sort.
    ``ip_address`` is dropped. For v5, only the January rows are returned (see :func:`zenodo_v5_extras`).
    """
    src = read_zenodo_raw(raw_dir, version)
    src = src.drop(columns=[c for c in ("ip_address",) if c in src.columns])
    if version == "v5":
        src = src[src["time_value"] >= 1_000_000_000]
    out = _zenodo_canonical(src)
    out = out.sort_values(["event_time", "transaction_id"], kind="stable").reset_index(drop=True)
    if version == "v7" and (len(out) != ZENODO_N_ROWS or int(out["label"].sum()) != ZENODO_N_FRAUD):
        raise ValueError(f"Zenodo v7 content check failed: {len(out)} rows / {int(out['label'].sum())} frauds")
    return out


def zenodo_v5_extras(raw_dir: str | Path) -> pd.DataFrame:
    """The 432 v5 rows absent from v7 (April-May demo-API traffic): inputs, id, time and label only."""
    v5 = read_zenodo_raw(raw_dir, "v5")
    v7_ids = set(read_zenodo_raw(raw_dir, "v7")["transaction_id"].astype(str))
    extras = v5[~v5["transaction_id"].astype(str).isin(v7_ids)]
    cols = ["transaction_id", "time_value", "amount", *V_COLS, "is_fraud"]
    return extras[cols].reset_index(drop=True)


# ------------------------------------------------------------------------------------------ prepare
def load_canonical(dataset: str, raw_dir: str | Path) -> pd.DataFrame:
    ds = canonical_dataset(dataset)
    return load_raw_ulb(raw_dir) if ds == "ulb" else load_raw_zenodo(raw_dir, "v7")


def processed_path(cfg: Config, dataset: str) -> Path:
    return Path(cfg.paths.processed) / PROCESSED_FILES[canonical_dataset(dataset)]


def prepare(cfg: Config, datasets: tuple[str, ...] = ("ulb", "zenodo_v7")) -> dict[str, dict]:
    """Write ``data/processed/<ds>.parquet`` (canonical frame + split) and ``data/processed/manifest.json``."""
    out_dir = Path(cfg.paths.processed)
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest: dict[str, dict] = {}
    for ds in datasets:
        ds = canonical_dataset(ds)
        df = assign_splits(load_canonical(ds, cfg.paths.raw), ds)
        path = processed_path(cfg, ds)
        tmp = path.with_suffix(".parquet.part")
        df.to_parquet(tmp, index=False)
        tmp.replace(path)
        manifest[ds] = {
            "file": path.name,
            "rows": int(len(df)),
            "frauds": int(df["label"].sum()),
            "splits": {k: {"rows": v[0], "frauds": v[1]} for k, v in split_counts(df).items()},
            "md5": sources.md5_file(path),
        }
        log.info("wrote %s (%d rows)", path, len(df))
    mpath = out_dir / "manifest.json"
    existing = json.loads(mpath.read_text()) if mpath.is_file() else {}
    existing.update(manifest)
    mpath.write_text(json.dumps(existing, indent=2, sort_keys=True) + "\n")
    return manifest


def load_processed(
    dataset: str,
    cfg: Config | None = None,
    *,
    processed_dir: str | Path | None = None,
    split: str | tuple[str, ...] | None = None,
    columns: list[str] | None = None,
) -> pd.DataFrame:
    """Read the processed parquet (optionally one split or several). Raises FileNotFoundError with a hint."""
    ds = canonical_dataset(dataset)
    if processed_dir is None:
        if cfg is None:
            from fraudrt.config import load_config

            cfg = load_config()
        processed_dir = cfg.paths.processed
    path = Path(processed_dir) / PROCESSED_FILES[ds]
    if not path.is_file():
        raise FileNotFoundError(f"{path} not found; run `fraudrt data download && fraudrt data prepare`")
    df = pd.read_parquet(path, columns=columns)
    if split is not None:
        wanted = (split,) if isinstance(split, str) else tuple(split)
        df = df[df["split"].isin(wanted)].reset_index(drop=True)
    return df


def raw_md5s(raw_dir: str | Path) -> dict[str, str]:
    """md5 of the raw source files that exist (recorded in model metadata); for ULB, of the file that is read."""
    raw = Path(raw_dir)
    paths = [raw / name for name in sources.SOURCES if (raw / name).is_file()]
    if (raw / sources.ULB_ARFF_FALLBACK.name).is_file():
        paths = [p for p in paths if p.name != "ulb_creditcard.csv"] + [ulb_raw_path(raw)]
    return {p.name: sources.md5_file(p) for p in paths}
