"""Test fixture and curl examples, written by ``fraudrt data prepare``.

* ``tests/fixtures/zenodo_v5_extras.csv``: the 432 non-January v5 rows (April-May demo-API traffic):
  inputs, id, time and label only; IPs removed; CC BY 4.0 attribution in the header comment.
* ``examples/v5_paysim_422.json``: a PaySim-layout row as-is (event_time = 1 s, |v| > 1000) -> 422.
* ``examples/v5_paysim_ood.json``: the v2 = v3 = 181 PaySim row with its time repaired into January 2026
  -> scored, but OOD (RANGE + ZERO_PADDED) -> REVIEW.
* ``examples/ulb_test_fraud.json``: a ULB test-window fraud -> BLOCK under the ULB model.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from fraudrt.config import Config
from fraudrt.data.loaders import V_COLS, load_processed, zenodo_v5_extras

FIXTURE_REL = Path("tests/fixtures/zenodo_v5_extras.csv")
ATTRIBUTION = (
    "# 432 April-May 2026 demo-API rows present in Zenodo record 20359708 (v5) but not in 21511985 (v7).\n"
    "# Source: Fatah & Rashed (2026), A Production-Collected Online Banking Fraud Detection Dataset from a\n"
    "# Live Cloud-Based Deep Learning System, Zenodo, doi:10.5281/zenodo.20359708. Licence: CC BY 4.0.\n"
    "# Modified: only id, time, inputs and label kept; IP addresses and incumbent outputs removed.\n"
)

# Repaired event_time for the v5 extras: move into January 2026 (2026-01-26T00:00:00Z + original value).
REPAIR_BASE = 1_769_385_600


def payload_from_row(row: pd.Series | dict, *, event_time: float | None = None) -> dict:
    """Build an API request body ``{transaction_id, event_time, amount, v1..v28}`` from a row."""
    get = row.get if isinstance(row, dict) else row.__getitem__
    t = event_time if event_time is not None else get("event_time")
    body = {"transaction_id": str(get("transaction_id")), "event_time": float(t), "amount": float(get("amount"))}
    for c in V_COLS:
        body[c] = float(get(c))
    return body


def load_fixture(path: str | Path) -> pd.DataFrame:
    return pd.read_csv(path, comment="#", dtype={"transaction_id": "str"})


def fixture_payloads(path: str | Path, *, repaired: bool = False) -> list[dict]:
    """The 432 fixture rows as API payloads; ``repaired`` moves event_time into January 2026."""
    df = load_fixture(path)
    out = []
    for _, r in df.iterrows():
        t = float(r["time_value"]) + (REPAIR_BASE if repaired else 0.0)
        out.append(payload_from_row(r, event_time=t))
    return out


def _pick_ulb_test_fraud(cfg: Config) -> dict | None:
    try:
        df = load_processed("ulb", cfg, split="test")
    except FileNotFoundError:
        return None
    fr = df[df["label"] == 1]
    # Deterministic choice: the test fraud with the most negative v14 (the strongest single signal).
    row = fr.sort_values(["v14", "transaction_id"], kind="stable").iloc[0]
    return payload_from_row(row)


def write_fixture_and_examples(cfg: Config) -> list[Path]:
    root = Path(cfg.root)
    written: list[Path] = []
    extras = zenodo_v5_extras(cfg.paths.raw)
    fx = root / FIXTURE_REL
    fx.parent.mkdir(parents=True, exist_ok=True)
    with open(fx, "w") as fh:
        fh.write(ATTRIBUTION)
        extras.to_csv(fh, index=False)
    written.append(fx)

    ex_dir = root / "examples"
    ex_dir.mkdir(parents=True, exist_ok=True)
    vmax = extras[list(V_COLS)].abs().max(axis=1)
    paysim = extras[extras["transaction_id"].str.startswith("txn_")]
    as_is = paysim[vmax.loc[paysim.index] > 1000].iloc[0]
    (ex_dir / "v5_paysim_422.json").write_text(
        json.dumps(payload_from_row(as_is, event_time=float(as_is["time_value"])), indent=2) + "\n"
    )
    written.append(ex_dir / "v5_paysim_422.json")
    ood = paysim[(paysim["v2"] == 181) & (paysim["v3"] == 181) & (vmax.loc[paysim.index] <= 1000)]
    if len(ood) != 1:
        raise AssertionError(f"expected exactly one in-bounds v2=v3=181 PaySim row, found {len(ood)}")
    r = ood.iloc[0]
    (ex_dir / "v5_paysim_ood.json").write_text(
        json.dumps(payload_from_row(r, event_time=REPAIR_BASE + float(r["time_value"])), indent=2) + "\n"
    )
    written.append(ex_dir / "v5_paysim_ood.json")
    fraud = _pick_ulb_test_fraud(cfg)
    if fraud is not None:
        (ex_dir / "ulb_test_fraud.json").write_text(json.dumps(fraud, indent=2) + "\n")
        written.append(ex_dir / "ulb_test_fraud.json")
    return written


def repaired_fixture_summary(path: str | Path) -> dict:
    """Counts used by tests: rows with |v| > 1000 (422 even when time is repaired), and the rest."""
    df = load_fixture(path)
    vmax = df[list(V_COLS)].abs().max(axis=1)
    return {"rows": int(len(df)), "vmax_gt_1000": int((vmax > 1000).sum()), "in_bounds": int((vmax <= 1000).sum())}


__all__ = [
    "REPAIR_BASE",
    "fixture_payloads",
    "load_fixture",
    "payload_from_row",
    "repaired_fixture_summary",
    "write_fixture_and_examples",
]
