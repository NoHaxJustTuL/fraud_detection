"""Sources, loaders, splits and ``data info`` on miniature raw files (no real data, no network)."""

from __future__ import annotations

import hashlib
import json

import numpy as np
import pandas as pd
import pytest

from fraudrt.config import load_config
from fraudrt.data import loaders, sources, splits
from fraudrt.data.sources import Source, VerificationError

CSV, ARFF = "ulb_creditcard.csv", sources.ULB_ARFF_FALLBACK.name


def _source(name: str, data: bytes) -> Source:
    return Source(name, f"https://example.invalid/{name}", len(data), hashlib.md5(data).hexdigest(), "test")


def _mini_ulb(n: int = 40) -> pd.DataFrame:
    rng = np.random.default_rng(0)
    df = pd.DataFrame({"Time": np.arange(n, dtype=float)})
    for i in range(1, 29):
        df[f"V{i}"] = rng.normal(size=n)
    df["Amount"] = np.round(rng.exponential(50, n), 2)
    df["Class"] = (np.arange(n) % 10 == 0).astype(int)
    return df


def _arff(df: pd.DataFrame, marker: str = "@DATA") -> str:
    head = [f"@ATTRIBUTE {c} {'{0,1}' if c == 'Class' else 'REAL'}" for c in df.columns]
    rows = [",".join([*(repr(float(v)) for v in r[:-1]), f"'{int(r[-1])}'"]) for r in df.to_numpy()]
    return "\n".join(["@RELATION creditcard", *head, marker, *rows]) + "\n"


@pytest.fixture
def raw(tmp_path, monkeypatch):
    """(raw dir, frame): a pinned mini ULB CSV and a pinned ARFF copy; tests write the files they need."""
    df = _mini_ulb()
    csv, arff = df.to_csv(index=False).encode(), _arff(df).encode()
    monkeypatch.setitem(sources.SOURCES, CSV, _source(CSV, csv))
    monkeypatch.setattr(sources, "ULB_ARFF_FALLBACK", Source(ARFF, "", len(arff), "", "test"))
    monkeypatch.setattr(loaders, "ULB_N_ROWS", len(df))
    monkeypatch.setattr(loaders, "ULB_N_FRAUD", int(df["Class"].sum()))
    return tmp_path, df, csv, arff


# ------------------------------------------------------------------------------------ sources
def test_verify_checks_size_and_md5(tmp_path):
    f = tmp_path / "x"
    src = _source("x", b"abc")
    assert sources.verify(f, src) == (False, "missing")
    f.write_bytes(b"abcd")
    assert "size" in sources.verify(f, src)[1]
    f.write_bytes(b"abd")  # right size, wrong content
    ok, msg = sources.verify(f, src)
    assert not ok and "md5" in msg
    with pytest.raises(VerificationError, match="fraudrt data download"):
        sources.require(f, src)
    f.write_bytes(b"abc")
    assert sources.verify(f, src) == (True, "OK") and sources.require(f, src) == f


def test_download_retries_until_the_md5_matches_and_skips_verified_files(tmp_path, monkeypatch):
    bodies = [b"bad", b"abd", b"abc"]
    calls = []
    monkeypatch.setattr(sources.time, "sleep", lambda s: None)
    monkeypatch.setattr(sources, "_fetch", lambda url, dest: (calls.append(url), dest.write_bytes(bodies[len(calls) - 1])))
    src = _source("x", b"abc")
    assert sources.download(src, tmp_path / "raw").read_bytes() == b"abc" and len(calls) == 3
    sources.download(src, tmp_path / "raw")
    assert len(calls) == 3  # already present and verified
    calls.clear()
    bodies[:] = [b"bad"] * 3
    with pytest.raises(RuntimeError, match="after 3 attempts"):
        sources.download(src, tmp_path / "other")
    assert list((tmp_path / "other").iterdir()) == []  # neither a bad file nor a .part is left behind


# ----------------------------------------------------------------------------------------- ULB
@pytest.mark.parametrize("marker", ["@DATA", "@data"])
def test_arff_parser_equals_the_csv(tmp_path, raw, marker):
    _, df, _, _ = raw
    path = tmp_path / "x.arff"
    path.write_text(_arff(df, marker))
    pd.testing.assert_frame_equal(loaders.read_ulb_arff(path), df, check_dtype=False)


def test_corrupt_csv_is_never_read(raw, caplog):
    d, df, csv, arff = raw
    bad = csv.replace(b"0.0,", b"9.0,", 1)
    assert len(bad) == len(csv) and bad != csv  # same size, rows and frauds: only the md5 can tell
    (d / CSV).write_bytes(bad)
    assert not sources.verify_all(d)[CSV][0]
    with pytest.raises(VerificationError, match="md5"):
        loaders.load_raw_ulb(d)
    (d / ARFF).write_bytes(arff)  # with the fallback present, the fallback is what gets read and recorded
    ok, msg = sources.verify_all(d)[CSV]
    assert ok and "md5" in msg and "ARFF" in msg
    pd.testing.assert_frame_equal(loaders.read_ulb_raw(d), df, check_dtype=False)
    assert set(loaders.raw_md5s(d)) == {ARFF}
    (d / CSV).write_bytes(csv)  # a verified CSV wins over the fallback
    assert loaders.ulb_raw_path(d).name == CSV and set(loaders.raw_md5s(d)) == {CSV}
    (d / CSV).unlink()
    (d / ARFF).write_bytes(arff[:-5])  # a truncated fallback does not count
    assert not sources.verify_all(d)[CSV][0]
    with pytest.raises(FileNotFoundError):
        loaders.read_ulb_raw(d)


def test_ulb_canonical_frame(raw):
    d, df, csv, _ = raw
    (d / CSV).write_bytes(csv)
    out = loaders.load_raw_ulb(d)
    assert tuple(out.columns) == loaders.CANONICAL_COLS
    assert out["transaction_id"].iloc[3] == "ULB-000003" and out["event_time"].iloc[3] == 1_377_993_600 + 3
    np.testing.assert_allclose(out["v7"], df["V7"], rtol=1e-12)


# -------------------------------------------------------------------------------------- Zenodo
def _zenodo_csv(ids: list[str], times: list[float]) -> bytes:
    df = pd.DataFrame({"transaction_id": ids, "time_value": times, "amount": 1.0, "ip_address": "10.0.0.1"})
    for c in loaders.V_COLS:
        df[c] = 0.5
    df["is_fraud"] = 0
    df["fraud_probability"] = 0.1
    return df.to_csv(index=False).encode()


def test_zenodo_is_verified_and_sorted_by_time_then_id(tmp_path, monkeypatch):
    data = _zenodo_csv(["d", "c", "a", "b"], [2e9, 1.9e9, 1.9e9, 1.9e9])
    monkeypatch.setitem(sources.SOURCES, "zenodo_v7.csv", _source("zenodo_v7.csv", data))
    monkeypatch.setattr(loaders, "ZENODO_N_ROWS", 4)
    monkeypatch.setattr(loaders, "ZENODO_N_FRAUD", 0)
    path = tmp_path / "zenodo_v7.csv"
    path.write_bytes(data)
    out = loaders.load_raw_zenodo(tmp_path)
    assert out["transaction_id"].tolist() == ["a", "b", "c", "d"]  # tied times are ordered by id
    assert "ip_address" not in out and "fraud_probability" not in out and "meta_fraud_probability" in out
    path.write_bytes(data.replace(b"0.5", b"0.6", 1))
    with pytest.raises(VerificationError):
        loaders.load_raw_zenodo(tmp_path)


# -------------------------------------------------------------------------------------- splits
def test_split_intervals_are_half_open():
    t0, h = splits.ULB_EPOCH_ANCHOR, 3600
    t = [t0, t0 + 33 * h - 1, t0 + 33 * h, t0 + 40 * h - 1, t0 + 40 * h, t0 + 48 * h - 1]
    df = pd.DataFrame({"event_time": np.array(t, dtype=float), "label": [0, 1, 1, 1, 0, 0]})
    out = splits.assign_splits(df, "ulb", check=False)
    assert out["split"].tolist() == ["train", "train", "val", "val", "test", "test"]
    assert splits.split_counts(out) == {"train": (2, 1), "val": (2, 2), "test": (2, 0)}
    with pytest.raises(AssertionError, match="split counts"):
        splits.assign_splits(df, "ulb")  # the plan's exact counts are asserted by default
    with pytest.raises(ValueError, match="outside"):
        splits.assign_splits(pd.DataFrame({"event_time": [t0 + 48.0 * h], "label": [0]}), "ulb", check=False)


# ----------------------------------------------------------------------------------- data info
def test_info_detects_a_modified_processed_file(tmp_path, monkeypatch, capsys):
    from fraudrt.cli import main

    cfg = load_config(overrides={"paths.processed": str(tmp_path), "paths.raw": str(tmp_path / "raw")})
    monkeypatch.setattr("fraudrt.config.load_config", lambda *a, **k: cfg)
    manifest = {}
    for ds, want in splits.EXPECTED_COUNTS.items():
        f = tmp_path / loaders.PROCESSED_FILES[ds]
        f.write_bytes(ds.encode())
        manifest[ds] = {"file": f.name, "md5": sources.md5_file(f),
                        "splits": {k: {"rows": r, "frauds": n} for k, (r, n) in want.items()}}
    (tmp_path / "manifest.json").write_text(json.dumps(manifest))
    main(["data", "info", "--json"])
    assert all(r["md5_ok"] for r in json.loads(capsys.readouterr().out)["processed"].values())
    (tmp_path / "ulb.parquet").write_bytes(b"changed")
    main(["data", "info"])
    out = capsys.readouterr().out
    assert "BAD  ulb" in out and "OK   zenodo_v7" in out
