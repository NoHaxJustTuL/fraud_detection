"""Fast, synthetic tests for fraudrt.data.audit (no data files, no network)."""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from fraudrt.data import audit
from fraudrt.modeling.artifact import clean_json

JAN1 = 1_767_225_600  # 2026-01-01T00:00:00Z
IPV4_RE = re.compile(r"\b\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3}\b")
V = [f"v{i}" for i in range(1, 29)]


# ------------------------------------------------------------------------------------- text / quotes
def test_quotes_are_matched_across_line_breaks_and_padding() -> None:
    readmes = {
        "v7": "time_value        Float        0 – 172,792          Seconds elapsed from the\n"
        "                                                      first transaction in the\n",
        "v5": "nothing relevant here",
    }
    found = audit.quotes_found(readmes, ["0 – 172,792", "Seconds elapsed from the first transaction"])
    assert found == {"v7": True, "v5": False}
    assert audit.quotes_found(readmes, []) == {"v7": False, "v5": False}
    assert audit.normalize_text(" a \n\t b  ") == "a b"


def test_summary_stats_is_nan_aware() -> None:
    s = audit.summary_stats([1.0, 2.0, np.nan, 3.0])
    assert s["n"] == 3 and s["missing"] == 1
    assert s["mean"] == pytest.approx(2.0) and s["median"] == 2.0 and s["std"] == pytest.approx(1.0)
    assert set(s["percentiles"]) == {"1", "5", "25", "50", "75", "95", "99"}


# ------------------------------------------------------------------------------- distributions
def test_moment_profile_matches_pandas_definitions() -> None:
    rng = np.random.default_rng(1)
    X = np.column_stack([rng.normal(0, 2, 500), rng.exponential(1, 500)])
    prof = audit.moment_profile(X)
    df = pd.DataFrame(X)
    np.testing.assert_allclose(prof["std"], df.std().to_numpy())
    np.testing.assert_allclose(prof["skew"], df.skew().to_numpy())
    np.testing.assert_allclose(prof["kurtosis"], df.kurt().to_numpy())


def test_shift_auc_and_separation() -> None:
    rng = np.random.default_rng(2)
    y = np.r_[np.zeros(400), np.ones(20)].astype(int)
    sep = np.r_[rng.normal(0, 1, 400), rng.normal(-10, 0.1, 20)]  # frauds far below
    noise = rng.normal(0, 1, 420)
    X = np.column_stack([sep, noise])
    shift = audit.standardized_shift(X, y)
    assert shift[0] < -8 and abs(shift[1]) < 1
    auc = audit.univariate_auc(X, y)
    assert auc[0] == pytest.approx(0.0)  # fraud values lower -> AUC 0, separation 1
    np.testing.assert_allclose(audit.separation(auc)[0], 1.0)
    assert 0.3 < audit.separation(auc)[1] < 0.8


def test_hourly_profile_flat_vs_daily_cycle() -> None:
    rng = np.random.default_rng(3)
    flat = rng.uniform(0, 30 * 86_400, 24_000)
    y = rng.random(flat.size) < 0.01
    hp = audit.hourly_profile(flat, y)
    assert len(hp["counts"]) == 24 and sum(hp["counts"]) == flat.size
    assert hp["volume_p"] > 1e-3 and hp["fraud_rate_p"] > 1e-3
    day_only = rng.uniform(8 * 3600, 20 * 3600, 24_000) + 86_400 * rng.integers(0, 30, 24_000)
    night = np.mod(day_only, 86_400) < 10 * 3600
    hc = audit.hourly_profile(np.r_[day_only, rng.uniform(0, 4 * 3600, 500)], np.r_[night, np.ones(500, bool)])
    assert hc["volume_p"] < 1e-10 and hc["fraud_rate_p"] < 1e-10
    assert hc["peak_to_trough"] is None or hc["peak_to_trough"] > 2


# ------------------------------------------------------------------------------------------- IPs
def test_ip_summary_categorises_and_never_returns_addresses() -> None:
    ips = ["8.8.8.8", "8.8.8.8", "10.1.2.3", "127.0.0.5", "224.1.1.1", "240.0.0.1", "169.254.1.1",
           "100.64.0.1", "192.168.1.0", "0.1.2.3", "203.0.113.7", "10.0.0.x", "", None, "::1"]  # fmt: skip
    s = audit.ip_summary(ips)
    assert s["n"] == 15 and s["missing"] == 2 and s["invalid"] == 1 and s["valid_ipv6"] == 1
    assert s["valid_ipv4"] == 11 and s["n_unique"] == 12 and s["n_repeated_rows"] == 1
    assert s["masked_pattern"] == 1 and s["last_octet_zero"] == 1
    c = s["categories"]
    assert (c["global"], c["private_rfc1918"], c["loopback"], c["multicast"], c["reserved"]) == (2, 2, 1, 1, 1)
    assert (c["link_local"], c["shared_cgnat"], c["this_network"], c["other_special"]) == (1, 1, 1, 1)
    assert s["cannot_be_internet_source"] == 4
    assert not IPV4_RE.search(json.dumps(s))


# ------------------------------------------------------------------------------- row matching
def test_row_matches_rounding_and_negative_zero() -> None:
    rng = np.random.default_rng(4)
    R = rng.normal(0, 1, (200, 5))
    R[0, 0] = -0.001  # rounds to -0.0
    Q = np.vstack([np.round(R[:3], 2), np.round(R[:1], 2) * 0 + 9.0])
    Q[0, 0] = 0.0
    assert audit.row_matches(Q, R, 2).tolist() == [True, True, True, False]
    assert not audit.row_matches(R[:3] + 0.1, R, 2).any()


def test_nearest_distances_match_brute_force() -> None:
    rng = np.random.default_rng(5)
    R = rng.normal(0, 1, (300, 4))
    Q = rng.normal(0, 1, (20, 4))
    d, idx = audit.nearest_distances(Q, R)
    brute = np.sqrt(((Q[:, None, :] - R[None, :, :]) ** 2).sum(-1))
    np.testing.assert_allclose(d[:, 0], brute.min(1))
    assert (idx[:, 0] == brute.argmin(1)).all()
    d_self, idx_self = audit.nearest_distances(R[:10], R, exclude_self=True)
    assert (d_self[:, 0] > 0).all() and (idx_self[:, 0] != np.arange(10)).all()
    ds = audit.distance_summary(d[:, 0])
    assert ds["n"] == 20 and ds["min"] == pytest.approx(d.min())


def test_stratified_split_of_ulb_sized_labels_gives_zenodo_counts() -> None:
    y = np.zeros(284_807, dtype=int)
    y[:492] = 1
    assert audit.stratified_test_counts(y, 0.2, seed=0) == (56_962, 98)
    assert audit.stratified_test_counts(y, 0.2, seed=7) == (56_962, 98)  # sizes do not depend on the seed


# --------------------------------------------------------------------------------- modelling helpers
def test_learning_curve_on_separable_data() -> None:
    rng = np.random.default_rng(6)

    def make(n_legit: int, n_fraud: int) -> tuple[np.ndarray, np.ndarray]:
        X = np.vstack([rng.normal(0, 1, (n_legit, 3)), rng.normal(0, 1, (n_fraud, 3)) + [8, 0, 0]])
        return X, np.r_[np.zeros(n_legit), np.ones(n_fraud)].astype(int)

    Xtr, ytr = make(600, 6)
    Xte, yte = make(300, 5)
    curve = audit.learning_curve(Xtr, ytr, Xte, yte, (1, 3, 50), draws=2, seed=0)
    assert [r["k"] for r in curve] == [1, 3, 6]
    assert curve[0]["n_fits"] == 6 and curve[1]["n_fits"] == 2 and curve[2]["n_fits"] == 1
    assert all(r["ap_min"] == pytest.approx(1.0) for r in curve)
    assert audit.learning_curve(Xtr, np.zeros_like(ytr), Xte, yte, (1,)) == []


def test_r2_helpers_and_confidence_formula() -> None:
    rng = np.random.default_rng(7)
    X = rng.normal(0, 1, (3000, 3))
    y_lin = 2 * X[:, 0] - X[:, 1] + rng.normal(0, 0.01, 3000)
    y_noise = rng.normal(0, 1, 3000)
    assert audit.linear_r2(X[:2000], y_lin[:2000], X[2000:], y_lin[2000:]) > 0.99
    assert audit.linear_r2(X[:2000], y_noise[:2000], X[2000:], y_noise[2000:]) < 0.02
    r = audit.lgbm_r2(X[:1500], y_lin[:1500], X[1500:2000], y_lin[1500:2000], X[2000:], y_lin[2000:])
    assert r["r2_test"] > 0.8 and r["best_iteration"] >= 1
    p = np.array([0.0, 0.43, 1.0, 0.2])
    conf = np.array([0.43 / 0.57 * 100, 0.0, 100.0, 5.0])
    m = audit.confidence_formula_matches(p, conf)
    assert m["matches_0_100"] == 3 and m["n_compared"] == 4


# ---------------------------------------------------------------------- end to end (synthetic)
def _ts_v7(t: np.ndarray) -> list[str]:
    d = pd.to_datetime(t, unit="s", utc=True)
    return [f"{x.month}/{x.day}/{x.year} {x.hour}:{x.minute:02d}" for x in d]


def make_synthetic_inputs(n: int = 3000, seed: int = 0) -> audit.AuditInputs:
    """A miniature Zenodo deposit (v7 + v5 with 5 extras) and a ULB-like frame with the raw layouts."""
    rng = np.random.default_rng(seed)
    y = rng.random(n) < 0.03
    t = np.sort(np.round(JAN1 + rng.uniform(0, 31 * 86_400, n)))[::-1]  # newest first, like the file
    Vz = rng.normal(0, 1.2, (n, 28))
    Vz[y, 13] -= 6.0
    amount = np.round(np.exp(rng.normal(3, 1.2, n)), 2)
    p = np.round(np.where(y, rng.uniform(0.44, 0.97, n), rng.uniform(0, 0.38, n)), 2)
    p[np.flatnonzero(y)[:3]] = 0.2  # three false negatives
    rec = np.where(p > 0.43, "BLOCK", "ALLOW")
    risk = np.where(p >= 0.6, "HIGH", np.where(p > 0.43, "MEDIUM", "LOW"))
    letters = np.array(list("ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"))
    ids = ["TXN" + "".join(rng.choice(letters, 12)) for _ in range(n)]
    ips = [".".join(map(str, o)) for o in rng.integers(1, 255, (n, 4))]
    rt = np.round(rng.normal(372, 47, n))
    rt[5] = np.nan
    v7 = pd.DataFrame({"transaction_id": pd.Series(ids, dtype="str"), "amount": amount, "time_value": t.astype(np.int64)})
    for i, c in enumerate(V):
        v7[c] = np.round(Vz[:, i], 6)
    v7["is_fraud"] = y.astype(int)
    v7["fraud_probability"] = p
    v7["risk_level"] = pd.Series(risk, dtype="str")
    v7["confidence"] = np.round(rng.uniform(0.6, 0.99, n), 2)
    v7["recommendation"] = pd.Series(rec, dtype="str")
    v7["response_time_ms"] = rt
    v7["timestamp"] = pd.Series(_ts_v7(t), dtype="str")
    v7["ip_address"] = pd.Series(ips, dtype="str")

    m = 4000
    yu = np.zeros(m, dtype=int)
    yu[rng.choice(m, 80, replace=False)] = 1
    ulb = pd.DataFrame({"Time": np.sort(rng.uniform(0, 172_792, m)).round()})
    scales = np.linspace(2.0, 0.3, 28)
    Vu = rng.standard_t(4, (m, 28)) * scales
    Vu[yu == 1, 13] -= 5
    for i in range(28):
        ulb[f"V{i + 1}"] = Vu[:, i]
    ulb["Amount"] = np.round(np.exp(rng.normal(3, 1.4, m)), 2)
    ulb["Class"] = yu

    jan = v7.drop(columns=["response_time_ms"]).copy()
    jan["timestamp"] = pd.Series(pd.to_datetime(t, unit="s", utc=True).strftime("%Y-%m-%d %H:%M:%S"), dtype="str")
    jan["test_date"] = jan["timestamp"].str[:10]
    ext_rows = []
    for k in range(3):  # PaySim-style rows
        r = {"transaction_id": f"txn_{k}", "amount": 100.0 + k, "time_value": k + 1, "v1": 1.0, "v2": 100.0 + k,
             "v3": 500.0, "v4": 400.0 - k, "v5": 0.0, "v6": 0.0, "is_fraud": 0}  # fmt: skip
        ext_rows.append(r)
    for k in range(2):  # rounded copies of ULB row 0
        r = {"transaction_id": f"{k:08x}", "amount": 149.99, "time_value": 0, "is_fraud": 1}
        r.update({c: float(np.round(Vu[0, i], 2)) for i, c in enumerate(V)})
        ext_rows.append(r)
    ext = pd.DataFrame(ext_rows).reindex(columns=jan.columns)
    ext[V] = ext[V].fillna(0.0)
    ext["fraud_probability"] = 3.5
    ext["risk_level"] = "LOW"
    ext["confidence"] = 80.0
    ext["recommendation"] = "Transaction appears normal. No action needed."
    ext["timestamp"] = "2026-04-13 07:30:52"
    ext["ip_address"] = "10.0.0.1"
    ext["test_date"] = np.nan
    v5 = pd.concat([ext, jan], ignore_index=True)
    v5.insert(0, "id", np.arange(len(v5))[::-1])
    readmes = {
        "v7": "Total records     : 56,962 rows\nMissing values: ZERO (0)\nNo column contains any null, NaN, or empty values.",
        "v5": "Missing values: ZERO (0)\nNo column contains any null,\n NaN, or empty values.",
    }
    return audit.AuditInputs(v7=v7, v5=v5, ulb=ulb, readmes=readmes)


@pytest.fixture(scope="module")
def synthetic_report() -> dict:
    return audit.compute_report(make_synthetic_inputs(), nn_sample=300, seed=0)


def test_report_has_19_well_formed_claims(synthetic_report: dict) -> None:
    claims = synthetic_report["claims"]
    assert [c["id"] for c in claims] == [f"C{i:02d}" for i in range(1, 20)]
    for c in claims:
        assert c["verdict"] in audit.VERDICTS
        assert c["observed"] and c["claim"].endswith(")") and c["quotes"]
        assert set(c["data"]) <= {"v5", "v7"} and isinstance(c["evidence"], dict)
    s = synthetic_report["summary"]
    assert s["n_claims"] == 19 and sum(s["verdicts"].values()) == 19
    by_id = {c["id"]: c for c in claims}
    assert by_id["C17"]["source"] == ["v5", "v7"]  # both synthetic READMEs hold the missing-value quotes
    assert by_id["C01"]["source"] == [] and "C01" in s["quotes_missing"]


def test_synthetic_verdicts_follow_the_data(synthetic_report: dict) -> None:
    v = {c["id"]: c["verdict"] for c in synthetic_report["claims"]}
    assert v["C04"] == "INCONSISTENT"  # epoch time_value
    assert v["C08"] == "INCONSISTENT"  # 3 ALLOW rows labelled fraud
    assert v["C10"] == "CONSISTENT"  # BLOCK iff p > 0.43 by construction
    assert v["C12"] == "INCONSISTENT"  # MEDIUM rows are BLOCK by construction
    assert v["C17"] == "INCONSISTENT"  # one NaN response time
    assert v["C18"] == "INCONSISTENT"  # random, non-anonymised IPs
    assert v["C19"] == "UNVERIFIABLE"
    chk = synthetic_report["checks"]
    assert chk["versions"]["same_ids"] and chk["versions"]["numeric_columns_identical"]
    assert chk["versions"]["timestamp"]["v7_equals_time_value_to_minute"] == 3000
    assert chk["versions"]["timestamp"]["v5_equals_time_value_to_second"] == 3000
    assert chk["v5_extras"]["paysim_layout"]["n"] == 3
    assert chk["v5_extras"]["ulb_copies"]["n"] == 2 and chk["v5_extras"]["ulb_copies"]["ulb_rows"] == [0]
    assert chk["labels"]["fn"] == 3
    assert chk["not_ulb_rows"]["exact_match"]["zenodo_rows_matching_a_ulb_row"] == 0


def test_claims_checked_on_v7_only_say_so(synthetic_report: dict) -> None:
    by_id = {c["id"]: c for c in synthetic_report["claims"]}
    assert {k for k, c in by_id.items() if "v5" in c["data"]} == {"C02", "C04", "C17", "C19"}
    c10 = by_id["C10"]  # the 5 synthetic v5 extras break the BLOCK/ALLOW rule: the verdict must not cover them
    assert c10["data"] == ["v7"] and c10["evidence"]["v5_extras_not_block_or_allow"] == 5
    assert "5 of v5's 5 extra rows carry a recommendation that is neither BLOCK nor ALLOW" in c10["observed"]


def test_report_is_json_clean_and_leaks_no_ip(synthetic_report: dict, tmp_path: Path) -> None:
    text = json.dumps(clean_json(synthetic_report), allow_nan=False)
    assert not IPV4_RE.search(text)
    md = audit.claims_markdown(synthetic_report)
    assert md.count("\n") == 20 and not IPV4_RE.search(md)
    table = audit.claims_table(synthetic_report)
    assert list(table.columns) == ["id", "claim", "source", "verdict", "observed"] and len(table) == 19
    written = audit.write_figures(json.loads(text), tmp_path / "figs")
    assert sorted(p.name for p in written) == sorted(audit.FIGURES)
    assert all(p.stat().st_size > 10_000 for p in written)


def test_cli_registers_audit_command() -> None:
    from fraudrt.cli import build_parser

    args = build_parser().parse_args(["audit", "--no-figures", "--nn-sample", "0"])
    assert args.func.__name__ == "cmd_audit" and args.no_figures and args.nn_sample == 0
