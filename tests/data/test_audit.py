"""M2 data tests (``pytest -m data``): ``fraudrt audit`` on the real raw files reproduces the audit numbers.

Runs the CLI once (into a temp dir, ~25 s) and checks the claims table and the supporting checks with
tolerances. Skips cleanly when a raw file is missing (run ``fraudrt data download``).
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from helpers import PROJECT_ROOT
from fraudrt.data.audit import FIGURES, README_FILES, VERDICTS

pytestmark = pytest.mark.data
RAW_FILES = ("zenodo_v7.csv", "zenodo_v5.csv", "ulb_creditcard.csv", *README_FILES.values())
IPV4_RE = re.compile(r"\b\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3}\b")


@pytest.fixture(scope="module")
def audit_run(project_config, tmp_path_factory) -> tuple[dict, Path, Path]:
    raw = Path(project_config.paths.raw)
    missing = [f for f in RAW_FILES if not (raw / f).is_file()]
    if missing:
        pytest.skip(f"raw files missing in {raw}: {missing}; run `fraudrt data download`")
    from fraudrt.cli import main

    tmp = tmp_path_factory.mktemp("audit")
    out, figs = tmp / "audit.json", tmp / "figures"
    rc = main(["--config", str(PROJECT_ROOT / "configs" / "default.toml"), "audit",
               "--out", str(out), "--figures-dir", str(figs)])  # fmt: skip
    assert rc == 0
    return json.loads(out.read_text()), out, figs


def _claims(report: dict) -> dict[str, dict]:
    return {c["id"]: c for c in report["claims"]}


def test_claims_table_shape_and_sources(audit_run) -> None:
    report, _, _ = audit_run
    claims = report["claims"]
    assert len(claims) == 19 and [c["id"] for c in claims] == [f"C{i:02d}" for i in range(1, 20)]
    assert all(c["verdict"] in VERDICTS for c in claims)
    assert report["summary"]["quotes_missing"] == []  # every claim is anchored in a README
    by = _claims(report)
    assert by["C01"]["source"] == ["v7"] and by["C02"]["source"] == ["v5"]
    assert all(by[i]["source"] == ["v5", "v7"] for i in ("C04", "C08", "C09", "C12", "C18"))


def test_verdicts(audit_run) -> None:
    report, _, _ = audit_run
    v = {k: c["verdict"] for k, c in _claims(report).items()}
    for cid in ("C02", "C03", "C04", "C05", "C06", "C08", "C09", "C11", "C12", "C13", "C14", "C15", "C16", "C17", "C18"):
        assert v[cid] == "INCONSISTENT", cid
    assert [k for k, x in v.items() if x == "CONSISTENT"] == ["C01", "C07", "C10"]
    assert v["C19"] == "UNVERIFIABLE"
    assert report["summary"]["verdicts"] == {"CONSISTENT": 3, "INCONSISTENT": 15, "UNVERIFIABLE": 1}


def test_v5_equals_v7_and_the_432_extras(audit_run) -> None:
    c = audit_run[0]["checks"]
    ver, x = c["versions"], c["v5_extras"]
    assert ver["same_ids"] and ver["v7_rows"] == ver["v5_january_rows"] == 56_962
    assert ver["numeric_columns_identical"] and ver["rows_equal_by_column"]["ip_address"] == 56_962
    assert ver["rows_equal_by_column"]["recommendation"] == 56_962
    assert ver["risk_level_differences"]["n"] == 23 and ver["risk_level_differences"]["v5_values"] == {"CRITICAL": 23}
    assert ver["columns_only_in_v5"] == ["id", "test_date"] and ver["columns_only_in_v7"] == ["response_time_ms"]
    assert x["n"] == 432 and x["paysim_layout"]["n"] == 423 and x["other"] == 0
    cp = x["ulb_copies"]
    assert cp["n"] == 9 and cp["ulb_rows"] == [0] and cp["id_hex8"] == 9
    assert cp["distance_to_ulb_row"]["median"] < 0.02 and cp["second_nearest_ulb_distance_min"] > 1.0


def test_distribution_and_separability(audit_run) -> None:
    c = audit_run[0]["checks"]
    s = c["moments"]["summary"]
    assert 1.15 <= s["zenodo_std_range"][0] and s["zenodo_std_range"][1] <= 1.25
    assert s["ulb_v1_std"] == pytest.approx(1.96, abs=0.01) and s["ulb_v28_std"] == pytest.approx(0.33, abs=0.01)
    assert s["spearman_index_std_ulb"] == pytest.approx(-1.0, abs=0.01) and s["spearman_index_std_zenodo"] > -0.5
    assert c["class_shift"]["zenodo_n_gt_1sd"] == 17
    au = dict(zip(c["univariate_auc"]["inputs"], c["univariate_auc"]["zenodo_separation"]))
    assert all(au[f] >= 0.9995 for f in ("v12", "v14", "v17"))
    assert set(c["univariate_auc"]["zenodo_perfect"]) >= {"v12", "v14", "v17"}
    z = c["learning_curve"]["zenodo"]
    first = z["curve"][0]
    assert first["k"] == 1 and first["n_fits"] == z["train_frauds"] == 53 and first["ap_min"] >= 0.99
    u1 = c["learning_curve"]["ulb"]["curve"][0]
    assert u1["k"] == 1 and u1["ap_median"] < 0.5  # one fraud is not enough on real data


def test_incumbent_score(audit_run) -> None:
    c = audit_run[0]["checks"]
    r = c["incumbent_r2"]
    assert -0.02 < r["linear_29"] < 0.05
    assert -0.02 < r["lgbm_29"]["r2_test"] < 0.06 and -0.02 < r["lgbm_30"]["r2_test"] < 0.06
    la = c["incumbent_score"]["legit_allow"]
    assert la["range"] == [0.0, 0.38] and la["interior_chi2_uniform_p"] > 0.05
    lab = c["labels"]
    assert lab["crosstab"] == {"ALLOW": {"0": 56_853, "1": 11}, "BLOCK": {"0": 11, "1": 87}}
    assert lab["n_block"] == lab["n_fraud"] == 98 and lab["fp"] == lab["fn"] == 11
    assert c["risk_levels"]["medium_block"] == c["risk_levels"]["n_medium"] == 25
    assert c["confidence"]["matches_0_100"] == 0


def test_time_and_ip_checks(audit_run) -> None:
    c = audit_run[0]["checks"]
    hz, hu = c["hourly"]["zenodo"], c["hourly"]["ulb"]
    assert hz["volume_p"] == pytest.approx(0.14, abs=0.01) and hz["fraud_rate_p"] == pytest.approx(0.55, abs=0.01)
    assert hu["volume_p"] < 1e-10 and hu["fraud_rate_p"] < 1e-10
    assert c["time"]["time_value_min"] > 1.7e9 and c["time"]["ulb_time_range"] == [0.0, 172_792.0]
    ip = c["ip"]["v7"]
    assert ip["n_unique"] == ip["valid_ipv4"] == 56_962 and ip["last_octet_zero"] == 0 and ip["masked_pattern"] == 0
    rt = c["response_time"]
    assert rt["mean"] == pytest.approx(372, abs=1) and rt["percentiles"]["95"] == pytest.approx(449, abs=2)
    assert rt["missing"] == 1 and not rt["present_in_v5"]


def test_ulb_split_counts_but_not_ulb_rows(audit_run) -> None:
    c = audit_run[0]["checks"]
    sp = c["ulb_split"]
    assert (sp["test_rows"], sp["test_frauds"]) == (56_962, 98) and sp["matches_zenodo"]
    nu = c["not_ulb_rows"]
    assert nu["exact_match"]["zenodo_rows_matching_a_ulb_row"] == 0
    assert nu["nearest_neighbour"]["zenodo_to_ulb"]["min"] > 1.0
    assert nu["nearest_neighbour"]["ulb_to_other_ulb_rows"]["median"] < 1.0


def test_outputs_leak_no_ip_and_figures_exist(audit_run) -> None:
    report, out, figs = audit_run
    assert not IPV4_RE.search(out.read_text())
    assert sorted(p.name for p in figs.glob("audit_*.png")) == sorted(FIGURES)
    assert len(report["figures"]) == len(FIGURES)
    assert report["meta"]["raw_md5"]["zenodo_v7.csv"] == "bcb32d96a6c3eaf38c7115f5de1bf34f"


def test_committed_audit_json_matches_a_fresh_run(audit_run) -> None:
    committed = PROJECT_ROOT / "reports" / "metrics" / "audit.json"
    if not committed.is_file():
        pytest.skip("reports/metrics/audit.json not written yet (run `fraudrt audit`)")
    old = json.loads(committed.read_text())
    fresh = audit_run[0]
    assert [(c["id"], c["verdict"], c["observed"]) for c in old["claims"]] == [
        (c["id"], c["verdict"], c["observed"]) for c in fresh["claims"]
    ]
