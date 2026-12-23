"""M9 data tests (``pytest -m data``): ``reports/metrics/audit_sampling.json`` (``fraudrt report-run --audit-analysis``)
has the expected keys and lands in the planning ranges (PLAN.md "Audit sample": ULB test ~12 audits with ~0.15
expected frauds among them and ~0.2 per 1,000; Zenodo test ~29 audits, ~2.3 per 1,000, nothing to find), the
10,000-run simulation mean is within Monte Carlo tolerance of the true missed count, and a few numbers are
recomputed live from the frozen artifacts so a stale JSON cannot pass. Notebook 04 was executed headless.

Skips cleanly when data/processed, the trained models or the report files are missing.
"""

from __future__ import annotations

import json
import math
import re
from pathlib import Path

import numpy as np
import pytest
from helpers import PROJECT_ROOT, require_model, require_processed

from fraudrt.replay import audit_report as AR

pytestmark = pytest.mark.data


@pytest.fixture(scope="module")
def audit_doc(project_config) -> dict:
    path = Path(project_config.paths.metrics) / "audit_sampling.json"
    if not path.is_file():
        pytest.skip(f"{path} missing: run `fraudrt report-run --audit-analysis`")
    return json.loads(path.read_text())


@pytest.fixture(scope="module")
def ulb_test_traffic(project_config) -> AR.AllowTraffic:
    from fraudrt.data.loaders import load_processed
    from fraudrt.modeling.artifact import load_artifact

    require_processed(project_config, "ulb")
    require_model(project_config, "ulb-latest")
    art = load_artifact("ulb-latest", project_config.paths.models)
    return AR.traffic_from_frame(art, load_processed("ulb", project_config, split="test"), project_config.audit, split="test")


def test_document_keys(audit_doc, project_config):
    for key in ("kind", "method", "base_rate_grid", "datasets", "power_table", "honest_scope", "planning_check", "ok", "figures"):
        assert key in audit_doc, key
    assert audit_doc["kind"] == "audit-sampling" and audit_doc["ok"] is True
    assert set(audit_doc["datasets"]) == {"ulb", "zenodo_v7"}
    assert audit_doc["base_rate_grid"] == list(AR.BASE_RATE_GRID)
    assert all(c["ok"] for c in audit_doc["planning_check"].values()), \
        [k for k, c in audit_doc["planning_check"].items() if not c["ok"]]
    for fig in audit_doc["figures"]:
        assert project_config.resolve(fig).is_file(), fig
    for ds, r in audit_doc["datasets"].items():
        for key in ("model_id", "sampler", "workload", "planning_check", "explanation", "power_table", "simulation",
                    "recorded_runs"):
            assert key in r, (ds, key)
        assert set(r["workload"]) == {"val", "test"} and r["split"] == "test"
        assert r["model_id"] == (Path(PROJECT_ROOT) / "models" / f"{ds}-latest").resolve().name


def test_workload_in_planning_ranges(audit_doc):
    u = audit_doc["datasets"]["ulb"]["workload"]["test"]
    assert 10.5 <= u["expected_audits"] <= 13.5 and 0.12 <= u["expected_found"] <= 0.18
    assert 0.17 <= u["audits_per_1000"] <= 0.23 and u["true_missed"] == 15
    assert u["expected_audits_base"] + u["expected_audits_near_miss"] == pytest.approx(u["expected_audits"])
    assert u["true_missed_near_miss"] + u["true_missed_base"] == 15
    z = audit_doc["datasets"]["zenodo_v7"]["workload"]["test"]
    assert 27.0 <= z["expected_audits"] <= 31.0 and 2.15 <= z["audits_per_1000"] <= 2.45
    assert z["true_missed"] == 0 and z["expected_found"] == 0.0 and z["known_frauds"] == 19
    assert z["audits_per_1000"] > z["alerts_per_1000"]  # Zenodo's audit queue outgrows its alert queue


def test_power_table_shape_and_monotonicity(audit_doc):
    rows = audit_doc["power_table"]
    assert len(rows) == 2 * 2 * len(AR.BASE_RATE_GRID)
    for ds in ("ulb", "zenodo_v7"):
        wl = audit_doc["datasets"][ds]["workload"]["test"]
        conf = [r for r in rows if r["dataset"] == ds and r["configured"]]
        assert len(conf) == 1 and conf[0]["expected_audits"] == pytest.approx(wl["expected_audits"])
        for design in ("stratified", "uniform"):
            sub = sorted((r for r in rows if r["dataset"] == ds and r["design"] == design), key=lambda r: r["base_rate"])
            for key in ("expected_audits", "expected_found", "p_at_least_one"):
                v = [r[key] for r in sub]
                assert v == sorted(v), (ds, design, key)
            cp = [r["cp_upper_if_none_found"] for r in sub]
            assert cp == sorted(cp, reverse=True)
            assert all(0.0 <= r["p_at_least_one"] <= 1.0 for r in sub)
    ulb = {r["base_rate"]: r for r in rows if r["dataset"] == "ulb" and r["design"] == "stratified"}
    assert 0.12 <= ulb[0.0001]["p_at_least_one"] <= 0.18 and ulb[0.0001]["ci95_width"] > 50 * 15


def test_simulation_mean_matches_the_true_missed_count(audit_doc):
    sim = audit_doc["datasets"]["ulb"]["simulation"]
    e = sim["estimate"]
    assert sim["n_runs"] == 10_000 and sim["true_missed"] == 15
    assert e["design_sd"] == pytest.approx(346.5, abs=5) and e["se_of_mean_design"] == pytest.approx(e["design_sd"] / 100)
    assert abs(e["mean"] - 15) <= 4 * e["se_of_mean_design"] and abs(e["bias_in_se_of_mean"]) <= 4, e
    assert e["mean_ci95_monte_carlo"][0] <= 15 <= e["mean_ci95_monte_carlo"][1]
    near = next(s for s in sim["strata"] if s["stratum"] == "near_miss")
    assert near["true_missed"] == 3 and abs(near["mean_estimate"] - 3) <= 4 * near["se_of_mean_design"]
    p0 = 1 - sim["found"]["p_at_least_one_analytic"]
    assert abs(e["share_zero"] - p0) <= 4 * math.sqrt(p0 * (1 - p0) / sim["n_runs"])
    ex = sim["exact_subsample"]
    assert ex["n_runs"] >= 500 and ex["selection_agrees_with_fraud_hashes"] and ex["ht_estimate_agrees"]
    assert abs(ex["audits"]["mean"] - ex["analytic_audits_mean"]) <= 4 * ex["analytic_audits_sd"] / math.sqrt(ex["n_runs"])
    assert ex["cp_upper_95"]["coverage"] >= 0.95 and ex["cp_upper_95"]["median"] > 100 * 15  # valid but uninformative
    assert sim["normal_ci95_coverage"] < 0.5
    z = audit_doc["datasets"]["zenodo_v7"]["simulation"]
    assert z["true_missed"] == 0 and z["estimate"]["mean"] == 0.0 and z["estimate"]["share_zero"] == 1.0


def test_recorded_runs_use_the_service_selection(audit_doc, project_config):
    recs = audit_doc["datasets"]["ulb"]["recorded_runs"]
    if not recs:
        pytest.skip("no run DB was available when audit_sampling.json was written (fraudrt record-run)")
    assert all(r["same_selection"] and r["allow_rows_match_offline"] for r in recs)
    run_json = Path(project_config.paths.metrics) / "run_ulb.json"
    if run_json.is_file():
        run = json.loads(run_json.read_text())
        main = next((r for r in recs if r["run_id"] == run["run_id"]), None)
        if main is None:
            pytest.skip("run_ulb.json was re-recorded after audit_sampling.json: rerun `fraudrt report-run --audit-analysis`")
        assert main["audited_db"] == run["audit"]["n_audited"] and main["true_missed"] == run["audit"]["true_missed_frauds"]
        assert main["ht_from_labels"]["estimate"] == pytest.approx(run["audit"]["ht_estimate_missed_frauds"])


def test_live_recompute_matches_the_json(audit_doc, ulb_test_traffic):
    """Workload and the full 10,000-run HT mean recomputed from the frozen artifact (the HT part needs only the
    15 missed frauds hashed per run, so this is fast); identical because nothing is random but the hash."""
    w = AR.workload(ulb_test_traffic)
    saved = audit_doc["datasets"]["ulb"]["workload"]["test"]
    for key in ("n_allow", "n_near_miss", "true_missed", "expected_audits", "expected_found"):
        assert w[key] == pytest.approx(saved[key], rel=1e-12), key
    sim = audit_doc["datasets"]["ulb"]["simulation"]
    live = AR.simulate_runs(ulb_test_traffic, n_runs=sim["n_runs"], exact_runs=0)
    assert live["estimate"]["mean"] == pytest.approx(sim["estimate"]["mean"], rel=1e-12)
    assert live["estimate_values"] == sim["estimate_values"]


def test_notebook_04_was_executed_without_errors():
    path = PROJECT_ROOT / "notebooks" / "04_realtime_evaluation.ipynb"
    if not path.is_file():
        pytest.skip(f"{path} missing")
    nb = json.loads(path.read_text())
    assert nb["metadata"]["kernelspec"]["name"] == "fraud"
    code = [c for c in nb["cells"] if c["cell_type"] == "code"]
    assert code and all(c.get("execution_count") for c in code), "run it headless with nbconvert --execute"
    errors = [o for c in code for o in c.get("outputs", []) if o.get("output_type") == "error"]
    assert not errors, errors[0].get("ename")
    text = json.dumps([c.get("outputs", []) for c in code])
    assert not re.search(r"\b(?:\d{1,3}\.){3}\d{1,3}\b", text), "an IPv4-like string in the outputs"
    assert "ip_address" not in text and '"v14":' not in text  # no raw payloads


def test_audit_figures_exist(audit_doc, project_config):
    names = {Path(f).name for f in audit_doc["figures"]}
    assert {"realtime_audit_power.png", "realtime_audit_simulation.png"} <= names
    assert np.all([project_config.resolve(f).stat().st_size > 10_000 for f in audit_doc["figures"]])
