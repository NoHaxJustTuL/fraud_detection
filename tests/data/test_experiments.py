"""M3b data tests (``pytest -m data``): ``reports/metrics/transfer.json`` and ``ablate_{zenodo_v7,ulb}.json``
exist with the expected keys and land in the planning ranges (PLAN.md "What planning experiments established"),
with tolerances; a few numbers are recomputed live from the frozen artifacts when the report was made with them
(after `make all`; otherwise those tests skip and name the make target); notebooks 02 and 03 were executed headless without errors.

Skips cleanly when data/processed, the trained models or the report files are missing.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from helpers import PROJECT_ROOT, require_current, require_model, require_processed

from fraudrt.data.loaders import load_processed
from fraudrt.modeling import ablations as A
from fraudrt.modeling import metrics as M
from fraudrt.modeling import transfer as T
from fraudrt.modeling.artifact import load_artifact

pytestmark = pytest.mark.data


def _report(cfg, name: str) -> dict:
    path = Path(cfg.paths.metrics) / f"{name}.json"
    if not path.is_file():
        cmd = "fraudrt transfer" if name == "transfer" else f"fraudrt ablate --dataset {name.split('_', 1)[1]}"
        pytest.skip(f"{path} missing: run `{cmd}`")
    return json.loads(path.read_text())


@pytest.fixture(scope="module")
def frozen(project_config):
    """(ULB artifact, ULB frame, Zenodo artifact, Zenodo frame)."""
    for ds in ("ulb", "zenodo_v7"):
        require_processed(project_config, ds)
        require_model(project_config, f"{ds}-latest")
    cfg = project_config
    return (load_artifact("ulb-latest", cfg.paths.models), load_processed("ulb", cfg),
            load_artifact("zenodo_v7-latest", cfg.paths.models), load_processed("zenodo_v7", cfg))


@pytest.fixture(scope="module")
def transfer(project_config):
    return _report(project_config, "transfer")


@pytest.fixture(scope="module")
def ablate_z(project_config):
    return _report(project_config, "ablate_zenodo_v7")


@pytest.fixture(scope="module")
def ablate_u(project_config):
    return _report(project_config, "ablate_ulb")


# ------------------------------------------------------------------------------------- transfer
def test_transfer_json_has_the_expected_keys(transfer, project_config):
    for key in ("models", "ulb_on_zenodo", "zenodo_on_ulb", "feature_shift", "domain_classifier", "drift",
                "ood_false_positives", "planning_check", "note"):
        assert key in transfer, key
    assert set(transfer["drift"]) >= {"settings", "score_psi", "alert_rate_test", "feature_psi"}
    assert transfer["drift"]["settings"]["window"] == 1000
    assert transfer["feature_shift"]["n_features"] == 29
    for f in transfer.get("figures", []):
        assert project_config.resolve(f).is_file(), f


def test_ulb_model_ranks_zenodo_but_its_thresholds_do_not_transfer(transfer):
    uz = transfer["ulb_on_zenodo"]
    assert uz["target_splits"] == "val+test" and uz["alerts"]["n"] == 25_567
    assert uz["ranking"]["lgbm"]["pr_auc"] >= 0.999 and uz["ranking"]["lgbm"]["roc_auc"] >= 0.999
    rate = uz["alerts"]["model_only"]["alerts_per_1000"]
    assert 5.42 - 0.5 <= rate <= 5.42 + 0.5  # planning 5.42 per mille
    assert 3.0 - 0.4 <= uz["ratio_to_expected"] <= 3.0 + 0.4  # "about 3x" its val-expected rate
    assert 2.8 - 0.3 <= uz["ratio_to_own_test"] <= 2.8 + 0.3  # "2.8x its ULB test rate"


def test_zenodo_model_on_ulb_test(transfer):
    zu = transfer["zenodo_on_ulb"]
    assert zu["target_splits"] == "test" and zu["alerts"]["n"] == 59_942
    assert zu["ranking"]["lgbm"]["pr_auc"] == pytest.approx(0.72, abs=0.03)
    assert zu["ranking"]["baseline_lr"]["pr_auc"] == pytest.approx(0.76, abs=0.03)


def test_feature_shift_and_domain_classifier(transfer):
    fs = transfer["feature_shift"]
    psi = [r["psi"] for r in fs["features"]]
    assert psi == sorted(psi, reverse=True) and fs["n_psi_ge_0.25"] >= 5
    assert all(0.0 <= r["ks"] <= 1.0 for r in fs["features"])
    assert transfer["domain_classifier"]["lgbm"]["roc_auc"] == pytest.approx(0.9997, abs=0.001)


def test_drift_signal_matches_planning(transfer):
    sp = transfer["drift"]["score_psi"]
    ulb = sp["ulb_own_test"]["summary"]
    assert ulb["n"] == 59 and ulb["p50"] == pytest.approx(0.025, abs=0.01)
    assert ulb["max"] == pytest.approx(0.087, abs=0.03)
    assert sp["ulb_own_test"]["n_windows_alarm"] == 0
    assert sp["zenodo_own_test"]["summary"]["max"] <= 0.01  # planning: <= 0.007
    cross = sp["zenodo_through_ulb_test"]
    assert cross["first_window"] == pytest.approx(0.79, abs=0.06)
    early = [v for n, v in cross["prefix"].items() if 100 <= int(n) <= 500]
    assert len(early) == 5 and min(early) >= 0.6 and max(early) <= 0.9  # planning: 0.64-0.88
    assert cross["n_windows_alarm"] == cross["summary"]["n"]  # every window would raise the ALARM
    assert cross["first_alarm_n"] is not None and cross["first_alarm_n"] <= 250
    at = transfer["drift"]["alert_rate_test"]["ulb_own_test"]
    assert at["every_tx"]["alarms"] == 0 and at["non_overlapping"]["alarms"] == 0
    fp = transfer["drift"]["feature_psi"]["ulb_own_test"]["max_over_all_features"]
    assert fp["frac_windows_ge_alarm"] == 1.0  # raw-feature PSI > 0.25 in every window: informational only


def test_ood_false_positives(transfer):
    ood = transfer["ood_false_positives"]
    assert ood["ulb"]["rows"] == 117_185 and ood["ulb"]["ood"] <= 2  # planning 1 / 117,185
    assert ood["zenodo_v7"]["rows"] == 25_567 and ood["zenodo_v7"]["ood"] == 0


def test_transfer_planning_check_all_ok(transfer):
    off = {k: v for k, v in transfer["planning_check"].items() if v["ok"] is not True}
    assert not off, off


def test_transfer_numbers_recomputed_live(transfer, frozen):
    """Cross-scoring, OOD and drift numbers recomputed from the artifacts equal the JSON."""
    ulb, u_df, zen, z_df = frozen
    require_current(transfer["models"]["ulb"]["model_id"], ulb, "transfer")
    require_current(transfer["models"]["zenodo_v7"]["model_id"], zen, "transfer")
    u_own = T.score_frame(ulb, u_df[u_df["split"] == "test"])
    cross = T.cross_scoring(ulb, z_df, ("val", "test"), u_own)
    js = transfer["ulb_on_zenodo"]
    assert cross["alerts"]["model_only"]["alerts"] == js["alerts"]["model_only"]["alerts"]
    assert cross["alerts"]["with_ood"]["alerts"] == js["alerts"]["with_ood"]["alerts"]
    assert cross["ranking"]["lgbm"]["pr_auc"] == pytest.approx(js["ranking"]["lgbm"]["pr_auc"], abs=1e-12)
    stream = T.score_psi_stream(u_own.p, ulb.metadata["drift_reference"]["score"])
    np.testing.assert_allclose(stream["windows"], transfer["drift"]["score_psi"]["ulb_own_test"]["windows"],
                               rtol=0, atol=1e-12)
    assert T.ood_false_positives(ulb, u_df)["ood"] == transfer["ood_false_positives"]["ulb"]["ood"]
    assert T.ood_false_positives(zen, z_df)["ood"] == transfer["ood_false_positives"]["zenodo_v7"]["ood"]


# ------------------------------------------------------------------------------------ ablations
def _rows(rep: dict, family: str) -> list[dict]:
    return [r for r in rep["results"] if r["family"] == family]


def _one(rep: dict, family: str, setting=None) -> dict:
    rows = [r for r in _rows(rep, family) if setting is None or r["setting"] == setting]
    assert rows, (family, setting)
    return rows[0]


def test_ablate_reports_are_labelled_post_hoc(ablate_z, ablate_u, project_config):
    for rep, ds, k in ((ablate_z, "zenodo_v7", 1500), (ablate_u, "ulb", 858)):
        assert rep["dataset"] == ds and "POST-HOC" in rep["label"] and "TEST split" in rep["label"]
        for key in ("setup", "feature_rank", "results", "summary", "planning_check", "plan"):
            assert key in rep, key
        lg = rep["setup"]["lgbm"]
        assert lg["rounds"] == lg["artifact_k"] == k, "ablations must use the frozen k unless reported as REDUCED"
        assert lg["params"]["num_threads"] <= 4
        assert rep["feature_rank"]["method"].endswith("on the TRAIN split (stable on ties)")
        for f in rep.get("figures", []):
            assert project_config.resolve(f).is_file(), f


def test_zenodo_key_ablations_run_first(ablate_z):
    fams = [r["family"] for r in ablate_z["results"]]
    assert fams[:5] == ["reference", "key", "key", "key", "key"]
    names = [r["name"] for r in ablate_z["key_ablations"]]
    assert names == ["drop {v12, v14, v17, amount}", "drop top 12", "noise 2 SD", "shuffled labels"]


def test_zenodo_stress_suite_planning_ranges(ablate_z):
    rep = ablate_z
    ref = _one(rep, "reference")
    assert ref["lgbm_pr_auc"] >= 0.999 and ref["lr_pr_auc"] >= 0.999
    for m in ("lgbm", "lr"):
        assert _one(rep, "drop_top", 8)[f"{m}_pr_auc"] >= 0.96  # stays >= 0.96 after dropping the top 8
        assert _one(rep, "drop_top", 12)[f"{m}_pr_auc"] < 0.9  # below 0.9 after dropping 12
        assert all(r[f"{m}_pr_auc"] >= 0.96 for r in _rows(rep, "drop_top") if r["setting"] <= 8)
        assert 9 <= rep["first_k_below_0.9"][m] <= 12
    assert {r["setting"] for r in _rows(rep, "drop_top")} == set(range(4, 21))
    shuffled = [r for r in rep["results"] if r["name"] == "shuffled labels"]
    assert len(shuffled) >= 4 and all(r["lgbm_pr_auc"] < 0.05 and r["lr_pr_auc"] < 0.05 for r in shuffled)
    assert {r["setting"] for r in _rows(rep, "noise")} == {0.5, 1.0, 1.5, 2.0, 3.0, 4.0}
    flips = _rows(rep, "label_flip")
    assert {(r["setting"], r["flipped"]) for r in flips} == {(0.2, 11), (0.5, 27)}  # 53 train frauds
    lc = _rows(rep, "learning_curve")
    assert min(r["setting"] for r in lc) == 1 and max(r["setting"] for r in lc) == 53
    assert sum(r["setting"] == 1 for r in lc) == 53  # k = 1: every train fraud on its own
    assert all(r["train_frauds"] == r["setting"] for r in lc)


def test_zenodo_feature_rank_is_train_only(ablate_z, frozen):
    *_, z_df = frozen
    base = A.SplitData.from_frame(z_df)
    rank = A.rank_features(base.X_train, base.y_train, base.names)
    assert [r["feature"] for r in rank] == [r["feature"] for r in ablate_z["feature_rank"]["ranking"]]
    assert {r["feature"] for r in rank[:3]} == {"v12", "v14", "v17"}


def test_ulb_ablations_planning_ranges(ablate_u, project_config):
    rep = ablate_u
    ev = json.loads((Path(project_config.paths.metrics) / "eval_ulb.json").read_text())
    ref = _one(rep, "reference")
    assert ref["lgbm_pr_auc"] == pytest.approx(ev["ranking"]["lgbm"]["pr_auc"]["point"], abs=0.005)
    assert ref["lr_pr_auc"] == pytest.approx(ev["ranking"]["baseline_lr"]["pr_auc"]["point"], abs=0.005)
    unb = _one(rep, "is_unbalance")
    assert unb["lgbm_pr_auc"] == pytest.approx(0.35, abs=0.1) and unb["lr_pr_auc"] is None  # "collapses AP"
    assert unb["lgbm_delta_vs_reference"]["ci_excludes_0"] and unb["lgbm_delta_vs_reference"]["point"] < -0.2
    hour = _one(rep, "hour")
    assert abs(hour["lgbm_pr_auc"] - ref["lgbm_pr_auc"]) <= 0.01  # no gain (planning 0.8014 vs 0.8020)
    assert not hour["lgbm_delta_vs_reference"]["ci_excludes_0"]
    flips = _rows(rep, "label_flip")
    assert {(r["setting"], r["flipped"]) for r in flips} == {(0.2, 72), (0.5, 180)}  # 360 train frauds
    smote = _one(rep, "smote")
    assert smote["train_frauds"] == smote["train_rows"] - (167_622 - 360)  # balanced 1:1
    off = {k: v for k, v in rep["planning_check"].items() if v["ok"] is False}
    assert not off, off


def test_ablation_rows_recomputed_live(ablate_z, frozen):
    """Two Zenodo rows refitted now with the frozen config equal the JSON (deterministic training)."""
    *_, zen, z_df = frozen
    require_current(ablate_z["model_id"], zen, "ablate")
    base = A.SplitData.from_frame(z_df)
    fz = A.Frozen.from_artifact(zen)
    top = [r["feature"] for r in ablate_z["feature_rank"]["ranking"]]
    for k in (8, 12):
        scores, _ = A.variant_scores(base.drop(top[:k]), fz)
        row = _one(ablate_z, "drop_top", k)
        for m in ("lgbm", "lr"):
            assert M.average_precision(base.y_test, scores[m]) == pytest.approx(row[f"{m}_pr_auc"], abs=1e-9)


# ------------------------------------------------------------------------------------ notebooks
@pytest.mark.parametrize("name", ["02_zenodo_modeling.ipynb", "03_ulb_modeling_and_transfer.ipynb"])
def test_notebooks_were_executed_without_errors(name):
    path = PROJECT_ROOT / "notebooks" / name
    if not path.is_file():
        pytest.skip(f"{path} missing")
    nb = json.loads(path.read_text())
    assert nb["metadata"]["kernelspec"]["name"] == "fraud"
    code = [c for c in nb["cells"] if c["cell_type"] == "code"]
    assert code and all(c.get("execution_count") for c in code), "run it headless with nbconvert --execute"
    errors = [o for c in code for o in c.get("outputs", []) if o.get("output_type") == "error"]
    assert not errors, errors[0].get("ename")
