"""M3a data tests (``pytest -m data``): the headline reports ``train_<ds>.json`` and ``eval_<ds>.json`` land in the
planning ranges, and equal a fresh evaluation of ``models/<ds>-latest`` when they were made with it (after
`make all`; otherwise that test skips and names the make target)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from helpers import require_current, require_model, require_processed

from fraudrt.data.loaders import load_processed
from fraudrt.modeling.artifact import clean_json, load_artifact
from fraudrt.modeling.evaluate import PLANNING_EXPECTED, evaluate_artifact

pytestmark = pytest.mark.data


@pytest.fixture(params=("ulb", "zenodo_v7"))
def reports(request, project_config) -> tuple[str, dict, dict]:
    """(dataset, train report, eval report)."""
    ds = request.param
    out = []
    for kind, cmd in (("train", "train"), ("eval", "evaluate")):
        path = Path(project_config.paths.metrics) / f"{kind}_{ds}.json"
        if not path.is_file():
            pytest.skip(f"{path} missing: run `make {cmd}`")
        out.append(json.loads(path.read_text()))
    return ds, *out


def _numbers(obj, prefix: str = "") -> dict:
    """Numeric leaves of a JSON value by dotted path."""
    if isinstance(obj, (dict, list)):
        items = obj.items() if isinstance(obj, dict) else enumerate(obj)
        return {k: v for key, x in items for k, v in _numbers(x, f"{prefix}.{key}").items()}
    return {prefix: obj} if isinstance(obj, (int, float)) else {}


def test_reports_land_in_the_planning_ranges(reports, project_config):
    ds, train, ev = reports
    assert train["model_id"] == ev["model_id"] and not train["quick"] and ev["selftest_bit_exact"]
    assert set(ev["planning_check"]) == set(PLANNING_EXPECTED[ds])
    off = {k: v for k, v in ev["planning_check"].items() if v["ok"] is not True}
    assert not off, off
    ap = ev["ranking"]["lgbm"]["pr_auc"]
    assert ap["B"] == 1000 and ap["ci95"][0] <= ap["point"] <= ap["ci95"][1]
    for f in train["figures"] + ev["figures"]:
        assert project_config.resolve(f).is_file(), f


def test_reports_equal_a_fresh_evaluation(reports, project_config):
    ds, train, ev = reports
    require_processed(project_config, ds)
    require_model(project_config, f"{ds}-latest")
    art = load_artifact(f"{ds}-latest", project_config.paths.models)
    require_current(ev["model_id"], art, "evaluate")
    assert train["policy"] == art.metadata["policy"] and train["calibration"] == art.metadata["calibration"]
    assert train["lgbm"]["choice"] == art.metadata["grid_choice"] and train["lgbm"]["k"] == ev["best_iteration"]
    fresh = evaluate_artifact(art, load_processed(ds, project_config), B=ev["bootstrap"]["B"],
                              seed=ev["bootstrap"]["seed"], shap=False, unsupervised=False)
    for key in ("ranking", "calibration", "policy", "incumbent"):
        assert _numbers(clean_json(fresh[key])) == pytest.approx(_numbers(ev[key]), rel=1e-9, abs=1e-12), key
