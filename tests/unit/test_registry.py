"""Model registry: load + selftest (bit-exact golden rows), aliases, activation and listing."""

from __future__ import annotations

import json
import shutil

import numpy as np
import pytest

from fraudrt.config import load_config
from fraudrt.modeling.artifact import load_artifact
from fraudrt.modeling.calibration import Platt
from fraudrt.modeling.policy import Policy
from fraudrt.serving.registry import ModelNotFound, ModelRegistry, SelftestError, build_loaded_model, run_selftest

SUMMARY_KEYS = {"model_id", "dataset", "num_trees", "t_block", "t_review", "expected_alerts_per_1000", "created_at"}


@pytest.fixture
def audit_cfg():
    return load_config().audit


def tampered_copy(src, dst_dir, name, mutate):
    dst = dst_dir / name
    shutil.copytree(src, dst)
    meta = json.loads((dst / "metadata.json").read_text())
    meta["model_id"] = name
    mutate(meta)
    (dst / "metadata.json").write_text(json.dumps(meta))
    return dst


def test_load_builds_the_serving_view(synthetic_models_dir, synthetic_artifact_path, audit_cfg):
    reg = ModelRegistry(synthetic_models_dir, audit_cfg)
    model = reg.load("synthetic-latest")
    assert model.model_id == synthetic_artifact_path.name and model.dataset == "synthetic"
    assert model.booster.num_trees() == 30 and model.path == synthetic_artifact_path
    assert set(model.summary()) == SUMMARY_KEYS
    assert model.thresholds() == {"t_block": model.policy.t_block, "t_review": model.policy.t_review}
    meta_audit = model.metadata["audit"]
    assert (model.sampler.base_rate, model.sampler.near_miss_rate) == (meta_audit["base_rate"], meta_audit["near_miss_rate"])
    assert model.sampler.near_miss_threshold == pytest.approx(0.25 * model.policy.t_review)
    assert reg.load(model.model_id) is model  # cached by id, alias or not


def test_selftest_passes_and_detects_mismatch(synthetic_artifact_path):
    art = load_artifact(synthetic_artifact_path)
    platt, policy = Platt.from_dict(art.metadata["calibration"]), Policy.from_dict(art.metadata["policy"])
    assert run_selftest(art.booster, art.metadata, platt, policy) == 4
    bad = json.loads(json.dumps(art.metadata))
    bad["selftest"][1]["raw_score"] = float(np.nextafter(bad["selftest"][1]["raw_score"], np.inf))  # one ulp off
    with pytest.raises(SelftestError, match="raw_score"):
        run_selftest(art.booster, bad, platt, policy)
    bad = json.loads(json.dumps(art.metadata))
    bad["selftest"][0]["p"] += 1e-9
    with pytest.raises(SelftestError, match="p "):
        run_selftest(art.booster, bad, platt, policy)
    with pytest.raises(SelftestError, match="no selftest rows"):
        run_selftest(art.booster, {**art.metadata, "selftest": []}, platt, policy)


def test_activate_and_refuse(tmp_path, synthetic_artifact_path, audit_cfg):
    shutil.copytree(synthetic_artifact_path, tmp_path / synthetic_artifact_path.name)
    good = synthetic_artifact_path.name
    tampered_copy(synthetic_artifact_path, tmp_path, "synthetic-lgbm-badscore",
                  lambda m: m["selftest"][2].__setitem__("raw_score", m["selftest"][2]["raw_score"] + 1e-12))
    tampered_copy(synthetic_artifact_path, tmp_path, "synthetic-lgbm-nocal", lambda m: m.pop("calibration"))
    reg = ModelRegistry(tmp_path, audit_cfg)
    new, prev = reg.activate(good)
    assert prev is None and reg.active is new
    with pytest.raises(SelftestError):
        reg.activate("synthetic-lgbm-badscore")
    with pytest.raises(SelftestError, match="malformed metadata"):
        reg.activate("synthetic-lgbm-nocal")
    with pytest.raises(ModelNotFound):
        reg.activate("ulb-latest")
    assert reg.active is new  # failures leave the active model in place
    listing = {m["model_id"]: m for m in reg.list_models()}
    assert listing[good]["active"] is True and listing["synthetic-lgbm-badscore"]["active"] is False


def test_artifact_without_md5_still_loads(tmp_path, synthetic_artifact_path, audit_cfg):
    assert "model_md5" in load_artifact(synthetic_artifact_path).metadata
    tampered_copy(synthetic_artifact_path, tmp_path, "synthetic-lgbm-old", lambda m: m.pop("model_md5"))
    assert ModelRegistry(tmp_path, audit_cfg).load("synthetic-lgbm-old").booster.num_trees() == 30


def test_list_includes_an_active_model_outside_the_dir(tmp_path, synthetic_artifact_path, audit_cfg):
    reg = ModelRegistry(tmp_path / "empty", audit_cfg)
    reg.activate(synthetic_artifact_path)
    [entry] = reg.list_models()
    assert entry["active"] is True and entry["model_id"] == synthetic_artifact_path.name


def test_build_loaded_model_requires_reasons(synthetic_artifact_path, audit_cfg):
    art = load_artifact(synthetic_artifact_path)
    art.metadata = {**art.metadata, "reasons": {}}
    with pytest.raises(SelftestError, match="malformed"):
        build_loaded_model(art, audit_cfg)
