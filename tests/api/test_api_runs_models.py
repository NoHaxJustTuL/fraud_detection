"""Runs (session run, POST /v1/runs, 409 during a replay) and the model registry endpoints (hot swap)."""

from __future__ import annotations

import dataclasses
import json
import shutil

import pytest
from fakes import FakeReplay
from fastapi.testclient import TestClient

from helpers import build_synthetic_artifact, make_synthetic_frame
from fraudrt.data.splits import SPLIT_BOUNDS

H = {"Content-Type": "application/json"}


@pytest.fixture(scope="module")
def two_models(tmp_path_factory, synthetic_artifact_path) -> dict:
    """A models dir with the session synthetic model, a second synthetic model, and a tampered copy."""
    d = tmp_path_factory.mktemp("two_models")
    first = d / synthetic_artifact_path.name
    shutil.copytree(synthetic_artifact_path, first)
    second = build_synthetic_artifact(d, make_synthetic_frame(seed=7))
    tampered = d / "synthetic-lgbm-tampered"
    shutil.copytree(first, tampered)
    meta = json.loads((tampered / "metadata.json").read_text())
    meta["model_id"] = tampered.name
    meta["selftest"][0]["raw_score"] = meta["selftest"][0]["raw_score"] + 1e-9
    (tampered / "metadata.json").write_text(json.dumps(meta))
    return {"dir": d, "first": first.name, "second": second.name, "tampered": tampered.name}


@pytest.fixture
def swap_client(make_app, tmp_config, two_models):
    cfg = tmp_config.replace(paths=dataclasses.replace(tmp_config.paths, models=two_models["dir"]))
    app = make_app(cfg=cfg, model_ref=two_models["first"])
    with TestClient(app) as c:
        yield c, app.state.ctx


def test_session_run_is_opened_at_startup(client, ctx, writer, hub, monitor):
    run = client.get("/v1/runs/current").json()
    assert run["kind"] == "session" and run["model_id"] == ctx.registry.active.model_id and run["boot_id"] == ctx.boot_id
    assert run["dataset"] is None and run["window_start"] is None
    assert writer.started and writer.rows("runs")[0]["run_id"] == run["run_id"]
    assert monitor.resets == [{"run_id": run["run_id"], "model_id": ctx.registry.active.model_id, "reason": "run_start"}]
    [reset] = hub.of("reset")
    assert reset == {"reason": "run_start", "run": {k: run[k] for k in reset["run"]}}
    assert set(reset["run"]) == {"run_id", "kind", "dataset", "split", "speed", "label", "model_id", "opened_at", "boot_id"}
    [event] = writer.rows("model_events")
    assert event["event"] == "load" and event["model_id"] == ctx.registry.active.model_id


def test_open_run_resets_scope_and_records_window(client, post, make_tx, ctx, writer, hub, monitor):
    session = ctx.runs.current.run_id
    assert post("/v1/score", make_tx(0)).json()["cached"] is False
    assert post("/v1/score", make_tx(0)).json()["cached"] is True
    assert len(ctx.idempotency) == 1
    r = post("/v1/runs", {"kind": "replay", "dataset": "zenodo", "split": "test", "speed": 720, "label": "demo"})
    assert r.status_code == 201
    assert len(ctx.idempotency) == 0  # the closed run's responses are freed
    run = r.json()
    assert run["run_id"] != session and run["dataset"] == "zenodo_v7" and run["speed"] == 720.0
    assert (run["window_start"], run["window_end"]) == SPLIT_BOUNDS["zenodo_v7"]["test"]
    assert client.get("/v1/runs/current").json()["run_id"] == run["run_id"]
    closed = [row for row in writer.rows("runs", op="update") if row["run_id"] == session]
    assert closed and closed[0]["closed_at"] is not None
    inserted = writer.rows("runs", op="insert")[-1]
    assert inserted["run_id"] == run["run_id"] and inserted["window_end"] == SPLIT_BOUNDS["zenodo_v7"]["test"][1]
    assert monitor.resets[-1] == {"run_id": run["run_id"], "model_id": ctx.registry.active.model_id, "reason": "run_start"}
    assert hub.of("reset")[-1]["run"]["run_id"] == run["run_id"]
    again = post("/v1/score", make_tx(0)).json()  # new run: new idempotency scope
    assert again["cached"] is False and again["run_id"] == run["run_id"]
    banners = hub.of("banner")
    assert banners[-1]["code"] == "MODEL_MISMATCH" and banners[-1]["active"] is True
    assert post("/v1/runs", {"kind": "manual", "dataset": "synthetic"}).status_code == 201
    last = hub.of("banner")[-1]
    assert last["code"] == "MODEL_MISMATCH" and last["active"] is False
    assert ctx.active_banners() == []


def test_open_run_validation(client, post):
    assert post("/v1/runs", {"kind": "replay", "split": "holdout"}).status_code == 422
    assert post("/v1/runs", {"kind": "replay", "extra": 1}).status_code == 422
    assert post("/v1/runs", {"kind": "Bad Kind"}).status_code == 422
    assert post("/v1/runs", {"speed": -1}).status_code == 422
    for day in ("2026-13-45", "Jan 26", "2026-1-26"):
        r = post("/v1/runs", {"kind": "replay", "dataset": "zenodo", "day": day})
        assert r.status_code == 422 and r.json()["detail"][0]["loc"] == ["body", "day"]


def test_open_run_for_one_day_records_that_window(client, post):
    r = post("/v1/runs", {"kind": "replay", "dataset": "zenodo", "split": "test", "day": "2026-01-26"})
    assert r.status_code == 201
    run = r.json()
    assert (run["window_start"], run["window_end"]) == (1769385600.0, 1769472000.0)  # the UTC day, not the split


@pytest.mark.parametrize("state, status", [("running", 409), ("paused", 409), ("finished", 201), ("idle", 201)])
def test_open_run_conflicts_with_a_running_replay(client, post, ctx, state, status):
    ctx.replay = FakeReplay(state)
    r = post("/v1/runs", {"kind": "manual"})
    assert r.status_code == status
    if status == 409:
        assert "replay" in r.json()["detail"]


def test_models_list_and_hot_swap(swap_client, make_tx, writer, hub, monitor, two_models):
    c, ctx = swap_client
    listing = c.get("/v1/models").json()
    assert listing["active"] == two_models["first"]
    flags = {m["model_id"]: m["active"] for m in listing["models"]}
    assert flags[two_models["first"]] is True and flags[two_models["second"]] is False
    before = c.post("/v1/score", content=json.dumps(make_tx(0)), headers=H).json()
    assert before["model_id"] == two_models["first"]
    n_resets = len(monitor.resets)

    r = c.post("/v1/models/synthetic-latest/activate")  # alias -> the second model
    assert r.status_code == 200
    out = r.json()
    assert out["changed"] is True and out["model_id"] == two_models["second"] and out["prev_model_id"] == two_models["first"]
    assert set(out["model"]) == {"model_id", "dataset", "num_trees", "t_block", "t_review", "expected_alerts_per_1000", "created_at"}
    [model_event] = hub.of("model")
    assert set(model_event) == {"model_id", "dataset", "prev_model_id", "activated_at"}
    assert hub.of("reset")[-1]["reason"] == "model_activate"
    assert monitor.resets[n_resets:] == [{"run_id": ctx.runs.current.run_id, "model_id": two_models["second"], "reason": "model_activate"}]
    [ev] = [e for e in writer.rows("model_events") if e["event"] == "activate"]
    assert ev["model_id"] == two_models["second"] and ev["prev_model_id"] == two_models["first"]
    after = c.post("/v1/score", content=json.dumps(make_tx(1)), headers=H).json()
    assert after["model_id"] == two_models["second"]
    assert c.get("/v1/models").json()["active"] == two_models["second"]
    # same run: idempotency still holds across the swap
    assert c.post("/v1/score", content=json.dumps(make_tx(0)), headers=H).json() == {**before, "cached": True}
    # re-activating the active model changes nothing
    n_events = len(hub.events)
    assert c.post(f"/v1/models/{two_models['second']}/activate").json()["changed"] is False
    assert len(hub.events) == n_events


def test_activate_unknown_or_bad_model(swap_client, two_models, hub):
    c, ctx = swap_client
    assert c.post("/v1/models/nope-latest/activate").status_code == 404
    assert c.post("/v1/models/..%2F..%2Fetc/activate").status_code in (404, 422)
    r = c.post(f"/v1/models/{two_models['tampered']}/activate")
    assert r.status_code == 409 and "selftest failed" in r.json()["detail"]
    assert ctx.registry.active.model_id == two_models["first"] and hub.of("model") == []


def _edit_meta(path, mutate) -> None:
    meta = json.loads((path / "metadata.json").read_text())
    mutate(meta)
    (path / "metadata.json").write_text(json.dumps(meta))


def _cut_model(path) -> None:
    data = (path / "model.txt").read_bytes()
    (path / "model.txt").write_bytes(data[: len(data) // 2])


def _cut_model_without_md5(path) -> None:
    _edit_meta(path, lambda m: m.pop("model_md5", None))
    _cut_model(path)


DAMAGE = {
    "truncated-model": _cut_model,  # these two crash the process if LightGBM parses them
    "truncated-model-no-md5": _cut_model_without_md5,
    "missing-model": lambda p: (p / "model.txt").unlink(),
    "missing-key": lambda p: _edit_meta(p, lambda m: m.pop("num_trees")),
    "selftest-without-inputs": lambda p: _edit_meta(p, lambda m: m["selftest"][0].pop("inputs")),
    "invalid-json": lambda p: (p / "metadata.json").write_text("{"),
    "not-an-object": lambda p: (p / "metadata.json").write_text("[]"),
}


@pytest.mark.parametrize("damage", DAMAGE.values(), ids=DAMAGE.keys())
def test_damaged_artifact_is_409_and_keeps_the_active_model(make_app, tmp_config, tmp_path, synthetic_artifact_path, damage):
    good = synthetic_artifact_path.name
    for name in (good, "synthetic-lgbm-damaged"):
        shutil.copytree(synthetic_artifact_path, tmp_path / "m" / name)
    damage(tmp_path / "m" / "synthetic-lgbm-damaged")
    cfg = tmp_config.replace(paths=dataclasses.replace(tmp_config.paths, models=tmp_path / "m"))
    with TestClient(make_app(cfg=cfg, model_ref=good)) as c:
        r = c.post("/v1/models/synthetic-lgbm-damaged/activate")
        assert r.status_code == 409 and "synthetic-lgbm-damaged" in r.json()["detail"]
        listing = c.get("/v1/models")
        assert listing.status_code == 200 and listing.json()["active"] == good
        assert good in {m["model_id"] for m in listing.json()["models"]}
