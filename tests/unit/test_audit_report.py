"""Audit-sampling report helpers (``fraudrt.replay.audit_report``) on synthetic traffic: design moments, the power
table, the run_id simulation (unbiasedness, exact subsample = the service's estimator), the recorded-run check
against a run DB with the real schema, and the ``report-run --audit-analysis`` wiring. No data or models needed."""

from __future__ import annotations

import math
import sqlite3

import numpy as np
import pytest

from fraudrt.cli import main
from fraudrt.replay import audit_report as AR
from fraudrt.serving.audit_sampler import (
    AuditSampler,
    clopper_pearson_upper,
    ht_estimate,
    power_table,
    selection_u,
    selection_us,
)


def _traffic(n: int = 3000, n_fraud: int = 20, seed: int = 5, sampler: AuditSampler | None = None) -> AR.AllowTraffic:
    rng = np.random.default_rng(seed)
    scores = rng.uniform(0.0, 0.1, n)
    labels = np.zeros(n, dtype=np.int64)
    labels[rng.choice(n, n_fraud, replace=False)] = 1
    sampler = sampler or AuditSampler(base_rate=0.05, near_miss_rate=0.3, near_miss_threshold=0.09)
    return AR.AllowTraffic(dataset="synthetic", split="test", model_id="m", sampler=sampler, t_review=0.36,
                           n_window=n + 40, n_alerts=40, n_ood=0, known_frauds=n_fraud + 7,
                           transaction_ids=[f"SYN-{i:06d}" for i in range(n)], labels=labels, scores=scores)


# ---------------------------------------------------------------------------- vectorized rule
def test_selection_us_is_bit_identical_to_selection_u():
    tids = [f"ULB-{i:06d}" for i in range(2000)] + ["txn_a.b:c-1", "x" * 64]
    us = selection_us("replay-20261223T173612-5978d5", tids)
    assert us.dtype == np.float64 and us.shape == (len(tids),)
    assert all(u == selection_u("replay-20261223T173612-5978d5", t) for u, t in zip(us.tolist(), tids))
    assert selection_us("r", []).shape == (0,)


def test_inclusion_probs_match_the_scalar_rule():
    s = AuditSampler(0.002, 0.05, 0.1)
    scores = np.array([0.0, 0.0999, 0.1, 0.5, 1e-9])
    assert s.inclusion_probs(scores).tolist() == [s.inclusion_prob(float(x)) for x in scores]
    assert AuditSampler(0.002, 0.05, None).inclusion_probs(scores).tolist() == [0.002] * 5
    other = s.with_base_rate(0.01)
    assert (other.base_rate, other.near_miss_rate, other.near_miss_threshold) == (0.01, 0.05, 0.1)


# ------------------------------------------------------------------------------ design moments
def test_design_moments_by_hand():
    m = AR.design_moments(np.array([0.5, 0.1, 0.2]), np.array([1, 1, 0]))
    assert m["expected_audits"] == pytest.approx(0.8)
    assert m["expected_audits_sd"] == pytest.approx(math.sqrt(0.25 + 0.09 + 0.16))
    assert m["true_missed"] == 2 and m["expected_found"] == pytest.approx(0.6)
    assert m["p_at_least_one"] == pytest.approx(1 - 0.5 * 0.9)
    assert m["ht_se"] == pytest.approx(math.sqrt(0.5 / 0.5 + 0.9 / 0.1))
    assert m["ci95_width"] == pytest.approx(2 * 1.959963984540054 * m["ht_se"])
    none = AR.design_moments(np.full(10, 0.1), np.zeros(10))
    assert none["expected_found"] == none["p_at_least_one"] == none["ht_se"] == 0.0 and none["ci95_width_rel"] is None
    with pytest.raises(ValueError):
        AR.design_moments(np.ones(2), np.ones(3))


def test_clean_audit_bound_and_detection_helpers():
    pis = np.full(1000, 0.01)
    assert AR.cp_upper_if_clean(pis) == pytest.approx(clopper_pearson_upper(0, 10, 0.05) * 1000)
    two = np.r_[np.full(1000, 0.01), np.full(40, 0.05)]  # 10 and 2 expected audits, Bonferroni over 2 strata
    assert AR.cp_upper_if_clean(two) == pytest.approx(clopper_pearson_upper(0, 10, 0.025) * 1000
                                                      + clopper_pearson_upper(0, 2, 0.025) * 40)
    assert AR.population(two) == {0.01: 1000, 0.05: 40}
    for q, pi in ((0.5, 0.0001), (0.95, 0.002), (0.95, 0.05), (0.5, 0.3)):
        f = AR.frauds_for_detection(q, pi)
        assert 1 - (1 - pi) ** f >= q > 1 - (1 - pi) ** (f - 1)
    assert AR.frauds_for_detection(0.9, 1.0) == 1 and AR.frauds_for_detection(0.9, 0.0) is None
    r = AR.rate_for_detection(0.95, 15)
    assert 1 - (1 - r) ** 15 == pytest.approx(0.95) and AR.rate_for_detection(0.95, 0) is None


def test_power_rows_uniform_design_matches_power_table():
    tr = _traffic()
    rates = (0.001, 0.01, 0.05, 0.2)
    rows = AR.power_rows(tr, rates)
    assert len(rows) == 2 * len(rates)
    uni = [r for r in rows if r["design"] == "uniform"]
    ref = power_table(rates, n_allow=tr.n_allow, expected_missed=tr.true_missed)
    for r, p in zip(uni, ref):
        for key in ("expected_audits", "expected_found", "p_at_least_one", "ht_se", "ci95_width"):
            assert r[key] == pytest.approx(p[key])
        assert r["near_miss_rate"] is None and r["configured"] is False
    strat = [r for r in rows if r["design"] == "stratified"]
    assert [r["configured"] for r in strat] == [False, False, True, False]  # the sampler's base rate is 0.05
    nm = tr.near_miss()
    for r in strat:
        pi = np.where(nm, 0.3, r["base_rate"])
        assert r["expected_audits"] == pytest.approx(pi.sum())
        assert r["expected_found"] == pytest.approx(pi[tr.labels == 1].sum())
        assert r["audits_per_1000"] == pytest.approx(1000 * pi.sum() / tr.n_window)
    for design in ("stratified", "uniform"):
        ps = [r["p_at_least_one"] for r in rows if r["design"] == design]
        se = [r["ht_se"] for r in rows if r["design"] == design]
        assert ps == sorted(ps) and se == sorted(se, reverse=True)
    with pytest.raises(ValueError):
        AR.power_rows(tr, rates, designs=("cluster",))


def test_workload_decomposes_by_stratum():
    tr = _traffic()
    w = AR.workload(tr)
    nm = tr.near_miss()
    assert w["n_base"] + w["n_near_miss"] == tr.n_allow and w["n_near_miss"] == int(nm.sum())
    assert w["expected_audits_base"] + w["expected_audits_near_miss"] == pytest.approx(w["expected_audits"])
    assert w["true_missed_base"] + w["true_missed_near_miss"] == w["true_missed"] == 20
    assert w["alerts_per_1000"] == pytest.approx(1000 * 40 / tr.n_window)
    assert w["audits_per_alert"] == pytest.approx(w["expected_audits"] / 40)


# ---------------------------------------------------------------------------------- simulation
def test_simulation_is_unbiased_deterministic_and_matches_the_service_estimator():
    tr = _traffic()
    sim = AR.simulate_runs(tr, n_runs=3000, exact_runs=40, run_prefix="t")
    e = sim["estimate"]
    assert sim["true_missed"] == 20 and sim["n_runs"] == 3000 and sim["run_ids"] == "t-00000 .. t-02999"
    assert abs(e["mean"] - 20) < 4 * e["se_of_mean_design"] and abs(e["bias_in_se_of_mean"]) < 4
    pis = tr.pis()[tr.labels == 1]
    assert e["design_sd"] == pytest.approx(math.sqrt(np.sum((1 - pis) / pis)))
    assert e["se_of_mean_design"] == pytest.approx(e["design_sd"] / math.sqrt(3000))
    assert e["mean_ci95_monte_carlo"] == pytest.approx([e["mean"] - 1.959963984540054 * e["se_of_mean_design"],
                                                        e["mean"] + 1.959963984540054 * e["se_of_mean_design"]])
    assert e["sd"] == pytest.approx(e["design_sd"], rel=0.15)
    assert sum(s["mean_estimate"] for s in sim["strata"]) == pytest.approx(e["mean"])
    assert sum(s["true_missed"] for s in sim["strata"]) == 20
    for s in sim["strata"]:
        assert abs(s["mean_estimate"] - s["true_missed"]) < 4 * s["se_of_mean_design"] + 1e-9
    assert sum(v["runs"] for v in sim["estimate_values"]) == 3000
    assert sim["found"]["p_at_least_one"] == pytest.approx(sim["found"]["p_at_least_one_analytic"], abs=0.03)
    assert sim["variance_estimator"]["mean_of_var_hat"] == pytest.approx(sim["variance_estimator"]["design_variance"], rel=0.15)
    assert sim["running_mean"]["runs"][-1] == 3000 and sim["running_mean"]["mean"][-1] == pytest.approx(e["mean"])
    ex = sim["exact_subsample"]
    assert ex["n_runs"] == 40 and ex["selection_agrees_with_fraud_hashes"] and ex["ht_estimate_agrees"]
    assert abs(ex["audits"]["mean"] - ex["analytic_audits_mean"]) < 4 * ex["analytic_audits_sd"] / math.sqrt(40)
    assert ex["cp_upper_95"]["coverage"] >= 0.9
    again = AR.simulate_runs(tr, n_runs=3000, exact_runs=40, run_prefix="t")
    again["exact_subsample"].pop("seconds"), sim["exact_subsample"].pop("seconds")
    assert again == sim  # deterministic: the hash is the only source of randomness


def test_simulation_first_run_equals_the_hand_computed_selection():
    tr = _traffic(n=500, n_fraud=30)
    sim = AR.simulate_runs(tr, n_runs=2, exact_runs=1, run_prefix="hand")
    pis = tr.pis()
    picked = [i for i in range(tr.n_allow) if tr.sampler.select("hand-00000", tr.transaction_ids[i], tr.scores[i])[0]]
    est = ht_estimate(tr.labels[picked], pis[picked])["estimate"]
    assert sim["exact_subsample"]["audits"]["n"] == 1 and sim["exact_subsample"]["audits"]["mean"] == len(picked)
    assert any(v["value"] == pytest.approx(est) for v in sim["estimate_values"])


def test_simulation_without_missed_frauds():
    tr = _traffic(n_fraud=0)
    sim = AR.simulate_runs(tr, n_runs=50, exact_runs=5)
    assert sim["true_missed"] == 0 and sim["estimate"]["mean"] == 0.0 and sim["estimate"]["share_zero"] == 1.0
    assert sim["found"]["p_at_least_one"] == 0.0 and sim["normal_ci95_coverage"] == 1.0
    assert sim["exact_subsample"]["cp_upper_95"]["coverage"] == 1.0
    assert sim["exact_subsample"]["cp_upper_95"]["median_over_true_missed"] is None
    with pytest.raises(ValueError):
        AR.simulate_runs(tr, n_runs=1)


# ------------------------------------------------------------------------------- recorded runs
def _run_db(path, tr: AR.AllowTraffic, run_id: str, *, resolve: bool) -> None:
    from fraudrt.serving.writer import DDL

    conn = sqlite3.connect(path)
    for stmt in DDL:
        conn.execute(stmt)
    conn.execute("INSERT INTO runs (run_id, kind, dataset, split, label, opened_at) VALUES (?, 'replay', ?, 'test', 'x', 1.0)",
                 (run_id, tr.dataset))
    for i, tid in enumerate(tr.transaction_ids):
        sel, w = tr.sampler.select(run_id, tid, float(tr.scores[i]))
        conn.execute("INSERT INTO scored_tx (run_id, transaction_id, decision, audit, audit_weight, risk) "
                     "VALUES (?, ?, 'ALLOW', ?, ?, ?)", (run_id, tid, int(sel), w, float(tr.scores[i])))
        if sel:
            state = ("CONFIRMED_FRAUD" if tr.labels[i] else "FALSE_POSITIVE") if resolve else "NEW"
            conn.execute("INSERT INTO alerts (alert_id, run_id, transaction_id, kind, state, audit_weight) "
                         "VALUES (?, ?, ?, 'AUDIT', ?, ?)", (f"A-{i}", run_id, tid, state, w))
    conn.execute("INSERT INTO scored_tx (run_id, transaction_id, decision, audit) VALUES (?, 'BLOCKED-1', 'BLOCK', 0)",
                 (run_id,))
    conn.commit()
    conn.close()


def test_recorded_runs_recompute_the_service_selection(tmp_path):
    tr = _traffic(n=1500, n_fraud=25)
    db = tmp_path / "run.sqlite"
    _run_db(db, tr, "replay-A", resolve=True)
    sim = AR.simulate_runs(tr, n_runs=200, exact_runs=0)
    (rec,) = AR.recorded_runs(db, tr, sim)
    assert rec["run_id"] == "replay-A" and rec["scored"] == tr.n_allow + 1
    assert rec["allow_rows_match_offline"] and rec["same_selection"]
    assert rec["audited_db"] == rec["audited_recomputed"] > 0 and rec["true_missed"] == 25
    assert rec["audits_resolved"] == f"{rec['audited_db']}/{rec['audited_db']}"
    assert rec["ht_from_db_feedback"]["estimate"] == pytest.approx(rec["ht_from_labels"]["estimate"])
    assert rec["share_of_simulated_runs_with_this_estimate"] is not None

    db2 = tmp_path / "run2.sqlite"
    _run_db(db2, tr, "replay-B", resolve=False)
    conn = sqlite3.connect(db2)
    conn.execute("UPDATE scored_tx SET audit = 1 - audit WHERE transaction_id = ?", (tr.transaction_ids[0],))
    conn.commit()
    conn.close()
    (rec2,) = AR.recorded_runs(db2, tr)
    assert not rec2["same_selection"] and rec2["ht_from_db_feedback"] is None
    assert rec2["share_of_simulated_runs_with_this_estimate"] is None


# --------------------------------------------------------------------------- per-dataset analysis
def test_analyse_dataset_on_the_synthetic_artifact(tmp_config, synthetic_frame, tmp_path):
    from fraudrt.modeling.artifact import load_artifact

    art = load_artifact("synthetic-latest", tmp_config.paths.models)
    frames = {s: synthetic_frame[synthetic_frame.split == s].reset_index(drop=True) for s in ("val", "test")}
    res = AR.analyse_dataset(art, frames, tmp_config.audit, base_rates=(0.001, 0.01), n_runs=100, exact_runs=5,
                             run_db=tmp_path / "missing.sqlite")
    assert res["dataset"] == "synthetic" and res["split"] == "test" and res["planning_check"] == {}
    for split in ("val", "test"):
        w = res["workload"][split]
        assert w["n_allow"] + w["alerts_model_ood"] == w["n_window"] == len(frames[split])
        assert w["base_rate"] == 0.01 and w["near_miss_rate"] == 0.2  # the artifact's audit block wins
    assert len(res["power_table"]) == 4 and res["recorded_runs"] == [] and res["run_db"] is None
    assert res["simulation"]["n_runs"] == 100 and isinstance(res["explanation"], str)
    lines = AR.honest_scope({"synthetic": res})
    assert lines and "in expectation" in lines[-1]


def test_figures_render(tmp_path):
    tr = _traffic()
    rows = AR.power_rows(tr, (0.01, 0.05)) + AR.power_rows(_traffic(n_fraud=0), (0.01, 0.05))
    assert AR.plot_power(tmp_path / "p.png", rows).stat().st_size > 0
    sim = AR.simulate_runs(tr, n_runs=300, exact_runs=0)
    assert AR.plot_simulation(tmp_path / "s.png", sim, []).stat().st_size > 0


# ------------------------------------------------------------------------------------ CLI wiring
def test_report_run_audit_analysis_flag(monkeypatch, tmp_path, capsys):
    seen = {}

    def fake(cfg, **kw):
        seen.update(kw)
        return {"ok": True, "datasets": {}, "planning_check": {"x": {"ok": True}}, "honest_scope": ["scope line"]}

    monkeypatch.setattr(AR, "audit_analysis", fake)
    out = tmp_path / "audit.json"
    rc = main(["report-run", "--run-json", str(tmp_path / "none.json"), "--db", str(tmp_path / "none.sqlite"),
               "--audit-analysis", "--sim-runs", "50", "--exact-runs", "0", "--audit-out", str(out)])
    assert rc == 0 and out.is_file()
    assert seen["n_runs"] == 50 and seen["exact_runs"] == 0 and seen["run_dbs"] is None
    text = capsys.readouterr().out
    assert "scope line" in text and "planning check: all ok" in text
    # without the flag, a missing run is still an error
    assert main(["report-run", "--run-json", str(tmp_path / "none.json"), "--db", str(tmp_path / "none.sqlite")]) == 2
    monkeypatch.setattr(AR, "audit_analysis", lambda cfg, **kw: {**fake(cfg, **kw), "ok": False})
    assert main(["report-run", "--run-json", str(tmp_path / "none.json"), "--db", str(tmp_path / "none.sqlite"),
                 "--audit-analysis", "--sim-runs", "2", "--audit-out", str(out)]) == 1
    assert main(["report-run", "--run-json", str(tmp_path / "none.json"), "--db", str(tmp_path / "none.sqlite"),
                 "--audit-analysis", "--sim-runs", "1", "--audit-out", str(out)]) == 2


# ------------------------------------------------------------------ notebook 04 run-report helpers
def _report_db(path, n: int = 600) -> tuple[list[str], np.ndarray]:
    """A run DB (real schema) with a single-request run over 3 event-hours and a batch run; returns ids, labels."""
    from fraudrt.serving.writer import DDL

    rng = np.random.default_rng(2)
    risk = rng.uniform(0.0, 1.0, n) ** 6
    decision = np.where(risk >= 0.5, "BLOCK", np.where(risk >= 0.2, "REVIEW", "ALLOW"))
    labels = (risk >= 0.5).astype(int)
    tids = [f"T{i:04d}" for i in range(n)]
    sampler = AuditSampler(0.05, 0.5, 0.1)
    conn = sqlite3.connect(path)
    for stmt in DDL:
        conn.execute(stmt)
    for run_id, batch in (("single", 0), ("batched", 1)):
        conn.execute("INSERT INTO runs (run_id, kind, dataset, split, opened_at) VALUES (?, 'replay', 'synthetic', 'test', 1.0)",
                     (run_id,))
        for i, tid in enumerate(tids):
            audit = decision[i] == "ALLOW" and sampler.select(run_id, tid, float(risk[i]))[0]
            alert = f"{run_id}-A{i}" if decision[i] != "ALLOW" or audit else None
            conn.execute("INSERT INTO scored_tx (run_id, transaction_id, event_time, risk, decision, model_decision, audit, "
                         "alert_id, decided_at, service_time_ms, batch) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                         (run_id, tid, 7200.0 + 18.0 * i, float(risk[i]), str(decision[i]), str(decision[i]), int(audit), alert,
                          1000.0 + 0.01 * i, 1.0 if alert and not batch else 0.1, batch))
            if alert and not batch:
                kind = "AUDIT" if audit else "MODEL"
                conn.execute("INSERT INTO alerts (alert_id, run_id, transaction_id, kind, state, decision, event_time) "
                             "VALUES (?, ?, ?, ?, ?, ?, ?)", (alert, run_id, tid, kind,
                                                              "CONFIRMED_FRAUD" if labels[i] else "FALSE_POSITIVE",
                                                              str(decision[i]), 7200.0 + 18.0 * i))
                conn.execute("INSERT INTO feedback (alert_id, run_id, transaction_id, label, label_source, actor, kind, "
                             "decision, sampling_weight) VALUES (?, ?, ?, ?, ?, 'oracle', ?, ?, ?)",
                             (alert, run_id, tid, int(labels[i]), "AUDIT" if audit else "ALERT_REVIEW", kind,
                              str(decision[i]), 1.0 / sampler.inclusion_prob(float(risk[i])) if audit else None))
    conn.commit()
    conn.close()
    return tids, labels


def test_run_report_helpers(tmp_path):
    import pandas as pd

    from fraudrt.replay import report as R

    db = tmp_path / "run.sqlite"
    tids, labels = _report_db(db)
    rows, brows = R.run_rows(db, "single"), R.run_rows(db, "batched")
    assert len(rows) == len(brows) == 600 and rows["transaction_id"].tolist() == tids
    flagged = int(rows["alert_id"].notna().sum())
    work = R.service_time_by_work(pd.concat([rows, brows], ignore_index=True))
    assert [w["rows"] for w in work] == ["plain ALLOW (no reasons)", "alerted or audited (reasons computed)",
                                         "all rows (batch time / n)"]
    assert work[1]["n"] == flagged and work[0]["n"] == 600 - flagged and work[2]["n"] == 600
    assert work[1]["p50"] == 1.0 and work[0]["p50"] == 0.1

    tl = R.throughput_timeline(rows, bin_s=1.0)  # 600 decisions over 5.99 s: 5 full windows of ~100 (last one dropped)
    assert tl["wall_s"].tolist() == [0.0, 1.0, 2.0, 3.0, 4.0] and np.allclose(tl["tps"], 100.0, atol=1.0)

    sampler = AuditSampler(0.05, 0.5, 0.1)
    hourly = R.hourly_expected(rows, expected_alerts_per_1000=200.0, sampler=sampler)
    assert hourly["hour_utc"].tolist() == ["1970-01-01T02:00Z", "1970-01-01T03:00Z", "1970-01-01T04:00Z"]
    assert hourly["tx"].tolist() == [200, 200, 200] and hourly["expected_alerts"].tolist() == [40.0] * 3
    assert int(hourly["alerts"].sum()) == int((rows["decision"] != "ALLOW").sum())
    assert int(hourly["audits"].sum()) == int(rows["audit"].sum())
    allow = rows["decision"] == "ALLOW"
    assert hourly["expected_audits"].sum() == pytest.approx(sampler.inclusion_probs(rows.loc[allow, "risk"].to_numpy()).sum())
    assert (hourly["alerts_lo95"] <= hourly["expected_alerts"]).all() and (hourly["expected_alerts"] <= hourly["alerts_hi95"]).all()

    tiers = R.tier_table(rows, pd.Series(labels, index=tids))
    assert tiers.loc["BLOCK", "share_known_fraud"] == 1.0 and tiers.loc["ALLOW", "known_frauds"] == 0
    assert int(tiers["rows"].sum()) == 600
    fb = R.feedback_table(db, "single")
    assert int(fb["n"].sum()) == flagged and set(fb["label_source"]) <= {"ALERT_REVIEW", "AUDIT"}
    assert (fb.loc[fb["label_source"] == "AUDIT", "weighted"] == fb.loc[fb["label_source"] == "AUDIT", "n"]).all()
    alerts = R.run_alerts(db, "single")
    assert len(alerts) == flagged and set(alerts["kind"]) <= {"MODEL", "AUDIT"}

    run = {"latency": {"service_time_ms": R.dist(rows["service_time_ms"]), "server_http_ms": {
        **R.dist(rows["service_time_ms"] * 2), "hist": {"edges": [0.01, 0.1, 1.0, 10.0], "counts": [0, 500, 100]}}},
        "targets_ms": {"service_p95": 2.0, "server_http_p95": 5.0}, "logged_response_time_ms": {"p50": 372.0, "p95": 449.0, "p99": 480.0}}
    assert R.plot_latency(tmp_path / "lat.png", run, rows["service_time_ms"].to_numpy(), brows["service_time_ms"].to_numpy(),
                          np.full(50, 372.0)).stat().st_size > 0
    assert R.plot_alerts_per_hour(tmp_path / "h.png", hourly).stat().st_size > 0
    assert R.plot_throughput(tmp_path / "t.png", {"single": tl}).stat().st_size > 0
