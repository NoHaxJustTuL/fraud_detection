"""Markdown results tables for README.md and reports/report_skeleton.md, read from reports/metrics/*.json.

Usage:
  python scripts/results_tables.py                    # print every block
  python scripts/results_tables.py --block ulb        # print one block
  python scripts/results_tables.py --write README.md  # replace each generated block in the file
  python scripts/results_tables.py --check README.md  # exit 1 if a generated block is stale

A generated block sits between ``<!-- BEGIN generated:NAME -->`` and ``<!-- END generated:NAME -->``
(``make docs`` rewrites them). Every measured number, and every remark that depends on one, is derived from the JSON
files named in the block's source line. The row labels and the framing text (for example "not a model comparison")
are fixed wording. Standard library only.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from pathlib import Path
from typing import Callable

ROOT = Path(__file__).resolve().parents[1]
METRICS = ROOT / "reports" / "metrics"
MARK = re.compile(r"(<!-- BEGIN generated:(?P<name>[a-z_]+) -->\n)(?P<body>.*?)(<!-- END generated:(?P=name) -->)", re.S)


def load(name: str) -> dict:
    return json.loads((METRICS / f"{name}.json").read_text())


def f3(x: float | None) -> str:
    return "-" if x is None else f"{x:.3f}"


def ci(d: dict, fmt: Callable[[float], str] = f3) -> str:
    """``point [lo, hi]`` of a bootstrap dict."""
    return f"{fmt(d['point'])} [{fmt(d['ci95'][0])}, {fmt(d['ci95'][1])}]"


def pct(x: float) -> str:
    return f"{100 * x:.1f}%"


def money(x: float) -> str:
    return f"{x:,.0f}"


def source(*names: str) -> str:
    return "Source: " + ", ".join(f"`reports/metrics/{n}.json`" for n in names) + "."


def percentile_coverage(latency: dict, key: str) -> tuple[int, int]:
    """``(requests seen, requests the percentiles cover)`` for one latency entry of a run JSON.

    The live monitor keeps a ring of recent samples, so its percentiles can cover fewer requests than ``n``. Run
    reports say so in ``n_percentiles``; older ones only in the free-text ``note`` ("... over its last 10,000 requests").
    """
    d = latency[key]
    n = int(d["n"])
    if d.get("n_percentiles") is not None:
        return n, min(n, int(d["n_percentiles"]))
    m = re.search(re.escape(key) + r"\b[^;]*\blast ([\d,]+) requests", latency.get("note") or "")
    return n, min(n, int(m.group(1).replace(",", ""))) if m else n


def summary_item(ablate: dict, family: str, name: str) -> dict:
    for it in ablate["summary"][family]:
        if it["name"] == name:
            return it
    raise KeyError(f"{family}/{name}")


# ------------------------------------------------------------------------------------------- blocks
def block_ulb() -> str:
    ev, tr, ab = load("eval_ulb"), load("train_ulb"), load("ablate_ulb")
    rk, pol, pci = ev["ranking"], ev["policy"]["metrics"], ev["policy"]["ci95"]
    lg, lr, d = rk["lgbm"], rk["baseline_lr"], rk["delta_pr_auc_lgbm_minus_lr"]
    cal, th = ev["calibration"], ev["policy"]["thresholds"]
    g = ev["grid_choice"]
    rows = [
        f"| ULB test ({ev['n']:,} rows, {ev['known_frauds']} known frauds, one 8-hour window) | value [bootstrap 95% CI] |",
        "|---|---|",
        f"| LightGBM PR-AUC ({g['num_leaves']} leaves, k = {ev['best_iteration']} trees) | **{ci(lg['pr_auc'])}** |",
        f"| LR baseline PR-AUC (C = {lr['choice']['C']:g}, {lr['choice']['class_weight']}) | {ci(lr['pr_auc'])} |",
        f"| ΔPR-AUC LightGBM − LR (paired) | {d['point']:+.3f} [{d['ci95'][0]:+.3f}, {d['ci95'][1]:+.3f}]: "
        f"{d['interpretation']} |",
        f"| ROC-AUC LightGBM / LR | {ci(lg['roc_auc'])} / {ci(lr['roc_auc'])} |",
        f"| Val PR-AUC, LightGBM / LR (in-sample to selection) | {f3(tr['metrics_val']['lgbm']['pr_auc'])} / "
        f"{f3(tr['metrics_val']['baseline_lr']['pr_auc'])} |",
        f"| Random 5-fold CV PR-AUC (optimism check, not the protocol) | {f3(ev['random_cv']['mean_pr_auc'])} |",
        f"| IsolationForest / Mahalanobis PR-AUC (unsupervised, reported only) | "
        f"{f3(ev['unsupervised']['isolation_forest']['pr_auc'])} / {f3(ev['unsupervised']['mahalanobis']['pr_auc'])} |",
        f"| Recall at precision ≥ 0.9 (*oracle*: threshold picked on test) | "
        f"{f3(lg['oracle_recall_at_precision_0.9']['recall'])} |",
    ]
    blk, rev = pol["block"], pol["review"]
    sav = pol["savings"]
    rows2 = [
        f"| Policy on ULB test (thresholds fitted on val: t_block = {th['t_block']:.3f}, "
        f"t_review = {th['t_review']:.4f}) | value [95% CI, conditional on the thresholds] |",
        "|---|---|",
        f"| Alerts (REVIEW + BLOCK) | {pol['alerts']} = {ci(pci['alerts_per_1000'], lambda x: f'{x:.2f}')} per 1,000; "
        f"the val-expected rate predicts {ev['policy']['alert_rate_check']['expected_alerts']:.1f} |",
        f"| BLOCK | {blk['n']} ({blk['tp']} known frauds), precision {ci(pci['block_precision'])} |",
        f"| REVIEW | {rev['n']} ({rev['tp']} known frauds) |",
        f"| Recall of known frauds (REVIEW + BLOCK) | {ci(pci['recall_known_frauds'])}; "
        f"{pol['missed_known_frauds']} missed |",
        f"| Recall of known frauds, BLOCK only | {ci(pci['recall_known_frauds_block'])} |",
        f"| Amount recall | {ci(pci['amount_recall'])} |",
        f"| Net savings (${sav['review_cost_per_alert']:g} per alert, ${sav['false_block_cost']:g} per false block) | "
        f"{ci(pci['net_savings'], money)}; BLOCK-only {money(sav['block_only']['net'])} |",
        f"| Calibration (Platt a = {cal['platt']['a']:.3f}, b = {cal['platt']['b']:.3f}) | expected frauds "
        f"{cal['expected_frauds']:.1f} [{cal['expected_frauds_ci95'][0]:g}, {cal['expected_frauds_ci95'][1]:g}] vs "
        f"observed {cal['observed_frauds']}; Brier {cal['brier']:.5f} |",
    ]
    lf20 = summary_item(ab, "label_flip", "flip 20% of train frauds to 0")["lgbm"]["mean"]
    lf50 = summary_item(ab, "label_flip", "flip 50% of train frauds to 0")["lgbm"]["mean"]
    unb = summary_item(ab, "is_unbalance", "LightGBM is_unbalance=True")["lgbm"]["mean"]
    hour = summary_item(ab, "hour", "+ hour-of-day feature")["lgbm"]["mean"]
    smote = summary_item(ab, "smote", "SMOTE k=5 to 1:1")["lgbm"]["mean"]
    ref = summary_item(ab, "reference", "frozen config, all features (refit)")["lgbm"]["mean"]
    stress = (
        f"Post-hoc stress tests on ULB test (PR-AUC; not used for any choice): reference {f3(ref)}; one-sided label "
        f"flips of 20% / 50% of train frauds {f3(lf20)} / {f3(lf50)}; `is_unbalance` {f3(unb)}; + hour-of-day "
        f"feature {f3(hour)}; SMOTE {f3(smote)}."
    )
    return "\n".join([*rows, "", *rows2, "", stress, "", source("eval_ulb", "train_ulb", "ablate_ulb")]) + "\n"


def block_zenodo() -> str:
    ev, ab = load("eval_zenodo_v7"), load("ablate_zenodo_v7")
    rk, pol = ev["ranking"], ev["policy"]["metrics"]
    inc, arc = ev["incumbent"], ev["policy"]["alert_rate_check"]
    key = {it["name"]: it for it in ab["summary"]["key"]}
    drop8 = summary_item(ab, "drop_top", "drop top 8")
    first = ab["first_k_below_0.9"]
    lc1 = summary_item(ab, "learning_curve", "1 train fraud")
    lgb = load("train_zenodo_v7")["lgbm"]
    k_note = ""
    if lgb["k_at_cap"]:
        k_note = (f" (the {lgb['max_rounds']:,}-round cap: val AP {f3(lgb['chosen_val_ap_at_k_lgb_metric'])} at the cap, "
                  f"best {f3(lgb['chosen_best_val_ap'])}; reported, not tuned)")
    rev = pol["review"]
    rev_note = "all labelled legit; those labels are unverified" if rev["tp"] == 0 else f"{rev['tp']} known frauds"
    below = arc["observed_alerts"] < arc["expected_alerts"]
    tail = f"{'lower' if below else 'upper'}-tail Poisson p = {arc['p_lower'] if below else arc['p_upper']:.3f}"
    noise = {it["name"]: it for it in ab["summary"]["noise"]}

    def kv(name: str) -> str:
        it = key[name]
        return f"{f3(it['lgbm']['mean'])} / {f3(it['lr']['mean'])}"

    first_lg = first.get("lgbm") if isinstance(first, dict) else None
    first_lr = first.get("lr") if isinstance(first, dict) else None
    rows = [
        f"| Zenodo v7 test ({ev['n']:,} rows, {ev['known_frauds']} known frauds) | value |",
        "|---|---|",
        f"| PR-AUC LightGBM / LR / IsolationForest / Mahalanobis | {f3(rk['lgbm']['pr_auc']['point'])} / "
        f"{f3(rk['baseline_lr']['pr_auc']['point'])} / {f3(ev['unsupervised']['isolation_forest']['pr_auc'])} / "
        f"{f3(ev['unsupervised']['mahalanobis']['pr_auc'])} |",
        f"| Trees (k) | {ev['best_iteration']}{k_note} |",
        f"| Policy: BLOCK / REVIEW | {pol['block']['n']} ({pol['block']['tp']} known frauds) / {rev['n']} "
        f"({rev_note}) |",
        f"| Alerts vs val-expected | {arc['observed_alerts']} vs {arc['expected_alerts']:.1f} "
        f"({tail}) |",
        f"| Incumbent `fraud_probability` (agreement with logged labels, not a model comparison) | TP {inc['block_tp']}, "
        f"FP {inc['block_fp']}, FN {inc['block_fn']}; AP {f3(inc['pr_auc_fraud_probability'])} |",
        "",
        "| Stress suite (LightGBM / LR test PR-AUC; ranks from train only) | value |",
        "|---|---|",
        f"| Drop {{v12, v14, v17, amount}} | {kv('drop {v12, v14, v17, amount}')} |",
        f"| Drop the top 8 separating features | {f3(drop8['lgbm']['mean'])} / {f3(drop8['lr']['mean'])} |",
        f"| Drop the top 12 | {kv('drop top 12')} |",
        f"| First top-k drop below PR-AUC 0.9 (LightGBM / LR) | k = {first_lg} / {first_lr} |",
        f"| Gaussian noise, mean of {noise['noise 2 SD']['n']} seeds: 2 SD; 4 SD | "
        f"{f3(noise['noise 2 SD']['lgbm']['mean'])} / {f3(noise['noise 2 SD']['lr']['mean'])}; "
        f"{f3(noise['noise 4 SD']['lgbm']['mean'])} / {f3(noise['noise 4 SD']['lr']['mean'])} |",
        f"| Shuffled labels | {kv('shuffled labels')} |",
        f"| Trained on a single fraud (all {lc1['n']} choices) | LightGBM min {f3(lc1['lgbm']['min'])}, "
        f"LR min {f3(lc1['lr']['min'])} |",
    ]
    return "\n".join([*rows, "", source("eval_zenodo_v7", "ablate_zenodo_v7")]) + "\n"


def block_transfer() -> str:
    x = load("transfer")
    uz, zu, dc, sp = x["ulb_on_zenodo"], x["zenodo_on_ulb"], x["domain_classifier"], x["drift"]["score_psi"]
    at = x["drift"]["alert_rate_test"]["ulb_own_test"]["every_tx"]
    ood = x["ood_false_positives"]
    fs = x["feature_shift"]

    def psi(key: str) -> str:
        s = sp[key]["summary"]
        return f"p50 {s['p50']:.3f}, max {s['max']:.3f} over {s['n']} windows"

    ap_uz, ratio = uz["ranking"]["lgbm"]["pr_auc"], uz["ratio_to_expected"]
    rank_note = " (ranking carries over)" if ap_uz >= 0.95 else ""
    thr_note = ": thresholds do not transfer" if not 0.5 < ratio < 2.0 else ""
    first_alarm = sp["zenodo_through_ulb_test"]["first_alarm_n"]
    alarm_note = f"ALARM from n = {first_alarm}" if first_alarm else "no ALARM"

    rows = [
        "| Transfer and drift (frozen artifacts; offline) | value |",
        "|---|---|",
        f"| ULB model on Zenodo val+test: PR-AUC | {f3(ap_uz)}{rank_note} |",
        f"| ULB model on Zenodo: alerts per 1,000 (model only) | {uz['alerts']['model_only']['alerts_per_1000']:.2f} vs "
        f"{uz['policy']['expected_alerts_per_1000_val']:.2f} expected ({ratio:.1f}x) and "
        f"{uz['own_test_alerts_per_1000']:.2f} on ULB test ({uz['ratio_to_own_test']:.1f}x){thr_note} |",
        f"| Zenodo model on ULB test: PR-AUC LightGBM / LR | {f3(zu['ranking']['lgbm']['pr_auc'])} / "
        f"{f3(zu['ranking']['baseline_lr']['pr_auc'])} |",
        f"| Domain classifier ULB vs Zenodo, held-out ROC-AUC LightGBM / LR | {dc['lgbm']['roc_auc']:.4f} / "
        f"{dc['lr']['roc_auc']:.3f} |",
        f"| Features with PSI ≥ 0.25 (ULB → Zenodo) | {fs['n_psi_ge_0.25']} of {fs['n_features']} |",
        f"| Score PSI, 1,000-tx windows: ULB test through the ULB model | {psi('ulb_own_test')} |",
        f"| Score PSI: Zenodo test through the Zenodo model | {psi('zenodo_own_test')} |",
        f"| Score PSI: Zenodo test through the ULB model | {psi('zenodo_through_ulb_test')}; "
        f"{alarm_note} |",
        f"| Poisson alert-rate test on the ULB test stream | {at['alarms']} false alarms in {at['n_tests']:,} tests |",
        f"| OOD envelope false positives (val+test) | ULB {ood['ulb']['ood']} / {ood['ulb']['rows']:,}; Zenodo "
        f"{ood['zenodo_v7']['ood']} / {ood['zenodo_v7']['rows']:,} |",
    ]
    return "\n".join([*rows, "", source("transfer"), ""])


def block_realtime() -> str:
    r = load("run_ulb")
    lat, tgt, logged = r["latency"], r["targets_ms"], r["logged_response_time_ms"]
    c, p = r["counts"], r["parity"]

    def row(label: str, key: str, target: str) -> str:
        d = lat[key]
        n, covered = percentile_coverage(lat, key)
        seen = f"{n:,}" if covered >= n else f"{n:,} (percentiles: last {covered:,} only)"
        return f"| {label} | {seen} | {f3(d['p50'])} | {f3(d['p95'])} | {f3(d['p99'])} | {target} |"

    rows = [
        f"Recorded run `{r['run_id']}`: the ULB test window ({c['total']:,} transactions) replayed at max speed, one "
        f"POST /v1/score per transaction over loopback, with an SSE client and the oracle analyst attached. "
        f"Setup: {r['environment']['setup']}; {r['environment']['platform']}.",
        "",
        "| single-request latency, ms | n | p50 | p95 | p99 | target p95 |",
        "|---|---|---|---|---|---|",
        row("service time (handler entry → response ready)", "service_time_ms", f"≤ {tgt['service_p95']:g}"),
        row("server HTTP time (ASGI middleware)", "server_http_ms", f"≤ {tgt['server_http_p95']:g}"),
        row("loopback client time (httpx)", "client_loopback_ms", f"≤ {tgt['client_loopback_p95']:g}"),
        row("decision → SSE receipt (alert events)", "decision_to_sse_ms", f"≤ {tgt['decision_to_sse_p95']:g}"),
        f"| {logged['label']} | {logged['n']:,} | {logged['p50']:.0f} | {logged['p95']:.0f} | {logged['p99']:.0f} | - |",
    ]
    b = r.get("batch_pass") or {}
    am = b.get("amortized_service_time_ms_per_tx") or {}
    aud = r["audit"]
    fb = r["feedback"]["analyst_confirmed_precision"]
    dec = r["decisions"]
    if aud["ht_estimate_missed_frauds"] is None:
        pending = aud["n_audited"] - (aud.get("n_resolved") or 0)
        ht = f"no Horvitz-Thompson estimate ({pending} audits still unresolved); the true number of missed frauds is"
    else:
        ht = (f"Horvitz-Thompson estimate of missed frauds {aud['ht_estimate_missed_frauds']} (se {aud['ht_se']}) "
              "against the true")
    rest = [
        "",
        f"- **Not like for like.** The logged {logged['mean']:.0f} ms mean (p95 {logged['p95']:.0f} ms) is the "
        f"original system's {logged['label']}. Ours is one machine over loopback. Only single-request latency is "
        "compared with it.",
        f"- **Counts.** {c['statuses'].get('200', 0):,} of {c['total']:,} requests returned 200; "
        f"{c['scored_tx_rows']:,} scored_tx rows (writer flushed: {c['writer_flushed']}). Decisions: BLOCK "
        f"{dec.get('BLOCK', 0)}, REVIEW {dec.get('REVIEW', 0)}, ALLOW {dec.get('ALLOW', 0):,}. Alerts: "
        + ", ".join(f"{k} {v}" for k, v in sorted(r['alerts_by_kind'].items(), key=lambda kv: -kv[1])) + ".",
        f"- **Known frauds.** {c['frauds_alerted']} of {c['frauds_total']} alerted; {c['true_missed_frauds']} let "
        f"through as ALLOW. Analyst-confirmed precision (simulated/manual, here the oracle): {fb['value']:.3f} "
        f"({fb['confirmed']} of {fb['n']}).",
        f"- **Throughput.** {r['throughput']['tps']:,.0f} tx/s in single mode (client, server and writer share one "
        f"process). Batch pass: {b.get('throughput_tps', 0):,.0f} tx/s, amortized service time p50 "
        f"{f3(am.get('p50'))} ms per transaction.",
        f"- **Online = offline.** {p['n']:,} logged rows recomputed offline: max |diff| raw score "
        f"{p['max_abs_diff_raw_score']}, risk {p['max_abs_diff_risk']}; decision agreement {p['decision_agreement']}.",
        f"- **Audit sample.** {aud['n_audited']} audits in this run; {ht} {aud['true_missed_frauds']}. "
        "Too few audits to estimate anything: see the simulation below.",
    ]
    out = [*rows, *rest]
    srcs = ["run_ulb"]
    sim_path = METRICS / "audit_sampling.json"
    if sim_path.is_file():
        s = load("audit_sampling")
        u = s["datasets"]["ulb"]
        sim = u["simulation"]
        est, found = sim["estimate"], sim["found"]
        z = s["datasets"]["zenodo_v7"]
        out.append(
            f"- **Audit simulation.** Over {sim['n_runs']:,} run_ids on ULB test, the mean HT estimate is "
            f"{est['mean']:.1f} (Monte Carlo 95% interval {est['mean_ci95_monte_carlo'][0]:.1f} to "
            f"{est['mean_ci95_monte_carlo'][1]:.1f}) against the true {sim['true_missed']} missed known frauds; "
            f"a single run finds at least one fraud with probability {found['p_at_least_one']:.3f}. Expected audits "
            f"per run: ULB test {u['planning_check']['ulb_test_expected_audits']['observed']:.1f} "
            f"({u['planning_check']['ulb_test_audits_per_1000']['observed']:.2f} per 1,000), Zenodo test "
            f"{z['planning_check']['zenodo_v7_test_expected_audits']['observed']:.1f} "
            f"({z['planning_check']['zenodo_v7_test_audits_per_1000']['observed']:.2f} per 1,000)."
        )
        srcs.append("audit_sampling")
    return "\n".join([*out, "", source(*srcs), ""])


def block_audit_table() -> str:
    a = load("audit")

    def cell(text: str) -> str:
        return text.replace("|", "\\|").replace("\n", " ")

    rows = [
        "| # | README claim (section) | source | verdict | observed in the data |",
        "|---|---|---|---|---|",
    ]
    for c in a["claims"]:
        rows.append(f"| {c['id']} | {cell(c['claim'])} | {'+'.join(c['source'])} | {c['verdict']} | "
                    f"{cell(c['observed'])} |")
    v = a["summary"]["verdicts"]
    counts = ", ".join(f"{n} {k}" for k, n in v.items())
    return "\n".join([
        f"*{a['wording']}*",
        "",
        *rows,
        "",
        f"{a['summary']['n_claims']} claims: {counts}. {source('audit')}",
        "",
    ])


def block_audit_summary() -> str:
    a = load("audit")
    v, c = a["summary"]["verdicts"], a["checks"]
    ver, ext, mom = c["versions"], c["v5_extras"], c["moments"]["summary"]
    uni, lc = c["univariate_auc"], c["learning_curve"]["zenodo"]["curve"][0]
    r2, hz, hu = c["incumbent_r2"], c["hourly"]["zenodo"], c["hourly"]["ulb"]
    ip, lab, sp, nn = c["ip"]["v7"], c["labels"], c["ulb_split"], c["not_ulb_rows"]
    seps = sorted(((max(x, 1 - x), n) for n, x in zip(uni["inputs"], uni["zenodo_auc"])), reverse=True)[:3]
    zs, us = mom["zenodo_std_range"], mom["ulb_std_range"]
    bullets = [
        f"**Versions.** v5 and v7 hold the same {ver['v7_rows']:,} January-2026 rows (same ids"
        + ("; every numeric column identical" if ver["numeric_columns_identical"] else "; numeric columns DIFFER")
        + f"). v5 adds {ver['v5_extra_rows']} April-May demo-API "
        f"rows: {ext['paysim_layout']['n']} PaySim-layout rows and {ext['ulb_copies']['n']} rounded copies of ULB "
        "row 0. v7 is used for modeling; the 432 rows are a malformed-input test fixture.",
        f"**The variance profile is inconsistent with PCA.** The SDs of v1..v28 are flat at "
        f"{zs[0]:.2f}-{zs[1]:.2f}, where real PCA components shrink steadily (ULB: V1 {mom['ulb_v1_std']:.2f} down "
        f"to V28 {mom['ulb_v28_std']:.2f}). Max |skew| {mom['zenodo_max_abs_skew']:.2f} vs ULB "
        f"{mom['ulb_max_abs_skew']:.1f}; max excess kurtosis {mom['zenodo_max_kurtosis']:.1f} vs ULB "
        f"{mom['ulb_max_kurtosis']:.0f}.",
        "**Fraud is (near-)perfectly separable.** Each of " + ", ".join(n for _, n in seps[:-1])
        + f" and {seps[-1][1]} alone separates the classes with ROC-AUC ≥ "
        f"{math.floor(min(x for x, _ in seps) * 1e4) / 1e4:.4f} (as max(AUC, 1 - AUC))"
        + f". A logistic regression trained on a single fraud reaches test PR-AUC {lc['ap_min']:.3f} for every one "
        f"of the {lc['n_fits']} training frauds.",
        f"**The bundled \"CNN-LSTM\" score is barely predictable from the logged inputs.** Held-out R² of "
        f"`fraud_probability` is {r2['linear_29']:.3f} (linear) / {r2['lgbm_29']['r2_test']:.3f} (LightGBM).",
        f"**Flat hourly profile.** Hourly volume is flat (χ² p = {hz['volume_p']:.2f}, peak/trough "
        f"{hz['peak_to_trough']:.2f}) and the fraud rate has no hourly effect (p = {hz['fraud_rate_p']:.2f}); ULB has "
        f"a day/night cycle (peak/trough {hu['peak_to_trough']:.1f}).",
        f"**IP addresses.** All {ip['n_unique']:,} are distinct and none is anonymised as the README describes; "
        f"{ip['cannot_be_internet_source']:,} cannot be Internet source addresses (multicast, reserved, loopback).",
        f"**Counts of a 20% stratified ULB split, but not ULB rows.** {sp['zenodo_rows']:,} rows and "
        f"{sp['zenodo_frauds']} frauds equal a 20% stratified split of ULB exactly; yet "
        f"{nn['exact_match']['zenodo_rows_matching_a_ulb_row']} rows match a ULB row (median nearest-ULB distance "
        f"{nn['nearest_neighbour']['zenodo_to_ulb']['median']:.2f} vs {nn['nearest_neighbour']['ulb_to_other_ulb_rows']['median']:.2f} "
        "between ULB rows).",
        f"**Labels are biased and partly unverified.** The README says only BLOCKed transactions were reviewed and "
        f"ALLOWs were auto-labelled 0, yet {lab['fn']} ALLOW rows carry label 1. The BLOCK count equals the fraud "
        f"count ({lab['n_block']}), with {lab['fp']} false positives and {lab['fn']} false negatives. There are no customer, card or "
        "merchant ids, so per-entity features are impossible.",
    ]
    return "\n".join([
        f"`fraudrt audit` compares {a['summary']['n_claims']} README statements with the data: "
        f"{v.get('INCONSISTENT', 0)} inconsistent, {v.get('CONSISTENT', 0)} consistent, "
        f"{v.get('UNVERIFIABLE', 0)} not verifiable from the data (Table 1 in `reports/report_skeleton.md`).",
        "",
        *[f"- {b}" for b in bullets],
        "",
        f"*{a['wording']}* {source('audit')}",
        "",
    ])


BLOCKS: dict[str, Callable[[], str]] = {
    "ulb": block_ulb,
    "zenodo": block_zenodo,
    "transfer": block_transfer,
    "realtime": block_realtime,
    "audit_table": block_audit_table,
    "audit_summary": block_audit_summary,
}


def render(text: str) -> tuple[str, list[str]]:
    """Replace every generated block in ``text``; returns (new text, names of blocks found)."""
    found: list[str] = []

    def sub(m: re.Match) -> str:
        name = m.group("name")
        if name not in BLOCKS:
            raise SystemExit(f"unknown generated block {name!r}")
        found.append(name)
        return m.group(1) + BLOCKS[name]() + m.group(4)

    return MARK.sub(sub, text), found


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--block", choices=sorted(BLOCKS), help="print one block")
    ap.add_argument("--write", type=Path, action="append", default=[], help="rewrite the blocks in this file")
    ap.add_argument("--check", type=Path, action="append", default=[], help="exit 1 if this file is stale")
    args = ap.parse_args(argv)
    if not args.write and not args.check:
        for name in [args.block] if args.block else BLOCKS:
            print(f"<!-- {name} -->\n{BLOCKS[name]()}")
        return 0
    stale = 0
    for path in args.write + args.check:
        old = path.read_text()
        new, found = render(old)
        if path in args.write:
            if new != old:
                path.write_text(new)
            print(f"{path}: {len(found)} generated blocks ({', '.join(found) or 'none'}){' updated' if new != old else ''}")
        elif new != old:
            print(f"{path}: generated blocks are stale (run: make docs)")
            stale = 1
    return stale


if __name__ == "__main__":
    sys.exit(main())
