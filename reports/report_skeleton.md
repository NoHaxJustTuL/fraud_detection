# Report skeleton: realtime fraud alerting on the Zenodo inference-log dataset, benchmarked on ULB

This is a skeleton for you to write the report in your own words. It gives the structure, the facts with
pointers to where they come from, and the tables and figures to include. It is not finished prose. The numbers
in the generated blocks are copied from `reports/metrics/*.json` by `scripts/results_tables.py`. After
re-running the pipeline, run `make docs` to refresh them, then check your text against them. Write val metrics
as "in-sample to selection", recall as "recall of *known* frauds", and Zenodo results as "not evidence of
model quality".

## Wording rules for unverified sources

- **Attribute statements to the source.** Write "the README attributes 200-250 ms to synchronous MySQL
  writes", not that the system took that long.
- **The 372 ms label.** Label it everywhere as "logged response_time_ms (includes network/DB; provenance
  unverified)". Compare it only with our single-request latency, and say that the two are not like for like.
- **Audit findings.** Write "observed properties inconsistent with ...; we don't claim to know how the data
  was produced". Never write "fake", "fabricated" or "fraudulent data".
- **Two names for the score.** The README calls the bundled score a "CNN-LSTM" output. Call it "the
  incumbent's logged `fraud_probability`", because nothing in the data shows which model produced it.
- **Simulated labels.** Oracle resolutions are simulated labels (actor = oracle), not analyst judgements.

## 1. Introduction

- Motivation: card and online-banking fraud, realtime decisions, and the cost of false alarms vs misses.
- What was asked: a fraud model for the Zenodo dataset that raises realtime alerts.
- What the audit changed: the data's observed properties (section 3) mean that a Zenodo-only evaluation
  cannot tell models apart. This is why ULB was added.
- Contributions, as a list:
  - the audit;
  - honest evaluation on two datasets with one pipeline;
  - a low-latency scoring service with an ALLOW/REVIEW/BLOCK policy;
  - a live dashboard with feedback, an audit sample and drift monitoring;
  - a repo that rebuilds from its own files (`make clean-check`; the last run's result is in the README,
    section Reproducibility).
- Report roadmap.

## 2. Background

- **PR vs ROC under heavy imbalance.** ULB fraud rate 0.17%. On ULB test, ROC-AUC is 0.95-0.98 for models
  whose PR-AUC ranges from 0.04 (unsupervised) to 0.80 (LightGBM): `eval_ulb.json` → `ranking`,
  `unsupervised`. Cite Saito & Rehmsmeier 2015. PR-AUC (average precision) is the primary metric.
- **The ULB benchmark:** 284,807 European card transactions over two days, 492 frauds, PCA-anonymised
  V1..V28 plus Time and Amount. Cite Dal Pozzolo et al. 2015 and 2014.
- **Gradient-boosted trees (LightGBM; Ke et al. 2017),** Platt calibration (Platt 1999) and TreeSHAP
  explanations (Lundberg et al. 2020).
- **Label bias in fraud data.** Labels exist only where someone looked. Inverse-probability (Horvitz-Thompson)
  estimation from a random audit sample corrects this in expectation. Cite Horvitz & Thompson 1952 and the
  Fraud Detection Handbook (Le Borgne et al.).
- **Drift monitoring:** the population stability index (PSI) over score windows, and a Poisson alert-rate test.

## 3. Data

### 3.1 Zenodo provenance

- **The two records.**
  - v5 (record 20359708) is the version originally linked: *A Production-Collected ...*
  - v7 (record 21511985) was retitled *A Deployment-Derived ... Inference-Log Dataset ...*
  - The concept DOI is 10.5281/zenodo.20030064. The authors' surname is spelled differently in the two
    versions (see the citations).
- **v5 ≡ v7 on the January rows**, plus 432 April-May demo-API rows in v5.
  - Source: `reports/metrics/audit.json` → `checks.versions`, `checks.v5_extras`.
  - The 432 rows became the malformed-input fixture `tests/fixtures/zenodo_v5_extras.csv`.
- **Columns:** the 30 inputs; the incumbent's logged outputs (`fraud_probability`, `risk_level`, `confidence`,
  `recommendation`, `response_time_ms`); timestamp; IP. Only `v1..v28, amount` reach the features
  (allow-list).

### 3.2 Audit: README claims vs observed data (Table 1)

Table 1 (from `reports/metrics/audit.json`; regenerate with `make docs`):

<!-- BEGIN generated:audit_table -->
*Each row compares a README statement with properties observed in the data. 'INCONSISTENT' means the observed properties are inconsistent with the statement; we don't claim to know how the data was produced.*

| # | README claim (section) | source | verdict | observed in the data |
|---|---|---|---|---|
| C01 | 56,962 records logged over 31 days (1-31 Jan 2026), 39 columns, 98 frauds / 56,864 legit (0.172%), ~1,837 per day (Dataset overview) | v7 | CONSISTENT | v7: 56,962 rows x 39 columns; 98 frauds / 56,864 legit (0.172%); 2026-01-01 00:02:00 to 2026-01-31 23:59:59 UTC over 31 days, 1,837.5 rows/day (daily 1,753-1,912, within 4.9% of the README's approximate daily table) |
| C02 | The v5 deposit is the same 56,962-row January table with 38 columns (as listed, incl. response_time_ms) (v5 Dataset overview; Column descriptions) | v5 | INCONSISTENT | v5 file: 57,394 rows x 40 columns (adds id, test_date; lacks response_time_ms); the README header says 38 columns but lists 39 names. 432 extra rows dated 2026-04-09 to 2026-05-01: 423 PaySim-style rows and 9 copies of ULB row 0 rounded to 2 decimals (9 of 9 labelled fraud; the ULB row's Class is 0); risk_level has an undocumented CRITICAL level (23 January rows; HIGH in v7) |
| C03 | transaction_id is a unique 8-character hexadecimal identifier (Column descriptions; Duplicate check report) | v5+v7 | INCONSISTENT | 56,962 unique ids (0 duplicates), but none is 8-character hex (0); lengths 15 characters: 56,962; 56,962 are 'TXN' + 12 upper-case alphanumerics |
| C04 | time_value ranges 0-172,792: seconds elapsed from the first transaction (ULB convention) (Column descriptions) | v5+v7 | INCONSISTENT | time_value is a Unix epoch: 1,767,225,720-1,769,903,999 (2026-01-01 00:02:00 to 2026-01-31 23:59:59 UTC), equal to the timestamp column (v7 to the minute in 56,962 rows, v5 to the second in 56,962); 0-172,792 is exactly ULB's Time range 0-172,792; v7's timestamp is written 'M/D/YYYY H:MM', not 'YYYY-MM-DD HH:MM:SS' |
| C05 | amount ranges 0.01-25,691.16 USD, median 49.88, mean 134.27, SD 312.84 (Column descriptions; Descriptive statistics) | v5+v7 | INCONSISTENT | min 0.02, max 149,081.06, median 33.14, mean 212.55, SD 1,792.27 (README 0.01-25,691.16, median 49.88, mean 134.27, SD 312.84); the README maximum equals ULB's maximum Amount (25,691.16); fraud median 15,121.88 vs legit 32.99 |
| C06 | V1-V28 are PCA-transformed features with the same PCA structure as the ULB benchmark (Column descriptions; Usage note 5 (Feature origin)) | v5+v7 | INCONSISTENT | SDs of v1..v28 are flat at 1.17-1.24 (legit rows 1.163-1.175), not decreasing with the component index (Spearman -0.24) as PCA components do (ULB V1 1.96 down to V28 0.33, Spearman -1.00); max \|skew\| 0.90 vs ULB 11.2; max excess kurtosis 7.8 vs ULB 933 |
| C07 | No records were copied or replayed from the ULB dataset; only the schema is compatible (Usage note 5 (Feature origin)) | v5+v7 | CONSISTENT | 0 of 56,962 rows equal a ULB row at 2-decimal rounding (positive control: 9 v5 copies of ULB row 0 match); nearest-ULB-row distance (sample 5,000) min 2.64, median 4.81 vs ULB-to-ULB median 0.63; yet the counts equal a 20% stratified ULB split (56,962 / 98). In v5, 9 April-May rows are rounded copies of ULB row 0 (see C02) |
| C08 | Only BLOCK-flagged transactions were manually reviewed; ALLOWs were automatically labelled is_fraud = 0 (Column descriptions (is_fraud: VERIFICATION BIAS)) | v5+v7 | INCONSISTENT | 11 ALLOW rows carry is_fraud = 1, which cannot happen if ALLOWs were auto-labelled 0 (usage note 4 calls them 'confirmed false negatives'); 11 of 98 BLOCK rows are labelled 0; BLOCK count 98 vs fraud count 98 (FP = 11, FN = 11): the BLOCK count equals the fraud count exactly, with FP = FN = 11 |
| C09 | 12 confirmed false negatives (is_fraud = 1 despite ALLOW), fraud_probability 0.30-0.42 (Usage note 4 (False negative risk)) | v5+v7 | INCONSISTENT | 11 false negatives (ALLOW, is_fraud = 1) with fraud_probability 0.13-0.41; 3 lie in 0.30-0.42 |
| C10 | recommendation is BLOCK iff fraud_probability > 0.43 (else ALLOW); HIGH risk is always BLOCK (Column descriptions (recommendation); Decision threshold logic) | v5+v7 | CONSISTENT | 0 violations: BLOCK rows have fraud_probability 0.44-0.97 (98), ALLOW rows 0.00-0.41 (56,864); HIGH -> BLOCK 73/73; the cut gives BLOCK count = fraud count = 98 with FP = 11, FN = 11. This verdict covers v7 (and v5's January rows) only: 423 of v5's 432 extra rows carry a recommendation that is neither BLOCK nor ALLOW, with fraud_probability up to 68.41 |
| C11 | risk_level bands: LOW p < 0.30, MEDIUM 0.30-0.43, HIGH p > 0.43 (Column descriptions (risk_level); Decision threshold logic) | v5+v7 | INCONSISTENT | observed fraud_probability by level: LOW 0.00-0.41 (n = 56,864), MEDIUM 0.44-0.58 (n = 25), HIGH 0.60-0.97 (n = 73); 12,672 LOW rows have p >= 0.30 and all 12,672 rows with p in 0.30-0.43 are LOW |
| C12 | MEDIUM risk is always ALLOW; no MEDIUM-risk transaction is BLOCKed (Column descriptions; Decision threshold logic) | v5+v7 | INCONSISTENT | 25 of 25 MEDIUM rows are BLOCK (none is ALLOW): MEDIUM is BLOCK, not ALLOW |
| C13 | fraud_probability ranges 0.000-1.000 with mean 0.043, SD 0.142, median 0.008 (Column descriptions; Descriptive statistics) | v5+v7 | INCONSISTENT | range 0.00-0.97 (86 distinct 2-decimal values), mean 0.191, SD 0.111, median 0.190 (README mean 0.043, SD 0.142, median 0.008); the 56,853 legit ALLOW scores are near-uniform on 0.00-0.38 (interior 0.01 bins hold 1,417-1,582 rows, chi^2 vs uniform p = 0.81) |
| C14 | fraud_probability is the raw sigmoid output of the CNN-LSTM applied to the 30 posted inputs (Column descriptions; System architecture summary) | v5+v7 | INCONSISTENT | fraud_probability is barely predictable from the logged inputs: held-out R^2 0.013 (linear) / 0.027 (LightGBM) on the 29 inputs, 0.026 with time_value; legit rows only -0.001 / -0.001; the label alone gives 0.033. Inconsistent with a deterministic score of these inputs unless the model used inputs or state that were not logged |
| C15 | confidence = \|fraud_probability - 0.43\| / 0.57 x 100, range 0-100, mean 11.8, SD 19.4, median 4.3 (Column descriptions; Descriptive statistics) | v5+v7 | INCONSISTENT | confidence ranges 0.60-0.99 (38 distinct values), mean 0.920, SD 0.041, median 0.92 (README mean 11.8, SD 19.4, median 4.3); the formula reproduces 0 of 56,962 rows (1 even on a 0-1 scale); corr(confidence, \|p - 0.43\|) = +0.006 |
| C16 | response_time_ms: integer 42-893 ms, mean 372, median 371, SD 47; p5 ~48, p25 ~350, p75 ~395, p95 ~450, p99 ~650 (Column descriptions; Descriptive statistics (response time percentiles)) | v5+v7 | INCONSISTENT | v7: range 42-893, mean 372.0, median 372, SD 47.2 (match); percentiles p5 295, p25 341, p75 404, p95 449, p99 480; p5 295 vs README ~48, p99 480 vs README ~650 do not match; 1 missing value(s); the column is absent in v5 (whose README describes it); provenance unverified |
| C17 | No column contains any missing value (Missing value report) | v5+v7 | INCONSISTENT | v7 has 1 missing value(s) (response_time_ms 1); v5 January rows 0; v5 extra rows: test_date 432 |
| C18 | IP addresses are anonymised: last octet replaced by 0 (Column descriptions (ip_address); Ethics and privacy) | v5+v7 | INCONSISTENT | 56,962 valid IPv4 addresses, 56,962 distinct; 0 end in .0 and 0 contain a mask character, so none is anonymised as described; 7,495 cannot be Internet source addresses (multicast 3,627, reserved 3,629, loopback 239, 0/8 0); addresses are counted, never written out |
| C19 | Rows are live-logged API submissions by members of the public and the authors to a demo interface (Dataset overview (Nature of deployment)) | v5+v7 | UNVERIFIABLE | not verifiable from the data. Observed: hourly volume is flat (chi^2 p = 0.14, peak/trough 1.09) vs ULB's day/night cycle (p < 0.0001, 8.0x); no hourly fraud-rate effect (p = 0.55; ULB p < 0.0001); daily counts are Poisson-like (dispersion 1.12); all 56,962 source IPs are distinct, while v5's 432 April-May demo rows come from 3 IPs. These properties are atypical of human-submitted traffic; we don't claim to know how the data was produced |

19 claims: 3 CONSISTENT, 15 INCONSISTENT, 1 UNVERIFIABLE. Source: `reports/metrics/audit.json`.
<!-- END generated:audit_table -->

Supporting checks to describe, with their figures:

| check | source in `audit.json` | figure |
|---|---|---|
| std / skew / kurtosis profile vs ULB (flat SDs, inconsistent with PCA) | `checks.moments` | `reports/figures/audit_moment_profile.png` |
| class mean shifts (17 inputs shift by > 1 SD) | `checks.class_shift` | `reports/figures/audit_class_shift.png` |
| univariate AUCs (single features separate the classes) | `checks.univariate_auc` | `reports/figures/audit_univariate_auc.png` |
| learning curve from a single training fraud | `checks.learning_curve` | `reports/figures/audit_learning_curve.png` |
| incumbent score: R² from the inputs; near-uniform legit scores | `checks.incumbent_r2`, `checks.incumbent_score` | `reports/figures/audit_incumbent_score.png` |
| flat hourly volume, no hourly fraud-rate effect, vs ULB's cycle | `checks.hourly` | `reports/figures/audit_hourly.png` |
| unique, non-anonymised IPs (counted, never written out) | `checks.ip` | - |
| counts equal a 20% stratified ULB split, but no row is a ULB row | `checks.ulb_split`, `checks.not_ulb_rows` | - |
| labels: BLOCK count = fraud count, FP = FN, ALLOW rows labelled fraud | `checks.labels` | - |

- Close the section with the factual wording sentence. Consider sharing Table 1 with the dataset authors.
  Their contact is in the README.

### 3.3 Why ULB was added

- Zenodo cannot rank models: every method reaches test PR-AUC 1.000 (section 6.3).
- ULB is real, has the same schema, and is the standard benchmark.
- Same code, one model per dataset. The transfer experiments (section 6.2) connect the two.

### 3.4 Canonical frame and splits

- **Canonical frame:** `transaction_id, event_time, amount, v1..v28, label`. ULB `event_time = 1377993600
  + Time` is a nominal anchor. Zenodo is stably re-sorted, because the file is newest-first with 562 tied
  times. Details in `data/README.md`.
- **Time splits:** a table with the counts from `data/README.md` (ULB 0-33 / 33-40 / 40-48 h; Zenodo
  Jan 1-17 / 18-24 / 25-31).

## 4. Methods

- **Protocol (say this explicitly).**
  - Every choice uses train/val only: features, grid configuration, iteration k, Platt parameters,
    thresholds and audit rates.
  - Val metrics are in-sample to selection.
  - Test is scored once per dataset after the artifact is frozen, and nothing flows back.
  - Planning did look at the ULB test window (e.g. the hour-feature check): state this.
- **Features:** 29 (`v1..v28 + log1p(amount)`), built by one shared `build_features()` online and offline.
  - Leakage guard: an allow-list, a forbidden set asserted disjoint from it, and an invariance test
    (`fraud_probability = label` leaves the features bit-identical).
  - No time/hour feature: the + hour ablation gives no gain (`reports/metrics/ablate_ulb.json`). No entity
    features: none exist.
- **Baseline:** StandardScaler + logistic regression, grid C × class_weight, picked by val AP.
  Source: `reports/metrics/train_<ds>.json` → `baseline_lr`.
- **LightGBM:** fixed parameters (`train_ulb.json` → `lgbm.base_params`) and a 12-point grid
  (num_leaves × min_data_in_leaf × scale_pos_weight).
  - Config rule: within 0.002 of the best val AP, take the smallest num_leaves, then the highest val AP.
  - Iteration rule: the lowest val log-loss among iterations within 0.002 of the best val AP.
  - Slice to k trees before computing anything. Explain why plain early stopping fails here.
  - Figures: `reports/figures/model_ulb_iterations.png`, `model_zenodo_v7_iterations.png`.
- **Imbalance:** no resampling; `scale_pos_weight` comes from the grid. `is_unbalance` and SMOTE appear as
  ablations only.
- **Calibration:** Platt on val raw scores. Isotonic is rejected (it overfits 55 val frauds). Show a
  reliability table with expected vs observed counts and a Poisson CI, plus Brier and log-loss.
  Figure: `reports/figures/model_ulb_reliability.png`.
- **Alert policy** (`fit_policy`, fitted on val):
  - K\* is the largest cut with running-minimum precision ≥ 0.9 and at least 10 TP, snapped to its last true
    positive.
  - R = floor(n_val/1000) review slots.
  - OOD escalates ALLOW to REVIEW.
  - `expected_alerts_per_1000` counts MODEL + OOD alerts only.
  - Figure: `reports/figures/nb03_policy_sweep.png`.
- **Evaluation:**
  - PR-AUC (primary) and ROC-AUC.
  - An oracle recall at precision ≥ 0.9, labelled as an oracle metric.
  - Policy metrics by tier, and the cost model ($5 per alert, $10 per false block) with its sensitivity table.
  - Bootstrap 95% CIs (B = 1,000). Policy CIs are conditional on the thresholds. A paired bootstrap for
    LightGBM − LR.
- **Explanations:** exact TreeSHAP via `pred_contrib`. The top-3 positive contributions are phrased against
  legitimate-training percentiles, for flagged rows only.
- **Experiments:** transfer (cross-scoring, PSI/KS per feature, domain classifier); the Zenodo stress suite;
  the ULB label-flip test; unsupervised baselines (reported only).

## 5. System design

- **Architecture diagram:** copy it from `README.md` (Architecture), or redraw it.
- **Design decisions to justify:**
  - one process and one worker, with the event loop owning all state (no locks);
  - scoring that is synchronous and await-free, so each request is atomic;
  - the DbWriter thread with group commit, failing closed with 503;
  - SSE rather than WebSockets;
  - per-run idempotency with a DB UNIQUE backstop.
- **Input layers:** strict pydantic → 422 with sanitised errors (a NaN never gives 500); then the OOD guard
  (RANGE, ZERO_PADDED) → scored but escalated to ≥ REVIEW. Show the v5 fixture behaviour as evidence:
  `examples/*.json` and the fixture tests.
- **Alerts and feedback:**
  - the state machine NEW → ACKNOWLEDGED → CONFIRMED_FRAUD | FALSE_POSITIVE, with its resolve rules (README,
    API reference);
  - one feedback row per resolved alert;
  - feedback export columns `label_source`, `actor`, `sampling_weight`, and its rules
    (`fraudrt feedback export --help`).
- **Audit sample:**
  - a deterministic hash over ALLOW traffic, a near-miss stratum, and a Horvitz-Thompson estimate with a
    Clopper-Pearson bound;
  - honest scope: at demo rates it shows the mechanism and removes the bias in expectation, but cannot
    estimate anything (section 6.4);
  - audit workload is budgeted separately from REVIEW capacity.
- **Monitoring:**
  - latency histograms (single requests, and batch amortized per transaction);
  - score PSI vs the val reference (ALARM ≥ 0.25 at n ≥ 200);
  - a Poisson alert-rate test, an OOD-rate banner, and a MODEL_MISMATCH banner.
- **Dashboard:** `reports/figures/dashboard.png`, `dashboard_detail.png`, `dashboard_drift.png`.
- **Shutdown and robustness:** graceful Ctrl-C ≤ 3 s, the writer drains, and SSE streams close.

## 6. Results

### 6.1 ULB

- Tables: copy the ULB tables from `README.md` → Results, or regenerate them with
  `python scripts/results_tables.py --block ulb`. Source: `reports/metrics/eval_ulb.json`, `train_ulb.json`,
  `ablate_ulb.json`.
- Figures: `reports/figures/model_ulb_pr.png`, `model_ulb_reliability.png`, `nb03_policy_sweep.png`,
  `ablate_ulb_summary.png`.
- Points to make:
  - LightGBM vs LR: numerically better on PR-AUC, not statistically established (the paired CI includes 0). On
    ROC-AUC the two are level: report both.
  - Random CV is optimistic vs the time split.
  - Unsupervised models are far behind.
  - Calibration: expected vs observed fraud counts.
  - Policy: BLOCK precision, recall of known frauds, missed frauds, cost and savings with the sensitivity
    table (`eval_ulb.json` → `policy.metrics.cost_sensitivity`).
  - Global mean |SHAP| (`explanations.global_mean_abs_shap`).

### 6.2 Transfer and drift

- Table: `python scripts/results_tables.py --block transfer`. Source: `reports/metrics/transfer.json`.
- Figures: `reports/figures/transfer_feature_shift.png`, `transfer_score_psi.png`, `transfer_alert_rates.png`,
  `nb03_transfer_scores.png`.
- Points to make:
  - The ranking carries over, but the thresholds do not (alert rate vs expected).
  - The domain classifier separates the datasets.
  - Score PSI: a clean signal (ALARM within 200 transactions), while raw-feature PSI is informational only.
  - Zero Poisson false alarms on ULB test.
  - OOD false-positive rates.

### 6.3 Zenodo: not evidence of model quality

- Table: `python scripts/results_tables.py --block zenodo`. Source: `reports/metrics/eval_zenodo_v7.json`,
  `ablate_zenodo_v7.json`.
- Figures: `reports/figures/model_zenodo_v7_pr.png`, `nb02_test_scores.png`, `ablate_zenodo_v7_summary.png`,
  `ablate_zenodo_v7_drop_top.png`, `ablate_zenodo_v7_noise.png`, `ablate_zenodo_v7_learning_curve.png`.
- Points to make:
  - Every method reaches 1.000, even trained on one fraud. PR-AUC stays at 1.000 with the top 9 separating
    features dropped, and falls below 0.9 only from the top 11 (LightGBM) or 12 (LR): `ablate_zenodo_v7.json`
    → `summary.drop_top`, `first_k_below_0.9`. The iteration rule runs to the 1,500-round cap.
  - The incumbent comparison is agreement with logged labels, not a model comparison: according to the dataset's
    README, the labels came from reviewing the incumbent's BLOCKs (but see claim C08 in Table 1).
  - The test alert count is below the val-expected rate.

### 6.4 Realtime

- Table: `python scripts/results_tables.py --block realtime`. Source: `reports/metrics/run_ulb.json`,
  `audit_sampling.json`.
- Notebook: `notebooks/04_realtime_evaluation.ipynb`.
- Figures: `reports/figures/nb04_latency.png`, `nb04_throughput.png`, `nb04_alerts_per_hour.png`,
  `realtime_audit_power.png`, `realtime_audit_simulation.png`.
- Points to make:
  - Latency vs the targets (service p95 ≤ 2 ms, server HTTP ≤ 5 ms, loopback client ≤ 10 ms,
    decision → dashboard ≤ 50 ms).
  - Latency vs the logged 372 ms, with its label and the not-like-for-like caveat.
  - Throughput in single and batch mode.
  - Online = offline parity (max |diff| 0).
  - Analyst-confirmed precision (simulated/manual).
  - The audit: this run's HT estimate vs the true missed count, then the power table and the 10,000-run_id
    simulation (unbiased in expectation, useless per run at these rates).
- The demo rehearsal observations are in `docs/DEMO.md`. These are informal, not results.

## 7. Limitations

- No entity features (no customer, card or merchant ids).
- The Zenodo data looks synthetic. Use the factual wording, and point to Table 1.
- Label bias: according to the dataset's README, Zenodo labels come from reviewing the incumbent's BLOCKs, so
  ALLOW labels are largely unverified. Attribute this to the README: 11 ALLOW rows carry label 1 (claim C08).
- 77 ULB test frauds in one 8-hour evening window, so the CIs are wide.
- The ULB test window was seen during planning.
- Feedback is simulated (oracle).
- The grouped cross-validation check in the plan's cut-list (item 7) was cut: only the time split and a random
  5-fold optimism check exist.
- A single process, on one machine, over loopback.

## 8. Ethics

Prompts. Answer them in your own words:

- **Criticising a published dataset.** How did you keep the audit factual and fair to the authors? Did you
  contact them? What would change your conclusions?
- **Privacy.** The Zenodo files contain 56,962 IP addresses that are not anonymised as described. How did
  the project handle them? (They were dropped on load, only counted, never written out, and the raw data is
  never committed.) What does that imply for redistributing the data?
- **Harm from errors.** False positives block legitimate customers, and false negatives cost money. Who bears
  each? How do the policy (a precision target for BLOCK, a REVIEW queue) and the cost model reflect that?
- **Feedback loops and label bias.** A model trained on its own alerts' outcomes reinforces its blind spots.
  How do the audit sample and the export rules mitigate this?
- **Explanations.** Reason codes shown to analysts can be over-trusted. What are their limits (they are
  model attributions, not causes)?
- **Fairness.** No demographic attributes exist here, so fairness cannot be measured. What would be needed?
- **Licences and attribution:** CC BY 4.0 (Zenodo), ODbL/DbCL (ULB).

## 9. Future work

- A challenger model trained on feedback under the export's rules:
  - only AUDIT rows weighted 1/π are unbiased;
  - ALERT_REVIEW labels are model-selected;
  - feedback from a window never trains a model evaluated on that window.
- Entity features (velocity, per-card history), given data that has entity ids.
- A larger and more recent real test set. Multiple ULB-like windows would narrow the CIs.
- Scaling out: multiple workers or hosts with shared state (idempotency store, monitor), and a real message
  bus.
- Online calibration and threshold monitoring, with alert-rate-driven recalibration.

## Citations

- **Modeling data:** Fatah & Rashid (2026), *A Deployment-Derived Online Banking Fraud Detection Inference-Log
  Dataset from a Live Cloud-Based Deep Learning System*, Zenodo, doi:10.5281/zenodo.21511985.
- **Fixture and the v5 ≡ v7 proof only:** Fatah & Rashed (2026), *A Production-Collected Online Banking
  Fraud Detection Dataset from a Live Cloud-Based Deep Learning System*, doi:10.5281/zenodo.20359708.
  Concept DOI 10.5281/zenodo.20030064; CC BY 4.0. The surname is spelled differently in the two versions.
- **Literature:**
  - Dal Pozzolo, A., Caelen, O., Johnson, R. A., & Bontempi, G. (2015). Calibrating Probability with Undersampling
    for Unbalanced Classification. *2015 IEEE Symposium Series on Computational Intelligence*, 159-166.
    doi:10.1109/SSCI.2015.33.
  - Dal Pozzolo, A., Caelen, O., Le Borgne, Y.-A., Waterschoot, S., & Bontempi, G. (2014). Learned lessons in credit
    card fraud detection from a practitioner perspective. *Expert Systems with Applications*, 41(10), 4915-4928.
    doi:10.1016/j.eswa.2014.02.026.
  - Saito, T., & Rehmsmeier, M. (2015). The Precision-Recall Plot Is More Informative than the ROC Plot When
    Evaluating Binary Classifiers on Imbalanced Datasets. *PLOS ONE*, 10(3), e0118432.
    doi:10.1371/journal.pone.0118432.
  - Lundberg, S. M., Erion, G., Chen, H., et al. (2020). From local explanations to global understanding with
    explainable AI for trees. *Nature Machine Intelligence*, 2(1), 56-67. doi:10.1038/s42256-019-0138-9.
  - Ke, G., Meng, Q., Finley, T., Wang, T., Chen, W., Ma, W., Ye, Q., & Liu, T.-Y. (2017). LightGBM: A Highly
    Efficient Gradient Boosting Decision Tree. *Advances in Neural Information Processing Systems*, 30.
  - Platt, J. (1999). Probabilistic Outputs for Support Vector Machines and Comparisons to Regularized Likelihood
    Methods. In *Advances in Large Margin Classifiers*, MIT Press, 61-74. The publisher's record gives the year 2000
    and the chapter title "Probabilities for SV Machines": doi:10.7551/mitpress/1113.003.0008.
  - Horvitz, D. G., & Thompson, D. J. (1952). A Generalization of Sampling Without Replacement from a Finite
    Universe. *Journal of the American Statistical Association*, 47(260), 663-685.
    doi:10.1080/01621459.1952.10483446.
  - Le Borgne, Y.-A., Siblini, W., Lebichot, B., & Bontempi, G. (2022). *Reproducible Machine Learning for Credit
    Card Fraud Detection - Practical Handbook*. Université Libre de Bruxelles.
    https://github.com/Fraud-Detection-Handbook/fraud-detection-handbook
- **ULB licence:** ODbL / DbCL (Kaggle).

The literature details were checked against Crossref, the NeurIPS proceedings and the handbook's own citation
record. Convert them to your course's citation style, and read each source before you cite it.

## AI-assistance statement

*Placeholder: add one per your course policy.* Say which tools were used, for what (code, analysis,
text), and how you checked the output.
