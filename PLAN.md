# Plan: Realtime fraud-alert system for the Zenodo dataset, with the ULB benchmark

## Context

You want a fraud detection model for the Zenodo dataset *"A Production-Collected Online Banking Fraud Detection Dataset from a Live Cloud-Based Deep Learning System"* (record 20359708, the version you linked), and you want it to raise **realtime alerts**. The project folder `/Users/tul/Documents/university/third-year/fraud_detection` is empty and not a git repo; it was renamed from `fruad_detection` during planning. This is a third-year university project.

**I audited the data first. What it shows changes the approach:**
- **Versions.** v5 (your link) and the latest v7 hold the **same 56,962 January-2026 rows**: same IDs, labels and values.
  - v7 is record 21511985, retitled *"A Deployment-Derived Online Banking Fraud Detection Inference-Log Dataset from a Live Cloud-Based Deep Learning System"*.
  - v5 also has 432 April–May demo-API rows: 423 PaySim-layout rows and 9 rounded copies of ULB row 0.
  - v7 is canonical. The 432 rows become a malformed-input test fixture.
- **The January data looks synthetic, and fraud is trivially separable.**
  - All 28 "PCA" features have a flat standard deviation of 1.17–1.24, where real PCA components shrink steadily (ULB: V1 1.96 down to V28 0.33).
  - v12, v14 or v17 alone gives AUC = 1.000. Every model scores PR-AUC 1.000, including one trained on a single fraud.
  - The bundled "CNN-LSTM" `fraud_probability` cannot be predicted from the inputs (R² ≈ 0.02).
  - Hourly volume is flat (χ² p = 0.14), and the fraud rate shows no hourly effect (χ² p = 0.55). All 56,962 IPs are unique and none are anonymised.
  - It has exactly the row and fraud counts of a 20% stratified ULB split, but the rows themselves are not ULB rows.
  - The README contradicts the data in about 12 places.
- **Labels are biased.** The README says only BLOCKed transactions were reviewed and ALLOWs were auto-labelled 0, yet 11 ALLOW rows carry label 1.
  - Labels on ALLOW rows are therefore largely unverified.
  - The BLOCK count equals the fraud count (98), with FP = FN = 11.
  - There are no customer, card or merchant IDs, so per-entity velocity features are impossible.

**Your decisions:**
- **Zenodo + ULB.** Build on Zenodo, and also train and evaluate on the real ULB credit-card data (284,807 rows, 492 frauds, the same 30-feature schema) so the model results mean something. The audit gets written up.
- **Local streaming demo,** with no Docker or broker.
- **Alerts on a live web dashboard,** with Confirm / False-alarm feedback.
- **Deliverable:** a code repo plus notebooks.

**Intended outcome:** a reproducible repo that:
1. Documents the audit.
2. Trains and evaluates models honestly on both datasets.
3. Serves a low-latency scoring API with an ALLOW/REVIEW/BLOCK policy.
4. Demos realtime alerting with analyst feedback and drift monitoring.

## What planning experiments established
These were read-only, in-memory runs in `ml-env`, which has the pip LightGBM wheel. Independent reviewers reproduced the key numbers. The code regenerates every number in the new environment, and small build differences are expected (see Environment).

| Question | Result |
|---|---|
| Can Zenodo tell models apart? | **No.** LR, LightGBM, IsolationForest, Mahalanobis, and LR trained on one fraud all reach test PR-AUC 1.000. It stays ≥ 0.96 after dropping the top 8 separating features and only falls below 0.9 after dropping 12. |
| ULB, time split | LightGBM test PR-AUC **0.80 [95% CI 0.72–0.88]** (858 trees), ROC 0.98. Balanced LR scores 0.75. The paired-bootstrap ΔAP is +0.05 with CI [−0.011, 0.123]: **numerically better, not statistically established**. Unsupervised models ≈ 0.04. Random 5-fold CV is optimistic (0.86). |
| Transfer | The ULB model ranks Zenodo perfectly, but alerts on 5.42‰ against its expected 1.76‰: about 3×, or 2.8× its ULB test rate. Thresholds don't transfer. Zenodo → ULB: AP 0.72 (LightGBM) / 0.76 (LR). A domain classifier separates the datasets with ROC 0.9997. |
| Drift signal | Score PSI over 1,000-transaction windows: ULB's own test stream p50 0.025, max 0.087; Zenodo's own ≤ 0.007. Zenodo through the ULB model ≈ 0.79, and already 0.64–0.88 after 100–500 transactions: a clean ALARM demo. The Poisson alert-rate test gives 0 false alarms on the ULB test stream. Raw-feature PSI on ULB exceeds 0.25 in every window (time of day), so it is informational only. |
| OOD envelope false positives | ULB val+test 1/117,185; Zenodo val+test 0/25,567. |
| Latency | Single-row predict ≈ 22 µs with `num_threads=1` (≈ 42 µs with default threads). `pred_contrib` ≈ 0.45 ms, for alerts only. Zenodo's 1,500-tree model takes ≈ 0.05 / 0.83 ms. An in-process FastAPI request has p50 ≈ 0.35 ms. The original system's logged `response_time_ms` has mean 372 ms and p95 449 ms (provenance unverified). |
| Throughput needed | Zenodo ≈ 15 tx/s at 720× (1 day ≈ 2 min) and 76 tx/s at 3,600×. ULB ≈ 125 tx/s at 60× and ≈ 1,500 tx/s at 720×, which needs micro-batching. |

## Architecture
```
 replay CLI ──HTTP: single requests, or micro-batches of ≤ 200──┐   dashboard "Start replay" ── in-process (same code path)
 curl / tests ──────────────────────────────────────────────────┤
                                  ▼
  FastAPI app: 1 process, 1 uvicorn worker; the event loop owns all mutable state (no locks)
   validate (strict pydantic) → idempotency (per run) → features → OOD guard → LightGBM (num_threads=1)
   → Platt calibration → tier ALLOW/REVIEW/BLOCK → audit sampler → reasons (pred_contrib, flagged rows)
   → AlertManager → Hub (SSE) → Monitor (latency, PSI, alert rate) → DbWriter thread (SQLite WAL, group commit)
                                  │  GET /v1/stream (Server-Sent Events)
                                  ▼
  Browser dashboard (vanilla JS, offline): live feed, alert queue + Confirm/False-alarm, KPIs, drift, replay controls
```

## Repository layout (package `fraudrt`, src layout)
```
fraud_detection/
  README.md  pyproject.toml  environment.yml  conda-osx-arm64.lock  Makefile  .gitignore  configs/default.toml
  data/README.md (sources, md5, licences, citations)   data/raw/  data/processed/                      (ignored)
  models/  var/ (fraudrt.sqlite)                                                                     (ignored)
  examples/  v5_paysim_422.json  v5_paysim_ood.json  ulb_test_fraud.json                           (curl payloads)
  reports/figures/  reports/metrics/ audit.json train_<ds>.json eval_<ds>.json transfer.json ablate_<ds>.json run_ulb.json
  notebooks/ 01_data_audit  02_zenodo_modeling  03_ulb_modeling_and_transfer  04_realtime_evaluation (.ipynb)
  src/fraudrt/
    cli.py  config.py  features.py  explain.py
    data/      sources.py  loaders.py  splits.py  audit.py
    modeling/  lgbm.py  logreg.py  calibration.py  policy.py  metrics.py  evaluate.py  drift.py  transfer.py  ablations.py  anomaly.py  artifact.py
    serving/   schemas.py  errors.py  registry.py  runs.py  scoring.py  ood.py  idempotency.py  audit_sampler.py  alerts.py  writer.py  hub.py  monitor.py  app.py  server.py
    replay/    sources.py  clock.py  engine.py  sinks.py  oracle.py
    web/static/ index.html  app.js  style.css
  tests/ unit/ api/ sse/ data/ e2e/  conftest.py (tiny synthetic model, no network)  fixtures/zenodo_v5_extras.csv
```
- **CLI.** argparse, with subcommands:
  - `data download|prepare|info`, `audit`;
  - `train`, `evaluate`, `transfer`, `ablate`;
  - `serve`, `replay`, `record-run`, `report-run`;
  - `feedback export`, `loadtest`.
- **Makefile targets:** `env`, `data`, `audit`, `train`, `evaluate`, `test`, `e2e`, `record-run`, `notebooks`, `serve`, `demo`, `all`, `clean-check`.
- **Config.** `configs/default.toml` is loaded with stdlib `tomllib` into frozen dataclasses, and CLI flags override it.

  | Section | Keys |
  |---|---|
  | `[server]` | host, port, model, `timeout_graceful_shutdown = 3` |
  | `[paths]` | raw, processed, models, db, reports |
  | `[audit]` | base_rate per dataset (ulb 0.0001, zenodo_v7 0.002), near_miss_rate 0.05, near_miss_frac 0.25 |
  | `[replay]` | speed per dataset (zenodo 720, ulb 60), batch_max 200, batch_interval_ms 100, oracle_delay_event_s 1800 |
  | `[monitor]` | window_n 1000, min_n_alarm 200, psi_warn 0.10, psi_alarm 0.25, poisson_p 1e-3, snapshot_s 5 |
  | `[writer]` | max_batch 1000, flush_ms 20, queue_max 100000, fail_closed_frac 0.8 |
  | `[sse]` | ring 2000, client_queue 1000, tx_rate 10, ping_s 15 |

- **pytest**, configured in `pyproject.toml`:
  - `testpaths = ["tests"]`.
  - Markers: `data` (needs data/processed and trained models) and `e2e` (a real uvicorn plus data).
  - `addopts = "-q -m 'not e2e and not data'"`, so plain `pytest` needs no data or network. `pytest -m data` and `pytest -m e2e` override it, because the last `-m` wins.
  - Those tests skip with a clear message when data or models are missing.
  - Async tests use `@pytest.mark.anyio` with the asyncio backend.

## Environment
- **New conda-forge env `fraud`, with exact pins.** An offline `conda create --dry-run` resolves to exactly these versions (293 packages):
  `python=3.12.13 numpy=2.5.2 pandas=3.0.6 pyarrow=26.0.1 scikit-learn=1.9.1 scipy=1.18.0 lightgbm=4.7.0 fastapi-core=0.162.0 starlette=1.10.0 uvicorn-standard=0.54.0 pydantic=2.14.1 httpx=0.28.1 httpx2=2.16.0 anyio=4.14.2 matplotlib-base=3.11.1 jupyterlab=4.6.2 ipykernel=7.3.0 nbconvert=7.17.1 pytest=9.2.0 pip setuptools`
  - **Why `fastapi-core`:** the `fastapi` metapackage would add fastapi-cli and the OpenTelemetry SDK.
  - **Why httpx2 is listed:** Starlette 1.10's TestClient uses it. The app's own HTTP client is httpx 0.28.
  - **Install steps:** `pip install -e . --no-deps --no-build-isolation`, register the kernel "Python (fraud)", then `conda list --explicit --md5 > conda-osx-arm64.lock`.
  - **Golden values are regenerated.** conda-forge LightGBM is a different binary from ml-env's pip wheel (it links llvm-openmp). Golden rows and selftest values are regenerated inside `fraud`, and the planning numbers are checked with tolerances.
- **Why not a venv:** pip LightGBM wheels look for libomp in `/opt/homebrew/opt/libomp/lib`, which doesn't exist on this Mac. Never `brew install libomp`, which would load two OpenMP runtimes.
- **Fallback:** `ml-env` plus `pip install pytest==9.2.0`. This modifies ml-env, so I'll ask first.
- **Git:** `git init` with a `.gitignore` covering data/raw, data/processed, models, var, `*.part` and caches. The ULB CSV is 151 MB, over GitHub's limit. I won't commit unless you ask.

## Data layer
- **Sources.** The exact URLs live in `sources.py`, and files are saved under fixed names in `data/raw/`.
  - Downloads run one at a time: a concurrent download truncated a file during planning.
  - Each goes to a `.part` file, is checked for size and md5, and is renamed atomically. Retry 3× with backoff, and send a generic User-Agent.
  - Every writer creates its parent directories first.

  | local name | URL | bytes | md5 |
  |---|---|---|---|
  | `zenodo_v7.csv` (canonical) | `https://zenodo.org/records/21511985/files/fraud_tests_export_20260501_080333%20(1).csv?download=1` (keep the percent-encoding) | 20,064,594 | bcb32d96a6c3eaf38c7115f5de1bf34f |
  | `zenodo_v5.csv` (your link) | `https://zenodo.org/records/20359708/files/fraud_tests_export_20260501_080333.csv?download=1` | 21,230,864 | 856540b34eb427697c824d19b255236d |
  | `zenodo_v7_README.txt` | `https://zenodo.org/records/21511985/files/README.txt?download=1` | 21,947 | f421253eca244c585420c6e36626e0d9 |
  | `zenodo_v5_README.txt` | `https://zenodo.org/records/20359708/files/README.txt?download=1` | 21,520 | 8f2f624e4c63da0aba44b17c482f4a3e |
  | `ulb_creditcard.csv` | `https://storage.googleapis.com/download.tensorflow.org/data/creditcard.csv` | 150,828,752 | e90efcb83d69faf99fcab8b0255024de |

  - **ULB fallback:** the OpenML ARFF `https://www.openml.org/data/download/1673544/phpKo8OWT` (150,829,308 B). Parse it from `@data` with `quotechar="'"`, then check its content: 284,807 rows, 492 frauds, and the CSV's column order.
- **Canonical frame (both datasets).** `transaction_id, event_time (epoch s, UTC), amount, v1..v28, label`. Zenodo-only `meta_*` columns never reach the features.
  - **ULB:** `transaction_id = ULB-{row:06d}`; `event_time = 1377993600 + Time`, a nominal 2013-09-01T00:00Z anchor, documented as such.
  - **Zenodo:** sort by (event_time, transaction_id) with a stable sort, because the file is newest-first and has 562 tied times. Drop `ip_address` on load.
  - `prepare` writes `data/processed/*.parquet` with a `split` column.
- **Time splits.** Half-open intervals; the counts are asserted in code.

  | dataset | train | val | test |
  |---|---|---|---|
  | ULB (by Time) | 0–33 h: 167,622 rows / 360 frauds | 33–40 h: 57,243 / 55 | 40–48 h: 59,942 / 77 |
  | Zenodo (UTC days) | Jan 1–17: 31,395 / 53 | Jan 18–24: 12,826 / 26 | Jan 25–31: 12,741 / 19 |

- **Leakage guard.**
  - Features are built from an **allow-list** only: `v1..v28, amount`.
  - A forbidden set is asserted disjoint from it: fraud_probability, risk_level, confidence, recommendation, response_time_ms, IDs, ip, timestamp/time_value, label, …
  - An invariance test sets `fraud_probability = label`, and the features must stay bit-identical.
  - The API uses `extra="forbid"`.
- **Fixture and examples.**
  - The 432 non-January v5 rows go to `tests/fixtures/zenodo_v5_extras.csv`: inputs, id, time and label only, with IPs removed and a CC BY 4.0 attribution note.
  - `examples/` holds three curl payloads: a PaySim row as-is (→ 422), the v2 = v3 = 181 PaySim row with its time repaired (→ OOD REVIEW), and a ULB test fraud (→ BLOCK).

## Data audit (`fraudrt audit` → `reports/metrics/audit.json`; notebook 01)
- **Claims table.** A 19-row "README claim vs observed" table. Examples:
  - time_value is an epoch, not 0–172,792;
  - the amount statistics are wrong;
  - IPs are not anonymised;
  - MEDIUM is BLOCK, not ALLOW;
  - there are 11 false negatives, not 12;
  - "only BLOCKs were reviewed and ALLOWs auto-labelled 0", yet 11 ALLOW rows are labelled fraud;
  - BLOCK count = fraud count = 98 (FP = FN = 11);
  - the variance profile is inconsistent with PCA.
- **Supporting checks:**
  - the v5 ≡ v7 proof;
  - the std, skew and kurtosis profile vs ULB;
  - class mean shifts (17 features shift by > 1 SD) and univariate AUCs;
  - a learning curve trained on a single fraud;
  - the incumbent score's R² ≈ 0.02;
  - flat hourly volume (χ² p = 0.14) and no hourly fraud-rate effect (p = 0.55), against ULB's day/night cycle;
  - unique IPs;
  - row and fraud counts equal to a 20% stratified ULB split, although the rows are not ULB rows.
- **Wording stays factual:** "observed properties inconsistent with…; we don't claim to know how the data was produced."

## Modeling
- **Protocol.**
  - Every choice uses train/val only: features, grid configuration, iteration, Platt parameters, thresholds and audit rates. Val metrics are therefore in-sample to selection, and are labelled as such.
  - Test is scored once per dataset, after the artifact is frozen, and nothing flows back.
  - Planning did look at the ULB test window (for example, in the hour-feature check), and the report says so.
- **Features.** 29: `v1..v28 + log1p(amount)`, built by one shared `build_features()` for training and serving.
  - No time or hour feature: hour gives no gain on ULB (0.8014 vs 0.8020), and Zenodo has no hourly signal.
  - No entity features, because none exist.
  - **One model per dataset**, same code.
- **Baseline.** StandardScaler plus LogisticRegression.
  - Grid: C ∈ {0.01, 0.1, 1, 10} × class_weight ∈ {None, balanced}, picked by val AP.
  - The ULB pick is expected to be C = 1, balanced, with test AP ≈ 0.75. Stored as JSON.
- **Main model.** Native `lgb.train` with exactly `objective='binary', learning_rate=0.05, feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0, metric=['average_precision','binary_logloss'], deterministic=True, force_row_wise=True, seed=42, verbose=-1`.
  - Without `bagging_freq=1`, bagging is silently off and a different model comes out (k = 768).
  - **Grid.** num_leaves {15, 31, 63} × min_data_in_leaf {20, 100} × scale_pos_weight {1, 5}, with up to 1,500 rounds each. Among configurations within 0.002 of the best val AP, pick the smallest num_leaves, then the highest val AP. `grid.csv` stores val metrics only.
  - **Iteration k.** The lowest val log-loss among iterations within 0.002 of the best val AP.
    - Plain AP early stopping yields a 1-tree Zenodo model, and log-loss early stopping stops ULB too early.
    - On Zenodo the rule runs to the 1,500-round cap, because AP is 1.0 throughout and log-loss keeps falling. This is reported, not tuned.
  - **Slice to k trees before anything else.**
    - `lgb.train` without early stopping leaves `best_iteration = 0`, so a plain save would serve all 1,500 trees.
    - Run `bst = lgb.Booster(model_str=bst.model_to_string(num_iteration=k))`. Compute val/test metrics, Platt, thresholds, the drift reference and the selftest rows only from that booster.
    - The artifact test asserts `lgb.Booster(model_file=…).num_trees() == k == metadata['best_iteration']`.
  - **Expected ULB result:** 15 leaves, k = 858, val AP 0.775, test AP 0.801.
- **Imbalance.** No resampling. scale_pos_weight comes from the grid and is expected to be 1. `is_unbalance` collapses AP to 0.35. SMOTE appears only as an ablation (on the cut-list).
- **Calibration.** Platt scaling on the val raw scores: `p = σ(a·raw + b)`, with ULB a = 0.671 and b = −0.051.
  - Isotonic is rejected because it overfits 55 frauds.
  - Present a reliability table, expected vs observed fraud counts with a Poisson CI, and Brier / log-loss.
- **Alert policy.** `fit_policy` is fitted on val and applied unchanged to test and live traffic.
  1. Sort the val calibrated scores in descending order. Evaluate only at distinct-score cut points, so tied rows are all in or all out. Let prec(c) = TP(c)/c.
  2. **K\*** is the largest cut point c ≥ 10 whose running-minimum precision over the cut points in [10, c] is ≥ 0.90.
     - Then snap K\* back to the cut point ending at its last true positive, so the threshold never sits on a legitimate row's score.
     - If no such c exists, or TP(K\*) < 10, then K\* = 0 and t_block = +∞, stored as null: nothing is auto-blocked.
  3. `t_block` is the score at K\*. There are R = floor(1.0 · n_val / 1000) review slots (57 on ULB val). `t_review` is the score at the largest cut point ≤ K\* + R.
  4. BLOCK if s ≥ t_block, REVIEW if s ≥ t_review, otherwise ALLOW. OOD escalates ALLOW to REVIEW.
  5. `expected_alerts_per_1000` is computed on val with the same OOD escalation. It counts MODEL and OOD alerts only, never AUDIT.
  - **Unit tests:**
    - the no-block case;
    - 9 frauds in the top 10 and none below → no BLOCK;
    - ties at both thresholds;
    - perfect separation → t_block = the lowest val fraud score;
    - R uses floor.
  - **Expected on ULB test:** ≈ 115 alerts (≈ 1.9‰), BLOCK ≈ 64 at precision ≈ 0.91, recall of known frauds ≈ 0.80, with t_block ≈ 0.584 and t_review ≈ 0.024.
  - **Expected on Zenodo test:** 19/19 frauds blocked (t_block ≈ 0.99), plus ≈ 6 REVIEW alerts on rows labelled legit. Those labels are unverified.
- **Evaluation.**
  - **Ranking metrics.** PR-AUC is primary, plus ROC-AUC. Recall at precision ≥ 0.9 is labelled an *oracle* metric, because its threshold is picked on test.
  - **Policy metrics.** Confusion by tier, alerts per 1,000 and per event-day, amount recall and net savings.
  - **Cost model.** $5 per alert reviewed and $10 per false block, with a sensitivity table. REVIEW is assumed to hold the payment until an analyst decides; BLOCK-only savings are reported as well.
  - **Uncertainty.** Bootstrap 95% CIs (B = 1,000). Policy-metric CIs are conditional on the val-fitted thresholds. A paired bootstrap is used for model differences.
  - **Reporting.** Recall is "recall of *known* frauds". Limitation: the ULB test set is a single 8-hour evening window with 77 frauds.
- **Zenodo vs the incumbent model.** Framed as *agreement with logged labels*, not a model comparison, because the labels came from reviewing the incumbent's BLOCKs. On test the incumbent has 18 TP, 3 FP and 1 FN (AP 0.937).
- **Experiments.**
  - **Transfer:** ULB ↔ Zenodo cross-scoring; PSI (10 deciles, eps 1e-4) and KS per feature; the domain-classifier AUC.
  - **Zenodo stress suite.** Four key ablations come first: drop {v12, v14, v17, amount}; drop the top 12; add 2 SD Gaussian noise; shuffle the labels.
    - Then: drop the top 4 through top 20, noise from 0.5 to 4 SD, one-sided label flips (20% and 50% of training frauds relabelled 0), and a learning curve from 1 to 53 frauds.
    - Feature ranks come from the train split only.
    - Run the same flip test on ULB.
  - **Unsupervised:** IsolationForest and Mahalanobis, reported only.
- **Explanations.** LightGBM `pred_contrib`, which is exact TreeSHAP; the last column is the bias.
  - Show the top-3 positive contributions, phrased against legitimate-training percentiles, e.g. "v14 = −8.2, lower than 99.9% of legitimate transactions".
  - Compute them only for REVIEW, BLOCK, OOD and audit rows.
  - Also report global mean |SHAP|.
- **Artifact** `models/<dataset>-lgbm-<timestamp>/`, with a `<dataset>-latest` symlink and no pickles:
  - `model.txt` with k trees, `baseline_lr.json` and `grid.csv`.
  - `metadata.json` holds:
    - the feature order and input bounds;
    - the OOD envelope on raw inputs;
    - the calibration parameters `a, b`;
    - the policy thresholds and expected alert rate;
    - the reason-code quantiles;
    - the drift reference: training feature deciles and val calibrated-score deciles;
    - selftest rows with expected scores;
    - best_iteration, metrics, split, data md5, library versions and seed.

## Realtime service
- **Process model.** One process and one uvicorn worker. All mutable state lives on the event loop, and scoring is a synchronous, await-free function, so each request or batch is atomic.
  - The only extra thread is the DbWriter.
  - Never use `--reload`, and never import torch or xgboost in the server.
- **API (v1).**

  | Endpoint | Purpose |
  |---|---|
  | `POST /v1/score` | score one transaction |
  | `POST /v1/score/batch` | up to 500 items (413 above), with a status per item |
  | `POST /v1/runs`, `GET /v1/runs/current` | open a run with `{kind, dataset, split, speed, label}` → 201 (409 while a replay runs); read the current one |
  | `GET /v1/stream` | SSE stream for the dashboard |
  | `GET /v1/alerts`, `GET /v1/alerts/{id}`, `POST …/ack`, `POST …/resolve` | alert lifecycle |
  | `GET /v1/feedback/export`, `GET /v1/feedback/summary` | retraining labels and the audit estimate |
  | `GET /v1/models`, `POST /v1/models/{id}/activate` | hot model swap |
  | `POST /v1/replay/{start,pause,resume,stop,speed}`, `GET /v1/replay/status` | in-process replay; start body `{dataset, split, day?, speed, oracle, fresh}` |
  | `GET /v1/stats`, `/healthz`, `/readyz`, `/dashboard/` | operations and the static UI |

  - **Request:** `{transaction_id, event_time, amount, v1..v28}`. The id must match `^[A-Za-z0-9_.:-]{1,64}$`, which accepts `ULB-000123`, Zenodo's 15-character ids, `txn_…` and hex ids.
  - **Response:** decision, calibrated risk, thresholds, reasons, OOD flags, alert {id, kind, state}, audit flag, model id, run id, `decided_at` and `service_time_ms`.
- **Runs.** The server opens a session run at start. Each replay opens a new run unless it is given `--run current` (or `fresh: false`). Idempotency, monitor windows and KPIs are all per run.
- **Input layer 1 → 422 (not scored).**
  - Strict pydantic: finite floats, no bool/str coercion, and `extra="forbid"`.
  - Bounds: amount ∈ [0, 1e7], |v| ≤ 1000, event_time between 2000 and 2100, plus the id pattern.
  - One `sanitize(errors)` function keeps only loc, msg and type. It never passes on input, ctx or url, which can hold a NaN. Both paths use it:
    - The custom `RequestValidationError` handler. It is registered inside `create_app()`, because FastAPI's default handler returns 500 on NaN and a handler registered late is ignored.
    - The batch path, which validates each item with `TypeAdapter(TransactionIn)`.
- **Input layer 2 → scored, but escalated to ≥ REVIEW.**
  - **RANGE:** any raw input (v1..v28 or amount) outside the training min/max ± 25% of the range.
  - **ZERO_PADDED:** ≥ 3 exact-zero V values (0 rows in either dataset).
  - The alert is `kind = OOD` only if the model alone would ALLOW. Otherwise it is `kind = MODEL`, with the flags attached.
- **v5 fixture behaviour.**
  - As-is, all 432 rows return 422 (because of event_time).
  - With event_time moved into January 2026, 422 rows still return 422 (|v| > 1000) and 1 becomes OOD REVIEW. The 9 copies of ULB row 0 score normally as ALLOW; their "fraud" label is never counted as a miss.
  - No other row is ever a 200 ALLOW without an OOD flag.
- **Idempotency.** The key is (run_id, transaction_id).
  - The same payload returns the cached decision, with no new alert, event or write.
  - A different payload returns 409.
  - DB `UNIQUE(run_id, transaction_id)` is the backstop.
- **Alerts.**
  - An alert is created when the decision is ≥ REVIEW (kind MODEL or OOD), or when a transaction is audit-selected (kind AUDIT; the customer decision stays ALLOW).
  - States: NEW → ACKNOWLEDGED → CONFIRMED_FRAUD | FALSE_POSITIVE.
  - **Resolve body:** `{"resolution": "CONFIRMED_FRAUD"|"FALSE_POSITIVE", "analyst": str, "note": str|null}`.
    - Resolving straight from NEW is allowed and records an implicit ACK event.
    - Repeating the same terminal resolution returns 200 and changes nothing; changing a terminal state returns 409.
    - AUDIT alerts use the same two buttons.
  - Exactly one feedback row per resolved alert.
- **Audit sample (the label-bias mechanism).**
  - **Selection** is a deterministic hash, `sha256(run_id:transaction_id)`, over ALLOW traffic.
    - Base rate π: ULB 0.01%, Zenodo 0.2%.
    - A near-miss stratum uses π = 5% for scores s ≥ ¼·t_review.
    - Each audited row has weight 1/π.
  - **Estimate:** a Horvitz–Thompson estimate of missed frauds, with its variance and a Clopper–Pearson bound.
  - **Honest scope.** It demonstrates the mechanism and removes the bias in expectation. At demo rates the sample is too small to estimate anything: ULB test gets ≈ 12 audits with ≈ 0.15 expected frauds among them, and Zenodo gets ≈ 29 audits with no missed frauds to find.
  - **The report adds:**
    - a power table: π → expected audits, P(≥ 1 fraud found), CI width;
    - a simulation over 10,000 run_ids on ULB test, showing that the mean HT estimate equals the true missed count (≈ 15).
  - With the oracle on, the dashboard shows the true count beside the estimate.
  - Audit workload is budgeted separately from REVIEW capacity: ≈ 0.2 audits per 1,000 on ULB and ≈ 2.3 per 1,000 on Zenodo.
- **Feedback export.**
  - Columns: `label_source` (ALERT_REVIEW | AUDIT), `actor` (human | oracle), `sampling_weight`, and the run and split window.
  - Documented rules:
    - ALERT_REVIEW labels are model-selected, and therefore biased.
    - Only AUDIT rows weighted 1/π are unbiased.
    - Feedback from a window never trains a model that is evaluated on that window.
  - The KPI is named "analyst-confirmed precision (simulated/manual)".
- **Persistence.** SQLite in WAL mode at `var/fraudrt.sqlite`, with the parent directory created first.
  - STRICT tables reject stray numpy scalars, and times are stored as epoch floats.
  - One DbWriter thread does group commits (≤ 1,000 ops or every 20 ms), off the hot path.
  - It fails closed with 503 if the writer dies or its queue passes 80%.
  - Tables: runs, scored_tx, alerts, alert_events, feedback, rejected_requests, monitor_snapshots, model_events.
- **Push to the dashboard.** FastAPI's native `fastapi.sse.EventSourceResponse`.
  - **Serialization.** `Hub.publish` serializes each event once: `raw_data = json.dumps(clean(payload), allow_nan=False, separators=(',', ':'))`. `clean` turns numpy scalars into Python values and non-finite floats into null; otherwise a numpy scalar silently kills the stream.
  - **Per-client queues** are bounded: lossy events are dropped on overflow, and an overflow of reliable events triggers a fresh snapshot.
  - **Reconnects.** A Last-Event-ID with the same boot_id that is still in the 2,000-event ring receives only the missed reliable events. Any other connection receives a snapshot first.
  - **Events.** Reliable: snapshot, alert (carrying `decided_at`), alert_update, model, replay, banner, reset. Lossy: tx (≤ 10/s), stats (1 Hz), drift (every 5 s), rejected.
- **Monitoring.**
  - **Latency.** `service_time_ms` is measured per request, from handler entry to the response being ready.
    - Single requests get their own histogram, and batches get a per-transaction amortized one (batch time / n).
    - Also tracked: server HTTP time (middleware), throughput, alerts per event-hour, and decision → dashboard time (`decided_at` → SSE receipt).
  - **Score PSI** against the active model's val reference, over the last 1,000 scored transactions.
    - ALARM at ≥ 0.25, once n ≥ 200. WARN at ≥ 0.10, only on a full window.
    - Windows and the reference reset at run start and on model activation. The ALARM appears ≈ 13 s after a swap at 720×.
  - **Other signals:** top-8 feature PSI (informational only); a Poisson alert-rate test (MODEL and OOD alerts only, p < 1e-3); an OOD-rate banner.
  - Snapshots go to SQLite every 5 s.
- **Replay.**
  - **Sources:** the processed parquet files. Labels stay on the replay side.
  - **Clock:** event time × a speed factor (720× = 1 day in 2 minutes), with pause, resume, speed change and gap skipping. `--start` and `--limit` select slices.
  - **Sinks:**
    - InProcessSink, used by the dashboard button.
    - HttpSink, used by the CLI on httpx 0.28. In `single` mode it gives the latency evidence. In `batch` mode it sends ≤ 200 transactions per 100 ms, so one batch blocks the event loop for at most about 4 ms.
    - Retries reuse the same ids, which is safe because of idempotency.
  - It never drops transactions and reports its lag.
  - An optional oracle analyst resolves alerts from held-out labels after 30 minutes of event time. Its actions are recorded with actor = oracle and labelled simulated.
  - Defaults: the test window, Zenodo at 720×, ULB at 60×.
- **Dashboard.** Vanilla HTML/JS/CSS with no CDN.
  - Header: a model ↔ dataset badge that warns on a mismatch.
  - KPI cards.
  - Alert queue (Open / Audit / Resolved): tier badge, amount, risk %, reason chips, and Ack / Confirm / False-alarm buttons.
  - Live feed, drift table with a sparkline, latency histogram, and replay controls.
- **Shutdown.** `fraudrt serve` runs `FraudServer`, a `uvicorn.Server` subclass:
  - `handle_exit` closes all SSE streams;
  - `timeout_graceful_shutdown=3`;
  - the writer drains in lifespan shutdown, with an `atexit` backstop;
  - `serve` wraps `server.run()` in `try: … except KeyboardInterrupt: pass`, because uvicorn re-raises the captured SIGINT;
  - servers started in a test thread are stopped with `should_exit`.
- **Targets, for single requests.** Service p95 ≤ 2 ms; server HTTP p95 ≤ 5 ms; loopback client p95 ≤ 10 ms; decision → dashboard p95 ≤ 50 ms.
  - Only single-request latency is compared with the logged 372 ms.
  - Tests use looser bounds.

## Notebooks, report and demo
- **Notebooks.** Thin: they call package functions, read `reports/metrics/*.json`, and run headless with nbconvert.
  - 01 data audit.
  - 02 Zenodo modeling: agreement with the incumbent, and the stress suite.
  - 03 ULB modeling: calibration, policy sweep, CIs, transfer and drift.
  - 04 realtime evaluation from `run_ulb.json` and its run DB: latency vs the logged 372 ms, throughput and lag, alerts over event time, online = offline parity, feedback, and the audit estimate vs the truth.
- **Report outline:**
  1. Introduction.
  2. Background: PR vs ROC, the ULB benchmark.
  3. Data: Zenodo provenance, audit Table 1, why ULB was added.
  4. Methods, including the Protocol.
  5. System design.
  6. Results: ULB, transfer, Zenodo (framed as "not evidence of model quality"), realtime.
  7. Limitations: no entity features; synthetic-looking data; label bias; 77 ULB test frauds in one 8-hour window; the test window was seen during planning; simulated feedback; single process.
  8. Ethics.
  9. Future work: a challenger model trained on feedback under the export's rules; entity features.
- **Wording for unverified sources.**
  - Write "the README attributes 200–250 ms to synchronous MySQL writes", not that the system took that long.
  - Label 372 ms as "logged response_time_ms (includes network/DB; provenance unverified)".
- **Citations:**
  - **Modeling data:** Fatah & Rashid (2026), *A Deployment-Derived Online Banking Fraud Detection Inference-Log Dataset from a Live Cloud-Based Deep Learning System*, Zenodo, doi:10.5281/zenodo.21511985.
  - **Fixture and the v5 ≡ v7 proof only:** Fatah & Rashed (2026), *A Production-Collected Online Banking Fraud Detection Dataset from a Live Cloud-Based Deep Learning System*, doi:10.5281/zenodo.20359708. Concept DOI 10.5281/zenodo.20030064; CC BY 4.0. The surname is spelled differently in the two versions.
  - **Literature:**
    - Dal Pozzolo et al. 2015, IEEE SSCI, doi:10.1109/SSCI.2015.33.
    - Dal Pozzolo et al. 2014, ESWA 41(10).
    - Saito & Rehmsmeier 2015, PLOS ONE.
    - Lundberg et al. 2020, Nature Machine Intelligence.
    - Ke et al. 2017, LightGBM, NeurIPS 30 (to be verified).
    - Platt 1999.
    - Horvitz & Thompson 1952, JASA.
    - Fraud Detection Handbook (Le Borgne et al.).
  - **ULB licence:** ODbL / DbCL (Kaggle).
  - **AI-assistance statement:** add one per your course policy.
- **5-minute demo,** using ≈ 60 s replay slices (`--start` / `--limit`):
  1. Architecture slide.
  2. A Zenodo test slice at 3,600× with the Zenodo model (≈ 76 tx/s, ≈ 9 alerts/min): open the reasons, click Confirm / False alarm.
  3. Activate the ULB model mid-replay: the DRIFT ALARM appears within seconds. If hot swap was cut, restart with `fraudrt serve --model ulb-latest` and replay Zenodo.
  4. A ULB test slice at 60× (≈ 15 alerts/min): realistic precision.
  5. `curl` `examples/v5_paysim_422.json` to get a 422, and `examples/v5_paysim_ood.json` to get an OOD REVIEW.
  6. `report-run`: single-request latency against the logged 372 ms.
  7. Limitations.

## Milestones (each ends with a runnable check; hours are rough focused-work estimates)
| # | Scope | h | Verify |
|---|---|---|---|
| M0 | env + lock file, skeleton, `.gitignore`, git init, CLI `--version`, config loader, pytest smoke | 1.5 | `python -c "import lightgbm; from fastapi.sse import EventSourceResponse"`; `fraudrt --version`; `pytest` green |
| M1 | sources, download, loaders, splits, fixture, examples | 2 | `fraudrt data download && fraudrt data prepare && fraudrt data info`: 5 md5 OK, split table exact |
| M2 | audit + notebook 01 | 3 | `fraudrt audit` writes audit.json with the claims table; notebook 01 runs headless |
| M3a | features, LR, LightGBM (grid, k, slice), calibration, policy, evaluate, explanations, artifact | 5 | `fraudrt train` / `evaluate --dataset ulb`: k ≈ 858 and test AP 0.80 ± 0.01 with CI, policy metrics near the expected values. Zenodo: AP 1.000 plus a separability warning. `pytest -m data`: leakage, policy, artifact (`num_trees == k`), determinism and golden-row tests pass |
| M4 | schemas, sanitize/422, OOD, scoring, runs, idempotency, registry + selftest, `/v1/score` (+ batch), basic `fraudrt serve`, `run_server_in_thread(port=0)` helper. Writer, hub and alerts are injected as recording fakes | 4 | API tests: NaN → 422 (not 500); batch [good, NaN] → 200 with [200, 422]; extra field → 422; v5 fixture as-is → 432 × 422; a resend is cached and the fakes see no second call; a changed payload → 409; online = offline bit-exact. `pytest -m data`: the repaired-time fixture gives 422 × 422, 1 OOD REVIEW and 9 ALLOW |
| M5 | DbWriter, alert lifecycle and resolve rules, feedback, audit sampler + HT estimator | 4 | writer (FIFO, drain, fail-closed) and state-machine tests; an HT unbiasedness simulation test; `sqlite3` row checks |
| M6 | SSE hub, stats ticker, monitor (latency, PSI, alert-rate banners) | 4 | SSE tests: snapshot first; alert event; Last-Event-ID resume without a snapshot; overflow → resync; numpy and NaN payloads → valid JSON; unsubscribe on close |
| M7 | replay clock, engine, sinks, oracle, replay endpoints + CLI, `record-run`, basic `report-run` | 4 | `pytest -m e2e` (see Verification); `fraudrt record-run --dataset ulb --split test --speed max --oracle` writes `run_ulb.json` |
| M8 | dashboard | 4 | manual browser check; screenshot saved to `reports/figures` |
| M3b | transfer, ablations, notebooks 02–03 | 4 | `transfer.json` / `ablate_*.json` land in the planning ranges; notebooks run headless |
| M9 | `FraudServer` graceful shutdown, load test, `report-run --check-offline`, notebook 04 | 3 | Ctrl-C with the dashboard open exits in ≤ 3 s with code 0; `--check-offline` max diff 0 |
| M10 | README, data/README, report skeleton, demo rehearsal | 3 | `make clean-check` passes (see below) |

- **How `make clean-check` works.** It copies the non-ignored files (`git ls-files -co --exclude-standard`) to a fresh temp dir, links `data/raw`, and runs `make all` there. It never runs `git clean` on the working tree.
- **Total ≈ 41 h.** The **minimum line** is M0–M8, including M3a: ≈ 31 h.

**Cut-list, from the top, if time runs short:**
1. Hot-swap endpoint (restart with `--model` instead).
2. Load test.
3. Oracle analyst.
4. Audit strata (keep a uniform sample only).
5. Last-Event-ID resume (use a drop-oldest queue and a snapshot on every connect).
6. Stress-suite rows beyond the four key ablations.
7. Grouped-CV check, IsolationForest/Mahalanobis, SMOTE ablation.
8. Monitoring beyond the score-PSI banner.
9. The DbWriter thread, replaced by a synchronous batched commit; the extra tables (rejected_requests, monitor_snapshots, model_events), replaced by log lines.

**Never cut:**
- md5-verified data and the audit table.
- Time splits, and ULB metrics with CIs.
- The leakage and parity tests.
- The SSE alert feed with feedback buttons.
- The latency numbers.

## Implementation gotchas (verified on the installed versions)
- **LightGBM 4.7:**
  - `bagging_fraction` only works with `bagging_freq ≥ 1`.
  - `lgb.train` without early stopping leaves `best_iteration = 0`, so slice with `model_to_string(num_iteration=k)`.
  - sklearn `fit(eval_set=…)` is deprecated: use `lgb.train`.
  - `is_unbalance` together with `scale_pos_weight` raises an error.
  - Wrong column order is accepted silently, so always build the matrix in FEATURE_ORDER.
  - NaN and inf are scored silently, so validate first.
  - Serve with `predict(x, num_threads=1)`.
  - The last column of `pred_contrib` is the bias.
- **scikit-learn 1.9:**
  - `CalibratedClassifierCV(cv="prefit")` is removed; we use manual Platt.
  - Never pass `penalty=` or `n_jobs=` to LogisticRegression.
- **pandas 3.0:**
  - The default string dtype is `str`.
  - Copy-on-Write: chained assignment does nothing, and `.to_numpy()` is read-only (use `copy=True`).
  - Datetimes come back as `datetime64[us]`, so never write `//10**9`.
  - `applymap`, `fillna(method=)` and the `'H'`/`'T'` aliases are gone.
- **numpy 2.5:**
  - `float(arr)` on a 1-element array raises: use `float(arr[0])`.
  - Cast numpy scalars before JSON or SQLite.
- **FastAPI 0.162 / Starlette 1.10:**
  - SSE is built in.
  - The default validation handler returns 500 on NaN. Register the custom one in `create_app()`, and build a fresh app for each test.
  - POSTs need `Content-Type: application/json`.
  - Use `lifespan` and `async def` endpoints.
  - TestClient is built on httpx2. Test HttpSink only against a real uvicorn (e2e), and use InProcessSink with TestClient.
- **uvicorn 0.54:**
  - Open SSE connections block shutdown, so close them in `handle_exit`. `timeout_graceful_shutdown=3` on its own takes ≥ 3.1 s.
  - `Server.run()` re-raises KeyboardInterrupt.
  - Signals aren't captured off the main thread.
  - With port 0, read the bound port from `servers[0].sockets`.
  - Use `workers=1`.
- **pytest 9:**
  - Bare `async def` tests fail: use `@pytest.mark.anyio`.
  - A `-m` on the command line overrides the one in addopts.
- **sqlite3 / Python 3.12:**
  - `connect` doesn't create parent directories.
  - numpy scalars bind as BLOBs; STRICT tables catch it.
  - `datetime.utcnow()` and the default datetime adapters are deprecated, so store epoch floats.
- **Downloads:** the v7 filename contains a space and parentheses, so keep the percent-encoded URL.

## Verification (end-to-end)
1. `pytest`: unit, API and SSE tests on a tiny synthetic model; no data or network needed.
2. `fraudrt data download && fraudrt data prepare && fraudrt data info`: 5 md5 OK, and the split counts equal the table.
3. `fraudrt audit`, then notebook 01: the claims table reproduces the audit numbers.
4. Run `fraudrt train` and `evaluate` for ulb and zenodo_v7, then `fraudrt transfer`, `fraudrt ablate` and `pytest -m data`. Expect:
   - metrics in the planning ranges, with the JSON in `reports/metrics/`;
   - reloaded models have `num_trees == k`;
   - golden rows are bit-exact.
5. `pytest -m e2e` starts a real uvicorn on port 0 with `models/zenodo_v7-latest`. It replays Zenodo Jan 26 (1,900 transactions, 8 frauds) through `HttpSink(mode='single')` at max speed, with an SSE client listening. It asserts:
   - every response is 200, all 8 frauds are alerted, and there are ≤ 15 MODEL alerts;
   - re-sending the whole day in the same run creates zero new alerts or rows;
   - service p95 ≤ 5 ms, and decision → SSE receipt p95 ≤ 100 ms;
   - online scores equal offline ones bit-exactly;
   - the writer flushed every row: 1,900 scored_tx rows for the run.

   A second pass in batch mode reports the amortized time per transaction.
6. Manual check:
   1. `fraudrt serve`, then open http://127.0.0.1:8000/dashboard/.
   2. `fraudrt replay --dataset ulb --split test --speed 60`: alerts stream live.
   3. Click Confirm / False alarm, then check the feedback table with `sqlite3`.
   4. Activate the ULB model during a Zenodo replay: the DRIFT ALARM banner appears.
   5. curl the `examples/` payloads: 422, OOD REVIEW and BLOCK.
7. Final runs:
   1. `fraudrt record-run …`.
   2. `fraudrt report-run --check-offline`: max diff 0.
   3. Notebooks 02–04 run headless.
   4. `make clean-check`.

## Notes for you
- **Course constraints.** If you have a deadline or page limit, tell me and I'll trim using the cut-list. The hour estimates above are what to plan against.
- **The audit criticises a published dataset.** Keep the wording factual. You may want to share the claims table with the authors; their contact is in the README.
