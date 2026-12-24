# fraudrt: realtime fraud alerts for the Zenodo inference-log dataset, benchmarked on ULB

This is a third-year university project. It is a reproducible repository that:

1. **Audits** the Zenodo dataset *A Deployment-Derived Online Banking Fraud Detection Inference-Log Dataset
   from a Live Cloud-Based Deep Learning System* (record 21511985, v7) against its own README.
2. **Trains and evaluates** one LightGBM model per dataset with the same code: Zenodo v7, and the real ULB
   credit-card data as a benchmark. Evaluation uses time splits, a frozen artifact scored once on test, and
   bootstrap CIs.
3. **Serves** a low-latency scoring API with an ALLOW / REVIEW / BLOCK policy, out-of-distribution guards and
   idempotency.
4. **Demos realtime alerting** on a live web dashboard. Alerts stream over SSE, analysts give Confirm /
   False-alarm feedback, an audit sample addresses label bias, and score-drift monitoring runs alongside.

It runs on one machine, in one process, with no Docker and no message broker. The plan this was built from is
in `PLAN.md`. Data sources, licences and citations are in [`data/README.md`](data/README.md). The report outline
is in [`reports/report_skeleton.md`](reports/report_skeleton.md), and the demo runbook in
[`docs/DEMO.md`](docs/DEMO.md).

The audit summary and the results tables below are generated from `reports/metrics/*.json` by
`scripts/results_tables.py` (`make docs`), and each one names its source file. The numbers in the surrounding text
are written by hand: check them against the tables after a rerun.

## Contents

- [What the audit found](#what-the-audit-found)
- [Why ULB was added](#why-ulb-was-added)
- [Architecture](#architecture)
- [Quickstart](#quickstart)
- [CLI reference](#cli-reference)
- [API reference](#api-reference)
- [Results](#results)
- [Limitations](#limitations)
- [Repository layout](#repository-layout)
- [Testing](#testing)
- [Reproducibility](#reproducibility)
- [Data, licences and citations](#data-licences-and-citations)

## What the audit found

<!-- BEGIN generated:audit_summary -->
`fraudrt audit` compares 19 README statements with the data: 15 inconsistent, 3 consistent, 1 not verifiable from the data (Table 1 in `reports/report_skeleton.md`).

- **Versions.** v5 and v7 hold the same 56,962 January-2026 rows (same ids; every numeric column identical). v5 adds 432 April-May demo-API rows: 423 PaySim-layout rows and 9 rounded copies of ULB row 0. v7 is used for modeling; the 432 rows are a malformed-input test fixture.
- **The variance profile is inconsistent with PCA.** The SDs of v1..v28 are flat at 1.17-1.24, where real PCA components shrink steadily (ULB: V1 1.96 down to V28 0.33). Max |skew| 0.90 vs ULB 11.2; max excess kurtosis 7.8 vs ULB 933.
- **Fraud is (near-)perfectly separable.** Each of v17, v14 and v12 alone separates the classes with ROC-AUC ≥ 0.9999 (as max(AUC, 1 - AUC)). A logistic regression trained on a single fraud reaches test PR-AUC 1.000 for every one of the 53 training frauds.
- **The bundled "CNN-LSTM" score is barely predictable from the logged inputs.** Held-out R² of `fraud_probability` is 0.013 (linear) / 0.027 (LightGBM).
- **Flat hourly profile.** Hourly volume is flat (χ² p = 0.14, peak/trough 1.09) and the fraud rate has no hourly effect (p = 0.55); ULB has a day/night cycle (peak/trough 8.0).
- **IP addresses.** All 56,962 are distinct and none is anonymised as the README describes; 7,495 cannot be Internet source addresses (multicast, reserved, loopback).
- **Counts of a 20% stratified ULB split, but not ULB rows.** 56,962 rows and 98 frauds equal a 20% stratified split of ULB exactly; yet 0 rows match a ULB row (median nearest-ULB distance 4.81 vs 0.63 between ULB rows).
- **Labels are biased and partly unverified.** The README says only BLOCKed transactions were reviewed and ALLOWs were auto-labelled 0, yet 11 ALLOW rows carry label 1. The BLOCK count equals the fraud count (98), with 11 false positives and 11 false negatives. There are no customer, card or merchant ids, so per-entity features are impossible.

*Each row compares a README statement with properties observed in the data. 'INCONSISTENT' means the observed properties are inconsistent with the statement; we don't claim to know how the data was produced.* Source: `reports/metrics/audit.json`.
<!-- END generated:audit_summary -->

The full claims table, with the README quotes and the evidence for each row, is in
`reports/metrics/audit.json` and notebook `01_data_audit.ipynb`. It is rendered as Table 1 of the report
skeleton. Because the audit criticises a published dataset, its wording stays factual. Write, for example, "the
README attributes 200-250 ms to synchronous MySQL writes", not "the system took that long".

## Why ULB was added

On Zenodo, every model scores test PR-AUC 1.000: LightGBM, logistic regression, IsolationForest, Mahalanobis
distance, and a model trained on one fraud. A 1.000 cannot tell a good model from a bad one, so Zenodo results
are **not evidence of model quality**.

The ULB credit-card data has the same 30-input schema (`Time`, `V1..V28`, `Amount`). It is real card
traffic: 284,807 rows and 492 frauds over two days, with a variance profile consistent with PCA and a day/night
cycle. It is also the standard public benchmark for this problem. ULB therefore gives the modeling results their
meaning, and the transfer experiments connect the two datasets. Both datasets use the same pipeline and
features, with one model each.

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

- **Scoring is synchronous and await-free.** Each request or batch is therefore atomic on the event loop.
  The only other thread is the SQLite writer, which group-commits off the hot path.
- **The service fails closed.** It answers 503 if the writer dies or its queue passes 80%.
- **Features.** 29: `v1..v28 + log1p(amount)`, from an allow-list. One shared `build_features()` is used
  offline and online, and online scores equal offline ones bit for bit.
- **Policy.** Thresholds are fitted on val: BLOCK at precision ≥ 0.9, plus one REVIEW slot per 1,000
  transactions. OOD inputs (outside the training range ± 25%, or ≥ 3 exact-zero V values) are escalated from
  ALLOW to REVIEW.
- **Audit sample.** A deterministic hash of `run_id:transaction_id` picks ALLOW rows for review (ULB 0.01%,
  Zenodo 0.2%, near-miss stratum 5%). The audited rows feed a Horvitz-Thompson estimate of missed frauds.
- **Monitoring.** Score PSI against the model's val reference over the last 1,000 transactions (ALARM at
  ≥ 0.25 once n ≥ 200), a Poisson alert-rate test and an OOD-rate banner.

## Quickstart

macOS arm64 or Linux x86-64, with conda-forge (conda, mamba or micromamba). Do not use a venv: the results come
from the pinned conda-forge builds. On macOS, pip LightGBM wheels also look for libomp under
`/opt/homebrew/opt/libomp/lib`, while conda-forge's LightGBM links llvm-openmp. Never `brew install libomp`: it
would load two OpenMP runtimes.

```bash
make env                  # conda env "fraud" (exact pins), pip install -e . --no-deps, kernel "Python (fraud)"
conda activate fraud
make data                 # 5 files (190 MB), md5-verified; data/processed/*.parquet; split counts checked
make audit train evaluate # reports/metrics/{audit,train_*,eval_*}.json; models/<ds>-latest
make test                 # unit/API/SSE tests on a tiny synthetic model (no data or network needed)
```

`make all` runs the whole pipeline in dependency order: `test data audit train evaluate transfer ablate
record-run notebooks test-data e2e`. `make help` lists every target. The Makefile finds the `fraud` env's
Python on its own. Override it with `make <target> PYTHON=/path/to/python`.

`make env` keeps an env that already exists and never touches the lock files. `make lock` rewrites this platform's
lock from the installed env. If conda is not on the PATH, use `make env CONDA_BIN=/path/to/micromamba` (or conda).

**On Linux**, everything runs the same way except for two small tools:

- `open` is macOS only. Use `xdg-open`, or paste the URL into a browser.
- The `sqlite3` command used in `docs/DEMO.md` comes with macOS but is not in the conda env. Install it with your
  package manager, or use `fraudrt feedback export`, which does not need it.

**Serve and open the dashboard:**

```bash
fraudrt serve                                   # zenodo_v7-latest on http://127.0.0.1:8000; Ctrl-C to stop
open http://127.0.0.1:8000/dashboard/           # Linux: xdg-open
fraudrt serve --model ulb-latest --port 8001 --db /tmp/fraudrt-scratch.sqlite   # another model, scratch DB
```

**Replay traffic** from a second terminal, over HTTP. The dashboard's *Start* button runs the same replay
in-process.

```bash
fraudrt replay --dataset zenodo --split test --speed 720         # 1 day in 2 minutes
fraudrt replay --dataset ulb --split test --speed 60 --oracle    # with the simulated analyst (actor = oracle)
curl -s -X POST http://127.0.0.1:8000/v1/models/ulb-latest/activate   # hot swap: DRIFT ALARM on Zenodo traffic
```

Replay with the model of the other dataset and the dashboard shows a `MODEL_MISMATCH` banner, then a
`DRIFT_ALARM` banner.

**curl the three example payloads** (`examples/*.json`). They give these results (observed in the demo
rehearsal, `docs/DEMO.md`):

```bash
H='Content-Type: application/json'; URL=http://127.0.0.1:8000
curl -s -H "$H" -d @examples/v5_paysim_422.json $URL/v1/score   # 422: event_time, v2, v3, v4 out of bounds
curl -s -H "$H" -d @examples/v5_paysim_ood.json $URL/v1/score   # 200, decision REVIEW, model_decision ALLOW,
                                                                #   ood.flags [RANGE, ZERO_PADDED], alert kind OOD
curl -s -X POST $URL/v1/models/ulb-latest/activate              # BLOCK is the ULB model's case
curl -s -X POST -H "$H" -d '{"kind": "manual", "label": "curl"}' $URL/v1/runs   # fresh idempotency scope
curl -s -H "$H" -d @examples/ulb_test_fraud.json $URL/v1/score  # 200, decision BLOCK, 3 reasons (v14, v17, v4)
```

A 422 body lists only `loc`, `msg` and `type` for each error. The input is never echoed back. Re-sending the
same `transaction_id` in the same run returns the stored response with `"cached": true`, even after a model
swap. That is why the example opens a new run first. A different payload under the same id returns 409.

## CLI reference

`fraudrt [--config PATH] [-v|-vv] COMMAND ...`. The default config is `configs/default.toml`; CLI flags
override it. Every command has `--help`.

| command | what it does | main options | writes |
|---|---|---|---|
| `data download` | fetch the 5 source files one at a time (`.part`, size + md5 check, atomic rename, 3 retries); skips verified files; ULB falls back to the OpenML ARFF | `--force`, `--only NAME...` | `data/raw/` |
| `data prepare` | canonical frame, time splits (counts asserted), fixture and examples | `--dataset ulb\|zenodo_v7` | `data/processed/*.parquet`, `manifest.json`, `tests/fixtures/zenodo_v5_extras.csv`, `examples/*.json` |
| `data info` | md5 status and split counts; exit 1 if anything is off | `--json` | - |
| `audit` | 19 README claims vs the data, plus supporting checks (IPs are only counted) | `--out`, `--figures-dir`, `--no-figures`, `--nn-sample N`, `--seed`, `--json` | `reports/metrics/audit.json`, `reports/figures/audit_*.png` |
| `train` | LR grid + LightGBM grid on train/val, iteration rule, slice to k trees, Platt, policy, artifact | `--dataset`, `--quick` (smoke run; keeps `-latest`), `--no-latest`, `--models-dir`, `--reports-dir` | `models/<ds>-lgbm-<ts>/`, the `<ds>-latest` symlink, `train_<ds>.json`, `model_<ds>_iterations.png` |
| `evaluate` | score test once with the frozen artifact: ranking and policy metrics, bootstrap CIs, cost model, SHAP, unsupervised baselines, random-CV optimism check (ULB) | `--dataset`, `--model REF`, `--bootstrap B`, `--cv auto\|on\|off`, `--no-shap`, `--no-unsupervised` | `eval_<ds>.json`, `model_<ds>_{pr,reliability}.png` |
| `transfer` | ULB ↔ Zenodo cross-scoring, feature PSI/KS, domain classifier, score-PSI windows, alert-rate test, OOD false positives | `--ulb-model`, `--zenodo-model`, `--threads`, `--no-figures` | `transfer.json`, `transfer_*.png` |
| `ablate` | post-hoc stress tests with the frozen config, evaluated on test | `--dataset`, `--suite full\|key`, `--rounds`, `--threads`, `--bootstrap`, `--no-figures` | `ablate_<ds>.json`, `ablate_<ds>_*.png` |
| `serve` | FastAPI app + dashboard, one uvicorn worker, graceful Ctrl-C (exit 0) | `--host`, `--port` (0 = any free port), `--model REF`, `--models-dir`, `--db`, `--access-log` | `var/fraudrt.sqlite` (or `--db`) |
| `replay` | replay a processed slice over HTTP on its event-time schedule; prints progress, lag and a summary. `--day` is recorded with the run as its event-time window. `--run current` is refused (exit 2) under the same rule as `fresh: false` in the [API](#api-reference). Exits 1 if it does not finish with every response 200, for example when another run is opened meanwhile | `--dataset`, `--split`, `--day YYYY-MM-DD`, `--start N`, `--limit N`, `--speed N\|max`, `--mode single\|batch`, `--url`, `--oracle`, `--run new\|current` | (the server's DB) |
| `record-run` | in-process server with a fresh DB, an HTTP replay with an SSE client attached, then a batch pass; exit 1 unless every request got 200, every row was written and the `--check-offline` conditions hold | the selection options above, `--oracle`, `--no-batch-pass`, `--out`, `--db` | `reports/metrics/run_<ds>.json`, `var/run_<ds>.sqlite` |
| `report-run` | single-request latency vs the logged `response_time_ms`; reads the DB named in the run JSON, else `var/run_<ds>.sqlite`; `--check-offline` recomputes every logged row (exit 1 unless max \|diff\| = 0, decisions, model-only decisions and OOD flags all agree, and every recorded row of both passes is there); `--audit-analysis` runs the audit power table and simulation | `--run-json`, `--db`, `--check-offline`, `--audit-analysis`, `--sim-runs N`, `--exact-runs N`, `--audit-out`, `--json` | `audit_sampling.json`, `realtime_audit_*.png` (with `--audit-analysis`) |
| `feedback export` | the feedback table (DB opened read-only) as CSV or JSON, then the usage rules on stderr | `--run-id`, `--format csv\|json`, `--out`, `--db` | `--out` or stdout |
| `loadtest` | N concurrent clients against a running server, fresh ids; exit 1 on any transport error or non-200 response | `--url`, `--concurrency`, `--duration`, `--dataset`, `--split`, `--pool`, `--run`, `--out` | `--out` |

`--dataset` accepts `ulb`, `zenodo_v7` and the alias `zenodo`. A model `REF` is a model id, a
`<dataset>-latest` alias, or an artifact path. `make train` repoints `models/<ds>-latest`. Use
`train --quick` or `--no-latest` to experiment without moving it.

A replay keeps the data's own spacing. It skips a gap only if the gap is longer than 10 event-minutes and waiting for
it would also take more than 2 wall seconds. Neither dataset has such a gap (the largest is 577 s, in Zenodo), so
these replays skip nothing.

## API reference

The API is served by `fraudrt serve` (default `http://127.0.0.1:8000`). POST bodies need
`Content-Type: application/json`. Unknown fields are rejected everywhere (`extra="forbid"`).

| endpoint | purpose |
|---|---|
| `POST /v1/score` | score one transaction |
| `POST /v1/score/batch` | `{"items": [...]}`, up to 500 items (413 above), with a status per item: `{"run_id", "n", "results": [{"status": 200, "body": {...}} \| {"status": 422 \| 409, "detail": ...}], "service_time_ms"}` |
| `POST /v1/runs`, `GET /v1/runs/current` | open a run `{kind, dataset?, split?, speed?, label?, day?}` → 201 (409 while a replay runs); read the current one (404 if none). Idempotency, monitor windows and KPIs are per run |
| `GET /v1/stream` | Server-Sent Events. Reliable events: `snapshot`, `alert`, `alert_update`, `model`, `replay`, `banner`, `reset`. Lossy: `tx` (≤ 10/s), `stats` (1 Hz), `drift` (every 5 s), `rejected`. `Last-Event-ID` resumes within the 2,000-event ring |
| `GET /v1/alerts`, `GET /v1/alerts/{id}` | list (`?state=&kind=&queue=open\|audit\|resolved&run_id=&limit=`); one alert with its event history (404 if unknown) |
| `POST /v1/alerts/{id}/ack` | `{"analyst", "note"?}`: NEW → ACKNOWLEDGED |
| `POST /v1/alerts/{id}/resolve` | `{"resolution": "CONFIRMED_FRAUD"\|"FALSE_POSITIVE", "analyst": str, "note": str\|null, "actor": "human"\|"oracle"}` (actor defaults to human). Resolving from NEW records an implicit ACK; the same resolution again → 200 unchanged; a different one → 409. Exactly one feedback row per resolved alert |
| `GET /v1/feedback/export`, `GET /v1/feedback/summary` | retraining labels with provenance (`?run_id=&format=json\|csv`; `run_id` must match `^[A-Za-z0-9_.:-]{1,128}$`, else 422); counts, analyst-confirmed precision (simulated/manual), HT audit estimate. While any audit is unresolved the estimate and its spread are `null` and `complete` is false, because counting a pending audit as "no fraud" would bias it low; the Clopper-Pearson bound stays |
| `GET /v1/models`, `POST /v1/models/{id}/activate` | list artifacts; hot swap (resets the monitor windows and drift reference) |
| `POST /v1/replay/{start,pause,resume,stop,speed}`, `GET /v1/replay/status` | in-process replay; start body `{dataset, split, day?, speed?, oracle, fresh, start?, limit?}`. 409 while one runs, and with `fresh: false` when the current run carries another dataset (or none) or the slice lies outside its event-time window |
| `GET /v1/stats`, `GET /healthz`, `GET /readyz`, `/dashboard/` | counters, latency, drift, writer and hub state; liveness; readiness (503 without a model or writer); the static UI |

**Request** (`POST /v1/score`):
`{"transaction_id", "event_time", "amount", "v1", ..., "v28"}`.

- `transaction_id` must match `^[A-Za-z0-9_.:-]{1,64}$`.
- `event_time` is in epoch seconds, between the years 2000 and 2100.
- `amount` is in [0, 1e7], and |v| ≤ 1000.
- Values must be finite numbers. Booleans and strings are not coerced.

**Response (200):**

```json
{"transaction_id": "...", "decision": "ALLOW|REVIEW|BLOCK", "model_decision": "...", "risk": 0.0, "raw_score": 0.0,
 "thresholds": {"t_block": 0.0, "t_review": 0.0}, "reasons": [{"feature", "value", "contribution", "percentile", "text"}],
 "ood": {"flags": ["RANGE", "ZERO_PADDED"], "features": ["v2"]}, "alert": {"alert_id", "kind": "MODEL|OOD|AUDIT", "state"} | null,
 "audit": {"selected": false, "weight": null}, "model_id": "...", "run_id": "...", "decided_at": 0.0,
 "service_time_ms": 0.0, "cached": false}
```

- `risk` is the Platt-calibrated probability.
- `reasons` lists the top positive TreeSHAP contributions. It is computed only for REVIEW, BLOCK, OOD and
  audited rows.
- An alert has kind `OOD` when only the OOD escalation lifted the decision above ALLOW.

**Errors.** Every error body is `{"detail": ...}`.

| code | when |
|---|---|
| 404 | unknown alert, model or run |
| 409 | the same `transaction_id` with a different payload in the same run; opening a run or starting a replay while a replay runs; a replay with `fresh: false` that does not match the current run; changing a terminal alert resolution or acknowledging a resolved alert; activating a model whose artifact is damaged or whose selftest fails |
| 413 | a batch of more than 500 items |
| 422 | validation: a missing or extra field, a non-finite value (a NaN gets 422, never 500), a type error or a value out of bounds. The detail is `[{"loc", "msg", "type"}]`, at most the first 50 errors |
| 503 | fail closed: no model loaded, no open run, the DB writer dead or its queue over 80% full, or a request (such as a large batch) that does not fit in the queue; replay unavailable. The writer is checked before anything is changed, so a refused request can be sent again as is |

## Results

These are the results of the current artifacts, copied from `reports/metrics/*.json`. Val metrics are
in-sample to selection. Test was scored once per dataset, after freezing. Recall is "recall of *known*
frauds". Policy CIs are conditional on the val-fitted thresholds.

### ULB (the benchmark)

<!-- BEGIN generated:ulb -->
| ULB test (59,942 rows, 77 known frauds, one 8-hour window) | value [bootstrap 95% CI] |
|---|---|
| LightGBM PR-AUC (15 leaves, k = 858 trees) | **0.801 [0.711, 0.880]** |
| LR baseline PR-AUC (C = 1, balanced) | 0.752 [0.632, 0.859] |
| ΔPR-AUC LightGBM − LR (paired) | +0.049 [-0.011, +0.123]: numerically better, not statistically established (paired 95% CI includes 0) |
| ROC-AUC LightGBM / LR | 0.980 [0.965, 0.993] / 0.982 [0.967, 0.994] |
| Val PR-AUC, LightGBM / LR (in-sample to selection) | 0.775 / 0.744 |
| Random 5-fold CV PR-AUC (optimism check, not the protocol) | 0.858 |
| IsolationForest / Mahalanobis PR-AUC (unsupervised, reported only) | 0.037 / 0.038 |
| Recall at precision ≥ 0.9 (*oracle*: threshold picked on test) | 0.753 |

| Policy on ULB test (thresholds fitted on val: t_block = 0.584, t_review = 0.0242) | value [95% CI, conditional on the thresholds] |
|---|---|
| Alerts (REVIEW + BLOCK) | 116 = 1.94 [1.58, 2.30] per 1,000; the val-expected rate predicts 102.6 |
| BLOCK | 64 (58 known frauds), precision 0.906 [0.831, 0.971] |
| REVIEW | 52 (4 known frauds) |
| Recall of known frauds (REVIEW + BLOCK) | 0.805 [0.712, 0.889]; 15 missed |
| Recall of known frauds, BLOCK only | 0.753 [0.649, 0.846] |
| Amount recall | 0.714 [0.427, 0.960] |
| Net savings ($5 per alert, $10 per false block) | 5,359 [1,769, 9,509]; BLOCK-only 5,118 |
| Calibration (Platt a = 0.671, b = -0.051) | expected frauds 75.5 [59, 93] vs observed 77; Brier 0.00041 |

Post-hoc stress tests on ULB test (PR-AUC; not used for any choice): reference 0.801; one-sided label flips of 20% / 50% of train frauds 0.791 / 0.760; `is_unbalance` 0.446; + hour-of-day feature 0.799; SMOTE 0.802.

Source: `reports/metrics/eval_ulb.json`, `reports/metrics/train_ulb.json`, `reports/metrics/ablate_ulb.json`.
<!-- END generated:ulb -->

LightGBM is numerically better than the LR baseline on PR-AUC, the primary metric. The paired CI of the difference
includes 0, so the difference is not statistically established. On ROC-AUC the two are level.

### Zenodo v7: not evidence of model quality

<!-- BEGIN generated:zenodo -->
| Zenodo v7 test (12,741 rows, 19 known frauds) | value |
|---|---|
| PR-AUC LightGBM / LR / IsolationForest / Mahalanobis | 1.000 / 1.000 / 1.000 / 1.000 |
| Trees (k) | 1500 (the 1,500-round cap: val AP 1.000 at the cap, best 1.000; reported, not tuned) |
| Policy: BLOCK / REVIEW | 19 (19 known frauds) / 3 (all labelled legit; those labels are unverified) |
| Alerts vs val-expected | 22 vs 37.7 (lower-tail Poisson p = 0.004) |
| Incumbent `fraud_probability` (agreement with logged labels, not a model comparison) | TP 18, FP 3, FN 1; AP 0.937 |

| Stress suite (LightGBM / LR test PR-AUC; ranks from train only) | value |
|---|---|
| Drop {v12, v14, v17, amount} | 1.000 / 1.000 |
| Drop the top 8 separating features | 1.000 / 1.000 |
| Drop the top 12 | 0.763 / 0.863 |
| First top-k drop below PR-AUC 0.9 (LightGBM / LR) | k = 11 / 12 |
| Gaussian noise, mean of 3 seeds: 2 SD; 4 SD | 0.998 / 1.000; 0.679 / 0.829 |
| Shuffled labels | 0.009 / 0.014 |
| Trained on a single fraud (all 53 choices) | LightGBM min 1.000, LR min 1.000 |

Source: `reports/metrics/eval_zenodo_v7.json`, `reports/metrics/ablate_zenodo_v7.json`.
<!-- END generated:zenodo -->

**Separability warning.** These 1.000s show that the classes are separable, as the audit found. They do not
show that the model is good. Every method reaches 1.000, including one trained on a single fraud. The test
alert count is also below the val-expected rate. Treat the Zenodo model as a working demo of the pipeline, not
as a result.

### Transfer and drift

<!-- BEGIN generated:transfer -->
| Transfer and drift (frozen artifacts; offline) | value |
|---|---|
| ULB model on Zenodo val+test: PR-AUC | 1.000 (ranking carries over) |
| ULB model on Zenodo: alerts per 1,000 (model only) | 5.28 vs 1.71 expected (3.1x) and 1.94 on ULB test (2.7x): thresholds do not transfer |
| Zenodo model on ULB test: PR-AUC LightGBM / LR | 0.719 / 0.760 |
| Domain classifier ULB vs Zenodo, held-out ROC-AUC LightGBM / LR | 0.9997 / 0.560 |
| Features with PSI ≥ 0.25 (ULB → Zenodo) | 12 of 29 |
| Score PSI, 1,000-tx windows: ULB test through the ULB model | p50 0.025, max 0.087 over 59 windows |
| Score PSI: Zenodo test through the Zenodo model | p50 0.002, max 0.007 over 12 windows |
| Score PSI: Zenodo test through the ULB model | p50 0.704, max 0.793 over 12 windows; ALARM from n = 200 |
| Poisson alert-rate test on the ULB test stream | 0 false alarms in 59,743 tests |
| OOD envelope false positives (val+test) | ULB 1 / 117,185; Zenodo 0 / 25,567 |

Source: `reports/metrics/transfer.json`.
<!-- END generated:transfer -->

### Realtime

<!-- BEGIN generated:realtime -->
Recorded run `replay-20261224T010104-4516cb`: the ULB test window (59,942 transactions) replayed at max speed, one POST /v1/score per transaction over loopback, with an SSE client and the oracle analyst attached. Setup: server (uvicorn, 1 worker), DB writer, SSE listener and the replay client in one process on one machine (loopback HTTP); shared GIL; Linux-6.18.44-fc-v5705-x86_64-with-glibc2.39.

| single-request latency, ms | n | p50 | p95 | p99 | target p95 |
|---|---|---|---|---|---|
| service time (handler entry → response ready) | 59,942 | 0.235 | 0.396 | 0.540 | ≤ 2 |
| server HTTP time (ASGI middleware) | 59,942 | 0.533 | 0.761 | 0.961 | ≤ 5 |
| loopback client time (httpx) | 59,942 | 1.401 | 1.840 | 2.231 | ≤ 10 |
| decision → SSE receipt (alert events) | 130 | 0.940 | 2.352 | 3.163 | ≤ 50 |
| logged response_time_ms (includes network/DB; provenance unverified) | 56,961 | 372 | 449 | 480 | - |

- **Not like for like.** The logged 372 ms mean (p95 449 ms) is the original system's logged response_time_ms (includes network/DB; provenance unverified). Ours is one machine over loopback. Only single-request latency is compared with it.
- **Counts.** 59,942 of 59,942 requests returned 200; 59,942 scored_tx rows (writer flushed: True). Decisions: BLOCK 64, REVIEW 52, ALLOW 59,826. Alerts: MODEL 116, AUDIT 14.
- **Known frauds.** 62 of 77 alerted; 15 let through as ALLOW. Analyst-confirmed precision (simulated/manual, here the oracle): 0.534 (62 of 116).
- **Throughput.** 660 tx/s in single mode (client, server and writer share one process). Batch pass: 8,031 tx/s, amortized service time p50 0.055 ms per transaction.
- **Online = offline.** 119,884 logged rows recomputed offline: max |diff| raw score 0.0, risk 0.0; decision agreement 1.0.
- **Audit sample.** 14 audits in this run; Horvitz-Thompson estimate of missed frauds 0.0 (se 0.0) against the true 15. Too few audits to estimate anything: see the simulation below.
- **Audit simulation.** Over 10,000 run_ids on ULB test, the mean HT estimate is 18.0 (Monte Carlo 95% interval 11.2 to 24.8) against the true 15 missed known frauds; a single run finds at least one fraud with probability 0.143. Expected audits per run: ULB test 12.1 (0.20 per 1,000), Zenodo test 29.4 (2.31 per 1,000).

Source: `reports/metrics/run_ulb.json`, `reports/metrics/audit_sampling.json`.
<!-- END generated:realtime -->

Notebook `04_realtime_evaluation.ipynb` shows throughput, lag, alerts over event time, parity and feedback,
from `run_ulb.json` and its run DB. Figures are in `reports/figures/` (`model_*`, `transfer_*`, `ablate_*`,
`audit_*`, `realtime_*`, `dashboard*.png`).

## Limitations

- **No entity features.** Neither dataset has customer, card or merchant ids, so velocity or per-entity
  features are impossible.
- **The Zenodo data looks synthetic.** Its observed properties are inconsistent with the README (see the
  audit), and its classes are separable by single features. We don't claim to know how the data was produced.
- **Label bias.** According to the dataset's README, only the incumbent's BLOCKs were reviewed and ALLOWs were
  labelled 0 automatically. The data does not fully match that (11 ALLOW rows carry label 1; claim C08 in the
  audit), but if it is broadly right, the labels are biased towards the incumbent and most ALLOW labels are
  unverified. Comparisons with the incumbent are therefore "agreement with
  logged labels", not model comparisons.
- **A small test set.** ULB test has 77 frauds in one 8-hour evening window, so every ULB test metric has a
  wide CI.
- **The test window was seen during planning.** Planning looked at the ULB test window (for example, in the
  hour-feature check), so the test set is not perfectly fresh.
- **Simulated feedback.** The oracle analyst resolves alerts from held-out labels (`actor = oracle`). The
  audit sample shows the mechanism but is far too small at demo rates to estimate anything.
- **One planned check was cut.** The grouped cross-validation check (item 7 of the plan's cut-list) was not built.
  The evaluation rests on the time split, and random 5-fold CV is reported only to show its optimism.
- **A single process.** One uvicorn worker, with the replay client on the same machine. Latencies are
  loopback numbers, not network numbers, and nothing here tests multiple workers or hosts.

## Repository layout

```
README.md  PLAN.md  pyproject.toml  environment.yml  Makefile  .gitignore  configs/default.toml
conda-osx-arm64.lock  conda-linux-64.lock (full explicit locks)
data/README.md (sources, md5, licences, citations)   data/raw/  data/processed/        (git-ignored)
models/  var/ (SQLite DBs)                                                           (git-ignored)
examples/            v5_paysim_422.json  v5_paysim_ood.json  ulb_test_fraud.json (curl payloads)
reports/metrics/     audit.json  train_<ds>.json  eval_<ds>.json  transfer.json  ablate_<ds>.json  run_ulb.json  audit_sampling.json
reports/figures/     PNG figures written by the commands and notebooks
reports/report_skeleton.md   report outline, Table 1, citations
docs/DEMO.md         5-minute demo runbook (rehearsed)
notebooks/           01_data_audit  02_zenodo_modeling  03_ulb_modeling_and_transfer  04_realtime_evaluation
scripts/             clean_check.sh  demo.sh  results_tables.py  compare_metrics.py
src/fraudrt/
  cli.py  config.py  features.py  explain.py  commands/ (argparse subcommands)
  data/      sources.py  loaders.py  splits.py  fixtures.py  audit.py
  modeling/  lgbm.py  logreg.py  calibration.py  policy.py  metrics.py  evaluate.py  drift.py  transfer.py
             ablations.py  anomaly.py  artifact.py
  serving/   schemas.py  errors.py  registry.py  runs.py  scoring.py  ood.py  idempotency.py  audit_sampler.py
             alerts.py  writer.py  hub.py  monitor.py  app.py  server.py
  replay/    sources.py  clock.py  engine.py  sinks.py  oracle.py  remote.py  record.py  report.py  loadtest.py
  web/static/ index.html  app.js  style.css
tests/  unit/  api/  sse/  data/  e2e/  conftest.py  helpers.py  fakes.py  fixtures/zenodo_v5_extras.csv
```

A model artifact `models/<ds>-lgbm-<timestamp>/` holds `model.txt` (exactly k trees), `metadata.json`,
`baseline_lr.json` and `grid.csv`. `metadata.json` carries the feature order, OOD envelope, Platt parameters,
policy, reason quantiles, drift reference, selftest rows, data md5s, library versions and seed. There are no
pickles.

## Testing

| command | runs | needs |
|---|---|---|
| `make test` (= `pytest`) | unit, API and SSE tests on a tiny synthetic LightGBM built in `tests/conftest.py` | nothing (no data, no network) |
| `make test-data` (= `pytest -m data`) | leakage, policy, artifact (`num_trees == k`), determinism, golden rows, fixture-through-the-API, audit, experiments, live serving and realtime-report tests | `data/processed/`, `models/*-latest`, `reports/metrics/*.json` |
| `make e2e` (= `pytest -m e2e`) | real uvicorn on port 0 with `zenodo_v7-latest`: replays Zenodo Jan 26 (1,900 transactions, 8 frauds) over HTTP with an SSE client; resend idempotency, latency bounds, online = offline, writer flush; CLI replay and report-run; a small record-run | the same |

- **Markers.** `pyproject.toml` sets `addopts = "-q -m 'not e2e and not data'"`. The last `-m` on the
  command line wins, so `-m data` and `-m e2e` override the default.
- **What `make test-data` needs.** Some of these tests check the reports against the models, so the reports in
  `reports/metrics/` must describe your current `models/*-latest`. The committed reports describe the models they
  were made from, and models are not committed. After `make data train`, run
  `make audit evaluate transfer ablate record-run notebooks` first (or just `make all`).
- **Skips.** Data and e2e tests skip with a clear message when `data/processed` or a model is missing
  (`tests/helpers.py`: `require_processed`, `require_model`). Tests of a report that was made from another model
  skip too, and name the make target that regenerates it.
- **Async tests** use `@pytest.mark.anyio` on the asyncio backend.
- **Test bounds.** The tests use looser latency bounds than the targets.

## Reproducibility

- **Exact pins.** `environment.yml` pins every direct dependency (Python 3.12.13, numpy 2.5.2, pandas 3.0.6,
  scikit-learn 1.9.1, LightGBM 4.7.0, FastAPI 0.162 via `fastapi-core`, Starlette 1.10, uvicorn 0.54, pydantic
  2.14, httpx 0.28, httpx2 2.16 for Starlette's TestClient, pytest 9.2, ...). `conda-osx-arm64.lock` and
  `conda-linux-64.lock` are the full explicit locks with md5s (`make lock`). To rebuild the env from one exactly,
  run `conda create -n fraud --file conda-<platform>.lock`, then `make env`: it keeps the env and does the pip and
  kernel steps.
- **Across platforms.** Retraining on Linux x86-64 chose the same configurations, tree counts and thresholds as on
  macOS arm64, and every number in the two `train_*.json` files agreed to a relative difference below 1e-13
  (timings ignored). Latency and throughput depend on the machine.
- **Determinism.** LightGBM trains with `deterministic=True, force_row_wise=True, seed=42`, and serving uses
  `num_threads=1`. Splits are fixed time intervals with asserted counts. Bootstraps are seeded. An audit sample
  is a pure function of `(run_id, transaction_id)`.
- **Golden values regenerate in the env.** conda-forge's LightGBM is a different binary from the pip wheel
  used during planning. The artifact's selftest rows and the golden-row tests are therefore regenerated inside
  the `fraud` env, and the planning numbers are checked with tolerances (each metrics file has a
  `planning_check` section).
- **`make clean-check`** checks that the repository rebuilds from its own files.
  - It copies the non-ignored files (`git ls-files -co --exclude-standard`) to a fresh temp dir and symlinks
    `data/raw` to the original.
  - It runs `make all` there with the same Python. `PYTHONPATH` and `FRAUDRT_ROOT` point at the copy, so the
    copy's code runs, not the editable install.
  - It reports the elapsed time, the status, whether the original `data/raw` changed, and how the regenerated
    metrics compare with the ones in the original tree (`scripts/compare_metrics.py`).
  - It never runs `git clean` and never writes into the original tree. The temp dir is kept for inspection.
  - **Last run (2026-12-24, Linux x86-64 cloud VM, 4 cores, 16 GB):** PASS in 17 min 44 s, with 422 default, 60 data and
    3 e2e tests passing and all four notebooks executed. The `train_*`, `eval_*`, `transfer` and `ablate_*` numbers
    match the committed ones to a relative difference below 1e-13. In `audit.json`, five ULB learning-curve
    summaries moved by up to 0.16% (the two runs used different thread counts); no claim uses them.
    Online = offline was bit-exact, and `data/raw` was unchanged.
  - **Earlier macOS run (2026-12-24, Apple M5, 10 cores, 16 GB; before the later code fixes):** PASS in 11 min 29 s. Every step of `make all`
    succeeded, including the default tests, `-m data` and `-m e2e`, and all four notebooks. The regenerated
    `audit`, `train_*`, `eval_*`, `transfer` and `ablate_*` JSONs match the original tree's in every
    compared numeric field (max relative difference 0; timings and paths are ignored). `run_ulb.json` and
    `audit_sampling.json` depend on the run (new run_id, new audit sample, new timings), so they differ as
    expected. The rerun's own online = offline check was again bit-exact (max |diff| 0). `data/raw` was
    unchanged.

## Data, licences and citations

See [`data/README.md`](data/README.md) for the sources table (URLs, bytes, md5s), the ULB fallback, the
canonical frame, the splits, and what never to commit.

- **Zenodo v7 (modeling data):** Fatah & Rashid (2026), *A Deployment-Derived Online Banking Fraud Detection
  Inference-Log Dataset from a Live Cloud-Based Deep Learning System*, Zenodo, doi:10.5281/zenodo.21511985.
  CC BY 4.0.
- **Zenodo v5 (fixture and the v5 ≡ v7 proof only):** Fatah & Rashed (2026), *A Production-Collected Online
  Banking Fraud Detection Dataset from a Live Cloud-Based Deep Learning System*, doi:10.5281/zenodo.20359708.
  Concept DOI 10.5281/zenodo.20030064; CC BY 4.0. The surname is spelled differently in the two versions.
- **ULB credit-card data:** Machine Learning Group, ULB, via Kaggle; licence ODbL / DbCL. See Dal Pozzolo et
  al. 2015 (IEEE SSCI, doi:10.1109/SSCI.2015.33) and Dal Pozzolo et al. 2014 (ESWA 41(10),
  doi:10.1016/j.eswa.2014.02.026).
- **Code:** MIT (`pyproject.toml`).
