# 5-minute demo runbook

The demo uses about 60 s replay slices (`--start` / `--limit`). Every command below was rehearsed. The
observations are at the end.

There are two ways to run it:

- **Live (recommended for presenting).** Use the commands in "Runbook" with the dashboard open.
- **Scripted.** `make demo` (= `scripts/demo.sh`) runs steps 2-6 against its own server, on a free port with
  a scratch DB in a temp dir, and stops the server on exit. In a terminal it pauses before each step: Enter
  continues, and so does a 120 s timeout. With `DEMO_PAUSE=0`, or without a terminal, it runs straight
  through in about 2 minutes. `DEMO_OPEN=1` also opens the dashboard in the browser
  (`open` on macOS, `xdg-open` on Linux).

## Before the demo

- Prerequisites (once): `make env data train evaluate record-run`.
  - `models/zenodo_v7-latest` and `models/ulb-latest` must exist.
  - `reports/metrics/run_ulb.json` must exist for step 6.
- **Terminal 1, the server**, on a scratch DB so the demo does not mix with earlier runs:

  ```bash
  conda activate fraud
  rm -f /tmp/fraudrt-demo.sqlite*
  fraudrt serve --port 8000 --db /tmp/fraudrt-demo.sqlite      # model zenodo_v7-latest (the default)
  ```

  If port 8000 is taken, use `--port 8010` and change the URL below. `--port 0` picks a free port and
  prints the dashboard URL.
- **Browser:** open `http://127.0.0.1:8000/dashboard/` and type an analyst name in the header.
- **Terminal 2:** `conda activate fraud`, `cd` to the repo, and set `URL=http://127.0.0.1:8000`.
- **Slides:** architecture (from the README) and limitations.

## Runbook

| # | time | what | command / action |
|---|---|---|---|
| 1 | 0:00-0:30 | Architecture slide | the README diagram: one process, event loop, DbWriter thread, SSE |
| 2 | 0:30-1:30 | Zenodo test slice at 3,600× with the Zenodo model. Open an alert's reasons; click **Confirm fraud** / **False alarm** | `fraudrt replay --url $URL --dataset zenodo --split test --start 1900 --limit 4600 --speed 3600`, or the dashboard Replay panel: Dataset `zenodo_v7`, Split `test`, Speed 3600, Start row 1900, Limit 4600, then **Start** |
| 3 | about 30 s into step 2 | Activate the ULB model mid-replay: MODEL_MISMATCH at once, **DRIFT_ALARM within about 5 s**, later ALERT_RATE | dashboard Models panel → **Activate** `ulb-latest`, or `curl -s -X POST $URL/v1/models/ulb-latest/activate` |
| 4 | 1:30-2:40 | ULB test slice at 60× with the ULB model: realistic precision (some REVIEW alerts are false alarms) | `fraudrt replay --url $URL --dataset ulb --split test --start 0 --limit 8600 --speed 60` |
| 5 | 2:40-3:30 | curl the examples: 422, OOD REVIEW, BLOCK | see below |
| 6 | 3:30-4:15 | Single-request latency vs the logged 372 ms | `fraudrt report-run` |
| 7 | 4:15-5:00 | Limitations slide | README → Limitations |

**Step 2, working in the alert queue.** While the pointer is over the alert list, or a control in it has the keyboard
focus, the rows stay in place and new alerts are only counted ("N new · held while you are in the list"). Move out of
the list to show them.

**One replay at a time.** Don't press the dashboard's **Start** while a `fraudrt replay` from terminal 2 is running. It
opens a new run, and the command-line replay then stops with an error (exit 1).

**Step 3 fallback** (if the hot swap fails): Ctrl-C terminal 1, then restart with the ULB model and replay
Zenodo into it.

```bash
fraudrt serve --port 8000 --db /tmp/fraudrt-demo-fallback.sqlite --model ulb-latest
fraudrt replay --url $URL --dataset zenodo --split test --start 1900 --limit 2300 --speed 3600   # about 30 s
```

MODEL_MISMATCH shows as soon as the replay starts, and DRIFT_ALARM within about 4 s.

**Step 5, the curl examples.** Open a fresh run first. Within one run, a re-sent `transaction_id` returns
the stored response (`"cached": true`), even from before a model swap.

```bash
H='Content-Type: application/json'
curl -s -X POST -H "$H" -d '{"kind": "manual", "label": "curl examples"}' $URL/v1/runs
curl -s -w '\nHTTP %{http_code}\n' -H "$H" -d @examples/v5_paysim_422.json $URL/v1/score   # PaySim row as-is
curl -s -w '\nHTTP %{http_code}\n' -H "$H" -d @examples/v5_paysim_ood.json $URL/v1/score   # time repaired
curl -s -w '\nHTTP %{http_code}\n' -H "$H" -d @examples/ulb_test_fraud.json $URL/v1/score  # a ULB test fraud
```

What to point at:

- **The 422 body.** It names `event_time`, `v2`, `v3` and `v4`, with only `loc`, `msg` and `type` for each
  error. The input is never echoed back.
- **The OOD response.** `"decision": "REVIEW"` while `"model_decision": "ALLOW"`, with
  `"ood": {"flags": ["RANGE", "ZERO_PADDED"]}` and an alert of kind `OOD`.
- **The BLOCK response.** Its three reason chips read like "v14 = -14.27, lower than 99.9% of legitimate
  transactions".

**After the demo**, show that the clicks were recorded. The DB can be read while the server runs. The `sqlite3`
command comes with macOS; on Linux install it first, or use only the second command:

```bash
sqlite3 -readonly -header -column /tmp/fraudrt-demo.sqlite \
  "SELECT label_source, actor, label, COUNT(*) AS n FROM feedback GROUP BY 1, 2, 3;"
fraudrt feedback export --db /tmp/fraudrt-demo.sqlite --format csv | head
```

Then Ctrl-C terminal 1. The server exits with code 0.

**Talking points.**

- Step 2:
  - Every alert carries its reasons (TreeSHAP, phrased against legitimate-training percentiles).
  - AUDIT alerts are random ALLOW rows sent for review: the label-bias mechanism.
- Step 3:
  - Score PSI against the model's own val reference jumps to about 0.7.
  - The model ranks Zenodo well, but its thresholds do not transfer: it alerts at about 3× its expected rate
    (`reports/metrics/transfer.json`).
- Step 4:
  - BLOCK is precise. REVIEW holds the payment for an analyst, so many REVIEWs are false alarms, which is
    the intended trade-off.
- Step 6:
  - The logged number is "logged response_time_ms (includes network/DB; provenance unverified)". Ours is one
    machine over loopback. The two are not like for like.
  - Only single-request latency is compared with it.

## Rehearsal observations

Rehearsed on 2026-12-24 on the development machine (macOS arm64, `fraud` env), headless (no browser). The
dashboard buttons call the same endpoints the rehearsal used: `POST /v1/replay/start`,
`POST /v1/models/{id}/activate` and `POST /v1/alerts/{id}/resolve`. Dashboard screenshots from the M8 browser
check are in `reports/figures/dashboard*.png`. These are informal timings from single runs, not results.

**Run A: `scripts/demo.sh` with `DEMO_PAUSE=0`** (server on a free port, scratch DB in a temp dir).
The whole script took 122 s.

| step | observed |
|---|---|
| 2: Zenodo test rows 1900-6499 (2026-01-26 01:04 to 2026-01-28 13:18 UTC, 14 labelled frauds) at 3,600× over HTTP (single mode) | 4,600 tx in 60.2 s (76.4 tx/s), all 200, max lag 0.02 s. First 30 s on the Zenodo model: 13 alerts (10 BLOCK, 3 AUDIT), about 26 per minute. All 14 labelled frauds alerted over the slice |
| 3: `POST /v1/models/ulb-latest/activate` at 30 s | MODEL_MISMATCH at once. **DRIFT_ALARM 4.9 s after the swap** (score PSI 0.755 over n = 340). ALERT_RATE 25 s after the swap (9 alerts in the last 1,000 vs 1.7 expected, Poisson p = 7.6e-05). Next 30 s on the ULB model: 17 alerts (4 BLOCK, 9 REVIEW, 3 OOD, 1 AUDIT). Service time over the whole slice: p50 0.385 ms, p95 0.758 ms; client p95 3.24 ms |
| 4: ULB test rows 0-8599 (the first event-hour of the test window, 16:00-17:00 nominal UTC, 8 labelled frauds) at 60× | 8,600 tx in 59.6 s (144.4 tx/s), max lag 0.05 s. **19 MODEL alerts (7 BLOCK, 12 REVIEW), about 19 per minute.** 7 of 8 labelled frauds alerted. Score PSI 0.011-0.028 (OK). Service time p50 0.256 ms, p95 0.630 ms |
| 5: curl in a fresh run (ULB model active) | `v5_paysim_422.json` → 422 (event_time, v2, v3, v4). `v5_paysim_ood.json` → 200 REVIEW, model alone ALLOW, risk 3.5e-05, OOD [RANGE, ZERO_PADDED], alert OOD. `ulb_test_fraud.json` → 200 BLOCK, risk 0.998, alert MODEL |
| 6: `fraudrt report-run` | prints the latency table from `reports/metrics/run_ulb.json` next to the logged row "logged response_time_ms (includes network/DB; provenance unverified)": mean 372, p95 449 ms |
| end | the server was stopped by the script (SIGINT) |

The same `ulb_test_fraud.json` is also a BLOCK under the Zenodo model (risk 0.993, in a probe before
the demo).

**Run B: the fallback** (`fraudrt serve --port 0 --db <scratch> --model ulb-latest`), with the dashboard's
in-process replay started through `POST /v1/replay/start` (`{"dataset": "zenodo_v7", "split": "test",
"speed": 3600, "start": 1900, "limit": 2300}`).

| check | observed |
|---|---|
| drift | MODEL_MISMATCH at replay start. **DRIFT_ALARM and ALERT_RATE 3.8 s after the start** (score PSI 0.681 over n = 310) |
| replay | 2,300 tx in 29.8 s (about 77 tx/s, batch mode in-process); 19 alerts (18 MODEL, 1 OOD); all 10 labelled frauds alerted |
| a human resolve (what the False-alarm button sends) | FALSE_POSITIVE → 200. The same again → 200, unchanged. CONFIRMED_FRAUD afterwards → 409. One feedback row (ALERT_REVIEW, human), visible with `sqlite3 -readonly` while the server ran. `fraudrt feedback export` printed it with the usage rules |
| error paths | a batch of 501 → 413. A resend → 200 `cached: true`. The same id with a changed amount → 409. A NaN in the body → 422 (not 500). An extra field → 422 `extra_forbidden`. A batch [good, string v1] → [200, 422] |
| shutdown | SIGINT → exit code 0 after 0.22 s (no browser connected) |

These slices are busier than the planning estimates (about 9 alerts per minute on Zenodo at 3,600× and 15
on ULB at 60×). They were picked to contain alerts: Zenodo rows 1900-6499 hold 14 of the 19 test frauds. Over
the whole ULB test window, the model raises 116 MODEL alerts in 8 event-hours (`reports/metrics/eval_ulb.json`).
That is about 14.5 per minute at 60×.
