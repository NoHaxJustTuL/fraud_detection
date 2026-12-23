#!/usr/bin/env bash
# The 5-minute demo of docs/DEMO.md, scripted (`make demo`).
#
# Starts `fraudrt serve` on a free port with a scratch DB (in a temp dir, never var/), then:
#   1. replays a Zenodo test slice at 3,600x with the Zenodo model and hot-swaps to the ULB model mid-replay
#      (the DRIFT ALARM banner appears; the script times it);
#   2. replays a ULB test slice at 60x with the ULB model;
#   3. curls the three examples/ payloads in a fresh run (422, OOD REVIEW, BLOCK);
#   4. runs `fraudrt report-run` (latency vs the logged 372 ms);
#   5. shows the feedback rows your Confirm / False-alarm clicks wrote.
# Open the dashboard URL it prints. It never waits forever: between steps it pauses only when run in a terminal
# (Enter continues; DEMO_PAUSE_S seconds, default 120, also continue; DEMO_PAUSE=0 disables pauses), and the
# server is stopped on exit (also on Ctrl-C).
#
# Environment: PYTHON, DEMO_DIR, DEMO_OPEN=1 (open the dashboard in the browser), DEMO_PAUSE, DEMO_PAUSE_S,
#   DEMO_ZENODO_START/LIMIT/SPEED (default 1900 / 4600 / 3600), DEMO_SWAP_AFTER_S (default 30),
#   DEMO_ULB_START/LIMIT/SPEED (default 0 / 8600 / 60).
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"
PYTHON="${PYTHON:-python3}"
export PYTHONPATH="$ROOT/src" FRAUDRT_ROOT="$ROOT"
DEMO_DIR="${DEMO_DIR:-$(mktemp -d "${TMPDIR:-/tmp}/fraudrt-demo.XXXXXX")}"
mkdir -p "$DEMO_DIR"
DB="$DEMO_DIR/demo.sqlite"
SERVE_LOG="$DEMO_DIR/serve.log"
ZEN_START="${DEMO_ZENODO_START:-1900}" ZEN_LIMIT="${DEMO_ZENODO_LIMIT:-4600}" ZEN_SPEED="${DEMO_ZENODO_SPEED:-3600}"
SWAP_AFTER="${DEMO_SWAP_AFTER_S:-30}"
ULB_START="${DEMO_ULB_START:-0}" ULB_LIMIT="${DEMO_ULB_LIMIT:-8600}" ULB_SPEED="${DEMO_ULB_SPEED:-60}"

fraudrt() { $PYTHON -m fraudrt.cli "$@"; }
step() { printf '\n\033[1m== %s\033[0m\n' "$*"; }
pause() {
  if [ -t 0 ] && [ "${DEMO_PAUSE:-1}" != 0 ]; then
    read -r -t "${DEMO_PAUSE_S:-120}" -p "-- Enter: $* " _ || echo
  fi
}
json() { $PYTHON -c "import json, sys; d = json.load(sys.stdin); print($1)"; }

SERVER_PID=""
REPLAY_PID=""
cleanup() {
  [ -z "$REPLAY_PID" ] || kill "$REPLAY_PID" 2>/dev/null || true
  if [ -n "$SERVER_PID" ] && kill -0 "$SERVER_PID" 2>/dev/null; then
    kill -INT "$SERVER_PID" 2>/dev/null || true
    for _ in $(seq 1 50); do kill -0 "$SERVER_PID" 2>/dev/null || break; sleep 0.1; done
    kill -TERM "$SERVER_PID" 2>/dev/null || true
    echo "server stopped (log: $SERVE_LOG)"
  fi
}
trap cleanup EXIT
trap 'exit 130' INT TERM

for m in zenodo_v7-latest ulb-latest; do
  [ -e "$ROOT/models/$m" ] || { echo "error: models/$m missing: run 'make train' first"; exit 2; }
done

step "0. fraudrt serve --port 0 --db $DB  (model zenodo_v7-latest)"
$PYTHON -m fraudrt.cli serve --port 0 --db "$DB" --model zenodo_v7-latest > "$SERVE_LOG" 2>&1 &
SERVER_PID=$!
URL=""
for _ in $(seq 1 150); do
  URL="$(sed -n 's#^fraudrt dashboard: \(http://[^/]*\)/dashboard/.*#\1#p' "$SERVE_LOG" | head -1)"
  [ -n "$URL" ] && curl -sf "$URL/readyz" >/dev/null 2>&1 && break
  kill -0 "$SERVER_PID" 2>/dev/null || { cat "$SERVE_LOG"; echo "error: the server exited"; exit 1; }
  sleep 0.2
done
[ -n "$URL" ] || { cat "$SERVE_LOG"; echo "error: the server did not become ready"; exit 1; }
echo "dashboard: $URL/dashboard/"
if [ "${DEMO_OPEN:-0}" = 1 ]; then
  if [ "$(uname -s)" = Darwin ]; then OPENER=open; else OPENER=xdg-open; fi
  if command -v "$OPENER" >/dev/null; then
    "$OPENER" "$URL/dashboard/" >/dev/null 2>&1 || echo "$OPENER failed: open the URL above yourself"
  else
    echo "$OPENER not found: open the URL above yourself"
  fi
fi
pause "start the Zenodo replay"

step "1. Zenodo test slice (--start $ZEN_START --limit $ZEN_LIMIT) at ${ZEN_SPEED}x; ULB model activated after ${SWAP_AFTER}s"
echo "   open an alert's reasons; click Confirm / False alarm"
$PYTHON -m fraudrt.cli replay --url "$URL" --dataset zenodo_v7 --split test --start "$ZEN_START" \
  --limit "$ZEN_LIMIT" --speed "$ZEN_SPEED" &
REPLAY_PID=$!
sleep "$SWAP_AFTER"
echo "-- POST /v1/models/ulb-latest/activate"
if ACT="$(curl -sf -X POST "$URL/v1/models/ulb-latest/activate")"; then
  T_ACT="$(printf '%s' "$ACT" | json 'd["activated_at"]')"
  echo "   active: $(printf '%s' "$ACT" | json 'd["model_id"]') (was $(printf '%s' "$ACT" | json 'd["prev_model_id"]'))"
  ALARM=""
  for _ in $(seq 1 120); do
    ALARM="$(curl -sf "$URL/v1/stats" | json "next((b['at'] for b in d['banners'] if b['code'] == 'DRIFT_ALARM' and b['active']), '')")"
    [ -n "$ALARM" ] && break
    sleep 0.25
  done
  if [ -n "$ALARM" ]; then
    $PYTHON -c "print(f'   DRIFT_ALARM banner {float($ALARM) - float($T_ACT):.1f} s after the swap')"
    curl -sf "$URL/v1/stats" | json "'   banners: ' + ', '.join(b['code'] for b in d['banners'] if b['active']) + f\"; score PSI {d['drift']['score_psi']:.3f} over n = {d['drift']['n']}\""
  else
    echo "   no DRIFT_ALARM within 30 s (see the dashboard)"
  fi
else
  echo "   hot swap failed. Fallback: stop the server, run 'fraudrt serve --model ulb-latest', replay Zenodo again"
fi
wait "$REPLAY_PID" || true
REPLAY_PID=""
pause "start the ULB replay"

step "2. ULB test slice (--start $ULB_START --limit $ULB_LIMIT) at ${ULB_SPEED}x with the ULB model"
fraudrt replay --url "$URL" --dataset ulb --split test --start "$ULB_START" --limit "$ULB_LIMIT" --speed "$ULB_SPEED" ||
  true
pause "curl the examples"

step "3. curl examples/ in a fresh run (model ulb-latest)"
curl -sf -X POST -H 'Content-Type: application/json' -d '{"kind": "manual", "label": "curl examples"}' \
  "$URL/v1/runs" | json '"   run " + d["run_id"]'
for ex in v5_paysim_422 v5_paysim_ood ulb_test_fraud; do
  out="$(curl -s -w '\n%{http_code}' -H 'Content-Type: application/json' -d @"$ROOT/examples/$ex.json" "$URL/v1/score")"
  code="${out##*$'\n'}"
  body="${out%$'\n'*}"
  if [ "$code" = 200 ]; then
    printf '%s' "$body" | json "f'   $ex.json -> 200 {d[\"decision\"]} (model alone {d[\"model_decision\"]}, risk {d[\"risk\"]:.4g}, OOD {d[\"ood\"][\"flags\"]}, alert {(d[\"alert\"] or {}).get(\"kind\")})'"
  else
    printf '%s' "$body" | json "f'   $ex.json -> $code: ' + '; '.join(e['loc'][-1] + ' ' + e['msg'] for e in d['detail'])"
  fi
done
pause "report-run"

step "4. fraudrt report-run (reports/metrics/run_ulb.json)"
fraudrt report-run || echo "   (no run report yet: make record-run)"

step "5. feedback written by your clicks"
if command -v sqlite3 >/dev/null; then
  echo "   feedback rows: $(sqlite3 -readonly "$DB" 'SELECT COUNT(*) FROM feedback;' 2>/dev/null || echo '?')"
  sqlite3 -readonly -header -column "$DB" \
    "SELECT label_source, actor, label, COUNT(*) AS n FROM feedback GROUP BY 1, 2, 3 ORDER BY 1, 2, 3;" || true
else
  echo "   (no sqlite3 command here; the export below lists the same rows)"
fi
echo "   export: $PYTHON -m fraudrt.cli feedback export --db $DB"
echo "   scratch dir: $DEMO_DIR"
pause "stop the server"
