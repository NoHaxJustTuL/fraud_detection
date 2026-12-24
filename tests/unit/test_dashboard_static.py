"""The static dashboard (src/fraudrt/web/static): served by the app, offline-only, and wired to the real
contract (SSE event names, endpoints and methods, DOM ids). When node is available, the DOM-free state logic
in app.js (SSE reducers, optimistic actions, bounds) is exercised with a scripted event sequence."""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
from pathlib import Path

import pytest
from fakes import RecordingHub, RecordingMonitor, RecordingWriter
from fastapi.routing import APIRoute
from fastapi.testclient import TestClient

from fraudrt.serving.app import STATIC_DIR, create_app
from fraudrt.serving.hub import EVENTS, LOSSY_EVENTS, RELIABLE_EVENTS

INDEX = STATIC_DIR / "index.html"
APP_JS = STATIC_DIR / "app.js"
STYLE = STATIC_DIR / "style.css"
NODE = shutil.which("node") or ("/opt/homebrew/bin/node" if Path("/opt/homebrew/bin/node").is_file() else None)
CONTRACT_EVENTS = {"snapshot", "tx", "alert", "alert_update", "stats", "drift", "banner", "model", "reset", "replay", "rejected"}
BANNER_CODES = {"DRIFT_ALARM", "DRIFT_WARN", "ALERT_RATE", "OOD_RATE", "MODEL_MISMATCH", "WRITER"}


def read(path: Path) -> str:
    return path.read_text(encoding="utf-8")


@pytest.fixture
def app(tmp_config):
    return create_app(tmp_config, writer=RecordingWriter(), hub=RecordingHub(), monitor=RecordingMonitor(),
                      start_background=False, replay=None)


def endpoint_table() -> dict[str, tuple[str, str]]:
    """``ENDPOINTS`` in app.js: key -> (method, path template)."""
    block = re.search(r"const ENDPOINTS = Object\.freeze\(\{(.*?)\}\);", read(APP_JS), re.S)
    assert block, "app.js must declare its endpoints in one ENDPOINTS table"
    pairs = re.findall(r'(\w+): "(GET|POST) (/v1/[^"]*)"', block.group(1))
    assert pairs
    return {k: (m, p) for k, m, p in pairs}


def sse_handler_names() -> set[str]:
    block = re.search(r"const SSE_HANDLERS = \{(.*?)\n  \};", read(APP_JS), re.S)
    assert block, "app.js must declare its SSE reducers in one SSE_HANDLERS table"
    return set(re.findall(r"^    (\w+)\(s, p", block.group(1), re.M))


# ------------------------------------------------------------------------------------ serving
def test_dashboard_is_served_by_the_app(app):
    with TestClient(app) as client:
        r = client.get("/dashboard/")
        assert r.status_code == 200 and r.headers["content-type"].startswith("text/html")
        html = r.text
        assert '<script src="app.js" defer></script>' in html and 'href="style.css"' in html
        # every local asset the page references is served from /dashboard/
        refs = re.findall(r'(?:src|href)="([^"#][^"]*)"', html)
        local = [u for u in refs if not u.startswith("data:")]
        assert set(local) == {"style.css", "app.js"}
        for ref, ctype in (("app.js", "javascript"), ("style.css", "text/css")):
            a = client.get(f"/dashboard/{ref}")
            assert a.status_code == 200 and ctype in a.headers["content-type"]
        assert client.get("/", follow_redirects=False).headers["location"] == "/dashboard/"


def test_static_files_reference_no_external_urls():
    files = [p for p in STATIC_DIR.iterdir() if p.is_file()]
    assert {INDEX, APP_JS, STYLE} <= set(files)
    for p in files:
        text = read(p)
        assert not re.search(r"https?://", text, re.I), f"{p.name} references an external URL"
        assert not re.search(r"""(?:src|href)\s*=\s*["']//""", text), f"{p.name} has a protocol-relative URL"
        assert "@import" not in text
        for url in re.findall(r"url\(([^)]*)\)", text):
            assert url.strip("'\" ").startswith("data:"), f"{p.name}: url({url}) is not inline"


def test_app_js_has_no_html_injection_sinks():
    js = read(APP_JS)
    for sink in ("innerHTML", "outerHTML", "insertAdjacentHTML", "document.write", "eval(", "new Function"):
        assert sink not in js, f"app.js uses {sink}"
    # every network call goes through the endpoint table: one fetch (in api()) and one EventSource
    assert js.count("fetch(") == 1 and js.count("new EventSource(") == 1


# ----------------------------------------------------------------------------- contract wiring
def test_app_js_handles_every_sse_event_of_the_contract():
    names = sse_handler_names()
    assert EVENTS == RELIABLE_EVENTS | LOSSY_EVENTS == CONTRACT_EVENTS
    assert names == set(EVENTS), f"missing {set(EVENTS) - names}, unknown {names - set(EVENTS)}"
    # listeners are registered from the table, so every handled name is subscribed on the EventSource
    assert "for (const name of Object.keys(D.SSE_HANDLERS)) es.addEventListener(name" in read(APP_JS)


def test_app_js_endpoints_exist_in_the_app_routes(app):
    table = endpoint_table()
    routes = {(m, r.path) for r in app.routes if isinstance(r, APIRoute) for m in r.methods}
    for key, (method, path) in table.items():
        assert (method, path) in routes, f"{key}: {method} {path} is not a route of the app"
    js = read(APP_JS)
    after_table = js[re.search(r"const ENDPOINTS = Object\.freeze\(\{.*?\}\);", js, re.S).end():]
    unused = {k for k in table if f'"{k}"' not in after_table}
    assert not unused, f"endpoint keys never called: {unused}"
    # no API path literal outside the table
    literals = set(re.findall(r'"((?:GET |POST )?/v1/[^"\s]*)"', js))
    assert literals == {f"{m} {p}" for m, p in table.values()}
    assert ("GET", "/v1/stream") in table.values()
    assert {("POST", "/v1/alerts/{alert_id}/ack"), ("POST", "/v1/alerts/{alert_id}/resolve"),
            ("GET", "/v1/feedback/summary"), ("POST", "/v1/models/{model_id}/activate"),
            ("POST", "/v1/replay/start"), ("GET", "/v1/replay/status")} <= set(table.values())


def test_api_calls_send_json_and_resolve_against_the_page():
    js = read(APP_JS)
    assert 'init.headers["Content-Type"] = "application/json"' in js
    assert 'new URL("../", window.location.href)' in js  # /dashboard/ -> API at /v1/... (also behind a prefix)


def test_dom_ids_used_by_app_js_exist_in_index_html():
    js, html = read(APP_JS), read(INDEX)
    ids = set(re.findall(r'id="([\w-]+)"', html))
    used = set(re.findall(r'byId\("([\w-]+)"\)', js)) | set(re.findall(r'setText\("([\w-]+)"', js))
    kpis = set(re.findall(r'setKpi\("([\w-]+)"', js))
    used |= kpis | {k + "-sub" for k in kpis}
    used |= {f"tab-{q}" for q in ("open", "audit", "resolved")} | {"js-errors", "favicon"}
    assert used - ids == set(), f"ids used by app.js but missing in index.html: {sorted(used - ids)}"
    assert len(kpis) == 10


def test_index_html_labels_and_accessibility_basics():
    html = read(INDEX)
    assert '<html lang="en">' in html
    assert "analyst-confirmed precision (simulated/manual)" in html
    assert 'id="js-errors"' in html and 'role="tablist"' in html
    for canvas in re.findall(r"<canvas[^>]*>", html):
        assert 'role="img"' in canvas and "aria-label=" in canvas
    for q in ("open", "audit", "resolved"):
        assert f'data-queue="{q}"' in html
    assert BANNER_CODES == set(re.findall(r'"([A-Z_]+)"', re.search(r"BANNER_CODES = Object\.freeze\(\[(.*?)\]\)", read(APP_JS)).group(1)))


# ---------------------------------------------------------------------------------- node checks
@pytest.mark.skipif(NODE is None, reason="node not installed")
def test_app_js_parses():
    r = subprocess.run([NODE, "--check", str(APP_JS)], capture_output=True, text=True, timeout=30)
    assert r.returncode == 0, r.stderr


NODE_SCENARIO = r"""
const D = require(process.env.APP_JS);
const out = {};
out.handlers = Object.keys(D.SSE_HANDLERS).sort();
const s = D.createStore();
const now = 1800000000000;
const live = {nowMs: now, sinceOpenMs: 10000};
const A = (id, kind, decision, state, t) => ({alert_id: id, run_id: "R1", transaction_id: "T" + id, kind, state, decision,
  risk: 0.9, amount: 10, event_time: 1769385600, model_id: "m", reasons: [], ood_flags: [],
  audit_weight: kind === "AUDIT" ? 500 : null, decided_at: t, created_at: t, updated_at: t,
  resolution: null, analyst: null, actor: null, note: null});
const run = {run_id: "R1", kind: "manual", dataset: "zenodo_v7", split: "test"};
D.applyEvent(s, "snapshot", {boot_id: "b1", run, model: {model_id: "m", dataset: "zenodo_v7", expected_alerts_per_1000: 3},
  alerts: [A("a1", "MODEL", "BLOCK", "NEW", 1), A("a2", "AUDIT", "ALLOW", "NEW", 2)], stats: {n_scored: 10},
  drift: {psi_state: "OK"}, banners: [{code: "DRIFT_ALARM", level: "alarm", message: "x", active: true, at: 1}],
  replay: null, server_time: now / 1000}, {nowMs: now, sinceOpenMs: 0});
out.afterSnapshot = {counts: D.queueCounts(s), replayAvailable: s.replayAvailable, banners: [...s.banners.keys()], match: D.modelMatch(s)};
D.applyEvent(s, "alert", A("a3", "OOD", "REVIEW", "NEW", (now - 5) / 1000), live);
D.applyEvent(s, "alert", A("a4", "MODEL", "REVIEW", "NEW", (now - 60000) / 1000), {nowMs: now, sinceOpenMs: 100});
out.d2d = D.d2dSummary(s);
out.tiers = D.tierCounts(s);
D.applyEvent(s, "alert", Object.assign(A("x9", "MODEL", "BLOCK", "NEW", 3), {run_id: "OTHER"}), live);
out.otherRunIgnored = !s.alerts.has("x9");
const b = D.beginAction(s, "a1", "confirm");
out.optimistic = {begin: b, queue: D.queueOf(D.effectiveState(s, "a1", "NEW"), "MODEL"), counts: D.queueCounts(s)};
out.doubleBegin = D.beginAction(s, "a1", "false_alarm").ok;
D.finishAction(s, "a1", {ok: false, status: 409, data: {detail: "already resolved"}, error: D.errorText(409, {detail: "already resolved"})});
out.reverted = {state: D.effectiveState(s, "a1", s.alerts.get("a1").state), error: s.errors.get("a1"), counts: D.queueCounts(s)};
D.beginAction(s, "a2", "ack");
D.applyEvent(s, "alert_update", Object.assign(A("a2", "AUDIT", "ALLOW", "ACKNOWLEDGED", 2), {updated_at: 5, analyst: "ann", actor: "human"}), live);
out.ackReconciled = {pending: s.pending.has("a2"), state: s.alerts.get("a2").state};
D.applyEvent(s, "alert_update", Object.assign(A("a2", "AUDIT", "ALLOW", "NEW", 2), {updated_at: 4}), live);
out.staleIgnored = s.alerts.get("a2").state === "ACKNOWLEDGED";
D.beginAction(s, "a3", "false_alarm");
D.finishAction(s, "a3", {ok: true, status: 200, data: Object.assign(A("a3", "OOD", "REVIEW", "FALSE_POSITIVE", 3), {updated_at: now / 1000 + 1, resolution: "FALSE_POSITIVE"})});
out.resolved = {list: D.queueList(s, "resolved").items.map((a) => a.alert_id), counts: D.queueCounts(s)};
out.ackNotNew = D.beginAction(s, "a3", "ack").ok;
for (let i = 0; i < 200; i++) D.applyEvent(s, "tx", {transaction_id: "t" + i, run_id: "R1", decision: "ALLOW"}, live);
out.feed = {len: s.feed.length, newest: s.feed[0].transaction_id, seen: s.txSeen};
for (let i = 0; i < 30; i++) D.applyEvent(s, "rejected", {at: 1, path: "/v1/score", transaction_id: null, errors: []}, live);
out.rejected = {len: s.rejected.length, total: s.rejectedTotal};
D.applyEvent(s, "banner", {code: "DRIFT_ALARM", level: "alarm", message: "cleared", active: false, at: 2}, live);
out.bannerActive = s.banners.get("DRIFT_ALARM").active;
D.applyEvent(s, "replay", {state: "running", sent: 5, total: 10}, live);
out.replay = {available: s.replayAvailable, state: s.replay.state};
D.applyEvent(s, "model", {model_id: "m2", dataset: "ulb", prev_model_id: "m", activated_at: 3}, live);
out.model = {id: s.model.model_id, stale: s.modelStale, match: D.modelMatch(s)};
D.applyEvent(s, "stats", {n_scored: 99}, live);
D.applyEvent(s, "drift", {psi_state: "ALARM"}, live);
out.statsDrift = [s.stats.n_scored, s.drift.psi_state];
D.beginAction(s, "a4", "confirm");
D.applyEvent(s, "reset", {reason: "run_start", run: {run_id: "R2", dataset: "ulb"}}, live);
out.afterReset = {alerts: s.alerts.size, index: s.index.size, feed: s.feed.length, run: s.run.run_id, stats: s.stats, match: D.modelMatch(s)};
// the answer to the confirm sent before the reset arrives after it
D.finishAction(s, "a4", {ok: true, status: 200, data: Object.assign(A("a4", "MODEL", "REVIEW", "CONFIRMED_FRAUD", 3), {updated_at: 9})});
D.finishAction(s, "a4", {ok: false, status: 409, error: "409"});
out.lateAnswer = {alerts: s.alerts.size, index: s.index.size, errors: s.errors.size, txSeen: s.txSeen, rejected: [s.rejected.length, s.rejectedTotal]};
out.errorText422 = D.errorText(422, {detail: [{loc: ["body", "amount"], msg: "Input should be a finite number", type: "finite_number"}]});
out.fmt = {tiny: D.fmtRisk(1e-6), block: D.fmtRisk(0.99973), ms: D.fmtMs(0.091), thr: D.fmtThr(3.89e-5), q: D.quantile([1, 2, 3, 4], 0.5)};
D.applyEvent(s, "snapshot", {error: "snapshot unavailable"}, {nowMs: now, sinceOpenMs: 0});
out.snapshotError = s.snapshotError;
console.log(JSON.stringify(out));
"""


@pytest.mark.skipif(NODE is None, reason="node not installed")
def test_state_logic_follows_the_event_contract():
    r = subprocess.run([NODE, "-e", NODE_SCENARIO], capture_output=True, text=True, timeout=30,
                       env={**os.environ, "APP_JS": str(APP_JS)})
    assert r.returncode == 0, r.stderr
    out = json.loads(r.stdout)
    assert set(out["handlers"]) == set(EVENTS)
    assert out["afterSnapshot"] == {"counts": {"open": 1, "audit": 1, "resolved": 0}, "replayAvailable": False,
                                    "banners": ["DRIFT_ALARM"], "match": "match"}
    # decision -> dashboard: the live alert counts (5 ms); a Last-Event-ID backlog alert does not
    assert out["d2d"]["n"] == 1 and out["d2d"]["p50"] == pytest.approx(5.0, abs=0.01)
    assert out["tiers"] == {"BLOCK": 1, "REVIEW": 2, "MODEL": 2, "OOD": 1, "AUDIT": 1}
    assert out["otherRunIgnored"] is True
    # optimistic resolve moves the alert at once; a 409 reverts it and keeps the server's message inline
    assert out["optimistic"]["begin"] == {"ok": True, "target": "CONFIRMED_FRAUD"}
    assert out["optimistic"]["queue"] == "resolved" and out["optimistic"]["counts"]["resolved"] == 1
    assert out["doubleBegin"] is False
    assert out["reverted"] == {"state": "NEW", "error": "409 Conflict: already resolved",
                               "counts": {"open": 3, "audit": 1, "resolved": 0}}
    # alert_update reconciles an optimistic ack; an older update never overwrites a newer one
    assert out["ackReconciled"] == {"pending": False, "state": "ACKNOWLEDGED"}
    assert out["staleIgnored"] is True
    assert out["resolved"] == {"list": ["a3"], "counts": {"open": 2, "audit": 1, "resolved": 1}}
    assert out["ackNotNew"] is False
    # bounded client state
    assert out["feed"] == {"len": 50, "newest": "t199", "seen": 200}
    assert out["rejected"] == {"len": 5, "total": 30}
    assert out["bannerActive"] is False
    assert out["replay"] == {"available": True, "state": "running"}
    assert out["model"] == {"id": "m2", "stale": True, "match": "mismatch"}
    assert out["statsDrift"] == [99, "ALARM"]
    assert out["afterReset"] == {"alerts": 0, "index": 0, "feed": 0, "run": "R2", "stats": None, "match": "match"}
    assert out["lateAnswer"] == {"alerts": 0, "index": 0, "errors": 0, "txSeen": 0, "rejected": [0, 0]}
    assert out["errorText422"] == "422 Invalid: body.amount: Input should be a finite number"
    assert out["fmt"] == {"tiny": "<0.01%", "block": "99.97%", "ms": "91 µs", "thr": "3.89e-5", "q": 2}
    assert out["snapshotError"] == "snapshot unavailable"


NODE_QUEUE = r"""
const D = require(process.env.APP_JS);
const out = {};
const s = D.createStore();
D.applyEvent(s, "reset", {reason: "run_start", run: {run_id: "R1"}});
const add = (id, t, extra) => D.applyEvent(s, "alert", Object.assign({alert_id: id, run_id: "R1", kind: "MODEL", state: "NEW",
  decision: "BLOCK", decided_at: t, created_at: t, updated_at: t}, extra));
const view = (shown, held) => { const v = D.queueView(s, "open", shown, held); return [v.items.map((a) => a.alert_id), v.waiting]; };
add("a", 1); add("b", 2);
out.first = view([], true);
add("c", 3);
add("b", 2, {state: "CONFIRMED_FRAUD", updated_at: 4});
out.held = view(["b", "a"], true);
out.released = view(["b", "a"], false);
D.applyEvent(s, "reset", {reason: "run_start", run: {run_id: "R1"}});
add("d", 5);
out.newRun = view(["b", "a"], true);

// a DOM stand-in that records which nodes are ever detached or moved
const touched = [];
const parent = {
  childNodes: [],
  get firstChild() { return this.childNodes[0] || null; },
  removeChild(n) { touched.push(n.id); this.childNodes.splice(this.childNodes.indexOf(n), 1); },
  insertBefore(n, ref) {
    if (this.childNodes.includes(n)) this.removeChild(n);
    this.childNodes.splice(ref ? this.childNodes.indexOf(ref) : this.childNodes.length, 0, n);
  },
};
const node = (id) => ({id, get nextSibling() { return parent.childNodes[parent.childNodes.indexOf(this) + 1] || null; }});
const [a, b, c, d] = ["a", "b", "c", "d"].map(node);
const sync = (...els) => { touched.length = 0; D.syncChildren(parent, els); return [parent.childNodes.map((n) => n.id).join(""), touched.join("")]; };
out.sync = [sync(b, a), sync(c, b, a), sync(c, a), sync(c, d, a), sync(a, c), sync()];

out.click = [D.clickAllowed(null, "a"), D.clickAllowed({id: "a"}, "a"), D.clickAllowed({id: "b"}, "a"), D.clickAllowed({id: null}, "a")];

const failed = {run_id: "R1", finished_at: 10, error: "writer down"};
const msg = (r, seen) => D.replayMessage(r, "422 bad day", "error", seen).msg;
out.replay = [msg(failed, null), msg(failed, D.replayErrorKey(failed)), msg(Object.assign({}, failed, {finished_at: 20}), D.replayErrorKey(failed)),
  msg({run_id: "R1", error: null}, null), msg(null, null)];

const est = (estimate, selected, resolved) => D.auditEstimateText({selected, resolved, estimate: {estimate, se: estimate == null ? null : 19.5}});
out.audit = [est(20, 3, 3), est(null, 3, 1), est(null, 3, 2), est(null, 0, 0), D.auditEstimateText(null)];
console.log(JSON.stringify(out));
"""


@pytest.mark.skipif(NODE is None, reason="node not installed")
def test_queue_rows_stay_put_and_messages():
    r = subprocess.run([NODE, "-e", NODE_QUEUE], capture_output=True, text=True, timeout=30,
                       env={**os.environ, "APP_JS": str(APP_JS)})
    assert r.returncode == 0, r.stderr
    out = json.loads(r.stdout)
    # while the analyst is in the list: same rows, same order (a resolved one too), arrivals only counted
    assert out["first"] == [["b", "a"], 0]
    assert out["held"] == [["b", "a"], 1]
    assert out["released"] == [["c", "a"], 0] and out["newRun"] == [["d"], 0]
    # [children after, nodes detached]: rows that stay are never detached (that would drop focus and clicks)
    assert out["sync"] == [["ba", ""], ["cba", ""], ["ca", "b"], ["cda", ""], ["ac", "da"], ["", "ac"]]
    # a mouse click counts only for the alert the pointer was moved onto
    assert out["click"] == [True, True, False, False]
    # a replay's error shows until the next action, a later failure shows again
    assert out["replay"] == ["replay error: writer down", "422 bad day", "replay error: writer down", "422 bad day", "422 bad day"]
    assert out["audit"] == ["HT missed frauds 20.0 (SE 19.5)", "HT estimate pending (2 audits open)",
                            "HT estimate pending (1 audit open)", "", ""]


def test_queue_render_uses_the_keyed_helpers():
    js = read(APP_JS)
    assert 'D.syncChildren(byId("alert-list"), rows)' in js and "D.queueView(store, ui.queue," in js
    assert 'byId("alert-list").replaceChildren' not in js and 'byId("detail-actions").replaceChildren' not in js
    assert "D.clickAllowed(e.detail ? ui.aim : null, id)" in js
