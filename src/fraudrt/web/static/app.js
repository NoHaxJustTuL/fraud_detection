/* fraudrt live dashboard: vanilla JS, no dependencies, no build step, works offline.
 *
 * - One EventSource on /v1/stream. The browser resends Last-Event-ID on reconnect, and the server then sends
 *   only the missed reliable events (or a fresh snapshot). Every SSE event is handled (SSE_HANDLERS).
 * - REST calls go to ../v1/... relative to this page (the page lives under /dashboard/).
 * - Server-provided text only ever reaches the DOM through textContent / text nodes; no HTML string is parsed.
 * - DOM sizes are bounded (LIMITS), and rendering is batched with requestAnimationFrame so tx bursts are cheap.
 *
 * The state logic (reducers, selectors, optimistic actions, formatting) is DOM-free and exported for node
 * tests; the browser layer at the bottom only runs when a document exists.
 */
"use strict";

const Dash = (function () {
  /* Every endpoint the page calls, as "METHOD path" with the app's own path-parameter names. */
  const ENDPOINTS = Object.freeze({
    stream: "GET /v1/stream",
    stats: "GET /v1/stats",
    alerts: "GET /v1/alerts",
    alert: "GET /v1/alerts/{alert_id}",
    ack: "POST /v1/alerts/{alert_id}/ack",
    resolve: "POST /v1/alerts/{alert_id}/resolve",
    feedbackSummary: "GET /v1/feedback/summary",
    models: "GET /v1/models",
    activate: "POST /v1/models/{model_id}/activate",
    replayStatus: "GET /v1/replay/status",
    replayStart: "POST /v1/replay/start",
    replayPause: "POST /v1/replay/pause",
    replayResume: "POST /v1/replay/resume",
    replayStop: "POST /v1/replay/stop",
    replaySpeed: "POST /v1/replay/speed",
  });

  const BANNER_CODES = Object.freeze(["DRIFT_ALARM", "DRIFT_WARN", "ALERT_RATE", "OOD_RATE", "MODEL_MISMATCH", "WRITER"]);
  const BANNER_TITLES = Object.freeze({
    DRIFT_ALARM: "drift alarm",
    DRIFT_WARN: "drift warning",
    ALERT_RATE: "alert rate",
    OOD_RATE: "OOD rate",
    MODEL_MISMATCH: "model/data mismatch",
    WRITER: "DB writer",
  });
  const TERMINAL_STATES = new Set(["CONFIRMED_FRAUD", "FALSE_POSITIVE"]);
  const ACTION_TARGETS = Object.freeze({ ack: "ACKNOWLEDGED", confirm: "CONFIRMED_FRAUD", false_alarm: "FALSE_POSITIVE" });
  const REPLAY_ACTIVE = new Set(["running", "paused"]);

  const LIMITS = Object.freeze({
    feed: 50,          // tx rows kept and rendered
    rejected: 5,       // rejected-input rows rendered
    queueRows: 150,    // alert rows rendered per tab
    alertsKeep: 2000,  // full alert dicts kept in memory (resolved ones are pruned first)
    indexKeep: 50000,  // light id -> {kind, decision, state} entries (exact counts per run)
    d2d: 1000,         // decision -> dashboard samples
    detailEvents: 100, // history rows in the detail drawer
  });
  /* An alert event is a live decision -> dashboard sample unless it arrives in the burst right after a
   * (re)connect with an old decided_at (a Last-Event-ID backlog). */
  const BACKLOG_WINDOW_MS = 1500;
  const BACKLOG_MIN_AGE_MS = 1000;

  function createStore() {
    return {
      bootId: null,
      run: null,
      model: null,
      modelStale: false,
      stats: null,
      drift: null,
      replay: null,
      replayAvailable: null, // null = unknown, false = the server has no replay controller
      banners: new Map(),    // code -> BannerDict (active and cleared)
      alerts: new Map(),     // alert_id -> AlertDict
      index: new Map(),      // alert_id -> {kind, decision, state} for the whole run
      pending: new Map(),    // alert_id -> {action, target, prev}
      errors: new Map(),     // alert_id -> inline error text
      feed: [],              // tx payloads, newest first
      txSeen: 0,
      rejected: [],
      rejectedTotal: 0,
      d2d: [],               // decision -> dashboard ms
      feedback: null,        // GET /v1/feedback/summary
      models: null,          // GET /v1/models
      snapshotError: null,
      snapshots: 0,
      serverOffsetMs: null,
    };
  }

  function sameRun(s, p) {
    return !s.run || !p || !p.run_id || p.run_id === s.run.run_id;
  }

  function indexAlert(s, a) {
    if (!a || !a.alert_id) return;
    s.index.set(a.alert_id, { kind: a.kind, decision: a.decision, state: a.state });
    while (s.index.size > LIMITS.indexKeep) s.index.delete(s.index.keys().next().value);
  }

  function pruneAlerts(s) {
    if (s.alerts.size <= LIMITS.alertsKeep) return;
    const resolved = [];
    for (const a of s.alerts.values()) {
      if (TERMINAL_STATES.has(a.state) && !s.pending.has(a.alert_id)) resolved.push(a);
    }
    resolved.sort((x, y) => (x.updated_at || 0) - (y.updated_at || 0));
    let excess = s.alerts.size - Math.floor(LIMITS.alertsKeep * 0.9);
    for (const a of resolved) {
      if (excess-- <= 0) break;
      s.alerts.delete(a.alert_id);
    }
  }

  /* Insert or replace an alert unless what we hold is newer (updated_at is the server's change time). */
  function upsertAlert(s, a) {
    if (!a || !a.alert_id || !sameRun(s, a)) return false; // a late REST answer about a run that was replaced
    const cur = s.alerts.get(a.alert_id);
    if (cur && (cur.updated_at || 0) > (a.updated_at || 0)) return false;
    const clean = Object.assign({}, a);
    delete clean.events;
    s.alerts.set(a.alert_id, clean);
    indexAlert(s, clean);
    pruneAlerts(s);
    return true;
  }

  function recordD2d(s, ms) {
    if (!Number.isFinite(ms)) return;
    s.d2d.push(ms);
    if (s.d2d.length > LIMITS.d2d) s.d2d.splice(0, s.d2d.length - LIMITS.d2d);
  }

  function clearRunState(s) {
    s.alerts = new Map();
    s.index = new Map();
    s.pending.clear();
    s.errors.clear();
    s.feed = [];
    s.txSeen = 0;
    s.rejected = [];
    s.rejectedTotal = 0;
    s.d2d = [];
    s.feedback = null;
  }

  /* SSE reducers: (store, payload, ctx = {nowMs, sinceOpenMs}) -> list of dirty view keys. */
  const SSE_HANDLERS = {
    snapshot(s, p, ctx) {
      if (!p || typeof p !== "object" || p.error) {
        s.snapshotError = (p && p.error) || "empty snapshot";
        return ["all"];
      }
      const runChanged = s.bootId !== (p.boot_id || null) || !s.run || !p.run || s.run.run_id !== p.run.run_id;
      s.snapshotError = null;
      s.snapshots += 1;
      s.bootId = p.boot_id || null;
      s.serverOffsetMs = typeof p.server_time === "number" ? ctx.nowMs - p.server_time * 1000 : null;
      s.run = p.run || null;
      s.model = p.model || null;
      s.modelStale = false;
      s.stats = p.stats || null;
      s.drift = p.drift || null;
      if ("replay" in p) {
        s.replay = p.replay || null;
        s.replayAvailable = p.replay != null;
      }
      s.banners = new Map();
      for (const b of p.banners || []) if (b && b.code) s.banners.set(b.code, b);
      if (runChanged) clearRunState(s);
      s.alerts = new Map();
      for (const a of p.alerts || []) upsertAlert(s, a);
      return ["all"];
    },
    tx(s, p) {
      if (!p || !sameRun(s, p)) return [];
      s.feed.unshift(p);
      if (s.feed.length > LIMITS.feed) s.feed.length = LIMITS.feed;
      s.txSeen += 1;
      return ["feed"];
    },
    alert(s, p, ctx) {
      if (!p || !sameRun(s, p)) return [];
      const isNew = !s.alerts.has(p.alert_id) && !s.index.has(p.alert_id);
      upsertAlert(s, p);
      if (isNew && typeof p.decided_at === "number") {
        const ms = ctx.nowMs - p.decided_at * 1000;
        if (ctx.sinceOpenMs > BACKLOG_WINDOW_MS || ms < BACKLOG_MIN_AGE_MS) recordD2d(s, ms);
      }
      return ["queue", "kpis"];
    },
    alert_update(s, p) {
      if (!p || !sameRun(s, p)) return [];
      upsertAlert(s, p);
      const pend = s.pending.get(p.alert_id);
      if (pend && pend.target === p.state) s.pending.delete(p.alert_id);
      return ["queue", "kpis", "detail"];
    },
    stats(s, p) {
      s.stats = p || null;
      return ["kpis", "latency"];
    },
    drift(s, p) {
      s.drift = p || null;
      return ["drift"];
    },
    banner(s, p) {
      if (!p || !p.code) return [];
      s.banners.set(p.code, p);
      return ["banners", "header"];
    },
    model(s, p) {
      if (!p) return [];
      const keep = s.model && s.model.model_id === p.model_id ? s.model : {};
      s.model = Object.assign({}, keep, {
        model_id: p.model_id,
        dataset: p.dataset,
        prev_model_id: p.prev_model_id,
        activated_at: p.activated_at,
      });
      s.modelStale = keep.expected_alerts_per_1000 == null;
      return ["header", "models", "kpis"];
    },
    reset(s, p) {
      if (!p) return [];
      if (p.run) s.run = p.run;
      if (p.reason === "run_start") {
        clearRunState(s);
        s.stats = null;
        s.drift = null;
      }
      return ["all"];
    },
    replay(s, p) {
      s.replay = p || null;
      s.replayAvailable = true;
      return ["replay"];
    },
    rejected(s, p) {
      if (!p) return [];
      s.rejected.unshift(p);
      if (s.rejected.length > LIMITS.rejected) s.rejected.length = LIMITS.rejected;
      s.rejectedTotal += 1;
      return ["feed"];
    },
  };

  function applyEvent(s, name, payload, ctx) {
    const fn = SSE_HANDLERS[name];
    if (!fn) return [];
    return fn(s, payload, ctx || { nowMs: Date.now(), sinceOpenMs: Infinity }) || [];
  }

  /* ------------------------------------------------------------------ selectors */
  function effectiveState(s, id, state) {
    const pend = s.pending.get(id);
    return pend ? pend.target : state;
  }

  function queueOf(state, kind) {
    if (TERMINAL_STATES.has(state)) return "resolved";
    return kind === "AUDIT" ? "audit" : "open";
  }

  /* Alerts of one queue tab, newest first (resolved: most recently resolved first). */
  function queueList(s, queue, limit) {
    const items = [];
    for (const a of s.alerts.values()) {
      if (queueOf(effectiveState(s, a.alert_id, a.state), a.kind) === queue) items.push(a);
    }
    const key = queue === "resolved" ? (a) => a.updated_at || 0 : (a) => a.created_at || a.decided_at || 0;
    items.sort((x, y) => key(y) - key(x) || (y.alert_id < x.alert_id ? -1 : 1));
    const cap = limit == null ? LIMITS.queueRows : limit;
    return { items: items.slice(0, cap), total: items.length };
  }

  /* What the queue tab renders. A resolution is final, so rows must not move under the analyst's pointer or focus:
   * while ``held``, the rows already ``shown`` (alert ids) stay in place, resolved ones included, and new arrivals
   * only count as ``waiting``. Otherwise, or when none of the shown rows is left (new run), the newest rows. */
  function queueView(s, queue, shown, held) {
    const { items, total } = queueList(s, queue);
    const kept = held ? shown.filter((id) => s.alerts.has(id)) : [];
    if (!kept.length) return { items: items, total: total, waiting: 0 };
    const known = new Set(kept);
    return { items: kept.map((id) => s.alerts.get(id)), total: total, waiting: items.filter((a) => !known.has(a.alert_id)).length };
  }

  /* Make ``parent``'s children exactly ``els`` without detaching nodes that stay: a detached button loses the focus
   * and the click in progress. */
  function syncChildren(parent, els) {
    const keep = new Set(els);
    for (const el of Array.from(parent.childNodes)) if (!keep.has(el)) parent.removeChild(el);
    let cur = parent.firstChild;
    for (const el of els) {
      if (el === cur) cur = cur.nextSibling;
      else parent.insertBefore(el, cur);
    }
  }

  /* A mouse click acts only on the alert the pointer was last moved onto: if the page shifted since (a banner, a new
   * row), another alert's button may lie under a resting pointer. Keyboard clicks (no aim) and touch always act. */
  function clickAllowed(aim, id) {
    return !aim || aim.id === id;
  }

  /* Exact per-run queue sizes from the light index (with the optimistic overlay). */
  function queueCounts(s) {
    const out = { open: 0, audit: 0, resolved: 0 };
    for (const [id, a] of s.index) out[queueOf(effectiveState(s, id, a.state), a.kind)] += 1;
    return out;
  }

  function tierCounts(s) {
    const out = { BLOCK: 0, REVIEW: 0, MODEL: 0, OOD: 0, AUDIT: 0 };
    for (const a of s.index.values()) {
      if (a.kind in out) out[a.kind] += 1;
      if (a.kind !== "AUDIT" && (a.decision === "BLOCK" || a.decision === "REVIEW")) out[a.decision] += 1;
    }
    return out;
  }

  /* Nearest-rank quantile of an ascending array. */
  function quantile(sorted, q) {
    if (!sorted.length) return null;
    const i = Math.min(sorted.length - 1, Math.max(0, Math.ceil(q * sorted.length) - 1));
    return sorted[i];
  }

  function d2dSummary(s) {
    const v = s.d2d.slice().sort((a, b) => a - b);
    return { n: v.length, p50: quantile(v, 0.5), p95: quantile(v, 0.95), max: v.length ? v[v.length - 1] : null };
  }

  function modelMatch(s) {
    const md = s.model && s.model.dataset;
    const rd = s.run && s.run.dataset;
    if (!md || !rd) return "unknown";
    return md === rd ? "match" : "mismatch";
  }

  /* ------------------------------------------------------- optimistic alert actions */
  function beginAction(s, id, action) {
    const a = s.alerts.get(id);
    const target = ACTION_TARGETS[action];
    if (!target) return { ok: false, error: "unknown action " + action };
    if (!a) return { ok: false, error: "alert " + id + " is not loaded" };
    if (s.pending.has(id)) return { ok: false, error: "an update for this alert is already in flight" };
    if (action === "ack" && a.state !== "NEW") {
      return { ok: false, error: "only NEW alerts can be acknowledged (this one is " + a.state + ")" };
    }
    s.pending.set(id, { action: action, target: target, prev: a.state });
    s.errors.delete(id);
    return { ok: true, target: target };
  }

  /* res = {ok, status, data, error}: success upserts the server's AlertDict, failure reverts and shows the error. */
  function finishAction(s, id, res) {
    s.pending.delete(id);
    if (res && res.ok && res.data && res.data.alert_id) {
      upsertAlert(s, res.data);
      s.errors.delete(id);
      return true;
    }
    if (!s.alerts.has(id)) return false; // the run was reset meanwhile
    s.errors.set(id, (res && res.error) || "request failed");
    return false;
  }

  /* -------------------------------------------------------------------- formatting */
  function isNum(x) {
    return typeof x === "number" && Number.isFinite(x);
  }
  function fmtInt(n) {
    return isNum(n) ? Math.round(n).toLocaleString("en-US") : "—";
  }
  function fmtNum(x, digits) {
    return isNum(x) ? x.toFixed(digits) : "—";
  }
  function fmtPct(x, digits) {
    return isNum(x) ? (100 * x).toFixed(digits == null ? 1 : digits) + "%" : "—";
  }
  function fmtRisk(r) {
    if (!isNum(r)) return "—";
    const pct = 100 * r;
    if (pct > 0 && pct < 0.01) return "<0.01%";
    if (pct >= 99.9 || pct < 1) return pct.toFixed(2) + "%";
    return pct.toFixed(1) + "%";
  }
  function fmtAmount(a) {
    return isNum(a) ? a.toLocaleString("en-US", { minimumFractionDigits: 2, maximumFractionDigits: 2 }) : "—";
  }
  function fmtMs(ms) {
    if (!isNum(ms)) return "—";
    const a = Math.abs(ms);
    if (a < 0.1) return (ms * 1000).toFixed(0) + " µs";
    if (a < 10) return ms.toFixed(2) + " ms";
    if (a < 1000) return ms.toFixed(1) + " ms";
    return (ms / 1000).toFixed(2) + " s";
  }
  /* Score thresholds span 1e-5 .. 1: fixed digits for the usual range, exponent for tiny ones. */
  function fmtThr(x) {
    if (!isNum(x)) return "—";
    return x !== 0 && Math.abs(x) < 1e-3 ? x.toExponential(2) : x.toFixed(4);
  }
  function fmtP(p) {
    if (!isNum(p)) return "—";
    if (p === 0) return "0";
    return p < 1e-3 ? p.toExponential(1) : p.toFixed(3);
  }
  function pad2(n) {
    return n < 10 ? "0" + n : String(n);
  }
  /* Event time (data timeline, epoch s) as compact UTC "MM-DD HH:MM:SS". */
  function fmtEventTime(t) {
    if (!isNum(t)) return "—";
    const d = new Date(t * 1000);
    return pad2(d.getUTCMonth() + 1) + "-" + pad2(d.getUTCDate()) + " " + pad2(d.getUTCHours()) + ":" +
      pad2(d.getUTCMinutes()) + ":" + pad2(d.getUTCSeconds());
  }
  function fmtIso(t) {
    return isNum(t) ? new Date(t * 1000).toISOString().replace(".000Z", "Z") : "—";
  }
  /* Wall-clock time (epoch s) as local HH:MM:SS. */
  function fmtClock(t) {
    if (!isNum(t)) return "—";
    const d = new Date(t * 1000);
    return pad2(d.getHours()) + ":" + pad2(d.getMinutes()) + ":" + pad2(d.getSeconds());
  }
  function fmtDuration(sec) {
    if (!isNum(sec)) return "—";
    if (Math.abs(sec) < 60) return sec.toFixed(1) + " s";
    if (Math.abs(sec) < 3600) return (sec / 60).toFixed(1) + " min";
    return (sec / 3600).toFixed(1) + " h";
  }
  /* Horvitz-Thompson estimate for the audits card; the server sends null until every audit is resolved. */
  function auditEstimateText(audit) {
    const est = audit && audit.estimate;
    if (!est) return "";
    if (isNum(est.estimate)) return "HT missed frauds " + fmtNum(est.estimate, 1) + " (SE " + fmtNum(est.se, 1) + ")";
    const open = (audit.selected || 0) - (audit.resolved || 0);
    return open > 0 ? "HT estimate pending (" + open + " audit" + (open === 1 ? "" : "s") + " open)" : "";
  }
  /* Identity of a failed replay, to show its error until the user's next replay action. */
  function replayErrorKey(r) {
    return r && r.error ? r.run_id + "|" + r.finished_at : null;
  }
  /* The replay panel's message: a replay's error, unless the user acted after seeing it. */
  function replayMessage(r, msg, level, seenError) {
    const key = replayErrorKey(r);
    return key && key !== seenError ? { msg: "replay error: " + r.error, level: "error" } : { msg: msg, level: level };
  }
  const STATUS_LABELS = { 400: "Bad request", 404: "Not found", 409: "Conflict", 413: "Too large", 422: "Invalid", 503: "Unavailable" };
  /* Human text for an error response ({"detail": str | [{loc, msg, type}]}). */
  function errorText(status, data) {
    const label = STATUS_LABELS[status] || "HTTP error";
    const d = data && data.detail;
    let msg = "";
    if (typeof d === "string") msg = d;
    else if (Array.isArray(d)) {
      msg = d.map((e) => (Array.isArray(e.loc) ? e.loc.join(".") + ": " : "") + (e.msg || e.type || "")).join("; ");
    }
    return status + " " + label + (msg ? ": " + msg : "");
  }
  function stateLabel(state) {
    return { NEW: "new", ACKNOWLEDGED: "acknowledged", CONFIRMED_FRAUD: "confirmed fraud", FALSE_POSITIVE: "false alarm" }[state] || String(state || "—");
  }

  return {
    ENDPOINTS, BANNER_CODES, BANNER_TITLES, TERMINAL_STATES, ACTION_TARGETS, REPLAY_ACTIVE, LIMITS,
    SSE_HANDLERS, createStore, applyEvent, upsertAlert, effectiveState, queueOf, queueView, syncChildren, clickAllowed,
    queueList, queueCounts, tierCounts, quantile, d2dSummary, modelMatch, beginAction, finishAction, isNum,
    auditEstimateText, replayErrorKey, replayMessage,
    fmtInt, fmtNum, fmtPct, fmtRisk, fmtAmount, fmtMs, fmtThr, fmtP, fmtEventTime, fmtIso, fmtClock, fmtDuration,
    errorText, stateLabel,
  };
})();

if (typeof module !== "undefined" && module.exports) module.exports = Dash;

/* ============================================================================ browser layer */
if (typeof window !== "undefined" && typeof document !== "undefined") {
  (function browser(D) {
    const store = D.createStore();
    const API_ROOT = new URL("../", window.location.href);
    const ANALYST_KEY = "fraudrt.analyst";
    const STALE_MS = 5000;
    const FEEDBACK_EVERY_MS = 5000;
    const REPLAY_POLL_MS = 3000;
    const ui = {
      queue: "open",
      shown: { queue: null, ids: [] }, // rows on screen
      aim: null,           // {id, x, y}: action button the mouse was last moved onto
      detailId: null,
      detail: null,        // GET /v1/alerts/{id} body
      detailLoading: false,
      detailError: null,
      detailReturnFocus: null,
      replayBusy: false,
      replayMsg: "",
      replayMsgLevel: "",
      replaySeenError: null, // Dash.replayErrorKey of the failure the user has acted after
      modelsBusy: null,    // model id being activated
      modelsMsg: "",
    };
    let es = null;
    let connState = "connecting";
    let connAttempts = 0;
    let openedAt = 0;
    let lastMsgAt = 0;
    let retryTimer = 0;
    let retryDelay = 1000;
    let eventsReceived = 0;
    let lastEventId = null;
    let lastFeedbackAt = 0;
    let lastReplayPoll = 0;
    let feedbackTimer = 0;
    let detailTimer = 0;
    let faviconKey = "";

    /* ------------------------------------------------------------------ errors */
    function reportError(msg) {
      const box = document.getElementById("js-errors");
      if (box) {
        if (box.childElementCount < 20) box.append(h("div", null, String(msg)));
        box.dataset.count = String((Number(box.dataset.count) || 0) + 1);
      }
      if (window.console) console.error("[fraudrt]", msg);
    }
    window.addEventListener("error", (e) => {
      reportError((e.message || "error") + " at " + (e.filename || "?") + ":" + (e.lineno || 0) + ":" + (e.colno || 0));
    });
    window.addEventListener("unhandledrejection", (e) => {
      const r = e.reason;
      reportError("unhandled rejection: " + (r && r.message ? r.message : String(r)));
    });

    /* --------------------------------------------------------------------- DOM */
    function byId(id) {
      return document.getElementById(id);
    }
    /* Element builder: strings become text nodes (never parsed as HTML). */
    function h(tag, props) {
      const el = document.createElement(tag);
      if (props) {
        for (const k of Object.keys(props)) {
          const v = props[k];
          if (v == null || v === false) continue;
          if (k === "class") el.className = v;
          else if (k === "title") el.title = String(v);
          else if (k === "dataset") Object.assign(el.dataset, v);
          else if (k === "disabled") el.disabled = Boolean(v);
          else el.setAttribute(k, v === true ? "" : String(v));
        }
      }
      for (let i = 2; i < arguments.length; i++) append(el, arguments[i]);
      return el;
    }
    function append(el, c) {
      if (c == null || c === false) return;
      if (Array.isArray(c)) c.forEach((x) => append(el, x));
      else el.append(c instanceof Node ? c : String(c));
    }
    function setText(id, text) {
      const el = byId(id);
      const t = text == null ? "" : String(text);
      if (el && el.textContent !== t) el.textContent = t;
    }
    function nowMs() {
      return performance.timeOrigin + performance.now();
    }

    /* --------------------------------------------------------------------- API */
    function apiUrl(key, params, query) {
      const path = D.ENDPOINTS[key].split(" ")[1].replace(/\{(\w+)\}/g, (_, k) => encodeURIComponent(String(params[k])));
      const url = new URL(path.slice(1), API_ROOT);
      if (query) {
        for (const k of Object.keys(query)) if (query[k] != null) url.searchParams.set(k, String(query[k]));
      }
      return url.toString();
    }
    async function api(key, opts) {
      const o = opts || {};
      const method = D.ENDPOINTS[key].split(" ")[0];
      const ctrl = new AbortController();
      const timer = setTimeout(() => ctrl.abort(), 10000);
      const init = { method: method, headers: { Accept: "application/json" }, signal: ctrl.signal, cache: "no-store" };
      if (method === "POST") {
        init.headers["Content-Type"] = "application/json";
        init.body = JSON.stringify(o.body || {});
      }
      try {
        const r = await fetch(apiUrl(key, o.params || {}, o.query), init);
        let data = null;
        if ((r.headers.get("content-type") || "").includes("json")) {
          try {
            data = await r.json();
          } catch (_) {
            data = null;
          }
        } else {
          await r.text();
        }
        return { ok: r.ok, status: r.status, data: data, error: r.ok ? null : D.errorText(r.status, data) };
      } catch (e) {
        const msg = e && e.name === "AbortError" ? "request timed out" : "network error: " + (e && e.message ? e.message : e);
        return { ok: false, status: 0, data: null, error: msg };
      } finally {
        clearTimeout(timer);
      }
    }

    /* --------------------------------------------------------------- rendering */
    const dirty = new Set();
    let rafId = 0;
    let fallbackTimer = 0;
    function markDirty(keys) {
      if (!keys || !keys.length) return;
      for (const k of keys) dirty.add(k);
      if (!rafId) {
        rafId = requestAnimationFrame(flush);
        // rAF does not run in background tabs; a slow fallback keeps the DOM current without busy-rendering.
        fallbackTimer = setTimeout(flush, 1000);
      }
    }
    function flush() {
      if (rafId) cancelAnimationFrame(rafId);
      clearTimeout(fallbackTimer);
      rafId = 0;
      const d = new Set(dirty);
      dirty.clear();
      const all = d.has("all");
      const views = [
        ["header", renderHeader], ["banners", renderBanners], ["kpis", renderKpis], ["queue", renderQueue],
        ["feed", renderFeed], ["drift", renderDrift], ["latency", renderLatency], ["replay", renderReplay],
        ["models", renderModels], ["detail", renderDetail],
      ];
      for (const [key, fn] of views) {
        if (!all && !d.has(key)) continue;
        try {
          fn();
        } catch (e) {
          reportError("render " + key + " failed: " + (e && e.stack ? e.stack : e));
        }
      }
      renderFooter();
    }

    /* header: model <-> dataset badge, run, connection */
    function renderHeader() {
      const m = store.model;
      const r = store.run;
      const match = D.modelMatch(store);
      const badge = byId("model-badge");
      badge.dataset.match = match;
      setText("mb-model", m && m.model_id ? m.model_id : "no model loaded");
      setText("mb-model-ds", m && m.dataset ? m.dataset : "—");
      setText("mb-run-ds", r ? (r.dataset || "unspecified") : "—");
      const mm = store.banners.get("MODEL_MISMATCH");
      const verdict = match === "match" ? "✓ match" : match === "mismatch" ? "⚠ MISMATCH" : r && !r.dataset ? "not declared" : "waiting";
      setText("mb-verdict", verdict);
      badge.title = match === "mismatch"
        ? (mm && mm.active && mm.message) || "The model was trained on a different dataset than this run's traffic: calibration and thresholds do not transfer."
        : "Active model and the dataset declared by the current run";
      setText("run-id", r ? r.run_id : "—");
      setText("run-kind", r ? r.kind || "" : "");
      byId("run-id").title = r ? "run " + r.run_id + " · " + [r.kind, r.dataset, r.split, r.speed ? r.speed + "×" : null, r.label].filter(Boolean).join(" · ") : "";
      document.body.dataset.modelMatch = match;
    }

    function setConn(state) {
      connState = state;
      const el = byId("conn");
      el.dataset.state = state;
      document.body.dataset.conn = state;
      let text = "";
      if (state === "open") text = "live";
      else if (state === "connecting") text = "connecting…";
      else if (state === "reconnecting") text = "reconnecting… (attempt " + connAttempts + ")";
      else if (state === "offline") text = "offline · retry in " + Math.round(retryDelay / 1000) + " s";
      else if (state === "stalled") text = "no events for " + Math.round((nowMs() - lastMsgAt) / 1000) + " s";
      setText("conn-text", text);
      el.title = "SSE /v1/stream · " + eventsReceived + " events · last event id " + (lastEventId || "—");
      updateFavicon();
    }

    function worstBannerLevel() {
      let worst = "";
      for (const b of store.banners.values()) {
        if (!b.active) continue;
        if (b.level === "alarm") return "alarm";
        if (b.level === "warn") worst = "warn";
      }
      return worst;
    }

    /* Favicon drawn on a canvas: green live, amber warning/reconnecting, red alarm/offline. */
    function updateFavicon() {
      const level = worstBannerLevel();
      const color = connState === "offline" || level === "alarm" ? "#c0352b"
        : connState !== "open" || level === "warn" ? "#c27c0e" : "#1f8a4c";
      if (color === faviconKey) return;
      faviconKey = color;
      const c = document.createElement("canvas");
      c.width = c.height = 32;
      const g = c.getContext("2d");
      if (!g) return;
      g.fillStyle = "#1d2a44";
      g.beginPath();
      g.moveTo(6, 0); g.arcTo(32, 0, 32, 32, 6); g.arcTo(32, 32, 0, 32, 6); g.arcTo(0, 32, 0, 0, 6); g.arcTo(0, 0, 32, 0, 6);
      g.fill();
      g.fillStyle = color;
      g.beginPath();
      g.arc(16, 16, 8, 0, 2 * Math.PI);
      g.fill();
      byId("favicon").setAttribute("href", c.toDataURL("image/png"));
    }

    /* banners: a pill per code (active / cleared / quiet) and full messages for active ones */
    function renderBanners() {
      const pills = D.BANNER_CODES.map((code) => {
        const b = store.banners.get(code);
        const state = b ? (b.active ? "active" : "cleared") : "quiet";
        const level = b && b.active ? b.level : "none";
        const label = state === "active" ? b.level : state === "cleared" ? "cleared " + D.fmtClock(b.at) : "ok";
        return h("li", { class: "pill", dataset: { state: state, level: level }, title: b ? b.message : "no " + code + " banner raised" },
          h("span", { class: "pill-dot", "aria-hidden": "true" }),
          h("span", { class: "pill-code" }, D.BANNER_TITLES[code] || code),
          h("span", { class: "pill-state" }, label));
      });
      byId("signal-pills").replaceChildren(...pills);
      const active = [];
      if (store.snapshotError) {
        active.push(h("div", { class: "banner", dataset: { level: "alarm" }, role: "alert" },
          h("strong", null, "SNAPSHOT"), " ", "the server could not build the dashboard snapshot: " + store.snapshotError));
      }
      const order = { alarm: 0, warn: 1, info: 2 };
      const list = Array.from(store.banners.values()).filter((b) => b.active)
        .sort((a, b) => (order[a.level] ?? 3) - (order[b.level] ?? 3));
      for (const b of list) {
        active.push(h("div", { class: "banner", dataset: { level: b.level, code: b.code }, role: b.level === "alarm" ? "alert" : "status" },
          h("strong", null, b.code),
          h("span", { class: "banner-msg" }, b.message || ""),
          h("span", { class: "banner-at muted" }, "since " + D.fmtClock(b.at))));
      }
      byId("banner-list").replaceChildren(...active);
      document.body.dataset.banners = list.map((b) => b.code).join(" ");
      updateFavicon();
    }

    /* KPI cards */
    function setKpi(id, value, sub, level) {
      setText(id, value);
      if (sub != null) {
        setText(id + "-sub", sub);
        byId(id + "-sub").title = sub;
      }
      const card = byId(id).closest(".kpi");
      if (card) card.dataset.level = level || "";
    }
    function renderKpis() {
      const st = store.stats || {};
      const m = store.model || {};
      const n = st.n_scored;
      setKpi("kpi-scored", D.fmtInt(n), (D.isNum(st.window_n) ? "window " + D.fmtInt(st.window_n) + " · " : "") +
        "event time " + D.fmtEventTime(st.event_time_last));
      setKpi("kpi-tps", D.fmtNum(st.throughput_tps, 1), "tx/s over the last 10 s");

      const exp = m.expected_alerts_per_1000;
      const apk = st.alerts_per_1000;
      let alertsSub = "per 1,000: " + D.fmtNum(apk, 2) + " · model expects " + D.fmtNum(exp, 2);
      let level = "";
      if (D.isNum(apk) && D.isNum(exp) && exp > 0) {
        const ratio = apk / exp;
        alertsSub += " (×" + ratio.toFixed(2) + ")";
        if (ratio > 2 && n >= 200) level = "warn";
      }
      setKpi("kpi-alerts", D.fmtInt(st.alerts_total), alertsSub, level);

      const counts = D.queueCounts(store);
      const open = D.isNum(st.open_alerts) ? st.open_alerts : counts.open + counts.audit;
      setKpi("kpi-open", D.fmtInt(open), counts.open + " model/OOD · " + counts.audit + " audit", open > 0 ? "info" : "");

      const tiers = D.tierCounts(store);
      setKpi("kpi-tiers", tiers.BLOCK + " / " + tiers.REVIEW, "alerts by kind: MODEL " + tiers.MODEL + " · OOD " + tiers.OOD);

      const fb = store.feedback;
      const prec = fb && fb.analyst_confirmed_precision;
      if (prec && prec.n) {
        setKpi("kpi-precision", D.fmtPct(prec.value, 1), prec.confirmed + " confirmed · " + prec.false_positive +
          " false alarms (n=" + prec.n + ", " + (prec.n_oracle || 0) + " by the simulated oracle)");
      } else {
        setKpi("kpi-precision", "—", "no resolved MODEL/OOD alerts yet");
      }

      const audit = fb && fb.audit;
      const rp = store.replay;
      let auditSub = audit ? audit.resolved + "/" + audit.selected + " resolved" : "random sample of ALLOW traffic";
      const estText = D.auditEstimateText(audit);
      if (estText) auditSub += " · " + estText;
      if (rp && rp.oracle && store.run && rp.run_id === store.run.run_id && D.isNum(rp.true_missed_frauds)) {
        auditSub += " · true " + rp.true_missed_frauds + " (replay labels)";
      }
      setKpi("kpi-audits", D.fmtInt(st.audits), auditSub);

      const oodLevel = D.isNum(st.ood_rate) && st.ood_rate > 0.01 ? "warn" : "";
      setKpi("kpi-ood", D.fmtPct(st.ood_rate, 2), D.fmtInt(st.ood_total) + " flagged this run · last " +
        D.fmtInt(st.window_n) + " tx", oodLevel);

      const lat = st.latency || {};
      const single = lat.single || {};
      const batch = lat.batch_amortized || {};
      if (single.n) {
        setKpi("kpi-lat", D.fmtMs(single.p50) + " / " + D.fmtMs(single.p95), "single requests (n=" + D.fmtInt(single.n) +
          ")" + (batch.n ? " · batch/tx p50 " + D.fmtMs(batch.p50) : ""));
      } else if (batch.n) {
        setKpi("kpi-lat", D.fmtMs(batch.p50) + " / " + D.fmtMs(batch.p95), "batch, amortized per tx (n=" + D.fmtInt(batch.n) +
          "); no single requests yet");
      } else {
        setKpi("kpi-lat", "—", "p50 / p95 service time");
      }

      const d2d = D.d2dSummary(store);
      setKpi("kpi-d2d", d2d.n ? D.fmtMs(d2d.p50) + " / " + D.fmtMs(d2d.p95) : "—",
        d2d.n ? "p50 / p95 over " + d2d.n + " live alert events" : "p50 / p95 over live alert events");
    }

    /* alert queue */
    const rowCache = new Map(); // alert_id -> {key, el}
    /* The analyst is working in the list: the pointer is over it or a control in it has the keyboard focus. */
    function queueHeld() {
      const list = byId("alert-list");
      return list.matches(":hover") || Boolean(list.querySelector(":focus-visible"));
    }
    /* A re-rendered row keeps the focus: same control if it is still enabled, else the row's detail link. */
    function moveFocus(from, to) {
      const f = document.activeElement;
      if (!f || !from.contains(f)) return null;
      return to.querySelector('button[data-action="' + f.dataset.action + '"]:not([disabled])') || to.querySelector(".ar-tx");
    }
    function renderQueue() {
      const counts = D.queueCounts(store);
      setText("count-open", counts.open);
      setText("count-audit", counts.audit);
      setText("count-resolved", counts.resolved);
      for (const q of ["open", "audit", "resolved"]) {
        const tab = byId("tab-" + q);
        const sel = ui.queue === q;
        tab.setAttribute("aria-selected", sel ? "true" : "false");
        tab.tabIndex = sel ? 0 : -1;
      }
      byId("queue-panel").setAttribute("aria-labelledby", "tab-" + ui.queue);
      const { items, total, waiting } = D.queueView(store, ui.queue, ui.shown.queue === ui.queue ? ui.shown.ids : [], queueHeld());
      ui.shown = { queue: ui.queue, ids: items.map((a) => a.alert_id) };
      let refocus = null;
      const seen = new Set();
      const rows = items.map((a) => {
        seen.add(a.alert_id);
        const state = D.effectiveState(store, a.alert_id, a.state);
        const pend = store.pending.get(a.alert_id);
        const err = store.errors.get(a.alert_id) || "";
        const key = [a.updated_at, a.state, state, pend ? pend.action : "", err, ui.detailId === a.alert_id].join("|");
        const hit = rowCache.get(a.alert_id);
        if (hit && hit.key === key) return hit.el;
        const el = alertRow(a, state, pend, err);
        if (hit) refocus = refocus || moveFocus(hit.el, el);
        rowCache.set(a.alert_id, { key: key, el: el });
        return el;
      });
      for (const id of rowCache.keys()) if (!seen.has(id)) rowCache.delete(id);
      D.syncChildren(byId("alert-list"), rows);
      if (refocus) refocus.focus({ preventScroll: true });
      setText("queue-held", waiting ? waiting + " new · held while you are in the list" : "");
      byId("queue-empty").hidden = rows.length > 0;
      setText("queue-more", total > D.LIMITS.queueRows ? "Showing the newest " + D.LIMITS.queueRows + " of " + total + " alerts." : "");
      document.body.dataset.alerts = String(store.alerts.size);
    }

    function reasonChips(a) {
      const chips = (a.reasons || []).map((r) => {
        const tip = "feature " + r.feature + " · value " + D.fmtNum(r.value, 4) + " · " +
          (D.isNum(r.percentile) ? D.fmtPct(r.percentile, 1) + " of legitimate training values are lower" : "percentile n/a") +
          " · contribution +" + D.fmtNum(r.contribution, 3);
        return h("li", { class: "chip reason", title: tip }, r.text || r.feature);
      });
      for (const f of a.ood_flags || []) {
        chips.push(h("li", { class: "chip ood", title: "OOD guard: " + (f === "RANGE" ? "an input is outside the training envelope" : f === "ZERO_PADDED" ? ">= 3 exact-zero V values" : f) }, "OOD " + f));
      }
      return chips.length ? h("ul", { class: "chips", "aria-label": "reasons" }, chips) : null;
    }

    function actionButtons(a, state, pend, context) {
      const busy = Boolean(pend);
      const terminal = D.TERMINAL_STATES.has(state);
      if (terminal && !busy) return null;
      const label = a.transaction_id || a.alert_id;
      return h("div", { class: "actions", role: "group", "aria-label": "Actions for " + label },
        h("button", { type: "button", class: "btn small", dataset: { action: "ack", id: a.alert_id, ctx: context },
          disabled: busy || state !== "NEW", "aria-label": "Acknowledge " + label }, "Ack"),
        h("button", { type: "button", class: "btn small danger", dataset: { action: "confirm", id: a.alert_id, ctx: context },
          disabled: busy, "aria-label": "Confirm fraud for " + label }, "Confirm fraud"),
        h("button", { type: "button", class: "btn small ok", dataset: { action: "false_alarm", id: a.alert_id, ctx: context },
          disabled: busy, "aria-label": "Mark " + label + " as a false alarm" }, "False alarm"));
    }

    function alertRow(a, state, pend, err) {
      const terminal = D.TERMINAL_STATES.has(state);
      const resolvedInfo = terminal
        ? h("div", { class: "resolution", dataset: { resolution: state } },
          h("span", { class: "res-chip" }, D.stateLabel(state)),
          h("span", { class: "muted small" }, (a.analyst ? "by " + a.analyst : "") + (a.actor === "oracle" ? " (oracle, simulated)" : "") +
            (a.updated_at ? " · " + D.fmtClock(a.updated_at) : "")))
        : null;
      return h("li", { class: "alert-row", dataset: { id: a.alert_id, tier: a.decision || "", kind: a.kind || "", state: state, selected: ui.detailId === a.alert_id ? "true" : "false" },
        "aria-busy": pend ? "true" : "false" },
        h("div", { class: "ar-main" },
          h("div", { class: "ar-line" },
            h("span", { class: "tier", dataset: { tier: a.decision || "" } }, a.decision || "—"),
            h("span", { class: "kind", dataset: { kind: a.kind || "" } }, a.kind || "—"),
            h("span", { class: "ar-meta muted small ellipsis" }, D.stateLabel(state) + (pend ? " · saving…" : "") +
              (a.kind === "AUDIT" && D.isNum(a.audit_weight) ? " · weight " + D.fmtNum(a.audit_weight, 0) : ""))),
          h("div", { class: "ar-line" },
            h("button", { type: "button", class: "linklike ar-tx", dataset: { action: "detail", id: a.alert_id },
              title: "Open details for alert " + a.alert_id }, a.transaction_id || a.alert_id),
            h("span", { class: "ar-meta muted small ellipsis", title: "event time " + D.fmtIso(a.event_time) + " · decided " + D.fmtClock(a.decided_at) },
              D.fmtEventTime(a.event_time)))),
        h("div", { class: "ar-num ar-amount" }, h("span", { class: "muted small" }, "amount"), h("span", { class: "num" }, D.fmtAmount(a.amount))),
        h("div", { class: "ar-num ar-risk" }, h("span", { class: "muted small" }, "risk"), h("span", { class: "num risk" }, D.fmtRisk(a.risk))),
        h("div", { class: "ar-actions" }, resolvedInfo || actionButtons(a, state, pend, "row")),
        reasonChips(a),
        err ? h("p", { class: "inline-error", role: "alert" }, err) : null);
    }

    /* live feed */
    const feedCache = new WeakMap();
    function renderFeed() {
      const rows = store.feed.map((t) => {
        let el = feedCache.get(t);
        if (!el) {
          const flags = [];
          for (const f of t.ood_flags || []) flags.push(h("span", { class: "chip ood tiny" }, f));
          if (t.audit) flags.push(h("span", { class: "chip audit tiny" }, "AUDIT"));
          el = h("li", { class: "feed-row", dataset: { decision: t.decision || "" }, title: "decided " + D.fmtClock(t.decided_at) + " · service " + D.fmtMs(t.service_time_ms) + (t.alert_id ? " · alert " + t.alert_id : "") },
            h("span", { class: "muted" }, D.fmtEventTime(t.event_time)),
            h("span", { class: "mono ellipsis" }, t.transaction_id),
            h("span", { class: "num" }, D.fmtAmount(t.amount)),
            h("span", { class: "num" }, D.fmtRisk(t.risk)),
            h("span", { class: "feed-dec" }, h("span", { class: "tier", dataset: { tier: t.decision || "" } }, t.decision || "—"), flags));
          feedCache.set(t, el);
        }
        return el;
      });
      byId("feed-list").replaceChildren(...rows);
      byId("feed-empty").hidden = rows.length > 0;
      setText("feed-note", "sampled (the server sends ≤ 10 tx events/s) · " + D.fmtInt(store.txSeen) + " received");
      setText("rejected-count", store.rejectedTotal);
      byId("rejected-list").replaceChildren(...store.rejected.map((r) => {
        const first = (r.errors || [])[0];
        const msg = first ? (Array.isArray(first.loc) ? first.loc.join(".") + ": " : "") + (first.msg || first.type || "") : "";
        return h("li", { title: (r.errors || []).map((e) => (Array.isArray(e.loc) ? e.loc.join(".") : "") + ": " + e.msg).join("\n") },
          h("span", { class: "muted" }, D.fmtClock(r.at)), " ",
          h("span", { class: "mono" }, r.transaction_id || "(no id)"), " ",
          h("span", { class: "muted" }, r.path || ""), " ",
          h("span", null, msg + ((r.errors || []).length > 1 ? " (+" + (r.errors.length - 1) + " more)" : "")));
      }));
    }

    /* canvas helpers */
    function fitCanvas(c) {
      const dpr = window.devicePixelRatio || 1;
      const w = Math.max(10, Math.round(c.clientWidth || c.width));
      const hgt = Math.max(10, Math.round(c.clientHeight || c.height));
      if (c.width !== Math.round(w * dpr) || c.height !== Math.round(hgt * dpr)) {
        c.width = Math.round(w * dpr);
        c.height = Math.round(hgt * dpr);
      }
      const g = c.getContext("2d");
      if (!g) return null;
      g.setTransform(dpr, 0, 0, dpr, 0, 0);
      g.clearRect(0, 0, w, hgt);
      return { g: g, w: w, h: hgt };
    }
    const COLORS = { ink: "#1c2433", muted: "#6b7385", grid: "#e3e7ee", ok: "#1f8a4c", warn: "#b86e00", alarm: "#c0352b", accent: "#2f5bd3", batch: "#7a52c7" };

    /* drift */
    function renderDrift() {
      const d = store.drift || {};
      const th = d.thresholds || { psi_warn: 0.1, psi_alarm: 0.25, min_n_alarm: 200, ood_rate: 0.01 };
      setText("drift-psi", D.fmtNum(d.score_psi, 3));
      const ps = byId("drift-state");
      ps.dataset.state = d.psi_state || "unknown";
      setText("drift-state", d.psi_state || "—");
      setText("drift-window", d.n != null ? "last " + D.fmtInt(d.n) + " / " + D.fmtInt(d.window_n) + " tx" : "waiting for the first check");
      byId("drift-window").title = d.model_id ? "reference: validation scores of " + d.model_id : "";
      const ar = d.alert_rate || {};
      setText("drift-ar", ar.observed != null ? ar.observed + " vs " + D.fmtNum(ar.expected, 1) + " expected · p " + D.fmtP(ar.p_value) : "—");
      byId("drift-ar").title = "MODEL+OOD alerts in the window vs Poisson(expected); upper-tail p < " + (th.poisson_p != null ? th.poisson_p : 0.001) + " (n ≥ " + th.min_n_alarm + ") raises ALERT_RATE";
      const ars = byId("drift-ar-state");
      ars.dataset.state = ar.state || "unknown";
      setText("drift-ar-state", ar.state || "—");
      setText("drift-ood", D.isNum(d.ood_rate) ? D.fmtPct(d.ood_rate, 2) + " (banner above " + D.fmtPct(th.ood_rate, 0) + ")" : "—");
      const feats = Object.entries(d.feature_psi || {}).sort((a, b) => b[1] - a[1]).slice(0, 8);
      byId("drift-features").replaceChildren(...(feats.length ? feats.map(([name, v]) => {
        const lvl = v >= th.psi_alarm ? "alarm" : v >= th.psi_warn ? "warn" : "ok";
        return h("li", { title: name + ": PSI " + D.fmtNum(v, 4) + " vs the training deciles" },
          h("span", { class: "mono" }, name), h("span", { class: "num" }, D.fmtNum(v, 3)),
          h("span", { class: "bar-track", "aria-hidden": "true" },
            h("span", { class: "bar", dataset: { level: lvl }, style: "width:" + Math.min(100, (100 * v) / 0.5).toFixed(1) + "%" })));
      }) : [h("li", { class: "muted small" }, "no feature PSI yet")]));
      drawSpark(d.history || [], th, d.psi_state);
    }

    function drawSpark(history, th, state) {
      const c = byId("drift-spark");
      const f = fitCanvas(c);
      if (!f) return;
      const { g, w } = f;
      const hh = f.h;
      const vals = history.map((p) => p.score_psi).filter(D.isNum);
      c.setAttribute("aria-label", vals.length ? "Score PSI history: " + vals.length + " checks, latest " + vals[vals.length - 1].toFixed(3) : "Score PSI history: no data yet");
      const ymax = Math.max(th.psi_alarm * 1.3, ...vals.map((v) => v * 1.1));
      const y = (v) => hh - 4 - (Math.min(v, ymax) / ymax) * (hh - 10);
      g.lineWidth = 1;
      g.font = "10px system-ui, sans-serif";
      // threshold lines; the alarm label sits above its line on the left, the warn label below its line on the right
      for (const [v, col, lab, above] of [[th.psi_warn, COLORS.warn, "warn", false], [th.psi_alarm, COLORS.alarm, "alarm", true]]) {
        g.strokeStyle = col;
        g.setLineDash([3, 3]);
        g.beginPath();
        g.moveTo(0, y(v));
        g.lineTo(w, y(v));
        g.stroke();
        g.setLineDash([]);
        g.fillStyle = col;
        const text = lab + " " + v;
        g.fillText(text, above ? 4 : w - g.measureText(text).width - 4, above ? y(v) - 2 : Math.min(hh - 1, y(v) + 10));
      }
      if (!vals.length) {
        g.fillStyle = COLORS.muted;
        g.fillText("no PSI checks yet", 4, hh - 4);
        return;
      }
      const n = vals.length;
      const x = (i) => (n === 1 ? w - 6 : 4 + (i / (n - 1)) * (w - 10));
      g.strokeStyle = state === "ALARM" ? COLORS.alarm : state === "WARN" ? COLORS.warn : COLORS.accent;
      g.lineWidth = 1.75;
      g.beginPath();
      vals.forEach((v, i) => (i ? g.lineTo(x(i), y(v)) : g.moveTo(x(i), y(v))));
      g.stroke();
      g.fillStyle = g.strokeStyle;
      g.beginPath();
      g.arc(x(n - 1), y(vals[n - 1]), 3, 0, 2 * Math.PI);
      g.fill();
    }

    /* latency */
    const TRACKS = [
      ["single", "single", "service time of single POST /v1/score requests (handler entry to response ready)"],
      ["batch_amortized", "batch / tx", "service time of POST /v1/score/batch divided by the batch size"],
      ["http", "HTTP single", "server HTTP time of POST /v1/score (ASGI middleware)"],
      ["http_batch", "HTTP batch", "server HTTP time of a whole POST /v1/score/batch request"],
    ];
    function renderLatency() {
      const lat = (store.stats && store.stats.latency) || {};
      byId("lat-rows").replaceChildren(...TRACKS.map(([k, label, tip]) => {
        const t = lat[k] || {};
        return h("tr", { dataset: { track: k }, title: tip }, h("th", { scope: "row" }, label), h("td", { class: "num" }, D.fmtInt(t.n)),
          h("td", { class: "num" }, D.fmtMs(t.p50)), h("td", { class: "num" }, D.fmtMs(t.p95)),
          h("td", { class: "num" }, D.fmtMs(t.p99)), h("td", { class: "num" }, D.fmtMs(t.max)));
      }));
      drawHist(lat.single, lat.batch_amortized);
    }

    function drawHist(single, batch) {
      const c = byId("lat-hist");
      const f = fitCanvas(c);
      if (!f) return;
      const { g, w } = f;
      const hh = f.h;
      const sh = single && single.hist;
      const bh = batch && batch.hist;
      const edges = (sh && sh.edges) || (bh && bh.edges) || [];
      const sc = (sh && sh.counts) || [];
      const bc = (bh && bh.counts) || [];
      const nb = edges.length - 1;
      g.font = "10px system-ui, sans-serif";
      if (nb < 1 || (!sc.some((x) => x > 0) && !bc.some((x) => x > 0))) {
        g.fillStyle = COLORS.muted;
        g.fillText("no latency samples yet", w / 2 - 55, hh / 2);
        c.setAttribute("aria-label", "Service latency histogram: no data yet");
        return;
      }
      let lo = nb, hi = -1;
      for (let i = 0; i < nb; i++) {
        if ((sc[i] || 0) > 0 || (bc[i] || 0) > 0) {
          lo = Math.min(lo, i);
          hi = Math.max(hi, i);
        }
      }
      lo = Math.max(0, lo - 2);
      hi = Math.min(nb - 1, Math.max(hi + 2, lo + 11)); // at least ~3 decades visible
      const span = hi - lo + 1;
      const left = 4, bottom = hh - 16, top = 6;
      const bw = (w - left - 4) / span;
      const sTot = sc.reduce((a, b) => a + b, 0) || 1;
      const bTot = bc.reduce((a, b) => a + b, 0) || 1;
      let maxFrac = 0;
      for (let i = lo; i <= hi; i++) maxFrac = Math.max(maxFrac, (sc[i] || 0) / sTot, (bc[i] || 0) / bTot);
      maxFrac = maxFrac || 1;
      g.strokeStyle = COLORS.grid;
      g.beginPath();
      g.moveTo(left, bottom + 0.5);
      g.lineTo(w - 4, bottom + 0.5);
      g.stroke();
      for (let i = lo; i <= hi; i++) {
        const x0 = left + (i - lo) * bw;
        const sH = ((sc[i] || 0) / sTot / maxFrac) * (bottom - top);
        const bH = ((bc[i] || 0) / bTot / maxFrac) * (bottom - top);
        if (sH > 0) {
          g.fillStyle = COLORS.accent;
          g.fillRect(x0 + 1, bottom - sH, Math.max(1, bw / 2 - 1), sH);
        }
        if (bH > 0) {
          g.fillStyle = COLORS.batch;
          g.fillRect(x0 + bw / 2, bottom - bH, Math.max(1, bw / 2 - 1), bH);
        }
      }
      g.fillStyle = COLORS.muted;
      for (let i = lo; i <= hi + 1; i++) {
        const e = edges[i];
        const lg = Math.log10(e);
        if (Math.abs(lg - Math.round(lg)) < 1e-6) {
          const x = left + (i - lo) * bw;
          g.fillRect(x, bottom, 1, 3);
          const lab = e >= 1000 ? e / 1000 + " s" : e >= 1 ? e + " ms" : e * 1000 + " µs";
          g.fillText(lab, Math.min(w - 30, Math.max(0, x - 10)), hh - 3);
        }
      }
      const parts = [];
      if (single && single.n) parts.push("single requests p50 " + D.fmtMs(single.p50) + ", p95 " + D.fmtMs(single.p95));
      if (batch && batch.n) parts.push("batch amortized p50 " + D.fmtMs(batch.p50) + ", p95 " + D.fmtMs(batch.p95));
      c.setAttribute("aria-label", "Service latency histogram (share of transactions per log-spaced bin): " + parts.join("; "));
    }

    /* replay */
    function replayInputs() {
      return ["rp-dataset", "rp-split", "rp-day", "rp-start", "rp-limit", "rp-oracle", "rp-fresh"].map(byId);
    }
    function renderReplay() {
      const r = store.replay;
      const avail = store.replayAvailable !== false;
      const state = r ? r.state : avail ? (store.replayAvailable ? "idle" : "unknown") : "unavailable";
      const active = D.REPLAY_ACTIVE.has(state);
      const chip = byId("replay-state");
      chip.dataset.state = state;
      setText("replay-state", state);
      const busy = ui.replayBusy;
      byId("rp-btn-start").disabled = !avail || busy || active;
      byId("rp-btn-pause").disabled = !avail || busy || state !== "running";
      byId("rp-btn-resume").disabled = !avail || busy || state !== "paused";
      byId("rp-btn-stop").disabled = !avail || busy || !active;
      byId("rp-btn-speed").disabled = !avail || busy || !active;
      for (const el of replayInputs()) el.disabled = !avail || active;
      byId("rp-speed").disabled = !avail;
      let { msg, level } = D.replayMessage(r, ui.replayMsg, ui.replayMsgLevel, ui.replaySeenError);
      if (!avail && !msg) {
        msg = "Replay is unavailable on this server (503 \"replay unavailable\"). Drive traffic with the `fraudrt replay` CLI instead.";
        level = "warn";
      }
      const m = byId("replay-msg");
      m.dataset.level = level || "";
      setText("replay-msg", msg);
      const sent = r && D.isNum(r.sent) ? r.sent : null;
      const total = r && D.isNum(r.total) ? r.total : null;
      setText("rp-sent", sent == null ? "—" : D.fmtInt(sent) + (total ? " / " + D.fmtInt(total) : "") +
        (r && D.isNum(r.throughput_tps) && active ? " · " + r.throughput_tps.toFixed(0) + " tx/s" : ""));
      byId("rp-progress").style.width = sent != null && total ? Math.min(100, (100 * sent) / total).toFixed(1) + "%" : "0%";
      setText("rp-cur-speed", r ? (r.max_speed ? "max" : D.isNum(r.speed) ? r.speed + "×" : "—") : "—");
      setText("rp-lag", r && D.isNum(r.lag_s) ? D.fmtDuration(r.lag_s) + (D.isNum(r.max_lag_s) && r.max_lag_s > 0 ? " (max " + D.fmtDuration(r.max_lag_s) + ")" : "") : "—");
      setText("rp-event-time", r ? D.fmtEventTime(r.event_time) + (r.gaps_skipped ? " · " + r.gaps_skipped + " idle gaps skipped" : "") : "—");
      setText("rp-alerts", r && D.isNum(r.alerts) ? D.fmtInt(r.alerts) + (D.isNum(r.frauds_sent) && r.frauds_sent > 0
        ? " · known frauds alerted " + D.fmtInt(r.frauds_alerted) + "/" + D.fmtInt(r.frauds_sent) : "") : "—");
      setText("rp-oracle-info", r ? (r.oracle ? "on · " + D.fmtInt(r.oracle_resolved || 0) + " resolved" +
        (D.isNum(r.oracle_pending) ? ", " + D.fmtInt(r.oracle_pending) + " pending" : "") +
        (D.isNum(r.true_missed_frauds) ? " · true missed " + r.true_missed_frauds : "") : "off") : "—");
      const earlier = Boolean(r && r.run_id && store.run && r.run_id !== store.run.run_id);
      setText("rp-run", r && r.run_id ? r.run_id + (r.dataset ? " · " + r.dataset + "/" + (r.split || "") + (r.day ? " " + r.day : "") : "") +
        (earlier ? " (an earlier run)" : "") : "—");
      byId("rp-run").parentElement.hidden = !earlier; // the current run is already in the header
    }

    /* models */
    function modelRef(m) {
      const p = m.path ? String(m.path).split(/[\\/]/).filter(Boolean).pop() : null;
      return p || m.model_id;
    }
    function renderModels() {
      const m = store.model;
      setText("model-thresholds", m ? "t_block " + (m.t_block == null ? (m.model_id ? "none (no auto-block)" : "—") : D.fmtThr(m.t_block)) +
        " · t_review " + (m.t_review == null ? "—" : D.fmtThr(m.t_review)) + " · expects " + D.fmtNum(m.expected_alerts_per_1000, 2) +
        " alerts per 1,000" : "no model loaded");
      const list = (store.models && store.models.models) || [];
      const activeId = m && m.model_id;
      byId("model-list").replaceChildren(...(list.length ? list.map((x) => {
        const isActive = x.model_id === activeId || (!activeId && x.active);
        const busy = ui.modelsBusy === modelRef(x);
        return h("li", { class: "model-item", dataset: { active: isActive ? "true" : "false" } },
          h("div", { class: "model-id" }, h("code", null, x.model_id),
            h("span", { class: "muted small" }, [x.dataset, D.isNum(x.num_trees) ? x.num_trees + " trees" : null, x.latest_alias].filter(Boolean).join(" · "))),
          isActive ? h("span", { class: "active-chip" }, "active")
            : h("button", { type: "button", class: "btn small primary", dataset: { activate: modelRef(x) }, disabled: Boolean(ui.modelsBusy),
              "aria-label": "Activate model " + x.model_id }, busy ? "Activating…" : "Activate"));
      }) : [h("li", { class: "muted small" }, store.models ? "no artifacts in the models directory" : "loading…")]));
      setText("models-msg", ui.modelsMsg);
    }

    /* detail drawer */
    function renderDetail() {
      const drawer = byId("detail");
      const id = ui.detailId;
      if (!id) {
        drawer.hidden = true;
        return;
      }
      drawer.hidden = false;
      const live = store.alerts.get(id);
      const rest = ui.detail && ui.detail.alert_id === id ? ui.detail : null;
      const a = live && (!rest || (live.updated_at || 0) >= (rest.updated_at || 0)) ? Object.assign({}, rest || {}, live) : rest || live;
      setText("detail-id", id);
      setText("detail-loading", ui.detailLoading ? "loading…" : ui.detailError || "");
      if (!a) {
        byId("detail-fields").replaceChildren();
        byId("detail-reasons").replaceChildren();
        byId("detail-events").replaceChildren();
        renderDetailActions("", []);
        setText("detail-reason-text", "");
        setText("detail-error", "");
        return;
      }
      const state = D.effectiveState(store, id, a.state);
      const fields = [
        ["transaction", a.transaction_id], ["state", D.stateLabel(state)], ["decision", a.decision], ["kind", a.kind],
        ["risk", D.fmtRisk(a.risk)], ["amount", D.fmtAmount(a.amount)], ["event time (UTC)", D.fmtIso(a.event_time)],
        ["decided", D.fmtClock(a.decided_at)], ["updated", D.fmtClock(a.updated_at)], ["model", a.model_id],
        ["OOD flags", (a.ood_flags || []).join(", ") || "none"],
        ["audit weight", D.isNum(a.audit_weight) ? D.fmtNum(a.audit_weight, 1) + " (1/π)" : "—"],
        ["resolution", a.resolution ? D.stateLabel(a.resolution) : "—"],
        ["analyst", a.analyst ? a.analyst + (a.actor ? " (" + a.actor + ")" : "") : "—"], ["note", a.note || "—"],
        ["run", a.run_id],
      ];
      byId("detail-fields").replaceChildren(...fields.map(([k, v]) => h("div", null, h("dt", null, k), h("dd", null, v == null ? "—" : String(v)))));
      const reasons = a.reasons || [];
      byId("detail-reasons").replaceChildren(...(reasons.length ? reasons.map((r) => h("tr", null,
        h("th", { scope: "row", class: "mono" }, r.feature), h("td", { class: "num" }, D.fmtNum(r.value, 4)),
        h("td", { class: "num" }, D.fmtPct(r.percentile, 1)), h("td", { class: "num" }, "+" + D.fmtNum(r.contribution, 3))))
        : [h("tr", null, h("td", { colspan: "4", class: "muted small" }, "no positive contributions recorded"))]));
      byId("detail-reason-text").replaceChildren(...reasons.map((r) => h("span", { class: "reason-line" }, r.text || "")));
      const events = (rest && rest.events) || [];
      byId("detail-events").replaceChildren(...(events.length ? events.slice(-D.LIMITS.detailEvents).map((e) => h("li", null,
        h("span", { class: "muted" }, D.fmtClock(e.at)), " ",
        h("strong", null, (e.from_state ? D.stateLabel(e.from_state) + " → " : "") + D.stateLabel(e.to_state)),
        e.analyst ? " by " + e.analyst + (e.actor ? " (" + e.actor + ")" : "") : "",
        e.note ? h("span", { class: "muted" }, " · " + e.note) : null))
        : [h("li", { class: "muted small" }, ui.detailLoading ? "loading…" : "no history loaded")]));
      const pend = store.pending.get(id);
      const btns = actionButtons(a, state, pend, "detail");
      renderDetailActions([id, state, Boolean(pend)].join("|"), btns ? [btns] : [h("span", { class: "muted small" }, "Resolved: " + D.stateLabel(state))]);
      setText("detail-error", store.errors.get(id) || "");
    }
    /* Updates of other alerts must not replace the buttons (a click in progress would be lost). */
    function renderDetailActions(key, els) {
      const box = byId("detail-actions");
      if (box.dataset.key === key) return;
      box.dataset.key = key;
      box.replaceChildren(...els);
    }

    function renderFooter() {
      setText("ft-boot", store.bootId || "—");
      setText("ft-last-id", lastEventId || "—");
      setText("ft-events", D.fmtInt(eventsReceived));
      setText("ft-server-time", D.isNum(store.serverOffsetMs) ? "browser − server clock ≈ " + D.fmtMs(store.serverOffsetMs) : "");
    }

    /* toasts */
    function toast(msg, level) {
      const box = byId("toasts");
      const el = h("div", { class: "toast", dataset: { level: level || "info" } }, msg);
      box.append(el);
      while (box.childElementCount > 4) box.firstElementChild.remove();
      setTimeout(() => el.remove(), 6000);
    }

    /* ---------------------------------------------------------------------- SSE */
    function connect() {
      clearTimeout(retryTimer);
      if (es) es.close();
      es = new EventSource(apiUrl("stream"));
      setConn(connAttempts ? "reconnecting" : "connecting");
      es.addEventListener("open", () => {
        openedAt = nowMs();
        lastMsgAt = openedAt;
        connAttempts = 0;
        retryDelay = 1000;
        setConn("open");
      });
      es.addEventListener("error", () => {
        if (!es) return;
        connAttempts += 1;
        if (es.readyState === EventSource.CLOSED) {
          // the server answered with an error or a non-SSE response: the browser will not retry by itself
          setConn("offline");
          es.close();
          retryTimer = setTimeout(connect, retryDelay);
          retryDelay = Math.min(retryDelay * 2, 15000);
        } else {
          setConn("reconnecting"); // the browser reconnects and resends Last-Event-ID
        }
      });
      for (const name of Object.keys(D.SSE_HANDLERS)) es.addEventListener(name, (ev) => onSse(name, ev));
    }

    function onSse(name, ev) {
      const t = nowMs();
      lastMsgAt = t;
      eventsReceived += 1;
      if (ev.lastEventId) lastEventId = ev.lastEventId;
      if (connState !== "open") setConn("open");
      let payload;
      try {
        payload = JSON.parse(ev.data);
      } catch (e) {
        reportError("unparseable " + name + " event: " + e.message);
        return;
      }
      markDirty(D.applyEvent(store, name, payload, { nowMs: t, sinceOpenMs: t - openedAt }));
      afterEvent(name, payload);
    }

    /* Side effects of events (REST refreshes). */
    function afterEvent(name, p) {
      if (name === "snapshot") {
        if (store.snapshotError) return;
        seedAlerts();
        refreshFeedback();
        refreshModels();
        if (store.replayAvailable !== false) refreshReplay();
        if (ui.detailId) refreshDetail(ui.detailId);
      } else if (name === "reset") {
        if (p.reason === "run_start") {
          if (ui.detailId) closeDetail();
          toast("New run " + (p.run ? p.run.run_id : "") + ": queue, feed and KPIs reset", "info");
        } else {
          toast("Model activated: monitoring windows and the drift reference were reset", "info");
        }
        refreshFeedback();
      } else if (name === "model") {
        toast("Active model is now " + p.model_id + (p.prev_model_id ? " (was " + p.prev_model_id + ")" : ""), "info");
        if (store.modelStale) refreshModelSummary();
        refreshModels();
      } else if (name === "alert_update") {
        if (D.TERMINAL_STATES.has(p.state)) scheduleFeedback();
        if (ui.detailId === p.alert_id) scheduleDetail();
      }
    }

    /* ------------------------------------------------------------ REST refreshes */
    async function seedAlerts() {
      const run = store.run;
      if (!run) return;
      const res = await api("alerts", { query: { run_id: run.run_id, limit: 5000 } });
      if (!res.ok || !res.data || !store.run || store.run.run_id !== run.run_id) return;
      for (const a of res.data.alerts || []) D.upsertAlert(store, a);
      markDirty(["queue", "kpis"]);
    }
    async function refreshFeedback() {
      lastFeedbackAt = nowMs();
      const run = store.run;
      const res = await api("feedbackSummary", { query: run ? { run_id: run.run_id } : null });
      if (res.ok && res.data && (!store.run || !run || store.run.run_id === run.run_id)) {
        store.feedback = res.data;
        markDirty(["kpis"]);
      }
    }
    function scheduleFeedback() {
      clearTimeout(feedbackTimer);
      feedbackTimer = setTimeout(refreshFeedback, 400);
    }
    async function refreshModelSummary() {
      const res = await api("stats");
      if (res.ok && res.data && res.data.model) {
        store.model = res.data.model;
        store.modelStale = false;
        if (res.data.run) store.run = res.data.run;
        markDirty(["header", "models", "kpis"]);
      }
    }
    async function refreshModels() {
      const res = await api("models");
      if (res.ok && res.data) {
        store.models = res.data;
        ui.modelsMsg = "";
      } else {
        ui.modelsMsg = "model list: " + res.error;
      }
      markDirty(["models"]);
    }
    async function refreshReplay() {
      lastReplayPoll = nowMs();
      const res = await api("replayStatus");
      if (res.ok && res.data) {
        store.replay = res.data;
        store.replayAvailable = true;
      } else if (res.status === 503) {
        store.replayAvailable = false;
        ui.replayMsg = "Replay unavailable on this server (" + res.error + "). Use the `fraudrt replay` CLI to drive traffic.";
        ui.replayMsgLevel = "warn";
      }
      markDirty(["replay"]);
    }
    async function refreshDetail(id) {
      ui.detailLoading = true;
      markDirty(["detail"]);
      const res = await api("alert", { params: { alert_id: id } });
      if (ui.detailId !== id) return;
      ui.detailLoading = false;
      if (res.ok && res.data) {
        ui.detail = res.data;
        ui.detailError = null;
        D.upsertAlert(store, res.data);
      } else {
        ui.detailError = res.error;
      }
      markDirty(["detail", "queue"]);
    }
    function scheduleDetail() {
      clearTimeout(detailTimer);
      const id = ui.detailId;
      detailTimer = setTimeout(() => id && refreshDetail(id), 250);
    }

    /* ----------------------------------------------------------- alert actions */
    function analystName() {
      return byId("analyst").value.trim();
    }
    async function doAction(id, action, note) {
      const analyst = analystName();
      if (!analyst) {
        store.errors.set(id, "Enter your analyst name in the header first.");
        markDirty(["queue", "detail"]);
        byId("analyst").focus();
        return;
      }
      const b = D.beginAction(store, id, action);
      if (!b.ok) {
        store.errors.set(id, b.error);
        markDirty(["queue", "detail"]);
        return;
      }
      markDirty(["queue", "kpis", "detail"]);
      const body = { analyst: analyst, note: note || null };
      const res = action === "ack"
        ? await api("ack", { params: { alert_id: id }, body: body })
        : await api("resolve", { params: { alert_id: id }, body: Object.assign({ resolution: b.target }, body) });
      D.finishAction(store, id, res);
      if (res.ok) {
        if (action !== "ack") scheduleFeedback();
        if (ui.detailId === id) {
          byId("detail-note").value = "";
          scheduleDetail();
        }
      } else if (res.status === 409 || res.status === 0) {
        reconcile(id);
      }
      markDirty(["queue", "kpis", "detail"]);
    }
    /* After a conflict, show the server's version of the alert (the error stays inline). */
    async function reconcile(id) {
      const res = await api("alert", { params: { alert_id: id } });
      if (res.ok && res.data) {
        D.upsertAlert(store, res.data);
        if (ui.detailId === id) ui.detail = res.data;
        markDirty(["queue", "kpis", "detail"]);
      }
    }

    function openDetail(id, returnFocus) {
      ui.detailId = id;
      ui.detail = null;
      ui.detailError = null;
      ui.detailReturnFocus = returnFocus || null;
      byId("detail-note").value = "";
      markDirty(["detail", "queue"]);
      refreshDetail(id);
      requestAnimationFrame(() => byId("detail-close").focus());
    }
    function closeDetail() {
      const back = ui.detailReturnFocus;
      ui.detailId = null;
      ui.detail = null;
      markDirty(["detail", "queue"]);
      if (back && document.contains(back)) back.focus();
    }

    /* ------------------------------------------------------------ replay actions */
    function readReplayBody() {
      const body = {
        dataset: byId("rp-dataset").value,
        split: byId("rp-split").value,
        oracle: byId("rp-oracle").checked,
        fresh: byId("rp-fresh").checked,
      };
      const day = byId("rp-day").value.trim();
      if (day) {
        if (!/^\d{4}-\d{2}-\d{2}$/.test(day)) throw new Error("day must look like 2026-01-26");
        body.day = day;
      }
      const speed = readSpeed(true);
      if (speed != null) body.speed = speed;
      for (const [id, key, min] of [["rp-start", "start", 0], ["rp-limit", "limit", 1]]) {
        const raw = byId(id).value.trim();
        if (!raw) continue;
        const v = Number(raw);
        if (!Number.isInteger(v) || v < min) throw new Error(key + " must be an integer ≥ " + min);
        body[key] = v;
      }
      return body;
    }
    function readSpeed(optional) {
      const raw = byId("rp-speed").value.trim();
      if (!raw) {
        if (optional) return null;
        throw new Error("enter a speed factor first");
      }
      const v = Number(raw);
      if (!Number.isFinite(v) || v <= 0) throw new Error("speed must be a number > 0");
      return v;
    }
    async function replayAction(key, bodyFn, okMsg) {
      ui.replaySeenError = D.replayErrorKey(store.replay);
      let body;
      try {
        body = bodyFn ? bodyFn() : {};
      } catch (e) {
        ui.replayMsg = e.message;
        ui.replayMsgLevel = "error";
        markDirty(["replay"]);
        return;
      }
      ui.replayBusy = true;
      ui.replayMsg = "…";
      ui.replayMsgLevel = "";
      markDirty(["replay"]);
      const res = await api(key, { body: body });
      ui.replayBusy = false;
      if (res.ok) {
        if (res.data && res.data.state) {
          store.replay = res.data;
          store.replayAvailable = true;
        }
        ui.replayMsg = okMsg;
        ui.replayMsgLevel = "";
      } else {
        if (res.status === 503 && /replay unavailable/i.test(res.error)) store.replayAvailable = false;
        ui.replayMsg = res.error;
        ui.replayMsgLevel = "error";
      }
      markDirty(["replay"]);
    }

    async function activateModel(ref) {
      ui.modelsBusy = ref;
      ui.modelsMsg = "";
      markDirty(["models"]);
      const res = await api("activate", { params: { model_id: ref } });
      ui.modelsBusy = null;
      if (res.ok && res.data) {
        if (res.data.model) {
          store.model = res.data.model;
          store.modelStale = false;
        }
        if (res.data.changed === false) toast(ref + " is already active", "info");
      } else {
        ui.modelsMsg = "activate " + ref + ": " + res.error;
      }
      markDirty(["models", "header", "kpis"]);
      refreshModels();
    }

    /* ------------------------------------------------------------------- wiring */
    function wire() {
      const input = byId("analyst");
      try {
        input.value = window.localStorage.getItem(ANALYST_KEY) || "";
      } catch (_) {
        input.value = "";
      }
      input.addEventListener("input", () => {
        try {
          window.localStorage.setItem(ANALYST_KEY, input.value.trim());
        } catch (_) {
          /* storage unavailable (private mode): the name still works for this page */
        }
      });

      const tabs = ["open", "audit", "resolved"];
      for (const q of tabs) {
        const tab = byId("tab-" + q);
        tab.addEventListener("click", () => {
          ui.queue = q;
          markDirty(["queue"]);
        });
        tab.addEventListener("keydown", (e) => {
          const i = tabs.indexOf(q);
          let j = null;
          if (e.key === "ArrowRight") j = (i + 1) % tabs.length;
          else if (e.key === "ArrowLeft") j = (i + tabs.length - 1) % tabs.length;
          else if (e.key === "Home") j = 0;
          else if (e.key === "End") j = tabs.length - 1;
          if (j == null) return;
          e.preventDefault();
          ui.queue = tabs[j];
          flush();
          byId("tab-" + tabs[j]).focus();
        });
      }

      const list = byId("alert-list");
      list.addEventListener("click", (e) => {
        const btn = e.target.closest("button[data-action]");
        if (!btn) return;
        const id = btn.dataset.id;
        if (btn.dataset.action === "detail") openDetail(id, btn);
        else if (D.clickAllowed(e.detail ? ui.aim : null, id)) doAction(id, btn.dataset.action, null);
        else toast("The list moved under the pointer: nothing was changed. Point at the alert again.", "warn");
      });
      document.addEventListener("pointermove", (e) => {
        if (ui.aim && e.pointerType === "mouse" && ui.aim.x === e.clientX && ui.aim.y === e.clientY) return; // the page moved, not the mouse
        const btn = e.target instanceof Element ? e.target.closest("#alert-list button[data-action]") : null;
        ui.aim = e.pointerType === "mouse" ? { id: btn ? btn.dataset.id : null, x: e.clientX, y: e.clientY } : null;
      }, { passive: true });
      // after the user scrolls, what lies under a resting mouse is what they see: no aim until it moves again
      document.addEventListener("wheel", () => (ui.aim = null), { passive: true });
      // leaving the list releases the held rows (queueHeld)
      for (const ev of ["pointerleave", "focusout"]) list.addEventListener(ev, () => markDirty(["queue"]));
      byId("detail-actions").addEventListener("click", (e) => {
        const btn = e.target.closest("button[data-action]");
        if (btn) doAction(btn.dataset.id, btn.dataset.action, byId("detail-note").value.trim() || null);
      });
      byId("detail-close").addEventListener("click", closeDetail);
      document.addEventListener("keydown", (e) => {
        if (e.key === "Escape" && ui.detailId) closeDetail();
      });

      byId("replay-form").addEventListener("submit", (e) => {
        e.preventDefault();
        replayAction("replayStart", readReplayBody, "replay started");
      });
      byId("rp-btn-pause").addEventListener("click", () => replayAction("replayPause", null, "paused"));
      byId("rp-btn-resume").addEventListener("click", () => replayAction("replayResume", null, "resumed"));
      byId("rp-btn-stop").addEventListener("click", () => replayAction("replayStop", null, "stopped"));
      byId("rp-btn-speed").addEventListener("click", () => replayAction("replaySpeed", () => ({ speed: readSpeed(false) }), "speed changed"));

      byId("model-list").addEventListener("click", (e) => {
        const btn = e.target.closest("button[data-activate]");
        if (btn) activateModel(btn.dataset.activate);
      });
      byId("models-refresh").addEventListener("click", refreshModels);

      let resizeTimer = 0;
      window.addEventListener("resize", () => {
        clearTimeout(resizeTimer);
        resizeTimer = setTimeout(() => markDirty(["drift", "latency"]), 150);
      });
    }

    /* 1 s housekeeping: staleness, periodic feedback summary, replay polling while active. */
    function tick() {
      const t = nowMs();
      if (connState === "open" && t - lastMsgAt > STALE_MS) setConn("stalled");
      else if (connState === "stalled") setConn("stalled");
      if (store.run && connState === "open" && t - lastFeedbackAt > FEEDBACK_EVERY_MS) refreshFeedback();
      const st = store.replay && store.replay.state;
      if (store.replayAvailable && D.REPLAY_ACTIVE.has(st) && t - lastReplayPoll > REPLAY_POLL_MS) refreshReplay();
    }

    function boot() {
      wire();
      markDirty(["all"]);
      connect();
      setInterval(tick, 1000);
      document.body.dataset.app = "ready";
    }

    if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", boot);
    else boot();
  })(Dash);
}
