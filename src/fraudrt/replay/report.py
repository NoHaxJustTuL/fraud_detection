"""Run reports: latency summaries, the logged-latency comparison and the online/offline parity check.

* :func:`dist`: n / mean / percentiles / max of a latency sample (finite values only; numpy's default
  linear-interpolation percentiles).
* :func:`logged_response_time`: the original system's logged ``response_time_ms`` (Zenodo ``meta_response_time_ms``,
  all rows), labelled :data:`LOGGED_LABEL`; only single-request latency is ever compared with it.
* :func:`offline_parity`: recompute every ``scored_tx`` row of a run DB offline with the same artifact
  (``build_features`` -> ``booster.predict(raw_score=True, num_threads=1)`` -> vectorized Platt -> policy with
  the OOD guard) and compare with what the service logged: max |diff| of raw score and risk (must be 0) and
  decision / model-decision / OOD-flag agreement. :func:`parity_problems` turns that into a verdict that also
  requires the reported runs to be there in full.
* :func:`alerts_per_event_hour`: alerts by kind and traffic per UTC event-hour of a run.
* Notebook 04 helpers over a run DB: :func:`run_rows`, :func:`run_alerts`, :func:`service_time_by_work`,
  :func:`throughput_timeline`, :func:`hourly_expected` (alerts and audits per event-hour vs their expectation),
  :func:`tier_table`, :func:`feedback_table`; figures :func:`plot_latency`, :func:`plot_alerts_per_hour`,
  :func:`plot_throughput`. They read ids, decisions and timings only, never payloads.

The audit-sampling analysis (power table, 10,000-run simulation) is :mod:`fraudrt.replay.audit_report`.
"""

from __future__ import annotations

import json
import sqlite3
import time
from pathlib import Path
from typing import Any, Iterable

import numpy as np

from fraudrt.config import Config

LOGGED_LABEL = "logged response_time_ms (includes network/DB; provenance unverified)"
LOGGED_PLANNING = {"mean": 372.0, "p95": 449.0}  # PLAN.md planning numbers (fallback when data is missing)
PERCENTILES = (50, 90, 95, 99)


def dist(values: Iterable[float] | np.ndarray) -> dict:
    """``{"n", "mean", "p50", "p90", "p95", "p99", "max"}`` over the finite values (None when empty)."""
    v = np.asarray(list(values) if not isinstance(values, np.ndarray) else values, dtype=np.float64)
    v = v[np.isfinite(v)]
    if not v.size:
        return {"n": 0, "mean": None, **{f"p{p}": None for p in PERCENTILES}, "max": None}
    q = np.percentile(v, PERCENTILES)
    return {"n": int(v.size), "mean": float(v.mean()), **{f"p{p}": float(x) for p, x in zip(PERCENTILES, q)},
            "max": float(v.max())}


def logged_response_time(cfg: Config) -> dict:
    """The incumbent's logged ``response_time_ms`` (Zenodo v7, every row), or the planning numbers."""
    try:
        from fraudrt.data.loaders import load_processed

        df = load_processed("zenodo_v7", cfg, columns=["meta_response_time_ms"])
        out = dist(df["meta_response_time_ms"].to_numpy(dtype=np.float64))
        out["source"] = "data/processed/zenodo_v7.parquet meta_response_time_ms (all rows)"
    except (FileNotFoundError, KeyError, ValueError):
        out = {"n": None, **LOGGED_PLANNING, "source": "PLAN.md planning numbers (data not available)"}
    out["label"] = LOGGED_LABEL
    return out


def connect_ro(db_path: str | Path) -> sqlite3.Connection:
    """Read-only SQLite connection with dict-like rows (never creates the file)."""
    path = Path(db_path)
    if not path.is_file():
        raise FileNotFoundError(f"{path} not found")
    conn = sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    return conn


def query(db_path: str | Path, sql: str, params: tuple = ()) -> list[dict]:
    """Rows of a read-only query as dicts."""
    conn = connect_ro(db_path)
    try:
        return [dict(r) for r in conn.execute(sql, params)]
    finally:
        conn.close()


def alerts_per_event_hour(db_path: str | Path, run_id: str) -> list[dict]:
    """Per UTC event-hour of a run: transactions scored and alerts by kind."""
    tx = query(db_path, "SELECT CAST(event_time / 3600 AS INTEGER) AS h, COUNT(*) AS n FROM scored_tx "
               "WHERE run_id = ? GROUP BY h ORDER BY h", (run_id,))
    al = query(db_path, "SELECT CAST(event_time / 3600 AS INTEGER) AS h, kind, COUNT(*) AS n FROM alerts "
               "WHERE run_id = ? GROUP BY h, kind", (run_id,))
    by_hour: dict[int, dict] = {}
    for r in tx:
        h = int(r["h"])
        by_hour[h] = {"hour_start": float(h * 3600),
                      "hour_utc": time.strftime("%Y-%m-%dT%H:00Z", time.gmtime(h * 3600)),
                      "tx": int(r["n"]), "MODEL": 0, "OOD": 0, "AUDIT": 0}
    for r in al:
        h = int(r["h"])
        row = by_hour.setdefault(h, {"hour_start": float(h * 3600),
                                     "hour_utc": time.strftime("%Y-%m-%dT%H:00Z", time.gmtime(h * 3600)),
                                     "tx": 0, "MODEL": 0, "OOD": 0, "AUDIT": 0})
        row[str(r["kind"])] = int(r["n"])
    return [by_hour[h] for h in sorted(by_hour)]


def _run_datasets(db_path: str | Path) -> dict[str, str | None]:
    return {r["run_id"]: r["dataset"] for r in query(db_path, "SELECT run_id, dataset FROM runs")}


def offline_parity(db_path: str | Path, cfg: Config, run_ids: list[str] | None = None) -> dict:
    """Recompute logged ``scored_tx`` rows offline and compare (see the module docstring).

    ``run_ids`` None checks every row in the DB. Returns ``{"runs": {run_id: {...}}, "n", "max_abs_diff_raw_score",
    "max_abs_diff_risk", "bit_exact", "decision_agreement", ...}``.
    """
    from fraudrt.data.loaders import load_processed
    from fraudrt.features import RAW_INPUTS, build_features, raw_matrix
    from fraudrt.modeling.artifact import load_artifact
    from fraudrt.modeling.calibration import Platt
    from fraudrt.modeling.policy import Policy
    from fraudrt.serving.ood import OodGuard

    sql = ("SELECT run_id, transaction_id, model_id, raw_score, risk, decision, model_decision, ood_flags "
           "FROM scored_tx")
    params: tuple = ()
    if run_ids:
        sql += f" WHERE run_id IN ({','.join('?' * len(run_ids))})"
        params = tuple(run_ids)
    rows = query(db_path, sql + " ORDER BY rowid", params)
    datasets = _run_datasets(db_path)
    groups: dict[tuple[str, str | None], list[dict]] = {}
    for r in rows:
        groups.setdefault((r["model_id"], datasets.get(r["run_id"])), []).append(r)

    frames: dict[str, Any] = {}
    per_run: dict[str, dict] = {}
    for (model_id, dataset), grp in groups.items():
        art = load_artifact(model_id, cfg.paths.models)
        ds = dataset or art.dataset
        if ds not in frames:
            frames[ds] = load_processed(ds, cfg, columns=["transaction_id", *RAW_INPUTS]).set_index("transaction_id")
        frame = frames[ds]
        ids = [r["transaction_id"] for r in grp]
        found = np.array([t in frame.index for t in ids], dtype=bool)
        sub = frame.loc[[t for t, ok in zip(ids, found) if ok]]
        raw_in = raw_matrix(sub)
        offline_raw = art.booster.predict(build_features(sub), raw_score=True, num_threads=1)
        offline_p = Platt.from_dict(art.metadata["calibration"])(offline_raw)
        policy = Policy.from_dict(art.metadata["policy"])
        guard = OodGuard.from_metadata(art.metadata)
        ood = guard.is_ood(raw_in)
        off_dec = policy.decide_many(offline_p, ood)
        off_model_dec = policy.decide_many(offline_p)
        off_flags = [f for f, _ in guard.flags(raw_in)]
        kept = [r for r, ok in zip(grp, found) if ok]
        online_raw = np.array([r["raw_score"] for r in kept], dtype=np.float64)
        online_p = np.array([r["risk"] for r in kept], dtype=np.float64)
        for k, r in enumerate(kept):
            run = per_run.setdefault(r["run_id"], _empty_parity(r["run_id"], ds, model_id))
            run["n"] += 1
            d_raw = abs(online_raw[k] - offline_raw[k])
            d_p = abs(online_p[k] - offline_p[k])
            run["max_abs_diff_raw_score"] = max(run["max_abs_diff_raw_score"], float(d_raw))
            run["max_abs_diff_risk"] = max(run["max_abs_diff_risk"], float(d_p))
            run["n_raw_score_not_bit_identical"] += int(online_raw[k] != offline_raw[k])
            run["n_risk_not_bit_identical"] += int(online_p[k] != offline_p[k])
            run["decision_agree"] += int(r["decision"] == off_dec[k])
            run["model_decision_agree"] += int(r["model_decision"] == off_model_dec[k])
            run["ood_flags_agree"] += int(sorted(json.loads(r["ood_flags"] or "[]")) == sorted(off_flags[k]))
        for r, ok in zip(grp, found):
            if not ok:
                per_run.setdefault(r["run_id"], _empty_parity(r["run_id"], ds, model_id))["missing_in_dataset"] += 1
    for run in per_run.values():
        n = run["n"]
        run["decision_agreement"] = run["decision_agree"] / n if n else None
        run["model_decision_agreement"] = run["model_decision_agree"] / n if n else None
        run["ood_flags_agreement"] = run["ood_flags_agree"] / n if n else None
        run["bit_exact"] = bool(n and run["n_raw_score_not_bit_identical"] == 0 and run["n_risk_not_bit_identical"] == 0)
    n_all = sum(r["n"] for r in per_run.values())
    agree = sum(r["decision_agree"] for r in per_run.values())
    return {
        "method": "offline: build_features -> booster.predict(raw_score=True, num_threads=1) -> Platt (vectorized) "
                  "-> policy with the OOD guard, same artifact as the service (scored_tx.model_id)",
        "db": cfg.rel(db_path),
        "n": n_all,
        "missing_in_dataset": sum(r["missing_in_dataset"] for r in per_run.values()),
        "max_abs_diff_raw_score": max((r["max_abs_diff_raw_score"] for r in per_run.values()), default=None),
        "max_abs_diff_risk": max((r["max_abs_diff_risk"] for r in per_run.values()), default=None),
        "bit_exact": bool(per_run) and all(r["bit_exact"] for r in per_run.values()),
        "decision_agreement": agree / n_all if n_all else None,
        "model_decision_agreement": sum(r["model_decision_agree"] for r in per_run.values()) / n_all if n_all else None,
        "ood_flags_agreement": sum(r["ood_flags_agree"] for r in per_run.values()) / n_all if n_all else None,
        "runs": per_run,
    }


def recorded_rows(run: dict) -> dict[str, int]:
    """``{run_id: scored_tx rows}`` that a run JSON says its DB holds (the single-request and the batch pass)."""
    batch = run.get("batch_pass") or {}
    passes = [(run.get("run_id"), run.get("counts") or {}), (batch.get("run_id"), batch)]
    return {rid: int(p["scored_tx_rows"]) for rid, p in passes if rid and p.get("scored_tx_rows") is not None}


def parity_problems(parity: dict, expected: dict[str, int] | None = None) -> list[str]:
    """Why an :func:`offline_parity` result is not a pass (empty: it is). ``expected`` (:func:`recorded_rows`) are
    the runs that must have been compared, each with its full row count."""
    out = [] if parity["n"] else ["no rows compared"]
    for rid, r in parity["runs"].items():
        if r["missing_in_dataset"]:
            out.append(f"run {rid}: {r['missing_in_dataset']} rows not in the dataset")
        if not r["bit_exact"]:
            out.append(f"run {rid}: scores are not bit exact")
        for key in ("decision_agreement", "model_decision_agreement", "ood_flags_agreement"):
            if r[key] != 1.0:
                out.append(f"run {rid}: {key} {r[key]}")
    for rid, n in (expected or {}).items():
        got = parity["runs"].get(rid, {}).get("n", 0)
        if got != n:
            out.append(f"run {rid}: {got} of its {n} recorded rows compared")
    return out


def _empty_parity(run_id: str, dataset: str, model_id: str) -> dict:
    return {"run_id": run_id, "dataset": dataset, "model_id": model_id, "n": 0, "missing_in_dataset": 0,
            "max_abs_diff_raw_score": 0.0, "max_abs_diff_risk": 0.0, "n_raw_score_not_bit_identical": 0,
            "n_risk_not_bit_identical": 0, "decision_agree": 0, "model_decision_agree": 0, "ood_flags_agree": 0}


def single_latency_from_db(db_path: str | Path, run_id: str | None = None) -> tuple[str | None, dict]:
    """(run_id, service_time_ms distribution) of single requests (``batch = 0``) of a run (default: the run
    with the most single requests)."""
    if run_id is None:
        best = query(db_path, "SELECT run_id, COUNT(*) AS n FROM scored_tx WHERE batch = 0 GROUP BY run_id "
                     "ORDER BY n DESC LIMIT 1")
        run_id = best[0]["run_id"] if best else None
    if run_id is None:
        return None, dist([])
    vals = [r["service_time_ms"] for r in query(db_path, "SELECT service_time_ms FROM scored_tx WHERE run_id = ? "
                                                 "AND batch = 0", (run_id,))]
    return run_id, dist(vals)


def latency_comparison(run: dict, logged: dict) -> list[dict]:
    """Rows of the single-request latency table (ours vs the logged number), from a run JSON."""
    lat = run.get("latency", {})
    rows = []
    for key, name in (
        ("service_time_ms", "service time (handler entry -> response ready)"),
        ("server_http_ms", "server HTTP time (ASGI middleware)"),
        ("client_loopback_ms", "loopback client time (httpx, same machine)"),
        ("decision_to_sse_ms", "decision -> SSE receipt (alert events)"),
    ):
        d = lat.get(key) or {}
        if d.get("n") and d.get("n_percentiles", d["n"]) < d["n"]:  # the monitor keeps its last latency_samples only
            name += f", percentiles over the last {d['n_percentiles']:,}"
        rows.append({"metric": name, "n": d.get("n"), "mean": d.get("mean"), "p50": d.get("p50"),
                     "p95": d.get("p95"), "p99": d.get("p99"), "max": d.get("max")})
    rows.append({"metric": logged.get("label", LOGGED_LABEL), "n": logged.get("n"), "mean": logged.get("mean"),
                 "p50": logged.get("p50"), "p95": logged.get("p95"), "p99": logged.get("p99"), "max": logged.get("max")})
    return rows


# ------------------------------------------------------------------------ notebook 04 helpers
def run_rows(db_path: str | Path, run_id: str) -> Any:
    """``scored_tx`` rows of one run as a DataFrame, in write order (no payloads, no inputs)."""
    import pandas as pd

    rows = query(db_path, "SELECT transaction_id, event_time, amount, risk, decision, model_decision, ood_flags, audit, "
                 "audit_weight, alert_id, decided_at, service_time_ms, batch FROM scored_tx WHERE run_id = ? "
                 "ORDER BY rowid", (run_id,))
    return pd.DataFrame(rows, columns=["transaction_id", "event_time", "amount", "risk", "decision", "model_decision",
                                       "ood_flags", "audit", "audit_weight", "alert_id", "decided_at", "service_time_ms",
                                       "batch"])


def run_alerts(db_path: str | Path, run_id: str) -> Any:
    """``alerts`` rows of one run as a DataFrame (lifecycle columns only)."""
    import pandas as pd

    cols = ["alert_id", "transaction_id", "kind", "state", "decision", "risk", "event_time", "audit_weight",
            "decided_at", "created_at", "updated_at", "resolution", "actor"]
    return pd.DataFrame(query(db_path, f"SELECT {', '.join(cols)} FROM alerts WHERE run_id = ? ORDER BY rowid",
                              (run_id,)), columns=cols)


def service_time_by_work(rows: Any) -> list[dict]:
    """``service_time_ms`` split by the work done. Single requests: plain ALLOW rows vs rows whose reasons were
    computed (``pred_contrib``: alerted or audited). Batch rows carry the batch time / n, the same amortized
    value for every row of a batch, so they are summarized as one group."""
    out = []
    ms = rows["service_time_ms"].to_numpy(dtype=np.float64)
    batch = rows["batch"].fillna(0).to_numpy().astype(bool)
    flagged = rows["alert_id"].notna().to_numpy()
    for name, mask in (("plain ALLOW (no reasons)", ~flagged), ("alerted or audited (reasons computed)", flagged)):
        if (mask & ~batch).any():
            out.append({"mode": "single request", "rows": name, **dist(ms[mask & ~batch])})
    if batch.any():
        out.append({"mode": "batch (amortized per tx)", "rows": "all rows (batch time / n)", **dist(ms[batch])})
    return out


def throughput_timeline(rows: Any, bin_s: float = 1.0) -> Any:
    """Transactions decided per second in consecutive full ``bin_s`` windows of wall time (from ``decided_at``)
    since the run's first decision; the last, partial window is dropped (at least one window is kept)."""
    import pandas as pd

    t = rows["decided_at"].to_numpy(dtype=np.float64)
    t = t[np.isfinite(t)]
    if not t.size:
        return pd.DataFrame({"wall_s": [], "tps": []})
    n_bins = max(int((t.max() - t.min()) // bin_s), 1)
    edges = np.arange(n_bins + 1) * bin_s
    counts, _ = np.histogram(t - t.min(), bins=edges)
    return pd.DataFrame({"wall_s": edges[:-1], "tps": counts / bin_s})


def hourly_expected(rows: Any, *, expected_alerts_per_1000: float, sampler: Any) -> Any:
    """Per UTC event-hour: transactions, MODEL+OOD alerts (decision >= REVIEW) and AUDIT alerts, each next to its
    expectation and the central 95% Poisson interval of that expectation. Expected alerts use the model's val rate
    (``policy.expected_alerts_per_1000``); expected audits are the sum of the inclusion probabilities of the hour's
    ALLOW rows (the sampler of the run's model)."""
    import pandas as pd

    from fraudrt.modeling.calibration import poisson_interval

    df = pd.DataFrame({"hour": (rows["event_time"].to_numpy(dtype=np.float64) // 3600).astype(np.int64),
                       "alert": (rows["decision"] != "ALLOW").to_numpy(),
                       "audit": rows["audit"].fillna(0).to_numpy().astype(bool),
                       "pi": np.where(rows["decision"] == "ALLOW",
                                      sampler.inclusion_probs(rows["risk"].to_numpy(dtype=np.float64)), 0.0)})
    g = df.groupby("hour", sort=True).agg(tx=("alert", "size"), alerts=("alert", "sum"), audits=("audit", "sum"),
                                          expected_audits=("pi", "sum")).reset_index()
    g["hour_utc"] = [time.strftime("%Y-%m-%dT%H:00Z", time.gmtime(int(h) * 3600)) for h in g["hour"]]
    g["expected_alerts"] = g["tx"] * float(expected_alerts_per_1000) / 1000.0
    for col in ("alerts", "audits"):
        iv = [poisson_interval(float(mu)) for mu in g[f"expected_{col}"]]
        g[f"{col}_lo95"], g[f"{col}_hi95"] = [a for a, _ in iv], [b for _, b in iv]
        g[f"{col}_inside95"] = (g[col] >= g[f"{col}_lo95"]) & (g[col] <= g[f"{col}_hi95"])
    return g[["hour_utc", "tx", "alerts", "expected_alerts", "alerts_lo95", "alerts_hi95", "alerts_inside95", "audits",
              "expected_audits", "audits_lo95", "audits_hi95", "audits_inside95"]]


def tier_table(rows: Any, labels: Any) -> Any:
    """Decisions of one run by tier with the held-out known labels (``labels``: a Series indexed by
    transaction_id): rows, known frauds, legit, precision of known frauds."""
    import pandas as pd

    y = labels.reindex(rows["transaction_id"]).to_numpy()
    df = pd.DataFrame({"decision": rows["decision"].to_numpy(), "fraud": y.astype(np.float64)})
    g = df.groupby("decision").agg(rows=("fraud", "size"), known_frauds=("fraud", "sum")).reindex(["BLOCK", "REVIEW", "ALLOW"])
    g = g.fillna(0).astype({"rows": int, "known_frauds": int})
    g["legit"] = g["rows"] - g["known_frauds"]
    g["share_known_fraud"] = g["known_frauds"] / g["rows"].where(g["rows"] > 0)
    return g


def feedback_table(db_path: str | Path, run_id: str) -> Any:
    """The run's feedback rows grouped by label_source / actor / alert kind / decision: rows, confirmed frauds,
    false positives and the confirmed share (simulated when the actor is the oracle)."""
    import pandas as pd

    rows = query(db_path, "SELECT label_source, actor, kind, decision, COUNT(*) AS n, SUM(label) AS confirmed, "
                 "SUM(sampling_weight IS NOT NULL) AS weighted FROM feedback WHERE run_id = ? "
                 "GROUP BY label_source, actor, kind, decision ORDER BY label_source, kind, decision", (run_id,))
    df = pd.DataFrame(rows, columns=["label_source", "actor", "kind", "decision", "n", "confirmed", "weighted"])
    df["false_positive"] = df["n"] - df["confirmed"]
    df["confirmed_share"] = df["confirmed"] / df["n"]
    return df


def _plt():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    return plt


def _save(fig: Any, path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path)
    _plt().close(fig)
    return path


def plot_latency(path: str | Path, run: dict, service_ms: np.ndarray, batch_ms: np.ndarray | None,
                 logged_ms: np.ndarray | None) -> Path:
    """Left: single-request latency distributions (log x): service time and the amortized batch time per
    transaction (per row, from the run DB), the server HTTP time (the monitor's histogram) and the original
    system's logged ``response_time_ms`` (:data:`LOGGED_LABEL`, not like for like). Right: p50 / p95 / p99 of every
    measured path against its target."""
    from fraudrt.modeling.evaluate import INK, INK2, PALETTE, _axes_style

    plt = _plt()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.8, 4.4), dpi=150, gridspec_kw={"width_ratios": [1.1, 1]})
    edges = np.geomspace(0.01, 2000.0, 61)
    series = [("service time, single requests (DB)", service_ms, PALETTE["lgbm"], "-")]
    if batch_ms is not None and len(batch_ms):
        series.append(("service time per tx, batch of <= 200 (amortized)", batch_ms, PALETTE["incumbent"], "-"))
    if logged_ms is not None and len(logged_ms):
        series.append(("logged response_time_ms (original system; not like for like)", logged_ms, PALETTE["lr"], "-"))
    for name, v, color, style in series:
        v = np.asarray(v, dtype=np.float64)
        v = v[np.isfinite(v) & (v > 0)]
        c, _ = np.histogram(np.clip(v, edges[0], edges[-1]), bins=edges)
        ax1.stairs(c / max(c.sum(), 1), edges, color=color, linewidth=2, linestyle=style, label=name)
    http = (run.get("latency", {}).get("server_http_ms") or {}).get("hist")
    if http:
        he, hc = np.asarray(http["edges"], dtype=np.float64), np.asarray(http["counts"], dtype=np.float64)
        ax1.stairs(hc / max(hc.sum(), 1), he, color=INK2, linewidth=1.5, linestyle="--",
                   label="server HTTP time (monitor histogram, coarse bins)")
    ax1.set_xscale("log")
    ax1.set_ylim(0.0, ax1.get_ylim()[1] * 1.55)  # head room for the legend
    ax1.set_xlabel("milliseconds (log)")
    ax1.set_ylabel("share of requests per bin")
    ax1.set_title("Latency distributions (one machine, loopback)", fontsize=9, color=INK, loc="left")
    ax1.legend(frameon=False, fontsize=6.5, loc="upper right", labelcolor=INK)
    _axes_style(ax1)

    lat, targets = run.get("latency", {}), run.get("targets_ms", {})
    batch = (run.get("batch_pass") or {}).get("amortized_service_time_ms_per_tx")
    logged = run.get("logged_response_time_ms") or {}
    rows = [("service time", lat.get("service_time_ms"), targets.get("service_p95")),
            ("server HTTP", lat.get("server_http_ms"), targets.get("server_http_p95")),
            ("loopback client", lat.get("client_loopback_ms"), targets.get("client_loopback_p95")),
            ("decision -> SSE", lat.get("decision_to_sse_ms"), targets.get("decision_to_sse_p95")),
            ("batch, per tx (amortized)", batch, None),
            ("logged response_time_ms\n(not like for like)", logged, None)]
    rows = [r for r in rows if r[1] and r[1].get("p50") is not None]
    for i, (name, d, target) in enumerate(rows):
        y = len(rows) - 1 - i
        color = PALETTE["lr"] if name.startswith("logged") else PALETTE["lgbm"]
        ax2.plot([d["p50"], d["p99"]], [y, y], color=color, linewidth=2)
        ax2.plot([d["p50"]], [y], marker="o", markersize=5, color=color, linestyle="none")
        ax2.plot([d["p95"]], [y], marker="D", markersize=7, color=color, markeredgecolor="white", markeredgewidth=1.5,
                 linestyle="none", zorder=5)
        ax2.annotate(f"p95 {d['p95']:.3g}", (d["p95"], y), textcoords="offset points", xytext=(0, 7), ha="center",
                     fontsize=7, color=INK)
        if target:
            ax2.plot([target], [y], marker="|", markersize=14, markeredgewidth=2, color=INK, linestyle="none")
            ax2.annotate(f"target {target:g}", (target, y), textcoords="offset points", xytext=(4, -10), fontsize=6.5,
                         color=INK2)
    ax2.set_yticks(range(len(rows)), [r[0] for r in rows][::-1], fontsize=7)
    ax2.set_xscale("log")
    ax2.set_xlabel("milliseconds (log)\nline p50 to p99, diamond p95, bar = p95 target", fontsize=8)
    ax2.set_title("Percentiles vs targets", fontsize=9, color=INK, loc="left")
    _axes_style(ax2)
    return _save(fig, path)


def plot_alerts_per_hour(path: str | Path, hourly: Any) -> Path:
    """MODEL+OOD alerts and AUDIT alerts per UTC event-hour against their expectation and 95% Poisson interval."""
    from fraudrt.modeling.evaluate import INK, INK2, PALETTE, _axes_style

    plt = _plt()
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 3.6), dpi=150)
    x = np.arange(len(hourly))
    labels = [h[11:16] for h in hourly["hour_utc"]]
    for ax, col, title, color in ((axes[0], "alerts", "MODEL + OOD alerts per event-hour", PALETTE["lgbm"]),
                                  (axes[1], "audits", "AUDIT alerts per event-hour", PALETTE["incumbent"])):
        ax.fill_between(x, hourly[f"{col}_lo95"], hourly[f"{col}_hi95"], color="#ececec", step="mid", linewidth=0,
                        label="95% Poisson interval of the expectation")
        ax.step(x, hourly[f"expected_{col}"], where="mid", color=INK2, linewidth=1.5, label="expected")
        ax.plot(x, hourly[col], color=color, marker="o", markersize=5, linewidth=2, label="observed")
        ax.set_xticks(x, labels, fontsize=7)
        ax.set_xlabel(f"event hour (UTC, {hourly['hour_utc'].iloc[0][:10]})" if len(hourly) else "event hour (UTC)")
        ax.set_ylabel("count")
        ax.set_title(title, fontsize=9, color=INK, loc="left")
        ax.set_ylim(bottom=0)
        _axes_style(ax)
        ax.legend(frameon=False, fontsize=7, loc="upper right", labelcolor=INK)
    return _save(fig, path)


def plot_throughput(path: str | Path, timelines: dict[str, Any]) -> Path:
    """Transactions decided per wall second for each pass (``{label: throughput_timeline(...)}``)."""
    from fraudrt.modeling.evaluate import INK, PALETTE, _axes_style

    plt = _plt()
    colors = [PALETTE["lgbm"], PALETTE["incumbent"], PALETTE["lr"]]
    fig, ax = plt.subplots(figsize=(6.4, 3.4), dpi=150)
    for (name, tl), color in zip(timelines.items(), colors):
        ax.plot(tl["wall_s"], tl["tps"], color=color, linewidth=2, label=name)
    ax.set_yscale("log")
    ax.set_xlabel("wall seconds since the pass started")
    ax.set_ylabel("transactions decided per second (log)")
    ax.set_title("Throughput (server + client in one process, max speed)", fontsize=9, color=INK, loc="left")
    _axes_style(ax)
    ax.legend(frameon=False, fontsize=7, labelcolor=INK)
    return _save(fig, path)
