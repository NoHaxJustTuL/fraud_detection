"""The scoring pipeline: synchronous and await-free, so each request or batch is atomic on the event loop.

Order per request/batch (the realtime-service contract)::

    validate (strict pydantic) -> idempotency (run_id, transaction_id) -> raw rows -> OOD guard -> features
    -> booster.predict(X, raw_score=True, num_threads=1) -> Platt -> tier (OOD escalates ALLOW to REVIEW)
    -> audit sampler (ALLOW only) -> reasons (pred_contrib, flagged rows only) -> AlertManager.create
    -> hub.publish("tx"/"alert") -> monitor.observe -> writer.submit("scored_tx")

The writer is checked before any work, cached repeats included (503, fail closed): it must accept, with room for
every op the request can cause. The hot path uses no pandas: one numpy row, ``num_threads=1`` and
``pred_contrib`` only for REVIEW/BLOCK/OOD/audit rows. A batch is scored with one vectorized
predict; LightGBM scores rows independently, so every item gets bit-for-bit the same raw score, risk and
decision it would get alone, and item order is preserved.

Alert kind: decision >= REVIEW and the model alone would ALLOW (escalated only by OOD) -> ``OOD``;
decision >= REVIEW otherwise -> ``MODEL``; ALLOW and audit-selected -> ``AUDIT``.

``service_time_ms`` runs from handler entry (``t_entry``) to the moment the response bodies are complete
(decision, reasons, alert). The hand-offs after it (hub publish, monitor observe, writer enqueue) are O(us)
and carry the value, so they are not included. A batch item carries the batch's amortized time (total / items).
``decided_at`` is ``time.time()`` taken per row right after its decision.
"""

from __future__ import annotations

import json
import logging
import time
from typing import Any

import numpy as np
from pydantic import ValidationError

from fraudrt.explain import contributions, top_reasons
from fraudrt.features import RAW_INPUTS, features_from_raw, raw_row, raw_rows
from fraudrt.modeling.policy import ALLOW, decide
from fraudrt.serving.alerts import KIND_AUDIT, KIND_MODEL, KIND_OOD
from fraudrt.serving.errors import IdempotencyConflict, ServiceUnavailable, sanitize, submit_quietly
from fraudrt.serving.idempotency import payload_hash
from fraudrt.serving.ood import RANGE, ZERO_PADDED
from fraudrt.serving.schemas import TRANSACTION_ADAPTER, TransactionIn

log = logging.getLogger(__name__)

BATCH_PATH = "/v1/score/batch"
OPS_PER_TX = 3  # most writer ops one item can cause: alerts + alert_events + scored_tx
_NO_FLAGS = "[]"


def item_transaction_id(item: Any) -> str | None:
    """Best-effort transaction_id of a rejected raw item (untrusted: only a str, truncated, and always
    encodable: JSON ``"\\ud800"`` is a str that neither UTF-8 nor SQLite can store)."""
    tid = item.get("transaction_id") if isinstance(item, dict) else None
    return tid[:64].encode("utf-8", "replace").decode() if isinstance(tid, str) else None


class ScoringService:
    """Scores validated transactions against the registry's active model within the current run."""

    def __init__(self, *, registry: Any, runs: Any, idempotency: Any, alerts: Any, hub: Any, monitor: Any, writer: Any) -> None:
        self.registry = registry
        self.runs = runs
        self.idempotency = idempotency
        self.alerts = alerts
        self.hub = hub
        self.monitor = monitor
        self.writer = writer
        self.counters = {"scored": 0, "cached": 0, "conflicts": 0, "rejected": 0, "batches": 0}
        # run_id -> {pi: ALLOW rows scored with that inclusion probability} (HT stratum populations)
        self._allow_population: dict[str, dict[float, int]] = {}

    # --------------------------------------------------------------------------------- API
    def ready(self, n_items: int = 1) -> tuple[Any, Any]:
        """(active model, current run); raises ServiceUnavailable (503) when scoring ``n_items`` must not proceed."""
        model = self.registry.active
        if model is None:
            raise ServiceUnavailable("no model loaded")
        run = self.runs.current
        if run is None:
            raise ServiceUnavailable("no open run")
        if not self.writer.accepts(OPS_PER_TX * n_items):
            raise ServiceUnavailable("db writer queue has no room for this request (fail closed)" if self.writer.accepting
                                     else "db writer not accepting (fail closed)")
        return model, run

    def score_one(self, tx: TransactionIn, *, t_entry: float) -> dict:
        """Response body for one validated transaction; raises IdempotencyConflict / ServiceUnavailable."""
        model, run = self.ready()
        phash = payload_hash(tx)
        try:
            cached = self.idempotency.lookup(run.run_id, tx.transaction_id, phash)
        except IdempotencyConflict:
            self.counters["conflicts"] += 1
            raise
        if cached is not None:
            self.counters["cached"] += 1
            return cached
        return self._score(model, run, [tx], [phash], raw_row(tx), t_entry=t_entry, batch=False)[0]

    def score_items(self, items: list, *, t_entry: float, path: str = BATCH_PATH) -> list[dict]:
        """Per-item results for raw JSON items, in order:
        ``{"status": 200, "body": {...}} | {"status": 422, "detail": [...]} | {"status": 409, "detail": str}``.

        Duplicate ids inside one batch follow the cross-request rule: the same payload is a cached repeat of
        the first occurrence, a different payload is 409.
        """
        model, run = self.ready(len(items))
        self.counters["batches"] += 1
        results: list[dict | None] = [None] * len(items)
        txs: list[TransactionIn] = []
        hashes: list[str] = []
        positions: list[int] = []
        first: dict[str, tuple[int, str]] = {}  # transaction_id -> (index into txs, payload hash)
        repeats: list[tuple[int, int]] = []  # (item index, index into txs)
        for i, item in enumerate(items):
            try:
                tx = TRANSACTION_ADAPTER.validate_python(item)
            except ValidationError as exc:
                detail = sanitize(exc.errors())
                results[i] = {"status": 422, "detail": detail}
                self.reject(path, item_transaction_id(item), detail, n_errors=exc.error_count())
                continue
            tid = tx.transaction_id
            phash = payload_hash(tx)
            try:
                cached = self.idempotency.lookup(run.run_id, tid, phash)
                seen = first.get(tid)
                if seen is not None and seen[1] != phash:
                    raise IdempotencyConflict(run.run_id, tid)
            except IdempotencyConflict as exc:
                self.counters["conflicts"] += 1
                results[i] = {"status": 409, "detail": exc.detail}
                continue
            if cached is not None:
                self.counters["cached"] += 1
                results[i] = {"status": 200, "body": cached}
            elif seen is not None:
                self.counters["cached"] += 1
                repeats.append((i, seen[0]))
            else:
                first[tid] = (len(txs), phash)
                txs.append(tx)
                hashes.append(phash)
                positions.append(i)
        if txs:
            bodies = self._score(model, run, txs, hashes, raw_rows(txs), t_entry=t_entry, batch=True, n_items=len(items))
            for i, body in zip(positions, bodies):
                results[i] = {"status": 200, "body": body}
            for i, k in repeats:
                results[i] = {"status": 200, "body": {**bodies[k], "cached": True}}
        return results  # type: ignore[return-value]

    def reject(self, path: str, transaction_id: str | None, errors: list[dict], *, n_errors: int) -> None:
        """Record an input-layer-1 rejection (422): ``rejected`` hub event and a ``rejected_requests`` row.
        ``n_errors`` counts all of them; ``errors`` is the sanitized (capped) list."""
        self.counters["rejected"] += 1
        at = time.time()
        self.hub.publish("rejected", {"at": at, "path": path, "transaction_id": transaction_id, "errors": errors})
        if self.writer.accepting:
            run = self.runs.current
            submit_quietly(
                self.writer,
                "rejected_requests",
                {
                    "run_id": run.run_id if run else None,
                    "at": at,
                    "path": path,
                    "transaction_id": transaction_id,
                    "n_errors": n_errors,
                    "errors": json.dumps(errors),
                },
            )

    def allow_population(self, run_id: str) -> dict[float, int]:
        """ALLOW rows scored in a run, per audit inclusion probability (the HT strata)."""
        return dict(self._allow_population.get(run_id, {}))

    def stats(self) -> dict:
        """Counters: scored, cached, conflicts, rejected, batches, idempotency entries."""
        return {**self.counters, "idempotency_entries": len(self.idempotency)}

    # ---------------------------------------------------------------------------- pipeline
    def _score(
        self,
        model: Any,
        run: Any,
        txs: list[TransactionIn],
        hashes: list[str],
        raw: np.ndarray,
        *,
        t_entry: float,
        batch: bool,
        n_items: int = 1,
    ) -> list[dict]:
        n = len(txs)
        run_id = run.run_id
        range_ood, zero_padded, outside = model.ood.masks(raw)
        X = features_from_raw(raw)
        raw_score = model.booster.predict(X, raw_score=True, num_threads=1)
        p = model.platt(raw_score)  # vectorized also for one row: bit-identical to offline scoring
        r_list, p_list = raw_score.tolist(), p.tolist()
        t_block, t_review = model.t_block_f, model.t_review_f
        sampler = model.sampler
        population = self._allow_population.setdefault(run_id, {})

        # tiers and audit selection
        rows: list[tuple[str, str, bool, bool, float | None, float | None]] = []
        flagged: list[int] = []
        for i in range(n):
            s = p_list[i]
            ood = bool(range_ood[i] or zero_padded[i])
            model_decision = decide(s, t_block, t_review, False)
            decision = decide(s, t_block, t_review, ood)
            selected, weight, pi = False, None, None
            if decision == ALLOW:
                pi = sampler.inclusion_prob(s)
                population[pi] = population.get(pi, 0) + 1
                selected, weight = sampler.select(run_id, txs[i].transaction_id, s)
            rows.append((model_decision, decision, ood, selected, weight, pi))
            if decision != ALLOW or selected:
                flagged.append(i)

        # reasons (exact TreeSHAP) for flagged rows only, in one call
        reasons: dict[int, list[dict]] = {}
        if flagged:
            contrib = contributions(model.booster, X[flagged])
            for k, i in enumerate(flagged):
                reasons[i] = top_reasons(contrib[k], raw[i], model.reasons_ref)

        bodies: list[dict] = []
        alert_ids: list[str | None] = []
        flag_lists: list[list[str]] = []
        n_alerts = n_ood = 0
        for i in range(n):
            tx = txs[i]
            model_decision, decision, ood, selected, weight, pi = rows[i]
            flags: list[str] = []
            features: list[str] = []
            if ood:
                n_ood += 1
                if range_ood[i]:
                    flags.append(RANGE)
                    features = [RAW_INPUTS[j] for j in np.flatnonzero(outside[i])]
                if zero_padded[i]:
                    flags.append(ZERO_PADDED)
            if decision != ALLOW:
                kind: str | None = KIND_OOD if model_decision == ALLOW else KIND_MODEL
                n_alerts += 1
            else:
                kind = KIND_AUDIT if selected else None
            decided_at = time.time()
            alert = None
            if kind is not None:
                alert = self.alerts.create(
                    run_id=run_id,
                    transaction_id=tx.transaction_id,
                    kind=kind,
                    decision=decision,
                    risk=p_list[i],
                    amount=tx.amount,
                    event_time=tx.event_time,
                    model_id=model.model_id,
                    reasons=reasons.get(i, []),
                    ood_flags=flags,
                    decided_at=decided_at,
                    audit_weight=weight,
                    audit_pi=pi if selected else None,
                )
            alert_ids.append(alert.alert_id if alert else None)
            flag_lists.append(flags)
            bodies.append(
                {
                    "transaction_id": tx.transaction_id,
                    "decision": decision,
                    "model_decision": model_decision,
                    "risk": p_list[i],
                    "raw_score": r_list[i],
                    "thresholds": model.thresholds(),
                    "reasons": reasons.get(i, []),
                    "ood": {"flags": flags, "features": features},
                    "alert": None if alert is None else {"alert_id": alert.alert_id, "kind": alert.kind, "state": alert.state},
                    "audit": {"selected": selected, "weight": weight},
                    "model_id": model.model_id,
                    "run_id": run_id,
                    "decided_at": decided_at,
                    "service_time_ms": 0.0,
                    "cached": False,
                }
            )

        total_ms = (time.perf_counter() - t_entry) * 1000.0
        per_row_ms = total_ms / n_items  # a batch's time is spread over all its items, cached and rejected ones too
        scored_rows: list[dict] = []
        for i, body in enumerate(bodies):
            body["service_time_ms"] = per_row_ms
            self.idempotency.put(run_id, body["transaction_id"], hashes[i], body)
            tx = txs[i]
            self.hub.publish(
                "tx",
                {
                    "transaction_id": tx.transaction_id,
                    "run_id": run_id,
                    "event_time": tx.event_time,
                    "amount": tx.amount,
                    "risk": body["risk"],
                    "decision": body["decision"],
                    "model_decision": body["model_decision"],
                    "ood_flags": flag_lists[i],
                    "audit": body["audit"]["selected"],
                    "alert_id": alert_ids[i],
                    "decided_at": body["decided_at"],
                    "service_time_ms": per_row_ms,
                },
            )
            scored_rows.append(
                {
                    "run_id": run_id,
                    "transaction_id": tx.transaction_id,
                    "event_time": tx.event_time,
                    "amount": tx.amount,
                    "model_id": model.model_id,
                    "raw_score": body["raw_score"],
                    "risk": body["risk"],
                    "decision": body["decision"],
                    "model_decision": body["model_decision"],
                    "ood_flags": json.dumps(flag_lists[i]) if flag_lists[i] else _NO_FLAGS,
                    "audit": int(body["audit"]["selected"]),
                    "audit_weight": body["audit"]["weight"],
                    "alert_id": alert_ids[i],
                    "decided_at": body["decided_at"],
                    "service_time_ms": per_row_ms,
                    "batch": int(batch),
                    "payload_hash": hashes[i],
                }
            )
        self.counters["scored"] += n
        self.monitor.observe(
            p=p,
            X=X,
            n_alerts=n_alerts,
            n_ood=n_ood,
            service_ms_total=per_row_ms * n,
            batch=batch,
            n_audits=sum(1 for r in rows if r[3]),
            event_time=np.fromiter((tx.event_time for tx in txs), dtype=np.float64, count=n),
            alert_mask=np.fromiter((r[1] != ALLOW for r in rows), dtype=bool, count=n),
            ood_mask=range_ood | zero_padded,
        )
        self._write_scored(scored_rows)
        return bodies

    def _write_scored(self, rows: list[dict]) -> None:
        if len(rows) == 1:
            submit_quietly(self.writer, "scored_tx", rows[0])
            return
        try:
            self.writer.submit_many("scored_tx", rows)
        except RuntimeError as exc:  # WriterUnavailable (checked up front; see submit_quietly)
            log.error("writer refused %d scored_tx rows: %s", len(rows), exc)
