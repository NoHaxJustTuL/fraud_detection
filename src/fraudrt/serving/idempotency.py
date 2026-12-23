"""Idempotency per run: the key is ``(run_id, transaction_id)``.

* the same payload again returns the stored response body with ``"cached": true`` and has no side effects
  (no alert, hub event, writer op or monitor observation);
* a different payload under the same key raises :class:`IdempotencyConflict` (-> 409);
* the DB's ``UNIQUE(run_id, transaction_id)`` on ``scored_tx`` is the backstop.

The store holds one run at a time: opening a run resets it (memory stays bounded by one run).
"""

from __future__ import annotations

import hashlib
import struct
from typing import Any

from fraudrt.features import RAW_INPUTS
from fraudrt.serving.errors import IdempotencyConflict

_PACK = struct.Struct(f"<{1 + len(RAW_INPUTS)}d")


def payload_hash(tx: Any) -> str:
    """Exact fingerprint of a validated payload: the id plus the bit patterns of event_time and the inputs.

    Values are packed as float64, so ``5`` and ``5.0`` are the same payload; ``-0.0`` and ``0.0`` differ.
    """
    h = hashlib.blake2b(tx.transaction_id.encode(), digest_size=16)
    h.update(_PACK.pack(tx.event_time, *(getattr(tx, c) for c in RAW_INPUTS)))
    return h.hexdigest()


class IdempotencyStore:
    """``(run_id, transaction_id) -> (payload_hash, response body)`` for the current run."""

    def __init__(self) -> None:
        self.run_id: str | None = None
        self._entries: dict[tuple[str, str], tuple[str, dict]] = {}

    def reset(self, run_id: str) -> None:
        """Start a new scope (called when a run opens)."""
        self.run_id = run_id
        self._entries.clear()

    def lookup(self, run_id: str, transaction_id: str, phash: str) -> dict | None:
        """The cached body (``cached`` set to true) for a repeat, None for a new key; raises on a changed payload."""
        hit = self._entries.get((run_id, transaction_id))
        if hit is None:
            return None
        if hit[0] != phash:
            raise IdempotencyConflict(run_id, transaction_id)
        return {**hit[1], "cached": True}

    def put(self, run_id: str, transaction_id: str, phash: str, body: dict) -> None:
        """Remember the response body of a newly scored transaction."""
        self._entries[(run_id, transaction_id)] = (phash, body)

    def __len__(self) -> int:
        return len(self._entries)
