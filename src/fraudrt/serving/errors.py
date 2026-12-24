"""API errors and the one ``sanitize`` function used for every 422 body.

``sanitize`` keeps only ``loc``, ``msg`` and ``type`` of each pydantic/FastAPI error. It never passes on
``input``, ``ctx`` or ``url``: those can hold a NaN (which ``json.dumps(allow_nan=False)`` turns into a
500) or echo arbitrary client data. Both the custom ``RequestValidationError`` handler (registered inside
``create_app``) and the batch path (``TypeAdapter`` per item) use it.

Domain errors subclass :class:`ApiError`, which carries its HTTP status; the app maps it to
``{"detail": "..."}``.
"""

from __future__ import annotations

import logging
from itertools import islice
from typing import Any, Iterable, Mapping

log = logging.getLogger(__name__)

MAX_MSG_LEN = 300
MAX_ERRORS = 50  # more than the 31 fields of a transaction; a body can hold any number of unknown keys
MAX_LOC_LEN = 64


def sanitize(errors: Iterable[Mapping[str, Any]]) -> list[dict]:
    """``[{"loc": [...], "msg": str, "type": str}]`` from pydantic / FastAPI error dicts: the first
    :data:`MAX_ERRORS`, with client-chosen keys in ``loc`` cut to :data:`MAX_LOC_LEN` characters."""
    out: list[dict] = []
    for err in islice(errors, MAX_ERRORS):
        loc = [p if isinstance(p, int) and not isinstance(p, bool) else str(p)[:MAX_LOC_LEN] for p in err.get("loc", ())]
        out.append({"loc": loc, "msg": str(err.get("msg", ""))[:MAX_MSG_LEN], "type": str(err.get("type", ""))})
    return out


class ApiError(Exception):
    """An error with an HTTP status; rendered as ``{"detail": detail}``."""

    status_code = 500

    def __init__(self, detail: str) -> None:
        super().__init__(detail)
        self.detail = detail


class NotFoundError(ApiError):
    """Unknown alert, run or model (404)."""

    status_code = 404


class ConflictError(ApiError):
    """The request contradicts the current state (409)."""

    status_code = 409


class IdempotencyConflict(ConflictError):
    """Same (run_id, transaction_id) seen before with a different payload."""

    def __init__(self, run_id: str, transaction_id: str) -> None:
        super().__init__(
            f"transaction_id {transaction_id!r} was already scored in run {run_id} with a different payload"
        )
        self.run_id = run_id
        self.transaction_id = transaction_id


class ServiceUnavailable(ApiError):
    """Fail closed: no model, no run, or the DB writer is not accepting."""

    status_code = 503


def submit_quietly(writer: Any, table: str, row: dict, op: str = "insert") -> bool:
    """``writer.submit`` that logs instead of raising when the writer refuses the row.

    Used only after the caller already checked ``writer.accepts(n_ops)`` (fail closed up front); a refusal here
    means the writer died in the same instant. ``WriterUnavailable`` subclasses
    ``RuntimeError`` (writer contract), so that is what is caught.
    """
    try:
        writer.submit(table, row, op)
    except RuntimeError as exc:
        log.error("writer refused %s %s row: %s", op, table, exc)
        return False
    return True
