"""Request schemas. Input layer 1 (-> 422, not scored) is the strict ``TransactionIn`` model.

* finite floats only (``allow_inf_nan=False``), no bool/str coercion (``strict=True``; ints are accepted for
  floats and become floats), ``extra="forbid"`` (the leakage guard at the API: no incumbent outputs, ids or
  labels can ride along);
* bounds: ``amount`` in [0, 1e7], ``|v| <= 1000``, ``event_time`` in years 2000-2100, and the id pattern
  ``^[A-Za-z0-9_.:-]{1,64}$`` (accepts ``ULB-000123``, Zenodo's 15-character ids, ``txn_...`` and hex ids).

Pydantic's Rust regex engine anchors ``$`` at the very end, so ``"abc\\n"`` is rejected.
"""

from __future__ import annotations

from datetime import date
from typing import Annotated, Any, Literal

from pydantic import AfterValidator, BaseModel, ConfigDict, Field, TypeAdapter

from fraudrt.modeling.artifact import INPUT_BOUNDS

TX_ID_PATTERN = r"^[A-Za-z0-9_.:-]{1,64}$"
EVENT_TIME_MIN, EVENT_TIME_MAX = (float(x) for x in INPUT_BOUNDS["event_time"])
AMOUNT_MIN, AMOUNT_MAX = (float(x) for x in INPUT_BOUNDS["amount"])
V_ABS_MAX = float(INPUT_BOUNDS["v_abs_max"])
BATCH_MAX = 500  # items per POST /v1/score/batch; more -> 413

VFloat = Annotated[float, Field(ge=-V_ABS_MAX, le=V_ABS_MAX)]


class TransactionIn(BaseModel):
    """One transaction to score: ``{transaction_id, event_time, amount, v1..v28}``."""

    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False, frozen=True)

    transaction_id: Annotated[str, Field(pattern=TX_ID_PATTERN)]
    event_time: Annotated[float, Field(ge=EVENT_TIME_MIN, le=EVENT_TIME_MAX)]
    amount: Annotated[float, Field(ge=AMOUNT_MIN, le=AMOUNT_MAX)]
    v1: VFloat
    v2: VFloat
    v3: VFloat
    v4: VFloat
    v5: VFloat
    v6: VFloat
    v7: VFloat
    v8: VFloat
    v9: VFloat
    v10: VFloat
    v11: VFloat
    v12: VFloat
    v13: VFloat
    v14: VFloat
    v15: VFloat
    v16: VFloat
    v17: VFloat
    v18: VFloat
    v19: VFloat
    v20: VFloat
    v21: VFloat
    v22: VFloat
    v23: VFloat
    v24: VFloat
    v25: VFloat
    v26: VFloat
    v27: VFloat
    v28: VFloat


# The batch path validates each raw item with this adapter (same rules as the single endpoint).
TRANSACTION_ADAPTER: TypeAdapter[TransactionIn] = TypeAdapter(TransactionIn)


class _Body(BaseModel):
    model_config = ConfigDict(extra="forbid")


class BatchIn(_Body):
    """``{"items": [...]}``; items stay raw so each one gets its own status (200 / 422 / 409)."""

    items: list[Any]


Name = Annotated[str, Field(min_length=1, max_length=64)]
Note = Annotated[str, Field(max_length=500)]


def _calendar_day(value: str) -> str:
    date.fromisoformat(value)  # ValueError (-> 422) for e.g. 2026-13-45
    return value


Day = Annotated[str, Field(pattern=r"^\d{4}-\d{2}-\d{2}$"), AfterValidator(_calendar_day)]  # UTC day YYYY-MM-DD


class RunIn(_Body):
    """``POST /v1/runs``: open a new run (idempotency scope, monitor windows and KPIs are per run)."""

    kind: Annotated[str, Field(pattern=r"^[a-z][a-z0-9_-]{0,31}$")] = "manual"
    dataset: Annotated[str, Field(pattern=r"^[A-Za-z0-9_-]{1,32}$")] | None = None
    split: Literal["train", "val", "test"] | None = None
    speed: Annotated[float, Field(gt=0, allow_inf_nan=False)] | None = None
    label: Annotated[str, Field(max_length=200)] | None = None
    day: Day | None = None  # one UTC day of traffic: the run's event-time window (else the split bounds)


class AckIn(_Body):
    """``POST /v1/alerts/{id}/ack``."""

    analyst: Name
    note: Note | None = None


class ResolveIn(_Body):
    """``POST /v1/alerts/{id}/resolve``."""

    resolution: Literal["CONFIRMED_FRAUD", "FALSE_POSITIVE"]
    analyst: Name
    note: Note | None = None
    # "oracle" marks simulated labels from the replay oracle (recorded as such in feedback); default human.
    actor: Literal["human", "oracle"] = "human"


class ReplayStartIn(_Body):
    """``POST /v1/replay/start`` (delegated to the in-process replay controller)."""

    dataset: Annotated[str, Field(pattern=r"^[A-Za-z0-9_-]{1,32}$")]
    split: Literal["train", "val", "test"] = "test"
    day: Day | None = None
    speed: Annotated[float, Field(gt=0, allow_inf_nan=False)] | None = None
    oracle: bool = False
    fresh: bool = True
    start: Annotated[int, Field(ge=0)] | None = None
    limit: Annotated[int, Field(ge=1)] | None = None


class SpeedIn(_Body):
    """``POST /v1/replay/speed``."""

    speed: Annotated[float, Field(gt=0, allow_inf_nan=False)]
