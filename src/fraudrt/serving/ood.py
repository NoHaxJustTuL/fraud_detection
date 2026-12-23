"""Input layer 2: out-of-distribution guard (scored, but escalated to >= REVIEW).

* ``RANGE``: any raw input (v1..v28 or amount) outside the training min/max +/- 25% of the range
  (the envelope stored in ``metadata["ood"]["envelope"]``).
* ``ZERO_PADDED``: >= 3 exact-zero V values (0 rows in either dataset; typical of PaySim-layout rows).

Shared by offline policy fitting (val OOD escalation) and the online scoring pipeline.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from fraudrt.features import RAW_INPUTS

RANGE = "RANGE"
ZERO_PADDED = "ZERO_PADDED"
N_V = 28  # the first 28 raw inputs are v1..v28


@dataclass(frozen=True)
class OodGuard:
    lo: np.ndarray  # (29,) in RAW_INPUTS order
    hi: np.ndarray  # (29,)
    zero_min: int = 3

    @classmethod
    def from_envelope(cls, envelope: dict[str, list[float]], zero_min: int = 3) -> "OodGuard":
        lo = np.array([envelope[c][0] for c in RAW_INPUTS], dtype=np.float64)
        hi = np.array([envelope[c][1] for c in RAW_INPUTS], dtype=np.float64)
        return cls(lo=lo, hi=hi, zero_min=int(zero_min))

    @classmethod
    def from_metadata(cls, meta: dict) -> "OodGuard":
        ood = meta["ood"]
        return cls.from_envelope(ood["envelope"], ood.get("zero_padded_min", 3))

    def masks(self, raw: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(range_mask (n,), zero_mask (n,), out_of_range (n, 29)) for a raw-input matrix."""
        raw = np.asarray(raw, dtype=np.float64).reshape(-1, len(RAW_INPUTS))
        out = (raw < self.lo) | (raw > self.hi)
        zeros = (raw[:, :N_V] == 0.0).sum(axis=1) >= self.zero_min
        return out.any(axis=1), zeros, out

    def is_ood(self, raw: np.ndarray) -> np.ndarray:
        r, z, _ = self.masks(raw)
        return r | z

    def flags(self, raw: np.ndarray) -> list[tuple[list[str], list[str]]]:
        """Per row: (flags, out-of-range feature names)."""
        r, z, out = self.masks(raw)
        res: list[tuple[list[str], list[str]]] = []
        for i in range(len(r)):
            fl: list[str] = []
            feats: list[str] = []
            if r[i]:
                fl.append(RANGE)
                feats = [RAW_INPUTS[j] for j in np.flatnonzero(out[i])]
            if z[i]:
                fl.append(ZERO_PADDED)
            res.append((fl, feats))
        return res
