"""Platt scaling: it recovers a known miscalibration, and the fits do not depend on the BLAS thread count."""

from __future__ import annotations

import numpy as np
import pytest
from threadpoolctl import threadpool_limits

from fraudrt.modeling.calibration import Platt, fit_platt
from fraudrt.modeling.logreg import fit_logreg_grid


def _margins(n: int = 60_000, a: float = 0.6, b: float = -1.0) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(0)
    raw = rng.normal(-3.0, 2.5, n)
    return raw, (rng.random(n) < 1 / (1 + np.exp(-(a * raw + b)))).astype(int)


def test_platt_recovers_the_true_slope_and_intercept():
    raw, y = _margins()
    platt = fit_platt(raw, y)
    assert platt.a == pytest.approx(0.6, abs=0.03) and platt.b == pytest.approx(-1.0, abs=0.06)
    assert platt(raw).sum() == pytest.approx(y.sum(), rel=1e-3)
    assert Platt.from_dict(platt.to_dict()) == platt and platt.scalar(raw[0]) == platt(raw[:1])[0]


@pytest.mark.parametrize("model", ["platt", "logreg"])
def test_fits_are_bit_identical_for_any_blas_thread_count(model):
    fits = set()
    for n in (20_000, 100_000):  # threading only shows in the last bits, and not at every size
        raw, y = _margins(n)
        X = np.random.default_rng(1).normal(size=(20_000, 29)) + y[:20_000, None] * 0.3
        for threads in (1, 2, 3, 4):
            with threadpool_limits(limits=threads, user_api="blas"):
                if model == "platt":
                    fits.add((n, fit_platt(raw, y)))
                else:
                    fits.add((n, fit_logreg_grid(X[:17_000], y[:17_000], X[17_000:], y[17_000:20_000]).coef.tobytes()))
    assert len(fits) == 2  # one per n
