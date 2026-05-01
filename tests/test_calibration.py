"""Tests for ECE and Platt scaling."""
from __future__ import annotations

import numpy as np
from sklearn.linear_model import LogisticRegression

from bci.calibration import apply_calibration, compute_ece, platt_scale


def test_ece_perfectly_calibrated() -> None:
    """A predictor that always says 1.0 on positives and 0.0 on negatives has ECE=0."""
    y = np.array([0, 1, 0, 1, 0, 1])
    p = y.astype(float)
    assert compute_ece(y, p) == 0.0


def test_ece_bounded_in_unit_interval() -> None:
    """ECE is always in [0, 1] regardless of input distribution."""
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, size=200)
    p = rng.random(size=200)
    val = compute_ece(y, p)
    assert 0.0 <= val <= 1.0


def test_platt_returns_logistic_regression() -> None:
    """Platt-scaling fits a 1-feature logistic regression on raw scores."""
    rng = np.random.default_rng(1)
    X = rng.normal(size=(200, 4))
    y = (X[:, 0] > 0).astype(int)

    class _Stub:
        def predict_proba(self, X: np.ndarray) -> np.ndarray:
            p1 = 1.0 / (1.0 + np.exp(-X[:, 0]))
            return np.column_stack([1 - p1, p1])

    base = _Stub()
    platt = platt_scale(base, X, y)
    assert isinstance(platt, LogisticRegression)
    assert platt.coef_.shape == (1, 1)


def test_platt_monotonicity() -> None:
    """Platt scaling preserves the ranking of the raw scores."""
    rng = np.random.default_rng(2)
    raw = np.linspace(0.05, 0.95, 50).reshape(-1, 1)
    y = (raw.ravel() > 0.5).astype(int)

    class _Stub:
        def __init__(self, p: np.ndarray) -> None:
            self.p = p

        def predict_proba(self, X: np.ndarray) -> np.ndarray:
            return np.column_stack([1 - self.p, self.p])

    X_eval = rng.normal(size=(20, 4))
    eval_raw = np.linspace(0.05, 0.95, 20)
    base = _Stub(eval_raw)
    cal_base = _Stub(raw.ravel())
    platt = platt_scale(cal_base, raw, y)
    cal = apply_calibration(base, platt, X_eval)
    assert np.all(np.diff(cal) >= 0)
