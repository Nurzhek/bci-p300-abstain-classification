"""Platt scaling and Expected Calibration Error (ECE)."""
from __future__ import annotations

from typing import Protocol

import numpy as np
from sklearn.linear_model import LogisticRegression


class _ProbModel(Protocol):
    def predict_proba(self, X: np.ndarray) -> np.ndarray: ...


def compute_ece(y_true: np.ndarray, y_proba: np.ndarray, n_bins: int = 10) -> float:
    """Expected Calibration Error over ``n_bins`` equal-width probability bins."""
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    n = len(y_true)
    ece = 0.0
    for lo, hi in zip(bins[:-1], bins[1:]):
        mask = (y_proba >= lo) & (y_proba < hi)
        if mask.sum() == 0:
            continue
        bin_acc = y_true[mask].mean()
        bin_conf = y_proba[mask].mean()
        ece += (mask.sum() / n) * abs(bin_acc - bin_conf)
    return float(ece)


def platt_scale(
    fitted_model: _ProbModel, X_cal: np.ndarray, y_cal: np.ndarray
) -> LogisticRegression:
    """Fit a 1-D logistic regression on the model's positive-class scores."""
    raw_proba = fitted_model.predict_proba(X_cal)[:, 1].reshape(-1, 1)
    platt = LogisticRegression(C=1.0, solver="lbfgs", max_iter=1000)
    platt.fit(raw_proba, y_cal)
    return platt


def apply_calibration(
    fitted_model: _ProbModel, platt: LogisticRegression, X: np.ndarray
) -> np.ndarray:
    """Return calibrated ``P(target=1 | X)`` from a fitted Platt scaler."""
    raw_proba = fitted_model.predict_proba(X)[:, 1].reshape(-1, 1)
    return platt.predict_proba(raw_proba)[:, 1]
