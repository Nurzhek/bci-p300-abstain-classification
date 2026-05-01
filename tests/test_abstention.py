"""Tests for the abstention threshold sweep."""
from __future__ import annotations

import numpy as np

from bci.abstention import abstention_evaluation


def test_threshold_05_classifies_everyone() -> None:
    """At τ=0.5 every sample is classified (coverage=1)."""
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, size=400)
    proba = rng.random(size=400)
    df = abstention_evaluation(y, proba, thresholds=np.array([0.5]))
    assert df.iloc[0]["coverage"] == 1.0
    assert df.iloc[0]["n_classified"] == 400


def test_higher_threshold_reduces_coverage() -> None:
    """Coverage is non-increasing as τ rises."""
    rng = np.random.default_rng(1)
    proba = rng.random(size=500)
    y = (proba > 0.5).astype(int)
    df = abstention_evaluation(y, proba, thresholds=np.linspace(0.5, 0.95, 10))
    coverage = df["coverage"].to_numpy()
    assert np.all(np.diff(coverage) <= 1e-9)


def test_perfect_classifier_yields_unit_accuracy() -> None:
    """If proba matches y, accuracy on classified samples is 1.0 at every τ."""
    y = np.array([0, 0, 1, 1, 0, 1, 1, 0])
    proba = y.astype(float)
    df = abstention_evaluation(y, proba, thresholds=np.array([0.6, 0.8, 0.95]))
    assert (df["accuracy"].dropna() == 1.0).all()
