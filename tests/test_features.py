"""Sanity checks for the feature extractor."""
from __future__ import annotations

import numpy as np
import pytest

from bci.features import trial_features


@pytest.fixture
def synthetic_trial() -> np.ndarray:
    """64-channel × 1500-sample sine wave at 10 Hz, distinct amplitude per channel."""
    rng = np.random.default_rng(0)
    fs = 250
    t = np.arange(1500) / fs
    amps = np.linspace(1.0, 5.0, 64)[:, None]
    base = amps * np.sin(2 * np.pi * 10 * t)[None, :]
    noise = rng.normal(0, 0.05, base.shape)
    return base + noise


def test_trial_features_shape(synthetic_trial: np.ndarray) -> None:
    """Returns a 1-D vector of size 3*C plus the PSD bins inside the band."""
    feats = trial_features(synthetic_trial, fs=250, nperseg=1500,
                           band_lo=7.0, band_hi=30.0)
    assert feats.ndim == 1
    assert feats.shape[0] > 3 * 64


def test_trial_features_is_finite(synthetic_trial: np.ndarray) -> None:
    """No NaNs or infinities should leak through."""
    feats = trial_features(synthetic_trial, fs=250, nperseg=1500,
                           band_lo=7.0, band_hi=30.0)
    assert np.isfinite(feats).all()


def test_trial_features_psd_peak(synthetic_trial: np.ndarray) -> None:
    """A 10 Hz sine concentrates power in the 7–30 Hz band."""
    in_band = trial_features(synthetic_trial, fs=250, nperseg=1500,
                             band_lo=7.0, band_hi=30.0)
    out_band = trial_features(synthetic_trial, fs=250, nperseg=1500,
                              band_lo=40.0, band_hi=60.0)
    assert in_band.sum() > out_band.sum()
