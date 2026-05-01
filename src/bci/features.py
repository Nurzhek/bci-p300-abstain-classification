"""Feature extraction: per-channel stats + Welch PSD in the SSVEP band."""
from __future__ import annotations

from pathlib import Path

import numpy as np
from scipy.signal import welch

from .data import load_group_map, load_trials


def trial_features(
    signal: np.ndarray,
    fs: int,
    nperseg: int,
    band_lo: float,
    band_hi: float,
) -> np.ndarray:
    """Compute the feature vector for one ``(channels, samples)`` trial.

    Returns mean, variance, peak-to-peak per channel, concatenated with the
    flattened Welch PSD restricted to ``[band_lo, band_hi]`` Hz.
    """
    mean_val = np.mean(signal, axis=1)
    var_val = np.var(signal, axis=1)
    p2p_val = np.ptp(signal, axis=1)

    f_welch, pxx = welch(signal, fs=fs, nperseg=nperseg)
    band_idx = np.where((f_welch >= band_lo) & (f_welch <= band_hi))[0]
    psd_vals = pxx[:, band_idx].flatten()

    return np.concatenate([mean_val, var_val, p2p_val, psd_vals])


def build_dataset(
    mat_files: list[Path],
    group_map: dict[str, str],
    fs: int,
    nperseg: int,
    band_lo: float,
    band_hi: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build ``(X, y, groups)`` from a list of subject ``.mat`` files.

    Skips any subject whose group cannot be resolved or whose array fails to
    load. ``y`` carries the original 0–39 SSVEP target index.
    """
    features: list[np.ndarray] = []
    labels: list[int] = []
    groups: list[str] = []

    for path in mat_files:
        subj_id = path.stem
        group = group_map.get(subj_id) or group_map.get(
            f"S{int(subj_id.replace('S', '')):02d}"
        )
        if not group:
            continue

        core = load_trials(path)
        if core is None:
            continue

        n_targets = core.shape[2]
        n_blocks = core.shape[3]
        for block in range(n_blocks):
            for target in range(n_targets):
                trial = core[:, :, target, block]
                features.append(trial_features(trial, fs, nperseg, band_lo, band_hi))
                labels.append(target)
                groups.append(group)

    return np.asarray(features), np.asarray(labels), np.asarray(groups)


def load_group_info(path: str | Path) -> dict[str, str]:
    """Re-export to keep callers importing only :mod:`bci.features`."""
    return load_group_map(path)
