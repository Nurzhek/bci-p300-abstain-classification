"""End-to-end orchestration: from raw ``.mat`` files to trained models."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import yaml
from sklearn.decomposition import PCA
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.preprocessing import StandardScaler

from .data import extract_all
from .features import build_dataset, load_group_info


def load_config(path: str | Path) -> dict[str, Any]:
    """Read a YAML config from disk."""
    with open(path) as fh:
        return yaml.safe_load(fh)


@dataclass
class PreparedData:
    """Output of :func:`prepare_data` — ready to feed into model training."""
    X_train: np.ndarray
    X_test: np.ndarray
    y_train: np.ndarray
    y_test: np.ndarray
    scaler: StandardScaler
    pca: PCA
    scale_pos_weight: float


def prepare_data(cfg: dict[str, Any]) -> PreparedData:
    """Full preprocessing: extract → features → scale → PCA → stratified split.

    Returns binarized P300 labels (1 for the configured target class, 0 otherwise)
    and the precomputed positive-class weight for XGBoost.
    """
    data_cfg = cfg["data"]
    feat_cfg = cfg["features"]
    pp_cfg = cfg["preprocess"]
    seed = cfg["seed"]

    extract_all(data_cfg["raw_dir"], data_cfg["extracted_dir"])
    group_map = load_group_info(data_cfg["group_info"])

    extracted = Path(data_cfg["extracted_dir"])
    mat_files = sorted(extracted.glob("*.mat"))
    if not mat_files:
        raise FileNotFoundError(
            f"No .mat files in {extracted}. Run scripts/download_data.py first."
        )

    X, y_raw, _groups = build_dataset(
        mat_files, group_map,
        fs=feat_cfg["fs"], nperseg=feat_cfg["welch_nperseg"],
        band_lo=feat_cfg["band_lo"], band_hi=feat_cfg["band_hi"],
    )

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    pca = PCA(n_components=pp_cfg["pca_variance"], random_state=seed)
    X_pca = pca.fit_transform(X_scaled)

    splitter = StratifiedShuffleSplit(
        n_splits=1, test_size=pp_cfg["test_size"], random_state=seed,
    )
    train_idx, test_idx = next(splitter.split(X_pca, y_raw))
    X_train, X_test = X_pca[train_idx], X_pca[test_idx]
    y_train_raw, y_test_raw = y_raw[train_idx], y_raw[test_idx]

    target = pp_cfg["target_class"]
    y_train = (y_train_raw == target).astype(int)
    y_test = (y_test_raw == target).astype(int)

    n_pos = int(y_train.sum())
    n_neg = int((y_train == 0).sum())
    scale_pos_weight = n_neg / n_pos if n_pos > 0 else 1.0

    return PreparedData(
        X_train=X_train, X_test=X_test,
        y_train=y_train, y_test=y_test,
        scaler=scaler, pca=pca, scale_pos_weight=scale_pos_weight,
    )
