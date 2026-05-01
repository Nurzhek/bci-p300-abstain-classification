"""Model factories for Random Forest and XGBoost classifiers."""
from __future__ import annotations

from typing import Any

from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier


def make_random_forest(cfg: dict[str, Any], seed: int) -> RandomForestClassifier:
    """Construct an RF classifier with the given hyperparameters."""
    return RandomForestClassifier(
        n_estimators=cfg["n_estimators"],
        max_depth=cfg["max_depth"],
        min_samples_split=cfg["min_samples_split"],
        class_weight=cfg["class_weight"],
        random_state=seed,
        n_jobs=-1,
    )


def make_xgboost(cfg: dict[str, Any], scale_pos_weight: float, seed: int) -> XGBClassifier:
    """Construct an XGBoost classifier with the given hyperparameters."""
    return XGBClassifier(
        n_estimators=cfg["n_estimators"],
        max_depth=cfg["max_depth"],
        learning_rate=cfg["learning_rate"],
        scale_pos_weight=scale_pos_weight,
        eval_metric="logloss",
        random_state=seed,
        n_jobs=-1,
    )
