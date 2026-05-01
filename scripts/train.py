"""Train RF + XGBoost classifiers, calibrate them, and save checkpoints.

Usage:
    python scripts/train.py [--config configs/default.yaml]
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import joblib
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from bci.evaluate import evaluate_model
from bci.models import make_random_forest, make_xgboost
from bci.pipeline import load_config, prepare_data
from bci.seed import set_seed


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/default.yaml")
    args = parser.parse_args()

    cfg = load_config(args.config)
    seed = cfg["seed"]
    set_seed(seed)

    log_dir = Path(cfg["paths"]["logs"])
    log_dir.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        handlers=[
            logging.FileHandler(log_dir / "train.log", mode="w"),
            logging.StreamHandler(),
        ],
    )
    log = logging.getLogger("train")

    log.info("Preparing data...")
    data = prepare_data(cfg)
    log.info("X_train=%s  X_test=%s  scale_pos_weight=%.2f",
             data.X_train.shape, data.X_test.shape, data.scale_pos_weight)

    rf = make_random_forest(cfg["models"]["random_forest"], seed=seed)
    xgb = make_xgboost(cfg["models"]["xgboost"],
                       scale_pos_weight=data.scale_pos_weight, seed=seed)

    log.info("Training Random Forest...")
    res_rf = evaluate_model(
        "Random Forest", rf, data.X_train, data.y_train, data.X_test, data.y_test,
        cal_size=cfg["preprocess"]["calibration_size"], seed=seed,
    )
    log.info("Training XGBoost...")
    res_xgb = evaluate_model(
        "XGBoost", xgb, data.X_train, data.y_train, data.X_test, data.y_test,
        cal_size=cfg["preprocess"]["calibration_size"], seed=seed,
    )

    ckpt_dir = Path(cfg["paths"]["checkpoints"])
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    pca = data.pca
    for attr in ("components_", "mean_", "explained_variance_",
                 "explained_variance_ratio_", "singular_values_"):
        if hasattr(pca, attr):
            setattr(pca, attr, getattr(pca, attr).astype(np.float32))

    bundle = {
        "config": cfg,
        "scaler": data.scaler,
        "pca": pca,
        "scale_pos_weight": data.scale_pos_weight,
        "rf": {"model": res_rf["model"], "platt": res_rf["platt"]},
        "xgb": {"model": res_xgb["model"], "platt": res_xgb["platt"]},
        "test_set": {
            "X_test": data.X_test.astype(np.float32),
            "y_test": data.y_test.astype(np.int8),
        },
    }
    out_path = ckpt_dir / "models.joblib"
    joblib.dump(bundle, out_path, compress=("xz", 6))
    log.info("Saved checkpoint → %s (%.1f MB)", out_path,
             out_path.stat().st_size / (1024 * 1024))

    metrics_dir = Path(cfg["paths"]["metrics"])
    metrics_dir.mkdir(parents=True, exist_ok=True)
    train_metrics = {
        name: {k: float(res[k]) for k in
               ("acc_raw", "acc_cal", "bs_raw", "bs_cal", "ece_raw", "ece_cal")}
        for name, res in [("Random Forest", res_rf), ("XGBoost", res_xgb)]
    }
    with open(metrics_dir / "train_metrics.json", "w") as fh:
        json.dump(train_metrics, fh, indent=2)
    log.info("Wrote train metrics → %s", metrics_dir / "train_metrics.json")


if __name__ == "__main__":
    main()
