"""Load saved checkpoints and emit metrics + plots into ``results/``.

Usage:
    python scripts/evaluate.py [--config configs/default.yaml]
"""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from sklearn.metrics import accuracy_score, brier_score_loss

from bci.abstention import abstention_evaluation
from bci.calibration import apply_calibration, compute_ece
from bci.evaluate import summary_rows
from bci.pipeline import load_config
from bci.plots import (
    abstention_plot,
    confusion_matrix_plot,
    probability_distribution_plot,
    reliability_plot,
    roc_plot,
)
from bci.seed import set_seed


def _build_results(bundle: dict) -> tuple[list[dict], np.ndarray]:
    X_test = bundle["test_set"]["X_test"]
    y_test = bundle["test_set"]["y_test"]
    out: list[dict] = []
    for name, key in [("Random Forest", "rf"), ("XGBoost", "xgb")]:
        model = bundle[key]["model"]
        platt = bundle[key]["platt"]
        proba_raw = model.predict_proba(X_test)[:, 1]
        pred_raw = model.predict(X_test)
        proba_cal = apply_calibration(model, platt, X_test)
        pred_cal = (proba_cal >= 0.5).astype(int)
        out.append({
            "name": name, "model": model, "platt": platt,
            "y_proba_raw": proba_raw, "y_proba_cal": proba_cal,
            "y_pred_raw": pred_raw, "y_pred_cal": pred_cal,
            "acc_raw": accuracy_score(y_test, pred_raw),
            "acc_cal": accuracy_score(y_test, pred_cal),
            "bs_raw": brier_score_loss(y_test, proba_raw),
            "bs_cal": brier_score_loss(y_test, proba_cal),
            "ece_raw": compute_ece(y_test, proba_raw),
            "ece_cal": compute_ece(y_test, proba_cal),
        })
    return out, y_test


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/default.yaml")
    args = parser.parse_args()

    cfg = load_config(args.config)
    set_seed(cfg["seed"])

    log_dir = Path(cfg["paths"]["logs"])
    log_dir.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        handlers=[
            logging.FileHandler(log_dir / "evaluate.log", mode="w"),
            logging.StreamHandler(),
        ],
    )
    log = logging.getLogger("evaluate")

    ckpt_path = Path(cfg["paths"]["checkpoints"]) / "models.joblib"
    log.info("Loading checkpoint %s", ckpt_path)
    bundle = joblib.load(ckpt_path)

    results, y_test = _build_results(bundle)

    metrics_dir = Path(cfg["paths"]["metrics"])
    metrics_dir.mkdir(parents=True, exist_ok=True)
    summary = pd.DataFrame(summary_rows(results, y_test))
    summary_path = metrics_dir / "summary.csv"
    summary.to_csv(summary_path, index=False)
    log.info("Wrote %s", summary_path)
    print("\n" + summary.round(4).to_string(index=False))

    sweep = np.arange(
        cfg["abstention"]["sweep_start"],
        cfg["abstention"]["sweep_stop"],
        cfg["abstention"]["sweep_step"],
    )
    abs_dfs: dict[str, pd.DataFrame] = {}
    for res in results:
        df = abstention_evaluation(y_test, res["y_proba_cal"], sweep)
        df.to_csv(metrics_dir / f"abstention_{res['name'].replace(' ', '_').lower()}.csv",
                  index=False)
        abs_dfs[res["name"]] = df
    log.info("Wrote abstention sweeps to %s", metrics_dir)

    plots_dir = Path(cfg["paths"]["plots"])
    plots_dir.mkdir(parents=True, exist_ok=True)
    reliability_plot(results, y_test, plots_dir / "reliability.png")
    confusion_matrix_plot(results, y_test, plots_dir / "confusion.png")
    roc_plot(results, y_test, plots_dir / "roc.png")
    abstention_plot(abs_dfs, results, plots_dir / "abstention.png")
    probability_distribution_plot(results, y_test, plots_dir / "probability_dist.png")
    log.info("Wrote plots → %s", plots_dir)


if __name__ == "__main__":
    main()
