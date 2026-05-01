"""Train + Platt-calibrate one model and compute classification metrics."""
from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    auc,
    brier_score_loss,
    classification_report,
    f1_score,
    precision_score,
    recall_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedShuffleSplit

from .calibration import apply_calibration, compute_ece, platt_scale


def evaluate_model(
    name: str,
    model: Any,
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_te: np.ndarray,
    y_te: np.ndarray,
    cal_size: float,
    seed: int,
    verbose: bool = True,
) -> dict[str, Any]:
    """Fit ``model`` on a stratified split, calibrate, and score on the test set.

    Reserves ``cal_size`` of the training data as a held-out calibration partition.
    Returns a dict bundling the fitted model, the Platt scaler, raw and
    calibrated probabilities/predictions, and scalar metrics.
    """
    sss = StratifiedShuffleSplit(n_splits=1, test_size=cal_size, random_state=seed)
    fit_idx, cal_idx = next(sss.split(X_tr, y_tr))
    X_fit, y_fit = X_tr[fit_idx], y_tr[fit_idx]
    X_cal, y_cal = X_tr[cal_idx], y_tr[cal_idx]

    model.fit(X_fit, y_fit)

    y_proba_raw = model.predict_proba(X_te)[:, 1]
    y_pred_raw = model.predict(X_te)
    acc_raw = accuracy_score(y_te, y_pred_raw)
    bs_raw = brier_score_loss(y_te, y_proba_raw)
    ece_raw = compute_ece(y_te, y_proba_raw)

    platt = platt_scale(model, X_cal, y_cal)
    y_proba_cal = apply_calibration(model, platt, X_te)
    y_pred_cal = (y_proba_cal >= 0.5).astype(int)
    acc_cal = accuracy_score(y_te, y_pred_cal)
    bs_cal = brier_score_loss(y_te, y_proba_cal)
    ece_cal = compute_ece(y_te, y_proba_cal)

    if verbose:
        print(f"\n{'=' * 60}\n {name}\n{'=' * 60}")
        print(f"\n[Uncalibrated]\n  Accuracy : {acc_raw:.4f}\n"
              f"  Brier    : {bs_raw:.4f}\n  ECE      : {ece_raw:.4f}")
        print(classification_report(y_te, y_pred_raw, target_names=["Non-target", "Target"]))
        print(f"\n[Calibrated — Platt Scaling]\n  Accuracy : {acc_cal:.4f}\n"
              f"  Brier    : {bs_cal:.4f}\n  ECE      : {ece_cal:.4f}")
        print(classification_report(y_te, y_pred_cal, target_names=["Non-target", "Target"]))

    return {
        "name": name,
        "model": model,
        "platt": platt,
        "y_proba_raw": y_proba_raw,
        "y_proba_cal": y_proba_cal,
        "y_pred_raw": y_pred_raw,
        "y_pred_cal": y_pred_cal,
        "acc_raw": acc_raw, "acc_cal": acc_cal,
        "bs_raw": bs_raw, "bs_cal": bs_cal,
        "ece_raw": ece_raw, "ece_cal": ece_cal,
    }


def summary_rows(results: list[dict[str, Any]], y_test: np.ndarray) -> list[dict[str, Any]]:
    """Flatten a list of ``evaluate_model`` outputs into rows for a summary table."""
    rows: list[dict[str, Any]] = []
    for res in results:
        for label, preds, proba in [
            ("Uncalibrated", res["y_pred_raw"], res["y_proba_raw"]),
            ("Calibrated", res["y_pred_cal"], res["y_proba_cal"]),
        ]:
            fpr, tpr, _ = roc_curve(y_test, proba)
            rows.append({
                "Model": res["name"],
                "Calibration": label,
                "Accuracy": accuracy_score(y_test, preds),
                "Precision (Target)": precision_score(y_test, preds, pos_label=1, zero_division=0),
                "Recall (Target)": recall_score(y_test, preds, pos_label=1, zero_division=0),
                "F1 (Target)": f1_score(y_test, preds, pos_label=1, zero_division=0),
                "Brier Score": brier_score_loss(y_test, proba),
                "ECE": compute_ece(y_test, proba),
                "AUC-ROC": auc(fpr, tpr),
            })
    return rows
