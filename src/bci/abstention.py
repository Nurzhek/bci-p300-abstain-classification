"""Confidence-thresholded abstention for binary classification."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix


def abstention_evaluation(
    y_true: np.ndarray,
    y_proba: np.ndarray,
    thresholds: np.ndarray | None = None,
) -> pd.DataFrame:
    """Sweep abstention thresholds and report coverage / accuracy / FPR per τ.

    A sample is *classified* iff ``y_proba >= τ`` (predicted target) or
    ``y_proba <= 1 - τ`` (predicted non-target). Otherwise the model abstains.
    """
    if thresholds is None:
        thresholds = np.arange(0.50, 0.991, 0.01)

    y_pred_base = (y_proba >= 0.5).astype(int)
    records: list[dict[str, float | int]] = []

    for tau in thresholds:
        classified = (y_proba >= tau) | (y_proba <= (1.0 - tau))
        n_classified = int(classified.sum())
        coverage = n_classified / len(y_true)

        if n_classified == 0:
            records.append({
                "threshold": float(tau), "coverage": 0.0,
                "accuracy": np.nan, "fpr": np.nan, "n_classified": 0,
            })
            continue

        y_c = y_true[classified]
        p_c = y_pred_base[classified]
        acc = accuracy_score(y_c, p_c)
        cm = confusion_matrix(y_c, p_c, labels=[0, 1])
        if cm.shape == (2, 2):
            tn, fp, _, _ = cm.ravel()
            fpr_val = fp / (fp + tn) if (fp + tn) > 0 else np.nan
        else:
            fpr_val = np.nan

        records.append({
            "threshold": float(tau), "coverage": coverage,
            "accuracy": acc, "fpr": fpr_val, "n_classified": n_classified,
        })

    return pd.DataFrame(records)
