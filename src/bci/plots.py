"""Plotting helpers — every function returns a Matplotlib ``Figure``."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    auc,
    confusion_matrix,
    roc_curve,
)


def _save(fig: plt.Figure, out: Path | None) -> plt.Figure:
    if out is not None:
        out = Path(out)
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=130, bbox_inches="tight")
    return fig


def reliability_plot(
    results: list[dict[str, Any]], y_test: np.ndarray, out: Path | None = None
) -> plt.Figure:
    """Reliability (calibration) curves for raw vs Platt-calibrated outputs."""
    fig, axes = plt.subplots(1, len(results), figsize=(7 * len(results), 5))
    if len(results) == 1:
        axes = [axes]
    fig.suptitle("Reliability Diagrams (Calibration Curves)", fontsize=14, fontweight="bold")
    for ax, res in zip(axes, results):
        frac_r, mean_r = calibration_curve(y_test, res["y_proba_raw"], n_bins=10)
        frac_c, mean_c = calibration_curve(y_test, res["y_proba_cal"], n_bins=10)
        ax.plot([0, 1], [0, 1], "k--", lw=1.5, label="Perfect calibration")
        ax.plot(mean_r, frac_r, "s-", color="tomato",
                label=f'Uncalibrated (ECE={res["ece_raw"]:.3f})')
        ax.plot(mean_c, frac_c, "o-", color="steelblue",
                label=f'Calibrated   (ECE={res["ece_cal"]:.3f})')
        ax.set_title(res["name"])
        ax.set_xlabel("Mean predicted probability")
        ax.set_ylabel("Fraction of positives")
        ax.set_xlim([0, 1]); ax.set_ylim([0, 1])
        ax.legend(fontsize=9); ax.grid(True, alpha=0.3)
    plt.tight_layout()
    return _save(fig, out)


def confusion_matrix_plot(
    results: list[dict[str, Any]], y_test: np.ndarray, out: Path | None = None
) -> plt.Figure:
    """2×2 grid: raw vs calibrated confusion matrices for each model."""
    fig, axes = plt.subplots(len(results), 2, figsize=(12, 5 * len(results)))
    fig.suptitle("Confusion Matrices (P300 Target vs Non-Target)", fontsize=14, fontweight="bold")
    class_names = ["Non-target (0)", "Target (1)"]
    for row, res in enumerate(results):
        for col, (preds, label) in enumerate([
            (res["y_pred_raw"], "Uncalibrated"),
            (res["y_pred_cal"], "Calibrated (Platt)"),
        ]):
            ax = axes[row][col] if len(results) > 1 else axes[col]
            cm = confusion_matrix(y_test, preds)
            ConfusionMatrixDisplay(cm, display_labels=class_names).plot(
                ax=ax, cmap="Blues", colorbar=False
            )
            ax.set_title(f'{res["name"]} — {label}\nAcc={accuracy_score(y_test, preds):.4f}')
            ax.tick_params(axis="x", labelrotation=15)
    plt.tight_layout()
    return _save(fig, out)


def roc_plot(
    results: list[dict[str, Any]], y_test: np.ndarray, out: Path | None = None
) -> plt.Figure:
    """ROC curves comparing raw vs calibrated probabilities for each model."""
    fig, axes = plt.subplots(1, len(results), figsize=(6.5 * len(results), 5))
    if len(results) == 1:
        axes = [axes]
    fig.suptitle("ROC Curves (Calibrated vs Uncalibrated)", fontsize=14, fontweight="bold")
    for ax, res in zip(axes, results):
        fpr_r, tpr_r, _ = roc_curve(y_test, res["y_proba_raw"])
        fpr_c, tpr_c, _ = roc_curve(y_test, res["y_proba_cal"])
        ax.plot([0, 1], [0, 1], "k--", lw=1)
        ax.plot(fpr_r, tpr_r, color="tomato",
                label=f"Uncalibrated (AUC={auc(fpr_r, tpr_r):.3f})", lw=2)
        ax.plot(fpr_c, tpr_c, color="steelblue",
                label=f"Calibrated   (AUC={auc(fpr_c, tpr_c):.3f})", lw=2)
        ax.fill_between(fpr_c, tpr_c, alpha=0.07, color="steelblue")
        ax.set_title(res["name"])
        ax.set_xlabel("False Positive Rate")
        ax.set_ylabel("True Positive Rate")
        ax.set_xlim([0, 1]); ax.set_ylim([0, 1.02])
        ax.legend(fontsize=9); ax.grid(True, alpha=0.3)
    plt.tight_layout()
    return _save(fig, out)


def abstention_plot(
    abs_dfs: dict[str, pd.DataFrame],
    results: list[dict[str, Any]],
    out: Path | None = None,
) -> plt.Figure:
    """Three-panel accuracy/FPR/threshold trade-off across abstention thresholds."""
    fig, axes = plt.subplots(1, 3, figsize=(17, 5))
    fig.suptitle(
        "Abstention: Accuracy–Coverage Trade-off (Calibrated Models)",
        fontsize=13, fontweight="bold",
    )
    colors = ["steelblue", "darkorange", "seagreen", "purple"]
    markers = ["o", "s", "D", "v"]

    for (name, df), color, marker, res in zip(abs_dfs.items(), colors, markers, results):
        axes[0].plot(df["coverage"], df["accuracy"], f"{marker}-", color=color, label=name, ms=4)
        axes[0].axhline(res["acc_cal"], color=color, ls="--", lw=1, alpha=0.6,
                        label=f"{name} (no abstain)")
        axes[1].plot(df["coverage"], df["fpr"], f"{marker}-", color=color, label=name, ms=4)
        axes[2].plot(df["threshold"], df["accuracy"], f"{marker}-", color=color, label=name, ms=4)

    axes[0].set(xlabel="Coverage (fraction classified)",
                ylabel="Accuracy on classified samples", title="Accuracy vs Coverage")
    axes[1].set(xlabel="Coverage (fraction classified)",
                ylabel="False Positive Rate",
                title="FPR vs Coverage\n(lower = safer for assistive BCI)")
    axes[2].set(xlabel="Confidence threshold (τ)",
                ylabel="Accuracy on classified samples", title="Accuracy vs Threshold")
    for tau in [0.70, 0.80, 0.90]:
        axes[2].axvline(tau, color="gray", ls=":", lw=1, alpha=0.6)
    for ax in axes:
        ax.legend(fontsize=9); ax.grid(True, alpha=0.3)
    plt.tight_layout()
    return _save(fig, out)


def probability_distribution_plot(
    results: list[dict[str, Any]], y_test: np.ndarray, out: Path | None = None
) -> plt.Figure:
    """Per-class histograms of calibrated probabilities with abstention bands."""
    fig, axes = plt.subplots(1, len(results), figsize=(7 * len(results), 5))
    if len(results) == 1:
        axes = [axes]
    fig.suptitle(
        "Calibrated Probability Distributions: Target vs Non-Target",
        fontsize=13, fontweight="bold",
    )
    bins = np.linspace(0, 1, 41)
    for ax, res in zip(axes, results):
        p_target = res["y_proba_cal"][y_test == 1]
        p_nontarget = res["y_proba_cal"][y_test == 0]
        ax.hist(p_nontarget, bins=bins, alpha=0.65, color="tomato",
                label=f"Non-target (n={len(p_nontarget)})", density=True)
        ax.hist(p_target, bins=bins, alpha=0.65, color="steelblue",
                label=f"Target      (n={len(p_target)})", density=True)
        for tau in [0.70, 0.80]:
            ls = "--" if tau == 0.70 else ":"
            ax.axvline(tau, color="green", ls=ls, lw=1.5, alpha=0.9)
            ax.axvline(1 - tau, color="green", ls=ls, lw=1.5, alpha=0.9)
        ax.axvspan(0.30, 0.70, alpha=0.08, color="gray",
                   label="Abstention zone (τ=0.70)")
        ax.set_title(res["name"])
        ax.set_xlabel("P(Target | X) — Calibrated Probability")
        ax.set_ylabel("Density")
        ax.legend(fontsize=9); ax.grid(True, alpha=0.3)
    plt.tight_layout()
    return _save(fig, out)
