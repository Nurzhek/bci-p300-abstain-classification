# SSVEP/P300 BCI Classification with Calibrated Uncertainty & Abstention

Reproducible pipeline for the **Tsinghua SSVEP benchmark** (35 subjects, 64-channel EEG @ 250 Hz). Trains Random Forest and XGBoost classifiers on a binarized P300 task, calibrates them with Platt scaling, and evaluates a confidence-thresholded abstention rule for safety-critical assistive BCI scenarios.

## Quick start

```bash
./setup.sh        # one-time: virtualenv + deps + libomp (macOS)
make data         # download + extract S1..S35 (~3.6 GB)
make train        # fit + Platt-calibrate RF and XGBoost; saves checkpoint
make eval         # writes metrics CSV + plots into results/
make test         # run unit test suite
```

End-to-end from a clean clone: `./setup.sh && make all`.

## Project layout

```
bci_project/
├── README.md                 — this file
├── Makefile                  — one-command targets (data / train / eval / test)
├── setup.sh / setup.bat      — bootstrap virtualenv + dependencies
├── requirements.txt          — pinned Python dependencies
├── pyproject.toml            — ruff + pytest config, package metadata
├── configs/
│   └── default.yaml          — seeds, feature/PCA/model hyperparameters
├── src/bci/                  — reusable modules (importable as `bci`)
│   ├── data.py               — download, extract, load .mat
│   ├── features.py           — Welch PSD + per-channel stats
│   ├── pipeline.py           — config + end-to-end preprocessing
│   ├── models.py             — RF + XGBoost factories
│   ├── calibration.py        — Platt scaling, ECE
│   ├── evaluate.py           — train+calibrate+score one model
│   ├── abstention.py         — confidence-threshold sweep
│   ├── plots.py              — reliability, ROC, CM, distributions
│   └── seed.py               — global seed helper
├── scripts/
│   ├── download_data.py      — fetch S1..S35 archives
│   ├── train.py              — fit + save checkpoint
│   └── evaluate.py           — load checkpoint → metrics + plots
├── notebooks/
│   └── bci_p300_pipeline.ipynb  — thin demo importing from src/bci/
├── tests/                    — pytest suite for features, calibration, abstention
├── results/
│   ├── checkpoints/models.joblib — fitted RF + XGB + Platt scalers + scaler/PCA + test set
│   ├── metrics/                 — summary.csv, abstention_*.csv, train_metrics.json
│   ├── plots/                   — reliability, ROC, confusion, abstention, dist
│   └── logs/                    — train.log, evaluate.log (gitignored)
└── data/
    ├── README.md             — dataset source + automated downloader
    └── (raw + extracted .mat files — gitignored)
```

## Reproducibility

- All randomness is seeded via `cfg.seed` (default 42), threaded through `set_seed()` and every estimator's `random_state`.
- Pinned dependencies in [`requirements.txt`](requirements.txt).
- `make all` runs the full pipeline from a clean clone (modulo the ~3.6 GB download).

## Dataset

Tsinghua SSVEP Benchmark (Wang et al., 2017). Each archive lives at:

```
https://bci.med.tsinghua.edu.cn/upload/yijun/S{N}.mat.7z   for N = 1 .. 35
```

The dataset is *referenced*, not committed. `make data` downloads and extracts it. See [data/README.md](data/README.md) for source, citation, and licensing.

## Pipeline

1. **Feature extraction** ([src/bci/features.py](src/bci/features.py)) — per-trial mean / variance / peak-to-peak per channel + Welch PSD restricted to 7–30 Hz.
2. **Preprocessing** ([src/bci/pipeline.py](src/bci/pipeline.py)) — StandardScaler → PCA(0.95) → stratified 80/20 train/test split.
3. **Binarization** — class 0 → P300 target (1); classes 1–39 → non-target (0).
4. **Training** ([src/bci/evaluate.py](src/bci/evaluate.py)) — RF (`class_weight='balanced'`) + XGB (`scale_pos_weight`) on 80% of training data; remaining 20% reserved for Platt scaling.
5. **Calibration** ([src/bci/calibration.py](src/bci/calibration.py)) — sigmoid (Platt) layer fit on the held-out calibration partition; ECE + Brier score reported pre/post.
6. **Abstention** ([src/bci/abstention.py](src/bci/abstention.py)) — sample is classified iff `p ≥ τ` or `p ≤ 1-τ`; otherwise abstained. Sweep over τ ∈ [0.5, 0.99].

## Results

Latest summary (commit-pinned in `results/`):

- [results/metrics/summary.csv](results/metrics/summary.csv) — per-model accuracy, precision, recall, F1, Brier, ECE, AUC.
- [results/metrics/abstention_random_forest.csv](results/metrics/abstention_random_forest.csv), [results/metrics/abstention_xgboost.csv](results/metrics/abstention_xgboost.csv) — coverage / accuracy / FPR per τ.
- [results/plots/reliability.png](results/plots/reliability.png), [results/plots/confusion.png](results/plots/confusion.png), [results/plots/roc.png](results/plots/roc.png), [results/plots/abstention.png](results/plots/abstention.png), [results/plots/probability_dist.png](results/plots/probability_dist.png).

Re-run `make eval` to regenerate from the committed checkpoint without retraining.

## Quality

- Type hints + docstrings on every public function in `src/bci/`.
- `ruff` for lint + format (`make lint`, `make format`).
- `pytest` suite in [tests/](tests/) covers feature shape/finiteness, ECE properties, Platt monotonicity, and abstention coverage edge cases (`make test`).
- `.gitignore` excludes the dataset, virtualenv, IDE/OS noise, and run logs.

## Configuration

All hyperparameters live in [configs/default.yaml](configs/default.yaml) — seed, sampling rate, Welch window, PSD band, PCA variance, RF/XGB hyperparameters, abstention thresholds. Override with:

```bash
make train CONFIG=configs/your_variant.yaml
```

## Citation

> Wang, Y., Chen, X., Gao, X., & Gao, S. (2017). A Benchmark Dataset for SSVEP-Based Brain–Computer Interfaces. *IEEE Transactions on Neural Systems and Rehabilitation Engineering*, 25(10), 1746–1752.
