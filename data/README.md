# Dataset

This project uses the **Tsinghua SSVEP Benchmark** (Wang et al., 2017): 35 subjects performing a 40-class SSVEP task, recorded at 250 Hz across 64 EEG channels.

## Source

Each subject's archive is hosted at:
```
https://bci.med.tsinghua.edu.cn/upload/yijun/S{N}.mat.7z
```
for `N = 1 .. 35`.

## Automated download

From the project root:
```bash
make data
# or:
python scripts/download_data.py
```

The downloader is idempotent — already-downloaded archives are skipped, and `.mat` files are extracted into `data/extracted/`.

Total size: ~3.6 GB compressed, ~3.7 GB extracted.

## Why this directory is empty in git

The raw archives and extracted matrices are excluded by `.gitignore`. The dataset is *referenced* (by URL and downloader script), not committed.

## Citation

> Wang, Y., Chen, X., Gao, X., & Gao, S. (2017). A Benchmark Dataset for SSVEP-Based Brain–Computer Interfaces. *IEEE Transactions on Neural Systems and Rehabilitation Engineering*, 25(10), 1746–1752.
