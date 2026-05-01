"""Download the Tsinghua SSVEP benchmark archives (S1–S35).

Usage:
    python scripts/download_data.py [--config configs/default.yaml]
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from bci.data import archive_url, download_archive, extract_all
from bci.pipeline import load_config


def _human(n: int) -> str:
    for unit in ("B", "KB", "MB", "GB"):
        if n < 1024:
            return f"{n:.1f}{unit}"
        n /= 1024
    return f"{n:.1f}TB"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--skip-extract", action="store_true",
                        help="Download only; do not unpack .7z archives.")
    args = parser.parse_args()

    cfg = load_config(args.config)
    raw_dir = Path(cfg["data"]["raw_dir"])
    raw_dir.mkdir(parents=True, exist_ok=True)
    base_url = cfg["data"]["base_url"]
    n_subjects = cfg["data"]["subjects"]

    print(f"Downloading {n_subjects} subjects from {base_url} → {raw_dir}/")
    for n in range(1, n_subjects + 1):
        dest = raw_dir / f"S{n}.mat.7z"
        if dest.exists() and dest.stat().st_size > 0:
            print(f"  [{n:2d}/{n_subjects}] S{n}.mat.7z — already present "
                  f"({_human(dest.stat().st_size)})")
            continue
        url = archive_url(base_url, n)
        t0 = time.time()
        print(f"  [{n:2d}/{n_subjects}] {url}", flush=True)
        download_archive(url, dest)
        size = dest.stat().st_size
        print(f"           → {_human(size)} in {time.time() - t0:.1f}s")

    if args.skip_extract:
        return

    print(f"\nExtracting archives → {cfg['data']['extracted_dir']}/")
    extracted = extract_all(raw_dir, Path(cfg["data"]["extracted_dir"]))
    print(f"  {len(extracted)} .mat files available.")


if __name__ == "__main__":
    main()
