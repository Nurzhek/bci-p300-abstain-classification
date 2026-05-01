"""Dataset download, extraction, and trial loading.

The dataset is the Tsinghua SSVEP benchmark (35 subjects). Each ``S{N}.mat``
contains a 4-D array indexed as ``(channels, samples, target, block)``.
"""
from __future__ import annotations

import os
from collections.abc import Iterable
from pathlib import Path
from urllib.request import urlopen

import numpy as np
import pandas as pd
import py7zr
import scipy.io


def archive_url(base_url: str, subject: int) -> str:
    """Return the full URL for one subject's 7z archive."""
    return f"{base_url.rstrip('/')}/S{subject}.mat.7z"


def download_archive(url: str, dest: Path, chunk_size: int = 1 << 20) -> None:
    """Stream a single archive to ``dest`` (skips if already present)."""
    if dest.exists() and dest.stat().st_size > 0:
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    with urlopen(url) as resp, open(tmp, "wb") as fh:
        while True:
            chunk = resp.read(chunk_size)
            if not chunk:
                break
            fh.write(chunk)
    tmp.rename(dest)


def download_all(base_url: str, raw_dir: Path, subjects: Iterable[int]) -> list[Path]:
    """Download every ``S{N}.mat.7z`` from ``base_url`` into ``raw_dir``."""
    raw_dir = Path(raw_dir)
    raw_dir.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []
    for n in subjects:
        dest = raw_dir / f"S{n}.mat.7z"
        download_archive(archive_url(base_url, n), dest)
        paths.append(dest)
    return paths


def extract_all(raw_dir: Path, extracted_dir: Path) -> list[Path]:
    """Extract every ``.7z`` in ``raw_dir`` into ``extracted_dir`` (idempotent)."""
    raw_dir = Path(raw_dir)
    extracted_dir = Path(extracted_dir)
    extracted_dir.mkdir(parents=True, exist_ok=True)

    existing = {p.name for p in extracted_dir.glob("*.mat")}
    archives = sorted(raw_dir.glob("*.7z"))
    for arc in archives:
        target_name = arc.name.replace(".7z", "")
        if target_name in existing:
            continue
        with py7zr.SevenZipFile(arc, mode="r") as z:
            z.extractall(path=extracted_dir)
    return sorted(extracted_dir.glob("*.mat"))


def load_group_map(group_info: str | Path) -> dict[str, str]:
    """Parse ``datasetinfo.txt`` into a ``{subject_id: group}`` mapping.

    Includes both ``"S1"`` and zero-padded ``"S01"`` keys to accept either form.
    """
    df = pd.read_csv(group_info)
    raw = dict(zip(df["Subject"], df["Group"]))
    padded = {f"S{int(s.replace('S', '')):02d}": g for s, g in raw.items()}
    return {**raw, **padded}


def load_trials(mat_path: Path) -> np.ndarray | None:
    """Load the EEG array from a ``.mat`` file (returns ``None`` on failure)."""
    try:
        mat = scipy.io.loadmat(os.fspath(mat_path))
    except Exception:
        return None
    for key, val in mat.items():
        if not key.startswith("__"):
            return val
    return None
