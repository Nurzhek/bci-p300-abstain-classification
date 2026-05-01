"""Deterministic seeding across stdlib, NumPy, and downstream libraries."""
from __future__ import annotations

import os
import random

import numpy as np


def set_seed(seed: int = 42) -> None:
    """Seed Python, NumPy, and PYTHONHASHSEED for reproducible runs.

    sklearn and xgboost models are seeded via their own ``random_state``
    arguments — pass the same seed when constructing them.
    """
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
