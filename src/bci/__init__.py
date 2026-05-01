"""SSVEP/P300 BCI classification with calibrated uncertainty and abstention."""
from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("bci")
except PackageNotFoundError:
    __version__ = "1.0.0"
