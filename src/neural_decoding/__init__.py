"""Decoding intended movement from motor cortical population activity."""

__version__ = "0.1.0"

from . import metrics
from .data import prepare, synthetic

__all__ = ["metrics", "prepare", "synthetic", "__version__"]
