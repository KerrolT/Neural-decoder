"""Decoder implementations.

The NumPy baselines are imported eagerly; the PyTorch models are not, so
that `baselines` stays importable without a deep-learning install.
"""

from .baselines import KalmanDecoder, WienerFilter

__all__ = ["KalmanDecoder", "WienerFilter"]
