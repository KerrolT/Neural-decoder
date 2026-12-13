"""Evaluation metrics for kinematic decoding.

The field reports R-squared and Pearson correlation per output dimension.
Both are kept here because they fail in different ways: R-squared punishes a
decoder whose output is correctly shaped but wrongly scaled, while
correlation ignores scale entirely. A large gap between them means the
decoder has the right dynamics but the wrong gain.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

__all__ = ["DecodeScores", "r2_score", "correlation", "evaluate"]


def r2_score(y_true: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
    """Coefficient of determination per output dimension.

    Uses the variance of ``y_true`` as the reference, so 0.0 means "no
    better than predicting the mean" and negative values are possible.
    """
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)

    ss_res = np.sum((y_true - y_pred) ** 2, axis=0)
    ss_tot = np.sum((y_true - y_true.mean(axis=0)) ** 2, axis=0)
    return 1.0 - ss_res / np.maximum(ss_tot, 1e-12)


def correlation(y_true: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
    """Pearson correlation per output dimension."""
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)

    a = y_true - y_true.mean(axis=0)
    b = y_pred - y_pred.mean(axis=0)
    denom = np.sqrt(np.sum(a**2, axis=0) * np.sum(b**2, axis=0))
    return np.sum(a * b, axis=0) / np.maximum(denom, 1e-12)


@dataclass
class DecodeScores:
    """Per-dimension and aggregate scores for one decoder."""

    r2: np.ndarray
    corr: np.ndarray
    rmse: np.ndarray
    labels: tuple[str, ...] = ("vx", "vy")

    @property
    def r2_mean(self) -> float:
        return float(self.r2.mean())

    @property
    def corr_mean(self) -> float:
        return float(self.corr.mean())

    def __str__(self) -> str:
        parts = [
            f"{name}: R2={r:.3f} r={c:.3f} rmse={e:.2f}"
            for name, r, c, e in zip(self.labels, self.r2, self.corr, self.rmse)
        ]
        return f"mean R2={self.r2_mean:.3f} | " + " | ".join(parts)

    def as_dict(self) -> dict:
        return {
            "r2_mean": self.r2_mean,
            "corr_mean": self.corr_mean,
            **{f"r2_{n}": float(v) for n, v in zip(self.labels, self.r2)},
            **{f"corr_{n}": float(v) for n, v in zip(self.labels, self.corr)},
            **{f"rmse_{n}": float(v) for n, v in zip(self.labels, self.rmse)},
        }


def evaluate(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    labels: tuple[str, ...] = ("vx", "vy"),
) -> DecodeScores:
    """Score predictions against ground truth."""
    if y_true.shape != y_pred.shape:
        raise ValueError(f"shape mismatch: {y_true.shape} vs {y_pred.shape}")

    rmse = np.sqrt(np.mean((y_true - y_pred) ** 2, axis=0))
    return DecodeScores(
        r2=r2_score(y_true, y_pred),
        corr=correlation(y_true, y_pred),
        rmse=rmse,
        labels=labels[: y_true.shape[-1]],
    )
