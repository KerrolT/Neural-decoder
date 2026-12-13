"""Turning a session into model-ready tensors.

Two decisions here matter more than any model choice:

1. **Split by trial, never by bin.** Neighbouring bins within a trial are
   strongly correlated, so a random split over bins leaks the test set into
   training and inflates R-squared badly. Every split in this project is
   over whole trials.

2. **Fit normalisation on the training set only.** The per-channel mean and
   standard deviation used to z-score spike counts are estimated from
   training trials and then applied unchanged to validation and test.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

__all__ = ["Split", "Normaliser", "split_trials", "make_windows"]


@dataclass
class Split:
    """Trial indices for each partition."""

    train: np.ndarray
    val: np.ndarray
    test: np.ndarray

    def __repr__(self) -> str:
        return (
            f"Split(train={len(self.train)}, val={len(self.val)}, "
            f"test={len(self.test)})"
        )


def split_trials(
    n_trials: int,
    *,
    val_frac: float = 0.15,
    test_frac: float = 0.15,
    seed: int = 0,
) -> Split:
    """Partition trial indices into train / validation / test."""
    if not 0 < val_frac + test_frac < 1:
        raise ValueError("val_frac + test_frac must lie in (0, 1)")

    rng = np.random.default_rng(seed)
    order = rng.permutation(n_trials)

    n_test = int(round(test_frac * n_trials))
    n_val = int(round(val_frac * n_trials))
    if n_test < 1 or n_val < 1:
        raise ValueError(f"n_trials={n_trials} is too small for these fractions")

    return Split(
        test=np.sort(order[:n_test]),
        val=np.sort(order[n_test : n_test + n_val]),
        train=np.sort(order[n_test + n_val :]),
    )


class Normaliser:
    """Per-channel z-scoring, fitted on training data only."""

    def __init__(self) -> None:
        self.mean: np.ndarray | None = None
        self.std: np.ndarray | None = None

    def fit(self, spikes: np.ndarray) -> "Normaliser":
        """Fit on ``(n_trials, n_bins, n_neurons)`` spike counts."""
        flat = spikes.reshape(-1, spikes.shape[-1]).astype(np.float32)
        self.mean = flat.mean(axis=0)
        # Guard against silent channels, which would divide by zero.
        self.std = np.maximum(flat.std(axis=0), 1e-6)
        return self

    def transform(self, spikes: np.ndarray) -> np.ndarray:
        if self.mean is None or self.std is None:
            raise RuntimeError("call fit() before transform()")
        return (spikes.astype(np.float32) - self.mean) / self.std

    def fit_transform(self, spikes: np.ndarray) -> np.ndarray:
        return self.fit(spikes).transform(spikes)


def make_windows(
    spikes: np.ndarray,
    targets: np.ndarray,
    *,
    history_bins: int = 8,
) -> tuple[np.ndarray, np.ndarray]:
    """Build causal history windows for every bin of every trial.

    A decoder predicting hand velocity at bin ``t`` may use spikes from
    bins ``t - history_bins + 1 .. t`` and nothing later. Keeping the
    window strictly causal is what makes the result meaningful for a
    real-time brain-computer interface.

    Early bins are zero-padded at the front rather than dropped, so every
    bin of every trial yields one sample.

    Parameters
    ----------
    spikes:
        ``(n_trials, n_bins, n_neurons)``, normalised.
    targets:
        ``(n_trials, n_bins, n_outputs)``, e.g. velocity.
    history_bins:
        Window length, in bins.

    Returns
    -------
    X:
        ``(n_trials * n_bins, history_bins, n_neurons)``
    y:
        ``(n_trials * n_bins, n_outputs)``
    """
    if history_bins < 1:
        raise ValueError("history_bins must be at least 1")
    if spikes.shape[:2] != targets.shape[:2]:
        raise ValueError(
            f"spikes {spikes.shape[:2]} and targets {targets.shape[:2]} "
            "disagree on trials/bins"
        )

    n_trials, n_bins, n_neurons = spikes.shape

    padded = np.concatenate(
        [np.zeros((n_trials, history_bins - 1, n_neurons), spikes.dtype), spikes],
        axis=1,
    )

    # Sliding window over the time axis, then reshape to a flat sample list.
    windows = np.lib.stride_tricks.sliding_window_view(
        padded, history_bins, axis=1
    )  # -> (n_trials, n_bins, n_neurons, history_bins)
    windows = windows.transpose(0, 1, 3, 2)  # -> (..., history_bins, n_neurons)

    X = np.ascontiguousarray(windows.reshape(n_trials * n_bins, history_bins, n_neurons))
    y = np.ascontiguousarray(targets.reshape(n_trials * n_bins, targets.shape[-1]))
    return X.astype(np.float32), y.astype(np.float32)
