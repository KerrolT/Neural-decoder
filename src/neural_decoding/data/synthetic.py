"""Synthetic centre-out reaching data with cosine-tuned neurons.

Why synthetic data first: it gives a dataset where the ground-truth
relationship between spikes and kinematics is known exactly, so a broken
pipeline is obvious (a linear decoder *must* score well here). Once the
pipeline is trusted, swap in real recordings via ``data/nlb.py``.

The generative model follows the classic Georgopoulos result: a motor
cortical neuron's firing rate is tuned to the *direction* of hand
movement, roughly as a cosine of the angle between the movement and the
neuron's preferred direction.

    rate_i(t) = b_i + m_i * |v(t)| * cos(theta(t) - pd_i)

Spikes are then drawn as Poisson counts from that rate, and the neuron's
influence on the hand is delayed by a per-neuron lag (real motor cortex
leads movement by roughly 50-150 ms).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

__all__ = ["SyntheticConfig", "CentreOutDataset", "generate"]


@dataclass
class SyntheticConfig:
    """Parameters of the synthetic recording session."""

    n_neurons: int = 96
    """Channel count. 96 matches a standard Utah array."""

    n_trials: int = 500
    bin_ms: float = 20.0
    """Bin width for spike counts, in milliseconds."""

    reach_duration_s: float = 0.8
    """Duration of a single centre-out reach."""

    hold_duration_s: float = 0.2
    """Centre-hold period before movement onset."""

    n_targets: int = 8
    """Targets evenly spaced on a circle."""

    reach_distance: float = 10.0
    """Target radius in cm."""

    baseline_rate_hz: tuple[float, float] = (2.0, 25.0)
    """Range of per-neuron baseline firing rates."""

    modulation_depth: tuple[float, float] = (0.2, 1.4)
    """Range of per-neuron tuning strength (spikes/s per cm/s)."""

    lag_ms: tuple[float, float] = (50.0, 150.0)
    """Range of per-neuron lead time over the kinematics."""

    untuned_fraction: float = 0.15
    """Fraction of channels with no kinematic tuning, as real arrays have."""

    noise_corr: float = 0.1
    """Strength of shared (correlated) noise across the population."""

    seed: int = 0

    extra: dict = field(default_factory=dict)

    @property
    def bin_s(self) -> float:
        return self.bin_ms / 1000.0

    @property
    def bins_per_trial(self) -> int:
        total_s = self.hold_duration_s + self.reach_duration_s
        return int(round(total_s / self.bin_s))


@dataclass
class CentreOutDataset:
    """A generated session.

    Attributes
    ----------
    spikes:
        ``(n_trials, n_bins, n_neurons)`` integer spike counts per bin.
    velocity:
        ``(n_trials, n_bins, 2)`` hand velocity in cm/s.
    position:
        ``(n_trials, n_bins, 2)`` hand position in cm, centre at origin.
    target_idx:
        ``(n_trials,)`` which of ``n_targets`` was cued.
    preferred_directions:
        ``(n_neurons,)`` ground-truth tuning angle in radians, NaN if untuned.
    lags_bins:
        ``(n_neurons,)`` ground-truth lead time, in bins.
    config:
        The config used to generate the session.
    """

    spikes: np.ndarray
    velocity: np.ndarray
    position: np.ndarray
    target_idx: np.ndarray
    preferred_directions: np.ndarray
    lags_bins: np.ndarray
    config: SyntheticConfig

    def __len__(self) -> int:
        return self.spikes.shape[0]

    @property
    def n_neurons(self) -> int:
        return self.spikes.shape[2]

    def summary(self) -> str:
        rates = self.spikes.mean(axis=(0, 1)) / self.config.bin_s
        tuned = ~np.isnan(self.preferred_directions)
        return (
            f"{len(self)} trials x {self.spikes.shape[1]} bins "
            f"({self.config.bin_ms:.0f} ms) x {self.n_neurons} channels\n"
            f"  firing rates : {rates.min():.1f}-{rates.max():.1f} Hz "
            f"(mean {rates.mean():.1f})\n"
            f"  tuned units  : {tuned.sum()}/{self.n_neurons}\n"
            f"  speed        : peak {np.abs(self.velocity).max():.1f} cm/s"
        )


def _minimum_jerk(t: np.ndarray) -> np.ndarray:
    """Minimum-jerk position profile on ``t`` in [0, 1].

    Human point-to-point reaches follow this smooth, bell-shaped velocity
    profile closely, so it is the standard choice for synthesising them.
    """
    return 10 * t**3 - 15 * t**4 + 6 * t**5


def generate(config: SyntheticConfig | None = None) -> CentreOutDataset:
    """Generate a synthetic centre-out session."""
    cfg = config or SyntheticConfig()
    rng = np.random.default_rng(cfg.seed)

    n_bins = cfg.bins_per_trial
    hold_bins = int(round(cfg.hold_duration_s / cfg.bin_s))
    move_bins = n_bins - hold_bins
    if move_bins <= 1:
        raise ValueError(
            f"reach_duration_s={cfg.reach_duration_s} is too short for "
            f"bin_ms={cfg.bin_ms}: it gives {move_bins} movement bins"
        )

    # --- kinematics -----------------------------------------------------
    target_idx = rng.integers(0, cfg.n_targets, size=cfg.n_trials)
    target_angles = 2 * np.pi * target_idx / cfg.n_targets

    # Minimum-jerk profile over the movement period, held at centre before.
    t_norm = np.linspace(0.0, 1.0, move_bins)
    profile = np.concatenate([np.zeros(hold_bins), _minimum_jerk(t_norm)])

    # Per-trial jitter in reach extent and duration, so the decoder cannot
    # succeed by memorising eight stereotyped templates.
    extent = cfg.reach_distance * (1.0 + 0.1 * rng.standard_normal(cfg.n_trials))

    direction = np.stack([np.cos(target_angles), np.sin(target_angles)], axis=-1)
    position = profile[None, :, None] * extent[:, None, None] * direction[:, None, :]

    velocity = np.gradient(position, cfg.bin_s, axis=1)

    # --- tuning ---------------------------------------------------------
    n_untuned = int(round(cfg.untuned_fraction * cfg.n_neurons))
    pds = rng.uniform(0, 2 * np.pi, size=cfg.n_neurons)
    untuned = rng.permutation(cfg.n_neurons)[:n_untuned]
    pds[untuned] = np.nan

    baseline = rng.uniform(*cfg.baseline_rate_hz, size=cfg.n_neurons)
    depth = rng.uniform(*cfg.modulation_depth, size=cfg.n_neurons)
    depth[untuned] = 0.0

    lags_ms = rng.uniform(*cfg.lag_ms, size=cfg.n_neurons)
    lags_bins = np.round(lags_ms / cfg.bin_ms).astype(int)

    # --- rates ----------------------------------------------------------
    speed = np.linalg.norm(velocity, axis=-1)
    theta = np.arctan2(velocity[..., 1], velocity[..., 0])

    rates = np.empty((cfg.n_trials, n_bins, cfg.n_neurons), dtype=np.float64)
    safe_pds = np.nan_to_num(pds)
    for i in range(cfg.n_neurons):
        lag = lags_bins[i]
        # Spikes lead movement: rate at bin t reflects kinematics at t + lag.
        # Shift kinematics backwards, padding the tail with its final value.
        sp = np.roll(speed, -lag, axis=1)
        th = np.roll(theta, -lag, axis=1)
        if lag > 0:
            sp[:, -lag:] = speed[:, -1:]
            th[:, -lag:] = theta[:, -1:]
        rates[:, :, i] = baseline[i] + depth[i] * sp * np.cos(th - safe_pds[i])

    # Shared noise: a common gain fluctuation across the population, which
    # is what makes real populations harder than independent Poisson units.
    if cfg.noise_corr > 0:
        shared = rng.standard_normal((cfg.n_trials, n_bins, 1))
        rates *= np.exp(cfg.noise_corr * shared)

    np.clip(rates, 0.0, None, out=rates)
    spikes = rng.poisson(rates * cfg.bin_s).astype(np.int16)

    return CentreOutDataset(
        spikes=spikes,
        velocity=velocity.astype(np.float32),
        position=position.astype(np.float32),
        target_idx=target_idx,
        preferred_directions=pds,
        lags_bins=lags_bins,
        config=cfg,
    )
