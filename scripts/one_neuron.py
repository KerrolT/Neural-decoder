"""Phase 1: simulate one reach and one cosine-tuned neuron."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

BIN_S = 0.02        # each time bin is 20 ms
HOLD_S = 0.2        # hand sits still before the reach
REACH_S = 0.8       # duration of the reach
DISTANCE_CM = 10.0

BASELINE_HZ = 15.0  # firing rate when the hand is still
DEPTH = 1.0         # extra spikes/s for each cm/s in the preferred direction


def reach_speed(t):
    """Hand speed (cm/s) at time t: a smooth bell curve (minimum jerk)."""
    s = np.clip((t - HOLD_S) / REACH_S, 0, 1)  # progress through the reach, 0 to 1
    return DISTANCE_CM / REACH_S * 30 * s**2 * (1 - s) ** 2


def firing_rate(speed, direction, preferred, baseline=BASELINE_HZ, depth=DEPTH):
    """Cosine tuning: firing rate (Hz), with angles in radians."""
    rate = baseline + depth * speed * np.cos(direction - preferred)
    return np.clip(rate, 0, None)  # a neuron cannot fire at a negative rate


def draw_spikes(rate, rng):
    """Random spike count per bin. Rate times bin width is the expected count."""
    return rng.poisson(rate * BIN_S)


def main():
    direction = np.deg2rad(0)  # reach to the right
    preferred = np.deg2rad(0)  # neuron prefers rightward movement

    t = (np.arange(round((HOLD_S + REACH_S) / BIN_S)) + 0.5) * BIN_S  # bin centres
    speed = reach_speed(t)
    rate = firing_rate(speed, direction, preferred)
    spikes = draw_spikes(rate, np.random.default_rng(seed=0))

    print(f"bins: {len(t)}   peak speed: {speed.max():.1f} cm/s")
    print(f"rate: {rate.min():.1f} to {rate.max():.1f} Hz")
    print(f"spikes: {spikes.sum()} (expected about {(rate * BIN_S).sum():.1f})")
    print("count per bin:", spikes)

    fig, axes = plt.subplots(3, 1, sharex=True, figsize=(7, 6), layout="constrained")
    axes[0].plot(t, speed)
    axes[0].set_ylabel("hand speed (cm/s)")
    axes[1].plot(t, rate)
    axes[1].set_ylabel("firing rate (Hz)")
    axes[1].set_ylim(bottom=0)
    axes[2].bar(t, spikes, width=BIN_S * 0.9)
    axes[2].set_ylabel("spikes per bin")
    axes[2].set_yticks(range(spikes.max() + 1))
    axes[2].set_xlabel("time (s)")
    out = Path(__file__).parent.parent / "results" / "one_neuron.png"
    fig.savefig(out, dpi=150)
    print("saved", out)


if __name__ == "__main__":
    main()
