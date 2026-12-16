"""Phase 2a: simulate 96 cosine-tuned neurons over many reaches."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from one_neuron import BIN_S, HOLD_S, REACH_S, draw_spikes, firing_rate, reach_speed

N_NEURONS = 96  # channels on a standard Utah array
N_TRIALS = 200  # one trial = one reach
N_TARGETS = 8   # evenly spaced around a circle

TIME = (np.arange(round((HOLD_S + REACH_S) / BIN_S)) + 0.5) * BIN_S  # bin centres
TARGET_ANGLES = np.arange(N_TARGETS) * 2 * np.pi / N_TARGETS
RESULTS = Path(__file__).parent.parent / "results"


def make_neurons(rng):
    """Give every neuron its own tuning: three arrays, one number per neuron."""
    return {
        "preferred": rng.uniform(0, 2 * np.pi, N_NEURONS),
        "baseline": rng.uniform(2, 25, N_NEURONS),
        "depth": rng.uniform(0.2, 1.4, N_NEURONS),
    }


def population_rate(direction, neurons):
    """Firing rates with shape (trials, bins, neurons)."""
    # A length of 1 means "reuse this along that axis" (NumPy calls it broadcasting).
    speed = reach_speed(TIME)[None, :, None]  # (1, bins, 1)
    direction = direction[:, None, None]      # (trials, 1, 1)
    return firing_rate(speed, direction, **neurons)


def plot_raster(spikes, direction, neurons, trial=0):
    """One reach, all neurons, sorted by how closely they prefer its direction."""
    match = np.cos(direction[trial] - neurons["preferred"])  # 1 = same, -1 = opposite
    order = np.argsort(-match)

    fig, ax = plt.subplots(figsize=(7, 6), layout="constrained")
    image = ax.imshow(
        spikes[trial][:, order].T,
        aspect="auto",
        cmap="Greys",
        interpolation="nearest",
        extent=(0, HOLD_S + REACH_S, N_NEURONS, 0),
    )
    ax.axvline(HOLD_S, color="tab:red", linestyle="--")
    ax.set_xlabel("time (s)")
    ax.set_ylabel("neuron (top: prefers this direction, bottom: opposite)")
    ax.set_title(f"One reach towards {np.rad2deg(direction[trial]):.0f}° (red line: reach starts)")
    fig.colorbar(image, label="spikes per bin")
    fig.savefig(RESULTS / "raster.png", dpi=150)


def plot_tuning(spikes, direction, neurons, shown=(0, 1, 2, 3)):
    """Average rate during the reach, per target, for a few neurons."""
    moving = TIME > HOLD_S
    trial_rate = spikes[:, moving].mean(axis=1) / BIN_S  # (trials, neurons), in Hz
    true_rate = population_rate(TARGET_ANGLES, neurons)[:, moving].mean(axis=1)

    fig, axes = plt.subplots(2, 2, sharex=True, figsize=(8, 6), layout="constrained")
    for ax, n in zip(axes.flat, shown, strict=True):
        measured = [trial_rate[direction == angle, n].mean() for angle in TARGET_ANGLES]
        ax.plot(np.rad2deg(TARGET_ANGLES), true_rate[:, n], label="true tuning")
        ax.plot(np.rad2deg(TARGET_ANGLES), measured, "o", label="measured from spikes")
        ax.axvline(np.rad2deg(neurons["preferred"][n]), color="grey", linestyle=":",
                   label="preferred direction")
        ax.set_title(f"neuron {n} (depth {neurons['depth'][n]:.2f})")
        ax.set_ylim(0, 1.1 * max(*measured, *true_rate[:, n]))
        ax.set_xticks(range(0, 360, 90))
    axes[0, 0].legend(fontsize="small")
    fig.supxlabel("reach direction (degrees)")
    fig.supylabel("average firing rate (Hz)")
    fig.savefig(RESULTS / "tuning_curves.png", dpi=150)


def main():
    rng = np.random.default_rng(seed=0)
    neurons = make_neurons(rng)
    direction = rng.choice(TARGET_ANGLES, size=N_TRIALS)  # one target per trial
    rate = population_rate(direction, neurons)
    spikes = draw_spikes(rate, rng)

    print("direction:", direction.shape, " one angle per trial")
    print("preferred:", neurons["preferred"].shape, "  one angle per neuron")
    print("spikes:   ", spikes.shape, " (trials, bins, neurons)")
    print(f"mean rate: {spikes.mean() / BIN_S:.1f} Hz (expected {rate.mean():.1f})")

    plot_raster(spikes, direction, neurons)
    plot_tuning(spikes, direction, neurons)
    print("saved raster.png and tuning_curves.png in", RESULTS)


if __name__ == "__main__":
    main()
