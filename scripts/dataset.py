"""Phase 2b: turn simulated reaches into training and test examples for a decoder."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from one_neuron import BIN_S, draw_spikes, reach_speed
from population import N_TRIALS, TARGET_ANGLES, TIME, make_neurons, population_rate

HISTORY = 10         # bins of spikes the decoder sees: 10 x 20 ms = 200 ms
TEST_FRACTION = 0.2  # share of reaches held back for testing

RESULTS = Path(__file__).parent.parent / "results"


def hand_velocity(direction):
    """The answer to decode: (vx, vy) in cm/s, with shape (trials, bins, 2)."""
    heading = np.stack([np.cos(direction), np.sin(direction)], axis=-1)  # (trials, 2)
    return reach_speed(TIME)[None, :, None] * heading[:, None, :]


def split_trials(n_trials, rng):
    """Shuffle whole trials into train and test, so no reach is in both."""
    order = rng.permutation(n_trials)
    n_test = round(n_trials * TEST_FRACTION)
    return order[n_test:], order[:n_test]


def make_windows(spikes, velocity, history=HISTORY):
    """Pair each velocity with the spikes in that bin and the bins before it.

    Returns x with shape (examples, history, neurons) and y with shape (examples, 2).
    """
    x, y = [], []
    # Start at the first bin that has a full history behind it.
    for t in range(history - 1, spikes.shape[1]):
        x.append(spikes[:, t - history + 1 : t + 1])  # the slice ends at t: no future spikes
        y.append(velocity[:, t])
    return np.concatenate(x), np.concatenate(y)


def plot_window(spikes, velocity, trial=0, t=30):
    """One training example: the spikes the decoder sees and the velocity it must predict."""
    edges = ((t - HISTORY + 1) * BIN_S, (t + 1) * BIN_S)

    fig, axes = plt.subplots(2, 1, sharex=True, figsize=(7, 6), layout="constrained")
    axes[0].imshow(
        spikes[trial].T,
        aspect="auto",
        cmap="Greys",
        interpolation="nearest",
        extent=(0, len(TIME) * BIN_S, spikes.shape[2], 0),
    )
    axes[0].set_ylabel("neuron")
    axes[0].set_title("Input: spikes inside the blue window")
    axes[1].plot(TIME, velocity[trial, :, 0], color="tab:green", label="vx (left/right)")
    axes[1].plot(TIME, velocity[trial, :, 1], color="tab:purple", label="vy (up/down)")
    axes[1].plot([TIME[t]] * 2, velocity[trial, t], "o", color="tab:red", label="target")
    axes[1].set_title("Target: velocity in the window's last bin")
    axes[1].set_ylabel("hand velocity (cm/s)")
    axes[1].set_xlabel("time (s)")
    for ax in axes:
        ax.axvspan(*edges, color="tab:blue", alpha=0.2)
    axes[1].legend(fontsize="small")
    fig.savefig(RESULTS / "window.png", dpi=150)


def simulate(rng):
    """Every reach in the dataset: spikes, hand velocity and reach direction."""
    neurons = make_neurons(rng)
    direction = rng.choice(TARGET_ANGLES, size=N_TRIALS)
    spikes = draw_spikes(population_rate(direction, neurons), rng)
    return spikes, hand_velocity(direction), direction


def main():
    rng = np.random.default_rng(seed=0)
    spikes, velocity, direction = simulate(rng)

    train, test = split_trials(N_TRIALS, rng)
    x_train, y_train = make_windows(spikes[train], velocity[train])
    x_test, y_test = make_windows(spikes[test], velocity[test])

    shared = len(set(train) & set(test))
    print(f"trials:  {len(train)} train, {len(test)} test, {shared} shared")
    print("x_train:", x_train.shape, " (examples, history bins, neurons)")
    print("y_train:", y_train.shape, "         (examples, vx and vy)")
    print("x_test: ", x_test.shape)
    print("y_test: ", y_test.shape)

    trial = int(np.argmax(np.isclose(direction, 3 * np.pi / 4)))  # up and left
    plot_window(spikes, velocity, trial)
    print("saved window.png in", RESULTS)


if __name__ == "__main__":
    main()
