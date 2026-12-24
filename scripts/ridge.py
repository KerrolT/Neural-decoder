"""Phase 3: decode hand velocity with ridge regression, scored on held-out reaches."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from dataset import HISTORY, make_windows, simulate, split_trials
from population import TIME

PENALTIES = np.logspace(0, 6, 13)  # candidates from 1 to 1,000,000
N_REPEATS = 5                      # random validation splits to average over
N_BOOTSTRAP = 2000                 # resamples behind each 95% interval

RESULTS = Path(__file__).parent.parent / "results"


def fit_ridge(x, y, penalty):
    """Least squares that also keeps the weights small. Returns (weights, intercept).

    Each example's window becomes one long row, so every (bin, neuron) pair gets its own
    weight. The penalty stops those 960 weights from fitting the noise.
    """
    x = x.reshape(len(x), -1)
    x_mean, y_mean = x.mean(axis=0), y.mean(axis=0)
    x, y = x - x_mean, y - y_mean  # centring keeps the intercept out of the penalty
    weights = np.linalg.solve(x.T @ x + penalty * np.eye(x.shape[1]), x.T @ y)
    return weights, y_mean - x_mean @ weights


def predict(model, x):
    weights, intercept = model
    return x.reshape(len(x), -1) @ weights + intercept


def r2_score(y, predicted):
    """1 is perfect, 0 is no better than guessing the mean. Averaged over vx and vy."""
    error = np.sum((y - predicted) ** 2, axis=0)
    spread = np.sum((y - y.mean(axis=0)) ** 2, axis=0)
    return float(np.mean(1 - error / spread))


def bootstrap_interval(y, predicted, n_trials, rng, n_resamples=N_BOOTSTRAP):
    """95% interval on R²: redraw the test reaches with replacement and rescore each time.

    Whole reaches are redrawn, not bins. Bins within a reach are alike, so treating them as
    independent would make the interval look far too narrow.
    """
    # make_windows puts all trials at the first bin, then all trials at the next, and so on.
    y = y.reshape(-1, n_trials, 2)
    predicted = predicted.reshape(-1, n_trials, 2)
    scores = []
    for _ in range(n_resamples):
        pick = rng.integers(n_trials, size=n_trials)
        scores.append(r2_score(y[:, pick].reshape(-1, 2), predicted[:, pick].reshape(-1, 2)))
    low, high = np.percentile(scores, [2.5, 97.5])
    return float(low), float(high)


def examples_by_trial(n_trials, n_examples, rng):
    """The honest split: every example from a reach lands on the same side."""
    trial_of = np.tile(np.arange(n_trials), n_examples // n_trials)
    fit, held_out = split_trials(n_trials, rng)
    return np.flatnonzero(np.isin(trial_of, fit)), np.flatnonzero(np.isin(trial_of, held_out))


def examples_by_bin(n_trials, n_examples, rng):
    """The leaky split, for comparison only: shuffle examples and ignore their reach."""
    return split_trials(n_examples, rng)


def penalty_curve(x, y, n_trials, split, rng):
    """Validation R² for each penalty, averaged over several random splits."""
    scores = np.zeros((N_REPEATS, len(PENALTIES)))
    for repeat in range(N_REPEATS):
        fit, held_out = split(n_trials, len(x), rng)
        for i, penalty in enumerate(PENALTIES):
            model = fit_ridge(x[fit], y[fit], penalty)
            scores[repeat, i] = r2_score(y[held_out], predict(model, x[held_out]))
    return scores.mean(axis=0)


def plot_penalty(by_trial, by_bin, name):
    """Validation score against penalty, split the honest way and the leaky way."""
    fig, ax = plt.subplots(figsize=(7, 5), layout="constrained")
    for scores, label, color in [
        (by_trial, "split by trial (honest)", "tab:blue"),
        (by_bin, "split by bin (leaky)", "tab:red"),
    ]:
        best = np.argmax(scores)
        ax.semilogx(PENALTIES, scores, "o-", color=color, label=label)
        ax.plot(PENALTIES[best], scores[best], "*", color=color, markersize=16)
    ax.set_xlabel("ridge penalty")
    ax.set_ylabel("validation R²")
    ax.set_title("Choosing the penalty (stars: best score)")
    ax.legend()
    fig.savefig(RESULTS / f"{name}_penalty.png", dpi=150)
    plt.close(fig)


def plot_decoded(y, predicted, n_trials, name, shown=4):
    """True and decoded velocity for the first few test reaches."""
    time = TIME[HISTORY - 1 :]  # the first bins have no full history, so no prediction
    y = y.reshape(-1, n_trials, 2)
    predicted = predicted.reshape(-1, n_trials, 2)

    fig, axes = plt.subplots(
        2, shown, sharex=True, sharey=True, figsize=(11, 5), layout="constrained"
    )
    for trial in range(shown):
        for axis, part in enumerate(["vx", "vy"]):
            ax = axes[axis, trial]
            ax.plot(time, y[:, trial, axis], color="black", label="true")
            ax.plot(time, predicted[:, trial, axis], color="tab:blue", label="decoded")
            ax.set_ylabel(f"{part} (cm/s)" if trial == 0 else "")
        axes[0, trial].set_title(f"test reach {trial + 1}")
    axes[0, 0].legend(fontsize="small")
    fig.supxlabel("time (s)")
    fig.savefig(RESULTS / f"{name}_decoded.png", dpi=150)
    plt.close(fig)


def evaluate(spikes, velocity, rng, name):
    """Choose the penalty, score the test reaches and save both figures."""
    train, test = split_trials(len(spikes), rng)
    x_train, y_train = make_windows(spikes[train], velocity[train])
    x_test, y_test = make_windows(spikes[test], velocity[test])

    # Everything here uses training reaches only. The test reaches stay unseen.
    by_trial = penalty_curve(x_train, y_train, len(train), examples_by_trial, rng)
    by_bin = penalty_curve(x_train, y_train, len(train), examples_by_bin, rng)
    print("penalty    by trial   by bin   (validation R²)")
    for penalty, honest, leaky in zip(PENALTIES, by_trial, by_bin, strict=True):
        print(f"{penalty:9.0f}  {honest:8.3f}  {leaky:7.3f}")

    best = int(np.argmax(by_trial))
    if best in (0, len(PENALTIES) - 1):
        print("warning: the best penalty is at the edge of the range, so widen PENALTIES")
    print(f"chosen penalty: {PENALTIES[best]:.0f}")
    print(f"leak from splitting by bin: {by_bin.max() - by_trial.max():+.3f} R²")

    # Refit on every training reach, then score the test reaches once.
    model = fit_ridge(x_train, y_train, PENALTIES[best])
    predicted = predict(model, x_test)
    low, high = bootstrap_interval(y_test, predicted, len(test), rng)
    print(f"test R²: {r2_score(y_test, predicted):.3f}  (95% interval {low:.3f} to {high:.3f})")

    plot_penalty(by_trial, by_bin, name)
    plot_decoded(y_test, predicted, len(test), name)
    print(f"saved {name}_penalty.png and {name}_decoded.png in", RESULTS)


def main():
    rng = np.random.default_rng(seed=0)
    spikes, velocity, _ = simulate(rng)  # same reaches and split as phase 2b
    evaluate(spikes, velocity, rng, "ridge")


if __name__ == "__main__":
    main()
