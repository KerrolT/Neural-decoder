import numpy as np
import ridge


def linear_data(rng, n=500, history=3, neurons=4):
    """Examples whose answer really is a weighted sum of the inputs, with no noise."""
    x = rng.normal(size=(n, history, neurons))
    weights = rng.normal(size=(history * neurons, 2))
    intercept = np.array([5.0, -2.0])
    return x, x.reshape(n, -1) @ weights + intercept, weights, intercept


def test_ridge_recovers_known_weights():
    x, y, weights, intercept = linear_data(np.random.default_rng(0))
    model = ridge.fit_ridge(x, y, penalty=1e-6)
    assert np.allclose(model[0], weights, atol=1e-4)
    assert np.allclose(model[1], intercept, atol=1e-4)
    assert np.allclose(ridge.predict(model, x), y, atol=1e-4)


def test_huge_penalty_falls_back_to_the_mean():
    x, y, _, _ = linear_data(np.random.default_rng(0))
    model = ridge.fit_ridge(x, y, penalty=1e12)
    assert np.allclose(ridge.predict(model, x), y.mean(axis=0), atol=1e-4)


def test_r2_has_the_right_landmarks():
    y = np.random.default_rng(0).normal(size=(100, 2))
    mean = np.tile(y.mean(axis=0), (100, 1))
    assert np.isclose(ridge.r2_score(y, y), 1)
    assert np.isclose(ridge.r2_score(y, mean), 0)
    # vx perfect and vy at the mean: the score is the average of 1 and 0.
    assert np.isclose(ridge.r2_score(y, np.column_stack([y[:, 0], mean[:, 1]])), 0.5)


def test_bootstrap_redraws_whole_trials():
    """If every trial is identical, redrawing trials changes nothing: no interval width."""
    rng = np.random.default_rng(0)
    n_trials, n_bins = 6, 20
    y = np.repeat(rng.normal(size=(n_bins, 1, 2)), n_trials, axis=1).reshape(-1, 2)
    noise = np.repeat(rng.normal(size=(n_bins, 1, 2)), n_trials, axis=1).reshape(-1, 2)
    low, high = ridge.bootstrap_interval(y, y + noise, n_trials, rng, n_resamples=50)
    assert np.isclose(low, high)
    assert np.isclose(low, ridge.r2_score(y, y + noise))


def test_only_the_split_by_bin_shares_trials():
    n_trials, n_windows = 20, 41
    n_examples = n_trials * n_windows
    trial_of = np.tile(np.arange(n_trials), n_windows)

    def shared_trials(split):
        fit, held_out = split(n_trials, n_examples, np.random.default_rng(0))
        assert sorted([*fit, *held_out]) == list(range(n_examples))
        return set(trial_of[fit]) & set(trial_of[held_out])

    assert not shared_trials(ridge.examples_by_trial)
    assert shared_trials(ridge.examples_by_bin)
