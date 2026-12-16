import dataset as ds
import numpy as np
import population as pop
from one_neuron import reach_speed


def test_velocity_has_the_right_speed_and_direction():
    velocity = ds.hand_velocity(pop.TARGET_ANGLES)
    assert velocity.shape == (8, 50, 2)
    assert np.allclose(np.linalg.norm(velocity, axis=-1), reach_speed(pop.TIME))
    assert np.allclose(velocity[2, :, 0], 0)  # target 2 is straight up: no sideways motion
    assert velocity[2, 30, 1] > 0


def test_no_trial_is_in_both_train_and_test():
    train, test = ds.split_trials(200, np.random.default_rng(0))
    assert len(test) == 40
    assert sorted([*train, *test]) == list(range(200))  # every trial used exactly once


def test_windows_hold_the_current_bin_and_the_past_only():
    """Label every bin with its own time, so a window shows which bins it contains."""
    n_trials, n_bins, history = 3, 12, 4
    bins = np.arange(n_bins)
    spikes = np.tile(bins[None, :, None], (n_trials, 1, 5))
    velocity = np.tile(bins[None, :, None], (n_trials, 1, 2))

    x, y = ds.make_windows(spikes, velocity, history)

    assert x.shape == (n_trials * (n_bins - history + 1), history, 5)
    for window, target in zip(x, y, strict=True):
        t = target[0]
        assert window[:, 0].tolist() == [t - 3, t - 2, t - 1, t]


def test_windows_never_mix_trials():
    """Label every bin with its trial number: window and target must agree."""
    trial_id = np.arange(6)[:, None, None]
    x, y = ds.make_windows(np.tile(trial_id, (1, 20, 4)), np.tile(trial_id, (1, 20, 2)))
    assert np.all(x == y[:, :1, None])
