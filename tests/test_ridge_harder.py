import numpy as np
from one_neuron import BIN_S
from ridge_harder import simulate_harder
from ridge_varied import simulate_varied


def test_switched_off_it_is_the_phase_4a_data_exactly():
    old = simulate_varied(np.random.default_rng(0), n_trials=30)
    new = simulate_harder(np.random.default_rng(0), n_trials=30, leads=False, gains=False)
    for a, b in zip(old, new, strict=True):
        assert np.array_equal(a, b)


def test_the_hand_moves_the_same_whatever_the_neurons_do():
    old = simulate_varied(np.random.default_rng(0), n_trials=30)[1]
    assert np.array_equal(old, simulate_harder(np.random.default_rng(0), n_trials=30)[1])


def test_rates_never_reach_zero():
    assert simulate_harder(np.random.default_rng(0))[2].min() > 0


def test_neurons_fire_before_the_hand_moves():
    """Shifting the hand's speed 50 to 150 ms earlier should match each neuron best."""
    _, velocity, rate = simulate_harder(np.random.default_rng(0), gains=False)
    speed = np.linalg.norm(velocity, axis=2)  # (trials, bins)
    peak_hand = speed.argmax(axis=1)[:, None]
    moved = np.abs(rate - rate[:, -1:, :])  # distance from the resting rate
    ahead = (peak_hand - moved.argmax(axis=1)) * BIN_S
    typical = np.median(ahead, axis=0)  # one per neuron
    assert typical.min() >= 0.03 and typical.max() <= 0.17
