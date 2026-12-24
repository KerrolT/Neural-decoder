import numpy as np
from ridge_varied import simulate_varied


def test_shapes_match_the_first_simulation():
    spikes, velocity, _ = simulate_varied(np.random.default_rng(0), n_trials=30)
    assert spikes.shape == (30, 50, 96)
    assert velocity.shape == (30, 50, 2)


def test_rates_never_reach_zero():
    _, _, rate = simulate_varied(np.random.default_rng(0))
    assert rate.min() > 0


def test_rates_are_linear_in_velocity():
    """The point of 4a: a straight-line fit explains every neuron's rate exactly."""
    _, velocity, rate = simulate_varied(np.random.default_rng(0), n_trials=30)
    x = np.column_stack([velocity.reshape(-1, 2), np.ones(30 * 50)])
    y = rate.reshape(-1, 96)
    weights = np.linalg.lstsq(x, y, rcond=None)[0]
    assert np.allclose(x @ weights, y)
