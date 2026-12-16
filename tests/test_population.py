import numpy as np
import population as pop
from one_neuron import firing_rate, reach_speed


def test_shape_is_trials_by_bins_by_neurons():
    neurons = pop.make_neurons(np.random.default_rng(0))
    rate = pop.population_rate(pop.TARGET_ANGLES[:5], neurons)
    assert rate.shape == (5, 50, 96)


def test_each_entry_matches_the_single_neuron_formula():
    """Pick one trial and one neuron out of the block and redo it the phase 1 way."""
    neurons = pop.make_neurons(np.random.default_rng(0))
    rate = pop.population_rate(pop.TARGET_ANGLES, neurons)

    trial, n = 3, 17
    expected = firing_rate(
        reach_speed(pop.TIME),
        pop.TARGET_ANGLES[trial],
        neurons["preferred"][n],
        neurons["baseline"][n],
        neurons["depth"][n],
    )
    assert np.allclose(rate[trial, :, n], expected)


def test_same_seed_gives_the_same_neurons():
    a = pop.make_neurons(np.random.default_rng(1))
    b = pop.make_neurons(np.random.default_rng(1))
    assert np.array_equal(a["preferred"], b["preferred"])
