import numpy as np
import one_neuron as on

T = (np.arange(50) + 0.5) * on.BIN_S


def test_hand_travels_the_full_distance():
    distance = np.sum(on.reach_speed(T) * on.BIN_S)  # distance = speed x time, summed
    assert np.isclose(distance, on.DISTANCE_CM, rtol=0.01)


def test_rate_depends_on_direction():
    def rate(degrees):
        return on.firing_rate(speed=10.0, direction=np.deg2rad(degrees), preferred=0.0)

    assert np.isclose(rate(0), on.BASELINE_HZ + 10)    # preferred direction
    assert np.isclose(rate(90), on.BASELINE_HZ)        # sideways: no change
    assert np.isclose(rate(180), on.BASELINE_HZ - 10)  # opposite direction


def test_spike_counts_average_out_to_the_rate():
    spikes = on.draw_spikes(np.full(100_000, 20.0), np.random.default_rng(0))
    assert np.isclose(spikes.mean() / on.BIN_S, 20.0, rtol=0.02)
