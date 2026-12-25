import harder_data as hd
import numpy as np

T = np.array([0.0, 0.02, 0.04])
LEAD = np.array([0.05, 0.10])


def test_one_row_per_bin_and_one_column_per_neuron():
    assert hd.seen_times(np.arange(75) * 0.02, np.full(96, 0.1)).shape == (75, 96)


def test_each_neuron_looks_ahead_by_its_own_lead():
    expected = [[0.05, 0.10], [0.07, 0.12], [0.09, 0.14]]
    assert np.allclose(hd.seen_times(T, LEAD), expected)


def test_no_lead_means_the_present():
    assert np.array_equal(hd.seen_times(T, np.zeros(1))[:, 0], T)


def test_every_neuron_gets_its_own_lead_of_50_to_150_ms():
    lead = hd.draw_leads(5000, np.random.default_rng(0))
    assert lead.shape == (5000,)
    assert len(np.unique(lead)) == 5000
    assert lead.min() >= 0.05 and lead.max() <= 0.15
    assert abs(lead.mean() - 0.1) < 0.002  # spread evenly over the range


def test_same_seed_gives_the_same_leads():
    a = hd.draw_leads(20, np.random.default_rng(1))
    b = hd.draw_leads(20, np.random.default_rng(1))
    assert np.array_equal(a, b)


def test_one_gain_scales_every_bin_and_neuron_of_its_reach():
    rate = np.full((2, 3, 4), 10.0)
    louder = hd.apply_gain(rate, np.array([1.2, 0.5]))
    assert louder.shape == (2, 3, 4)
    assert np.allclose(louder[0], 12) and np.allclose(louder[1], 5)


def test_gain_follows_the_reach_even_when_every_axis_is_the_same_length():
    # a missing None would still run here, but scale neurons instead of reaches
    louder = hd.apply_gain(np.ones((3, 3, 3)), np.array([1.0, 2.0, 3.0]))
    assert np.all(louder[1] == 2)


def test_every_reach_gets_its_own_gain_within_30_percent():
    gain = hd.draw_gains(5000, np.random.default_rng(0))
    assert gain.shape == (5000,)
    assert len(np.unique(gain)) == 5000
    assert gain.min() >= 0.7 and gain.max() <= 1.3
    assert abs(gain.mean() - 1) < 0.01
