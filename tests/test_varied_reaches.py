import numpy as np
import one_neuron as on
import varied_reaches as vr

T = (np.arange(75) + 0.5) * on.BIN_S  # 1.5 s of bin centres

# Three reaches that differ in every way.
START = np.array([0.1, 0.2, 0.3])
DURATION = np.array([0.5, 0.8, 0.6])
DISTANCE = np.array([6.0, 10.0, 12.0])


def test_one_row_per_reach_and_one_column_per_bin():
    assert vr.reach_speeds(T, START, DURATION, DISTANCE).shape == (3, 75)


def test_phase_1_settings_give_the_phase_1_curve():
    speed = vr.reach_speeds(
        T, np.array([on.HOLD_S]), np.array([on.REACH_S]), np.array([on.DISTANCE_CM])
    )
    assert np.allclose(speed[0], on.reach_speed(T))


def test_each_hand_travels_its_own_distance():
    speed = vr.reach_speeds(T, START, DURATION, DISTANCE)
    travelled = speed.sum(axis=1) * on.BIN_S  # distance = speed x time, summed over bins
    assert np.allclose(travelled, DISTANCE, rtol=0.01)


def test_hand_is_still_before_and_after_its_reach():
    speed = vr.reach_speeds(T, START, DURATION, DISTANCE)
    for row, start, duration in zip(speed, START, DURATION, strict=True):
        moving = (T > start) & (T < start + duration)
        assert np.all(row[~moving] == 0)
        assert np.all(row[moving] > 0)


def test_every_reach_gets_its_own_settings_within_range():
    settings = vr.draw_reaches(500, np.random.default_rng(0))
    ranges = [(0.1, 0.3), (0.4, 0.7), (6, 12), (0, 2 * np.pi)]
    for values, (low, high) in zip(settings, ranges, strict=True):
        assert values.shape == (500,)
        assert len(np.unique(values)) == 500  # no two reaches share a value
        assert values.min() >= low and values.max() <= high


def test_every_reach_ends_before_the_recording_does():
    start, duration, _, _ = vr.draw_reaches(500, np.random.default_rng(0))
    assert np.all(start + duration <= on.HOLD_S + on.REACH_S)


def test_same_seed_gives_the_same_reaches():
    a = vr.draw_reaches(20, np.random.default_rng(1))
    b = vr.draw_reaches(20, np.random.default_rng(1))
    assert np.array_equal(a, b)


def test_no_neuron_reaches_zero_even_at_top_speed():
    neurons = vr.make_safe_neurons(5000, np.random.default_rng(0))
    lowest = neurons["baseline"] - neurons["depth"] * vr.MAX_SPEED
    assert np.all(lowest > 0)
    assert np.all(neurons["depth"] > 0)  # every neuron still responds to movement


def test_no_reach_is_faster_than_max_speed():
    start, duration, distance, _ = vr.draw_reaches(5000, np.random.default_rng(0))
    fine = np.linspace(0, 1, 501)
    assert vr.reach_speeds(fine, start, duration, distance).max() <= vr.MAX_SPEED
