import numpy as np

MAX_SPEED = 1.875 * 12 / 0.4 #cm/s - the fastest any hand can move

def reach_speeds(t, start, duration, distance):
    """
    Hand speed (cm/s) for many reaches, with shape (trials, bins).

    t has shape (bins,). The other three have shape (trials,).
    """

    start = start[:, None]
    duration = duration[:, None]
    distance = distance[:, None]

    s = np.clip((t - start) / duration, 0, 1)
    return distance / duration * 30 * s**2 * (1 - s) ** 2

def draw_reaches(n_trials, rng):
    """Random settings for each reach: four arrays, each with shape (trials,)."""

    start = rng.uniform(0.1, 0.3, n_trials)
    duration = rng.uniform(0.4, 0.7, n_trials)
    distance = rng.uniform(6, 12, n_trials)
    direction = rng.uniform(0, 2 * np.pi,n_trials)
    return start, duration, distance, direction

def make_safe_neurons(n_neurons, rng):
    """Settings for each neuron, chosen so that no rate can go below 0 Hz."""

    preferred = rng.uniform(0, 2 * np.pi, n_neurons)
    baseline = rng.uniform(10, 40, n_neurons)
    max_depth = baseline / MAX_SPEED
    share = rng.uniform(0.2, 0.9, n_neurons)
    depth = max_depth * share

    return {"preferred": preferred, "baseline": baseline, "depth": depth}
