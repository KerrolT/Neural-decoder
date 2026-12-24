"""Phase 4a: score ridge on reaches that all differ, with neurons that never hit 0 Hz."""

import numpy as np
from one_neuron import draw_spikes, firing_rate
from population import N_NEURONS, N_TRIALS, TIME
from ridge import evaluate
from varied_reaches import draw_reaches, make_safe_neurons, reach_speeds


def simulate_varied(rng, n_trials=N_TRIALS):
    """Spikes (trials, bins, neurons), velocity (trials, bins, 2) and the true rates."""
    neurons = make_safe_neurons(N_NEURONS, rng)
    start, duration, distance, direction = draw_reaches(n_trials, rng)
    speed = reach_speeds(TIME, start, duration, distance)[:, :, None]  # (trials, bins, 1)
    rate = firing_rate(speed, direction[:, None, None], **neurons)
    heading = np.stack([np.cos(direction), np.sin(direction)], axis=-1)  # (trials, 2)
    return draw_spikes(rate, rng), speed * heading[:, None, :], rate


def main():
    rng = np.random.default_rng(seed=0)
    spikes, velocity, rate = simulate_varied(rng)
    print(f"rates: {rate.min():.2f} to {rate.max():.1f} Hz, none cut off at 0")
    evaluate(spikes, velocity, rng, "ridge_varied")


if __name__ == "__main__":
    main()
