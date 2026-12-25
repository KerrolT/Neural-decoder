"""Phase 4a-ii: score ridge when neurons lead the hand and share gain changes."""

import numpy as np
from harder_data import apply_gain, draw_gains, draw_leads, seen_times
from one_neuron import draw_spikes, firing_rate
from population import N_NEURONS, N_TRIALS, TIME
from ridge import evaluate
from varied_reaches import draw_reaches, make_safe_neurons, reach_speeds


def simulate_harder(rng, n_trials=N_TRIALS, leads=True, gains=True):
    """Spikes (trials, bins, neurons), velocity (trials, bins, 2) and the true rates.

    With leads and gains both off, this is the phase 4a data exactly.
    """
    extra = rng.spawn(1)[0]  # own random stream, so the reaches and neurons match 4a
    neurons = make_safe_neurons(N_NEURONS, rng)
    start, duration, distance, direction = draw_reaches(n_trials, rng)
    lead = draw_leads(N_NEURONS, extra) if leads else np.zeros(N_NEURONS)
    gain = draw_gains(n_trials, extra) if gains else np.ones(n_trials)

    # The speed each neuron fires about: (trials, bins, neurons).
    seen = seen_times(TIME, lead)
    speed = reach_speeds(seen.ravel(), start, duration, distance).reshape(-1, *seen.shape)
    rate = apply_gain(firing_rate(speed, direction[:, None, None], **neurons), gain)

    hand = reach_speeds(TIME, start, duration, distance)[:, :, None]  # (trials, bins, 1)
    heading = np.stack([np.cos(direction), np.sin(direction)], axis=-1)  # (trials, 2)
    return draw_spikes(rate, rng), hand * heading[:, None, :], rate


def main():
    rng = np.random.default_rng(seed=0)
    spikes, velocity, rate = simulate_harder(rng)
    print(f"rates: {rate.min():.2f} to {rate.max():.1f} Hz, none cut off at 0")
    evaluate(spikes, velocity, rng, "ridge_harder")


if __name__ == "__main__":
    main()
