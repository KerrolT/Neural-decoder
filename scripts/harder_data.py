import numpy as np


def seen_times(t, lead):
    """
    The moment of the movement each neuron is firing about, with shape (bins, neurons).

    t has shape (bins,): the time of each bin, in seconds.
    lead has shape (neurons,): how far ahead of the hand each neuron fires, in seconds.
    """

    return t[:, None] + lead


def draw_leads(n_neurons, rng):
    """
    How far ahead of the hand each neuron fires, in seconds, with shape (neurons,).

    Every neuron gets its own random lead, between 50 and 150 ms.
    """
    
    return rng.uniform(0.05, 0.15, n_neurons)




def apply_gain(rate, gain):
    """
    Firing rates (Hz) after each reach's shared gain, with shape (trials, bins, neurons).

    rate has shape (trials, bins, neurons).
    gain has shape (trials,): 1.2 makes every neuron fire 20% more on that reach.
    """

    return rate * gain[:, None, None]


def draw_gains(n_trials, rng):
    """
    How strongly the whole population fires on each reach, with shape (trials,).

    Every reach gets its own random gain, from 30% below normal to 30% above.
    A gain of 1 is normal.
    """

    return rng.uniform(0.7, 1.3, n_trials)
