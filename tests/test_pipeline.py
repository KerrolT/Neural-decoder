"""Tests for the data pipeline and baseline decoders.

The important one is ``test_no_leakage_between_splits``: a bin-wise split
silently inflates R-squared, and it is the single easiest way to produce a
result that looks excellent and means nothing.
"""

from __future__ import annotations

import numpy as np
import pytest

from neural_decoding.data import prepare, synthetic
from neural_decoding.metrics import evaluate, r2_score
from neural_decoding.models.baselines import KalmanDecoder, WienerFilter


@pytest.fixture(scope="module")
def session():
    cfg = synthetic.SyntheticConfig(n_trials=120, n_neurons=40, seed=7)
    return synthetic.generate(cfg)


# --- generation ---------------------------------------------------------

def test_shapes_agree(session):
    n_trials = len(session)
    n_bins = session.config.bins_per_trial
    assert session.spikes.shape == (n_trials, n_bins, 40)
    assert session.velocity.shape == (n_trials, n_bins, 2)
    assert session.position.shape == (n_trials, n_bins, 2)


def test_spikes_are_non_negative_counts(session):
    assert session.spikes.min() >= 0
    assert np.issubdtype(session.spikes.dtype, np.integer)


def test_reaches_start_at_centre_and_reach_the_target(session):
    start = np.linalg.norm(session.position[:, 0, :], axis=-1)
    end = np.linalg.norm(session.position[:, -1, :], axis=-1)
    assert np.allclose(start, 0.0, atol=1e-5)
    # Within 30% of the nominal 10 cm, allowing for the per-trial jitter.
    assert np.all(end > 0.7 * session.config.reach_distance)


def test_untuned_channels_are_marked(session):
    n_untuned = np.isnan(session.preferred_directions).sum()
    expected = round(session.config.untuned_fraction * session.n_neurons)
    assert n_untuned == expected


def test_generation_is_deterministic():
    cfg = synthetic.SyntheticConfig(n_trials=20, n_neurons=10, seed=42)
    a = synthetic.generate(cfg)
    b = synthetic.generate(cfg)
    assert np.array_equal(a.spikes, b.spikes)


def test_rejects_too_short_a_reach():
    cfg = synthetic.SyntheticConfig(reach_duration_s=0.01, bin_ms=20.0)
    with pytest.raises(ValueError, match="too short"):
        synthetic.generate(cfg)


# --- splitting and windowing --------------------------------------------

def test_splits_are_disjoint_and_complete(session):
    split = prepare.split_trials(len(session), seed=1)
    all_idx = np.concatenate([split.train, split.val, split.test])
    assert len(all_idx) == len(session)
    assert len(np.unique(all_idx)) == len(session)


def test_no_leakage_between_splits(session):
    """No trial may appear in more than one partition."""
    split = prepare.split_trials(len(session), seed=1)
    assert not set(split.train) & set(split.val)
    assert not set(split.train) & set(split.test)
    assert not set(split.val) & set(split.test)


def test_windows_are_causal(session):
    """The last bin of each window must be the bin being predicted."""
    spikes = session.spikes[:3].astype(np.float32)
    vel = session.velocity[:3]
    X, y = prepare.make_windows(spikes, vel, history_bins=5)

    n_bins = spikes.shape[1]
    # Sample for trial 0, bin 10: its final window slot is bin 10 itself.
    assert np.array_equal(X[10][-1], spikes[0, 10])
    # And the slot before it is bin 9, never bin 11.
    assert np.array_equal(X[10][-2], spikes[0, 9])
    # Trial 1 starts at row n_bins, and its history is zero-padded, not
    # carried over from the end of trial 0.
    assert np.all(X[n_bins][:-1] == 0)


def test_window_count_matches_bins(session):
    X, y = prepare.make_windows(
        session.spikes.astype(np.float32), session.velocity, history_bins=4
    )
    n_trials, n_bins, n_neurons = session.spikes.shape
    assert X.shape == (n_trials * n_bins, 4, n_neurons)
    assert y.shape == (n_trials * n_bins, 2)


def test_normaliser_fits_on_training_only(session):
    split = prepare.split_trials(len(session), seed=3)
    norm = prepare.Normaliser().fit(session.spikes[split.train])

    train_z = norm.transform(session.spikes[split.train])
    flat = train_z.reshape(-1, train_z.shape[-1])
    assert np.allclose(flat.mean(axis=0), 0.0, atol=1e-4)
    assert np.allclose(flat.std(axis=0), 1.0, atol=1e-3)


def test_normaliser_survives_a_silent_channel():
    spikes = np.zeros((4, 10, 3), dtype=np.int16)
    spikes[..., 0] = 5  # one constant channel, two silent
    z = prepare.Normaliser().fit_transform(spikes)
    assert np.all(np.isfinite(z))


def test_mismatched_shapes_are_rejected(session):
    with pytest.raises(ValueError, match="disagree"):
        prepare.make_windows(
            session.spikes.astype(np.float32), session.velocity[:5], history_bins=4
        )


# --- metrics -------------------------------------------------------------

def test_r2_is_one_for_perfect_prediction():
    y = np.random.default_rng(0).standard_normal((100, 2))
    assert np.allclose(r2_score(y, y), 1.0)


def test_r2_is_zero_for_the_mean():
    y = np.random.default_rng(0).standard_normal((500, 2))
    pred = np.tile(y.mean(axis=0), (500, 1))
    assert np.allclose(r2_score(y, pred), 0.0, atol=1e-9)


def test_correlation_ignores_scale_but_r2_does_not():
    y = np.random.default_rng(0).standard_normal((200, 1))
    scores = evaluate(y, y * 3.0, labels=("v",))
    assert scores.corr[0] == pytest.approx(1.0)
    assert scores.r2[0] < 0.0


# --- decoders -------------------------------------------------------------

def test_wiener_recovers_velocity(session):
    """A linear decoder must do well: the data is linearly generated."""
    split = prepare.split_trials(len(session), seed=5)
    norm = prepare.Normaliser().fit(session.spikes[split.train])
    X, y = prepare.make_windows(
        norm.transform(session.spikes), session.velocity, history_bins=8
    )

    n_bins = session.spikes.shape[1]
    rows = lambda ix: (ix[:, None] * n_bins + np.arange(n_bins)).ravel()  # noqa: E731

    model = WienerFilter(alpha=1.0).fit(X[rows(split.train)], y[rows(split.train)])
    scores = evaluate(y[rows(split.test)], model.predict(X[rows(split.test)]))
    assert scores.r2_mean > 0.5, f"linear decode failed: {scores}"


def test_kalman_recovers_velocity(session):
    split = prepare.split_trials(len(session), seed=5)
    norm = prepare.Normaliser().fit(session.spikes[split.train])
    spikes = norm.transform(session.spikes)

    kf = KalmanDecoder(lag_bins=4).fit(spikes[split.train], session.velocity[split.train])
    pred = kf.predict(spikes[split.test])
    scores = evaluate(session.velocity[split.test].reshape(-1, 2), pred.reshape(-1, 2))
    assert scores.r2_mean > 0.3, f"kalman decode failed: {scores}"


def test_predict_before_fit_raises():
    with pytest.raises(RuntimeError, match="fit"):
        WienerFilter().predict(np.zeros((2, 3, 4)))
    with pytest.raises(RuntimeError, match="fit"):
        KalmanDecoder().predict(np.zeros((2, 3, 4)))
