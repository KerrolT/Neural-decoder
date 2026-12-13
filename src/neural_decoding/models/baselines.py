"""Classical decoders: the Wiener filter and the Kalman filter.

These are pure NumPy, so they run with no deep-learning dependency and in
seconds. They are also the benchmarks that matter. The Kalman filter in
particular is not a straw man: it drove the first clinical BCI trials and
is still competitive on short recordings, because its state-space prior
smooths predictions in exactly the way hand movement actually behaves.

A neural network that cannot beat these has not earned its complexity.
"""

from __future__ import annotations

import numpy as np

__all__ = ["WienerFilter", "KalmanDecoder"]


class WienerFilter:
    """Ridge regression from a causal spike history window to kinematics.

    Known in the motor control literature as the Wiener filter or the
    "population vector with history taps". Solved in closed form, so there
    is no optimisation to get wrong.

    Parameters
    ----------
    alpha:
        L2 penalty. With ~100 channels times ~10 history bins the design
        matrix has ~1000 correlated columns, so some ridge is essential.
    """

    def __init__(self, alpha: float = 1.0) -> None:
        if alpha < 0:
            raise ValueError("alpha must be non-negative")
        self.alpha = alpha
        self.coef_: np.ndarray | None = None
        self.intercept_: np.ndarray | None = None

    @staticmethod
    def _flatten(X: np.ndarray) -> np.ndarray:
        """``(n, history, neurons)`` -> ``(n, history * neurons)``."""
        return X.reshape(X.shape[0], -1)

    def fit(self, X: np.ndarray, y: np.ndarray) -> "WienerFilter":
        Xf = self._flatten(np.asarray(X, dtype=np.float64))
        y = np.asarray(y, dtype=np.float64)

        x_mean = Xf.mean(axis=0)
        y_mean = y.mean(axis=0)
        Xc = Xf - x_mean
        yc = y - y_mean

        n_features = Xc.shape[1]
        gram = Xc.T @ Xc + self.alpha * np.eye(n_features)
        self.coef_ = np.linalg.solve(gram, Xc.T @ yc)
        self.intercept_ = y_mean - x_mean @ self.coef_
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        if self.coef_ is None or self.intercept_ is None:
            raise RuntimeError("call fit() before predict()")
        Xf = self._flatten(np.asarray(X, dtype=np.float64))
        return (Xf @ self.coef_ + self.intercept_).astype(np.float32)


class KalmanDecoder:
    """Linear-Gaussian state-space decoder over kinematic state.

    The state is the kinematics themselves (velocity, optionally with
    position), and the observation is the binned population activity at a
    single time step. Both the state-transition and observation matrices
    are fitted in closed form by least squares, then inference is the
    standard Kalman recursion run forward over each trial.

    Unlike the Wiener filter this is *recursive*: the estimate at bin ``t``
    depends on every earlier bin through the state, not just a fixed window.
    That is what gives it its characteristic smoothness.

    Parameters
    ----------
    lag_bins:
        How many bins neural activity leads the kinematics. Motor cortex
        fires 50-150 ms before movement, so a positive lag is expected.
    """

    def __init__(self, lag_bins: int = 4) -> None:
        if lag_bins < 0:
            raise ValueError("lag_bins must be non-negative")
        self.lag_bins = lag_bins
        self.A: np.ndarray | None = None  # state transition
        self.W: np.ndarray | None = None  # state noise covariance
        self.H: np.ndarray | None = None  # observation model
        self.Q: np.ndarray | None = None  # observation noise covariance

    def fit(self, spikes: np.ndarray, kinematics: np.ndarray) -> "KalmanDecoder":
        """Fit on per-trial sequences.

        Parameters
        ----------
        spikes:
            ``(n_trials, n_bins, n_neurons)``, normalised.
        kinematics:
            ``(n_trials, n_bins, n_state)``.
        """
        spikes = np.asarray(spikes, dtype=np.float64)
        kin = np.asarray(kinematics, dtype=np.float64)

        # Align: neural bin t explains kinematics at t + lag.
        if self.lag_bins > 0:
            obs = spikes[:, : -self.lag_bins, :]
            state = kin[:, self.lag_bins :, :]
        else:
            obs, state = spikes, kin

        n_state = state.shape[-1]

        # Transition model, fitted across consecutive bins within trials.
        x_prev = state[:, :-1, :].reshape(-1, n_state)
        x_next = state[:, 1:, :].reshape(-1, n_state)
        self.A = np.linalg.lstsq(x_prev, x_next, rcond=None)[0].T

        resid = x_next - x_prev @ self.A.T
        self.W = (resid.T @ resid) / max(len(resid) - 1, 1)

        # Observation model, fitted over all aligned bins.
        x_all = state.reshape(-1, n_state)
        z_all = obs.reshape(-1, obs.shape[-1])
        self.H = np.linalg.lstsq(x_all, z_all, rcond=None)[0].T

        resid_z = z_all - x_all @ self.H.T
        self.Q = (resid_z.T @ resid_z) / max(len(resid_z) - 1, 1)
        return self

    def predict(self, spikes: np.ndarray) -> np.ndarray:
        """Filter each trial forward.

        Returns ``(n_trials, n_bins, n_state)``, aligned with the
        kinematics passed to :meth:`fit`.
        """
        if self.A is None or self.H is None or self.W is None or self.Q is None:
            raise RuntimeError("call fit() before predict()")

        spikes = np.asarray(spikes, dtype=np.float64)
        n_trials, n_bins, _ = spikes.shape
        n_state = self.A.shape[0]

        out = np.zeros((n_trials, n_bins, n_state))
        eye = np.eye(n_state)

        for trial in range(n_trials):
            x = np.zeros(n_state)
            P = self.W.copy()

            for t in range(n_bins):
                # Predict.
                x = self.A @ x
                P = self.A @ P @ self.A.T + self.W

                # Update, using the neural bin that leads this state.
                src = t - self.lag_bins
                if 0 <= src < n_bins:
                    z = spikes[trial, src]
                    S = self.H @ P @ self.H.T + self.Q
                    K = np.linalg.solve(S.T, (P @ self.H.T).T).T
                    x = x + K @ (z - self.H @ x)
                    P = (eye - K @ self.H) @ P

                out[trial, t] = x

        return out.astype(np.float32)
