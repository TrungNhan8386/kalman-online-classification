"""Variants used by the empirical demonstration (poster stage).

They are not part of the paper. Each one changes a single ingredient of the paper's
Kalman filter so that a weakness argued in the critique can be measured:

* ``StructuredKalmanRegressor`` gives every weight coordinate its own forgetting
  coefficient (a diagonal Gamma instead of one scalar gamma) and can also learn the
  observation noise sigma^2 online. With one shared gamma and a fixed sigma^2 it reduces
  exactly to ``kfoc.kalman.KalmanRegressor``.
* ``BayesianForgettingClassifier`` is the Bayesian-forgetting baseline of App. D, kept
  only for the wall-clock scaling run.
"""
import numpy as np


class StructuredKalmanRegressor:
    """Scalar-output Kalman filter with per-coordinate forgetting and optional noise learning.

    Transition: w_n = Gamma w_{n-1} + noise, Gamma = diag(g), g_j = exp(-delta_j / 2), so that
    A^- = Gamma A Gamma + s2_w (I - Gamma^2) keeps the prior N(0, s2_w I) invariant, as eq. (2)
    does for a scalar gamma.
    """

    def __init__(self, dim: int, s2_w: float, s2: float, lr_delta: float = 0.1,
                 per_coordinate: bool = True, learn_gamma: bool = True,
                 learn_noise: bool = False, lr_noise: float = 0.01, delta0: float = 0.0):
        """
        Args:
            dim: Feature dimension m.
            s2_w: Prior weight variance sigma_w^2.
            s2: Initial observation noise variance sigma^2.
            lr_delta: SGD learning rate for every delta_j.
            per_coordinate: If False, all coordinates share one gamma (the paper's model).
            learn_gamma: If False, gamma stays at exp(-delta0 / 2).
            learn_noise: Also learn log sigma^2 by SGD on the log predictive density.
            lr_noise: SGD learning rate for log sigma^2.
            delta0: Initial delta for every coordinate (0.0 gives gamma = 1).
        """
        self.m = np.zeros(dim)
        self.A = s2_w * np.eye(dim)
        self.s2_w = s2_w
        self.log_s2 = np.log(s2)
        self.delta = np.full(dim if per_coordinate else 1, float(delta0))
        self.lr_delta, self.lr_noise = lr_delta, lr_noise
        self.learn_gamma, self.learn_noise = learn_gamma, learn_noise

    @property
    def s2(self) -> float:
        """Current observation noise variance."""
        return float(np.exp(self.log_s2))

    def gammas(self, dim: int) -> np.ndarray:
        """Forgetting coefficient of every coordinate, shape (dim,)."""
        g = np.exp(-0.5 * self.delta)
        return np.broadcast_to(g, (dim,)).copy()

    def step(self, phi: np.ndarray, y: float) -> float:
        """Predict y, update delta (and log sigma^2), then run the Kalman predict/update steps.

        Args:
            phi: Feature vector, shape (m,).
            y: Observed target.

        Returns:
            The log predictive density log p(y_n | y_{1:n-1}) evaluated before any update.
        """
        g = self.gammas(len(phi))
        psi = g * phi
        Apsi = self.A @ psi
        mean = psi @ self.m
        var = psi @ Apsi + self.s2_w * np.sum(phi ** 2 * (1 - g ** 2)) + self.s2
        r = y - mean
        logp = -0.5 * (np.log(2 * np.pi * var) + r ** 2 / var)
        c = 0.5 * (r ** 2 / var ** 2 - 1 / var)          # d log p / d var
        if self.learn_gamma:
            dmean = phi * self.m                           # d mean / d g_j
            dvar = 2 * phi * Apsi - 2 * self.s2_w * g * phi ** 2
            dg = r / var * dmean + c * dvar                # d log p / d g_j
            dd = dg * (-0.5 * g)                           # chain rule through g = exp(-delta / 2)
            if self.delta.size == 1:
                dd = np.array([dd.sum()])
            self.delta = np.maximum(0.0, self.delta + self.lr_delta * dd)
        if self.learn_noise:
            self.log_s2 += self.lr_noise * c * self.s2
        g = self.gammas(len(phi))
        m_pred = g * self.m
        A_pred = g[:, None] * self.A * g[None, :] + np.diag(self.s2_w * (1 - g ** 2))
        s = A_pred @ phi
        denom = self.s2 + phi @ s
        self.m = m_pred + s * (y - phi @ m_pred) / denom
        self.A = A_pred - np.outer(s, s) / denom
        return float(logp)


class BayesianForgettingClassifier:
    """Bayesian forgetting with a fixed gamma on natural parameters (App. D), for timing only."""

    def __init__(self, dim: int, num_classes: int, s2_w: float, s2: float, gamma: float = 0.999):
        """
        Args:
            dim: Feature dimension m.
            num_classes: Number of classes K.
            s2_w: Prior weight variance.
            s2: Variance of the approximate Gaussian likelihood.
            gamma: Forgetting factor of the geometric average with the prior.
        """
        self.L = np.eye(dim) / s2_w                 # precision Lambda
        self.l = np.zeros((dim, num_classes))       # precision times mean
        self.s2_w, self.s2, self.gamma = s2_w, s2, gamma

    def predict_mean(self, phi: np.ndarray) -> np.ndarray:
        """Predictive mean of the logits; needs a Cholesky solve, O(m^3) per call."""
        Lf = self.gamma * self.L + (1 - self.gamma) / self.s2_w * np.eye(len(phi))
        c = np.linalg.cholesky(Lf)
        z = np.linalg.solve(c.T, np.linalg.solve(c, phi))
        return (self.gamma * self.l).T @ z

    def update(self, phi: np.ndarray, y: int) -> None:
        """Forget towards the prior, then add the new example to the natural parameters."""
        self.L = self.gamma * self.L + (1 - self.gamma) / self.s2_w * np.eye(len(phi))
        self.l *= self.gamma
        self.L += np.outer(phi, phi) / self.s2
        self.l[:, y] += phi / self.s2
