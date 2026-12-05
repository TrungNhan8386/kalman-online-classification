"""Kalman filter regressor with one forgetting coefficient per weight coordinate (W1, issue #3).

The paper uses a single scalar gamma for every weight. This module generalises the
prediction step to a diagonal transition Gamma = diag(gamma_1, ..., gamma_m):

    m^- = Gamma m,        A^- = Gamma A Gamma + sigma_w^2 (I - Gamma^2),

which keeps the prior N(0, sigma_w^2 I) invariant, exactly as the scalar case does.
Each gamma_j = exp(-delta_j / 2) with delta_j >= 0. Three modes share the same code:

    "fixed"  gamma vector given by the user and never updated (grid / block oracle),
    "tied"   one learned delta shared by every coordinate (the paper's learned gamma),
    "coord"  one learned delta per coordinate (direction D1).

Notation follows ``kfoc.kalman``: phi features (m,), m mean (m,), A covariance (m, m),
s2_w prior variance sigma_w^2, s2 observation noise sigma^2.
"""
import numpy as np

MODES = ("fixed", "tied", "coord")


class DiagGammaKalmanRegressor:
    """Scalar-output Kalman filter with a diagonal transition and learned forgetting."""

    def __init__(self, dim: int, s2_w: float, s2: float, gamma=1.0, mode: str = "coord",
                 lr_delta: float = 0.1):
        """
        Args:
            dim: Feature dimension m.
            s2_w: Prior weight variance sigma_w^2.
            s2: Observation noise variance sigma^2.
            gamma: Initial forgetting coefficient, a scalar or an array of shape (m,).
            mode: "fixed", "tied" or "coord" (see the module docstring).
            lr_delta: SGD learning rate rho for delta (ignored when mode is "fixed").
        """
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}, got {mode}")
        g = np.broadcast_to(np.asarray(gamma, dtype=float), (dim,)).copy()
        if mode == "tied" and not np.allclose(g, g[0]):
            raise ValueError("mode 'tied' needs a single initial gamma")
        self.delta = -2.0 * np.log(g)
        self.m = np.zeros(dim)
        self.A = s2_w * np.eye(dim)
        self.s2_w, self.s2 = s2_w, s2
        self.mode, self.lr_delta = mode, lr_delta

    @property
    def gamma(self) -> np.ndarray:
        """Current forgetting coefficients, shape (m,)."""
        return np.exp(-0.5 * self.delta)

    def predictive(self, phi: np.ndarray, gamma: np.ndarray = None):
        """Moments of p(y_n | y_{1:n-1}) and their gradients with respect to gamma.

        Args:
            phi: Feature vector, shape (m,).
            gamma: Coefficients to evaluate at (defaults to the current ones).

        Returns:
            Tuple (mean, var, dmean, dvar) where dmean and dvar have shape (m,) and hold
            d(mean)/d(gamma_j) and d(var)/d(gamma_j).
        """
        g = self.gamma if gamma is None else gamma
        psi = g * phi                                  # Gamma phi
        A_psi = self.A @ psi
        mean = psi @ self.m
        var = psi @ A_psi + self.s2_w * (phi @ phi - psi @ psi) + self.s2
        dmean = phi * self.m
        dvar = 2.0 * phi * A_psi - 2.0 * self.s2_w * phi * psi
        return mean, var, dmean, dvar

    def log_predictive(self, phi: np.ndarray, y: float, gamma: np.ndarray = None) -> float:
        """log p(y_n | y_{1:n-1}) under the current posterior and the given gamma."""
        mean, var, _, _ = self.predictive(phi, gamma)
        return float(-0.5 * (np.log(2 * np.pi * var) + (y - mean) ** 2 / var))

    def grad_delta(self, phi: np.ndarray, y: float) -> np.ndarray:
        """Gradient of log p(y_n | y_{1:n-1}) with respect to every delta_j, shape (m,).

        Uses d log p / d gamma_j = r/v dmean_j + 1/2 (r^2/v^2 - 1/v) dvar_j with
        r = y - mean, v = var, and d gamma_j / d delta_j = -gamma_j / 2.
        """
        g = self.gamma
        mean, var, dmean, dvar = self.predictive(phi, g)
        r = y - mean
        dlogp_dg = r / var * dmean + 0.5 * dvar * (r * r / var ** 2 - 1.0 / var)
        return dlogp_dg * (-0.5 * g)

    def step(self, phi: np.ndarray, y: float):
        """Process one example: SGD step on delta, then Kalman predict and update.

        Args:
            phi: Feature vector, shape (m,).
            y: Observed target.

        Returns:
            Tuple (mean, logp): predictive mean and log predictive density, both computed
            before any update (prequential evaluation).
        """
        mean, var, _, _ = self.predictive(phi)
        logp = float(-0.5 * (np.log(2 * np.pi * var) + (y - mean) ** 2 / var))
        if self.mode != "fixed":
            grad = self.grad_delta(phi, y)
            if self.mode == "tied":
                grad = np.full_like(grad, grad.sum())   # chain rule through the shared delta
            self.delta = np.maximum(0.0, self.delta + self.lr_delta * grad)
        g = self.gamma
        m_pred = g * self.m
        A_pred = (g[:, None] * self.A) * g[None, :]
        A_pred[np.diag_indices_from(A_pred)] += self.s2_w * (1.0 - g * g)
        s = A_pred @ phi
        denom = self.s2 + phi @ s
        self.m = m_pred + s * (y - phi @ m_pred) / denom
        self.A = A_pred - np.outer(s, s) / denom
        return float(mean), logp


def partial_drift_regression(num_steps: int, dim: int, drift_frac: float, switch_every: int,
                             noise_var: float, s2_w_true: float = 1.0, seed: int = 0):
    """Linear-regression stream in which only a fraction of the weights change abruptly.

    The first ``round(drift_frac * dim)`` coordinates are redrawn from N(0, s2_w_true)
    every ``switch_every`` steps; the remaining coordinates keep their initial value for
    the whole stream. Features are N(0, I/dim), so the noiseless signal has variance
    about s2_w_true whatever the dimension.

    Args:
        num_steps: Stream length N.
        dim: Number of weights m.
        drift_frac: Fraction f of drifting coordinates, in [0, 1].
        switch_every: Period of the abrupt changes.
        noise_var: Variance of the observation noise.
        s2_w_true: Variance of the true weights.
        seed: Seed of the generator.

    Returns:
        Tuple (X, y, signal, drift_mask): features (N, m), targets (N,), noiseless
        targets (N,) and a boolean mask (m,) of the drifting coordinates.
    """
    rng = np.random.default_rng(seed)
    n_drift = int(round(drift_frac * dim))
    mask = np.zeros(dim, dtype=bool)
    mask[:n_drift] = True
    w = rng.normal(scale=np.sqrt(s2_w_true), size=dim)
    X = rng.normal(scale=1.0 / np.sqrt(dim), size=(num_steps, dim))
    signal = np.empty(num_steps)
    for t in range(num_steps):
        if t > 0 and t % switch_every == 0 and n_drift:
            w[mask] = rng.normal(scale=np.sqrt(s2_w_true), size=n_drift)
        signal[t] = X[t] @ w
    y = signal + rng.normal(scale=np.sqrt(noise_var), size=num_steps)
    return X, y, signal, mask
