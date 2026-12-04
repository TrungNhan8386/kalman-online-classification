"""Building blocks for the W2 experiments (does a learned gamma really return to 1?).

The paper argues that the learned-gamma variant can fall back to gamma = 1 when the data
do not change. The team's critique (research/critique.md, H2/H3) argues that one-sample SGD
noise, the projection delta >= 0 and an under-estimated noise variance sigma^2 keep gamma
below 1 instead. This module provides what is needed to test that on regression data:

* ``regression_stream``: linear-Gaussian data, stationary or with abrupt weight changes.
* ``NoisyKalmanRegressor``: Kalman regressor with a learned gamma and, optionally, a
  learned observation variance sigma^2 (fix (a) of issue #4).
* ``MixtureFilter``: Bayesian mixture of several filters, weighted by their one-step
  predictive densities p(y_n | y_{1:n-1}) (fix (b) of issue #4).

Notation follows src/kfoc/kalman.py: gamma = exp(-delta / 2) with delta >= 0, s2 = sigma^2,
s2_w = prior weight variance, ``u = phi^T m`` and ``a = phi^T A phi``, ``b = s2_w |phi|^2``.
"""
import numpy as np


def regression_stream(n: int, dim: int, s2_true: float, s2_w: float,
                      switch_every: int = None, seed: int = 0):
    """Generate a linear-Gaussian regression stream.

    The weights are drawn from the prior N(0, s2_w I), so a filter with the right sigma^2
    and sigma_w^2 is exactly well specified. With ``switch_every`` the weights are redrawn
    from the prior every that many steps (abrupt drift); otherwise they never change.

    Args:
        n: Number of examples.
        dim: Feature dimension m.
        s2_true: True observation noise variance.
        s2_w: Prior (and true) weight variance.
        switch_every: Period of abrupt weight changes, or None for stationary data.
        seed: Seed of the generator.

    Returns:
        Features (n, m), noisy targets (n,), noiseless targets (n,) and the step indices
        at which the weights changed (empty when stationary).
    """
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, dim))
    w = rng.normal(size=dim) * np.sqrt(s2_w)
    f = np.empty(n)
    changes = []
    for t in range(n):
        if switch_every and t > 0 and t % switch_every == 0:
            w = rng.normal(size=dim) * np.sqrt(s2_w)
            changes.append(t)
        f[t] = X[t] @ w
    y = f + rng.normal(size=n) * np.sqrt(s2_true)
    return X, y, f, np.array(changes, dtype=int)


def regression_logp(u: float, a: float, b: float, y: float, gamma: float, s2: float):
    """Log predictive density of y and its derivatives with respect to gamma and sigma^2.

    The predictive is N(gamma * u, v) with v = gamma^2 a + (1 - gamma^2) b + s2.

    Args:
        u: phi^T m, the posterior-mean prediction before the transition.
        a: phi^T A phi, the posterior variance along phi before the transition.
        b: s2_w |phi|^2, the prior variance along phi.
        y: Observed target.
        gamma: Forgetting coefficient.
        s2: Observation noise variance.

    Returns:
        (log p, d log p / d gamma, d log p / d s2, predictive mean, predictive variance).
    """
    mean = gamma * u
    var = gamma ** 2 * a + (1.0 - gamma ** 2) * b + s2
    r = y - mean
    logp = -0.5 * (np.log(2.0 * np.pi * var) + r * r / var)
    common = 0.5 * (r * r / var ** 2 - 1.0 / var)
    dgamma = r * u / var + 2.0 * gamma * (a - b) * common
    ds2 = common
    return logp, dgamma, ds2, mean, var


class NoisyKalmanRegressor:
    """Scalar-output Kalman filter whose gamma (and optionally sigma^2) is learned online.

    One prequential step: evaluate the predictive density of the new target, take one SGD
    step on delta (and on log sigma^2 when ``learn_s2``), then run the Kalman prediction
    and update with the new values. With ``learn_gamma=False`` and ``learn_s2=False`` this
    is online Bayesian linear regression (gamma = 1) or a fixed-gamma filter.
    """

    def __init__(self, dim: int, s2_w: float, s2: float, delta0: float = 0.0,
                 lr_delta: float = 0.1, learn_gamma: bool = True,
                 learn_s2: bool = False, lr_eta: float = 0.01,
                 s2_bounds=(1e-4, 1e2)):
        """
        Args:
            dim: Feature dimension m.
            s2_w: Prior weight variance sigma_w^2.
            s2: Initial observation noise variance sigma^2.
            delta0: Initial delta (0 gives gamma = 1).
            lr_delta: SGD learning rate rho for delta.
            learn_gamma: If False, gamma stays at exp(-delta0 / 2).
            learn_s2: If True, also learn eta = log sigma^2 by SGD on log p.
            lr_eta: SGD learning rate for eta.
            s2_bounds: Interval to which sigma^2 is clipped when learned.
        """
        self.m = np.zeros(dim)
        self.A = s2_w * np.eye(dim)
        self.s2_w = s2_w
        self.delta, self.lr_delta, self.learn_gamma = delta0, lr_delta, learn_gamma
        self.eta, self.lr_eta, self.learn_s2 = float(np.log(s2)), lr_eta, learn_s2
        self.eta_bounds = (float(np.log(s2_bounds[0])), float(np.log(s2_bounds[1])))

    @property
    def gamma(self) -> float:
        """Current forgetting coefficient gamma = exp(-delta / 2)."""
        return float(np.exp(-0.5 * self.delta))

    @property
    def s2(self) -> float:
        """Current observation noise variance sigma^2 = exp(eta)."""
        return float(np.exp(self.eta))

    def step(self, phi: np.ndarray, y: float):
        """Process one example (test, then train).

        Args:
            phi: Feature vector, shape (m,).
            y: Observed target.

        Returns:
            (log predictive density, predictive mean, predictive variance), all evaluated
            before the filter has seen y.
        """
        g, s2 = self.gamma, self.s2
        u = phi @ self.m
        a = phi @ self.A @ phi
        b = self.s2_w * (phi @ phi)
        logp, dg, ds2, mean, var = regression_logp(u, a, b, y, g, s2)
        if self.learn_gamma:
            self.delta = max(0.0, self.delta + self.lr_delta * dg * (-0.5 * g))
            g = self.gamma
        if self.learn_s2:
            eta = self.eta + self.lr_eta * ds2 * s2
            self.eta = float(np.clip(eta, *self.eta_bounds))
            s2 = self.s2
        m_pred = g * self.m
        A_pred = g ** 2 * self.A + (1.0 - g ** 2) * self.s2_w * np.eye(len(phi))
        s = A_pred @ phi
        denom = s2 + phi @ s
        self.m = m_pred + s * (y - phi @ m_pred) / denom
        self.A = A_pred - np.outer(s, s) / denom
        return float(logp), float(mean), float(var)


class MixtureFilter:
    """Bayesian mixture of Kalman filters weighted by their predictive densities.

    The weight of filter i is proportional to its past one-step predictive densities,
    pi_i(n) ~ pi_i(n-1) p_i(y_{n-1} | y_{1:n-2}). The mixture predictive mean is the
    weighted mean and the mixture log density is log sum_i pi_i p_i. A small ``share``
    (fixed-share mixing) lets the weights move back to a filter that was ruled out.
    """

    def __init__(self, filters, share: float = 0.0):
        """
        Args:
            filters: Filters with a ``step(phi, y)`` method returning (logp, mean, var).
            share: Fixed-share rate in [0, 1); 0 is the plain Bayesian mixture.
        """
        self.filters = list(filters)
        self.share = share
        self.logw = np.full(len(self.filters), -np.log(len(self.filters)))

    @property
    def weights(self) -> np.ndarray:
        """Current mixture weights, summing to one."""
        w = np.exp(self.logw - self.logw.max())
        return w / w.sum()

    @property
    def gamma(self) -> float:
        """Weighted mean of the component gammas (for plotting)."""
        return float(np.dot(self.weights, [f.gamma for f in self.filters]))

    def step(self, phi: np.ndarray, y: float):
        """Process one example; same return convention as ``NoisyKalmanRegressor.step``."""
        w = self.weights
        out = [f.step(phi, y) for f in self.filters]
        logps = np.array([o[0] for o in out])
        means = np.array([o[1] for o in out])
        variances = np.array([o[2] for o in out])
        mix_mean = float(w @ means)
        mix_var = float(w @ (variances + means ** 2) - mix_mean ** 2)
        a = self.logw + logps
        mix_logp = float(a.max() + np.log(np.exp(a - a.max()).sum()))
        post = np.exp(a - mix_logp)
        post = (1.0 - self.share) * post + self.share / len(self.filters)
        self.logw = np.log(np.maximum(post, 1e-300))
        return mix_logp, mix_mean, mix_var


def run_filter(filt, X: np.ndarray, y: np.ndarray, f: np.ndarray) -> dict:
    """Run a filter prequentially over a stream and collect per-step curves.

    Args:
        filt: A ``NoisyKalmanRegressor`` or ``MixtureFilter``.
        X: Features, shape (n, m).
        y: Noisy targets, shape (n,).
        f: Noiseless targets, shape (n,).

    Returns:
        Dict with per-step ``excess_mse`` (squared error of the predictive mean against the
        noiseless target), ``logp``, ``gamma`` and ``s2`` (nan when not available).
    """
    n = len(y)
    out = {k: np.empty(n) for k in ("excess_mse", "logp", "gamma", "s2")}
    for t in range(n):
        logp, mean, _ = filt.step(X[t], y[t])
        out["excess_mse"][t] = (mean - f[t]) ** 2
        out["logp"][t] = logp
        out["gamma"][t] = filt.gamma
        out["s2"][t] = getattr(filt, "s2", np.nan)
    return out
