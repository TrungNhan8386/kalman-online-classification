"""Kalman filter online learners from Titsias et al., "Kalman Filter for Online
Classification of Non-Stationary Data" (ICLR 2024).

Notation (shared with the deck):
    phi     feature vector of the current example, shape (m,)
    M, A    posterior mean (m, K) and shared covariance (m, m) of the readout weights
    gamma   forgetting coefficient, parametrised as gamma = exp(-delta / 2), delta >= 0
    s2_w    prior variance of every weight (sigma_w^2)
    s2      observation noise variance of the Gaussian likelihood (sigma^2)
"""
import numpy as np
from scipy.linalg.blas import dger


def _log_softmax(z: np.ndarray) -> np.ndarray:
    """Numerically stable log-softmax over the last axis."""
    z = z - z.max(axis=-1, keepdims=True)
    return z - np.log(np.exp(z).sum(axis=-1, keepdims=True))


class KalmanRegressor:
    """Scalar-output Kalman filter with a learned forgetting coefficient (Sec. 2 and App. B).

    With ``shrink_mean=False`` the prediction step keeps the previous mean
    (m^- = m_{n-1}) instead of shrinking it towards zero, as the paper does for the
    time-series example of App. E.
    """

    def __init__(self, dim: int, s2_w: float, s2: float, delta0: float = 0.0,
                 lr_delta: float = 1.0, learn_gamma: bool = True, shrink_mean: bool = True):
        """
        Args:
            dim: Feature dimension m.
            s2_w: Prior weight variance sigma_w^2.
            s2: Observation noise variance sigma^2.
            delta0: Initial delta (0.0 gives gamma = 1).
            lr_delta: SGD learning rate rho for delta.
            learn_gamma: If False, gamma stays at exp(-delta0 / 2).
            shrink_mean: If True use m^- = gamma * m_{n-1} (eq. 3), else m^- = m_{n-1}.
        """
        self.m = np.zeros(dim)
        self.A = s2_w * np.eye(dim)
        self.s2_w, self.s2 = s2_w, s2
        self.delta, self.lr_delta = delta0, lr_delta
        self.learn_gamma, self.shrink_mean = learn_gamma, shrink_mean

    @property
    def gamma(self) -> float:
        """Current forgetting coefficient gamma = exp(-delta / 2)."""
        return float(np.exp(-0.5 * self.delta))

    def _predictive(self, phi: np.ndarray, gamma: float):
        """Mean, variance and d(mean)/d(gamma), d(var)/d(gamma) of p(y_n | y_{1:n-1}) (eq. 5)."""
        u = phi @ self.m
        a = phi @ self.A @ phi
        b = self.s2_w * (phi @ phi)
        mean = gamma * u if self.shrink_mean else u
        var = gamma ** 2 * a + (1 - gamma ** 2) * b + self.s2
        dmean = u if self.shrink_mean else 0.0
        dvar = 2 * gamma * (a - b)
        return mean, var, dmean, dvar

    def predict(self, phi: np.ndarray):
        """Return the predictive mean and variance of the next target given features phi."""
        mean, var, _, _ = self._predictive(phi, self.gamma)
        return mean, var

    def step(self, phi: np.ndarray, y: float) -> float:
        """Process one example: update delta (eq. 12), then run the Kalman predict/update steps.

        Args:
            phi: Feature vector, shape (m,).
            y: Observed target.

        Returns:
            The log predictive density log p(y_n | y_{1:n-1}) evaluated before the update.
        """
        g = self.gamma
        mean, var, dmean, dvar = self._predictive(phi, g)
        logp = -0.5 * (np.log(2 * np.pi * var) + (y - mean) ** 2 / var)
        if self.learn_gamma:
            dlogp_dg = (y - mean) / var * dmean + 0.5 * dvar * ((y - mean) ** 2 / var ** 2 - 1 / var)
            self.delta = max(0.0, self.delta + self.lr_delta * dlogp_dg * (-0.5 * g))
            g = self.gamma
        m_pred = g * self.m if self.shrink_mean else self.m
        A_pred = g ** 2 * self.A + (1 - g ** 2) * self.s2_w * np.eye(len(phi))
        s = A_pred @ phi
        denom = self.s2 + phi @ s
        self.m = m_pred + s * (y - phi @ m_pred) / denom
        self.A = A_pred - np.outer(s, s) / denom
        return float(logp)


class KalmanClassifier:
    """Multi-class Kalman filter readout with a shared covariance (Sec. 2.1, Algorithm 1).

    The one-hot label is explained by K independent Gaussians (approximate likelihood),
    which keeps the Kalman recursion exact and O(Km + m^2) per example. Class
    probabilities and the gradients for gamma and the calibration parameter alpha combine
    the Gaussian posterior over the logits with the exact softmax through Monte Carlo
    (eqs. 10 and 13).
    """

    def __init__(self, dim: int, num_classes: int, s2_w: float, s2: float,
                 gamma_init: float = 1.0, lr_gamma: float = 0.01, learn_gamma: bool = True,
                 lr_alpha: float = 0.0, num_samples: int = 50, seed: int = 0):
        """
        Args:
            dim: Feature dimension m.
            num_classes: Number of classes K.
            s2_w: Prior weight variance sigma_w^2.
            s2: Variance of the approximate Gaussian likelihood sigma^2.
            gamma_init: Initial forgetting coefficient (fixed value when learn_gamma is False).
            lr_gamma: SGD learning rate for delta.
            learn_gamma: Whether to learn gamma online (eq. 8).
            lr_alpha: SGD learning rate for the log of the calibration parameter alpha
                (App. C, eq. 13); 0 keeps alpha = 1, i.e. no calibration.
            num_samples: Monte Carlo samples S.
            seed: Seed of the Monte Carlo noise.
        """
        # Fortran order lets the BLAS rank-1 updates (dger) work in place.
        self.M = np.zeros((dim, num_classes), order="F")
        self.A = np.asfortranarray(s2_w * np.eye(dim))
        self.s2_w, self.s2 = s2_w, s2
        self.delta = -2.0 * np.log(gamma_init)
        self.lr_gamma, self.learn_gamma = lr_gamma, learn_gamma
        self.log_alpha, self.lr_alpha = 0.0, lr_alpha
        self.S = num_samples
        self.rng = np.random.default_rng(seed)

    @property
    def gamma(self) -> float:
        """Current forgetting coefficient gamma = exp(-delta / 2)."""
        return float(np.exp(-0.5 * self.delta))

    @property
    def alpha(self) -> float:
        """Current calibration parameter alpha > 0 that rescales the logits."""
        return float(np.exp(self.log_alpha))

    def _logit_moments(self, Phi: np.ndarray, gamma: float):
        """Mean (B, K) and std (B,) of the Gaussian over logits under q(W_n | y_{1:n-1})."""
        U = Phi @ self.M
        a = ((Phi @ self.A) * Phi).sum(axis=1)
        b = self.s2_w * (Phi * Phi).sum(axis=1)
        var = gamma ** 2 * a + (1 - gamma ** 2) * b
        return gamma * U, np.sqrt(np.maximum(var, 1e-12)), U, a, b

    def predict_proba(self, Phi: np.ndarray) -> np.ndarray:
        """Monte Carlo predictive class probabilities for a batch of features (eq. 13).

        Args:
            Phi: Features, shape (B, m). The transition to the next step is applied
                with the current gamma, as in the prediction step (eq. 6).

        Returns:
            Probabilities of shape (B, K).
        """
        mu, s, _, _, _ = self._logit_moments(np.atleast_2d(Phi), self.gamma)
        eps = self.rng.standard_normal((self.S,) + mu.shape)
        logp = _log_softmax(self.alpha * (mu[None] + s[None, :, None] * eps))
        return np.exp(logp).mean(axis=0)

    def _sgd_step(self, phi: np.ndarray, y: int, update_gamma: bool) -> None:
        """SGD ascent on the Monte Carlo log predictive probability (eqs. 8-10, 13).

        Updates delta (when ``update_gamma``) and log(alpha) (when lr_alpha > 0) using the
        same Monte Carlo samples; the posterior up to the previous step is held constant.
        """
        g, al = self.gamma, self.alpha
        mu, s, U, a, b = self._logit_moments(phi[None], g)
        mu, s, u, a, b = mu[0], s[0], U[0], a[0], b[0]
        eps = self.rng.standard_normal((self.S, len(mu)))
        f = mu + s * eps                     # logits before calibration, one row per sample
        P = np.exp(_log_softmax(al * f))
        w = P[:, y] / P[:, y].sum()
        G = -P
        G[:, y] += 1.0
        G *= w[:, None]                      # d log p / d z_s for every sample, z_s = alpha * f_s
        if update_gamma:
            dgamma = al * ((G.sum(axis=0) @ u) + (G * eps).sum() * g * (a - b) / s)
            self.delta = max(0.0, self.delta + self.lr_gamma * dgamma * (-0.5 * g))
        if self.lr_alpha > 0:
            self.log_alpha += self.lr_alpha * al * (G * f).sum()

    def _transition(self) -> None:
        """Kalman prediction step (eq. 6) with the current gamma."""
        g = self.gamma
        if g == 1.0:
            return
        self.M *= g
        self.A *= g ** 2
        self.A[np.diag_indices_from(self.A)] += (1 - g ** 2) * self.s2_w

    def _update(self, phi: np.ndarray, y: int) -> None:
        """Kalman update step (eq. 7) with a one-hot target for class y."""
        s = self.A @ phi
        denom = self.s2 + phi @ s
        resid = -(phi @ self.M)
        resid[y] += 1.0
        self.M = dger(1.0, s, resid / denom, a=self.M, overwrite_a=True)
        self.A = dger(-1.0 / denom, s, s, a=self.A, overwrite_a=True)

    def update_chunk(self, Phi: np.ndarray, Y: np.ndarray, always_markov: bool = True) -> None:
        """Run the Kalman recursion sequentially over a chunk (App. F.2).

        Args:
            Phi: Features of the chunk, shape (B, m).
            Y: Integer labels, shape (B,).
            always_markov: If True apply the transition (and the gamma update) before every
                example ("Always Markov"); otherwise only before the last example of the
                chunk ("Last Step Markov"). Alpha is updated on every example.
        """
        last = len(Y) - 1
        for i, (phi, y) in enumerate(zip(Phi, Y)):
            transition = always_markov or i == last
            update_gamma = self.learn_gamma and transition
            if update_gamma or self.lr_alpha > 0:
                self._sgd_step(phi, int(y), update_gamma)
            if transition:
                self._transition()
            self._update(phi, int(y))
