"""Baselines for the cost comparison W3 (issue #5).

``BayesianForgettingClassifier`` is the team's implementation of Bayesian forgetting
(Kurle et al., ICLR 2020) for the same Gaussian-likelihood linear readout as the Kalman
classifier. The paper under study does not analyse this baseline; it is used here only to
measure, on the same problem, the cost of a forgetting rule written in precision form.

Forgetting tempers the posterior towards the prior, q_n^- ∝ q_{n-1}^gamma p_0^(1-gamma). For
Gaussians in natural parameters (precision Lam, shift H = Lam M):

    Lam^- = gamma Lam + (1 - gamma) Lam_0,   H^- = gamma H,   Lam_0 = I / sigma_w^2,

then the observation adds phi phi^T / sigma^2 to Lam and phi e_y^T / sigma^2 to H.
The predictive mean and variance need Lam^{-1}, and Lam^- is not a low-rank change of
the previous precision, so the direct implementation refactorises it (Cholesky, O(m^3))
at every step. The Kalman filter instead propagates the covariance with rank-one
updates in O(Km + m^2).
"""
import numpy as np
from scipy.linalg import cho_factor, cho_solve

from kfoc.kalman import _log_softmax


class BayesianForgettingClassifier:
    """Linear readout with Bayesian forgetting in precision form (O(m^3) per example)."""

    def __init__(self, dim: int, num_classes: int, s2_w: float, s2: float, gamma: float = 0.999):
        """
        Args:
            dim: Feature dimension m.
            num_classes: Number of classes K.
            s2_w: Prior weight variance sigma_w^2.
            s2: Variance of the Gaussian likelihood sigma^2.
            gamma: Forgetting factor in (0, 1].
        """
        self.Lam = np.eye(dim) / s2_w
        self.H = np.zeros((dim, num_classes))
        self.s2_w, self.s2, self.gamma = s2_w, s2, gamma

    def _forget(self) -> None:
        """Temper the current posterior towards the prior."""
        g = self.gamma
        self.Lam *= g
        self.Lam[np.diag_indices_from(self.Lam)] += (1 - g) / self.s2_w
        self.H *= g

    def predict_proba(self, Phi: np.ndarray) -> np.ndarray:
        """Class probabilities from the posterior mean logits (one Cholesky factorisation).

        Args:
            Phi: Features, shape (B, m).

        Returns:
            Probabilities of shape (B, K).
        """
        c = cho_factor(self.Lam)
        M = cho_solve(c, self.H)
        return np.exp(_log_softmax(np.atleast_2d(Phi) @ M))

    def step(self, phi: np.ndarray, y: int) -> float:
        """Forget, compute the predictive variance of the logits, then absorb one example.

        Args:
            phi: Feature vector, shape (m,).
            y: Integer label.

        Returns:
            Predictive variance phi^T Lam^{-1} phi of the logits (forces the O(m^3) solve
            that any prediction from this posterior needs).
        """
        self._forget()
        c = cho_factor(self.Lam)
        var = float(phi @ cho_solve(c, phi))
        self.Lam += np.outer(phi, phi) / self.s2
        self.H[:, y] += phi / self.s2
        return var


class LinearSGDPerExample:
    """Softmax linear readout updated by one SGD step per example (O(Km))."""

    def __init__(self, dim: int, num_classes: int, lr: float = 0.1):
        """
        Args:
            dim: Feature dimension m.
            num_classes: Number of classes K.
            lr: SGD learning rate.
        """
        self.W = np.zeros((dim, num_classes))
        self.lr = lr

    def step(self, phi: np.ndarray, y: int) -> None:
        """One cross-entropy SGD step on a single example."""
        p = np.exp(_log_softmax(phi @ self.W))
        p[y] -= 1.0
        self.W -= self.lr * np.outer(phi, p)
