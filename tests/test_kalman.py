import numpy as np

from kfoc.kalman import KalmanClassifier, KalmanRegressor


def test_gamma_one_matches_batch_bayesian_linear_regression():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(50, 4))
    y = X @ rng.normal(size=4) + 0.1 * rng.normal(size=50)
    kf = KalmanRegressor(4, s2_w=2.0, s2=0.5, learn_gamma=False)
    for x, t in zip(X, y):
        kf.step(x, t)
    A = np.linalg.inv(X.T @ X / 0.5 + np.eye(4) / 2.0)
    np.testing.assert_allclose(kf.A, A, atol=1e-8)
    np.testing.assert_allclose(kf.m, A @ X.T @ y / 0.5, atol=1e-8)


def test_classifier_delta_gradient_matches_finite_difference():
    rng = np.random.default_rng(1)
    kf = KalmanClassifier(6, 4, s2_w=1.0, s2=0.3, gamma_init=0.95, lr_gamma=1.0, num_samples=200)
    for _ in range(20):
        kf._transition()
        kf._update(rng.normal(size=6), int(rng.integers(4)))
    phi, y = rng.normal(size=6), 2

    def mc_logp(delta, seed):
        kf.delta = delta
        kf.rng = np.random.default_rng(seed)
        mu, s, _, _, _ = kf._logit_moments(phi[None], kf.gamma)
        eps = kf.rng.standard_normal((kf.S, mu.shape[1]))
        z = mu[0] + s[0] * eps
        z = z - z.max(axis=1, keepdims=True)
        p = np.exp(z[:, y]) / np.exp(z).sum(axis=1)
        return np.log(p.mean())

    d0, h = 1.0, 1e-6
    numeric = (mc_logp(d0 + h, 7) - mc_logp(d0 - h, 7)) / (2 * h)
    kf.delta, kf.rng = d0, np.random.default_rng(7)
    kf._sgd_step(phi, y, update_gamma=True)
    analytic = kf.delta - d0
    np.testing.assert_allclose(analytic, numeric, rtol=1e-4)


def test_learned_gamma_drops_at_change_point():
    kf = KalmanRegressor(1, s2_w=0.01, s2=0.05, lr_delta=1.0, shrink_mean=False)
    phi = np.ones(1)
    for _ in range(300):
        kf.step(phi, 1.0)
    before = kf.gamma
    for _ in range(5):
        kf.step(phi, 0.2)
    assert kf.gamma < before


def test_alpha_gradient_matches_finite_difference():
    rng = np.random.default_rng(2)
    kf = KalmanClassifier(5, 3, s2_w=1.0, s2=0.3, learn_gamma=False, lr_alpha=1.0, num_samples=100)
    for _ in range(10):
        kf._update(rng.normal(size=5), int(rng.integers(3)))
    phi, y = rng.normal(size=5), 1

    def mc_logp(log_alpha, seed):
        kf.log_alpha, kf.rng = log_alpha, np.random.default_rng(seed)
        mu, s, _, _, _ = kf._logit_moments(phi[None], kf.gamma)
        z = kf.alpha * (mu[0] + s[0] * kf.rng.standard_normal((kf.S, 3)))
        z = z - z.max(axis=1, keepdims=True)
        return np.log((np.exp(z[:, y]) / np.exp(z).sum(axis=1)).mean())

    h = 1e-6
    numeric = (mc_logp(0.3 + h, 3) - mc_logp(0.3 - h, 3)) / (2 * h)
    kf.log_alpha, kf.rng = 0.3, np.random.default_rng(3)
    kf._sgd_step(phi, y, update_gamma=False)
    np.testing.assert_allclose(kf.log_alpha - 0.3, numeric, rtol=1e-4)
