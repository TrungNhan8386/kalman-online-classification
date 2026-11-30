import numpy as np

from kfoc.kalman import KalmanRegressor
from kfoc.structured import BayesianForgettingClassifier, StructuredKalmanRegressor


def _stream(n=200, d=6, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, d))
    w = rng.normal(size=d)
    y = X @ w + 0.3 * rng.normal(size=n)
    y[n // 2:] += 2.0                       # a shift, so gamma actually moves
    return X, y


def test_shared_gamma_matches_paper_regressor():
    X, y = _stream()
    a = KalmanRegressor(6, s2_w=1.0, s2=0.1, lr_delta=0.05)
    b = StructuredKalmanRegressor(6, s2_w=1.0, s2=0.1, lr_delta=0.05, per_coordinate=False)
    for x, t in zip(X, y):
        assert np.isclose(a.step(x, t), b.step(x, t))
    np.testing.assert_allclose(a.m, b.m, atol=1e-10)
    np.testing.assert_allclose(a.A, b.A, atol=1e-10)


def _logp(model, phi, y, delta, log_s2):
    m = StructuredKalmanRegressor(len(phi), model.s2_w, 1.0, learn_gamma=False)
    m.m, m.A, m.delta, m.log_s2 = model.m.copy(), model.A.copy(), delta.copy(), log_s2
    return m.step(phi, y)


def test_per_coordinate_and_noise_gradients_match_finite_differences():
    X, y = _stream(n=60)
    model = StructuredKalmanRegressor(6, s2_w=1.0, s2=0.1, lr_delta=1.0, learn_gamma=False)
    for x, t in zip(X[:-1], y[:-1]):
        model.step(x, t)
    phi, t = X[-1], y[-1]
    delta0, ls0, h = np.linspace(0.1, 0.6, 6), model.log_s2, 1e-6
    num_d = np.array([(_logp(model, phi, t, delta0 + h * e, ls0) - _logp(model, phi, t, delta0 - h * e, ls0)) / (2 * h)
                      for e in np.eye(6)])
    num_s = (_logp(model, phi, t, delta0, ls0 + h) - _logp(model, phi, t, delta0, ls0 - h)) / (2 * h)

    probe = StructuredKalmanRegressor(6, 1.0, 1.0, lr_delta=1.0, learn_noise=True, lr_noise=1.0)
    probe.m, probe.A, probe.delta, probe.log_s2 = model.m.copy(), model.A.copy(), delta0.copy(), ls0
    probe.step(phi, t)
    np.testing.assert_allclose(probe.delta - delta0, num_d, rtol=1e-4, atol=1e-9)
    assert np.isclose(probe.log_s2 - ls0, num_s, rtol=1e-4)


def test_bayesian_forgetting_mean_matches_kalman_at_gamma_one():
    rng = np.random.default_rng(3)
    bf = BayesianForgettingClassifier(5, 3, s2_w=2.0, s2=0.5, gamma=1.0)
    X, Y = rng.normal(size=(30, 5)), rng.integers(3, size=30)
    for x, c in zip(X, Y):
        bf.update(x, int(c))
    T = np.eye(3)[Y]
    A = np.linalg.inv(X.T @ X / 0.5 + np.eye(5) / 2.0)
    phi = rng.normal(size=5)
    np.testing.assert_allclose(bf.predict_mean(phi), (A @ X.T @ T / 0.5).T @ phi, atol=1e-8)
