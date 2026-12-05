import numpy as np

from kfoc.kalman import KalmanRegressor
from kfoc.w2 import (MixtureFilter, NoisyKalmanRegressor, regression_logp,
                     regression_stream, run_filter)


def test_logp_gradients_match_finite_differences():
    u, a, b, y = 0.7, 0.3, 0.9, -0.4
    gamma, s2, h = 0.93, 0.25, 1e-6
    _, dg, ds2, _, _ = regression_logp(u, a, b, y, gamma, s2)
    num_g = (regression_logp(u, a, b, y, gamma + h, s2)[0]
             - regression_logp(u, a, b, y, gamma - h, s2)[0]) / (2 * h)
    num_s = (regression_logp(u, a, b, y, gamma, s2 + h)[0]
             - regression_logp(u, a, b, y, gamma, s2 - h)[0]) / (2 * h)
    np.testing.assert_allclose(dg, num_g, rtol=1e-5)
    np.testing.assert_allclose(ds2, num_s, rtol=1e-5)


def test_fixed_filter_matches_repo_kalman_regressor():
    X, y, _, _ = regression_stream(200, 5, 0.25, 0.2, seed=3)
    ref = KalmanRegressor(5, s2_w=0.2, s2=0.25, delta0=0.2, lr_delta=0.1, learn_gamma=True)
    new = NoisyKalmanRegressor(5, s2_w=0.2, s2=0.25, delta0=0.2, lr_delta=0.1, learn_gamma=True)
    for x, t in zip(X, y):
        np.testing.assert_allclose(new.step(x, t)[0], ref.step(x, t), rtol=1e-9)
    np.testing.assert_allclose(new.gamma, ref.gamma, rtol=1e-9)


def test_gamma_one_is_batch_bayesian_regression():
    X, y, _, _ = regression_stream(60, 4, 0.5, 2.0, seed=1)
    kf = NoisyKalmanRegressor(4, s2_w=2.0, s2=0.5, learn_gamma=False)
    for x, t in zip(X, y):
        kf.step(x, t)
    A = np.linalg.inv(X.T @ X / 0.5 + np.eye(4) / 2.0)
    np.testing.assert_allclose(kf.A, A, atol=1e-8)
    np.testing.assert_allclose(kf.m, A @ X.T @ y / 0.5, atol=1e-8)


def test_learned_s2_moves_towards_truth():
    X, y, _, _ = regression_stream(3000, 10, 0.25, 0.1, seed=0)
    kf = NoisyKalmanRegressor(10, s2_w=0.1, s2=0.025, learn_gamma=False,
                              learn_s2=True, lr_eta=0.01)
    for x, t in zip(X, y):
        kf.step(x, t)
    assert 0.15 < kf.s2 < 0.4


def test_mixture_of_identical_filters_equals_one_filter():
    X, y, f, _ = regression_stream(100, 4, 0.25, 0.25, seed=2)
    one = NoisyKalmanRegressor(4, 0.25, 0.25, learn_gamma=False)
    mix = MixtureFilter([NoisyKalmanRegressor(4, 0.25, 0.25, learn_gamma=False) for _ in range(2)])
    r1, r2 = run_filter(one, X, y, f), run_filter(mix, X, y, f)
    np.testing.assert_allclose(r1["logp"], r2["logp"], atol=1e-9)
    np.testing.assert_allclose(mix.weights.sum(), 1.0)


def test_mixture_weight_follows_the_better_filter():
    X, y, f, _ = regression_stream(2000, 4, 0.25, 0.5, switch_every=400, seed=4)
    stat = NoisyKalmanRegressor(4, 0.5, 0.25, learn_gamma=False)
    fast = NoisyKalmanRegressor(4, 0.5, 0.25, delta0=0.5, learn_gamma=False)  # gamma < 1
    mix = MixtureFilter([stat, fast], share=0.01)
    run_filter(mix, X, y, f)
    assert 0.0 <= mix.weights[1] <= 1.0 and abs(mix.weights.sum() - 1.0) < 1e-12
    only_stat = run_filter(NoisyKalmanRegressor(4, 0.5, 0.25, learn_gamma=False), X, y, f)
    only_mix = run_filter(MixtureFilter([NoisyKalmanRegressor(4, 0.5, 0.25, learn_gamma=False),
                                         NoisyKalmanRegressor(4, 0.5, 0.25, delta0=0.5, learn_gamma=False)],
                                        share=0.01), X, y, f)
    assert only_mix["excess_mse"].mean() < only_stat["excess_mse"].mean()


def test_stream_changes_only_when_asked():
    _, _, _, ch0 = regression_stream(100, 3, 0.1, 1.0, seed=0)
    _, _, _, ch1 = regression_stream(100, 3, 0.1, 1.0, switch_every=25, seed=0)
    assert len(ch0) == 0 and list(ch1) == [25, 50, 75]
