import numpy as np

from kfoc.kalman import KalmanRegressor
from kfoc.percoord import DiagGammaKalmanRegressor, partial_drift_regression


def _warm_filter(rng, dim=5, gamma=0.9):
    kf = DiagGammaKalmanRegressor(dim, s2_w=1.3, s2=0.2, gamma=gamma, mode="fixed")
    for _ in range(30):
        kf.step(rng.normal(size=dim), float(rng.normal()))
    return kf


def test_grad_delta_matches_finite_difference():
    rng = np.random.default_rng(0)
    kf = _warm_filter(rng)
    kf.delta = rng.uniform(0.05, 0.5, size=5)
    phi, y = rng.normal(size=5), 0.7
    analytic = kf.grad_delta(phi, y)
    h = 1e-6
    numeric = np.zeros(5)
    for j in range(5):
        d = kf.delta.copy()
        dp, dm = d.copy(), d.copy()
        dp[j] += h
        dm[j] -= h
        numeric[j] = (kf.log_predictive(phi, y, np.exp(-0.5 * dp))
                      - kf.log_predictive(phi, y, np.exp(-0.5 * dm))) / (2 * h)
    np.testing.assert_allclose(analytic, numeric, rtol=1e-5, atol=1e-8)


def test_tied_mode_matches_scalar_learned_gamma():
    rng = np.random.default_rng(1)
    X = rng.normal(size=(200, 4))
    y = X @ rng.normal(size=4) + 0.3 * rng.normal(size=200)
    ref = KalmanRegressor(4, s2_w=1.0, s2=0.1, lr_delta=0.05)
    kf = DiagGammaKalmanRegressor(4, s2_w=1.0, s2=0.1, gamma=1.0, mode="tied", lr_delta=0.05)
    for x, t in zip(X, y):
        lp_ref = ref.step(x, t)
        _, lp = kf.step(x, t)
        assert np.isclose(lp, lp_ref, rtol=1e-6)
    np.testing.assert_allclose(kf.gamma, ref.gamma, rtol=1e-6)
    np.testing.assert_allclose(kf.m, ref.m, atol=1e-6)
    np.testing.assert_allclose(kf.A, ref.A, atol=1e-6)


def test_diagonal_transition_keeps_prior_invariant():
    kf = DiagGammaKalmanRegressor(3, s2_w=2.0, s2=0.1, gamma=[1.0, 0.5, 0.9], mode="fixed")
    # Without data the posterior is the prior; one predict step must leave it unchanged.
    mean, var, _, _ = kf.predictive(np.array([1.0, -2.0, 0.5]))
    assert mean == 0.0
    assert np.isclose(var, 2.0 * (1 + 4 + 0.25) + 0.1)


def test_partial_drift_only_moves_masked_coordinates():
    X, y, signal, mask = partial_drift_regression(2000, 10, 0.3, 500, 0.1, seed=0)
    assert mask.sum() == 3
    # Recover the weights of the first and last segment by least squares on the signal.
    w0 = np.linalg.lstsq(X[:500], signal[:500], rcond=None)[0]
    w3 = np.linalg.lstsq(X[1500:], signal[1500:], rcond=None)[0]
    np.testing.assert_allclose(w0[~mask], w3[~mask], atol=1e-8)
    assert np.all(np.abs(w0[mask] - w3[mask]) > 1e-6)


def test_partial_shift_stream_layout():
    from kfoc.data import partial_shift_stream

    labels = np.repeat(np.arange(100), 20)
    order, stable = partial_shift_stream(labels, 5, seed=0)
    assert sorted(order.tolist()) == list(range(len(labels)))
    np.testing.assert_array_equal(stable, labels[order] % 2 == 0)
    segs = np.array_split(labels[order], 5)
    for t, seg in enumerate(segs):
        new = np.unique(seg[seg % 2 == 1])
        np.testing.assert_array_equal(new, np.arange(1 + 20 * t, 20 * (t + 1), 2))
        assert len(np.unique(seg[seg % 2 == 0])) == 50   # every stable class in every task

