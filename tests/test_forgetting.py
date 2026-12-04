import numpy as np

def test_bayesian_forgetting_with_gamma_one_matches_kalman():
    from kfoc.forgetting import BayesianForgettingClassifier
    from kfoc.kalman import KalmanClassifier

    rng = np.random.default_rng(3)
    bf = BayesianForgettingClassifier(6, 4, s2_w=0.5, s2=0.2, gamma=1.0)
    kf = KalmanClassifier(6, 4, s2_w=0.5, s2=0.2, gamma_init=1.0, learn_gamma=False)
    for _ in range(40):
        phi, y = rng.normal(size=6), int(rng.integers(4))
        var = bf.step(phi, y)
        assert np.isclose(var, phi @ kf.A @ phi)
        kf.update_chunk(phi[None], np.array([y]))
    np.testing.assert_allclose(np.linalg.inv(bf.Lam), kf.A, atol=1e-10)
    np.testing.assert_allclose(np.linalg.solve(bf.Lam, bf.H), kf.M, atol=1e-10)
