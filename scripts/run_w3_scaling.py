"""W3 (issue #5): wall-clock cost per example against the feature dimension m.

Measures, on one CPU thread and random features, the time to process one example
(predict + update) for:

    kalman_fixed     Kalman classifier, fixed gamma (Kalman predict/update only),
    kalman_learned   Kalman classifier, learned gamma (adds the Monte Carlo gradient, S = 50),
    bayes_forget     Bayesian forgetting in precision form (team implementation, Cholesky),
    sgd              linear softmax readout, one SGD step per example.

Each (method, m) is timed ``repeats`` times on a warm learner; the median time per example
is reported together with the number of floats the learner keeps as state.
One W&B run per method (x axis = m); results go to results/empirics/w3_scaling.csv.
"""
import argparse
import csv
import os
import time

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np  # noqa: E402
import yaml  # noqa: E402

from kfoc.forgetting import BayesianForgettingClassifier, LinearSGDPerExample  # noqa: E402
from kfoc.kalman import KalmanClassifier  # noqa: E402
from kfoc.tracking import init_run, run_url  # noqa: E402

METHODS = ("kalman_fixed", "kalman_learned", "bayes_forget", "sgd")


def make_learner(method: str, m: int, K: int, seed: int):
    """Build a learner and return (learner, per-example step function, state size in floats)."""
    if method.startswith("kalman"):
        kf = KalmanClassifier(m, K, s2_w=1.0 / m, s2=1.0 / K, gamma_init=0.999,
                              lr_gamma=1e-3, learn_gamma=method == "kalman_learned", seed=seed)

        def step(phi, y):
            kf.predict_proba(phi[None])
            kf.update_chunk(phi[None], np.array([y]))
        return kf, step, m * m + m * K
    if method == "bayes_forget":
        bf = BayesianForgettingClassifier(m, K, s2_w=1.0 / m, s2=1.0 / K, gamma=0.999)
        return bf, bf.step, m * m + m * K
    sgd = LinearSGDPerExample(m, K)
    return sgd, sgd.step, m * K


def time_one(method: str, m: int, K: int, budget_s: float, max_examples: int, seed: int) -> float:
    """Seconds per example of one learner, measured over at most ``budget_s`` seconds."""
    rng = np.random.default_rng(seed)
    _, step, _ = make_learner(method, m, K, seed)
    X = rng.normal(size=(max_examples + 5, m)) / np.sqrt(m)
    Y = rng.integers(K, size=max_examples + 5)
    for i in range(5):                      # warm-up
        step(X[i], int(Y[i]))
    n, t0 = 0, time.perf_counter()
    while n < max_examples and (n < 3 or time.perf_counter() - t0 < budget_s):
        step(X[5 + n], int(Y[5 + n]))
        n += 1
    return (time.perf_counter() - t0) / n


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/empirics_w3.yaml")
    parser.add_argument("--no-wandb", action="store_true")
    args = parser.parse_args()
    with open(args.config, encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    K, dims = cfg["num_classes"], cfg["dims"]
    rows = []
    for method in METHODS:
        rid = f"w3-{cfg['run_version']}-{method.replace('_', '')}"
        run = init_run(dict(cfg, method=method), enabled=not args.no_wandb, name=f"W3-{method}", run_id=rid)
        for m in dims:
            times = [time_one(method, m, K, cfg["budget_s"], cfg["max_examples"], cfg["seed"] + r)
                     for r in range(cfg["repeats"])]
            state = make_learner(method, m, K, 0)[2]
            ms = 1e3 * float(np.median(times))
            rows.append([method, m, K, ms, state, 8 * state / 2 ** 20, run_url(cfg, rid)])
            print(f"{method:<15} m={m:<5} {ms:9.4f} ms/example  state {8 * state / 2**20:7.2f} MiB")
            if run is not None:
                run.log({"ms_per_example": ms, "state_floats": state, "state_MiB": 8 * state / 2 ** 20,
                         "m": m}, step=m)
        if run is not None:
            run.finish()
    os.makedirs("results/empirics", exist_ok=True)
    with open("results/empirics/w3_scaling.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["method", "m", "K", "ms_per_example", "state_floats", "state_MiB", "wandb_url"])
        w.writerows(rows)


if __name__ == "__main__":
    main()
