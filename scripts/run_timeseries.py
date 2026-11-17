"""Experiment 1: Kalman filter on the piecewise-constant time series (Sec. 4.1, App. E)."""
import argparse
import os

import numpy as np
import yaml

from kfoc.data import TIME_SERIES_CHANGE_POINTS, piecewise_constant_series
from kfoc.kalman import KalmanRegressor
from kfoc.seed import set_seed
from kfoc.tracking import init_run


def run(y: np.ndarray, cfg: dict, learn_gamma: bool):
    """Filter the series one observation at a time.

    Args:
        y: Observations, shape (N,).
        cfg: The ``model`` section of the config.
        learn_gamma: Learn gamma online, or keep gamma = 1.

    Returns:
        Dict of per-step arrays: predictive mean/std, gamma^2 and log predictive density.
    """
    kf = KalmanRegressor(1, cfg["s2_w"], cfg["s2"], delta0=cfg["delta0"],
                         lr_delta=cfg["lr_delta"], learn_gamma=learn_gamma, shrink_mean=False)
    phi = np.ones(1)
    out = {k: np.zeros(len(y)) for k in ["mean", "std", "gamma2", "logp"]}
    for n, yn in enumerate(y):
        mean, var = kf.predict(phi)
        out["logp"][n] = kf.step(phi, yn)
        out["mean"][n], out["std"][n], out["gamma2"][n] = mean, np.sqrt(var), kf.gamma ** 2
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/timeseries.yaml")
    parser.add_argument("--no-wandb", action="store_true")
    args = parser.parse_args()

    with open(args.config, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    set_seed(cfg["seed"])
    y, _ = piecewise_constant_series(cfg["data"]["length"], cfg["data"]["noise_var"], cfg["seed"])
    os.makedirs("results", exist_ok=True)

    for learn in [True, False]:
        name = "timeseries-learned-gamma" if learn else "timeseries-gamma-1"
        cfg_run = dict(cfg, variant=name)
        run_ = init_run(cfg_run, enabled=not args.no_wandb, name=name)
        out = run(y, cfg["model"], learn)
        cum = np.cumsum(out["logp"]) / np.arange(1, len(y) + 1)
        if run_ is not None:
            for n in range(0, len(y), 10):
                run_.log({"y": y[n], "pred_mean": out["mean"][n], "pred_std": out["std"][n],
                          "gamma2": out["gamma2"][n], "avg_log_pred_density": cum[n]}, step=n)
            run_.summary.update({"final_avg_log_pred_density": cum[-1],
                                 "min_gamma2": out["gamma2"].min()})
            run_.finish()
        np.savez(f"results/{name}.npz", y=y, cum=cum, change_points=TIME_SERIES_CHANGE_POINTS, **out)
        print(f"{name}: final average log predictive density = {cum[-1]:.4f}")


if __name__ == "__main__":
    main()
