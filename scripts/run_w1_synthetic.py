"""W1 (issue #3), synthetic part: a shared gamma when only a fraction f of the weights drift.

For every drift fraction f the script compares five learners on the same streams:

    gamma = 1            no forgetting (reference),
    shared, grid         best single fixed gamma for all coordinates,
    block oracle         gamma = 1 on the stable coordinates and the best fixed gamma on
                         the drifting ones (uses the true drift mask, an upper bound),
    shared, learned      the paper's learned gamma (one delta, SGD on log p),
    per-coordinate       direction D1: one learned delta per coordinate.

Fixed gammas and learning rates are chosen on ``tune_seed`` by the lowest excess MSE and
then evaluated on the reported seeds. Excess MSE is the mean of (prediction - noiseless
target)^2 over the stream, so 0 means a perfect predictor of the signal.
One W&B run is logged per (f, method); results go to results/empirics/w1_synthetic.csv.
"""
import argparse
import csv
import os
from concurrent.futures import ProcessPoolExecutor

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np  # noqa: E402
import yaml  # noqa: E402

from kfoc.percoord import DiagGammaKalmanRegressor, partial_drift_regression  # noqa: E402
from kfoc.tracking import init_run, run_url  # noqa: E402

METHODS = ("gamma1", "shared_grid", "block_oracle", "shared_learned", "coord_learned")
OUT_DIR = "results/empirics"


def simulate(sc: dict, f: float, seed: int, gamma, mode: str, lr: float, keep_curves=False):
    """Run one learner over one stream.

    Args:
        sc: The ``synthetic`` section of the config.
        f: Drift fraction.
        seed: Stream seed.
        gamma: Initial gamma (scalar or per-coordinate array).
        mode: Mode of DiagGammaKalmanRegressor.
        lr: Learning rate for delta.
        keep_curves: Also return per-step squared errors and gamma trajectories.

    Returns:
        Dict with excess MSE, mean log predictive density, final mean gamma on the stable
        and drifting coordinates and (optionally) curves.
    """
    X, y, signal, mask = partial_drift_regression(sc["num_steps"], sc["dim"], f, sc["switch_every"],
                                                  sc["noise_var"], sc["s2_w_true"], seed)
    kf = DiagGammaKalmanRegressor(sc["dim"], sc["model"]["s2_w"], sc["model"]["s2"], gamma, mode, lr)
    sq, logp = np.empty(len(y)), np.empty(len(y))
    g_stable, g_drift = np.empty(len(y)), np.empty(len(y))
    for n in range(len(y)):
        mean, logp[n] = kf.step(X[n], y[n])
        sq[n] = (mean - signal[n]) ** 2
        g = kf.gamma
        g_stable[n] = g[~mask].mean() if (~mask).any() else np.nan
        g_drift[n] = g[mask].mean() if mask.any() else np.nan
    tail = slice(-sc["switch_every"], None)
    out = {"excess_mse": float(sq.mean()), "log_pred_density": float(logp.mean()),
           "gamma_stable": float(np.nanmean(g_stable[tail])) if (~mask).any() else float("nan"),
           "gamma_drift": float(np.nanmean(g_drift[tail])) if mask.any() else float("nan")}
    if keep_curves:
        out.update(sq=sq, g_stable=g_stable, g_drift=g_drift)
    return out


def learner_args(method: str, dim: int, mask: np.ndarray, value: float):
    """(gamma, mode, lr) for a method; ``value`` is the tuned gamma or learning rate."""
    if method == "gamma1":
        return 1.0, "fixed", 0.0
    if method == "shared_grid":
        return value, "fixed", 0.0
    if method == "block_oracle":
        return np.where(mask, value, 1.0), "fixed", 0.0
    if method == "shared_learned":
        return 1.0, "tied", value
    return 1.0, "coord", value


def candidates(method: str, sc: dict):
    """Values searched on the tuning seed for a method."""
    if method == "gamma1":
        return [1.0]
    if method in ("shared_grid", "block_oracle"):
        return sc["gamma_grid"]
    return sc["lr_grid"]


def drift_mask(sc: dict, f: float) -> np.ndarray:
    """Boolean mask of the drifting coordinates for drift fraction f."""
    mask = np.zeros(sc["dim"], dtype=bool)
    mask[: int(round(f * sc["dim"]))] = True
    return mask


def tune_job(job):
    """Score one candidate value on the tuning seed."""
    sc, f, method, value = job
    gamma, mode, lr = learner_args(method, sc["dim"], drift_mask(sc, f), value)
    return f, method, value, simulate(sc, f, sc["tune_seed"], gamma, mode, lr)["excess_mse"]


def eval_job(job):
    """Evaluate one (f, method) with its tuned value on every seed and log one W&B run."""
    cfg, f, method, value, use_wandb = job
    sc = cfg["synthetic"]
    gamma, mode, lr = learner_args(method, sc["dim"], drift_mask(sc, f), value)
    rid = f"w1syn-{cfg['run_version']}-{method.replace('_', '')}-f{int(round(100 * f)):03d}"
    run_cfg = {"wandb": cfg["wandb"], "experiment": "W1-synthetic", "drift_frac": f, "method": method,
               "tuned_value": value, "tuned_on_seed": sc["tune_seed"], "synthetic": sc}
    run = init_run(run_cfg, enabled=use_wandb, name=f"W1-syn-{method}-f{f}", run_id=rid)
    rows = []
    for seed in sc["seeds"]:
        r = simulate(sc, f, seed, gamma, mode, lr, keep_curves=(seed == sc["seeds"][0]))
        if run is not None and "sq" in r:
            cum = np.cumsum(r["sq"]) / np.arange(1, len(r["sq"]) + 1)
            for n in range(99, len(cum), 100):
                run.log({"seed0/cum_excess_mse": cum[n], "seed0/gamma_stable": r["g_stable"][n],
                         "seed0/gamma_drift": r["g_drift"][n]}, step=n + 1)
        rows.append([f, method, value, seed, r["excess_mse"], r["log_pred_density"],
                     r["gamma_stable"], r["gamma_drift"], run_url(cfg, rid)])
    if run is not None:
        ex = np.array([row[4] for row in rows])
        lp = np.array([row[5] for row in rows])
        run.summary.update({"excess_mse_mean": ex.mean(), "excess_mse_std": ex.std(),
                            "log_pred_density_mean": lp.mean(), "log_pred_density_std": lp.std(),
                            **{f"seed{row[3]}/excess_mse": row[4] for row in rows},
                            **{f"seed{row[3]}/log_pred_density": row[5] for row in rows}})
        run.finish()
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/empirics_w1.yaml")
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--no-wandb", action="store_true")
    args = parser.parse_args()
    with open(args.config, encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    sc = cfg["synthetic"]

    tune = [(sc, f, m, v) for f in sc["drift_fracs"] for m in METHODS for v in candidates(m, sc)]
    with ProcessPoolExecutor(args.workers) as pool:
        scores = list(pool.map(tune_job, tune))
    best = {}
    for f, m, v, s in scores:
        if (f, m) not in best or s < best[(f, m)][1]:
            best[(f, m)] = (v, s)
    os.makedirs(OUT_DIR, exist_ok=True)
    with open(f"{OUT_DIR}/w1_synthetic_tuning.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["drift_frac", "method", "value", "tune_excess_mse"])
        w.writerows(scores)

    jobs = [(cfg, f, m, best[(f, m)][0], not args.no_wandb) for f in sc["drift_fracs"] for m in METHODS]
    with ProcessPoolExecutor(args.workers) as pool:
        results = list(pool.map(eval_job, jobs))
    with open(f"{OUT_DIR}/w1_synthetic.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["drift_frac", "method", "tuned_value", "seed", "excess_mse", "log_pred_density",
                    "gamma_stable_final", "gamma_drift_final", "wandb_url"])
        for rows in results:
            w.writerows(rows)
    for rows in results:
        ex = np.array([r[4] for r in rows])
        print(f"f={rows[0][0]:<5} {rows[0][1]:<15} value={rows[0][2]:<7} "
              f"excess MSE {ex.mean():.4f} ± {ex.std():.4f}")


if __name__ == "__main__":
    main()
