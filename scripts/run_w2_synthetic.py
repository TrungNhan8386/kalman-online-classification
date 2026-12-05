"""W2 on synthetic regression (issue #4): does a learned gamma return to 1 on constant data?

Experiment A (stationary data): for each model sigma^2 (0.1x to 4x the true value) compare
  gamma1          online Bayesian linear regression (gamma = 1)
  learned-r<rho>  gamma learned online at several learning rates rho
  learned-s2      fix (a): gamma and sigma^2 both learned
  mixture         fix (b): mixture of the gamma = 1 filter and the learned-gamma filter
Experiment B (abrupt drift): checks that the mixture still adapts when the data change.
Metrics: excess MSE (squared error of the predictive mean against the noiseless target),
mean gamma at the end, final sigma^2. Each configuration is one W&B run (offline by default)
holding the seed-averaged curve; results go to results/empirics/w2_*.csv.
"""
import argparse
import csv
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import yaml

from kfoc.seed import set_seed
from kfoc.w2 import MixtureFilter, NoisyKalmanRegressor, regression_stream, run_filter
from kfoc.w2_tracking import init_run, run_id, run_url

OUT = "results/empirics"


def build(spec: dict, dim: int, s2_w: float, s2: float):
    """Instantiate the filter described by ``spec`` (a dict with a ``kind`` key)."""
    kind = spec["kind"]
    if kind == "gamma1":
        return NoisyKalmanRegressor(dim, s2_w, s2, learn_gamma=False)
    if kind == "learned":
        return NoisyKalmanRegressor(dim, s2_w, s2, lr_delta=spec["rho"])
    if kind == "learned-s2":
        return NoisyKalmanRegressor(dim, s2_w, s2, lr_delta=spec["rho"], learn_s2=True,
                                    lr_eta=spec["lr_eta"])
    if kind == "mixture":
        return MixtureFilter([NoisyKalmanRegressor(dim, s2_w, s2, learn_gamma=False),
                              NoisyKalmanRegressor(dim, s2_w, s2, lr_delta=spec["rho"])],
                             share=spec.get("share", 0.0))
    raise ValueError(kind)


def log_bins(n: int, num: int = 40) -> np.ndarray:
    """Edges of ``num`` roughly log-spaced bins over steps 0..n."""
    return np.unique(np.geomspace(1, n + 1, num + 1).astype(int)) - 1


def bin_means(x: np.ndarray, edges: np.ndarray) -> np.ndarray:
    """Mean of ``x`` inside each bin [edges[i], edges[i+1])."""
    return np.array([x[a:b].mean() for a, b in zip(edges[:-1], edges[1:])])


def job(args):
    """Run one (configuration, seed) pair and return its metrics and binned curves."""
    exp, spec, mult, seed, c = args
    set_seed(seed)
    s = c["synthetic"] if exp == "stat" else c["drift"]
    base = c["synthetic"]
    n, dim = s["num_steps"], base["dim"]
    switch = None if exp == "stat" else c["drift"]["switch_every"]
    X, y, f, changes = regression_stream(n, dim, base["s2_true"], base["s2_w"], switch, seed)
    filt = build(spec, dim, base["s2_w"], mult * base["s2_true"])
    r = run_filter(filt, X, y, f)
    tail = slice(int((1 - base["tail_fraction"]) * n), n)
    row = {"excess_mse_all": float(r["excess_mse"].mean()),
           "excess_mse_tail": float(r["excess_mse"][tail].mean()),
           "logp_avg": float(r["logp"].mean()),
           "gamma_tail": float(r["gamma"][tail].mean()),
           "gamma_min": float(r["gamma"].min()),
           "s2_final": float(r["s2"][-1])}
    if exp == "drift":
        w = c["drift"]["window"]
        post = np.concatenate([r["excess_mse"][t:t + w] for t in changes])
        row["excess_mse_after_change"] = float(post.mean())
        edges = np.arange(0, n + 1, 20)
    else:
        edges = log_bins(n)
    return (exp, spec["id"], mult, seed, row, edges,
            bin_means(r["excess_mse"], edges), bin_means(r["gamma"], edges))


def specs(c: dict, exp: str):
    """Configuration list (spec, sigma multiplier) for an experiment."""
    out = []
    if exp == "stat":
        s = c["synthetic"]
        for m in s["sigma_mult"]:
            out.append(({"id": "gamma1", "kind": "gamma1"}, m))
            for rho in s["rho"]:
                out.append(({"id": f"learned-r{rho}", "kind": "learned", "rho": rho}, m))
            out.append(({"id": "learned-s2", "kind": "learned-s2", "rho": s["fix_rho"],
                         "lr_eta": s["lr_eta"]}, m))
            out.append(({"id": "mixture", "kind": "mixture", "rho": s["fix_rho"]}, m))
    else:
        d = c["drift"]
        for m in d["sigma_mult"]:
            out.append(({"id": "gamma1", "kind": "gamma1"}, m))
            out.append(({"id": f"learned-r{d['rho']}", "kind": "learned", "rho": d["rho"]}, m))
            for sh in d["share"]:
                out.append(({"id": f"mixture-share{sh}", "kind": "mixture", "rho": d["rho"],
                             "share": sh}, m))
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/empirics_w2.yaml")
    parser.add_argument("--exp", choices=["stat", "drift", "both"], default="both")
    parser.add_argument("--wandb", choices=["off", "offline", "online"], default="offline")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--quick", action="store_true", help="2 seeds and 1500 steps, for a smoke test")
    args = parser.parse_args()
    with open(args.config, encoding="utf-8") as f:
        c = yaml.safe_load(f)
    if args.quick:
        c["seeds"] = c["seeds"][:2]
        c["synthetic"]["num_steps"] = c["drift"]["num_steps"] = 1500
        c["drift"]["switch_every"] = 500
    os.makedirs(OUT, exist_ok=True)

    for exp in (["stat", "drift"] if args.exp == "both" else [args.exp]):
        cfgs = specs(c, exp)
        jobs = [(exp, sp, m, sd, c) for sp, m in cfgs for sd in c["seeds"]]
        with ProcessPoolExecutor(args.workers) as pool:
            results = list(pool.map(job, jobs))
        by = {}
        for exp_, sid, m, sd, row, edges, mse_c, g_c in results:
            by.setdefault((sid, m), []).append((sd, row, edges, mse_c, g_c))

        name = "stationary" if exp == "stat" else "drift"
        keys = list(next(iter(by.values()))[0][1].keys())
        with open(f"{OUT}/w2_synthetic_{name}.csv", "w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow(["experiment", "method", "sigma_mult", "n_seeds"]
                       + [f"{k}_{s}" for k in keys for s in ("mean", "std")] + ["wandb_url"])
            for (sid, m), rs in by.items():
                rid = run_id("w2syn-" + c["run_prefix"], name, sid, f"m{m}")
                vals = []
                for k in keys:
                    v = np.array([r[1][k] for r in rs])
                    vals += [f"{v.mean():.6g}", f"{v.std():.3g}"]
                w.writerow([name, sid, m, len(rs)] + vals + [run_url(c, rid)])
        with open(f"{OUT}/w2_curves_{name}.csv", "w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow(["method", "sigma_mult", "step_end", "excess_mse", "gamma"])
            for (sid, m), rs in by.items():
                edges = rs[0][2]
                mse = np.mean([r[3] for r in rs], axis=0)
                g = np.mean([r[4] for r in rs], axis=0)
                for e, a, b in zip(edges[1:], mse, g):
                    w.writerow([sid, m, int(e), f"{a:.6g}", f"{b:.6g}"])
        with open(f"{OUT}/w2_synthetic_{name}_seeds.csv", "w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow(["method", "sigma_mult", "seed"] + keys)
            for (sid, m), rs in by.items():
                for sd, row, *_ in rs:
                    w.writerow([sid, m, sd] + [f"{row[k]:.6g}" for k in keys])

        if args.wandb != "off":
            for (sid, m), rs in by.items():
                rid = run_id("w2syn-" + c["run_prefix"], name, sid, f"m{m}")
                run = init_run(c, rid, f"w2-{name}-{sid}-m{m}", [f"w2-{name}", "synthetic"],
                               args.wandb, config={"experiment": name, "method": sid,
                                                   "sigma_mult": m, "seeds": c["seeds"],
                                                   "synthetic": c["synthetic"], "drift": c["drift"]})
                edges = rs[0][2]
                mse = np.mean([r[3] for r in rs], axis=0)
                g = np.mean([r[4] for r in rs], axis=0)
                for e, a, b in zip(edges[1:], mse, g):
                    run.log({"excess_mse": a, "gamma": b, "data_seen": int(e)}, step=int(e))
                for k in keys:
                    v = np.array([r[1][k] for r in rs])
                    run.summary[f"{k}_mean"], run.summary[f"{k}_std"] = float(v.mean()), float(v.std())
                run.finish()
        print(f"done {name}: {len(by)} configurations x {len(c['seeds'])} seeds")


if __name__ == "__main__":
    main()
