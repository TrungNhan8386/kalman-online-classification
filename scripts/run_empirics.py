"""Empirical demonstration of the weaknesses argued in the critique (poster stage).

Sub-commands (each logs to W&B with the tag ``empirics`` and writes results/empirics/*.csv):

  heterogeneous  W1: one shared gamma under drift on only part of the weights (synthetic).
  partial-cifar  W1 on real data: CIFAR-100 with 50 stationary and 50 drifting classes.
  stationary     W2: learned gamma on stationary data never returns to gamma = 1 (synthetic).
  stationary-cifar  W2 on real data: learned gamma vs gamma = 1 on stationary CIFAR-100, sweeping sigma^2.
  scaling        W3: wall-clock per example against the feature dimension m.
"""
import argparse
import csv
import os
import time
from concurrent.futures import ProcessPoolExecutor

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np  # noqa: E402
import yaml  # noqa: E402

from kfoc.cifar import LinearSGD, load_features, preprocess, run_stream  # noqa: E402
from kfoc.data import linear_regression_stream, make_cifar_stream, make_partial_drift_stream  # noqa: E402
from kfoc.kalman import KalmanClassifier  # noqa: E402
from kfoc.seed import set_seed  # noqa: E402
from kfoc.structured import BayesianForgettingClassifier, StructuredKalmanRegressor  # noqa: E402
from kfoc.tracking import init_run  # noqa: E402

OUT = "results/empirics"
CFG = {}


def _init(cfg):
    """Give worker processes the parsed config (Windows spawns fresh interpreters)."""
    CFG.update(cfg)


def pool(args):
    """Process pool whose workers share the config."""
    return ProcessPoolExecutor(args.workers, initializer=_init, initargs=(dict(CFG),))


def wandb_run(name, config, enabled):
    """Start a W&B run of this lab, tagged ``empirics``."""
    cfg = {"wandb": dict(CFG["wandb"], tags=["empirics"] + config.pop("tags", [])), **config}
    return init_run(cfg, enabled=enabled, name=name)


def write_csv(name, header, rows):
    """Write rows to results/empirics/<name>.csv."""
    os.makedirs(OUT, exist_ok=True)
    with open(f"{OUT}/{name}.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


# ---------------------------------------------------------------- synthetic regression
def make_filter(job, dim, s2_w, s2, n_drift):
    """Build the regression filter a job asks for."""
    method = job["method"]
    if method == "fixed":
        return StructuredKalmanRegressor(dim, s2_w, s2, per_coordinate=False, learn_gamma=False,
                                         delta0=-2 * np.log(job["gamma"]))
    if method == "block_fixed":        # oracle structure: gamma = 1 on stable coordinates
        kf = StructuredKalmanRegressor(dim, s2_w, s2, per_coordinate=True, learn_gamma=False)
        kf.delta[:n_drift] = -2 * np.log(job["gamma"])
        return kf
    return StructuredKalmanRegressor(dim, s2_w, s2, lr_delta=job["lr"], per_coordinate=method == "per_coordinate",
                                     learn_noise=job.get("learn_noise", False), lr_noise=job.get("lr_noise", 0.01))


def regression_run(job):
    """Run one regression method on one synthetic stream and return its scores.

    Args:
        job: Dict with the stream settings (frac, seed, model_s2) and the method settings
            (method in fixed / block_fixed / shared / per_coordinate / mixture, lr, gamma).

    Returns:
        Dict with the average log predictive density, the excess MSE of the predictive mean
        against the noiseless target (overall and per window of 500 steps), and the mean
        gamma over the second half of the stream.
    """
    c = CFG["synthetic"]
    X, y, f = linear_regression_stream(c["num_steps"], c["dim"], job["frac"], c["switch_every"],
                                       c["noise_var"], c["s2_w"], job["seed"])
    s2 = job.get("model_s2", c["noise_var"])
    n_drift = int(round(job["frac"] * c["dim"]))
    if job["method"] == "mixture":     # direction D2: average a gamma = 1 filter and a learned-gamma filter
        filters = [make_filter(dict(method="fixed", gamma=1.0), c["dim"], c["s2_w"], s2, n_drift),
                   make_filter(dict(job, method="shared"), c["dim"], c["s2_w"], s2, n_drift)]
        w = np.array([0.5, 0.5])
    else:
        filters, w = [make_filter(job, c["dim"], c["s2_w"], s2, n_drift)], np.array([1.0])
    logp, sq, gam = np.empty(len(y)), np.empty(len(y)), []
    eps = c["mixture_eps"]
    for t, (x, yt) in enumerate(zip(X, y)):
        means = np.array([(k.gammas(c["dim"]) * x) @ k.m for k in filters])
        sq[t] = (w @ means - f[t]) ** 2
        lps = np.array([k.step(x, yt) for k in filters])
        top = lps.max()
        logp[t] = top + np.log(w @ np.exp(lps - top))
        if len(filters) > 1:
            w = w * np.exp(lps - top)
            w = (1 - eps) * w / w.sum() + eps / len(w)
        if t >= len(y) // 2:
            gam.append(w @ np.array([k.gammas(c["dim"]).mean() for k in filters]))
    curve = sq.reshape(-1, 500).mean(axis=1).tolist()
    return {**job, "avg_logp": float(logp.mean()), "excess_mse": float(sq.mean()),
            "mean_gamma": float(np.mean(gam)), "mse_curve": curve}


def tune_lr(ex, method, frac):
    """Pick the learning rate of delta on a validation seed (not used for reporting)."""
    jobs = [dict(method=method, frac=frac, seed=CFG["synthetic"]["val_seed"], lr=lr)
            for lr in CFG["synthetic"]["lr_grid"]]
    return max(ex.map(regression_run, jobs), key=lambda r: r["avg_logp"])["lr"]


def report(args, experiment, name, config, rs, tags):
    """Aggregate seeds, log one W&B run and return the summary."""
    agg = {k: float(np.mean([r[k] for r in rs])) for k in ("avg_logp", "excess_mse", "mean_gamma")}
    agg["avg_logp_std"] = float(np.std([r["avg_logp"] for r in rs]))
    agg["excess_mse_std"] = float(np.std([r["excess_mse"] for r in rs]))
    curve = np.mean([r["mse_curve"] for r in rs], axis=0)
    run = wandb_run(name, {"experiment": experiment, **config, "synthetic": CFG["synthetic"], "tags": tags},
                    not args.no_wandb)
    agg["wandb_url"] = ""
    if run is not None:
        for i, v in enumerate(curve):
            run.log({"excess_mse_window": v}, step=(i + 1) * 500)
        run.summary.update({k: v for k, v in agg.items() if k != "wandb_url"})
        agg["wandb_url"] = run.url
        run.finish()
    agg["curve"] = " ".join(f"{v:.4f}" for v in curve)
    return agg


def heterogeneous(args):
    """W1: structural cost of one shared gamma when only part of the weights drift."""
    c = CFG["synthetic"]
    rows = []
    with pool(args) as ex:
        for frac in c["fracs"]:
            cands = {}
            for kind in ("fixed", "block_fixed"):
                for g in c["gamma_grid"]:
                    rs = list(ex.map(regression_run, [dict(method=kind, frac=frac, seed=s, gamma=g) for s in c["seeds"]]))
                    cands[(kind, g)] = rs
            picks = {"gamma_1": ("fixed", 1.0)}
            for kind, label in (("fixed", "best_single_gamma"), ("block_fixed", "best_block_gamma")):
                picks[label] = max((k for k in cands if k[0] == kind),
                                   key=lambda k: np.mean([r["avg_logp"] for r in cands[k]]))
            for label, key in picks.items():
                agg = report(args, "heterogeneous", f"heterogeneous-{label}-frac{frac}",
                             {"method": label, "frac_drift": frac, "gamma": key[1]}, cands[key], ["W1", "synthetic"])
                rows.append([frac, label, key[1], "", agg["avg_logp"], agg["avg_logp_std"], agg["excess_mse"],
                             agg["mean_gamma"], agg["wandb_url"]])
                print(rows[-1][:8])
            for method in ("shared", "per_coordinate", "mixture"):
                lr = tune_lr(ex, "shared" if method == "mixture" else method, frac)
                rs = list(ex.map(regression_run, [dict(method=method, frac=frac, seed=s, lr=lr) for s in c["seeds"]]))
                agg = report(args, "heterogeneous", f"heterogeneous-{method}-frac{frac}",
                             {"method": method, "frac_drift": frac, "lr_delta": lr}, rs, ["W1", "synthetic"])
                rows.append([frac, method, "", lr, agg["avg_logp"], agg["avg_logp_std"], agg["excess_mse"],
                             agg["mean_gamma"], agg["wandb_url"]])
                print(rows[-1][:8])
    write_csv("heterogeneous", ["frac_drift", "method", "gamma", "lr_delta", "avg_logp", "avg_logp_std",
                                "excess_mse", "mean_gamma", "wandb_url"], rows)


def stationary(args):
    """W2: learned gamma on a stationary stream never settles at gamma = 1."""
    c = CFG["synthetic"]
    rows = []
    with pool(args) as ex:
        lr_drift = tune_lr(ex, "shared", 1.0)        # what a user would pick on drifting data
        jobs = {("gamma_1", 1.0, ""): dict(method="fixed", gamma=1.0)}
        for lr in c["lr_sweep"]:                    # (a) bias of gamma grows with the step size
            jobs[("learned_gamma", 1.0, lr)] = dict(method="shared", lr=lr)
        for ratio in c["s2_ratios"]:                # (b) and with an underestimated sigma^2
            jobs[("gamma_1", ratio, "")] = dict(method="fixed", gamma=1.0, model_s2=ratio * c["noise_var"])
            jobs[("learned_gamma", ratio, lr_drift)] = dict(method="shared", lr=lr_drift, model_s2=ratio * c["noise_var"])
            jobs[("learned_gamma_and_noise", ratio, lr_drift)] = dict(method="shared", lr=lr_drift, learn_noise=True,
                                                                      lr_noise=c["lr_noise"], model_s2=ratio * c["noise_var"])
            jobs[("mixture", ratio, lr_drift)] = dict(method="mixture", lr=lr_drift, model_s2=ratio * c["noise_var"])
        for (label, ratio, lr), job in jobs.items():
            rs = list(ex.map(regression_run, [dict(job, frac=0.0, seed=s) for s in c["seeds"]]))
            agg = report(args, "stationary", f"stationary-{label}-ratio{ratio}-lr{lr}",
                         {"method": label, "s2_ratio": ratio, "lr_delta": lr}, rs, ["W2", "synthetic"])
            rows.append([label, ratio, lr, agg["avg_logp"], agg["excess_mse"], agg["excess_mse_std"],
                         agg["mean_gamma"], agg["curve"], agg["wandb_url"]])
            print(rows[-1][:7])
    write_csv("stationary", ["method", "s2_ratio", "lr_delta", "avg_logp", "excess_mse", "excess_mse_std",
                             "mean_gamma", "excess_mse_per_500_steps", "wandb_url"], rows)


# ---------------------------------------------------------------- CIFAR-100
def cifar_run(job):
    """Run one Kalman classifier on CIFAR-100 features and return per-group accuracies."""
    c = CFG["cifar"]
    set_seed(job["seed"])
    x, y = load_features(CFG["features_dir"], job["seed"])
    partial = job["stream"] == "partial"
    x = preprocess(x, bias=partial, normalize=True)          # Table 3: bias only for the drifting stream
    if job["stream"] == "partial":
        order = make_partial_drift_stream(y, c["num_stable"], c["num_tasks"], job["seed"])
    else:
        order = make_cifar_stream(y, True, seed=job["seed"])
    learn = job["gamma"] is None
    kf = KalmanClassifier(x.shape[1], 100, job["s2_w"], job["s2"], gamma_init=0.999 if learn else job["gamma"],
                          lr_gamma=c["lr_gamma"], learn_gamma=learn, seed=job["seed"])
    res = run_stream(x, y, order, kf, 10, always_markov=partial)
    hits, lab = res["hits"], y[order]
    stable = lab < c["num_stable"]
    return {**job, "acc": res["avg_online_accuracy"], "acc_stable": float(hits[stable].mean()),
            "acc_drifting": float(hits[~stable].mean()), "mean_gamma": float(np.nanmean(res["gamma_curve"]))}


def cifar_sweep(args, kind):
    """Shared driver for the two CIFAR experiments."""
    c = CFG["cifar"]
    if kind == "partial":
        grid = [dict(stream="partial", s2_w=c["s2_w"], s2=c["s2"], gamma=g) for g in c["gamma_grid"] + [None]]
    else:
        grid = [dict(stream="stationary", s2_w=c["s2_w"], s2=s2, gamma=g) for s2 in c["s2_grid"] for g in (1.0, None)]
    jobs = [dict(seed=s, **g) for g in grid for s in c["seeds"]]
    with pool(args) as ex:
        res = list(ex.map(cifar_run, jobs))
    rows = []
    for g in grid:
        rs = [r for r in res if all(r[k] == v for k, v in g.items())]
        agg = {k: float(np.mean([r[k] for r in rs])) for k in ("acc", "acc_stable", "acc_drifting", "mean_gamma")}
        agg["acc_std"] = float(np.std([r["acc"] for r in rs]))
        label = "learned" if g["gamma"] is None else f"gamma{g['gamma']}"
        run = wandb_run(f"{kind}-cifar-{label}-s2{g['s2']}", {"experiment": f"{kind}-cifar", **g,
                        "seeds": c["seeds"], "lr_gamma": c["lr_gamma"],
                        "tags": ["W1" if kind == "partial" else "W2", "cifar100"]}, not args.no_wandb)
        url = ""
        if run is not None:
            run.summary.update(agg)
            url = run.url
            run.finish()
        rows.append([g["s2"], label, agg["acc"], agg["acc_std"], agg["acc_stable"], agg["acc_drifting"], agg["mean_gamma"], url])
        print(rows[-1][:7])
    write_csv(f"{kind}_cifar", ["s2", "method", "acc", "acc_std", "acc_stable", "acc_drifting", "mean_gamma", "wandb_url"], rows)


# ---------------------------------------------------------------- scaling
def scaling(args):
    """W3: seconds per example of the Kalman filter, Bayesian forgetting and linear SGD."""
    c = CFG["scaling"]
    rng = np.random.default_rng(0)
    rows = []
    for m in c["dims"]:
        X = rng.standard_normal((c["num_examples"], m)) / np.sqrt(m)
        Y = rng.integers(c["num_classes"], size=c["num_examples"])
        kf = KalmanClassifier(m, c["num_classes"], 1.0, 0.1, gamma_init=0.999, lr_gamma=0.001)
        sgd = LinearSGD(m, c["num_classes"], 1.0)
        timings = {}
        t0 = time.perf_counter()
        for i in range(0, len(Y), 10):
            kf.predict_proba(X[i:i + 10])
            kf.update_chunk(X[i:i + 10], Y[i:i + 10])
        timings["kalman"] = (time.perf_counter() - t0) / len(Y)
        t0 = time.perf_counter()
        for i in range(0, len(Y), 10):
            sgd.predict_proba(X[i:i + 10])
            sgd.update_chunk(X[i:i + 10], Y[i:i + 10])
        timings["sgd"] = (time.perf_counter() - t0) / len(Y)
        if m <= c["bf_max_dim"]:
            bf = BayesianForgettingClassifier(m, c["num_classes"], 1.0, 0.1)
            n_bf = min(len(Y), c["bf_examples"])
            t0 = time.perf_counter()
            for i in range(n_bf):
                bf.predict_mean(X[i])
                bf.update(X[i], int(Y[i]))
            timings["bayesian_forgetting"] = (time.perf_counter() - t0) / n_bf
        for k, v in timings.items():
            mem = {"kalman": (m * m + m * c["num_classes"]) * 8, "sgd": m * c["num_classes"] * 8,
                   "bayesian_forgetting": (m * m + m * c["num_classes"]) * 8}[k]
            rows.append([m, k, v, mem])
            print(m, k, f"{v * 1e3:.3f} ms/example", f"{mem / 2**20:.1f} MiB")
    run = wandb_run("scaling-wallclock", {"experiment": "scaling", "scaling": c, "tags": ["W3"]}, not args.no_wandb)
    url = ""
    if run is not None:
        import wandb

        run.log({"wallclock": wandb.Table(columns=["m", "method", "sec_per_example", "state_bytes"], data=rows)})
        url = run.url
        run.finish()
    write_csv("scaling", ["m", "method", "sec_per_example", "state_bytes", "wandb_url"], [r + [url] for r in rows])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("experiment", choices=["heterogeneous", "stationary", "partial-cifar", "stationary-cifar", "scaling"])
    parser.add_argument("--config", default="configs/empirics.yaml")
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--no-wandb", action="store_true")
    args = parser.parse_args()
    with open(args.config, encoding="utf-8") as f:
        CFG.update(yaml.safe_load(f))
    {"heterogeneous": heterogeneous, "stationary": stationary, "scaling": scaling,
     "partial-cifar": lambda a: cifar_sweep(a, "partial"),
     "stationary-cifar": lambda a: cifar_sweep(a, "stationary")}[args.experiment](args)


if __name__ == "__main__":
    main()
