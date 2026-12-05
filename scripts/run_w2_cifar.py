"""W2 on real data (issue #4): stationary CIFAR-100, sweep of the Gaussian variance sigma^2.

Uses the fixed ResNet-18 features of scripts/extract_features.py and the stationary
stream of the reproduction (chunk size 10). For each sigma^2 in the config it compares the
gamma = 1 filter with the learned-gamma filter, using every other hyperparameter from
configs/cifar100_hparams.yaml (selected by MDL for the reproduction). Each (sigma^2,
method, seed) is one W&B run with a fixed id (offline by default, see kfoc.w2_tracking).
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

from kfoc.cifar import build_learner, prepare, run_stream  # noqa: E402
from kfoc.seed import set_seed  # noqa: E402
from kfoc.w2_tracking import init_run, run_id, run_url  # noqa: E402

METHODS = {"gamma1": "kf_stationary", "learned": "kf_learned"}


def run_one(job):
    """Run one (sigma^2, method, seed) stream and return its summary row."""
    base, w2, hp_all, s2, mname, seed, mode = job
    set_seed(seed)
    key = METHODS[mname]
    hp = dict(hp_all["stationary"][key], s2=s2)
    x, y, order, always_markov = prepare(base, "stationary", seed)
    learner = build_learner(base["variants"][key], hp, x.shape[1], int(y.max()) + 1, seed)
    rid = run_id("w2cifar-" + w2["run_prefix"], f"s{s2}", mname, f"seed{seed}")
    run = init_run(w2, rid, f"w2-cifar-s2={s2}-{mname}-seed{seed}", ["cifar100", "stationary"], mode,
                   config={"sigma2": s2, "method": mname, "seed": seed, "hparams": hp,
                           "chunk_size": base["data"]["chunk_size"], "features": base["features"]["stationary"]})
    res = run_stream(x, y, order, learner, base["data"]["chunk_size"], always_markov, run=run)
    gamma_end = float(res["gamma_curve"][-1])
    if run is not None:
        run.summary.update({"final_avg_online_accuracy": res["avg_online_accuracy"],
                            "final_avg_log_prob": res["avg_log_prob"], "final_gamma": gamma_end})
        run.finish()
    return [s2, mname, seed, res["avg_online_accuracy"], res["avg_log_prob"], gamma_end,
            run_url(w2, rid)]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/empirics_w2.yaml")
    parser.add_argument("--features-dir", default=None, help="override the features directory")
    parser.add_argument("--out", default="results/empirics")
    parser.add_argument("--wandb", choices=["off", "offline", "online"], default="offline")
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    with open(args.config, encoding="utf-8") as f:
        w2 = yaml.safe_load(f)
    cf = w2["cifar"]
    with open(cf["base_config"], encoding="utf-8") as f:
        base = yaml.safe_load(f)
    base["data"]["features_dir"] = args.features_dir or cf["features_dir"]
    with open(base["hparams_file"], encoding="utf-8") as f:
        hp_all = yaml.safe_load(f)

    jobs = [(base, w2, hp_all, s2, m, seed, args.wandb)
            for s2 in cf["s2"] for m in METHODS for seed in cf["seeds"]]
    with ProcessPoolExecutor(args.workers) as pool:
        rows = list(pool.map(run_one, jobs))
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "w2_cifar.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["sigma2", "method", "seed", "avg_online_accuracy", "avg_log_prob",
                    "final_gamma", "wandb_url"])
        w.writerows(rows)
    for s2 in cf["s2"]:
        for m in METHODS:
            acc = [r[3] for r in rows if r[0] == s2 and r[1] == m]
            gam = [r[5] for r in rows if r[0] == s2 and r[1] == m]
            print(f"sigma2={s2:<6} {m:<8} acc={100 * np.mean(acc):.2f} +- {100 * np.std(acc):.2f}  gamma_end={np.mean(gam):.4f}")


if __name__ == "__main__":
    main()
