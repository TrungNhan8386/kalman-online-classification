"""Experiments 2 and 3 on CIFAR-100 with fixed random ResNet-18 features.

Experiment 2 (``--mode table``): the "No backbone finetuning" rows of Table 1 plus a linear
online SGD baseline, for both streams and every seed in the config.
``--mode table_acc`` reruns the same rows with the hyperparameters that maximise accuracy
instead of log-probability (configs/cifar100_hparams_acc.yaml), for the deviation analysis.
Experiment 3 (``--mode sweep``): sensitivity sweep over a fixed gamma, designed by the team.
Every run is logged to W&B and its summary is appended to results/cifar100_<mode>.csv.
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

from kfoc.cifar import SETTINGS, build_learner, prepare, run_stream  # noqa: E402
from kfoc.seed import set_seed  # noqa: E402
from kfoc.tracking import init_run  # noqa: E402

SWEEP_GAMMAS = [0.9, 0.99, 0.995, 0.999, 0.9995, 0.9999, 1.0]


def run_one(job):
    """Run one (setting, variant, seed) job, log it to W&B and return its summary row."""
    cfg, setting, name, variant, hp, seed, tags, use_wandb = job
    set_seed(seed)
    x, y, order, always_markov = prepare(cfg, setting, seed)
    learner = build_learner(variant, hp, x.shape[1], int(y.max()) + 1, seed)
    run_cfg = dict(cfg, setting=setting, variant=name, variant_cfg=variant, hparams=hp, seed=seed)
    run_cfg["wandb"] = dict(cfg["wandb"], tags=tags)
    run = init_run(run_cfg, enabled=use_wandb, name=f"{setting}-{name}-seed{seed}")
    res = run_stream(x, y, order, learner, cfg["data"]["chunk_size"], always_markov, run=run)
    url = ""
    if run is not None:
        run.summary.update({"final_avg_online_accuracy": res["avg_online_accuracy"],
                            "final_avg_log_prob": res["avg_log_prob"],
                            "task_accuracy": res["task_accuracy"]})
        url = run.url
        run.finish()
    os.makedirs("results/curves", exist_ok=True)
    np.savez(f"results/curves/{setting}-{name}-seed{seed}.npz",
             acc=res["acc_curve"], gamma=res["gamma_curve"], task_acc=res["task_accuracy"])
    return [setting, name, seed, res["avg_online_accuracy"], res["avg_log_prob"], url]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/cifar100.yaml")
    parser.add_argument("--mode", choices=["table", "table_acc", "sweep"], default="table")
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--no-wandb", action="store_true")
    args = parser.parse_args()

    with open(args.config, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    hp_file = "configs/cifar100_hparams_acc.yaml" if args.mode == "table_acc" else cfg["hparams_file"]
    with open(hp_file, encoding="utf-8") as f:
        hparams = yaml.safe_load(f)

    jobs = []
    for setting in SETTINGS:
        for seed in cfg["seeds"]:
            if args.mode in ("table", "table_acc"):
                acc = args.mode == "table_acc"
                for name, variant in cfg["variants"].items():
                    jobs.append((cfg, setting, name + ("-accsel" if acc else ""), variant,
                                 hparams[setting][name], seed,
                                 ["reproduction", "cifar100"] + (["acc-selected"] if acc else []),
                                 not args.no_wandb))
            else:
                for g in SWEEP_GAMMAS:
                    variant = {"method": "kalman", "gamma_init": g, "learn_gamma": False}
                    jobs.append((cfg, setting, f"fixed-gamma-{g}", variant,
                                 hparams[setting]["kf_fixed_gamma"], seed,
                                 ["reproduction", "cifar100", "sweep"], not args.no_wandb))

    with ProcessPoolExecutor(args.workers) as pool:
        rows = list(pool.map(run_one, jobs))
    os.makedirs("results", exist_ok=True)
    with open(f"results/cifar100_{args.mode}.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["setting", "variant", "seed", "avg_online_accuracy", "avg_log_prob", "wandb_url"])
        w.writerows(rows)
    for r in rows:
        print(r)


if __name__ == "__main__":
    main()
