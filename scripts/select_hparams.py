"""Grid search of hyperparameters with the MDL criterion (App. F.1).

For each setting and each method separately (as the paper does), every candidate is run
on seed 0 and the one with the highest cumulative log-probability of the labels is kept.
The noise grid (s2_w, s2) is searched jointly with the gamma learning rate and the
calibration learning rate, because the prior variance s2_w also sets how much variance a
forgetting step injects. The ranges for lr_gamma follow Table 2; lr_alpha = 0 means no
calibration. The whole search is logged as one W&B run per setting.
"""
import argparse
import itertools
import os
from concurrent.futures import ProcessPoolExecutor

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import yaml  # noqa: E402

from kfoc.cifar import SETTINGS, build_learner, prepare, run_stream  # noqa: E402
from kfoc.tracking import init_run  # noqa: E402

GRID_NOISE = {"s2_w": [0.1, 1.0, 10.0, 100.0], "s2": [0.01, 0.1], "lr_alpha": [0.0, 0.01]}
GRID_GAMMA = {"gamma_init": [0.999], "lr_gamma": [0.1, 0.01, 0.001]}
GRID_SGD = {"lr": [1.0, 5.0, 10.0, 20.0, 50.0]}


def grid(*dicts):
    """Expand dicts of lists into the list of all combinations."""
    d = {k: v for dd in dicts for k, v in dd.items()}
    return [dict(zip(d, v)) for v in itertools.product(*d.values())]


def candidates(variant: dict):
    """Hyperparameter candidates for one method of the config."""
    if variant["method"] == "sgd":
        return grid(GRID_SGD)
    if variant["learn_gamma"]:
        return grid(GRID_NOISE, GRID_GAMMA)
    return grid(GRID_NOISE)


def evaluate(job):
    """Run one candidate on seed 0 and return (job, average log-probability, accuracy)."""
    cfg, setting, variant_name, hp = job
    x, y, order, always_markov = prepare(cfg, setting, seed=0)
    learner = build_learner(cfg["variants"][variant_name], hp, x.shape[1], int(y.max()) + 1, seed=0)
    res = run_stream(x, y, order, learner, cfg["data"]["chunk_size"], always_markov)
    return job, res["avg_log_prob"], res["avg_online_accuracy"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/cifar100.yaml")
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--no-wandb", action="store_true")
    args = parser.parse_args()

    with open(args.config, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    jobs = [(cfg, setting, name, hp) for setting in SETTINGS
            for name, variant in cfg["variants"].items() for hp in candidates(variant)]
    with ProcessPoolExecutor(args.workers) as pool:
        results = list(pool.map(evaluate, jobs))

    best = {s: {} for s in SETTINGS}
    for setting in SETTINGS:
        rows = []
        for name in cfg["variants"]:
            res = [r for r in results if r[0][1] == setting and r[0][2] == name]
            for (_, _, _, hp), lp, acc in res:
                rows.append([setting, name, str(hp), lp, acc])
                print(f"{setting:15s} {name:18s} {hp} logp={lp:.4f} acc={acc:.4f}")
            best[setting][name] = max(res, key=lambda r: r[1])[0][3]
        run = init_run(dict(cfg, setting=setting, best=best[setting]),
                       enabled=not args.no_wandb, name=f"hparam-search-{setting}")
        if run is not None:
            import wandb

            run.tags = ("hparam-search", "cifar100")
            run.log({"search": wandb.Table(columns=["setting", "variant", "hparams",
                                                     "avg_log_prob", "avg_online_accuracy"],
                                            data=rows)})
            run.summary.update({"best": best[setting]})
            run.finish()

    with open(cfg["hparams_file"], "w", encoding="utf-8") as f:
        yaml.safe_dump(best, f, sort_keys=False)
    print("best:", best)


if __name__ == "__main__":
    main()
