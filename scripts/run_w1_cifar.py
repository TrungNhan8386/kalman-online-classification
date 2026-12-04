"""W1 (issue #3), real-data part: CIFAR-100 stream where half of the classes never change.

Stream design (built by ``partial_shift_stream``): the 50 even labels are "stable" classes
whose examples are spread evenly over the whole stream; the 50 odd labels are "new"
classes arriving in 5 tasks of 10 classes. Each task segment holds one fifth of every
stable class plus all examples of its 10 new classes, shuffled inside the segment.

Only the readout weights of the new classes need to change over time, but the paper's
model forgets every weight with the same gamma. The script measures online accuracy
separately on stable-class and new-class examples for several fixed gammas and the
learned gamma, with the same features and hyperparameters, and logs one W&B run per
(variant, seed). Results go to results/empirics/w1_cifar.csv.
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

from kfoc.cifar import load_features, preprocess  # noqa: E402
from kfoc.data import partial_shift_stream  # noqa: E402
from kfoc.kalman import KalmanClassifier  # noqa: E402
from kfoc.seed import set_seed  # noqa: E402
from kfoc.tracking import init_run, run_url  # noqa: E402

OUT_DIR = "results/empirics"


def run_job(job):
    """Run one (variant, seed) on the partial-shift stream and log it to W&B."""
    cfg, name, gamma, learn, seed, use_wandb = job
    cc = cfg["cifar"]
    set_seed(seed)
    x, y = load_features(cc["features_dir"], seed)
    x = preprocess(x, cc["features"]["bias"], cc["features"]["normalize"])
    order, stable = partial_shift_stream(y, cc["num_new_tasks"], seed)
    hp = cc["hparams"]
    kf = KalmanClassifier(x.shape[1], int(y.max()) + 1, hp["s2_w"], hp["s2"],
                          gamma_init=cc["learned"]["gamma_init"] if learn else gamma,
                          lr_gamma=cc["learned"]["lr_gamma"] if learn else 0.0, learn_gamma=learn,
                          lr_alpha=hp["lr_alpha"], seed=seed)
    rid = f"w1cifar-{cfg['run_version']}-{name}-s{seed}"
    run_cfg = {"wandb": cfg["wandb"], "experiment": "W1-cifar-partial-shift", "variant": name,
               "gamma": gamma, "learn_gamma": learn, "seed": seed, "cifar": cc}
    run = init_run(run_cfg, enabled=use_wandb, name=f"W1-cifar-{name}-seed{seed}", run_id=rid)
    hits = np.zeros(len(order), dtype=bool)
    B = cc["chunk_size"]
    for c, start in enumerate(range(0, len(order), B)):
        idx = order[start : start + B]
        hits[start : start + len(idx)] = kf.predict_proba(x[idx]).argmax(axis=1) == y[idx]
        kf.update_chunk(x[idx], y[idx], cc["features"]["always_markov"])
        if run is not None and (c + 1) % 100 == 0:
            seen = start + len(idx)
            h, s = hits[:seen], stable[:seen]
            run.log({"acc_all": h.mean(), "acc_stable": h[s].mean(), "acc_new": h[~s].mean(),
                     "gamma": kf.gamma}, step=seen)
    seg_stable = [float(h[s].mean()) for h, s in zip(np.array_split(hits, cc["num_new_tasks"]),
                                                       np.array_split(stable, cc["num_new_tasks"]))]
    res = {"acc_all": float(hits.mean()), "acc_stable": float(hits[stable].mean()),
           "acc_new": float(hits[~stable].mean()), "final_gamma": kf.gamma,
           "acc_stable_per_task": seg_stable}
    if run is not None:
        run.summary.update(res)
        run.finish()
    return [name, gamma if not learn else "learned", seed, res["acc_all"], res["acc_stable"],
            res["acc_new"], res["final_gamma"], " ".join(f"{a:.4f}" for a in seg_stable),
            run_url(cfg, rid)]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/empirics_w1.yaml")
    parser.add_argument("--workers", type=int, default=15)
    parser.add_argument("--no-wandb", action="store_true")
    args = parser.parse_args()
    with open(args.config, encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    cc = cfg["cifar"]
    variants = [(f"g{str(g).replace('.', 'p')}", g, False) for g in cc["fixed_gammas"]]
    variants.append(("learned", cc["learned"]["gamma_init"], True))
    jobs = [(cfg, n, g, learn, s, not args.no_wandb) for n, g, learn in variants for s in cc["seeds"]]
    with ProcessPoolExecutor(args.workers) as pool:
        rows = list(pool.map(run_job, jobs))
    os.makedirs(OUT_DIR, exist_ok=True)
    with open(f"{OUT_DIR}/w1_cifar.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["variant", "gamma", "seed", "acc_all", "acc_stable", "acc_new", "final_gamma",
                    "acc_stable_per_task", "wandb_url"])
        w.writerows(rows)
    for r in rows:
        print(r[:7])


if __name__ == "__main__":
    main()
