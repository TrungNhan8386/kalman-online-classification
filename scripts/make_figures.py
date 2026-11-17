"""Draw the deck figures from the team's own results (results/ -> results/figures/)."""
import csv
import glob
import os
from collections import defaultdict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

OUT = "results/figures"
LABELS = {"kf_stationary": "KF, γ = 1", "kf_fixed_gamma": "KF, γ = 0.999 cố định",
          "kf_learned": "KF, γ học được", "online_sgd": "Online SGD (tuyến tính)"}


def timeseries():
    """Experiment 1: predictions, learned gamma^2 and average log predictive density."""
    a = np.load("results/timeseries-learned-gamma.npz")
    b = np.load("results/timeseries-gamma-1.npz")
    t = np.arange(len(a["y"]))
    fig, ax = plt.subplots(3, 1, figsize=(10, 7.5), sharex=True)
    ax[0].scatter(t, a["y"], s=2, c="0.3", label="quan sát $y_n$")
    ax[0].plot(t, a["mean"], c="tab:orange", lw=1.2, label="dự đoán, γ học được")
    ax[0].fill_between(t, a["mean"] - 2 * a["std"], a["mean"] + 2 * a["std"], color="tab:orange", alpha=0.2)
    ax[0].plot(t, b["mean"], c="tab:blue", lw=1.2, ls="--", label="dự đoán, γ = 1")
    ax[0].legend(loc="upper right", fontsize=8)
    ax[1].plot(t, a["gamma2"], c="tab:orange")
    ax[1].set_ylabel("$γ_n^2$")
    ax[2].plot(t, a["cum"], c="tab:orange", label="γ học được")
    ax[2].plot(t, b["cum"], c="tab:blue", ls="--", label="γ = 1")
    ax[2].set_ylabel("log mật độ dự đoán\ntrung bình tích lũy")
    ax[2].set_ylim(-4, 2)
    ax[2].set_xlabel("bước thời gian n")
    ax[2].legend(fontsize=8)
    for x in a["change_points"]:
        for axi in ax:
            axi.axvline(x, c="red", ls=":", lw=0.8)
    fig.tight_layout()
    fig.savefig(f"{OUT}/exp1_timeseries.png", dpi=200)


def cifar_curves(suffix: str = ""):
    """Experiment 2: average online accuracy and learned gamma along each stream.

    Args:
        suffix: "" for the MDL-selected runs, "-accsel" for the accuracy-selected runs.
    """
    for setting in ["stationary", "non_stationary"]:
        fig, ax = plt.subplots(1, 2, figsize=(11, 4))
        for name, label in LABELS.items():
            files = sorted(glob.glob(f"results/curves/{setting}-{name}{suffix}-seed*.npz"))
            if not files:
                continue
            acc = np.mean([np.load(f)["acc"] for f in files], axis=0)
            seen = 10 * np.arange(1, len(acc) + 1)
            ax[0].plot(seen, acc, label=label)
            if name == "kf_learned":
                g = np.load(files[0])["gamma"]
                ax[1].plot(seen, g, c="tab:green", alpha=0.25, lw=0.5)
                k = 50
                ax[1].plot(seen[k - 1:], np.convolve(g, np.ones(k) / k, mode="valid"), c="tab:green",
                           label="trung bình trượt 500 mẫu")
                ax[1].legend(fontsize=8)
        ax[0].set_xlabel("số mẫu đã thấy")
        ax[0].set_ylabel("average online accuracy")
        ax[0].legend(fontsize=8)
        ax[1].set_xlabel("số mẫu đã thấy")
        ax[1].set_ylabel("γ học được (seed 0)")
        if setting == "non_stationary":
            for i in range(1, 10):
                for axi in ax:
                    axi.axvline(5000 * i, c="red", ls=":", lw=0.8)
        fig.tight_layout()
        fig.savefig(f"{OUT}/exp2_{setting}_curves{suffix}.png", dpi=200)


def sweep():
    """Experiment 3: accuracy as a function of a fixed gamma, against the learned gamma."""
    acc = defaultdict(list)
    with open("results/cifar100_sweep.csv", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            acc[(r["setting"], float(r["variant"].split("-")[-1]))].append(float(r["avg_online_accuracy"]))
    learned = defaultdict(list)
    for path, name, label in [("results/cifar100_table.csv", "kf_learned", "chọn theo MDL"),
                              ("results/cifar100_table_acc.csv", "kf_learned-accsel", "chọn theo accuracy")]:
        if os.path.exists(path):
            with open(path, encoding="utf-8") as f:
                for r in csv.DictReader(f):
                    if r["variant"] == name:
                        learned[(r["setting"], label)].append(float(r["avg_online_accuracy"]))
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    for axi, setting in zip(ax, ["stationary", "non_stationary"]):
        gs = sorted(g for s, g in acc if s == setting)
        m = [100 * np.mean(acc[(setting, g)]) for g in gs]
        sd = [100 * np.std(acc[(setting, g)]) for g in gs]
        x = np.arange(len(gs))
        axi.errorbar(x, m, yerr=sd, marker="o", capsize=3, label="γ cố định")
        for (st, label), v in learned.items():
            if st == setting:
                ls = "--" if "MDL" in label else ":"
                axi.axhline(100 * np.mean(v), c="tab:green", ls=ls, label=f"γ học được ({label})")
        axi.set_xticks(x, [str(g) for g in gs], rotation=30)
        axi.set_xlabel("γ")
        axi.set_ylabel("average online accuracy (%)")
        axi.set_title(setting)
        axi.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(f"{OUT}/exp3_gamma_sweep.png", dpi=200)


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    timeseries()
    if glob.glob("results/curves/*.npz"):
        cifar_curves()
        cifar_curves("-accsel")
    if os.path.exists("results/cifar100_sweep.csv"):
        sweep()
