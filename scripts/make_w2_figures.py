"""Figures and tables for W2 (issue #4), built from results/empirics/w2_*.csv.

Writes results/figures/w2_*.png and results/empirics/w2_tables.md. The CIFAR figure and
table are produced only when results/empirics/w2_cifar.csv exists.
"""
import argparse
import csv
import os
from collections import defaultdict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

D = "results/empirics"
FIG = "results/figures"
COLORS = {"gamma1": "#1f77b4", "learned-r0.01": "#ffbb78", "learned-r0.1": "#ff7f0e",
          "learned-r1.0": "#d62728", "learned-s2": "#2ca02c", "mixture": "#9467bd",
          "mixture-share0.0": "#9467bd", "mixture-share0.01": "#8c564b"}
LABELS = {"gamma1": "γ = 1", "learned-r0.01": "γ học được, ρ=0.01", "learned-r0.1": "γ học được, ρ=0.1",
          "learned-r1.0": "γ học được, ρ=1", "learned-s2": "(a) học thêm σ²", "mixture": "(b) trộn γ=1 và γ học được",
          "mixture-share0.0": "(b) trộn, share=0", "mixture-share0.01": "(b) trộn, share=0.01"}


def read(name):
    with open(os.path.join(D, name), encoding="utf-8") as f:
        return list(csv.DictReader(f))


def curves(rows, mult):
    out = defaultdict(lambda: ([], [], []))
    for r in rows:
        if float(r["sigma_mult"]) == mult:
            x, a, g = out[r["method"]]
            x.append(int(r["step_end"])), a.append(float(r["excess_mse"])), g.append(float(r["gamma"]))
    return out


def main():
    argparse.ArgumentParser().parse_args()
    os.makedirs(FIG, exist_ok=True)
    stat, cur = read("w2_synthetic_stationary.csv"), read("w2_curves_stationary.csv")
    drift, dcur = read("w2_synthetic_drift.csv"), read("w2_curves_drift.csv")

    # 1-2: excess MSE and gamma over time, correctly specified sigma^2 and 0.25x
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.5), sharex=True)
    for col, mult in enumerate((1.0, 0.25)):
        c = curves(cur, mult)
        for m in ("gamma1", "learned-r0.01", "learned-r0.1", "learned-r1.0"):
            x, a, g = c[m]
            axes[0, col].loglog(x, a, color=COLORS[m], label=LABELS[m], lw=2)
            axes[1, col].semilogx(x, g, color=COLORS[m], lw=2)
        axes[0, col].set_title(f"σ² của mô hình = {mult:g} × σ² thật")
        axes[1, col].axhline(1, color="gray", ls=":")
        axes[1, col].set_xlabel("số mẫu đã thấy")
    axes[0, 0].set_ylabel("excess MSE (trung bình 5 seed)")
    axes[1, 0].set_ylabel("γ trung bình")
    axes[0, 0].legend(fontsize=9)
    fig.suptitle("W2: dữ liệu không đổi, γ học được không quay về 1")
    fig.tight_layout()
    fig.savefig(f"{FIG}/w2_excess_mse_gamma.png", dpi=150)
    plt.close(fig)

    # 3: sigma^2 sweep
    methods = ["gamma1", "learned-r0.1", "learned-s2", "mixture"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for m in methods:
        rs = sorted([r for r in stat if r["method"] == m], key=lambda r: float(r["sigma_mult"]))
        x = [float(r["sigma_mult"]) for r in rs]
        axes[0].loglog(x, [float(r["excess_mse_tail_mean"]) for r in rs], "o-", color=COLORS[m], label=LABELS[m], lw=2)
        axes[1].semilogx(x, [float(r["gamma_tail_mean"]) for r in rs], "o-", color=COLORS[m], lw=2)
    axes[0].set(xlabel="σ² của mô hình / σ² thật", ylabel="excess MSE ở 20% cuối", title="Độ nhạy với σ²")
    axes[1].set(xlabel="σ² của mô hình / σ² thật", ylabel="γ trung bình ở 20% cuối", title="γ cuối cùng")
    axes[1].axhline(1, color="gray", ls=":")
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(f"{FIG}/w2_sigma_sweep.png", dpi=150)
    plt.close(fig)

    # 4: drift
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    for ax, mult in zip(axes, (1.0, 0.5)):
        for m, (x, a, _) in curves(dcur, mult).items():
            ax.semilogy(x, a, color=COLORS[m], label=LABELS[m], lw=1.6)
        ax.set(xlabel="số mẫu đã thấy", title=f"drift đột ngột, σ² = {mult:g} × σ² thật")
    axes[0].set_ylabel("excess MSE")
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(f"{FIG}/w2_drift.png", dpi=150)
    plt.close(fig)

    # tables
    lines = ["# W2: bảng số liệu (tự sinh bởi scripts/make_w2_figures.py)", "",
             "## Dữ liệu không đổi, hồi quy tuyến tính (5 seed, trung bình ± độ lệch chuẩn)", "",
             "Excess MSE ở 20% cuối của luồng, và γ trung bình ở 20% cuối.", "",
             "| σ² mô hình / thật | Phương pháp | excess MSE (20% cuối) | γ (20% cuối) | log p trung bình |",
             "|---|---|---|---|---|"]
    for r in stat:
        lines.append(f"| {float(r['sigma_mult']):g}× | {LABELS[r['method']]} | "
                     f"{float(r['excess_mse_tail_mean']):.4f} ± {float(r['excess_mse_tail_std']):.4f} | "
                     f"{float(r['gamma_tail_mean']):.3f} | {float(r['logp_avg_mean']):.3f} |")
    lines += ["", "## Drift đột ngột (đổi trọng số mỗi 1000 mẫu, 5 seed)", "",
              "| σ² mô hình / thật | Phương pháp | excess MSE toàn luồng | 100 mẫu sau mỗi lần đổi | 20% cuối |",
              "|---|---|---|---|---|"]
    for r in drift:
        lines.append(f"| {float(r['sigma_mult']):g}× | {LABELS[r['method']]} | "
                     f"{float(r['excess_mse_all_mean']):.4f} | {float(r['excess_mse_after_change_mean']):.4f} | "
                     f"{float(r['excess_mse_tail_mean']):.4f} |")

    cifar_path = os.path.join(D, "w2_cifar.csv")
    if os.path.exists(cifar_path):
        rows = read("w2_cifar.csv")
        s2s = sorted({float(r["sigma2"]) for r in rows})
        fig, ax = plt.subplots(figsize=(6, 4.2))
        lines += ["", "## CIFAR-100 stationary, quét σ² (accuracy online trung bình, %, 3 seed)", "",
                  "| σ² | γ = 1 | γ học được | γ cuối (học được) |", "|---|---|---|---|"]
        for meth, color, lab in (("gamma1", COLORS["gamma1"], "γ = 1"), ("learned", COLORS["learned-r0.1"], "γ học được")):
            mu, sd = [], []
            for s2 in s2s:
                a = np.array([float(r["avg_online_accuracy"]) for r in rows if float(r["sigma2"]) == s2 and r["method"] == meth]) * 100
                mu.append(a.mean()), sd.append(a.std())
            ax.errorbar(s2s, mu, yerr=sd, fmt="o-", color=color, label=lab, capsize=3, lw=2)
        for s2 in s2s:
            cell = {}
            for meth in ("gamma1", "learned"):
                a = np.array([float(r["avg_online_accuracy"]) for r in rows if float(r["sigma2"]) == s2 and r["method"] == meth]) * 100
                cell[meth] = f"{a.mean():.2f} ± {a.std():.2f}"
            g = np.mean([float(r["final_gamma"]) for r in rows if float(r["sigma2"]) == s2 and r["method"] == "learned"])
            lines.append(f"| {s2:g} | {cell['gamma1']} | {cell['learned']} | {g:.4f} |")
        ax.set(xscale="log", xlabel="σ² của likelihood Gauss", ylabel="accuracy online trung bình (%)",
               title="CIFAR-100 không đổi: độ nhạy với σ²")
        ax.legend()
        fig.tight_layout()
        fig.savefig(f"{FIG}/w2_cifar_sigma.png", dpi=150)
        plt.close(fig)
    with open(os.path.join(D, "w2_tables.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("wrote figures and", os.path.join(D, "w2_tables.md"))


if __name__ == "__main__":
    main()
