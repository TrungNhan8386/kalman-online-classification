"""Figures and summary tables of W1 and W3 (issues #3 and #5) from results/empirics/*.csv.

Writes results/figures/w1_synthetic.png, w1_cifar.png, w3_scaling.png and
results/empirics/w1_w3_tables.md (mean ± std over seeds, with W&B links).
"""
import csv
import os
from collections import defaultdict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

FIG, EMP = "results/figures", "results/empirics"
W1_LABELS = {"gamma1": "γ = 1", "shared_grid": "γ chung, dò lưới", "block_oracle": "γ theo khối (oracle)",
             "shared_learned": "γ chung học được (paper)", "coord_learned": "γ theo tọa độ học được (D1)"}
W3_LABELS = {"kalman_fixed": "Kalman, γ cố định", "kalman_learned": "Kalman, γ học được",
             "bayes_forget": "Bayesian Forgetting (nhóm cài)", "sgd": "Online SGD tuyến tính"}


def read(path):
    """Read a CSV file into a list of dicts."""
    with open(path, encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def w1_synthetic(lines):
    """Excess MSE against the drift fraction for every method."""
    rows = read(f"{EMP}/w1_synthetic.csv")
    agg = defaultdict(list)
    url, val = {}, {}
    for r in rows:
        key = (r["method"], float(r["drift_frac"]))
        agg[key].append(float(r["excess_mse"]))
        url[key], val[key] = r["wandb_url"], r["tuned_value"]
    fracs = sorted({k[1] for k in agg})
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    for c, (m, lab) in enumerate(W1_LABELS.items()):
        mu = np.array([np.mean(agg[(m, f)]) for f in fracs])
        sd = np.array([np.std(agg[(m, f)]) for f in fracs])
        for a in ax if m != "gamma1" else ax[:1]:
            a.errorbar(100 * np.array(fracs), mu, yerr=sd, marker="o", capsize=3, label=lab, color=f"C{c}")
    ax[0].set_yscale("log")
    ax[0].set_title("Excess MSE (thang log)")
    ax[1].set_title("Phóng to, bỏ γ = 1")
    for a in ax:
        a.set_xlabel("tỉ lệ tọa độ trôi f (%)")
        a.set_ylabel("excess MSE, trung bình 5 seed")
        a.grid(alpha=0.3)
    ax[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(f"{FIG}/w1_synthetic.png", dpi=150)
    plt.close(fig)

    lines += ["## W1 — hồi quy tuyến tính, chỉ một phần trọng số trôi (excess MSE, 5 seed)", "",
              "| f | " + " | ".join(W1_LABELS.values()) + " | γ chung / γ theo khối |",
              "|---|" + "---|" * (len(W1_LABELS) + 1)]
    for f in fracs:
        cells = [f"{np.mean(agg[(m, f)]):.4f} ± {np.std(agg[(m, f)]):.4f} [run]({url[(m, f)]})"
                 for m in W1_LABELS]
        ratio = np.mean(agg[("shared_grid", f)]) / np.mean(agg[("block_oracle", f)])
        lines.append(f"| {100 * f:.0f}% | " + " | ".join(cells) + f" | {ratio:.2f}× |")
    lines += ["", "Giá trị được chọn trên seed dò 100 (γ cho dò lưới/oracle, ρ cho bản học được):", ""]
    for m in W1_LABELS:
        lines.append(f"- {W1_LABELS[m]}: " + ", ".join(f"f={100 * f:.0f}% → {val[(m, f)]}" for f in fracs))
    lines.append("")


def w1_cifar(lines):
    """Stable-class and new-class online accuracy for each gamma."""
    path = f"{EMP}/w1_cifar.csv"
    if not os.path.exists(path):
        return
    rows = read(path)
    agg = defaultdict(lambda: defaultdict(list))
    urls = defaultdict(list)
    order = []
    for r in rows:
        if r["variant"] not in order:
            order.append(r["variant"])
        for k in ("acc_all", "acc_stable", "acc_new", "final_gamma"):
            agg[r["variant"]][k].append(float(r[k]))
        urls[r["variant"]].append(r["wandb_url"])
    names = {v: ("γ học được" if v == "learned" else "γ = " + v[1:].replace("p", ".")) for v in order}
    x = np.arange(len(order))
    fig, ax = plt.subplots(figsize=(7, 4))
    for i, (k, lab) in enumerate([("acc_stable", "50 lớp cố định"), ("acc_new", "50 lớp mới")]):
        mu = [100 * np.mean(agg[v][k]) for v in order]
        sd = [100 * np.std(agg[v][k]) for v in order]
        ax.bar(x + (i - 0.5) * 0.38, mu, 0.38, yerr=sd, capsize=3, label=lab)
    ax.set_xticks(x, [names[v] for v in order])
    ax.set_ylabel("online accuracy (%), 3 seed")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(f"{FIG}/w1_cifar.png", dpi=150)
    plt.close(fig)
    lines += ["## W1 — CIFAR-100, 50 lớp cố định + 50 lớp mới theo 5 task (online accuracy %, 3 seed)", "",
              "| Biến thể | Lớp cố định | Lớp mới | Toàn bộ | γ cuối | W&B |", "|---|---|---|---|---|---|"]
    for v in order:
        a = agg[v]
        links = " ".join(f"[s{i}]({u})" for i, u in enumerate(urls[v]))
        lines.append(f"| {names[v]} | {100 * np.mean(a['acc_stable']):.2f} ± {100 * np.std(a['acc_stable']):.2f}"
                     f" | {100 * np.mean(a['acc_new']):.2f} ± {100 * np.std(a['acc_new']):.2f}"
                     f" | {100 * np.mean(a['acc_all']):.2f} ± {100 * np.std(a['acc_all']):.2f}"
                     f" | {np.mean(a['final_gamma']):.5f} | {links} |")
    lines.append("")


def w3(lines):
    """Time per example and state size against m."""
    if not os.path.exists(f"{EMP}/w3_scaling.csv"):
        return
    rows = read(f"{EMP}/w3_scaling.csv")
    by = defaultdict(dict)
    url = {}
    for r in rows:
        by[r["method"]][int(r["m"])] = (float(r["ms_per_example"]), float(r["state_MiB"]))
        url[r["method"]] = r["wandb_url"]
    dims = sorted(next(iter(by.values())))
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    for m, lab in W3_LABELS.items():
        ax.plot(dims, [by[m][d][0] for d in dims], marker="o", label=lab)
    ref = np.array(dims, dtype=float)
    k0 = by["kalman_fixed"][dims[-1]][0]
    ax.plot(ref, k0 * (ref / ref[-1]) ** 2, "k:", lw=1, label="tham chiếu ∝ m²")
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xlabel("số chiều đặc trưng m (K = 100)")
    ax.set_ylabel("ms mỗi mẫu (1 luồng CPU)")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3, which="both")
    fig.tight_layout()
    fig.savefig(f"{FIG}/w3_scaling.png", dpi=150)
    plt.close(fig)
    lines += ["## W3 — thời gian mỗi mẫu (ms, 1 luồng CPU, trung vị 5 lần đo) và bộ nhớ trạng thái", "",
              "| m | " + " | ".join(f"[{W3_LABELS[m]}]({url[m]})" for m in W3_LABELS)
              + " | Kalman / SGD | BF / Kalman | Bộ nhớ Kalman (MiB) |", "|---|" + "---|" * (len(W3_LABELS) + 3)]
    for d in dims:
        t = {m: by[m][d][0] for m in W3_LABELS}
        lines.append(f"| {d} | " + " | ".join(f"{t[m]:.3f}" for m in W3_LABELS)
                     + f" | {t['kalman_fixed'] / t['sgd']:.1f}× | {t['bayes_forget'] / t['kalman_fixed']:.1f}×"
                     + f" | {by['kalman_fixed'][d][1]:.2f} |")
    lines.append("")


def main():
    os.makedirs(FIG, exist_ok=True)
    lines = ["# Bảng kết quả W1 và W3 (sinh bởi scripts/make_empirics_figures.py)", ""]
    w1_synthetic(lines)
    w1_cifar(lines)
    w3(lines)
    with open(f"{EMP}/w1_w3_tables.md", "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines))
    print(f"wrote {EMP}/w1_w3_tables.md and figures in {FIG}")


if __name__ == "__main__":
    main()
