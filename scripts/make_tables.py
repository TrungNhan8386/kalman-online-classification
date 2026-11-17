"""Build the comparison tables (paper vs team, relative deviation, W&B links) as Markdown."""
import csv
import os
from collections import defaultdict

import numpy as np

# Average online accuracy (%) of Table 1, "No backbone finetuning" rows.
PAPER = {
    ("stationary", "kf_stationary"): 11.63, ("non_stationary", "kf_stationary"): 13.73,
    ("stationary", "kf_fixed_gamma"): 9.1, ("non_stationary", "kf_fixed_gamma"): 31.9,
    ("stationary", "kf_learned"): 11.24, ("non_stationary", "kf_learned"): 33.3,
}
NAMES = {"kf_stationary": "KF, γ = 1", "kf_fixed_gamma": "KF, γ = 0.999 cố định",
         "kf_learned": "KF, γ học được", "online_sgd": "Online SGD tuyến tính (baseline của nhóm)"}
SETTING_NAMES = {"stationary": "Stationary CIFAR-100", "non_stationary": "Non-stationary CIFAR-100"}


def load(path: str, suffix: str = ""):
    """Group accuracies and W&B links of a results CSV by (setting, variant)."""
    acc, urls = defaultdict(list), defaultdict(list)
    with open(path, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            key = (r["setting"], r["variant"].removesuffix(suffix))
            acc[key].append(100 * float(r["avg_online_accuracy"]))
            urls[key].append(r["wandb_url"])
    return acc, urls


def table(path: str, suffix: str = "") -> str:
    """Markdown table of one results CSV against the paper."""
    acc, urls = load(path, suffix)
    lines = ["| Stream | Phương pháp | Paper (%) | Nhóm (%, 3 seed) | Độ lệch tương đối | W&B runs |",
             "|---|---|---|---|---|---|"]
    for setting in SETTING_NAMES:
        for name in NAMES:
            if (setting, name) not in acc:
                continue
            a = acc[(setting, name)]
            m, s = np.mean(a), np.std(a)
            p = PAPER.get((setting, name))
            dev = f"{(m - p) / p * 100:+.1f}%" if p else "—"
            links = " ".join(f"[s{i}]({u})" for i, u in enumerate(urls[(setting, name)]) if u)
            lines.append(f"| {SETTING_NAMES[setting]} | {NAMES[name]} | {p if p else '—'} | "
                         f"{m:.2f} ± {s:.2f} | {dev} | {links} |")
    return "\n".join(lines)


def sweep_table(path: str) -> str:
    """Markdown table of the fixed-gamma sensitivity sweep."""
    acc, urls = load(path)
    gammas = sorted({float(v.split("-")[-1]) for _, v in acc})
    lines = ["| γ cố định | " + " | ".join(SETTING_NAMES.values()) + " |",
             "|---|---|---|"]
    for g in gammas:
        cells = []
        for setting in SETTING_NAMES:
            a = acc.get((setting, f"fixed-gamma-{g}"), [])
            cells.append(f"{np.mean(a):.2f} ± {np.std(a):.2f}" if a else "—")
        lines.append(f"| {g} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


if __name__ == "__main__":
    parts = []
    if os.path.exists("results/cifar100_table.csv"):
        parts += ["## Thí nghiệm 2 — siêu tham số chọn theo MDL (giao thức của paper)", "",
                  table("results/cifar100_table.csv")]
    if os.path.exists("results/cifar100_table_acc.csv"):
        parts += ["", "## Thí nghiệm 2b — siêu tham số chọn theo accuracy (phân tích độ lệch)", "",
                  table("results/cifar100_table_acc.csv", "-accsel")]
    if os.path.exists("results/cifar100_sweep.csv"):
        parts += ["", "## Thí nghiệm 3 — sweep γ cố định (average online accuracy, %)", "",
                  sweep_table("results/cifar100_sweep.csv")]
    with open("results/tables.md", "w", encoding="utf-8") as f:
        f.write("\n".join(parts) + "\n")
    print("written results/tables.md")
