## Thí nghiệm 2 — siêu tham số chọn theo MDL (giao thức của paper)

| Stream | Phương pháp | Paper (%) | Nhóm (%, 3 seed) | Độ lệch tương đối | W&B runs |
|---|---|---|---|---|---|
| Stationary CIFAR-100 | KF, γ = 1 | 11.63 | 13.94 ± 0.18 | +19.8% | [s0](https://forge.coreweave.com/wandb/nhan-ng-hcmus/kalman-online-classification/runs/ep2ddn6r) [s1](https://forge.coreweave.com/wandb/nhan-ng-hcmus/kalman-online-classification/runs/g3dw0ptc) [s2](https://forge.coreweave.com/wandb/nhan-ng-hcmus/kalman-online-classification/runs/y95yf1xi) |
| Stationary CIFAR-100 | KF, γ = 0.999 cố định | 9.1 | 9.28 ± 0.18 | +2.0% | [s0](https://forge.coreweave.com/wandb/nhan-ng-hcmus/kalman-online-classification/runs/2t56wihs) [s1](https://forge.coreweave.com/wandb/nhan-ng-hcmus/kalman-online-classification/runs/9cposvrb) [s2](https://forge.coreweave.com/wandb/nhan-ng-hcmus/kalman-online-classification/runs/ijsc8lpt) |
| Stationary CIFAR-100 | KF, γ học được | 11.24 | 7.91 ± 0.15 | -29.7% | [s0](https://forge.coreweave.com/wandb/nhan-ng-hcmus/kalman-online-classification/runs/uut1ydu7) [s1](https://forge.coreweave.com/wandb/nhan-ng-hcmus/kalman-online-classification/runs/fvuacwn5) [s2](https://forge.coreweave.com/wandb/nhan-ng-hcmus/kalman-online-classification/runs/60fiujdi) |
| Stationary CIFAR-100 | Online SGD tuyến tính (baseline của nhóm) | — | 4.72 ± 0.38 | — | [s0](https://forge.coreweave.com/wandb/nhan-ng-hcmus/kalman-online-classification/runs/hhodx65n) [s1](https://forge.coreweave.com/wandb/nhan-ng-hcmus/kalman-online-classification/runs/p7eimnv0) [s2](https://forge.coreweave.com/wandb/nhan-ng-hcmus/kalman-online-classification/runs/hw54468h) |
| Non-stationary CIFAR-100 | KF, γ = 1 | 13.73 | 12.45 ± 0.14 | -9.3% | [s0](https://forge.coreweave.com/wandb/nhan-ng-hcmus/kalman-online-classification/runs/bhld8srj) [s1](https://forge.coreweave.com/wandb/nhan-ng-hcmus/kalman-online-classification/runs/v173x0d2) [s2](https://forge.coreweave.com/wandb/nhan-ng-hcmus/kalman-online-classification/runs/islj4bij) |
| Non-stationary CIFAR-100 | KF, γ = 0.999 cố định | 31.9 | 25.28 ± 0.95 | -20.8% | [s0](https://forge.coreweave.com/wandb/nhan-ng-hcmus/kalman-online-classification/runs/zl6xhke0) [s1](https://forge.coreweave.com/wandb/nhan-ng-hcmus/kalman-online-classification/runs/43mbksqj) [s2](https://forge.coreweave.com/wandb/nhan-ng-hcmus/kalman-online-classification/runs/y6e9ndfr) |
| Non-stationary CIFAR-100 | KF, γ học được | 33.3 | 20.20 ± 0.87 | -39.3% | [s0](https://forge.coreweave.com/wandb/nhan-ng-hcmus/kalman-online-classification/runs/k72496w9) [s1](https://forge.coreweave.com/wandb/nhan-ng-hcmus/kalman-online-classification/runs/t3nl6w1t) [s2](https://forge.coreweave.com/wandb/nhan-ng-hcmus/kalman-online-classification/runs/c0md8j2p) |
| Non-stationary CIFAR-100 | Online SGD tuyến tính (baseline của nhóm) | — | 14.92 ± 0.40 | — | [s0](https://forge.coreweave.com/wandb/nhan-ng-hcmus/kalman-online-classification/runs/3tdkc5xo) [s1](https://forge.coreweave.com/wandb/nhan-ng-hcmus/kalman-online-classification/runs/w7xiuw6f) [s2](https://forge.coreweave.com/wandb/nhan-ng-hcmus/kalman-online-classification/runs/amm357hr) |

## Thí nghiệm 2b — siêu tham số chọn theo accuracy (phân tích độ lệch)

| Stream | Phương pháp | Paper (%) | Nhóm (%, 3 seed) | Độ lệch tương đối | W&B runs |
|---|---|---|---|---|---|
| Stationary CIFAR-100 | KF, γ = 1 | 11.63 | 14.38 ± 0.07 | +23.7% | [s0](https://forge.coreweave.com/wandb/nhan-ng-hcmus/kalman-online-classification/runs/ahg3btq8) [s1](https://forge.coreweave.com/wandb/nhan-ng-hcmus/kalman-online-classification/runs/p038mgku) [s2](https://forge.coreweave.com/wandb/nhan-ng-hcmus/kalman-online-classification/runs/du3ahnvu) |
| Stationary CIFAR-100 | KF, γ = 0.999 cố định | 9.1 | 9.28 ± 0.18 | +2.0% | [s0](https://forge.coreweave.com/wandb/nhan-ng-hcmus/kalman-online-classification/runs/yf17qjcc) [s1](https://forge.coreweave.com/wandb/nhan-ng-hcmus/kalman-online-classification/runs/yc9wnz5j) [s2](https://forge.coreweave.com/wandb/nhan-ng-hcmus/kalman-online-classification/runs/gfd3hu58) |
| Stationary CIFAR-100 | KF, γ học được | 11.24 | 12.66 ± 0.31 | +12.6% | [s0](https://forge.coreweave.com/wandb/nhan-ng-hcmus/kalman-online-classification/runs/2nqfqn2u) [s1](https://forge.coreweave.com/wandb/nhan-ng-hcmus/kalman-online-classification/runs/6jokcjhf) [s2](https://forge.coreweave.com/wandb/nhan-ng-hcmus/kalman-online-classification/runs/e43dvuzk) |
| Stationary CIFAR-100 | Online SGD tuyến tính (baseline của nhóm) | — | 5.18 ± 0.26 | — | [s0](https://forge.coreweave.com/wandb/nhan-ng-hcmus/kalman-online-classification/runs/kz2ap9q5) [s1](https://forge.coreweave.com/wandb/nhan-ng-hcmus/kalman-online-classification/runs/91xjj5eu) [s2](https://forge.coreweave.com/wandb/nhan-ng-hcmus/kalman-online-classification/runs/dh1xe1t1) |
| Non-stationary CIFAR-100 | KF, γ = 1 | 13.73 | 12.59 ± 0.14 | -8.3% | [s0](https://forge.coreweave.com/wandb/nhan-ng-hcmus/kalman-online-classification/runs/izervqcd) [s1](https://forge.coreweave.com/wandb/nhan-ng-hcmus/kalman-online-classification/runs/7wkwtt7c) [s2](https://forge.coreweave.com/wandb/nhan-ng-hcmus/kalman-online-classification/runs/cvzfn9ui) |
| Non-stationary CIFAR-100 | KF, γ = 0.999 cố định | 31.9 | 29.71 ± 0.72 | -6.9% | [s0](https://forge.coreweave.com/wandb/nhan-ng-hcmus/kalman-online-classification/runs/a4k8s1cg) [s1](https://forge.coreweave.com/wandb/nhan-ng-hcmus/kalman-online-classification/runs/baz476lu) [s2](https://forge.coreweave.com/wandb/nhan-ng-hcmus/kalman-online-classification/runs/w3wllfbh) |
| Non-stationary CIFAR-100 | KF, γ học được | 33.3 | 38.30 ± 0.61 | +15.0% | [s0](https://forge.coreweave.com/wandb/nhan-ng-hcmus/kalman-online-classification/runs/j2mlt24t) [s1](https://forge.coreweave.com/wandb/nhan-ng-hcmus/kalman-online-classification/runs/28rvqt75) [s2](https://forge.coreweave.com/wandb/nhan-ng-hcmus/kalman-online-classification/runs/cvllkk2s) |
| Non-stationary CIFAR-100 | Online SGD tuyến tính (baseline của nhóm) | — | 14.92 ± 0.40 | — | [s0](https://forge.coreweave.com/wandb/nhan-ng-hcmus/kalman-online-classification/runs/9gni6p88) [s1](https://forge.coreweave.com/wandb/nhan-ng-hcmus/kalman-online-classification/runs/mh36xein) [s2](https://forge.coreweave.com/wandb/nhan-ng-hcmus/kalman-online-classification/runs/6vwxd7af) |

## Thí nghiệm 3 — sweep γ cố định (average online accuracy, %)

| γ cố định | Stationary CIFAR-100 | Non-stationary CIFAR-100 |
|---|---|---|
| 0.9 | 0.97 ± 0.05 | 10.11 ± 0.01 |
| 0.99 | 3.20 ± 0.17 | 12.39 ± 0.07 |
| 0.995 | 4.78 ± 0.20 | 14.52 ± 0.37 |
| 0.999 | 9.28 ± 0.18 | 25.28 ± 0.95 |
| 0.9995 | 10.81 ± 0.14 | 29.51 ± 0.96 |
| 0.9999 | 12.90 ± 0.15 | 33.50 ± 0.75 |
| 1.0 | 13.94 ± 0.18 | 9.41 ± 0.23 |
