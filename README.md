# Kalman Filter for Online Classification of Non-Stationary Data — Reproduction

Term project môn **Introduction to Machine Learning (HCMUS)**: đọc hiểu, tái lập thí nghiệm, phê bình lý thuyết và chứng minh điểm yếu bằng thực nghiệm cho paper:

> M. K. Titsias, A. Galashov, A. Rannen-Triki, R. Pascanu, Y. W. Teh, J. Bornschein, "Kalman Filter for Online Classification of Non-Stationary Data," in *Proc. International Conference on Learning Representations (ICLR)*, 2024. [Poster](https://iclr.cc/virtual/2024/poster/18380) · [arXiv:2306.08448](https://arxiv.org/abs/2306.08448)

- **Nhóm:** Team 4 — Trần Phước Tài, Nguyễn Đặng Hoàng Khang, Nguyễn Trần Trung Nhân
- **W&B project (public):** https://wandb.ai/nhan-ng-hcmus/kalman-online-classification
- **Scope reproduction:** Core scope (xem mục [Scope](#scope))

## Cấu trúc repo

```
.
├── configs/
│   ├── timeseries.yaml            # thí nghiệm 1 (siêu tham số của Phụ lục E)
│   ├── cifar100.yaml              # thí nghiệm 2-3: stream, feature, các biến thể
│   ├── cifar100_hparams.yaml      # siêu tham số chọn theo MDL (do select_hparams.py ghi)
│   └── cifar100_hparams_acc.yaml  # siêu tham số chọn theo accuracy (phân tích độ lệch)
├── scripts/
│   ├── run_timeseries.py          # thí nghiệm 1
│   ├── extract_features.py        # feature cố định từ ResNet-18 khởi tạo ngẫu nhiên
│   ├── select_hparams.py          # grid search theo tiêu chí MDL (Phụ lục F.1)
│   ├── run_cifar100.py            # thí nghiệm 2 (--mode table / table_acc) và 3 (--mode sweep)
│   ├── make_tables.py             # bảng so sánh paper vs nhóm -> results/tables.md
│   └── make_figures.py            # hình cho deck -> results/figures/
├── src/kfoc/
│   ├── kalman.py                  # Kalman filter: hồi quy (Sec. 2, App. B) và phân loại (Sec. 2.1)
│   ├── cifar.py                   # đánh giá prequential theo chunk, baseline online SGD tuyến tính
│   ├── data.py                    # chuỗi thời gian App. E, dựng stream CIFAR-100, tải dữ liệu HF
│   ├── seed.py, tracking.py, metrics.py, models.py, stream.py
├── results/                       # bảng, hình, log của mọi lần chạy
└── tests/                         # kiểm tra đạo hàm theo δ, α và trường hợp γ = 1
```

## Setup

Yêu cầu Python ≥ 3.9 (nhóm dùng 3.13).

```bash
py -3.13 -m venv .venv                       # Linux/macOS: python3 -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python -m pip install -e .
.venv\Scripts\python -m wandb login
```

## Chạy lại toàn bộ

```bash
python scripts/run_timeseries.py                        # thí nghiệm 1, ~10 giây
python scripts/extract_features.py                      # tải CIFAR-100 từ HF, trích feature 3 seed
python scripts/select_hparams.py --workers 12           # grid search MDL, ~20 phút trên 12 nhân CPU
python scripts/run_cifar100.py --mode table             # thí nghiệm 2
python scripts/run_cifar100.py --mode table_acc         # thí nghiệm 2b (phân tích độ lệch)
python scripts/run_cifar100.py --mode sweep             # thí nghiệm 3
python scripts/make_tables.py && python scripts/make_figures.py
python -m pytest tests
```

Thêm `--no-wandb` để chạy mà không log. Toàn bộ chạy trên CPU, không cần GPU.

## Scope

**Core scope.** Hai thí nghiệm chính được tái lập, các thí nghiệm cần fine-tune backbone hoặc hạ tầng lớn được thay bằng một phân tích bổ sung.

| Thí nghiệm trong paper | Nhóm thực hiện |
|---|---|
| Chuỗi thời gian có change-point (Hình 1, Phụ lục E) | **Có** — thí nghiệm 1 |
| CIFAR-100 stationary/non-stationary, backbone cố định (Bảng 1, nhóm "No backbone finetuning") — so sánh chính | **Có** — thí nghiệm 2 |
| CIFAR-100 với backbone fine-tune, có/không replay | Không — cần huấn luyện ResNet-18 online cùng calibration, vượt ngân sách thời gian |
| CLOC (37 triệu ảnh, ResNet-50) | Không — vượt hạ tầng của nhóm |
| *Thay thế:* sweep γ cố định trên cả hai stream | **Có** — thí nghiệm 3 (do nhóm thiết kế) |

## Bảng ánh xạ thí nghiệm → code → W&B

| Thí nghiệm | Script | W&B run | Run cho thấy gì |
|---|---|---|---|
| 1 — chuỗi thời gian, γ học được | `scripts/run_timeseries.py` | [t3lsfign](https://forge.coreweave.com/wandb/nhan-ng-hcmus/kalman-online-classification/runs/t3lsfign) | γ² giảm mạnh tại cả 7 change-point; log mật độ dự đoán trung bình cuối = 0.435 |
| 1 — chuỗi thời gian, γ = 1 | `scripts/run_timeseries.py` | [x1s9tyb2](https://forge.coreweave.com/wandb/nhan-ng-hcmus/kalman-online-classification/runs/x1s9tyb2) | Không có forgetting nên dự đoán trôi chậm theo trung bình toàn cục; log mật độ = −0.909 |
| Grid search theo bậc (bản đầu) | `scripts/select_hparams.py` (commit trước) | [aqehudjb](https://forge.coreweave.com/wandb/nhan-ng-hcmus/kalman-online-classification/runs/aqehudjb), [joaxqeyy](https://forge.coreweave.com/wandb/nhan-ng-hcmus/kalman-online-classification/runs/joaxqeyy) | Dùng chung σ²_w của γ = 1 cho γ học được làm γ học được sụp (1–9%) |
| Grid search theo từng phương pháp | `scripts/select_hparams.py` | [j1vhtapx](https://forge.coreweave.com/wandb/nhan-ng-hcmus/kalman-online-classification/runs/j1vhtapx), [jrem6thx](https://forge.coreweave.com/wandb/nhan-ng-hcmus/kalman-online-classification/runs/jrem6thx) | Bảng 170 cấu hình: log-prob và accuracy chọn ra các cấu hình khác nhau |
| 2 — Bảng 1, chọn theo MDL | `scripts/run_cifar100.py --mode table` | xem [results/tables.md](results/tables.md) | Thứ tự γ = 1 < γ cố định đúng như paper; γ học được thấp hơn γ cố định |
| 2b — Bảng 1, chọn theo accuracy | `scripts/run_cifar100.py --mode table_acc` | xem [results/tables.md](results/tables.md) | γ học được đạt 38.3% (paper 33.3%), thứ tự khớp paper |
| 3 — sweep γ cố định | `scripts/run_cifar100.py --mode sweep` | xem [results/tables.md](results/tables.md) | Non-stationary tốt nhất ở γ = 0.9999 (33.5%), không phải 0.999 như paper chọn |

Tag W&B: `reproduction` cho chặng tái lập (thêm `cifar100`, `timeseries`, `sweep`, `acc-selected`, `hparam-search`), `empirics` cho chặng chứng minh điểm yếu, `smoke-test` cho các run chạy thử.

## Kết quả (average online accuracy, %, trung bình ± độ lệch chuẩn qua 3 seed)

| Stream | Phương pháp | Paper | Nhóm — chọn theo MDL | Nhóm — chọn theo accuracy |
|---|---|---|---|---|
| Stationary | KF, γ = 1 | 11.63 | 13.94 ± 0.18 (+19.8%) | 14.38 ± 0.07 (+23.7%) |
| Stationary | KF, γ = 0.999 | 9.1 | 9.28 ± 0.18 (+2.0%) | 9.28 ± 0.18 (+2.0%) |
| Stationary | KF, γ học được | 11.24 | 7.91 ± 0.15 (−29.7%) | 12.66 ± 0.31 (+12.6%) |
| Non-stationary | KF, γ = 1 | 13.73 | 12.45 ± 0.14 (−9.3%) | 12.59 ± 0.14 (−8.3%) |
| Non-stationary | KF, γ = 0.999 | 31.9 | 25.28 ± 0.95 (−20.8%) | 29.71 ± 0.72 (−6.9%) |
| Non-stationary | KF, γ học được | 33.3 | 20.20 ± 0.87 (−39.3%) | 38.30 ± 0.61 (+15.0%) |

Link W&B của từng seed nằm trong [results/tables.md](results/tables.md); hình nằm trong [results/figures/](results/figures/).

## Các nguồn độ lệch đã xác định

1. **Tiêu chí chọn siêu tham số.** Paper chọn theo log-prob tích lũy (MDL). Với feature ngẫu nhiên, xác suất dự đoán gần đều trên 100 lớp (log-prob quanh −4.4 so với log(1/100) = −4.6), nên khác biệt log-prob giữa các cấu hình rất nhỏ và không đi cùng accuracy: MDL chọn cấu hình có calibration α, còn cấu hình accuracy cao nhất của γ học được lại không dùng α. Đây là nguồn lệch lớn nhất (20.2% so với 38.3%).
2. **Giá trị σ²_w, σ² cho CIFAR không được paper công bố.** Bảng 2 chỉ cho dải learning rate và γ_init. Nhóm tự đặt lưới σ²_w ∈ {0.1, 1, 10, 100}, σ² ∈ {0.01, 0.1}.
3. **Calibration α khi backbone cố định.** Algorithm 1 ghi việc fine-tune α là "optional" và gắn với fine-tune backbone; nhóm đưa α vào lưới tìm kiếm như một lựa chọn (lr_alpha ∈ {0, 0.01}).
4. **Backbone ngẫu nhiên.** Paper không nêu cách khởi tạo, phiên bản torchvision hay chế độ BatchNorm; nhóm dùng `torchvision.models.resnet18(weights=None)` ở chế độ eval, ảnh 32×32 chuẩn hóa theo thống kê CIFAR-100, seed khởi tạo trùng seed của run.
5. **Thứ tự lớp trong Split-CIFAR100.** Nhóm chia theo nhãn 0–9, 10–19, …; paper dẫn Lee et al. (2020) mà không nêu thứ tự.
6. **Baseline Online SGD** trong Bảng 1 của paper fine-tune cả backbone nên không so sánh trực tiếp được; nhóm dùng Online SGD trên cùng feature cố định.

## Tái lập được (reproducibility)

- Seed cố định trong config (`seeds: [0, 1, 2]`); seed quyết định khởi tạo backbone, thứ tự stream và nhiễu Monte Carlo. `kfoc.seed.set_seed` cố định `random`, `numpy`, `torch`.
- CIFAR-100 tải programmatic từ Hugging Face (`uoft-cs/cifar100`), không commit dữ liệu hay feature vào repo.
- Cấu hình đầy đủ của mỗi run được log lên W&B; `tests/` kiểm tra đạo hàm theo δ và α bằng sai phân hữu hạn, và kiểm tra γ = 1 trùng với Bayesian linear regression dạng batch.

## Tái sử dụng thư viện và trích dẫn

| Thành phần | Dùng cho | Nguồn |
|---|---|---|
| NumPy, SciPy (BLAS `dger`) | phép tính ma trận của Kalman filter | [1], [2] |
| PyTorch, torchvision | kiến trúc ResNet-18 khởi tạo ngẫu nhiên để trích feature | [3] |
| Hugging Face `datasets` | tải CIFAR-100 | [4] |
| Weights & Biases | theo dõi thí nghiệm | [5] |
| Matplotlib | vẽ hình | [6] |

Phần đóng góp cốt lõi của paper (Kalman filter trên trọng số tuyến tính, học hệ số forgetting γ, calibration α, xử lý theo chunk) do nhóm tự cài đặt từ mô tả trong paper. Paper không dẫn link code, và nhóm chưa tìm thấy bản cài đặt chính thức công khai (tra cứu ngày 17/11/2026), nên mục so sánh với code gốc không áp dụng.

[1] C. R. Harris et al., "Array programming with NumPy," *Nature*, vol. 585, pp. 357–362, 2020.
[2] P. Virtanen et al., "SciPy 1.0: Fundamental algorithms for scientific computing in Python," *Nature Methods*, vol. 17, pp. 261–272, 2020.
[3] A. Paszke et al., "PyTorch: An imperative style, high-performance deep learning library," in *Proc. NeurIPS*, 2019.
[4] Q. Lhoest et al., "Datasets: A community library for natural language processing," in *Proc. EMNLP: System Demonstrations*, 2021.
[5] L. Biewald, "Experiment tracking with Weights and Biases," 2020. [Online]. Available: https://wandb.ai
[6] J. D. Hunter, "Matplotlib: A 2D graphics environment," *Computing in Science & Engineering*, vol. 9, no. 3, pp. 90–95, 2007.
