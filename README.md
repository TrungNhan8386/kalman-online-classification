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
│   ├── cifar100_hparams_acc.yaml  # siêu tham số chọn theo accuracy (phân tích độ lệch)
│   ├── empirics_w1.yaml           # W1: một γ chung khi chỉ một phần trọng số trôi
│   └── empirics_w3.yaml           # W3: đo thời gian mỗi mẫu theo m
├── scripts/
│   ├── run_timeseries.py          # thí nghiệm 1
│   ├── extract_features.py        # feature cố định từ ResNet-18 khởi tạo ngẫu nhiên
│   ├── select_hparams.py          # grid search theo tiêu chí MDL (Phụ lục F.1)
│   ├── run_cifar100.py            # thí nghiệm 2 (--mode table / table_acc) và 3 (--mode sweep)
│   ├── make_tables.py             # bảng so sánh paper vs nhóm -> results/tables.md
│   ├── make_figures.py            # hình cho deck -> results/figures/
│   ├── run_w1_synthetic.py        # W1: hồi quy với f% tọa độ trôi
│   ├── run_w1_cifar.py            # W1: CIFAR-100, 50 lớp cố định + 50 lớp mới
│   ├── run_w3_scaling.py          # W3: thời gian và bộ nhớ theo m
│   └── make_empirics_figures.py   # bảng/hình W1, W3 -> results/empirics/, results/figures/
├── src/kfoc/
│   ├── kalman.py                  # Kalman filter: hồi quy (Sec. 2, App. B) và phân loại (Sec. 2.1)
│   ├── cifar.py                   # đánh giá prequential theo chunk, baseline online SGD tuyến tính
│   ├── data.py                    # chuỗi thời gian App. E, dựng stream CIFAR-100, tải dữ liệu HF
│   ├── percoord.py                # Kalman hồi quy với Γ = diag(γ_j): γ cố định, γ chung học được, γ theo tọa độ (D1)
│   ├── forgetting.py              # Bayesian Forgetting dạng precision và SGD từng mẫu (đối chứng cho W3)
│   ├── seed.py, tracking.py, metrics.py, models.py, stream.py
├── results/                       # bảng, hình, log của mọi lần chạy (results/empirics/ cho chặng phê bình)
├── research/critique.md           # phê bình lý thuyết (#2)
├── poster/                        # nội dung chữ và số liệu cho poster (#6)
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

## Phê bình và thực nghiệm chứng minh

Chặng cuối của project: phê bình lý thuyết ([research/critique.md](research/critique.md), #2) rồi chứng minh từng hạn chế bằng thí nghiệm thiết kế riêng cho nó. Mọi run của chặng này có tag W&B `empirics` cùng tag `W1`…`W4`; seed cố định ghi trong config. Hai hạn chế nổi bật nhất (W1, W2) lên poster; W3, W4 được trình bày đầy đủ ở đây theo yêu cầu đề bài.

### Điểm mạnh (có bằng chứng)

1. **Học được tốc độ quên từ dữ liệu.** Trên chuỗi có 7 change-point, γ học được cho log mật độ dự đoán 0.435 so với −0.909 khi γ = 1 ([t3lsfign](https://forge.coreweave.com/wandb/nhan-ng-hcmus/kalman-online-classification/runs/t3lsfign), [x1s9tyb2](https://forge.coreweave.com/wandb/nhan-ng-hcmus/kalman-online-classification/runs/x1s9tyb2)).
2. **Thắng rõ trên dữ liệu không dừng.** Split-CIFAR100, γ học được đạt 38.30 ± 0.61% so với 12.59 ± 0.14% của γ = 1 ([results/tables.md](results/tables.md), thí nghiệm 2b).
3. **Thứ tự phương pháp khớp paper** (γ = 1 < γ = 0.999 < γ học được) trên non-stationary khi siêu tham số chọn theo accuracy (thí nghiệm 2b).
4. **Rẻ hơn hẳn cách quên dạng precision.** Hiệp phương sai dùng chung cho K lớp cho chi phí O(Km + m²). Đo thực tế (W3 bên dưới): ở m = 512, Kalman 0.53 ms/mẫu so với 5.87 ms/mẫu của Bayesian Forgetting (11×), ở m = 1024 là 22×.

### W1 — Một γ vô hướng cho mọi trọng số (poster, #3)

**Lập luận.** Bước predict nhân cùng γ cho mọi tọa độ (M⁻ = γM, A⁻ = γ²A + (1−γ²)σ_w²I). Khi chỉ một phần trọng số đổi, γ < 1 cần cho phần đổi lại làm quên phần không đổi; một γ chung phải thỏa hiệp. Dự đoán: khoảng cách giữa γ chung tốt nhất và γ theo khối bằng 0 khi f = 0 hoặc f = 100% và dương ở f trung gian.

**Thí nghiệm 1 — hồi quy, f% tọa độ trôi** (`scripts/run_w1_synthetic.py`, m = 20, 6 000 mẫu, f% tọa độ rút lại mỗi 500 bước, mô hình đúng σ² = 0.1, σ_w² = 1; γ và ρ chọn trên seed dò 100, báo cáo 5 seed 0–4). Excess MSE = trung bình (dự đoán − tín hiệu không nhiễu)²:

| f | γ = 1 | γ chung, dò lưới | γ theo khối (oracle) | γ chung học được (paper) | γ theo tọa độ học được (D1) | γ chung / khối |
|---|---|---|---|---|---|---|
| 0% | 0.0043 | 0.0043 | 0.0043 | 0.0070 | 0.0052 | 1.00× |
| 10% | 0.1096 | [0.0383](https://forge.coreweave.com/wandb/nhan-ng-hcmus/kalman-online-classification/runs/w1syn-v1-sharedgrid-f010) | [0.0150](https://forge.coreweave.com/wandb/nhan-ng-hcmus/kalman-online-classification/runs/w1syn-v1-blockoracle-f010) | [0.0372](https://forge.coreweave.com/wandb/nhan-ng-hcmus/kalman-online-classification/runs/w1syn-v1-sharedlearned-f010) | [0.0297](https://forge.coreweave.com/wandb/nhan-ng-hcmus/kalman-online-classification/runs/w1syn-v1-coordlearned-f010) | **2.55×** |
| 25% | 0.2422 | [0.0539](https://forge.coreweave.com/wandb/nhan-ng-hcmus/kalman-online-classification/runs/w1syn-v1-sharedgrid-f025) | [0.0280](https://forge.coreweave.com/wandb/nhan-ng-hcmus/kalman-online-classification/runs/w1syn-v1-blockoracle-f025) | [0.0558](https://forge.coreweave.com/wandb/nhan-ng-hcmus/kalman-online-classification/runs/w1syn-v1-sharedlearned-f025) | [0.0481](https://forge.coreweave.com/wandb/nhan-ng-hcmus/kalman-online-classification/runs/w1syn-v1-coordlearned-f025) | 1.92× |
| 50% | 0.4599 | [0.0772](https://forge.coreweave.com/wandb/nhan-ng-hcmus/kalman-online-classification/runs/w1syn-v1-sharedgrid-f050) | [0.0533](https://forge.coreweave.com/wandb/nhan-ng-hcmus/kalman-online-classification/runs/w1syn-v1-blockoracle-f050) | [0.0806](https://forge.coreweave.com/wandb/nhan-ng-hcmus/kalman-online-classification/runs/w1syn-v1-sharedlearned-f050) | [0.0766](https://forge.coreweave.com/wandb/nhan-ng-hcmus/kalman-online-classification/runs/w1syn-v1-coordlearned-f050) | 1.45× |
| 75% | 0.7001 | [0.1002](https://forge.coreweave.com/wandb/nhan-ng-hcmus/kalman-online-classification/runs/w1syn-v1-sharedgrid-f075) | [0.0857](https://forge.coreweave.com/wandb/nhan-ng-hcmus/kalman-online-classification/runs/w1syn-v1-blockoracle-f075) | [0.1025](https://forge.coreweave.com/wandb/nhan-ng-hcmus/kalman-online-classification/runs/w1syn-v1-sharedlearned-f075) | [0.1019](https://forge.coreweave.com/wandb/nhan-ng-hcmus/kalman-online-classification/runs/w1syn-v1-coordlearned-f075) | 1.17× |
| 100% | 0.9284 | [0.1164](https://forge.coreweave.com/wandb/nhan-ng-hcmus/kalman-online-classification/runs/w1syn-v1-sharedgrid-f100) | [0.1164](https://forge.coreweave.com/wandb/nhan-ng-hcmus/kalman-online-classification/runs/w1syn-v1-blockoracle-f100) | [0.1200](https://forge.coreweave.com/wandb/nhan-ng-hcmus/kalman-online-classification/runs/w1syn-v1-sharedlearned-f100) | [0.1242](https://forge.coreweave.com/wandb/nhan-ng-hcmus/kalman-online-classification/runs/w1syn-v1-coordlearned-f100) | 1.00× |

Độ lệch chuẩn qua seed và link của mọi ô trong [results/empirics/w1_w3_tables.md](results/empirics/w1_w3_tables.md); hình [results/figures/w1_synthetic.png](results/figures/w1_synthetic.png). Dự đoán được xác nhận: khoảng cách lớn nhất ở f = 10% (2.55×) và bằng 1.00× ở hai đầu.

**Thí nghiệm 2 — CIFAR-100, 50 lớp cố định + 50 lớp mới** (`scripts/run_w1_cifar.py`, feature ResNet-18 ngẫu nhiên cố định như phần tái lập; 50 nhãn chẵn có mặt đều suốt stream, 50 nhãn lẻ đến theo 5 task 10 lớp; mọi biến thể dùng chung σ_w² = 0.1, σ² = 0.01, không α; 3 seed). Online accuracy (%):

| Biến thể | Lớp cố định | Lớp mới | Toàn bộ | W&B |
|---|---|---|---|---|
| γ = 1 | **8.12 ± 0.15** | 16.67 ± 0.19 | 12.39 ± 0.17 | [s0](https://forge.coreweave.com/wandb/nhan-ng-hcmus/kalman-online-classification/runs/w1cifar-v1-g1p0-s0) [s1](https://forge.coreweave.com/wandb/nhan-ng-hcmus/kalman-online-classification/runs/w1cifar-v1-g1p0-s1) [s2](https://forge.coreweave.com/wandb/nhan-ng-hcmus/kalman-online-classification/runs/w1cifar-v1-g1p0-s2) |
| γ = 0.9999 | 1.89 ± 0.15 | **36.89 ± 0.62** | 19.39 ± 0.38 | [s0](https://forge.coreweave.com/wandb/nhan-ng-hcmus/kalman-online-classification/runs/w1cifar-v1-g0p9999-s0) [s1](https://forge.coreweave.com/wandb/nhan-ng-hcmus/kalman-online-classification/runs/w1cifar-v1-g0p9999-s1) [s2](https://forge.coreweave.com/wandb/nhan-ng-hcmus/kalman-online-classification/runs/w1cifar-v1-g0p9999-s2) |
| γ = 0.9995 | 1.18 ± 0.08 | 27.85 ± 0.63 | 14.52 ± 0.32 | [s0](https://forge.coreweave.com/wandb/nhan-ng-hcmus/kalman-online-classification/runs/w1cifar-v1-g0p9995-s0) [s1](https://forge.coreweave.com/wandb/nhan-ng-hcmus/kalman-online-classification/runs/w1cifar-v1-g0p9995-s1) [s2](https://forge.coreweave.com/wandb/nhan-ng-hcmus/kalman-online-classification/runs/w1cifar-v1-g0p9995-s2) |
| γ = 0.999 | 1.15 ± 0.11 | 20.74 ± 0.87 | 10.94 ± 0.41 | [s0](https://forge.coreweave.com/wandb/nhan-ng-hcmus/kalman-online-classification/runs/w1cifar-v1-g0p999-s0) [s1](https://forge.coreweave.com/wandb/nhan-ng-hcmus/kalman-online-classification/runs/w1cifar-v1-g0p999-s1) [s2](https://forge.coreweave.com/wandb/nhan-ng-hcmus/kalman-online-classification/runs/w1cifar-v1-g0p999-s2) |
| γ học được | 1.31 ± 0.10 | 32.04 ± 0.99 | 16.68 ± 0.52 | [s0](https://forge.coreweave.com/wandb/nhan-ng-hcmus/kalman-online-classification/runs/w1cifar-v1-learned-s0) [s1](https://forge.coreweave.com/wandb/nhan-ng-hcmus/kalman-online-classification/runs/w1cifar-v1-learned-s1) [s2](https://forge.coreweave.com/wandb/nhan-ng-hcmus/kalman-online-classification/runs/w1cifar-v1-learned-s2) |

Mọi γ < 1 kéo accuracy của 50 lớp cố định về gần mức đoán ngẫu nhiên (1%), trong khi lớp mới cần γ < 1. Với γ = 1, accuracy lớp cố định tăng dần qua 5 task (≈ 1.8% → 13.9%); với γ học được nó dao động quanh 1% (cột `acc_stable_per_task` trong [results/empirics/w1_cifar.csv](results/empirics/w1_cifar.csv)). Lưu ý khi đọc: trong mỗi task, một lớp cố định có 100 mẫu còn một lớp mới có 500 mẫu, nên một phần sụt giảm đến từ việc lệch tần suất lớp; nhưng γ = 1 cũng gặp lệch tần suất này mà vẫn giữ được 8.1%, nên khoảng 8.1% → 1.3% là do quên. Hình [results/figures/w1_cifar.png](results/figures/w1_cifar.png).

**Hướng phát triển D1 — γ theo tọa độ** (`src/kfoc/percoord.py`, mode `coord`): Γ = diag(γ_j), M⁻ = ΓM, A⁻ = ΓAΓ + σ_w²(I − Γ²), prior vẫn bất biến, chi phí vẫn O(m²); mỗi δ_j học bằng gradient của log p (đạo hàm kiểm tra bằng sai phân hữu hạn trong `tests/test_percoord.py`). Ở f = 10% giảm excess MSE từ 0.0372 (γ chung học được) xuống 0.0297 (−20%), nhưng vẫn cách xa oracle 0.0150 và mất lợi thế khi f ≥ 75%: m tham số học bằng gradient một mẫu thì nhiễu hơn. Bước tiếp theo hợp lý là γ theo nhóm (ví dụ một γ cho mỗi lớp, tức mỗi cột của M) để giảm số tham số.

### W2 — γ học được không quay về 1 trên dữ liệu không đổi (poster, #4)

Lập luận đầy đủ ở [research/critique.md](research/critique.md) mục 3: gradient một mẫu có nhiễu cộng phép chiếu δ ≥ 0 tạo bước ngẫu nhiên có chắn phản xạ, nên E[δ] > 0; σ² đặt thấp đẩy γ xuống thêm. Code, test và bảng đầy đủ thuộc PR #13 (`src/kfoc/w2.py`, `scripts/run_w2_synthetic.py`, `scripts/run_w2_cifar.py`, [results/empirics/w2_tables.md](results/empirics/w2_tables.md)).

**Thí nghiệm 1 — hồi quy tuyến tính không đổi** (m = 20, 5 000 mẫu, σ² thật = 0.25, 5 seed; excess MSE và γ trung bình ở 20% cuối luồng):

| σ² mô hình / thật | γ = 1 | γ học được, ρ = 0.01 | ρ = 0.1 | ρ = 1 |
|---|---|---|---|---|
| 0.25× | 0.0012 | 0.367 (γ = 0.957) | 0.589 (γ = 0.879) | 0.976 (γ = 0.286) |
| **1× (đúng)** | [0.0012](https://forge.coreweave.com/wandb/nhan-ng-hcmus/kalman-online-classification/runs/w2syn-v1-stationary-gamma1-m1p0) | [0.125 (γ = 0.993)](https://forge.coreweave.com/wandb/nhan-ng-hcmus/kalman-online-classification/runs/w2syn-v1-stationary-learned-r0p01-m1p0) | [0.337 (γ = 0.958)](https://forge.coreweave.com/wandb/nhan-ng-hcmus/kalman-online-classification/runs/w2syn-v1-stationary-learned-r0p1-m1p0) | [0.813 (γ = 0.655)](https://forge.coreweave.com/wandb/nhan-ng-hcmus/kalman-online-classification/runs/w2syn-v1-stationary-learned-r1p0-m1p0) |
| 4× | 0.0012 | 0.012 (γ = 1.000) | 0.041 (γ = 0.999) | 0.181 (γ = 0.986) |

Dự đoán được xác nhận: ngay cả khi σ² đúng, γ học được dừng dưới 1 và excess MSE lớn hơn γ = 1 từ ≈ 100× (ρ = 0.01) đến ≈ 680× (ρ = 1); σ² đặt thấp thì tệ hơn, σ² đặt cao thì gần như không hại (không đối xứng). Nhận định "trong trường hợp xấu nhất có thể quay về γ = 1" của paper (mục 4.2.1) không đúng với cách học γ bằng SGD một mẫu.

**Thí nghiệm 2 — CIFAR-100 không đổi, quét σ²** (`scripts/run_w2_cifar.py`, stream stationary của phần tái lập, các siêu tham số khác lấy từ `configs/cifar100_hparams.yaml`, 3 seed; average online accuracy %):

| σ² | γ = 1 | γ học được | γ cuối (học được) |
|---|---|---|---|
| 0.003 | **14.31 ± 0.08** | 4.40 ± 0.27 | 0.9920 |
| 0.01 | 13.94 ± 0.18 | 4.88 ± 0.24 | 0.9932 |
| 0.03 | 13.23 ± 0.20 | 7.07 ± 0.15 | 0.9969 |
| 0.1 | 11.95 ± 0.26 | 7.91 ± 0.15 | 0.9981 |
| 0.3 | 10.17 ± 0.23 | 6.63 ± 0.23 | 0.9987 |

Trên dữ liệu không hề đổi, γ học được vẫn dừng ở 0.992–0.999 và accuracy thấp hơn γ = 1 ở **mọi** σ²; σ² càng nhỏ thì γ càng thấp và khoảng cách càng lớn (14.31% so với 4.40% ở σ² = 0.003), đúng dự đoán H3. Link W&B từng run trong `results/empirics/w2_cifar.csv` (id `w2cifar-v1-*`), hình `results/figures/w2_cifar_sigma.png`.


**Hướng phát triển D2** (cùng thí nghiệm 1): (a) học thêm σ² online **không** sửa được (γ cuối 0.85–0.93, σ² học được hội tụ về ≈ 0.13 so với 0.25 thật); (b) trộn hai bộ lọc γ = 1 và γ học được theo p(y_n | y_{1:n−1}) trả về đúng excess MSE của γ = 1 (0.0012) khi σ² ≥ 0.5× giá trị thật, nhưng đi theo bộ lọc γ học được khi σ² ≤ 0.25× vì bộ lọc đó có log mật độ dự đoán cao hơn. Khi trọng số đổi đột ngột mỗi 1 000 mẫu, bộ trộn (share = 0.01) vẫn thích nghi: excess MSE toàn luồng 0.347 so với 0.867 của γ = 1 và 0.388 của γ học được.
Ngoài ra, ở thí nghiệm W1 với f = 0, γ chung học được cũng có excess MSE 0.0070 so với 0.0043 của γ = 1 ([run](https://forge.coreweave.com/wandb/nhan-ng-hcmus/kalman-online-classification/runs/w1syn-v1-sharedlearned-f000), [γ = 1](https://forge.coreweave.com/wandb/nhan-ng-hcmus/kalman-online-classification/runs/w1syn-v1-gamma1-f000)).

### W3 — Chi phí O(Km + m²) so với các lựa chọn khác (README, #5)

**Lập luận.** Paper nêu O(m²) mỗi bước cho hồi quy và O(Km + m²) cho phân loại (Titsias et al., mục 2 và 2.1); online SGD tuyến tính là O(Km) và bộ nhớ Km, Kalman cần thêm m² số cho A. Paper **không** so sánh chi phí với Bayesian Forgetting; con số "≈ m³" trong deck và critique là phân tích của nhóm (cài trực tiếp dạng precision phải phân rã Cholesky mỗi bước).

**Thí nghiệm** (`scripts/run_w3_scaling.py`, K = 100, feature ngẫu nhiên, 1 luồng CPU, trung vị 5 lần đo; mỗi phương pháp một run: [Kalman γ cố định](https://forge.coreweave.com/wandb/nhan-ng-hcmus/kalman-online-classification/runs/w3-v1-kalmanfixed), [Kalman γ học được](https://forge.coreweave.com/wandb/nhan-ng-hcmus/kalman-online-classification/runs/w3-v1-kalmanlearned), [Bayesian Forgetting](https://forge.coreweave.com/wandb/nhan-ng-hcmus/kalman-online-classification/runs/w3-v1-bayesforget), [SGD](https://forge.coreweave.com/wandb/nhan-ng-hcmus/kalman-online-classification/runs/w3-v1-sgd)):

| m | Kalman, γ cố định (ms/mẫu) | Kalman, γ học được | Bayesian Forgetting | SGD tuyến tính | Kalman / SGD | BF / Kalman | Bộ nhớ A (MiB) |
|---|---|---|---|---|---|---|---|
| 64 | 0.225 | 0.473 | 0.137 | 0.035 | 6.4× | 0.6× | 0.08 |
| 256 | 0.298 | 0.572 | 1.050 | 0.064 | 4.7× | 3.5× | 0.70 |
| 512 | 0.532 | 0.810 | 5.867 | 0.105 | 5.0× | 11.0× | 2.39 |
| 1024 | 1.416 | 2.013 | 31.666 | 0.674 | 2.1× | 22.4× | 8.78 |
| 2048 | 14.786 | 22.123 | 224.361 | 1.158 | 12.8× | 15.2× | 33.56 |

Bảng đủ (cả m = 128) trong [results/empirics/w1_w3_tables.md](results/empirics/w1_w3_tables.md), hình [results/figures/w3_scaling.png](results/figures/w3_scaling.png). Kết luận:
- Kalman luôn đắt hơn SGD tuyến tính (2–13× mỗi mẫu) và cần bộ nhớ m², 34 MiB ở m = 2048 so với 1.6 MiB của SGD. Từ m = 1024 lên 2048 thời gian Kalman tăng 10× (nhiều hơn mức 4× của m²) vì A không còn vừa cache, nên ở m lớn chi phí thực tế còn tệ hơn bậc lý thuyết.
- So với Bayesian Forgetting, Kalman nhanh hơn 11–22× ở m ≥ 512. Mức chênh này **nhỏ hơn nhiều** so với ước lượng đếm phép nhân trước đây của nhóm (≈ 430× ở m = 512) vì phân rã Cholesky dùng BLAS-3 hiệu quả còn cập nhật hạng 1 của Kalman bị giới hạn bởi băng thông bộ nhớ. Con số 430× trong deck và critique nên được thay bằng số đo này.
- Ở m nhỏ (≤ 128) chi phí bị chi phối bởi overhead Python, nên các tỉ lệ ở đó không phản ánh bậc phức tạp.

### W4 — Kết luận phụ thuộc tiêu chí chọn siêu tham số (README, #5)

**Lập luận.** Paper chọn siêu tham số theo log-prob tích lũy (MDL), theo Phụ lục F.1 của paper (bản ICLR). Với feature ngẫu nhiên, xác suất dự đoán gần đều trên 100 lớp, nên log-prob giữa các cấu hình chênh rất ít và không đi cùng accuracy; khi đó thứ hạng phương pháp phụ thuộc tiêu chí chọn.

**Bằng chứng** (phần tái lập, cùng code và seed, chỉ đổi tiêu chí chọn): trên Split-CIFAR100 với γ học được, chọn theo log-prob cho **20.20 ± 0.87%** ([s0](https://forge.coreweave.com/wandb/nhan-ng-hcmus/kalman-online-classification/runs/k72496w9) [s1](https://forge.coreweave.com/wandb/nhan-ng-hcmus/kalman-online-classification/runs/t3nl6w1t) [s2](https://forge.coreweave.com/wandb/nhan-ng-hcmus/kalman-online-classification/runs/c0md8j2p)), chọn theo accuracy cho **38.30 ± 0.61%** ([s0](https://forge.coreweave.com/wandb/nhan-ng-hcmus/kalman-online-classification/runs/j2mlt24t) [s1](https://forge.coreweave.com/wandb/nhan-ng-hcmus/kalman-online-classification/runs/28rvqt75) [s2](https://forge.coreweave.com/wandb/nhan-ng-hcmus/kalman-online-classification/runs/cvllkk2s)). Theo MDL thì γ học được (20.2%) **thua** γ = 0.999 cố định (25.3%), trái với Bảng 1 của paper; theo accuracy thì thắng (38.3% so với 29.7%). Bảng 170 cấu hình của grid search: [j1vhtapx](https://forge.coreweave.com/wandb/nhan-ng-hcmus/kalman-online-classification/runs/j1vhtapx), [jrem6thx](https://forge.coreweave.com/wandb/nhan-ng-hcmus/kalman-online-classification/runs/jrem6thx). Nguyên nhân chính: cấu hình MDL chọn có calibration α, cấu hình accuracy cao nhất thì không (mục "Các nguồn độ lệch" ở trên).

### Hướng phát triển

- **D1 (cho W1):** γ theo tọa độ hoặc theo nhóm, đã cài và đo ở trên.
- **D2 (cho W2):** trộn hai bộ lọc γ = 1 và γ học được theo p(y_n | y_{1:n−1}) sửa được khi σ² không bị đặt quá thấp; học σ² online không sửa được (W2 ở trên).

### Chạy lại chặng phê bình

```bash
python scripts/run_w1_synthetic.py --workers 24      # W1 hồi quy, ~1 phút
python scripts/extract_features.py                   # nếu chưa có feature
python scripts/run_w1_cifar.py --workers 15          # W1 CIFAR-100, ~15 run
python scripts/run_w3_scaling.py                     # W3, chạy khi máy rảnh, ~5 phút
python scripts/make_empirics_figures.py              # bảng và hình
python -m pytest tests
```

Nhóm chạy với `WANDB_MODE=offline` và id run cố định (`run_version` trong config), rồi `wandb sync wandb/offline-run-*` để đẩy lên project chung, nên link trong bảng trên được biết trước.

### Bảng ánh xạ chặng phê bình → code → W&B

| Thí nghiệm | Script | W&B run | Run cho thấy gì |
|---|---|---|---|
| W1 — hồi quy, f = 10% | `scripts/run_w1_synthetic.py` | [γ chung](https://forge.coreweave.com/wandb/nhan-ng-hcmus/kalman-online-classification/runs/w1syn-v1-sharedgrid-f010), [γ theo khối](https://forge.coreweave.com/wandb/nhan-ng-hcmus/kalman-online-classification/runs/w1syn-v1-blockoracle-f010), [D1](https://forge.coreweave.com/wandb/nhan-ng-hcmus/kalman-online-classification/runs/w1syn-v1-coordlearned-f010) | γ chung sai số gấp 2.55× γ theo khối; D1 giảm 20% so với γ chung học được |
| W1 — hồi quy, f = 0% và 100% | `scripts/run_w1_synthetic.py` | [f0 γ chung](https://forge.coreweave.com/wandb/nhan-ng-hcmus/kalman-online-classification/runs/w1syn-v1-sharedgrid-f000), [f100 γ chung](https://forge.coreweave.com/wandb/nhan-ng-hcmus/kalman-online-classification/runs/w1syn-v1-sharedgrid-f100), [f100 khối](https://forge.coreweave.com/wandb/nhan-ng-hcmus/kalman-online-classification/runs/w1syn-v1-blockoracle-f100) | Hai đầu không có khoảng cách, đúng dự đoán |
| W1 — CIFAR-100 lớp cố định + lớp mới | `scripts/run_w1_cifar.py` | [γ = 1](https://forge.coreweave.com/wandb/nhan-ng-hcmus/kalman-online-classification/runs/w1cifar-v1-g1p0-s0), [γ = 0.9999](https://forge.coreweave.com/wandb/nhan-ng-hcmus/kalman-online-classification/runs/w1cifar-v1-g0p9999-s0), [γ học được](https://forge.coreweave.com/wandb/nhan-ng-hcmus/kalman-online-classification/runs/w1cifar-v1-learned-s0) (seed 0; đủ 3 seed ở bảng trên) | γ < 1 đưa lớp cố định từ 8.1% về ~1–2% trong khi lớp mới cần γ < 1 |
| W2 — hồi quy không đổi | `scripts/run_w2_synthetic.py` (#13) | [γ học được, ρ = 0.1](https://forge.coreweave.com/wandb/nhan-ng-hcmus/kalman-online-classification/runs/w2syn-v1-stationary-learned-r0p1-m1p0), [γ = 1](https://forge.coreweave.com/wandb/nhan-ng-hcmus/kalman-online-classification/runs/w2syn-v1-stationary-gamma1-m1p0) | σ² đúng mà γ vẫn dừng ở 0.958, excess MSE gấp ≈ 280× γ = 1 |
| W2 — CIFAR-100 không đổi | `scripts/run_w2_cifar.py` (#13) | xem `results/empirics/w2_cifar.csv` | accuracy của γ học được so với γ = 1 theo σ² |
| W3 — chi phí theo m | `scripts/run_w3_scaling.py` | [Kalman](https://forge.coreweave.com/wandb/nhan-ng-hcmus/kalman-online-classification/runs/w3-v1-kalmanfixed), [BF](https://forge.coreweave.com/wandb/nhan-ng-hcmus/kalman-online-classification/runs/w3-v1-bayesforget), [SGD](https://forge.coreweave.com/wandb/nhan-ng-hcmus/kalman-online-classification/runs/w3-v1-sgd) | Kalman 2–13× SGD; BF 11–22× Kalman ở m ≥ 512 |
| W4 — tiêu chí chọn | `scripts/run_cifar100.py --mode table / table_acc` | [MDL](https://forge.coreweave.com/wandb/nhan-ng-hcmus/kalman-online-classification/runs/k72496w9), [accuracy](https://forge.coreweave.com/wandb/nhan-ng-hcmus/kalman-online-classification/runs/j2mlt24t) | 20.2% so với 38.3% chỉ do tiêu chí chọn |

Bayesian Forgetting trong `src/kfoc/forgetting.py` do nhóm tự cài từ mô tả của Kurle et al. [7] chỉ để đối chứng chi phí; không có thư viện mới nào ngoài bảng dưới.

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
[7] R. Kurle, B. Cseke, A. Klushyn, P. van der Smagt, and S. Günnemann, "Continual learning with Bayesian neural networks for non-stationary data," in *Proc. ICLR*, 2020.
