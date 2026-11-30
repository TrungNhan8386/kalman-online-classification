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

## Phê bình và thực nghiệm chứng minh (chặng poster)

Poster (1 slide A2 dọc) trình bày W1 và W2. W3, W4 được chứng minh ở đây, cạnh bằng chứng. Mọi run của chặng này có tag `empirics` trên W&B; số liệu đầy đủ nằm trong [results/empirics/](results/empirics/).

```bash
python scripts/run_empirics.py heterogeneous      # W1, synthetic
python scripts/run_empirics.py partial-cifar      # W1, CIFAR-100 nửa lớp cố định
python scripts/run_empirics.py stationary         # W2, synthetic
python scripts/run_empirics.py stationary-cifar   # W2, CIFAR-100 không đổi
python scripts/run_empirics.py scaling            # W3, wall-clock theo m
```

Cấu hình trong [configs/empirics.yaml](configs/empirics.yaml); learning rate của δ cho các biến thể học γ được chọn trên một seed kiểm định riêng (seed 1000), số báo cáo lấy trên seed 0–4 (synthetic) hoặc 0–2 (CIFAR). Các biến thể không có trong paper (γ theo tọa độ, học σ², trộn hai bộ lọc, Bayesian Forgetting để đo thời gian) nằm trong [src/kfoc/structured.py](src/kfoc/structured.py) và có test sai phân hữu hạn trong [tests/test_structured.py](tests/test_structured.py).

### Điểm mạnh (có bằng chứng)

1. **Suy diễn chính xác mà rẻ.** Covariance chung cho K lớp cho chi phí O(Km + m²)/bước, không nghịch đảo ma trận. Đo wall-clock ở m = 2048, K = 100: 8.9 ms/mẫu so với 620 ms/mẫu của Bayesian Forgetting O(m³), tức nhanh hơn khoảng 70 lần ([run s9iwu3rr](https://forge.coreweave.com/wandb/nhan-ng-hcmus/kalman-online-classification/runs/s9iwu3rr)). Trường hợp γ = 1 trùng hồi quy Bayes dạng batch tới 1e-8 (test).
2. **Tự phát hiện thay đổi không cần nhãn ranh giới.** γ² giảm tại cả 7 change-point của chuỗi thời gian ([t3lsfign](https://forge.coreweave.com/wandb/nhan-ng-hcmus/kalman-online-classification/runs/t3lsfign)) và giảm tại ranh giới task trên Split-CIFAR100 (hình `results/figures/exp2_non_stationary_curves-accsel.png`).
3. **Quên có kiểm soát và ổn định.** Drift giữ nguyên prior nên A_n ≼ σ_w²I, không phân kỳ trong mọi run của nhóm; quên nâng average online accuracy trên Split-CIFAR100 từ 12.6% (γ = 1) lên 38.3% (γ học được, xem [results/tables.md](results/tables.md)).

### W1 · Một γ cho mọi trọng số (trên poster)

Bước predict A⁻ = γ²A + (1−γ²)σ_w²I làm mọi hướng của w mất thông tin cùng tốc độ, nên mô hình ngầm giả định cả bài toán trôi đồng đều. Khi chỉ một phần trọng số thay đổi, không có γ chung nào tối ưu cho cả phần đổi lẫn phần không đổi.

| Tỉ lệ tọa độ trôi f | 0% | 10% | 25% | 50% | 75% | 100% |
|---|---|---|---|---|---|---|
| Excess MSE, γ chung tốt nhất (oracle) | 0.062 | 0.755 | 1.098 | 1.711 | 2.225 | 2.772 |
| Excess MSE, γ theo khối tốt nhất (oracle) | 0.062 | 0.251 | 0.534 | 1.139 | 1.845 | 2.772 |
| Excess MSE, γ chung học được [paper] | 0.277 | 0.734 | 1.216 | 1.848 | 2.400 | 2.942 |
| Excess MSE, γ theo tọa độ học được (D1) | 0.181 | 0.527 | 0.915 | 1.722 | 2.278 | 3.010 |

Trên CIFAR-100 với 50 lớp cố định và 50 lớp đến theo 5 task: γ = 1 đạt 5.9% trên lớp cố định nhưng 17.4% trên lớp mới; mọi γ < 1 nâng lớp mới lên 23–39% nhưng kéo lớp cố định xuống 1.0–1.6% ([results/empirics/partial_cifar.csv](results/empirics/partial_cifar.csv)).
**Hướng D1:** Γ = diag(γ_j) theo tọa độ/khối/lớp, A⁻ = ΓAΓ + σ_w²(I − Γ²) vẫn O(m²).

### W2 · γ học được không quay về 1 trên dữ liệu không đổi (trên poster)

Tại γ = 1, ∂log p/∂γ = (r/v)φᵀm + (r²/v² − 1/v)φᵀ(A − σ_w²I)φ với φᵀ(A − σ_w²I)φ ≤ 0. Khi σ² đúng, số hạng thứ hai có kỳ vọng 0 nhưng phép chiếu δ ≥ 0 biến nhiễu thành trôi một chiều; khi σ² đặt thấp, gradient đẩy γ xuống có hệ thống. Kết quả trên dữ liệu không đổi (synthetic, d = 20, 6000 bước):

| Cấu hình | Excess MSE | γ trung bình |
|---|---|---|
| γ = 1 (hồi quy Bayes) | 0.062 | 1 |
| γ học được, ρ = 3e-5 (chọn trên dữ liệu trôi) | 0.277 | 0.9997 |
| γ học được, ρ = 1e-3 / 1e-2 / 1e-1 | 0.640 / 2.050 / 9.355 | 0.998 / 0.982 / 0.817 |
| γ học được, σ² = 0.1× giá trị thật | 1.508 | 0.995 |
| γ và σ² cùng học | 0.512 | 0.999 |
| Trộn hai bộ lọc γ = 1 và γ học (D2) | 0.068 | ≈ 1 |

Trên CIFAR-100 không đổi, γ học được kém γ = 1 ở cả 5 giá trị σ², chênh tới 2.3 điểm ([results/empirics/stationary_cifar.csv](results/empirics/stationary_cifar.csv)). Khi mọi tọa độ trôi, bộ trộn D2 vẫn giữ được thích nghi (log p −2.106 so với −2.111 của γ học được).

### W3 · Độ phức tạp: lợi thế chỉ có ở m lớn, và vẫn đắt hơn SGD (chỉ trong README)

Paper so sánh với Bayesian Forgetting O(m³) nhưng không so với baseline Online SGD về chi phí. Đo wall-clock (1 luồng BLAS, K = 100, [run s9iwu3rr](https://forge.coreweave.com/wandb/nhan-ng-hcmus/kalman-online-classification/runs/s9iwu3rr)):

| m | 64 | 128 | 256 | 512 | 1024 | 2048 |
|---|---|---|---|---|---|---|
| Kalman (ms/mẫu) | 0.29 | 0.29 | 0.35 | 0.51 | 1.60 | 8.90 |
| Bayesian Forgetting (ms/mẫu) | 0.10 | 0.28 | 2.74 | 16.2 | 98.5 | 620 |
| SGD tuyến tính (ms/mẫu) | 0.006 | 0.007 | 0.014 | 0.018 | 0.062 | 0.161 |
| Bộ nhớ trạng thái Kalman | 0.08 MB | 0.23 MB | 0.73 MB | 2.5 MB | 9.2 MB | 35 MB |

Ở m ≤ 128, chi phí cố định (Monte Carlo S = 50, vòng lặp tuần tự từng mẫu) làm Kalman không nhanh hơn Bayesian Forgetting; ở mọi m, Kalman chậm hơn SGD tuyến tính 25–55 lần và bộ nhớ tăng theo m², không chia batch được vì bước update phải tuần tự.

### W4 · Likelihood thay thế làm tiêu chí MDL chọn sai cấu hình (chỉ trong README)

Với likelihood Gaussian cho nhãn one-hot, xác suất dự đoán trên đặc trưng ngẫu nhiên gần đều (log-prob ≈ −4.4 so với log(1/100) = −4.6). Chọn siêu tham số theo log-prob tích lũy như paper cho γ học được 20.2% trên Split-CIFAR100; chọn theo accuracy cho 38.3% (deck, phần tái lập; [results/tables.md](results/tables.md)).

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
