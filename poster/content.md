# Nội dung chữ cho poster (issue #6)

Mỗi mục dưới đây là một ô của poster A2. Mọi con số đều kèm link run W&B; bảng số cho biểu đồ nằm trong `poster/data/`.
Phần của Khang: tiêu đề, "Phương pháp trong một khung", "Bằng chứng" và "Hướng phát triển D1" của W1, dòng "Hạn chế khác", trích dẫn.
Phần của Tài (@TranTai35): 3 điểm mạnh, cột lý thuyết W1 và W2, "Bằng chứng" và "Hướng phát triển D2" của W2.

---

## Tiêu đề

**Một γ cho tất cả? Kiểm chứng giả định quên của Kalman Filter cho phân loại online không dừng**

Dòng phụ: Phê bình và thực nghiệm trên paper của Titsias et al., ICLR 2024 [1] · Team 4: Trần Phước Tài, Nguyễn Đặng Hoàng Khang, Nguyễn Trần Trung Nhân · Code: github.com/TrungNhan8386/kalman-online-classification · W&B: nhan-ng-hcmus/kalman-online-classification

---

## Phương pháp trong một khung

Sơ đồ một vòng lặp (vẽ thành 4 hộp nối mũi tên):

`φ(x_n)` → **Predict** → **Dự đoán p(y_n | y_{1:n−1})** → nhận nhãn y_n → **Update** → (học γ) → bước sau

- **Mô hình.** Lớp cuối tuyến tính W ∈ ℝ^{m×K} trên đặc trưng cố định φ(x) ∈ ℝ^m. Trọng số trôi theo w_n = γ w_{n−1} + √(1−γ²) ε_n, ε_n ~ N(0, σ_w² I) [1].
- **Predict.** M⁻ = γM, A⁻ = γ²A + (1−γ²)σ_w² I. γ < 1 "quên" bằng cách kéo posterior về prior.
- **Update.** Lọc Kalman với likelihood Gauss cho nhãn one-hot, hiệp phương sai A dùng chung cho K lớp, nên chi phí O(Km + m²) mỗi mẫu [1].
- **Học γ.** γ = exp(−δ/2), δ ≥ 0; mỗi bước δ ← max(0, δ + ρ ∂log p(y_n | y_{1:n−1})/∂δ), gradient ước lượng Monte Carlo [1].
- **Điểm mấu chốt cho poster:** γ là **một số vô hướng** áp cho **mọi** trọng số (W1), và được học bằng **SGD một mẫu có chiếu δ ≥ 0** (W2).

---

## W1 — Bằng chứng

**Thí nghiệm 1: hồi quy tuyến tính, chỉ f% trọng số đổi.** m = 20, 6 000 mẫu, f% tọa độ được rút lại mỗi 500 bước, phần còn lại giữ nguyên; mô hình đúng (σ², σ_w² khớp dữ liệu), nên chỉ cách quên khác nhau. γ và ρ chọn trên seed dò riêng (100), báo cáo trên 5 seed khác.
So sánh γ chung tốt nhất (dò lưới) với **γ theo khối (oracle)**: γ = 1 cho phần ổn định, γ dò lưới cho phần trôi.

| f (tọa độ trôi) | γ chung, dò lưới | γ theo khối (oracle) | Tỉ lệ |
|---|---|---|---|
| 0% | 0.0043 | 0.0043 | 1.00× |
| **10%** | **0.0383** | **0.0150** | **2.55×** |
| 25% | 0.0539 | 0.0280 | 1.92× |
| 50% | 0.0772 | 0.0533 | 1.45× |
| 100% | 0.1164 | 0.1164 | 1.00× |

(excess MSE, trung bình 5 seed; link run: xem `poster/data/w1_excess_mse.csv`, ví dụ f = 10%: [γ chung](https://forge.coreweave.com/wandb/nhan-ng-hcmus/kalman-online-classification/runs/w1syn-v1-sharedgrid-f010), [γ theo khối](https://forge.coreweave.com/wandb/nhan-ng-hcmus/kalman-online-classification/runs/w1syn-v1-blockoracle-f010))

Câu chốt: *Khi chỉ 10% trọng số đổi, một γ chung có sai số gấp 2.5 lần cách quên theo khối; khoảng cách biến mất ở f = 0 và f = 100%, đúng như lập luận "quên phần đổi thì quên luôn phần không đổi".*

**Thí nghiệm 2: CIFAR-100, 50 lớp cố định + 50 lớp mới.** Feature ResNet-18 ngẫu nhiên cố định; 50 lớp (nhãn chẵn) có mặt đều suốt stream, 50 lớp còn lại đến theo 5 task; mọi biến thể chung siêu tham số, 3 seed.

| | γ = 1 | γ = 0.9999 | γ học được (paper) |
|---|---|---|---|
| 50 lớp cố định | **8.1%** | 1.9% | 1.3% |
| 50 lớp mới | 16.7% | **36.9%** | 32.0% |

(online accuracy, 3 seed; [γ = 1](https://forge.coreweave.com/wandb/nhan-ng-hcmus/kalman-online-classification/runs/w1cifar-v1-g1p0-s0), [γ = 0.9999](https://forge.coreweave.com/wandb/nhan-ng-hcmus/kalman-online-classification/runs/w1cifar-v1-g0p9999-s0), [γ học được](https://forge.coreweave.com/wandb/nhan-ng-hcmus/kalman-online-classification/runs/w1cifar-v1-learned-s0), seed 0, đủ link trong `poster/data/w1_cifar_accuracy.csv`)

Câu chốt: *Lớp mới cần γ < 1, nhưng chính γ đó kéo 50 lớp không hề đổi về gần mức đoán ngẫu nhiên (1%). Một γ chung không phục vụ được cả hai.*

Biểu đồ: (trái) excess MSE theo f cho 4 cách quên; (phải) accuracy của lớp cố định và lớp mới theo γ. Số liệu: `poster/data/w1_excess_mse.csv`, `poster/data/w1_cifar_accuracy.csv`.

---

## W1 — Hướng phát triển D1: γ theo tọa độ

- **Ý tưởng.** Thay γ vô hướng bằng Γ = diag(γ_1, …, γ_m): M⁻ = ΓM, A⁻ = ΓAΓ + σ_w²(I − Γ²). Prior N(0, σ_w² I) vẫn bất biến; mỗi γ_j = exp(−δ_j/2) học bằng cùng gradient của log p, chi phí vẫn O(m²) mỗi bước.
- **Kết quả.** Ở f = 10%, γ theo tọa độ học được giảm excess MSE từ 0.0372 (γ chung học được, như paper) xuống **0.0297 (−20%)** ([D1](https://forge.coreweave.com/wandb/nhan-ng-hcmus/kalman-online-classification/runs/w1syn-v1-coordlearned-f010), [paper](https://forge.coreweave.com/wandb/nhan-ng-hcmus/kalman-online-classification/runs/w1syn-v1-sharedlearned-f010)); các γ_j học được tự tách: tọa độ ổn định giữ γ ≈ 1, tọa độ trôi giảm.
- **Giới hạn.** Vẫn còn cách xa oracle (0.0150): m tham số học bằng gradient một mẫu thì nhiễu hơn; ở f ≥ 75% lợi ích mất hẳn. Hướng tiếp: γ theo nhóm (theo lớp hoặc theo khối đặc trưng) để giảm số tham số.

---

## Hạn chế khác (trong README)

**W3 chi phí:** đo thực tế, Kalman chậm hơn SGD tuyến tính 2–13× mỗi mẫu và cần m² số cho A (34 MiB ở m = 2048) · **W4 tiêu chí chọn siêu tham số:** chọn theo log-prob cho 20.2%, theo accuracy cho 38.3% trên Split-CIFAR100 — chi tiết và link W&B trong README, mục "Phê bình và thực nghiệm chứng minh".

---

## Trích dẫn (IEEE)

[1] M. K. Titsias, A. Galashov, A. Rannen-Triki, R. Pascanu, Y. W. Teh, and J. Bornschein, "Kalman filter for online classification of non-stationary data," in *Proc. Int. Conf. Learn. Represent. (ICLR)*, 2024.
[2] R. Kurle, B. Cseke, A. Klushyn, P. van der Smagt, and S. Günnemann, "Continual learning with Bayesian neural networks for non-stationary data," in *Proc. Int. Conf. Learn. Represent. (ICLR)*, 2020.
[3] A. Krizhevsky, "Learning multiple layers of features from tiny images," Univ. Toronto, Tech. Rep., 2009.
[4] K. He, X. Zhang, S. Ren, and J. Sun, "Deep residual learning for image recognition," in *Proc. IEEE Conf. Comput. Vis. Pattern Recognit. (CVPR)*, 2016, pp. 770–778.
