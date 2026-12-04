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

## Điểm mạnh

**Điểm mạnh 1 — Rẻ hơn lọc đầy đủ: 15× nhanh hơn Bayesian Forgetting ở m = 2048**
Kalman cập nhật thẳng hiệp phương sai A, chi phí O(Km + m²) mỗi mẫu; Bayesian Forgetting giữ ma trận chính xác nên phải nghịch đảo, cỡ O(m³). Đo thực tế (bản cài của nhóm theo mô tả của [2]): 0.53 ms so với 5.87 ms ở m = 512 (11×) và 14.8 ms so với 224.4 ms ở m = 2048 (15×). ([Kalman](https://forge.coreweave.com/wandb/nhan-ng-hcmus/kalman-online-classification/runs/w3-v1-kalmanfixed), [Bayesian Forgetting](https://forge.coreweave.com/wandb/nhan-ng-hcmus/kalman-online-classification/runs/w3-v1-bayesforget))

**Điểm mạnh 2 — Học được tốc độ quên: log mật độ dự đoán −0.909 → 0.435 trên chuỗi có 7 change-point**
Với γ = 1 mô hình trôi chậm theo trung bình toàn cục; với γ học được, γ² giảm mạnh tại cả 7 điểm đổi, nên không cần dò γ bằng tay. ([γ học được](https://forge.coreweave.com/wandb/nhan-ng-hcmus/kalman-online-classification/runs/t3lsfign), [γ = 1](https://forge.coreweave.com/wandb/nhan-ng-hcmus/kalman-online-classification/runs/x1s9tyb2))

**Điểm mạnh 3 — Thắng rõ trên dữ liệu không dừng: 38.3% so với 12.6% accuracy trên Split-CIFAR100**
Với γ học được, thứ tự γ = 1 (12.6%) < γ = 0.999 (29.7%) < γ học được (38.3%) khớp với paper. Lưu ý: số này dùng siêu tham số chọn theo accuracy; chọn theo log-prob chỉ được 20.2% (xem W4 trong README). (3 seed; seed 0: [γ học được](https://forge.coreweave.com/wandb/nhan-ng-hcmus/kalman-online-classification/runs/j2mlt24t), [γ = 1](https://forge.coreweave.com/wandb/nhan-ng-hcmus/kalman-online-classification/runs/izervqcd), đủ link trong `results/tables.md`)

---

## W1 — Lý thuyết

**Giả định.** Mọi trọng số cùng một hệ số quên γ: w_n = γ w_{n−1} + √(1−γ²) ε_n, ε_n ~ N(0, σ_w² I), nghĩa là mọi tọa độ quên cùng tốc độ.

**Lập luận.** Sau bước predict, phương sai của tọa độ j hồi về prior theo A⁻ = γ²A + (1−γ²)σ_w², nên bộ nhớ hiệu dụng của **mọi** tọa độ là cỡ 1/(1−γ²) mẫu. Tọa độ trôi cần cửa sổ ngắn, tọa độ ổn định cần cửa sổ dài; một γ chung phải chọn giữa hai: quá nhỏ thì xóa thông tin của phần ổn định, quá lớn thì chậm bám phần trôi.

**Dự đoán kiểm chứng được.**
- f = 0% và f = 100% (không có xung đột): γ chung tốt nhất bằng γ theo khối.
- f trung gian (10–50%): excess MSE của γ chung cao hơn γ theo khối, khoảng cách lớn nhất khi f nhỏ nhưng khác 0.
- CIFAR-100: accuracy của lớp không đổi giảm khi γ giảm, trong khi lớp mới cần γ < 1.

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

## W2 — Lý thuyết

**Giả định.** γ = exp(−δ/2) được học bằng **một bước SGD trên một mẫu** của log p(y_n | y_{1:n−1}), có cắt δ ≥ 0, với σ² cố định (paper đặt 1/K cho nhãn one-hot). Paper cho rằng trong trường hợp xấu nhất γ quay về 1 [1].

**Lập luận.** Với hồi quy, gọi u = φᵀm, a = φᵀAφ, b = σ_w²‖φ‖², r = y − γu, v = γ²a + (1−γ²)b + σ². Gradient một mẫu là

g = r·u/v + γ(a − b)(r²/v² − 1/v).

Khi mô hình đúng, E[g] = 0 tại γ = 1, nên γ = 1 là điểm dừng. Nhưng g có nhiễu, và δ ← max(0, δ − (γ/2)ρ g) chặn một phía tại δ = 0: bước ngẫu nhiên có chắn phản xạ nên **E[δ] > 0, tức γ < 1 ngay cả trên dữ liệu không đổi**. Nếu σ² đặt thấp hơn thật thì E[r²] > v, a < b, nên E[g] < 0 và δ bị đẩy lên thêm; σ² đặt cao hơn thật chỉ đẩy γ về 1 nên ít hại (không đối xứng).

**Dự đoán kiểm chứng được.** Trên dữ liệu không đổi: γ cuối < 1 và excess MSE lớn hơn γ = 1; tệ hơn khi ρ tăng hoặc σ² giảm; σ² cao gấp vài lần thì gần như không hại.

---

## W2 — Bằng chứng

**Thí nghiệm: hồi quy tuyến tính không đổi.** m = 20, 5 000 mẫu, σ² thật = 0.25, mô hình đúng khi σ² mô hình = 1×; báo cáo trên 5 seed, excess MSE ở 20% cuối của luồng (so với nhãn không nhiễu).

| σ² mô hình | γ = 1 | γ học được, ρ = 0.01 | ρ = 0.1 | ρ = 1 |
|---|---|---|---|---|
| **1× (đúng)** | 0.0012 | 0.125 (γ = 0.993) | **0.337** (γ = 0.958) | 0.813 (γ = 0.657) |
| 0.25× | 0.0012 | 0.367 (γ = 0.957) | 0.589 (γ = 0.879) | 0.973 (γ = 0.336) |
| 4× | 0.0012 | 0.012 (γ = 1.000) | 0.041 (γ = 0.999) | 0.181 (γ = 0.986) |

(link run: xem `poster/data/w2_sigma_sweep.csv`, ví dụ σ² đúng, ρ = 0.1: [γ học được](https://forge.coreweave.com/wandb/nhan-ng-hcmus/kalman-online-classification/runs/w2syn-v1-stationary-learned-r0p1-m1p0), [γ = 1](https://forge.coreweave.com/wandb/nhan-ng-hcmus/kalman-online-classification/runs/w2syn-v1-stationary-gamma1-m1p0))

Câu chốt: *Trên dữ liệu không hề đổi, ngay cả khi σ² đúng, γ học được vẫn dừng dưới 1 và sai số lớn hơn γ = 1 từ 100 đến 700 lần; σ² đặt thấp thì tệ hơn, σ² đặt cao thì gần như không hại.*

**[CHỜ SỐ LIỆU CIFAR]** Thí nghiệm CIFAR-100 không đổi, quét σ² ∈ {0.003, 0.01, 0.03, 0.1, 0.3}, γ = 1 so với γ học được, 3 seed: sẽ điền bảng accuracy khi Nhân chạy xong (`results/empirics/w2_cifar.csv`).

Biểu đồ: (trái) excess MSE theo số mẫu với γ = 1 và γ học được ở ba ρ (log–log); (phải) excess MSE và γ cuối theo σ². Số liệu: `poster/data/w2_excess_mse_vs_n.csv`, `poster/data/w2_sigma_sweep.csv` (accuracy theo σ² sẽ thêm khi có CIFAR).

---

## W2 — Hướng phát triển D2: sửa tính quên

Hai cách thử trên cùng thí nghiệm (5 seed):

- **(a) Học thêm σ² online.** Không có tác dụng: dù σ² khởi tạo từ 0.1× đến 4×, γ cuối vẫn chỉ 0.85–0.93 và excess MSE 0.45–0.66; σ² học được hội tụ về ≈ 0.13 (thật 0.25) khi khởi tạo từ 0.5× trở lên. Có thể γ và σ² cùng nới phương sai dự đoán nên bù trừ nhau (giả thuyết, chưa kiểm chứng).
- **(b) Trộn hai bộ lọc γ = 1 và γ học được**, trọng số theo p(y_n | y_{1:n−1}). Khi σ² ≥ 0.5× giá trị thật, bộ trộn trả về đúng γ = 1 (0.0012). Khi σ² ≤ 0.25× nó đi theo bộ lọc γ học được (0.59–0.70) vì bộ lọc đó có log mật độ dự đoán tốt hơn (−1.34 so với −1.55): tiêu chí log mật độ không thấy lỗi này.
- **Vẫn thích nghi khi dữ liệu đổi.** Drift đột ngột mỗi 1 000 mẫu: excess MSE toàn luồng 0.347 (bộ trộn, share = 0.01) so với 0.867 (γ = 1) và 0.388 (γ học được); 100 mẫu sau mỗi lần đổi 0.639 so với 0.626 của γ học được.

Hướng tiếp (ý tưởng, chưa thử): chọn hoặc học σ² theo tiêu chí không bị "mua chuộc" bởi quên (ví dụ khớp phần dư với σ² trên dữ liệu giữ lại).

---

## Hạn chế khác (trong README)

**W3 chi phí:** đo thực tế, Kalman chậm hơn SGD tuyến tính 2–13× mỗi mẫu và cần m² số cho A (34 MiB ở m = 2048) · **W4 tiêu chí chọn siêu tham số:** chọn theo log-prob cho 20.2%, theo accuracy cho 38.3% trên Split-CIFAR100 — chi tiết và link W&B trong README, mục "Phê bình và thực nghiệm chứng minh".

---

## Trích dẫn (IEEE)

[1] M. K. Titsias, A. Galashov, A. Rannen-Triki, R. Pascanu, Y. W. Teh, and J. Bornschein, "Kalman filter for online classification of non-stationary data," in *Proc. Int. Conf. Learn. Represent. (ICLR)*, 2024.
[2] R. Kurle, B. Cseke, A. Klushyn, P. van der Smagt, and S. Günnemann, "Continual learning with Bayesian neural networks for non-stationary data," in *Proc. Int. Conf. Learn. Represent. (ICLR)*, 2020.
[3] A. Krizhevsky, "Learning multiple layers of features from tiny images," Univ. Toronto, Tech. Rep., 2009.
[4] K. He, X. Zhang, S. Ren, and J. Sun, "Deep residual learning for image recognition," in *Proc. IEEE Conf. Comput. Vis. Pattern Recognit. (CVPR)*, 2016, pp. 770–778.
