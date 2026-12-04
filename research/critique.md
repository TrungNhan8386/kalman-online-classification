# Phê bình lý thuyết: Kalman Filter for Online Classification of Non-Stationary Data

Issue #2. Paper: M. K. Titsias et al., ICLR 2024 [1]. Phần chứng minh bằng thực nghiệm thuộc #3, #4, #5; file này chỉ nêu lập luận và dự đoán kiểm chứng được.
Ký hiệu theo `src/kfoc/kalman.py`: φ đặc trưng, m chiều; K lớp; M, A trung bình và hiệp phương sai (dùng chung cho mọi lớp) của trọng số lớp cuối; γ = exp(−δ/2), δ ≥ 0; σ_w² phương sai prior; σ² phương sai likelihood.

## 1. Mô hình trong một khung

- Bước dự đoán: M⁻ = γM, A⁻ = γ²A + (1−γ²)σ_w² I. Đây là khuếch tán giữ nguyên phương sai prior, kéo trung bình về 0 [1].
- Bước cập nhật: Kalman với likelihood Gauss cho nhãn one-hot, phương sai σ² chung cho mọi lớp.
- γ học online: δ ← max(0, δ + ρ·∂log p(y_n | y_{1:n−1})/∂δ), gradient lấy một mẫu, ước lượng bằng Monte Carlo; posterior bước trước coi là hằng [1].
- Mặc định của paper: σ² = 1/K, σ_w² = 1/m [1].

## 2. Giả định ẩn

| # | Giả định | Vì sao đáng nghi |
|---|---|---|
| G1 | **Một γ vô hướng** cho mọi trọng số | Thực tế có phần trọng số ổn định, phần trôi |
| G2 | Khuếch tán đẳng hướng về prior **tâm 0** | Trung bình bị co về 0 dù không có lý do; chính paper bỏ co trung bình ở ví dụ chuỗi thời gian [1] |
| G3 | Likelihood Gauss thay cho nhãn one-hot | Phương sai nhãn one-hot không cố định; phải thêm tham số hiệu chỉnh α cho xác suất đúng [1] |
| G4 | Đặc trưng φ cố định | Chỉ đo khả năng của lớp cuối |
| G5 | γ là ước lượng điểm, gradient một mẫu, posterior trước coi là hằng | Mục tiêu một bước, gần như "mù" với hậu quả xa của việc quên |

## 3. Kiểm tra nhận định ở mục 4.2.1

**Nhận định.** Paper nói biến thể học γ trong trường hợp xấu nhất có thể quay về γ = 1, vì khởi tạo ở γ = 1 và chỉ rời đi khi giúp dự đoán tốt hơn [1]. Đây là lập luận về tính linh hoạt, không phải đảm bảo hình thức.

**Phân tích (hồi quy, dùng đúng công thức trong code).** Gọi a = φᵀAφ, b = σ_w²‖φ‖², u = φᵀM, v(γ) = γ²a + (1−γ²)b + σ², r = y − γu. Khi đó

∂log p/∂γ = r·u/v + γ(a−b)(r²/v² − 1/v), và ∂γ/∂δ = −γ/2.

1. *Tại γ = 1 với mô hình đúng:* E[r·u] = 0 và E[r²] = v, nên **kỳ vọng gradient bằng 0**. γ = 1 là điểm dừng, đúng như paper kỳ vọng.
2. *Nhưng bước SGD dùng một mẫu*, gradient có phương sai khác 0. Với phép chiếu δ ≥ 0, tại δ = 0 bước nhiễu âm bị cắt về 0, bước dương được giữ. Đây là bước ngẫu nhiên có chắn phản xạ nên E[δ] > 0, tức **γ trung bình < 1 ngay cả khi mô hình đúng**. Độ lệch tăng theo ρ.
3. *σ² đặt thấp hơn thật:* E[r²] > v, nên r²/v² − 1/v > 0 trung bình. Khi dữ liệu đã đủ nhiều thì a < b, tức (a−b) < 0, nên gradient theo γ âm, δ tăng, γ giảm. Giảm γ làm v tăng (vì ∂v/∂γ = 2γ(a−b) < 0), tức mô hình dùng "quên" để bù cho phương sai nhiễu bị đánh giá thấp. Chiều ngược lại (σ² quá cao) đẩy γ lên 1 và bị phép chiếu chặn, nên **không đối xứng**.
4. Với phân loại, σ² = 1/K cho nhãn one-hot là sai mô hình ngay từ đầu, nên cơ chế ở điểm 3 áp dụng.

**Mô phỏng nhanh kiểm tra lập luận** (hồi quy tuyến tính **không đổi**, m = 10, σ² thật = 0.25, 3000 mẫu, 5 seed, `KalmanRegressor` của repo; số là γ trung bình của 500 mẫu cuối). Đây chỉ là một cấu hình thăm dò, chưa log W&B; số chính thức thuộc #4.

| σ² của mô hình / thật | ρ = 0.1 | ρ = 1.0 |
|---|---|---|
| 0.25× | 0.605 | 0.108 |
| 0.5× | 0.825 | 0.112 |
| 1× (đúng) | 0.931 | 0.548 |
| 2× | 0.990 | 0.816 |
| 4× | 0.999 | 0.989 |

Kết luận: nhận định "có thể quay về 1" **chỉ đúng khi σ² không bị đánh giá thấp và ρ nhỏ**. Ngay cả khi σ² đúng, γ dừng dưới 1 và quên mãi trên dữ liệu không đổi.

## 4. Mục tiêu và độ phức tạp

- **Mục tiêu.** Gradient theo γ chỉ nhìn một mẫu và bỏ qua ảnh hưởng của γ lên các bước sau (posterior trước coi là hằng). Hệ quả dự đoán: γ phản ứng chậm tại change-point (độ trễ cỡ 1/ρ mẫu) và nhiễu giữa các change-point. [KIỂM TRA bằng W2]
- **Độ phức tạp.** Paper nêu O(m²) cho hồi quy và O(Km + m²) cho phân loại; khi m > K thì O(m²) [1]. Online SGD tuyến tính là O(Km). Với K = 100: m = 64 thì Km = 6 400 so với m² = 4 096; m = 2048 thì Km ≈ 2·10⁵ so với m² ≈ 4·10⁶, tức Kalman đắt hơn SGD cỡ 20×. Về bộ nhớ: A cần m² phần tử. Với m = 512, K = 100: Km ≈ 5,1×10⁴ và m² ≈ 2,6×10⁵, tổng ≈ 3,1×10⁵ phép nhân, cỡ 6× SGD tuyến tính. So với Bayesian Forgetting (giữ Λ = A⁻¹ nên phải nghịch đảo, ≈ m³): chênh ≈ 430× ở m = 512 và ≈ 1 500× ở m = 2048, K = 713, tỉ lệ xấp xỉ m (slide Độ phức tạp của Khang). Lưu ý: đây là phân tích giải tích của nhóm, **paper không đưa so sánh chi phí này**, nên khi đưa lên poster phải ghi là ước lượng của nhóm. Đo thời gian và bộ nhớ thực tế thuộc W3 (#5).

## 5. Điểm mạnh (≥ 3)

1. **Chi phí mỗi bước thấp nhờ hiệp phương sai dùng chung.** Chi phí O(Km + m²) thay vì O(Km²) nếu mỗi lớp một σ² [1]. Bằng chứng từ deck (slide Độ phức tạp của Khang, ước lượng số phép nhân mỗi bước): m = 512, K = 100 cho 3,1×10⁵ so với 1,3×10⁸ của Bayesian Forgetting (chênh ≈ 430×); m = 2048, K = 713 cho 5,7×10⁶ so với 8,6×10⁹ (≈ 1 500×). Đây là đếm phép nhân giải tích, thời gian đo thực tế thuộc W3 (#5).
2. **Học tốc độ quên từ dữ liệu.** Trên chuỗi có 7 change-point, γ học được cho log mật độ dự đoán 0.435 so với −0.909 khi γ = 1 (tái lập của nhóm, README repo, run W&B trong bảng ánh xạ).
3. **Thu được lợi ích rõ trên dữ liệu không dừng.** Trên CIFAR-100 non-stationary, γ học được đạt 38.3% accuracy (chọn siêu tham số theo accuracy) so với 12.6% của γ = 1 (README repo).
4. **Thứ tự phương pháp khớp với paper.** Trên non-stationary CIFAR-100 (chọn theo accuracy, 3 seed): γ = 1 là 12.59%, γ = 0.999 là 29.71%, γ học được là 38.30% (README repo, tái lập).

## 6. Hạn chế lý thuyết (≥ 4; chọn 2 lên poster)

- **H1 (G1). Một γ chung.** Khi chỉ một phần tọa độ trôi, mọi tọa độ cùng bị quên. Dự đoán: excess MSE của γ chung cao hơn γ theo khối, khoảng cách lớn nhất ở tỉ lệ trôi f nhỏ nhưng khác 0. → #3.
- **H2 (G5, mục 3). γ không quay về 1 trên dữ liệu không đổi.** Do gradient nhiễu + phép chiếu δ ≥ 0 + σ² đánh giá thấp. Dự đoán: γ trung bình < 1 và excess MSE > γ = 1, tệ hơn khi ρ tăng hoặc σ² giảm. → #4.
- **H3 (G3). Nhạy với σ² và sai mô hình likelihood.** Hệ quả trực tiếp của H2; cần α để xác suất đúng.
- **H4 (G2). Prior tâm 0.** Co trung bình về 0 làm mất thông tin hữu ích khi không có lý do.
- **H5. Tiêu chí chọn siêu tham số lệch.** Chọn theo log-prob cho 20.2% còn chọn theo accuracy cho 38.3% trên non-stationary (README repo). → W4 (#5).
- **H6 (G4). Chỉ lớp cuối.** Kết quả không nói gì về fine-tune backbone.

Gợi ý chọn lên poster: **H1 và H2**, vì cả hai đều có thí nghiệm thiết kế được ngay.

## 7. Hướng phát triển

- **D1 (gắn H1):** γ theo tọa độ, Γ = diag(γ_j), A⁻ = ΓAΓ + σ_w²(I − Γ²), mỗi γ_j học bằng gradient log p.
- **D2 (gắn H2, H3):** (a) học thêm σ² online; (b) trộn hai bộ lọc γ = 1 và γ học được, trọng số theo p(y_n | y_{1:n−1}), để lấy lại tính "không quên" khi dữ liệu ổn định mà vẫn thích nghi khi trôi.
- **D3 (gắn H4):** prior theo trung bình động thay vì tâm 0.

## Tài liệu tham khảo

[1] M. K. Titsias, A. Galashov, A. Rannen-Triki, R. Pascanu, Y. W. Teh, J. Bornschein, "Kalman Filter for Online Classification of Non-Stationary Data," in Proc. ICLR, 2024. arXiv:2306.08448.
