# Retail Demand Forecasting Using Regularized Linear Models with Precomputed Gradient Descent Step Sizes

Tài liệu này được viết theo dạng **"Hướng dẫn đọc hiểu từ A–Z"** để bạn có thể nắm trọn vẹn cả **lý thuyết tối ưu lồi hiện đại** (từ 3 bài báo PDF trong thư mục), **cách thiết kế đặc trưng dự báo nhu cầu bán lẻ Rossmann không rò rỉ dữ liệu**, lẫn **từng dòng code và kết quả thực nghiệm**.

---

## 1. Bức tranh tổng thể: Vì sao đề tài này cực kỳ ăn khớp?

Trong bài toán dự báo doanh số bán lẻ chuỗi cửa hàng (**Rossmann Store Sales**: 1.115 cửa hàng, ~1,02 triệu dòng lịch sử), khi dùng **mô hình tuyến tính có điều chuẩn (Regularized Linear Models)** để đạt độ chính xác cao, ta phải kết hợp:
- **Đặc trưng toàn cục (dense features)**: xu hướng thời gian, chuỗi lượng giác Fourier theo mùa, biến trễ doanh số nhiều tuần (`Lag 49, 56, ..., 364` ngày), hiệu ứng ngày nhận lương, ngày lễ, đối thủ cạnh tranh.
- **Đặc trưng riêng theo từng cửa hàng (sparse fixed effects)**: one-hot cho 1.115 cửa hàng + tương tác `Store × Promo` + `Store × Saturday` (3.345 cột thưa).

Sự kết hợp giữa cột dày (tương quan mạnh) và hàng nghìn cột thưa (mỗi cửa hàng chỉ xuất hiện trong `~1/1115 ≈ 0,09%` số dòng) tạo ra ma trận Hessian $H_0 = \frac{1}{N} X^\top X$ có **phổ giá trị riêng trải rộng nhiều bậc độ lớn**:
- Giá trị riêng lớn nhất $L_{\max} \approx 9,928$, trong khi giá trị riêng dương nhỏ nhất $\approx 1,78 \times 10^{-5}$ (và có 30 chiều suy biến tuyến tính).
- Khi thêm điều chuẩn $\lambda_2 \in [5 \times 10^{-4}, 2 \times 10^{-3}]$, **số điều kiện (condition number)** $\kappa = M / m$ vọt lên **4.965 – 19.857**!

Với $\kappa \approx 20.000$:
1. **Gradient Descent bước nhảy hằng số** ($\alpha = 1/M$ hoặc $2/(M+m)$) bị kẹt ở tốc độ chậm $O(\kappa \log(1/\varepsilon))$ (hoặc $O(1/T)$ với Lasso).
2. **Nesterov AGD / FISTA** đạt tốc độ tối ưu $O(\sqrt{\kappa} \log(1/\varepsilon))$ nhưng phải **thay đổi thuật toán** (thêm vector trạng thái nội tại / quán tính momentum $y_t$).
3. **Câu hỏi trung tâm của chuỗi 3 bài báo trong thư mục**: *Không sửa thuật toán GD / Proximal GD, không thêm momentum, chỉ tiền tính toán trước một dãy bước nhảy $\alpha_0, \alpha_1, \dots, \alpha_{T-1}$ từ $(M, m)$ thì có tăng tốc hội tụ được không?*
   - **Bài báo 1 (`2309.07879v1.pdf` — Altschuler & Parrilo, 2023a)**: Chứng minh **Silver Stepsize Schedule** tăng tốc GD thuần túy cho hàm $m$-lồi mạnh, $M$-trơn lên $O(\kappa^{\log_\rho 2} \log(1/\varepsilon)) \approx O(\kappa^{0,7864} \log(1/\varepsilon))$ với tỷ lệ bạc $\rho = 1 + \sqrt{2}$.
   - **Bài báo 2 (`2309.16530v1.pdf` — Altschuler & Parrilo, 2023b)**: Đưa ra công thức fractal tường minh cực gọn cho hàm lồi trơn không lồi mạnh, đạt tốc độ $O(T^{-\log_2 \rho}) \approx O(T^{-1,2716})$.
   - **Bài báo 3 (`2412.05497v2.pdf` — Bok & Altschuler, COLT 2025)**: Chứng minh cùng lịch bước nhảy Silver tăng tốc được cả **Proximal Gradient Descent (ISTA)** cho bài toán gộp $F(w) = f(w) + h(w)$ (như **Lasso** và **Elastic Net**!).

---

## 2. Cấu trúc thư mục & Thứ tự đọc code dễ hiểu nhất

Bạn nên đọc theo đúng thứ tự đánh số từ `(1)` đến `(6)` dưới đây:

```text
C:\Users\LENOVO\Downloads\ML\
├── src/
│   ├── schedules.py           # (1) ĐỌC ĐẦU TIÊN: Công thức sinh bước nhảy Silver, Chebyshev, Constant
│   ├── spectral.py            # (2) Tiền tính toán hằng số trơn M = lambda_max(X^T X / N) + lambda_2
│   ├── models.py              # (3) 4 mô hình: Ridge, Lasso, ElasticNet, Huber-L2 & toán tử Proximal
│   ├── optimizers.py          # (4) Vòng lặp GD / Proximal GD thuần túy vs Nesterov / FISTA
│   ├── features.py            # (5) Trích xuất 3.432 đặc trưng Rossmann chống leak (chân trời 48 ngày)
│   ├── metrics.py             #     Độ đo RMSPE chuẩn Kaggle Rossmann, RMSE, MAE, R^2
│   └── plotting.py            #     Engine vẽ biểu đồ vector SVG & xuất HTML dashboard
├── tests/
│   └── test_silver_theory.py  # (6) Unit tests kiểm chứng định lý toán học của cả 3 bài báo
├── run_experiments.py         # Script chạy toàn bộ pipeline từ dữ liệu thô -> kết quả & biểu đồ
└── results/
    ├── dashboard.html         # Mở file này bằng trình duyệt để xem toàn bộ bảng & 6 đồ thị!
    ├── metrics_summary.csv    # Bảng tổng hợp hội tụ tối ưu & sai số dự báo 48 ngày
    ├── convergence_traces.csv # Lịch sử f(w_t) - f(w*) theo từng vòng lặp của mọi thuật toán
    ├── submission_silver.csv  # Dự báo doanh số cho 41.088 dòng tập test.csv chuẩn format Kaggle
    └── figures/               # 6 biểu đồ vector SVG chất lượng in ấn báo cáo/khóa luận
```

---

## 3. Giải thích Toán học gắn với Code (`src/schedules.py` & `src/models.py`)

### 3.1. Trực giác "Stepsize Hedging" & Vì sao bước nhảy Silver vượt ngưỡng `2/M`?
Trong lý thuyết kinh điển, bước nhảy hằng số $\alpha$ của GD bắt buộc phải thỏa $\alpha < 2/M$ (nếu $\alpha > 2/M$ thì GD phân kỳ theo cấp số nhân). Lý do bước nhảy tối ưu 1 bước $\bar{\alpha} = \frac{2}{M+m}$ hội tụ chậm là vì:
- Bước ngắn ($\alpha < \bar{\alpha}$) đi quá rụt rè trên hướng phẳng (giá trị riêng gần $m$).
- Bước dài ($\alpha > \bar{\alpha}$) bị vọt lố (overshoot) trên hướng dốc (giá trị riêng gần $M$).

**Ý tưởng đột phá (Stepsize Hedging)**: Các hàm xấu nhất (worst-case) làm hại bước ngắn lại là hàm thuận lợi cho bước dài, và ngược lại! Do đó, nếu đan xen khéo léo nhiều bước ngắn với những cú nhảy "spike" cực lớn ($\alpha_t \gg 2/M$) theo cấu trúc nhị phân đệ quy (fractal), sai số vọt lố ở bước spike sẽ được các bước ngắn đi kèm triệt tiêu sạch tại các **mốc chân trời lũy thừa 2 (dyadic checkpoints)**.

> **Lưu ý cực quan trọng khi đọc đồ thị hội tụ**: Giữa hai mốc dyadic, hàm mục tiêu $F(w_t)$ của Silver **không giảm đơn điệu** mà có dạng răng cưa (vọt lên ngay sau bước nhảy lớn rồi sập mạnh xuống đáy mới tại mốc $t = 2^k - 1$ hoặc $2^k$). Đây là tính chất toán học tự nhiên của Multi-step Descent, không phải lỗi nhiễu!

![Cấu trúc Fractal của lịch bước nhảy Silver](results/figures/01_silver_schedules_fractal.svg)

### 3.2. Ba họ lịch bước nhảy trong `src/schedules.py`

1. **Silver Lồi Trơn & Proximal (`silver_convex_schedule` — Bài báo 2 & 3)**:
   - Định nghĩa **định giá 2-adic** $\nu(i)$ của số nguyên dương $i$ (`two_adic_valuation(i)`): số mũ lớn nhất của $2$ mà $i$ chia hết (tức số chữ số `0` tận cùng trong biểu diễn nhị phân của $i$, tính bằng `(i & -i).bit_length() - 1`).
     - Ví dụ: $\nu(1)=0, \nu(2)=1, \nu(3)=0, \nu(4)=2, \nu(8)=3$.
   - Bước nhảy tại vòng lặp $t = 0, 1, 2, \dots$ với tỷ lệ bạc $\rho = 1 + \sqrt{2} \approx 2,4142$:
     $$\alpha_t = \frac{1 + \rho^{\nu(t+1) - 1}}{M}$$
   - Dãy chuẩn hóa ($M=1$) bắt đầu bằng: $[\sqrt{2},\; 2,\; \sqrt{2},\; 2+\sqrt{2},\; \sqrt{2},\; 2,\; \sqrt{2},\; 1 + (1+\sqrt{2})^2, \dots]$.
   - **Mốc hội tụ đảm bảo**: $n = 2^k - 1 \in \{1, 3, 7, 15, 31, 63, 127, 255, 511, 1023, 2047\}$. Tại các mốc này, cả Vanilla GD và Proximal GD (ISTA) đều đạt tốc độ $O(n^{-1,2716})$ thay vì $O(n^{-1})$.

2. **Silver Lồi Mạnh (`silver_strongly_convex_schedule` — Bài báo 1)**:
   - Khởi tạo $z_1 = 1/\kappa = m/M$. Ở mỗi bậc nhân đôi $n = 2^j$, đặt $\xi = 1 - z_{n/2}$ và tách bước nhảy qua hệ phương trình bậc hai:
     $$y_n = \frac{z_{n/2}}{\xi + \sqrt{1 + \xi^2}}, \qquad z_n = z_{n/2}\left(\xi + \sqrt{1 + \xi^2}\right)$$
   - Ánh xạ về bước nhảy thực qua phép biến đổi phân tuyến tính $\psi(u) = \frac{1 + \kappa u}{M(1 + u)}$:
     $$a_n = \psi(y_n), \qquad b_n = \psi(z_n)$$
   - Lịch độ dài $n = 2^k$ có cấu trúc đệ quy: $h^{(2n)} = [\tilde{h}^{(n)}, a_{2n}, \tilde{h}^{(n)}, b_{2n}]$ (trong đó $\tilde{h}^{(n)}$ là $h^{(n)}$ bỏ phần tử cuối $b_n$).
   - **Thủ thuật giải tích số trong code (`_silver_strongly_convex_dyadic_sequences`)**: Khi $k$ lớn, $z_{2^k} \to 1$ làm phép trừ `1.0 - z` trong `float64` mất sạch chữ số có nghĩa (catastrophic cancellation). Code đã biến đổi đại số tương đương để cập nhật trực tiếp $\xi_j = 1 - z_{2^j}$ qua biểu thức toàn số dương:
     $$\xi_{j} = \frac{\xi_{j-1}^2 \left(\sqrt{1 + \xi_{j-1}^2} + \xi_{j-1}\right)}{\sqrt{1 + \xi_{j-1}^2} + 1}$$
     giúp tính chính xác $\tau_{2^k} = \left(\frac{\xi_k}{2 - \xi_k}\right)^2$ tới $10^{-300}$ mà không bị tràn/mất độ chính xác!

3. **Chebyshev với hoán vị ổn định Lebedev–Finogenov (`chebyshev_schedule` — Young 1953)**:
   - Lấy nghịch đảo nghiệm đa thức Chebyshev trên đoạn $[m, M]$:
     $$\alpha_j = \left[\frac{M+m}{2} + \frac{M-m}{2}\cos\left(\frac{(2\pi(j)+1)\pi}{2n}\right)\right]^{-1}$$
   - **Giới hạn lý thuyết cực quan trọng**: Chebyshev dựa vào tính chất toán tử chuyển bước của GD trên hàm bậc hai là ma trận tuyến tính $(I - \alpha_t H)$ giao hoán được với nhau. Khi hàm mất mát **không còn thuần bậc hai** (như **Huber Loss**, nơi độ cong nhảy từ $1$ sang $0$ khi phần dư $|r| > \delta$), các ma trận đạo hàm không còn cố định nữa — sự triệt tiêu nghiệm đa thức Chebyshev sụp đổ hoàn toàn!

---

## 4. Thiết kế Đặc trưng Dự báo Rossmann Không Rò rỉ (`src/features.py`)

Tập `test.csv` của Rossmann yêu cầu dự báo **48 ngày liên tiếp** (`2015-08-01` đến `2015-09-17`), và không có cột `Customers`. Để đánh giá trung thực 100%, pipeline cắt **48 ngày cuối cùng** của `train.csv` (`2015-06-14` đến `2015-07-31`, gồm 53.520 dòng) làm tập Validation Holdout:

1. **Biến trễ doanh số theo đúng ngày dương lịch (`Lag >= 49` ngày)**:
   - Lưu ý bẫy kinh điển của dữ liệu Rossmann: Năm 2014 có 180 cửa hàng bang Bavaria bị khuyết 6 tháng dữ liệu trong file CSV. Nếu dùng `.groupby("Store").shift(49)` theo chỉ số dòng sẽ bị lệch ngày!
   - Code dựng một **lưới lịch 2D `(DayIdx × Store)`** trong NumPy để truy xuất chính xác `log1p(Sales)` cách đúng `49, 56, 63, 70, 84, 182, 364` ngày dương lịch (tương ứng đúng cùng Thứ trong tuần của 7, 8, 9, 10, 12, 26 và 52 tuần trước). Vì mọi độ trễ đều $\ge 49 > 48$, toàn bộ tập Validation 48 ngày và tập Test 48 ngày đều sử dụng 100% doanh số quá khứ thực tế, **không rò rỉ bất kỳ thông tin tương lai nào**.
2. **Hồ sơ cửa hàng Empirical-Bayes (Hierarchical Shrinkage)**:
   - Chỉ tính trên tập Train (`Date <= 2015-06-13`): trung bình co (shrunk mean) phân cấp `Store` $\to$ `(Store, DayOfWeek)` $\to$ `(Store, DayOfWeek, Promo)`, mức tăng doanh số trung bình khi có Promo của từng cửa hàng, và sức mua trung bình trên mỗi khách hàng lịch sử.
3. **Động lực đóng/mở cửa & Khuyến mãi**:
   - Cờ báo ngày ngay sau khi đóng cửa Chủ Nhật/nghỉ lễ (`WasClosed_Yesterday` — nhu cầu mua bù tăng vọt), ngày sát trước nghỉ lễ (`PreHoliday_NonSunday`), ngày đầu/cuối chuỗi Promo, trạng thái kích hoạt `Promo2` theo đúng tháng trong `PromoInterval`, thời gian đối thủ cạnh tranh mở cửa, và 10 sóng hài Fourier mùa vụ năm/tháng.
4. **Tốc độ tính toán Full-Batch nhờ Ma trận Gram (`GramCache` trong `src/models.py`)**:
   - Với $N = 798.454 \gg d = 3.432$, gradient chính xác trên toàn bộ tập dữ liệu $\frac{1}{N} X^\top (Xw - y) = Gw - b$ (với $G = \frac{1}{N} X^\top X \in \mathbb{R}^{3432 \times 3432}$) giúp chạy **2.048 vòng lặp Full-Batch GD / Proximal GD chỉ mất 3,8 – 8,5 giây trên CPU**!

---

## 5. Phân tích Kết quả Thực nghiệm trên Dữ liệu Rossmann

Bạn có thể mở trực tiếp file `results/dashboard.html` trên trình duyệt để xem bảng màu và 6 đồ thị tương tác. Dưới đây là bảng tóm tắt các phát hiện thực nghiệm nổi bật nhất từ `results/metrics_summary.csv`:

| Mô hình (Bài toán tối ưu) | Bộ giải / Lịch bước nhảy | Số điều kiện $\kappa$ | Vòng lặp $T$ | Sai số tối ưu $F(w) - F^*$ | Chuẩn Gradient $\|G(w)\|_2$ | Độ thưa (%) | Holdout **Val RMSPE** | Holdout **$R^2$ (log)** |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Ridge** ($\ell_2 = 5\cdot 10^{-4}$)<br>*Bậc hai lồi mạnh* | Constant GD $\frac{2}{M+m}$ | 19.857 | 2.048 | `4,31e-02` | `9,24e-01` | 0,0% | `0,3528` | `0,4128` |
| **Ridge** ($\ell_2 = 5\cdot 10^{-4}$) | **Silver Strongly-Convex (Part I)** | 19.857 | 2.048 | **`5,23e-03`** | **`3,22e-01`** | 0,0% | **`0,1767`** | **`0,8365`** |
| **Ridge** ($\ell_2 = 5\cdot 10^{-4}$) | Chebyshev (Young 1953) | 19.857 | 2.048 | `3,71e-25` | `2,71e-12` | 0,0% | `0,1407` | `0,8955` |
| **Ridge** ($\ell_2 = 5\cdot 10^{-4}$) | Nesterov AGD (Momentum) | 19.857 | 2.048 | `1,03e-16` | `7,56e-10` | 0,0% | `0,1407` | `0,8955` |
| **Lasso** ($\ell_1 = 2\cdot 10^{-5}$)<br>*Gộp lồi trơn + $\ell_1$* | Constant ISTA ($1/M$) | $\infty$ | 2.047 | `3,63e-04` | `1,27e-03` | 97,3% | `0,1413` | `0,8942` |
| **Lasso** ($\ell_1 = 2\cdot 10^{-5}$) | **Silver Proximal (COLT'25)** | $\infty$ | 2.047 | **`5,32e-06`** | **`1,08e-04`** | **97,6%** | **`0,1417`** | **`0,8939`** |
| **Lasso** ($\ell_1 = 2\cdot 10^{-5}$) | FISTA (Momentum) | $\infty$ | 2.047 | `1,25e-08` | `9,97e-06` | 97,6% | `0,1417` | `0,8936` |
| **Elastic Net**<br>($\ell_1=1,5\cdot 10^{-5}, \ell_2=5\cdot 10^{-4}$) | Constant ISTA ($1/M$) | 19.857 | 2.047 | `2,35e-04` | `1,16e-03` | 97,1% | `0,1411` | `0,8944` |
| **Elastic Net** | **Silver Proximal (COLT'25)** | 19.857 | 2.047 | **`5,82e-07`** | **`4,28e-05`** | **97,4%** | **`0,1413`** | **`0,8945`** |
| **Elastic Net** | V-FISTA (Momentum) | 19.857 | 2.047 | `7,55e-16` | `1,16e-09` | 97,4% | `0,1413` | `0,8945` |
| **Huber-L2** ($\delta=0,12, \ell_2=2\cdot 10^{-3}$)<br>*Trơn không bậc hai* | Constant GD $\frac{2}{M+m}$ | 4.965 | 256 | `2,84e-04` | `2,34e-03` | 0,0% | `0,1395` | `0,8967` |
| **Huber-L2** ($\delta=0,12, \ell_2=2\cdot 10^{-3}$) | **Silver Strongly-Convex (Part I)** | 4.965 | 256 | **`4,43e-05`** | **`6,29e-04`** | 0,0% | **`0,1403`** | **`0,8955`** |
| **Huber-L2** ($\delta=0,12, \ell_2=2\cdot 10^{-3}$) | **Chebyshev (Young 1953)** | 4.965 | 256 | **`1,62e-02` (Hỏng!)** | **`1,28e-01`** | 0,0% | **`0,3466` (Vỡ!)** | **`0,4039`** |
| **Huber-L2** ($\delta=0,12, \ell_2=2\cdot 10^{-3}$) | Nesterov AGD (Momentum) | 4.965 | 256 | `3,57e-07` | `1,14e-04` | 0,0% | `0,1396` | `0,8969` |

### 4 Kết luận Khoa học Đắt giá để đưa vào Báo cáo / Thuyết trình:

1. **Chất lượng dự báo thực tế rất mạnh**: Chỉ với mô hình tuyến tính có điều chuẩn nhưng thiết kế đặc trưng chuẩn xác, mô hình giải thích tới **89,7% phương sai log-doanh số** (`Log R^2 = 0,8969`) trên chân trời dự báo xa 48 ngày của 1.115 cửa hàng, đạt **Val RMSPE ≈ 0,1395 – 0,1417** (sai số tuyệt đối trung bình ~595 EUR/ngày). Đặc biệt **Huber-L2** cho RMSPE tốt nhất nhờ kháng nhiễu trước các ngày doanh số đột biến.
2. **Tăng tốc Proximal GD không cần Momentum (Bài báo COLT 2025)**:
   - Trên **Lasso**, lịch bước nhảy **Silver Proximal** giảm sai số hàm mục tiêu nhỏ hơn **68,3 lần** so với Constant ISTA (`5,32e-06` so với `3,63e-04`) và lọc gọn **97,6% trọng số về đúng số 0** (chỉ giữ ~84 đặc trưng cốt lõi trong 3.432 cột mà vẫn giữ `Val RMSPE = 0,1417`!).
   - Trên **Elastic Net**, **Silver Proximal** giảm sai số hàm mục tiêu nhỏ hơn **404 lần** so với Constant ISTA (`5,82e-07` so với `2,35e-04`).
3. **Minh chứng thực nghiệm hoàn hảo cho ranh giới Bậc hai vs Lồi trơn Tổng quát (Bài báo 1)**:
   - Trên **Ridge** (thuần bậc hai, Hessian không đổi), Chebyshev đạt tốc độ $O(\sqrt{\kappa})$ đúng như định lý Young (1953), trong khi Silver ($O(\kappa^{0,7864})$) vẫn bỏ xa Constant GD gấp 8,2 lần (kéo Val RMSPE từ `0,3528` xuống `0,1767` ở $T=2.048$).
   - Nhưng ngay khi chuyển sang **Huber-L2** (hàm trơn lồi mạnh nhưng **không thuần bậc hai**, độ cong đổi tại ngưỡng $|r| = 0,12$), **Chebyshev lập tức sụp đổ**: sai số hàm mục tiêu tệ hơn Silver **365 lần** (`1,62e-02` vs `4,43e-05`), làm sai số dự báo **Val RMSPE vọt lên `0,3466`**! Ngược lại, **Silver Strongly-Convex** vẫn hội tụ mượt mà, giảm sai số tốt hơn Constant GD **6,4 lần** và đạt `Val RMSPE = 0,1403`.

### Biểu đồ Hội tụ & Dự báo Thực tế trên Rossmann

![Benchmark 1: Ridge Regression](results/figures/02_ridge_convergence.svg)

![Benchmark 2: Lasso Proximal GD](results/figures/03_lasso_proximal_convergence.svg)

![Benchmark 3: Elastic Net Proximal GD](results/figures/04_elastic_net_convergence.svg)

![Benchmark 4: Non-Quadratic Huber-L2](results/figures/05_huber_nonquadratic_chebyshev_vs_silver.svg)

![Dự báo doanh số chuỗi cửa hàng Rossmann 48 ngày](results/figures/06_rossmann_forecast_vs_actual.svg)

---

## 6. Hướng dẫn Chạy lại Kiểm thử & Thực nghiệm

1. Cài đặt thư viện phụ thuộc:
```powershell
pip install -r requirements.txt
```
2. Giải nén bộ dữ liệu Kaggle **Rossmann Store Sales** vào thư mục `./rossmann-store-sales/` (gồm `train.csv`, `test.csv`, `store.csv`).
3. Chạy kiểm thử định lý & thực nghiệm:

```powershell
# 1. Chạy bộ Unit Tests kiểm chứng toàn bộ công thức & định lý của 3 bài báo (~0.4 giây)
python -m unittest discover -s tests -v

# 2. Chạy lại toàn bộ thực nghiệm Rossmann, xuất CSV, 6 biểu đồ SVG, HTML dashboard & file submission
python run_experiments.py
```

---

## 7. Tài liệu tham khảo chính (Có sẵn trong thư mục gốc)

1. **Altschuler, J. M., & Parrilo, P. A. (2023a / JACM 2025)**. *Acceleration by Stepsize Hedging I: Multi-Step Descent and the Silver Stepsize Schedule*. (`2309.07879v1.pdf`)
2. **Altschuler, J. M., & Parrilo, P. A. (2023b / Math. Program. 2024)**. *Acceleration by Stepsize Hedging II: Silver Stepsize Schedule for Smooth Convex Optimization*. (`2309.16530v1.pdf`)
3. **Bok, J., & Altschuler, J. M. (COLT 2025)**. *Accelerating Proximal Gradient Descent via Silver Stepsizes*. (`2412.05497v2.pdf`)
4. **Young, D. (1953)**. *On Richardson's method for solving linear systems with positive definite matrices*. Journal of Mathematics and Physics, 32(1-4), 243–255.
