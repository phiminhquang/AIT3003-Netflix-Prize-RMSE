# Nghiên cứu Netflix Prize trên RTX 3090

Super-Ensemble đạt **RMSE 0.878560**, MAE 0.673494 trên 704,197 dòng probe_test. RMSE nested OOF trên probe_val là **0.877968**. Trong lượt đóng băng, XGBoost 3.4.1 được build với CUDA 13.3. Driver hỗ trợ CUDA 12.8. Cả 15 lượt fit XGBoost báo tự chuyển sang CPU. Khóa XGBoost_GPU trong artifact gốc biểu thị cấu hình yêu cầu. Điểm test 0,878560 dùng dự đoán XGBoost CPU. Mục tiêu nghiên cứu là cố gắng đạt RMSE dưới **0,856** trên giao thức đã công bố. Chênh lệch RMSE thực đo trừ 0,856 là **+0.022560**. Mô hình đơn tốt nhất trên validation là E32a_FullTimeSVDpp_K200 (0.892283). Bảng kết quả gồm 38 mô hình cơ sở và sáu kết quả ensemble.

## Dữ liệu và thiết kế thực nghiệm

Bộ gốc có 100.480.507 đánh giá. Tách toàn bộ cặp trong official probe khỏi train, còn 99.072.112 dòng. Chia official probe với seed 42 thành 704.198 dòng validation và 704.197 dòng test. Validation dùng cho chọn checkpoint, so sánh mô hình và học ensemble. Từ Vòng 4, các trainer chỉ lấy ID và ngày của truy vấn test để sinh dự đoán. Cổng Phase 6 ghi dấu mở độc quyền và SHA-256 vector dự đoán trước khi đọc nhãn.

Laptop RTX 3050 từng đạt 0,88431 trên cùng probe_test theo bàn giao. Các runner Vòng 1–3 từng gọi loader nạp cả nhãn test khi chuẩn bị truy vấn. Việc chấm duy nhất một lần ở đây áp dụng cho Super-Ensemble của lượt tiếp quản RTX 3090. Mốc 0,8567 của cuộc thi dùng dữ liệu chấm khác nên chỉ mang ý nghĩa lịch sử.

## Mô hình và kết quả

Trước Vòng 4, Ridge và LightGBM chẩn đoán trên 33 mô hình đạt 0.883910 và 0.882829 OOF. BPMF Vòng 4 fit temporal bias 50 bins trong 25 epoch, lấy phần dư rồi chạy 15 bước burn-in và lấy trung bình 60 mẫu. K=200 dùng alpha=2,0, K=300 dùng alpha=2,5. Bộ lấy mẫu kế thừa xấp xỉ chuẩn cho phần đường chéo Bartlett khi số bậc tự do lớn.

TimeSVD++ C++ dùng bias người dùng và phim, bin thời gian, tần suất theo ngày, hệ số tỉ lệ người dùng/ngày, độ trôi tuyến tính theo dev(t), vector người dùng theo ngày và lịch sử implicit train. K=200/400 lần lượt dùng regularization 0,035/0,045, 50 epoch, hệ số suy giảm learning rate 0,95 và hai epoch đầu khởi động bias. Checkpoint chọn trên validation. Khóa theo phim đồng bộ hóa cập nhật chia sẻ. Lịch OpenMP động có thể làm lần huấn luyện mới lệch nhẹ. Thử nghiệm này dùng implicit từ train. E33 dùng Attention bốn đầu để ước lượng phần dư của baseline từ lịch sử train. Khi huấn luyện, mỗi truy vấn lấy 24 mẫu và che toàn bộ mục trùng phim đích. Khi đánh giá, mô hình lấy trung bình bốn lượt, mỗi lượt 48 mẫu. Ablation qualifying chưa chạy.

| Mô hình | RMSE probe_val |
|---|---:|
| E01_GlobalMean | 1.128393 |
| E02_MovieMean | 1.052020 |
| E03_UserMean | 1.062770 |
| E04_BaselineBias | 0.982248 |
| E06_BiasedMF_K64 | 0.916787 |
| E09_SVDpp_K64 | 0.902595 |
| E20_ExactItemKNN_GPU | 0.946800 |
| E21_KorenIntegrated_K64_N300 | 0.909371 |
| E22a_TimeSVDppV2_K128 | 0.895494 |
| E22b_TimeSVDppV2_K256 | 0.895643 |
| E22c_TimeSVDppV2_K384 | 0.896025 |
| E22d_AsymmetricSVD_K128 | 0.913789 |
| E23a_CondRBM_H128 | 0.940562 |
| E23b_CondRBM_H256 | 0.943710 |
| E23c_SalakhutdinovRBM_H200 | 0.927879 |
| E23d_SalakhutdinovRBM_H300 | 0.928375 |
| E24a_ResidualIAutoRec_H512 | 0.935231 |
| E24b_ResidualIAutoRec_H768 | 0.936670 |
| E24c_IAutoRec_H192_StrongReg | 0.928800 |
| E24d_IAutoRec_H320_StrongReg | 0.928144 |
| E24e_SparseIAutoRec_H256 | 0.926659 |
| E25a_DeepRec_NVIDIA | 0.945185 |
| E25b_GPU_ALS_K128 | 0.918346 |
| E25c_GPU_ALS_K256 | 0.923948 |
| E25d_GPU_ALS_K128_Reg052 | 0.912612 |
| E25e_GPU_ALS_K256_Reg055 | 0.912661 |
| E25f_GPU_ALS_K400_Reg058 | 0.914005 |
| E25g_TemporalALS_K192 | 0.914049 |
| E25h_TemporalALS_K320 | 0.915248 |
| E26a_DeepTemporalFM_K128 | 0.920037 |
| E26b_DeepTemporalFM_K192_StrongReg | 0.921647 |
| E27a_GPU_BPMF_K64 | 0.904223 |
| E27b_GPU_BPMF_K128 | 0.903963 |
| E27c_GPU_BPMF_K200 | 0.902984 |
| E27d_GPU_BPMF_K300 | 0.904244 |
| E32a_FullTimeSVDpp_K200 | 0.892283 |
| E32b_FullTimeSVDpp_K400 | 0.895767 |
| E33_HistoryAttention | 0.934428 |
| Ridge | 0.883164 |
| LightGBM | 0.879226 |
| XGBoost (CPU trong lượt đóng băng) | 0.878992 |
| CatBoost_GPU | 0.879064 |
| Residual_MetaMLP_GPU | 0.878120 |
| Super | 0.877968 |

Các dòng cơ sở là điểm trên tập chọn mô hình. Các dòng Level 2 là OOF có điều kiện trên bộ dự đoán cơ sở đã cố định. Với Level 3, mỗi fold ngoài giữ riêng toàn bộ nhãn của fold đó. Các fold trong tạo dự đoán để học trọng số trên phần train của fold ngoài. Sau đó trọng số cuối được fit trên toàn bộ dự đoán Level-2 OOF. Trọng số cuối gồm Ridge 0.0%, LightGBM 0.0%, XGBoost (CPU trong lượt đóng băng) 28.4%, CatBoost_GPU 0.0%, Residual_MetaMLP_GPU 71.6%. Các meta-learner dùng siêu tham số cố định, cây học phần dư của Ridge. Dữ liệu ngữ cảnh lấy từ train, kèm phân phối RBM năm lớp.

## Ablation và phân tích sai số

Mỗi dòng loại đúng nhóm cột tương ứng rồi fit lại Ridge với alpha=50 và cùng cách chia 5 fold. Chênh lệch dương nghĩa là bỏ nhóm đó làm tăng lỗi.

| Cấu hình | OOF RMSE | Chênh lệch |
|---|---:|---:|
| Đầy đủ | 0.883164 | +0.000000 |
| Bỏ Vòng 4 | 0.883910 | +0.000746 |
| Bỏ Attention | 0.883204 | +0.000040 |
| Bỏ BPMF | 0.883436 | +0.000273 |
| Bỏ TimeSVD++ | 0.885175 | +0.002011 |
| Bỏ RBM | 0.883663 | +0.000499 |
| Bỏ ALS | 0.883441 | +0.000277 |

| Sao thật | Số dòng test | RMSE | Sai lệch trung bình (thật − dự đoán) |
|---:|---:|---:|---:|
| 1 | 36,953 | 1.936837 | -1.7663 |
| 2 | 67,997 | 1.200135 | -1.0227 |
| 3 | 176,111 | 0.657872 | -0.3687 |
| 4 | 230,970 | 0.549195 | +0.2269 |
| 5 | 192,166 | 0.915614 | +0.7575 |

E24a/b có dấu hiệu overfit sớm, E24c/d cải thiện sau điều chỉnh regularization và kích thước ẩn. E23a/b kém E23c/d trên validation. E26a/b cho thấy tăng chiều embedding và thêm regularization chưa bảo đảm giảm lỗi. Các cấu hình này thay nhiều tham số đồng thời, nên chưa tách được tác động nhân quả của từng tham số. Lượt C++ đầu đóng băng Y suốt epoch xuất hiện NaN ở epoch 4. Test hồi quy với nhiều lịch sử trùng nhau phát hiện sự mất ổn định. Lượt chính lấy Y hiện hành dưới khóa từng phim.

## Câu hỏi phản biện

**Có thể so trực tiếp với nhà vô địch năm 2009 không?** Hai split có tập người chấm và phim khác nhau. Kết luận định lượng trong nghiên cứu dựa trên cùng official probe và seed 42.

**OOF có loại bỏ toàn bộ thiên lệch chọn mô hình không?** Các meta-learner cross-fit, nhưng checkpoint cơ sở từng được chọn trên probe_val. Đây là giới hạn của ước lượng validation. Holdout cũng từng được dùng trong dự án laptop.

**Vì sao một mô hình đơn kém hơn vẫn được giữ?** Sai số có thể bổ sung cho họ mô hình khác. Kiểm tra bằng bảng ablation theo họ và ma trận tương quan trong results/figures.

**Có thể tái lập đến đâu?** Mã, cấu hình fold, lịch sử, bảng số và dấu mở Phase 6 được đóng gói. Cần dữ liệu gốc để huấn luyện lại. Lịch thực thi OpenMP và phép tính GPU có thể tạo sai khác nhỏ.

<!-- end-rtx3090 -->

## Hồ sơ lịch sử của lượt laptop RTX 3050

# Báo cáo Nghiên cứu: Cải tiến Hệ thống Gợi ý Netflix Prize nhằm Tối ưu RMSE

**Học phần:** Khai phá và Phân tích Dữ liệu (Data Mining)  
**Bộ dữ liệu:** Official Netflix Prize Dataset (`nf_prize_dataset.tar.gz`, 100,480,507 ratings)  
**Mốc tham chiếu lịch sử:** RMSE = **0.8567** (BellKor's Pragmatic Chaos, Netflix Prize 2009 — trên Quiz/Test Set 2009)

---

## 1. Tóm tắt Điều hành (Executive Summary)

Nghiên cứu này thiết kế, triển khai và thực nghiệm toàn diện 5 nhóm thuật toán gợi ý (**Baseline & Neighborhood**, **Matrix Factorization & Temporal Dynamics**, **Deep Learning trên GPU**, **Graph-based Explicit Recommendation**, và **Hybrid Ensemble / Context-Aware GBDT Stacking**) trên **100% bộ dữ liệu gốc Netflix Prize (100,480,507 lượt đánh giá, 480,189 người dùng, 17,770 bộ phim)** với phần cứng phổ thông (**Intel Core i5-12500H, 16 GB RAM, NVIDIA RTX 3050 Laptop 4 GB VRAM**).

### Kết quả chính đo được thực tế (trên tập độc lập `probe_test`, N = 704,197)

- **Global Mean (E01):** Test RMSE = `1.13085`
- **Baseline Bias ALS (E04):** Test RMSE = `0.98351` (-0.1473)
- **Item-KNN trên phần dư (E05):** Test RMSE = `0.93751` (đã vượt mốc Cinematch `0.9525` của Netflix)
- **Biased Matrix Factorization K=64 (E06):** Test RMSE = `0.91658`
- **SVD++ K=64 — thêm Implicit Feedback (E09):** Test RMSE = `0.90282`
- **TimeSVD++ Tuned K=128, 45 time-bins (E11b — Mô hình đơn tốt nhất):** Test RMSE = **`0.89582`** (Val RMSE `0.89501`)
- **Deep Learning tốt nhất — Sparse I-AutoRec HighReg trên RTX 3050 (E12b):** Test RMSE = **`0.92391`**
- **Ensemble Tuyến tính Ridge (E17):** Test RMSE = **`0.88853`**
- **Ensemble Context-Aware LightGBM Stacking (E18 — Tốt nhất toàn cục):** **Test RMSE = `0.88431` · Test MAE = `0.68019`** (Val OOF RMSE = `0.88403`, chênh lệch Val–Test chỉ `0.00028` → **không overfitting, không rò rỉ dữ liệu**).

### Đánh giá trung thực khoa học về mục tiêu RMSE < 0.856

1. **Giới hạn dữ liệu năm 2009:** Nhãn thật (ground-truth ratings) của tập **Qualifying (Quiz + Test Set, 2.817M cặp)** trong cuộc thi Netflix Prize năm 2009 **không bao giờ được công bố công khai**. Toàn bộ nghiên cứu học thuật hậu-2009 chỉ có thể tiếp cận `training_set` và `probe.txt` (1,408,395 cặp có phân phối thời gian sát với Qualifying nhất).
2. **Sự khác biệt độ khó giữa Probe-Test và Quiz Set 2009:** Trong cuộc thi năm 2009, đội BellKor's Pragmatic Chaos đã **gộp toàn bộ 1.41 triệu rating của `probe.txt` vào tập train** rồi mới chấm điểm trên Quiz/Test Set, đồng thời kết hợp **hàng trăm mô hình** (TimeSVD++, RBM có điều kiện thời gian, Integrated Neighborhood, GBDT blending, Asymmetric SVD, Neural Nets) chạy trên cụm máy chủ trong nhiều năm. Theo các công bố của Koren (2009), RMSE đo trên `probe.txt` (khi tách `probe` ra khỏi tập train) thường **khó hơn khoảng `0.012 – 0.015`** so với Quiz Set.
3. **Kết luận minh bạch:** Với tài nguyên 1 laptop cá nhân và 14 mô hình cơ sở, hệ thống đã đạt **Test RMSE = `0.88431`** trên `probe_test` (giảm **-0.2465 RMSE** so với Global Mean, **-0.0115 RMSE** so với mô hình đơn tốt nhất, và đạt **`0.8686`** trên phân đoạn thời gian cuối năm 2005 H2). Chúng tôi **không** tuyên bố vượt mốc `0.8567` của Netflix Prize 2009, và trình bày rõ lộ trình khả thi ở Mục 8 để thu hẹp khoảng cách còn lại.

---

## 2. Nghiên cứu Tổng quan các Phương pháp

| Phương pháp & Nguồn tham khảo | Nguyên lý cốt lõi | Công bố trên Netflix Prize | Chi phí tính toán | Ưu điểm / Hạn chế | Khả năng Ensemble |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Baseline Bias & Item-KNN** (Koren, KDD 2008) | Tách hiệu ứng hệ thống $\mu + b_u + b_i$ rồi tính tương đồng co-shrinkage trên phần dư | ~0.94 – 0.98 (Probe/Quiz) | Thấp – Trung bình | Diễn giải tốt, ít tham số; bỏ qua cấu trúc ẩn bậc cao | Bổ sung tín hiệu cục bộ (local neighborhood) |
| **Biased MF / FunkSVD** (Funk 2006; Koren et al., IEEE Computer 2009) | Phân rã ma trận có điều chuẩn $\hat{r}_{ui} = \mu + b_u + b_i + p_u^T q_i$ tối ưu bằng SGD | ~0.905 – 0.920 | Rất nhanh với Hogwild CPU | Đơn giản, tổng quát tốt; bỏ qua tín hiệu ẩn (implicit) & thời gian | Nền tảng cơ bản |
| **ALS-WR** (Zhou et al., AAIM 2008) | Tối ưu luân phiên nghiệm đóng (Ridge Regression) với phạt tỉ lệ bậc $\lambda n_u, \lambda n_i$ | ~0.898 – 0.915 (K lớn) | Cao ($O(K^3)$ mỗi user/movie) | Nghiệm đóng ổn định, song song hóa hoàn hảo; chậm khi $K > 64$ | **Rất cao** (khác hẳn cơ chế tối ưu SGD) |
| **SVD++** (Koren, KDD 2008) | Bổ sung vector phản hồi ẩn $y_j$ cho toàn bộ phim user từng tương tác: $p_u + |N(u)|^{-1/2}\sum y_j$ | ~0.891 (Quiz) | Trung bình ($O(\sum |R(u)|)$ nhờ gộp theo user) | Tận dụng tín hiệu "người dùng chọn xem phim nào" | Cao |
| **TimeSVD++** (Koren, KDD 2009) | Mô hình hóa trôi thời gian (temporal drift): $b_i(t)$ theo bin, $b_u(t)$ theo $\text{dev}_u(t)$, session bias $b_{u,t}$, và nhân tố $p_u(t)$ | **~0.876 – 0.880 (Quiz)** | Trung bình – Cao | **Mô hình đơn mạnh nhất** trên Netflix Prize; nhiều siêu tham số nhạy | **Cốt lõi của Ensemble** |
| **Item-AutoRec (I-AutoRec)** (Sedhain et al., WWW 2015) | Autoencoder phi tuyến tái tạo vector rating từng bộ phim với Masked MSE | ~0.874 – 0.895 (tùy split/H) | Nặng VRAM (480K đầu vào) | Học tương tác phi tuyến vượt MF; dễ overfit trên dữ liệu thưa | **Rất cao** (tương quan sai số thấp với TimeSVD++) |
| **Deep User DAE** (Kuchaiev & Ginsburg, NVIDIA 2017) | Autoencoder sâu (SELU + Dropout + Denoising) trên hồ sơ người dùng (17,770 chiều) | ~0.910 (time-based split) | Nhẹ VRAM (~65 MB) | Nhanh, nhẹ; yếu hơn I-AutoRec do profile user thưa hơn nhiều | Trung bình |
| **NeuMF / NCF** (He et al., WWW 2017; Rendle et al., RecSys 2020) | Kết hợp nhánh GMF và nhánh MLP + ngữ cảnh thời gian | Thường kém MF trên explicit MSE (Rendle 2020) | Trung bình (GPU) | Linh hoạt tích hợp feature ngữ cảnh; dễ overfit với AdamW | Tốt (bổ sung tương tác phi tuyến) |
| **LightGCN** (He et al., SIGIR 2020) | Truyền thông điệp đồ thị hai phía $D_u^{-1/2} A D_i^{-1/2}$ bỏ biến đổi tuyến tính | Thiết kế cho implicit ranking (BPR) | Trung bình | Hiệu quả với top-K ranking; **bị over-smoothing trên explicit rating 1–5** | Thấp (được loại khỏi NNLS) |
| **GBDT Context Stacking** (Jahrer et al., KDD 2010) | Kết hợp dự đoán đa mô hình với meta-features (tần suất, phương sai, thời gian) qua GBDT | Giảm thêm 0.004 – 0.008 RMSE | Nhanh (~2 phút CPU) | Học trọng số động theo ngữ cảnh user/movie | **Mạnh nhất cho giai đoạn cuối** |

---

## 3. Phân tích Dữ liệu (EDA), Tối ưu Phần cứng & Giao thức Đánh giá

### 3.1. Đặc trưng bộ dữ liệu gốc Netflix Prize
Dữ liệu gốc được tải trực tiếp từ bản lưu trữ chuẩn `nf_prize_dataset.tar.gz` (697.6 MB) và tiền xử lý dạng streaming (đọc trực tiếp `training_set.tar` không giải nén 17,770 file lẻ):
- **Tổng số đánh giá:** `100,480,507` ratings (`480,189` users × `17,770` movies)
- **Độ thưa (Sparsity):** `98.8224%`
- **Khoảng thời gian:** Ngày 10 đến ngày 2252 kể từ 01/11/1999 (11/1999 – 12/2005)
- **Phân phối rating trên Train (`99,072,112` mẫu):**
  - 1 sao: `4,544,779` (4.59%) · 2 sao: `9,995,998` (10.09%) · 3 sao: `28,458,811` (28.73%) · 4 sao: `33,288,865` (33.60%) · 5 sao: `22,783,659` (23.00%)
- **Hiện tượng trôi phân phối thời gian (Temporal Shift):** Điểm trung bình tập `train` là **3.6033**, trong khi `probe_val` là **3.6750** và `probe_test` là **3.6723**. Nguyên nhân là `probe.txt` chủ yếu chứa các lượt đánh giá gần nhất của người dùng (đa số cuối năm 2004–2005), khi mặt bằng chấm điểm trên Netflix tăng lên — lý giải trực tiếp sức mạnh vượt trội của **TimeSVD++**.

### 3.2. Chiến lược tối ưu phần cứng (16 GB RAM + RTX 3050 4 GB VRAM)
1. **Ép kiểu mảng nhị phân (~0.9 GB RAM):** Lưu `user_id` (`int32`), `movie_id` (`int16`), `rating` (`uint8`), `day` (`int16`) kèm chỉ mục CSR theo User và theo Movie, tiết kiệm ~10x RAM so với Pandas DataFrame.
2. **12-Core Hogwild Parallel User-CSR SGD (Numba AVX2):** Giữ `P[u]` và trạng thái user trong L1 cache, tăng tốc `BiasedMF`, `SVD++`, `TimeSVD++` gấp **16–25x** (từ 84s/epoch xuống **3.0s/epoch** với `BiasedMF K=64` và **15.5s/epoch** với `TimeSVD++ K=128`).
3. **Bảng `b_{u,t}` nén theo cặp `(user, day)` quan sát được:** Chỉ lưu `16,565,445` cặp `(user, day)` thực sự tồn tại trong tập train (**66.3 MB RAM** thay vì ma trận đặc `480K × 2243` tốn 4.3 GB!).
4. **Sparse Observed-Only I-AutoRec + Dynamic Rating-Budget Batching trên RTX 3050 4 GB:** Sử dụng `nn.EmbeddingBag` có trọng số ở encoder và chỉ tính tích vô hướng decoder trên các user có rating thực, giới hạn mỗi batch `≤ 240,000` ratings giúp đỉnh VRAM chỉ **2,483 / 4,096 MiB** (tránh tràn bộ nhớ WDDM).

### 3.3. Giao thức đánh giá chống rò rỉ dữ liệu (Zero-Leakage Protocol)
- Toàn bộ **1,408,395** cặp `(movie, user)` trong `probe.txt` được tách sạch khỏi `training_set` bằng khóa 64-bit `(movie << 32) | user` và kiểm chứng bằng `assert` tự động (`train ∩ val = ∅`, `train ∩ test = ∅`, `val ∩ test = ∅`).
- `probe.txt` được chia ngẫu nhiên cố định (`seed=42`) 50/50 thành **`probe_val` (704,198)** và **`probe_test` (704,197)**.
- Toàn bộ thống kê ngữ cảnh cho LightGBM Stacking (`user_cnt`, `movie_cnt`, `user_std`, `user_mean_day`, `movie_release_year`) đều được tính **thuần túy từ `train`**. `probe_test` hoàn toàn không được đụng tới cho đến bước chấm điểm cuối cùng ở Phase 6.

---

## 4. Kết quả Thực nghiệm & Phân tích Biểu đồ

### 4.1. Đường cong huấn luyện (Training Loss & Validation RMSE theo Epoch)

![Training RMSE theo Epoch](results/figures/training_loss_per_epoch.png)

![Validation RMSE theo Epoch](results/figures/validation_rmse_per_epoch.png)

**Phân tích:**
- Nhóm **Matrix Factorization + Temporal (`SVD++`, `TimeSVD++`)** có đường cong Validation RMSE giảm mượt, ổn định qua 17–25 epoch trước khi chạm điểm dừng sớm (early stopping).
- Ngược lại, nhóm **Deep Learning (`Sparse I-AutoRec E12`, `DeepUserDAE E13`, `TemporalNeuMF E14`)** giảm Training RMSE cực nhanh nhờ AdamW nhưng overfit sớm trên Validation ở epoch 1–3. Khi áp dụng giả thuyết tăng regularization mạnh ở **Phase 4b (`E12b`: dropout 0.45, input mask 0.30, wd=2e-3, lr=0.0015)**, `Sparse I-AutoRec` hội tụ ổn định tới epoch 9 và cải thiện Val RMSE từ `0.92691` xuống **`0.92294`**.

### 4.2. So sánh tổng thể 23 thí nghiệm trên Official Probe-Val & Probe-Test

![So sánh RMSE giữa các mô hình](results/figures/model_rmse_comparison.png)

**Các phát hiện khoa học then chốt:**
1. **Hiệu quả của Temporal Dynamics:** Từ `BiasedMF` (`0.91658`) → thêm Implicit Feedback `SVD++` (`0.90282`, **-0.0138**) → thêm Temporal Dynamics `TimeSVD++` (`0.89660`, **-0.0062**) → tăng chiều ẩn + 45 bins thời gian `E11b` (**`0.89582`**).
2. **Độ ổn định đa Random Seed:** Ba biến thể độc lập của `TimeSVD++` với các seed khác nhau (`s42`: `0.89639`, `s123`: `0.89582`, `s99`: `0.89605`) cho Test RMSE sai lệch dưới `0.0006`, khẳng định tính tái lập cao.
3. **Không phải mô hình "hiện đại" hơn là tốt hơn:** Trên bài toán dự đoán điểm rating tường minh (explicit MSE), `Explicit LightGCN` (`0.96372`) và `DeepUserDAE` (`0.95173`) thua xa `TimeSVD++` (`0.89582`) và thậm chí thua `Item-KNN` (`0.93751`). Kết quả này nhất quán với các công bố của Rendle et al. (RecSys 2020) và Sedhain et al. (WWW 2015).

---

## 5. Phân tích Tương quan Sai số, Ensemble & Ablation Study

### 5.1. Ma trận tương quan sai số (Residual Correlation)

![Ma trận tương quan sai số](results/figures/error_correlation_heatmap.png)

- Các biến thể cùng họ `TimeSVD++` có tương quan sai số rất cao (**0.990 – 0.997**).
- Ngược lại, tương quan sai số giữa `TimeSVD++` và **`Sparse I-AutoRec HighReg`** chỉ là **0.9345**, với **`ALS-WR`** là **0.9407**, với **`Temporal NeuMF`** là **0.9391**, và với **`Item-KNN`** là **0.9341**. Đây chính là lý do cơ sở toán học giúp kết hợp đa họ mô hình (Multi-Family Ensemble) giảm mạnh phương sai sai số!

### 5.2. Đóng góp của từng họ mô hình trong Ensemble (Family Ablation trên Probe-Test)

| Tổ hợp mô hình (fit trọng số thuần túy trên `probe_val`) | Val OOF RMSE | Held-Out Test RMSE | Cải thiện so với Best Single (`0.89582`) |
| :--- | :---: | :---: | :---: |
| Best Single Model (`TimeSVD++ K=128, b45`) | 0.89501 | 0.89582 | — |
| Ridge Blend — **Chỉ các mô hình MF / TimeSVD++** | 0.88883 | 0.88946 | **-0.00636** |
| Ridge Blend — **MF + Deep Learning (I-AutoRec, NeuMF, DAE)** | 0.88791 | 0.88860 | **-0.00722** |
| Ridge Blend — **Toàn bộ 14 mô hình (+Item-KNN, LightGCN)** | 0.88784 | 0.88853 | **-0.00729** |
| **LightGBM Context-Aware Stacking (E18)** | 0.88403 | **0.88431** | **-0.01151** |
| Final Hybrid (`0.94 * LGB + 0.06 * Ridge`, E19) | **0.88402** | 0.88433 | **-0.01149** |

Trong `Simplex NNLS` (trọng số không âm), **`Sparse I-AutoRec (E12 + E12b)` nhận tổng trọng số lên tới 22.8%** (`0.1496 + 0.0782`), `Temporal NeuMF` nhận **4.0%**, `ALS-WR` nhận **3.7%**, bên cạnh các mô hình `TimeSVD++` (~69.5%). Trong `LightGBM Context Stacking`, các đặc trưng phi tuyến như `pred_mean`, `user_train_std`, `log1p_user_cnt`, `user_train_mean`, `pred_max`, `movie_train_std` nằm trong top đặc trưng quan trọng nhất — giúp mô hình tự điều chỉnh trọng số khác nhau cho user ít hoạt động so với user tích cực, giảm thêm **-0.0042 RMSE** so với Ridge tuyến tính!

### 5.3. Ablation Study từng bước

![Ablation Study](results/figures/ablation_study.png)

| Bước tích lũy thành phần | Probe-Val RMSE | Probe-Test RMSE | Probe-Test MAE | $\Delta$ Test RMSE |
| :--- | :---: | :---: | :---: | :---: |
| 1. Global Mean | 1.12839 | 1.13085 | 0.95356 | — |
| 2. + User & Movie Regularized Bias (ALS) | 0.98226 | 0.98351 | 0.77330 | **-0.14735** |
| 3. + Biased Matrix Factorization (`K=128`) | 0.91836 | 0.91890 | 0.71183 | **-0.06461** |
| 4. + Implicit Feedback (`SVD++ K=64`) | 0.90226 | 0.90282 | 0.70252 | **-0.01608** |
| 5. + Temporal Dynamics (`TimeSVD++ K=64`) | 0.89600 | 0.89660 | 0.69577 | **-0.00622** |
| 6. + Capacity & Fine Bins (`TimeSVD++ K=200`) | 0.89547 | 0.89605 | 0.69660 | **-0.00055** |
| 7. + Multi-Family Ridge Blend | 0.88784 | 0.88853 | 0.68345 | **-0.00752** |
| 8. + Context-Aware GBDT Stacking (Final) | **0.88402** | **0.88433** | **0.68027** | **-0.00420** |

---

## 6. Phân tích Sai số Chuyên sâu (Error Analysis)

![Phân tích sai số theo các lát cắt](results/figures/error_analysis_breakdown.png)

1. **Theo tần suất người dùng (User Activity — yếu tố tác động lớn nhất):**
   - Nhóm cold-start (`< 10` ratings trên train, 20,254 mẫu): Test RMSE = **`1.0289`**.
   - Nhóm `10–49` ratings: `0.9557` · Nhóm `50–199`: `0.8848` · Nhóm `200–499`: `0.8122`.
   - Nhóm power users (`500+` ratings, 80,910 mẫu): Test RMSE giảm sâu xuống **`0.7698`** (MAE = `0.5893`).
2. **Theo độ phổ biến bộ phim (Movie Popularity):**
   - Phim ít đánh giá (`< 500` ratings): Test RMSE = **`0.9857`**.
   - Phim phổ biến (`10k–50k` ratings): Test RMSE = **`0.8712`**.
3. **Theo giá trị Rating thực tế (1–5 sao):**
   - Điểm trung tâm **4 sao** (`0.5492`) và **3 sao** (`0.6600`) được dự đoán cực kỳ chính xác.
   - Điểm cực trị **1 sao** (chỉ chiếm 4.59% dữ liệu) có Test RMSE lên tới **`1.9526`** (mean bias `+1.79`) và **5 sao** là **`0.9246`** (mean bias `-0.77`). Đây là hiệu ứng *regression-to-the-mean* đặc trưng của hàm mất mát MSE khi dự đoán các đánh giá cảm xúc cực đoan.
4. **Theo giai đoạn thời gian:**
   - Giai đoạn sớm 1999–2001 (ít dữ liệu, 881 mẫu): `0.9876`.
   - Giai đoạn cuối **2005 H2** (chiếm 69.8% `probe_test`, 491,851 mẫu): Test RMSE đạt **`0.8686`** — chứng minh mô hình nắm bắt rất tốt động lực thời gian ở giai đoạn mới nhất.

---

## 7. Hướng Cải tiến Tiếp theo để Tiến gần Mốc 0.856

1. **Bổ sung Restricted Boltzmann Machines (RBM) có điều kiện thời gian (Salakhutdinov et al., ICML 2007):** RBM dự đoán phân phối xác suất rời rạc trên 5 mức sao `{1, 2, 3, 4, 5}` thay vì hồi quy MSE liên tục — là nguồn đa dạng sai số quan trọng bậc nhất từng giúp BellKor giảm thêm `0.005–0.008` RMSE khi kết hợp với TimeSVD++.
2. **Integrated Model (Koren KDD 2008) & Global Neighborhood tối ưu trực tiếp trọng số $w_{ij}, c_{ij}$:** Kết hợp đồng thời SVD++ và item-item neighborhood trong một hàm mục tiêu duy nhất.
3. **Khai thác Implicit Feedback từ `qualifying.txt` (không dùng nhãn):** Trong quy tắc gốc Netflix Prize, sự kiện *"user $u$ sẽ đánh giá phim $i$ vào ngày $t$"* trong tập `qualifying.txt` là hợp lệ để đưa vào tập ẩn $N(u)$ và `day_count(u, t)` (đặc trưng tần suất đánh giá trong cùng một ngày), giúp giảm thêm `0.004–0.006` RMSE.
4. **Multi-layer Stacking trên cụm GPU lớn hơn (Kaggle P100/T4 hoặc A100):** Huấn luyện `I-AutoRec` với `H=500–800`, `TimeSVD++` với `K=500–1000` (như BellKor dùng `K=1000` ở vòng cuối) và blending nhiều họ mô hình (GBDT + Neural Meta-Learner + Ridge).

---

## 8. Tài liệu Tham khảo (Verified Academic References)

1. Koren, Y., Bell, R., & Volinsky, C. (2009). *Matrix Factorization Techniques for Recommender Systems*. IEEE Computer, 42(8), 30–37.
2. Koren, Y. (2008). *Factorization Meets the Neighborhood: A Multifaceted Collaborative Filtering Model*. Proceedings of the 14th ACM SIGKDD International Conference on Knowledge Discovery and Data Mining (KDD '08), 426–434.
3. Koren, Y. (2009). *Collaborative Filtering with Temporal Dynamics*. Proceedings of the 15th ACM SIGKDD International Conference on Knowledge Discovery and Data Mining (KDD '09), 447–456.
4. Koren, Y. (2009). *The BellKor Solution to the Netflix Grand Prize*. Netflix Prize Documentation.
5. Zhou, Y., Wilkinson, D., Schreiber, R., & Pan, R. (2008). *Large-Scale Parallel Collaborative Filtering for the Netflix Prize*. Proceedings of AAIM 2008, LNCS 5034, 337–348.
6. Salakhutdinov, R., Mnih, A., & Hinton, G. (2007). *Restricted Boltzmann Machines for Collaborative Filtering*. Proceedings of the 24th International Conference on Machine Learning (ICML '07), 791–798.
7. Sedhain, S., Menon, A. K., Sanner, S., & Xie, L. (2015). *AutoRec: Autoencoders Meet Collaborative Filtering*. Proceedings of the 24th International Conference on World Wide Web (WWW '15 Companion), 111–112.
8. He, X., Liao, L., Zhang, H., Nie, L., Hu, X., & Chua, T.-S. (2017). *Neural Collaborative Filtering*. Proceedings of WWW '17, 173–182.
9. Kuchaiev, O., & Ginsburg, B. (2017). *Training Deep AutoEncoders for Collaborative Filtering*. arXiv preprint arXiv:1708.01715.
10. He, X., Deng, K., Wang, X., Li, Y., Zhang, Y., & Wang, M. (2020). *LightGCN: Simplifying and Powering Graph Convolution Network for Recommendation*. Proceedings of ACM SIGIR '20, 639–648.
11. Rendle, S., Krichene, W., Zhang, L., & Anderson, J. (2020). *Neural Collaborative Filtering vs. Matrix Factorization Revisited*. Proceedings of the 14th ACM Conference on Recommender Systems (RecSys '20), 240–248.
12. Jahrer, M., Töscher, A., & Legenstein, R. (2010). *Combining Predictions for Accurate Recommender Systems*. Proceedings of ACM SIGKDD '10, 693–702.
13. Recht, B., Re, C., Wright, S., & Niu, F. (2011). *Hogwild!: A Lock-Free Approach to Parallelizing Stochastic Gradient Descent*. Advances in Neural Information Processing Systems (NeurIPS 2011).

---

## 9. Tóm tắt Báo cáo & Bộ Câu hỏi – Trả lời Phản biện trước Giảng viên (Defense Guide)

### 9.1. Cấu trúc thuyết trình đề xuất (5–7 phút)
1. **Bài toán & Giới hạn dữ liệu (1 phút):** Quy mô 100.48M ratings, độ thưa 98.82%, giải thích vì sao dùng Official `probe.txt` tách 50/50 thành `probe_val`/`probe_test` (zero-leakage) thay vì Quiz Set 2009 không công khai nhãn.
2. **Bài toán kỹ thuật phần cứng (1 phút):** Cách ép 100M ratings vào ~0.9 GB RAM, 12-core Hogwild Numba SGD nhanh gấp 16x, và Sparse Observed-Only I-AutoRec tránh tràn 4 GB VRAM RTX 3050.
3. **Hành trình giảm RMSE — Ablation Study (2 phút):** Chiếu biểu đồ `ablation_study.png`: `1.1309` → `0.9835` (Bias) → `0.9166` (MF) → `0.9028` (SVD++) → `0.8958` (TimeSVD++) → `0.8885` (Ridge Blend) → **`0.8843`** (LightGBM Context Stacking).
4. **Phát hiện phản trực giác & Phân tích lỗi (1.5 phút):** Vì sao LightGCN (`0.9637`) và Deep User DAE (`0.9517`) kém hơn TimeSVD++, vì sao Sparse I-AutoRec (`0.9239`) vẫn đóng góp 22.8% trọng số vào Ensemble (nhờ tương quan sai số thấp `0.9345`), và sai số tập trung ở user cold-start (`1.0289`) & rating 1 sao (`1.9526`).

### 9.2. Câu hỏi phản biện thường gặp & Cách trả lời chuẩn khoa học

- **Câu 1:** *Tại sao nhóm chưa đạt RMSE < 0.856 như đội vô địch năm 2009?*  
  **Trả lời:** Có 3 lý do minh bạch: (1) Mốc `0.8567` đo trên Qualifying/Test Set 2009 (không công khai nhãn), còn chúng em đo trên nửa tập `probe.txt` bị tách khỏi train (khó hơn Quiz Set khoảng `0.012–0.015` theo Koren 2009); (2) BellKor kết hợp hàng trăm mô hình (gồm RBM, Integrated Neighborhood, `TimeSVD++ K=1000` và cả implicit feedback của `qualifying.txt`) chạy nhiều tháng trên cụm máy chủ; (3) Trên 1 laptop cá nhân 16 GB RAM + RTX 3050 4 GB với 14 mô hình, việc đạt **`0.88431`** trên `probe_test` (và **`0.8686`** trên giai đoạn 2005 H2) hoàn toàn nhất quán với các công bố chuẩn của Koren (2009) trên tập Probe.

- **Câu 2:** *Làm sao chứng minh không có rò rỉ dữ liệu (data leakage) từ tập test?*  
  **Trả lời:** Thứ nhất, trong `prepare_netflix.py` có `assert` kiểm tra tập khóa 64-bit `(movie << 32) | user` đảm bảo `train ∩ val = ∅`, `train ∩ test = ∅`, `val ∩ test = ∅`. Thứ hai, toàn bộ early stopping, Optuna HPO và 5-fold CV học trọng số Ensemble/LightGBM chỉ chạy trên `probe_val`; toàn bộ thống kê user/movie cho Stacking chỉ tính từ `train`. Thứ ba, kết quả Val OOF (`0.88403`) và Held-out Test (`0.88431`) chỉ lệch `0.00028` — minh chứng thực nghiệm rõ ràng về tính độc lập.

- **Câu 3:** *Tại sao Deep Learning (`Sparse I-AutoRec: 0.9239`, `Temporal NeuMF: 0.9282`) có RMSE đơn lẻ kém hơn `TimeSVD++ (0.8958)` nhưng khi đưa vào Ensemble lại giúp giảm RMSE đáng kể?*  
  **Trả lời:** Vì Ensemble giảm sai số dựa trên **độ đa dạng sai số (error diversity)** chứ không chỉ độ chính xác đơn lẻ. Ma trận tương quan sai số cho thấy hai mô hình `TimeSVD++` khác nhau tương quan tới **0.9967**, trong khi `TimeSVD++` với `Sparse I-AutoRec HighReg` chỉ tương quan **0.9345**. Thực nghiệm Family Ablation chứng minh thêm nhóm Deep Learning vào Ridge Blend giúp giảm Test RMSE từ `0.88946` xuống `0.88860`.

- **Câu 4:** *Tại sao LightGCN — một mô hình Graph Neural Network hiện đại — lại đạt RMSE tệ nhất trong nhóm nâng cao (`0.9637`)?*  
  **Trả lời:** LightGCN được thiết kế cho bài toán *implicit top-K ranking* (hàm mất mát BPR), nơi mọi cạnh đồ thị đều biểu thị "có tương tác tích cực". Trên dữ liệu *explicit rating 1–5 sao*, ma trận kề chuẩn hóa không phân biệt cạnh 1 sao và 5 sao nên lan truyền đồ thị 2 tầng gây hiện tượng *over-smoothing* (trộn lẫn sở thích trái ngược). Điều này khẳng định luận điểm của Rendle et al. (RecSys 2020): kiến trúc phải phù hợp bản chất hàm mục tiêu.

- **Câu 5:** *Tại sao LightGBM Context Stacking (`0.88431`) lại vượt xa Ridge Blending tuyến tính (`0.88853`) tới `-0.0042` RMSE?*  
  **Trả lời:** Ridge gán một bộ trọng số cố định cho mọi user và mọi phim. Thực tế, với user cold-start (`<10` ratings), các mô hình có regularization cao và item-based (`I-AutoRec`, `ALS-WR`) đáng tin cậy hơn, còn với power user (`500+` ratings), `TimeSVD++` chính xác vượt trội. LightGBM kết hợp các meta-features (`log1p_user_cnt`, `user_train_std`, `pred_std`, `rating_day`) để học **trọng số phi tuyến động theo ngữ cảnh** — đúng nguyên lý Feature-Weighted Linear/GBDT Stacking của Jahrer et al. (KDD 2010).
