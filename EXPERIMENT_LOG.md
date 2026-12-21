# Nhật ký RTX 3090

1. CPU hoàn thành E06 và E09. Kiểm kê 33 mô hình trước Vòng 4. Chẩn đoán Ridge 0.883910, LightGBM 0.882829 trên probe_val.
2. BPMF K=200/300 chạy trên GPU và TimeSVD++ K=200/400 chạy bằng OpenMP. Lượt C++ đầu phân kỳ ở epoch 4. Log sự cố nằm ở logs/E32a_diverged.log. Lượt đã sửa cập nhật implicit theo từng người dùng.
3. Fit năm meta-learner và Super-Ensemble lồng fold. Super-Ensemble đạt **RMSE 0.878560**, MAE 0.673494 trên 704,197 dòng probe_test. RMSE nested OOF trên probe_val là **0.877968**. Trong lượt đóng băng, XGBoost 3.4.1 được build với CUDA 13.3. Driver hỗ trợ CUDA 12.8. Cả 15 lượt fit XGBoost báo tự chuyển sang CPU. Khóa XGBoost_GPU trong artifact gốc biểu thị cấu hình yêu cầu. Điểm test 0,878560 dùng dự đoán XGBoost CPU.
4. Chi tiết epoch nằm ở results/histories và thời lượng huấn luyện ở results/experiments.csv. Bảng dưới dùng RMSE validation cho mô hình cơ sở và OOF cho ensemble.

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

<!-- end-rtx3090 -->

## Hồ sơ lịch sử của lượt laptop RTX 3050

# Nhật ký Thực nghiệm (EXPERIMENT_LOG.md)

Tài liệu này ghi nhận đầy đủ, trung thực và theo trình tự thời gian **tất cả các thí nghiệm đã chạy** trên bộ dữ liệu gốc **Netflix Prize (100,480,507 ratings)**, bao gồm cả các thử nghiệm thất bại/hạn chế và nguyên nhân.

- **Môi trường phần cứng:** Intel Core i5-12500H (12 cores / 16 threads) · 16 GB RAM (15.71 GB usable) · NVIDIA GeForce RTX 3050 Laptop GPU (4 GB VRAM, CUDA 12.4) · Windows 11.
- **Môi trường phần mềm:** Python 3.12.16 · PyTorch 2.6.0+cu124 · Numba 0.68.1 · LightGBM 4.7.0 · Optuna 5.1.0 · Scikit-learn 1.10.0.
- **Giao thức chia tập dữ liệu (`official_probe_50_50_val_test_seed42`):**
  - `train`: **99,072,112** ratings (toàn bộ `training_set.tar` đã loại sạch 100% các cặp thuộc `probe.txt`).
  - `probe_val`: **704,198** ratings (50% tập `probe.txt`, seed=42) — chỉ dùng để early stopping, tuning Optuna và học trọng số Ensemble.
  - `probe_test`: **704,197** ratings (50% còn lại của `probe.txt`, seed=42) — **niêm phong tuyệt đối**, chỉ mở khóa đánh giá **1 lần duy nhất** ở Phase 6.
  - Kiểm tra rò rỉ dữ liệu: `train ∩ val = ∅`, `train ∩ test = ∅`, `val ∩ test = ∅` (PASS).

---

## 1. Bảng tổng hợp kết quả đo thực tế (Full 100.48M Netflix Prize)

| Experiment | Model | Data Split | Parameters chính | Val RMSE | Val MAE | Test RMSE (Held-Out) | Test MAE | Training Time | Ghi chú / Nhóm |
| :--- | :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **E01** | Global Mean | Official Probe 50/50 | `mu=3.6033` | 1.128393 | 0.951932 | 1.130853 | 0.953555 | 0.16s | Nhóm 1 – Baseline |
| **E02** | Movie Mean (Reg) | Official Probe 50/50 | `reg=10.0` | 1.052020 | 0.849316 | 1.053407 | 0.850404 | 3.02s | Nhóm 1 – Item Mean |
| **E03** | User Mean (Reg) | Official Probe 50/50 | `reg=10.0` | 1.062770 | 0.855233 | 1.064896 | 0.856960 | 3.00s | Nhóm 1 – User Mean |
| **E04** | Baseline Bias (ALS) | Official Probe 50/50 | `reg_u=12, reg_i=25, iters=12` | 0.982263 | 0.772291 | 0.983506 | 0.773300 | 32.05s | Nhóm 1 – Koren Bias |
| **E05** | Item-KNN (Residual) | Official Probe 50/50 | `svd_dim=48, k=40, shrink_sim=50` | 0.936623 | 0.722055 | 0.937509 | 0.722436 | 76.47s | Nhóm 1 – Vượt Cinematch (0.9525) |
| **E06** | Biased MF (K=64) | Official Probe 50/50 | `K=64, lr_f=0.008, reg_f=0.025, ep=26` | 0.916036 | 0.708829 | 0.916578 | 0.709389 | 84.05s | Nhóm 2 – FunkSVD (12-core Hogwild) |
| **E07** | Biased MF (K=128) | Official Probe 50/50 | `K=128, lr_f=0.008, reg_f=0.028, ep=26` | 0.918364 | 0.711284 | 0.918901 | 0.711833 | 153.00s | Nhóm 2 – Cao phương sai hơn K=64 |
| **E08** | ALS-WR (K=32) | Official Probe 50/50 | `K=32, reg_lambda=0.065, ep=10` | 0.921769 | 0.711036 | 0.922317 | 0.711210 | 421.07s | Nhóm 2 – Closed-form Ridge ALS |
| **E09** | SVD++ (K=64) | Official Probe 50/50 | `K=64, lr_f=0.0075, reg_f=0.022, ep=26` | 0.902259 | 0.701797 | 0.902821 | 0.702523 | 236.63s | Nhóm 2 – Thêm Implicit Feedback |
| **E10** | TimeSVD++ (K=64) | Official Probe 50/50 | `K=64, bins=30, lr=0.0075, reg=0.022` | 0.895995 | 0.694933 | 0.896602 | 0.695766 | 267.03s | Nhóm 2 – Thêm Temporal Dynamics |
| **E11a** | TimeSVD++ Tuned (K=128, s42) | Official Probe 50/50 | `K=128, bins=30, Optuna HPO, ep=17` | 0.895595 | 0.695744 | 0.896393 | 0.696536 | 367.19s | Phase 4 – Optuna HPO (seed 42) |
| **E11b** | TimeSVD++ Tuned (K=128, b45, s123) | Official Probe 50/50 | `K=128, bins=45, reg*1.15, seed=123` | **0.895008** | 0.695665 | **0.895819** | 0.696494 | 539.32s | **Mô hình đơn tốt nhất** + Multi-seed |
| **E11c** | TimeSVD++ OverReg (K=200, Reg=0.038) | Official Probe 50/50 | `K=200, reg_f=0.038, lr=0.0065, ep=16` | 0.905368 | 0.705419 | 0.905787 | 0.706105 | 540.00s | Thử nghiệm âm tính (underfitting) |
| **E11d** | TimeSVD++ SweetSpot (K=200, Reg=0.018) | Official Probe 50/50 | `K=200, reg_f=0.018, bins=45, seed=99` | 0.895467 | 0.695925 | 0.896052 | 0.696597 | 917.07s | Khẳng định vùng reg tối ưu [0.014, 0.020] |
| **E12** | Sparse I-AutoRec (H=96, GPU) | Official Probe 50/50 | `H=96, drop=0.25, mask=0.15, lr=0.004` | 0.926915 | 0.711968 | 0.927826 | 0.712682 | 639.69s | Nhóm 3 – GPU RTX 3050 (overfit sớm ep 3) |
| **E12b** | Sparse I-AutoRec HighReg (H=96, GPU) | Official Probe 50/50 | `H=96, drop=0.45, mask=0.30, wd=2e-3` | 0.922943 | 0.706646 | 0.923910 | 0.707366 | 1205.88s | Nhóm 3 – Cải tiến chống overfit (-0.0040) |
| **E13** | Deep User DAE (384-256, GPU) | Official Probe 50/50 | `h=384-256, SELU, drop=0.45, ep=1` | 0.950625 | 0.738713 | 0.951726 | 0.739913 | 211.49s | Nhóm 3 – U-AutoRec kém I-AutoRec |
| **E14** | Temporal NeuMF (GPU) | Official Probe 50/50 | `gmf=48, mlp=32, bs=65536, ep=2` | 0.927535 | 0.717998 | 0.928226 | 0.718330 | 295.18s | Nhóm 3 – NCF + Temporal Context |
| **E15** | Explicit LightGCN (K=48, L=2) | Official Probe 50/50 | `K=48, L=2, alpha=0.35, ep=16` | 0.962877 | 0.753240 | 0.963718 | 0.753870 | 181.76s | Nhóm 4 – Over-smoothing trên explicit rating |
| **E16** | Ensemble: Simplex NNLS | Official Probe 50/50 | 14 base models (5-fold OOF Val) | 0.889264 | 0.689988 | 0.889973 | 0.690733 | 26.8s | Nhóm 5 – Trọng số lồi không âm |
| **E17** | Ensemble: Ridge Linear Blend | Official Probe 50/50 | `alpha=100.0`, 14 base models | 0.887841 | 0.682743 | 0.888528 | 0.683451 | 1.1s | Nhóm 5 – Kết hợp tuyến tính Ridge |
| **E18** | **Ensemble: LightGBM Context Stacking** | Official Probe 50/50 | 5-fold CV LightGBM + 14 meta-features | 0.884031 | **0.679868** | **0.884306** | **0.680194** | 131.5s | **Tốt nhất trên Probe-Test (-0.0115 vs single)** |
| **E19** | Ensemble: Final Hybrid (LGB + Ridge) | Official Probe 50/50 | `0.94 * LGB + 0.06 * Ridge` | **0.884016** | 0.679909 | 0.884333 | 0.680269 | 132.6s | Tốt nhất trên Val OOF (tương đương E18) |

---

## 2. Nhật ký các thí nghiệm thất bại / sự cố kỹ thuật & bài học (Trung thực khoa học)

1. **Thử nghiệm lỗi hiệu năng #1 — Single-thread Random-Order BiasedMF SGD:**
   - *Hiện tượng:* Chạy `BiasedMF (K=64)` đơn luồng trên mảng 99M xáo trộn ngẫu nhiên mất **80–86 giây/epoch** và mới đạt Val RMSE `0.964` ở epoch 7 do truy cập bộ nhớ phân mảnh (cache miss trên bảng 123 MB `P`) và regularization quá cao (`reg_f=0.055`).
   - *Giải pháp:* Chuyển sang **12-core Hogwild Parallel User-CSR SGD** (đưa vector `P[u]` vào L1 cache trong suốt các rating của user `u`) và điều chỉnh regularization theo Koren (2008/2009). Tốc độ tăng **~16–25x** (từ 84s xuống **3.0s/epoch** với `K=64`, **5.3s/epoch** với `K=128`), Val RMSE giảm mạnh xuống **0.91604**.

2. **Thử nghiệm lỗi tài nguyên #2 — `Sparse I-AutoRec (H=256)` chạm trần 4 GB VRAM RTX 3050:**
   - *Hiện tượng:* Với `H=256`, `enc_emb` (491 MB) + `dec_weight` (491 MB) + dense gradients (982 MB) + optimizer state (982 MB) + batch chứa phim bom tấn (>200K ratings/phim) vượt quá 4,096 MiB (`nvidia-smi` đo 3,921 MiB, 87°C), kích hoạt **Windows WDDM shared-memory paging** sang RAM hệ thống làm chậm >10 phút chưa xong epoch 1.
   - *Giải pháp:* Tối ưu sang **`H=96` + Dynamic Rating-Budget Batching (`max_ratings_per_batch=240,000`) + `AdamW` + AMP fp16**. Đỉnh VRAM giảm xuống **2,483 MiB** (76°C), tốc độ ổn định ~90s/epoch.

3. **Thử nghiệm âm tính #3 — Quá điều chuẩn (Over-regularization) ở `E11c (TimeSVD++ K=200, reg_f=0.038)`:**
   - *Giả thuyết ban đầu:* Vì `E11a` (`reg_f=0.0123`) có khoảng cách train–val lớn (0.649 vs 0.8956), ta thử tăng mạnh `reg_f=0.038`.
   - *Kết quả:* Val RMSE bị kém đi rõ rệt (**0.90537** ở ep 16, tệ hơn `E11b` tới +0.0104).
   - *Bài học:* Trên tập dữ liệu lớn 99M ratings, vùng regularization tối ưu của `TimeSVD++` rất hẹp (`reg_f ∈ [0.014, 0.020]`). Khi chỉnh về **`reg_f=0.018` (`E11d`)**, Val RMSE lập tức trở lại **0.89547** và đóng góp tích cực vào Ensemble.

4. **Thử nghiệm âm tính #4 — `E15 (Explicit LightGCN)` & `E13 (Deep User DAE)`:**
   - `Explicit LightGCN (L=2)` chỉ đạt **0.96288**, kém hơn cả `Item-KNN (0.93662)` và `BiasedMF (0.91604)`. Nguyên nhân: truyền thông điệp đồ thị không trọng số theo điểm rating làm trộn lẫn cạnh 1 sao và 5 sao (over-smoothing).
   - `Deep User DAE` chỉ đạt **0.95062** và overfit ngay sau epoch 1, khẳng định thực nghiệm của Sedhain et al. (2015) rằng mã hóa theo **Item (I-AutoRec: 0.92294)** vượt trội mã hóa theo **User (U-AutoRec)** trên dữ liệu thưa như Netflix.

---

## 3. Chi tiết Phase 4 — Optuna HPO (6 Trials, K=48, 6 Epochs Proxy)

| Trial | Proxy Val RMSE (6 ep, K=48) | `lr_f` | `lr_b` | `lr_but` | `reg_f` | `reg_b` | `reg_but` | `lr_decay` |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 0 | 0.91253 | 0.00672 | 0.00956 | 0.00552 | 0.02467 | 0.00514 | 0.00397 | 0.8846 |
| **1 (Best)** | **0.90263** | **0.00990** | **0.00694** | **0.00534** | **0.01230** | **0.01905** | **0.01333** | **0.8970** |
| 2 | 0.91471 | 0.00577 | 0.00473 | 0.00305 | 0.02257 | 0.00802 | 0.00506 | 0.9289 |
| 3 | 0.91390 | 0.00558 | 0.00523 | 0.00332 | 0.02078 | 0.01415 | 0.00429 | 0.9211 |
| 4 | 0.90582 | 0.00798 | 0.00417 | 0.00464 | 0.01473 | 0.00444 | 0.01642 | 0.9573 |
| 5 | 0.91170 | 0.00946 | 0.00529 | 0.00229 | 0.02735 | 0.00812 | 0.00373 | 0.9196 |

*Nhận xét khoa học:* Proxy ngắn hạn (6 epoch) ưu ái `reg_f` nhỏ (`0.0123`) để hội tụ nhanh, vì vậy khi mở rộng sang huấn luyện dài hạn 20–24 epoch (`E11b`, `E11d`), tăng nhẹ regularization lên `0.014–0.018` giúp giảm tiếp Val RMSE từ `0.89560` xuống `0.89501`.
