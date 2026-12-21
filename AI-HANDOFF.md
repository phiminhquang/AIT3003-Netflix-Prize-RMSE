# Bàn giao kết quả RTX 3090

Super-Ensemble đạt **RMSE 0.878560**, MAE 0.673494 trên 704,197 dòng probe_test. RMSE nested OOF trên probe_val là **0.877968**. Trong lượt đóng băng, XGBoost 3.4.1 được build với CUDA 13.3. Driver hỗ trợ CUDA 12.8. Cả 15 lượt fit XGBoost báo tự chuyển sang CPU. Khóa XGBoost_GPU trong artifact gốc biểu thị cấu hình yêu cầu. Điểm test 0,878560 dùng dự đoán XGBoost CPU. Chi tiết trong RESEARCH_REPORT.md và results/final_evaluation_3090.json. Dấu mở Phase 6 ở results/phase6_opened.json. Toàn bộ gói kết quả VPS đã được giải nén trực tiếp vào repository này.

<!-- end-rtx3090 -->

## Hồ sơ lịch sử bàn giao trước Phase 6

## Tiếp quản RTX 3090 · Vòng 4 đang chạy

Bước A hoàn tất. E06, E09 và 33 dự đoán validation đã xác nhận. Ridge 5-fold OOF 0.883910, LightGBM OOF 0.882829. Chi tiết ở results/diagnostic_val.json. Bước B chạy trên VPS trong tmux bpmf4 và fulltime4. Xem logs/bpmf4.console và logs/E32*_FullTime*.log. Lượt C++ đóng băng implicit vector suốt epoch phân kỳ ở epoch 4, đã dừng và lưu logs/E32a_diverged.log. Phiên bản sửa khóa theo phim và đọc Y hiện hành đã qua test hồi quy.

Tmux finish4 điều phối Attention, kiểm tra 38 cặp dự đoán, pytest, ensemble lồng fold, một lần Phase 6, biểu đồ, báo cáo, pytest cuối và ZIP. Trạng thái nằm ở logs/finish4.console. Gói sau nghiệm thu xuất ra /workspace/netflix-rmse-research-rtx3090-final.zip, SHA-256 nằm trong tệp cùng tên đuôi .sha256. Kiểm tra results/phase6_opened.json trước bất kỳ thao tác tiếp quản nào. Khi đã có dấu mở, dùng kết quả đã lưu. Không chạy lại đánh giá.

# AI-HANDOFF — Netflix Prize RMSE Research (RTX 3090 Vast.ai)

> **Cập nhật:** 2026-12-14 14:26 (+07:00)  
> **Người bàn giao:** Antigravity (Gemini 4 Neon High) → **Người tiếp nhận:** Codex  
> **Mục tiêu gốc (Google Docs của Quang):** Cải tiến hệ thống gợi ý trên **Official Netflix Prize Dataset (100,480,507 ratings)** nhằm đẩy RMSE xuống thấp nhất có thể (hướng tới mốc lịch sử BellKor `0.8567` / `< 0.856`), ưu tiên **tính trung thực khoa học tuyệt đối (zero test leakage)**, khả năng tái lập, Ablation Study, biểu đồ và báo cáo tiếng Việt hoàn chỉnh để phản biện.  
> **Deadline:** Còn ~13–14 tiếng (Quang báo còn ~18 tiếng lúc 09:36).

---

## 1. Thông tin phần cứng máy GPU RTX 3090 (VPS đã đóng sau nghiệm thu)

- **Phần cứng VPS:**
  - GPU: `NVIDIA GeForce RTX 3090` (**24 GB VRAM**, CUDA `12.8`, driver `570.195.03`)
  - CPU: `Intel Xeon E5-2697 v2` (12 vCPU cấp phát, không có AVX2; có sẵn `/usr/bin/g++`, `/usr/bin/gcc`, `tmux`)
  - RAM: `64.5 GB` khả dụng | Disk: `65 GB SSD`
- **Python environment trên VPS:** `/venv/main/bin/python` (Python `3.12.16`, `PyTorch 2.11.0+cu128`, `Numba 0.68.1`, `LightGBM`, `XGBoost`, `CatBoost`, `Optuna`, `Scikit-learn`, `Matplotlib`, `Seaborn`, `Pytest`).
- **Gói khởi đầu Giai đoạn 1 (laptop RTX 3050 4GB cũ):** mốc cũ Best single `TimeSVD++ K=128 = 0.89582`, Best ensemble `LightGBM Stacking = 0.88431` trên `probe_test` (đã lưu lịch sử đầy đủ trong `results/final_evaluation.json` và `RESEARCH_REPORT.md`).

---

## 2. Giao thức dữ liệu (ZERO LEAKAGE — BẮT BUỘC GIỮ NGUYÊN)

- Dữ liệu gốc đã tải & tiền xử lý hoàn tất trong `/workspace/netflix-rmse-research/data/processed/`:
  - Giao thức: `official_probe_50_50_val_test_seed42` (khớp 100% với bản laptop cũ để so sánh công bằng!)
  - `train`: **99,072,112** ratings (`train_users.npy`, `train_movies.npy`, `train_ratings.npy`, `train_days.npy`, cộng sẵn `train_user_*` CSR và `train_movie_*` CSR)
  - `probe_val`: **704,198** ratings (`val_*.npy`) — CHỈ dùng để early stopping, chọn hyperparameter, fit blending/stacking (5-fold CV OOF)
  - `probe_test`: **704,197** ratings (`test_*.npy`) — **NIÊM PHONG TUYỆT ĐỐI**, CHỈ đánh giá 1 lần duy nhất ở Phase 6 cuối cùng!
  - Dữ liệu thô mở rộng trong `data/raw/extracted/` còn có `qualifying.txt` (2,817,131 cặp `(user, movie, date)` **không có nhãn rating** — có thể dùng làm 1 thực nghiệm Ablation riêng có ghi chú rõ `+Qualifying Implicit (Zero Labels)` theo chuẩn Koren KDD 2008/2009 nếu muốn kiểm chứng, TUYỆT ĐỐI không chạm `probe_test`).

---

## 3. Hiện trạng đã hoàn thành trên VPS (31+ mô hình đa họ đã lưu predictions!)

Toàn bộ mảng dự đoán `*_val.npy` và `*_test.npy` nằm tại `/workspace/netflix-rmse-research/results/predictions/`. Các lịch sử theo epoch nằm ở `results/histories/*.json` và log thực nghiệm append-only ở `results/experiments.csv` & `results/experiments.jsonl`.

### Các mô hình đã chạy xong trên RTX 3090 (Validation RMSE trên `probe_val`, N=704,198):
| Mã | Mô hình | Val RMSE | Ghi chú |
| :--- | :--- | :---: | :--- |
| `E01–E04` | GlobalMean, MovieMean, UserMean, Koren BaselineBias | `1.128 → 0.982` | Baselines + lưu `checkpoints/E04_BaselineBias_3090.npz` |
| `E20` | Exact GPU Item-Item Pearson KNN (17770×17770) | `0.94680` | Tính exact trên 3090 trong 19.3s; lưu `checkpoints/exact_item_top300.npz` |
| `E21` | **Koren Integrated Neighborhood + SVD++ (K=64, N=300)** | **`0.90937`** | Họ Neighborhood học `w_ij, c_ij` bằng SGD |
| `E22a` | **TimeSVD++ v2 (K=128, bins=35, Top-3 snap)** | **`0.89549`** | Có `b_i_freq`, `c_ut`, nearest-day smooth, sửa `Y-decay` |
| `E22b` | **TimeSVD++ v2 (K=256, bins=45, Top-3 snap)** | **`0.89564`** | Đa hạng + đa seed (`seed=123`) |
| `E22c` | **TimeSVD++ v2 (K=384, bins=60, Top-3 snap)** | **`0.89603`** | Hạng cao (`seed=777`) |
| `E22d` | **Asymmetric SVD / Factorized Neighborhood (K=128)** | **`~0.9144`** | Không có bảng `P_u`, biểu diễn user hoàn toàn qua phim đã chấm |
| `E23a/b` | CondSoftmax RBM (H=128 / H=256, batch norm) | `0.94056 / 0.94371` | Có lưu `*_probs.npy` (5 lớp `P(r=1..5)`) |
| `E23c/d` | **Salakhutdinov CondSoftmax RBM (H=200 / H=300)** | **`0.92788 / 0.92837`** | Chuẩn per-movie norm ICML 2007 + lưu 5-class `*_probs.npy` |
| `E24a/b` | Residual I-AutoRec (H=512 / H=768) | `0.93523 / 0.93667` | Overfit Ep 3 (bài học ablation tốt) |
| `E24c/d` | Strong-Reg Residual I-AutoRec (H=192 / H=320) | `0.92880 / 0.92814` | Cải thiện overfit nhờ `wd=0.015–0.022` |
| `E24e` | **Sparse I-AutoRec (H=256, movie-mean)** | **`0.92666`** | Bản RTX 3090 mở khóa từ `H=96` laptop |
| `E25a` | NVIDIA DeepRec (6L SELU 512-512-1024 + Dense Refeeding) | `0.94518` | Vượt bản User DAE laptop (`0.9517`) |
| `E25b/c` | GPU Batched ALS-WR (K=128 reg=0.065 / K=256 reg=0.075) | `0.91835 / 0.92395` | Closed-form CUDA Cholesky |
| `E25d/e/f` | **GPU Batched ALS-WR SweetSpot (K=128 / 256 / 400)** | **`0.91261 / 0.91266 / 0.91400`** | Zhou et al. 2008 `reg=0.052–0.058`, chạy 6–17 phút/model |
| `E25g/h` | **Temporal-Detrended GPU ALS-WR (K=192 / K=320)** | **`0.91405 / 0.91525`** | Đề xuất lai mới: Koren Temporal Bias + GPU ALS-WR |
| `E26a/b` | **Deep Temporal FM (K=128 / K=192, Wide&Deep GPU)** | **`0.92004 / 0.92165`** | Vượt `Temporal NeuMF` cũ (`0.92754`), chạy 3.5 phút |
| `E27a/b` | **GPU BPMF Gibbs Sampling (K=64 / K=128, ICML 2008)** | **`0.90422 / 0.90396`** | **Ngôi sao mới!** Bayesian Monte Carlo BMA trên temporal residuals, chỉ 6.5 phút! |

- **Lưu ý tiến trình đang chạy nốt (~2–4 phút sau thời điểm handoff):**
  - `tmux` session `gpu_r3`: **ĐÃ XONG 100%** (`ROUND-3 GPU SUITE COMPLETE!`).
  - `tmux` session `cpu_suite`: đã xong `E22d AsymmetricSVD`, đang chạy nốt `E06_BiasedMF_K64` (~10 giây nữa xong) và `E09_SVDpp_K64` (~3 phút nữa xong). Kiểm tra bằng `tmux ls` và `tail -n 10 logs/train_cpu_v2.log`.

---

## 4. Việc cần Codex tiếp tục thực hiện ngay (Lộ trình tối ưu để phá sâu RMSE!)

### Bước A — Chẩn đoán OOF Validation hiện tại (5 phút, CHỈ trên `probe_val`!)
1. Đợi `cpu_suite` xong nốt `E06`/`E09` (hoặc kiểm tra `tmux ls`), sau đó chạy 1 script ngắn chẩn đoán Ridge / LightGBM 5-fold OOF **chỉ trên `probe_val`** với tất cả ~31 mô hình hiện có (xem OOF Val RMSE đã tụt sâu dưới `0.8840` bao nhiêu rồi và mô hình nào đang gánh trọng số cao nhất).

### Bước B — Đợt Vòng 4 quyết định để kéo RMSE xuống sâu nhất có thể (dùng thế mạnh C++ & GPU của Codex!)
Nhắm đúng 4 hướng có **ROI hạ RMSE cao nhất** đã thấy từ thực nghiệm Vòng 1–3:
1. **Đẩy mạnh `GPU BPMF` (hiện đang là ngôi sao non-SGD mạnh nhất: `0.90396` chỉ trong 6.9 phút!):**
   - Trong `src/models/gpu_bpmf_and_tals.py`, nâng cấp **`GPU BPMF (K=200 & K=300, alpha_obs=2.0–2.5, burn_in=15, n_samples=60)`** VÀ thử **2-stage BPMF**: lấy **temporal bias từ `TimeSVD++` hoặc chạy BPMF trên phần dư đã khử temporal tốt hơn** → có tiềm năng kéo đơn mô hình BPMF xuống **`~0.892–0.898`**!
2. **Viết `C++ OpenMP Full Koren TimeSVD++` (`g++ -O3 -ffast-math -fopenmp`) — Mục tiêu đơn mô hình `< 0.885`:**
   - Lý do `E22a/b/c` dừng ở `0.8955`: (i) mới chạy 28 epochs và ở Ep 28 vẫn đang giảm đều mỗi epoch, (ii) dùng `reg_p=reg_q=0.016–0.020` khiến `train_rmse=0.676` bị overfit mạnh, (iii) chưa có **day-specific user factor `p_{u,k,t}`** / **temporal spline** và **fine-tuning cuối ở learning rate thấp giảm race condition Hogwild**!
   - Dùng `g++ -O3 -ffast-math -fopenmp` chạy **45–55 epochs** với `K=200`, `K=400`, `reg_f ∈ [0.030, 0.055]`, `lr_decay = 0.95`, khởi tạo nhỏ + warmup bias → kéo đơn mô hình TimeSVD++ tụt sâu từ `0.895` xuống vùng **`0.880–0.888`**!
   - *(Tùy chọn Ablation khoa học cực đắt giá):* Chạy thêm **1 thực nghiệm riêng có nhãn rõ `(+Qualifying Implicit, Zero Labels)`** thêm các cặp `(user, movie)` KHÔNG CÓ NHÃN từ `data/raw/extracted/qualifying.txt` vào tập `N(u)` (theo đúng Koren KDD 2008/2009 — 100% không chạm `probe_test`) để đo chính xác tác động của implicit feedback mở rộng!
3. **Bổ sung 1 mô hình Attention / Transformer hoặc Pure Neighborhood C++ (nếu còn dư thời gian):**
   - **Pure Koren Item-Item Neighborhood SGD (Koren KDD 2008 Eq. 11 — không có MF, chỉ `b_u(t) + b_i(t) + w_{ij} + c_{ij}`)** bằng C++ OpenMP (nhanh gấp 5× Numba) → độ tương quan sai số rất thấp với MF/BPMF/RBM!
   - Hoặc **Attention-based History Rating Predictor (PyTorch RTX 3090)** để phủ đủ Nhóm 3 (*Attention/Transformer-based Recommendation*) trong đề bài.
4. **Chạy Phase 5 & Phase 6 Super-Ensemble (`src/ensemble/super_stacking.py` + `run_3090_suite.py --stage ensemble`):**
   - **Nhớ cập nhật danh sách `catalog` trong `run_3090_suite.py` (`run_ensemble_stage`)** để nạp ĐẦY ĐỦ tất cả mô hình từ Vòng 1, Vòng 2, Vòng 3 và Vòng 4 (bao gồm cả `E23c/d_SalakhutdinovRBM_*_probs.npy` — hiện `run_ensemble_stage` mới liệt kê danh sách Vòng 1!).
   - Tối ưu 5 meta-learners (Ridge, LightGBM, XGBoost GPU, CatBoost GPU, Residual Meta-MLP GPU) + Level-3 Super-Ensemble **hoàn toàn trên `probe_val` (5-fold CV OOF)**, sau đó mở khóa đánh giá **1 lần duy nhất** trên `probe_test`!
   - Tái sinh toàn bộ 6 biểu đồ publication-ready (`results/figures/*.png`) với dữ liệu mới.

### Bước C — Cập nhật Báo cáo, Nhật ký & Đóng gói bàn giao (1–1.5 tiếng cuối)
1. Cập nhật đầy đủ **`RESEARCH_REPORT.md`**, **`EXPERIMENT_LOG.md`**, **`README.md`** bằng tiếng Việt (giữ tính trung thực khoa học 100%: phân biệt rõ số liệu thực nghiệm trên `probe_test` vs mốc Netflix Prize Quiz/Test 2009, ghi đầy đủ các thí nghiệm thất bại/overfit như `E24a/b`, `E23a/b`, `E26a`, bảng Ablation Study, Error Analysis và bộ câu hỏi–trả lời phản biện trước giảng viên).
2. Chạy lại `pytest tests -v` xác nhận tất cả unit & smoke tests PASS.
3. Nén toàn bộ mã nguồn + bảng kết quả CSV/JSON + biểu đồ + báo cáo (bỏ `data/`, `checkpoints/`, `results/predictions/*.npy` lớn) thành file `netflix-rmse-research-rtx3090-final.zip` (toàn bộ 116 file bên trong đã được giải nén đầy đủ vào repository này).
4. Đã hoàn tất nghiệm thu và dừng máy chủ VPS sau khi tải gói kết quả cuối.

---

## 5. Các file mã nguồn cốt lõi trên VPS (`/workspace/netflix-rmse-research/`)
- `src/models/gpu_als_knn.py` — Exact GPU Item-KNN & GPU Batched ALS-WR
- `src/models/rbm_gpu.py` & `src/models/rbm_salakhutdinov.py` — Conditional Softmax RBM (với per-movie count norm & 5-class probabilities)
- `src/models/deep_3090.py` & `src/models/deep_models.py` — Residual I-AutoRec, Sparse I-AutoRec, NVIDIA DeepRec 6L SELU
- `src/models/gpu_deep_temporal_fm.py` — Deep Temporal Factorization Machine (Wide&Deep)
- `src/models/gpu_bpmf_and_tals.py` — Temporal Bias, Temporal-Detrended GPU ALS-WR, GPU BPMF (CUDA Cholesky Gibbs BMA)
- `src/models/timesvdpp_v2.py` — TimeSVD++ v2, KorenIntegratedModel, AsymmetricSVD
- `src/ensemble/super_stacking.py` — Rich Meta-Features + 5 Meta-Learners (Ridge, LGB, XGB GPU, CatBoost GPU, Meta-MLP GPU) + Level-3 Super-Blend
- `src/training/run_3090_suite.py`, `run_3090_round2_gpu.py`, `run_3090_round3_gpu.py`
- `tests/test_metrics_and_leakage.py`, `tests/test_models_smoke.py`, `tests/test_3090_models_smoke.py`
