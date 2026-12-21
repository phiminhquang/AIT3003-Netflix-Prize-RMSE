# AIT3003 — Nghiên cứu Cải tiến Hệ thống Gợi ý trên Netflix Prize Dataset (Tối ưu RMSE)

> **Học phần:** `2627I_AIT3003_1` — Khai phá và Phân tích Dữ liệu (UET-VNU)  
> **Bộ dữ liệu gốc:** Official Netflix Prize Dataset (`nf_prize_dataset.tar.gz` — **100,480,507** ratings · **480,189** users · **17,770** movies · độ thưa **98.82%**)  
> **Giao thức đánh giá:** Zero-Leakage Official Probe Split (`train = 99,072,112` · `probe_val = 704,198` · `probe_test = 704,197` niêm phong SHA-256, `seed = 42`)  
> **Kết quả cuối cùng (VPS RTX 3090 — 38 mô hình đa họ + Super-Ensemble 3 tầng):**  
> **Held-Out `probe_test` RMSE = `0.878560` · MAE = `0.673494`** *(Val Nested OOF RMSE = `0.877968` · vượt Cinematch `0.9525` tới `-0.0739` và vượt mốc Laptop RTX 3050 cũ `0.88431` tới `-0.00575`)*

---

## 📌 DÀNH CHO THÀNH VIÊN NHÓM LÀM BÁO CÁO (ĐỌC TRƯỚC!)

👉 **Xem ngay file hướng dẫn viết báo cáo IEEE LaTeX chi tiết tại:** **[docs/HUONG_DAN_LAM_BAO_CAO_IEEE.md](./docs/HUONG_DAN_LAM_BAO_CAO_IEEE.md)**  
*(Có sẵn bảng đối chiếu số liệu chuẩn tránh nhầm lẫn, khung mục IEEE 2 cột, danh sách hình vẽ & bảng cần chèn, và prompt mẫu đưa vào Claude/AI để xuất LaTeX chuẩn không bịa số).*

### Tóm tắt nhanh các tệp quan trọng nhất (Báo cáo, Slide & Dữ liệu thực nghiệm):
1. **Báo cáo Seminar chính thức (PDF):**  
   → [`report/AIT3003_Nhom4_BaoCaoSeminar.pdf`](./report/AIT3003_Nhom4_BaoCaoSeminar.pdf) *(35 trang LaTeX — Nhóm 4, lớp `2627I_AIT3003_1`)*.
2. **Slide thuyết trình CHÍNH THỨC (PDF đã xuất từ bản Canva thuyết trình trên lớp):**  
   → [`slides/AIT3003_Nhom4_Slide_ThuyetTrinh.pdf`](./slides/AIT3003_Nhom4_Slide_ThuyetTrinh.pdf) *(hoặc [**Mở bản gốc Canva**](https://www.canva.com/design/DAHZu9NZnPU/PGGpg4DsLh-mOGE5bbpE4w/edit))*.
3. **Slide HTML tham khảo (chỉ để tham khảo chi tiết số liệu & xem offline):**  
   → [`slides/Netflix_Prize_RTX3090_Presentation.html`](./slides/Netflix_Prize_RTX3090_Presentation.html) *(bản tham khảo 12 trang offline, có nhúng đủ 6 biểu đồ PNG + Q&A + Speaker Notes — bấm `N` xem ghi chú, `G` mở mục lục)*.
4. **Báo cáo nghiên cứu đầy đủ (nguồn chữ chi tiết cho phần thực nghiệm Netflix Prize):**  
   → [`RESEARCH_REPORT.md`](./RESEARCH_REPORT.md)  
   - **Dòng 1–100:** Kết quả chính thức **Giai đoạn 2 — VPS RTX 3090 (`0.878560`, 38 mô hình)** *(đây là kết quả chính cuối cùng!)*.
   - **Dòng 102–309:** Hồ sơ đầy đủ **Giai đoạn 1 — Laptop RTX 3050 (`0.88431`, 14 mô hình)**, gồm EDA chi tiết, tổng quan học thuật 10 phương pháp, phân tích lỗi theo nhóm user/phim/năm, 13 tài liệu tham khảo học thuật đã kiểm chứng và bộ Q&A phản biện.
5. **Toàn bộ gói kết quả VPS RTX 3090 (`netflix-rmse-research-rtx3090-final.zip` — đủ 116 file đã giải nén trực tiếp vào repo này!):**
   - Bảng tổng hợp 38 mô hình + 6 tầng Ensemble (RTX 3090): [`results/final_summary_table_3090.csv`](./results/final_summary_table_3090.csv)
   - JSON đầy đủ (Validation 38 mô hình, 96 đặc trưng Stacking, trọng số 5-fold Nested CV, Ablation theo họ, lỗi theo 1–5 sao): [`results/final_evaluation_3090.json`](./results/final_evaluation_3090.json)
   - Bằng chứng chấm điểm `probe_test` 1 lần duy nhất (Phase 6) & chữ ký niêm phong SHA-256: [`results/phase6_score.json`](./results/phase6_score.json) và [`results/phase6_opened.json`](./results/phase6_opened.json)
   - **6 biểu đồ PNG chất lượng cao sẵn sàng chèn vào LaTeX (`\includegraphics`):** thư mục [`results/figures/`](./results/figures/)
   - Nhật ký toàn bộ thực nghiệm (kể cả lỗi overfit & sửa bug NaN C++): [`EXPERIMENT_LOG.md`](./EXPERIMENT_LOG.md)
   - Log chạy thực tế trên VPS & kết quả **16/16 unit tests PASS**: [`logs/pytest_final.log`](./logs/pytest_final.log), [`logs/finish4.console`](./logs/finish4.console)

> ⚠️ **Lưu ý quan trọng tránh nhầm số khi viết báo cáo:**  
> Trong thư mục `results/` có cả file kết quả **Giai đoạn 1 (Laptop RTX 3050 cũ)** không có hậu tố `_3090` (`final_summary_table.csv`, `final_evaluation.json` → `0.88431`) và file **Giai đoạn 2 (VPS RTX 3090 cuối cùng)** có hậu tố `_3090` (`final_summary_table_3090.csv`, `final_evaluation_3090.json` → **`0.878560`**). Khi viết báo cáo hãy dùng **mốc RTX 3090 (`0.878560`) làm kết quả chính**, và đặt mốc Laptop RTX 3050 (`0.88431`) làm **mốc đối chứng Giai đoạn 1** để thể hiện quá trình nâng cấp hệ thống!

---

## 1. Bảng Kết quả Chính (VPS RTX 3090 — 38 mô hình cơ sở, 6 họ thuật toán)

| Nhóm / Mô hình tiêu biểu | `probe_val` RMSE | `probe_test` RMSE | Ghi chú kỹ thuật |
| :--- | :---: | :---: | :--- |
| `E01` Global Mean | 1.128393 | — | Baseline đoán trung bình `3.603` |
| `E04` Baseline Bias (Koren ALS) | 0.982248 | — | Bias người dùng + phim có điều chuẩn |
| *Mốc thương mại Netflix Cinematch (2006)* | *—* | *0.9525 (Quiz)* | *Hệ thống gốc của Netflix trước cuộc thi* |
| `E20` Exact GPU Item-KNN (17,770×17,770) | 0.946800 | — | Tính Pearson exact toàn ma trận trên RTX 3090 (19.3s) |
| `E25a` NVIDIA DeepRec (6L SELU) | 0.945185 | — | Deep User Autoencoder + Dense Refeeding |
| `E33` History Attention (4-Head GPU) | 0.934428 | — | Attention trên lịch sử train (che phim đích) |
| `E23c` Salakhutdinov CondSoftmax RBM (H=200) | 0.927879 | — | Chuẩn hóa per-movie (ICML 2007) + xuất 5 xác suất sao |
| `E24e` Sparse I-AutoRec (H=256) | 0.926659 | — | Item Autoencoder trên quan sát thưa |
| `E26a` Deep Temporal FM (K=128) | 0.920037 | — | Wide&Deep + ngữ cảnh thời gian |
| `E06` Biased MF (K=64) | 0.916787 | — | Phân rã ma trận SGD song song |
| `E25d` GPU Batched ALS-WR (K=128, reg=0.052) | 0.912612 | — | Nghiệm đóng Cholesky trên CUDA |
| `E21` Koren Integrated Neighborhood (K=64, N=300) | 0.909371 | — | Kết hợp SVD++ và hàng xóm tích hợp |
| `E27c` **GPU BPMF Gibbs Sampling (K=200)** | **0.902984** | — | **Non-SGD mạnh nhất** (15 burn-in + 60 mẫu BMA, không overfit) |
| `E09` SVD++ (K=64) | 0.902595 | — | Bổ sung Implicit Feedback `N(u)` |
| `E22a` TimeSVD++ v2 (K=128, Numba) | 0.895494 | — | Động học thời gian + tần suất theo ngày |
| `E32a` **C++ OpenMP Full TimeSVD++ (K=200)** | **0.892283** | — | **Mô hình đơn mạnh nhất toàn nghiên cứu** |
| *Giai đoạn 1 (Laptop RTX 3050 — LightGBM Stacking)* | *0.884030* | *0.884310* | *14 mô hình cơ sở (đối chứng nâng cấp)* |
| Level-2 Meta: Ridge (`alpha=50`) | 0.883164 | — | Stacking tuyến tính trên 38 mô hình (5-fold OOF) |
| Level-2 Meta: LightGBM / CatBoost GPU | 0.879226 / 0.879064 | — | GBDT học phần dư Ridge trên 96 đặc trưng meta |
| Level-2 Meta: XGBoost *(CPU trong lượt đóng băng)*\* | 0.878992 | — | Trọng số Super-Ensemble: **28.4%** |
| Level-2 Meta: **Residual Meta-MLP GPU** | **0.878120** | — | Trọng số Super-Ensemble: **71.6%** (vượt 3 họ GBDT) |
| **Level-3 Super-Ensemble (Chính thức)** | **0.877968** | **0.878560** | **Test MAE = `0.673494` · N = `704,197` · 16/16 tests PASS** |

*\*Ghi chú minh bạch kỹ thuật: Trong lượt chạy đóng băng trên VPS, `XGBoost 3.4.1` được build với CUDA 13.3 trong khi driver máy hỗ trợ CUDA 12.8 nên cả 15 lượt fit tự chuyển sang CPU. Khóa `XGBoost_GPU` trong file JSON gốc biểu thị cấu hình yêu cầu; điểm test `0.878560` dùng dự đoán XGBoost CPU hoàn toàn hợp lệ về mặt toán học.*

---

## 2. Biểu đồ Thực nghiệm Chính (trong `results/figures/`)

| File ảnh | Ý nghĩa để chèn vào báo cáo IEEE |
| :--- | :--- |
| [`results/figures/model_rmse_comparison.png`](./results/figures/model_rmse_comparison.png) | So sánh toàn bộ 38 mô hình cơ sở + 6 tầng Ensemble theo từng họ |
| [`results/figures/validation_rmse_per_epoch.png`](./results/figures/validation_rmse_per_epoch.png) | Đường cong hội tụ Validation RMSE theo epoch (so sánh overfit Deep Learning vs ổn định BPMF & C++ TimeSVD++) |
| [`results/figures/training_loss_per_epoch.png`](./results/figures/training_loss_per_epoch.png) | Đường cong Training RMSE theo epoch |
| [`results/figures/error_correlation_heatmap.png`](./results/figures/error_correlation_heatmap.png) | Ma trận tương quan sai số giữa các mô hình — cơ sở toán học của Multi-Family Ensemble |
| [`results/figures/ablation_study.png`](./results/figures/ablation_study.png) | Ablation Study loại bỏ từng họ mô hình khỏi Ridge (chứng minh vai trò của TimeSVD++, Vòng 4, RBM, ALS, BPMF) |
| [`results/figures/error_analysis_breakdown.png`](./results/figures/error_analysis_breakdown.png) | Phân tích sai số theo mức sao thực tế `1★..5★` trên `probe_test` (hiện tượng *regression to the mean*) |

![So sánh RMSE giữa các mô hình](./results/figures/model_rmse_comparison.png)

![Ablation Study](./results/figures/ablation_study.png)

---

## 3. Bản đồ Chi tiết Cấu trúc Repository

```text
AIT3003-Netflix-Prize-RMSE/
├── README.md                                # Tổng quan dự án & chỉ mục nhanh (file bạn đang đọc)
├── RESEARCH_REPORT.md                       # Báo cáo nghiên cứu tiếng Việt đầy đủ (RTX 3090 + lịch sử RTX 3050)
├── EXPERIMENT_LOG.md                        # Nhật ký đầy đủ tất cả các vòng thử nghiệm & bài học sửa lỗi
├── AI-HANDOFF.md                            # Lịch sử bàn giao kỹ thuật các vòng chạy trên VPS RTX 3090
├── requirements.txt                         # Danh sách thư viện Python
│
├── docs/
│   └── HUONG_DAN_LAM_BAO_CAO_IEEE.md        # ★ HƯỚNG DẪN CHI TIẾT CHO NHÓM VIẾT BÁO CÁO IEEE LATEX
│
├── slides/
│   ├── README.md                                # ★ Chỉ mục slide thuyết trình chính thức & bản tham khảo
│   ├── AIT3003_Nhom4_Slide_ThuyetTrinh.pdf      # ★ Slide thuyết trình CHÍNH THỨC (PDF xuất từ Canva)
│   └── Netflix_Prize_RTX3090_Presentation.html  # Bản slide HTML tham khảo offline (nhúng đủ 6 biểu đồ + Q&A + Notes)
│
├── report/
│   ├── README.md                                # Chỉ mục báo cáo nhóm
│   └── AIT3003_Nhom4_BaoCaoSeminar.pdf          # ★ Báo cáo Seminar CHÍNH THỨC của Nhóm 4 (35 trang PDF)
│
├── results/                                 # Toàn bộ số liệu thực nghiệm (đã giải nén từ gói ZIP VPS cuối)
│   ├── final_evaluation_3090.json           # ★ JSON kết quả chính thức RTX 3090 (38 models, 96 features, ablation, test)
│   ├── final_summary_table_3090.csv         # ★ Bảng CSV 38 models + 6 ensembles (RTX 3090)
│   ├── phase6_score.json                    # ★ Điểm chấm 1 lần duy nhất trên held-out probe_test (0.878560)
│   ├── phase6_opened.json                   # ★ Bằng chứng niêm phong Phase 6 + mã băm SHA-256 dự đoán
│   ├── stacking_round4.json                 # Chi tiết Nested CV 5×4 folds & trọng số từng fold
│   ├── diagnostic_val.json                  # Chẩn đoán OOF trước Vòng 4
│   ├── training_histories_3090.json         # Lịch sử train/val theo epoch (RTX 3090)
│   ├── histories/                           # 38 file JSON lịch sử chi tiết từng mô hình
│   ├── figures/                             # ★ 6 biểu đồ PNG độ phân giải cao dùng trực tiếp cho LaTeX
│   ├── experiments.csv & experiments.jsonl  # Log append-only toàn bộ các lần chạy
│   └── final_evaluation.json / final_summary_table.csv / optuna_timesvdpp.json  # Lịch sử Giai đoạn 1 (RTX 3050)
│
├── src/                                     # Toàn bộ mã nguồn Python + C++ OpenMP + CUDA
│   ├── preprocessing/                       # Tải dữ liệu gốc & tách Zero-Leakage CSR (~0.9 GB RAM)
│   ├── models/                              # 6 họ mô hình: Baseline/KNN, MF/TimeSVD++ (Numba & C++ OpenMP),
│   │                                        # GPU ALS/BPMF, CondSoftmax RBM, I-AutoRec/DeepRec/DeepFM, Attention, LightGCN
│   ├── ensemble/                            # Simplex NNLS, Ridge, GBDT Stacking & Level-3 Super-Ensemble (96 features)
│   ├── training/                            # Các runner theo giai đoạn + cổng khóa chống rò rỉ phase6_guard.py
│   ├── evaluation/                          # Tính RMSE/MAE, phân tích lỗi & vẽ 6 biểu đồ
│   └── utils/                               # Seed cố định & logging thực nghiệm
│
├── configs/experiment_config.yaml           # Cấu hình siêu tham số & seed=42
├── notebooks/01_eda_and_results_viewer.ipynb# Notebook xem nhanh bảng kết quả & EDA
├── tests/                                   # 4 bộ kiểm thử (16/16 PASS: leakage, Phase 6 guard, attention mask, C++ NaN fix)
└── logs/                                    # Log console thực tế trên VPS RTX 3090 & pytest_final.log
```

---

## 4. Dữ liệu Gốc & Cách Tái lập Thực nghiệm

> **Vì sao không có thư mục `data/` hay file `.npy` trong Git?**  
> Bộ dữ liệu gốc `nf_prize_dataset.tar.gz` nặng **697.6 MB** (vượt giới hạn tệp 100 MB của GitHub) và các mảng dự đoán/checkpoint trên 100.48 triệu đánh giá nặng nhiều GB. Toàn bộ script tải & tiền xử lý tự động đã có sẵn trong `src/preprocessing/`.

### Chạy kiểm thử xác minh (không cần tải dataset 700 MB):
```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
pytest tests -v                    # Kiểm chứng 16/16 unit tests PASS
```

### Tái lập huấn luyện đầy đủ (nếu tải dữ liệu gốc):
```bash
# 1. Tải & chuẩn bị dữ liệu gốc Netflix Prize (Official Probe 50/50 split, seed=42)
python -m src.preprocessing.download_dataset
python -m src.preprocessing.prepare_netflix

# 2. Chạy các vòng huấn luyện trên GPU RTX 3090 (hoặc bản rút gọn run_all cho laptop)
python -m src.training.run_3090_suite --stage all
python -m src.training.run_3090_round2_gpu
python -m src.training.run_3090_round3_gpu
python -m src.training.run_3090_round4_gpu
python -m src.training.run_round4_cpp
python -m src.training.run_history_attention
python -m src.training.run_3090_suite --stage ensemble
```
*(Lưu ý: Trong repo này file `results/phase6_opened.json` đã ghi dấu mở niêm phong chính thức của lượt chạy cuối; không chạy ghi đè lên kết quả đã khóa).*
