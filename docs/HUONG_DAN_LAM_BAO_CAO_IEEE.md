# Hướng dẫn Làm Báo cáo Chuẩn IEEE (LaTeX) — Học phần AIT3003

> **Dành cho nhóm:** Phí Minh Quang · Minh (`Quanhm25`) · Toàn (`dinht7261`)  
> **Hạn nộp UET Portal (`2627I_AIT3003_1`):** Trước **12:00 trưa ngày 22/12/2026**  
> **Yêu cầu nộp:** Slide, Báo cáo (IEEE LaTeX → PDF), Link GitHub, Demo (nếu có).

---

## 1. Nguồn dữ liệu CHÍNH THỨC để viết báo cáo (KHÔNG bịa số!)

Toàn bộ gói kết quả từ máy chủ VPS RTX 3090 (`netflix-rmse-research-rtx3090-final.zip`, 116 file) và bộ Slide 12 trang mới nhất đã được giải nén sẵn vào repository này. Khi viết báo cáo (hoặc đưa cho Claude/ChatGPT hỗ trợ viết LaTeX), **chỉ lấy số liệu từ 5 nguồn sau**:

| Ưu tiên | File trong repo | Dùng để lấy thông tin gì? |
| :---: | :--- | :--- |
| **1** | [`RESEARCH_REPORT.md`](../RESEARCH_REPORT.md) | **Nguồn văn bản chính:** dòng `1–100` là kết quả cuối **RTX 3090**; dòng `102–309` chứa **EDA chi tiết**, bảng tổng quan 10 phương pháp, phân tích lỗi theo lát cắt user/phim/năm, **13 tài liệu tham khảo học thuật** (Koren 2008/2009, Salakhutdinov 2007, Sedhain 2015, Rendle 2020...) và Q&A phản biện. |
| **2** | [`results/final_evaluation_3090.json`](../results/final_evaluation_3090.json) | **Số liệu chuẩn 100% (RTX 3090):** điểm Val của 38 mô hình, danh sách đủ **96 đặc trưng meta**, trọng số Level-3, bảng Ablation 7 dòng, bảng lỗi 1–5 sao trên `probe_test`, ghi chú minh bạch XGBoost CPU fallback. |
| **3** | [`results/final_summary_table_3090.csv`](../results/final_summary_table_3090.csv) | Bảng 44 dòng (38 base + 6 ensemble) gọn để xuất thẳng thành `\begin{table}` trong LaTeX. |
| **4** | [**Slide Canva chính thức**](https://www.canva.com/design/DAHZu9NZnPU/PGGpg4DsLh-mOGE5bbpE4w/edit) | **Slide thuyết trình chính thức đã dùng trên lớp** — bám theo bố cục/mạch trình bày chính thức này và xuất PDF từ Canva khi nộp UET Portal. |
| **5** | [`slides/Netflix_Prize_RTX3090_Presentation.html`](../slides/Netflix_Prize_RTX3090_Presentation.html) | **Bản slide HTML tham khảo** *(không phải bản chiếu chính thức)* — dùng để tham khảo thêm bảng đối chiếu mốc BellKor `0.8567`, Speaker Notes (phím `N`) và Q&A chi tiết. |
| **6** | [`results/figures/*.png`](../results/figures/) | **6 ảnh biểu đồ PNG gốc** chèn trực tiếp vào báo cáo LaTeX (`\includegraphics[width=\columnwidth]{../results/figures/...}`). |

---

## 2. 6 điểm CỰC KỲ QUAN TRỌNG để tránh nhầm lẫn số liệu

1. **Phân biệt rõ 2 giai đoạn thực nghiệm (đều có file trong `results/`):**
   - **Giai đoạn 1 — Laptop RTX 3050 4 GB VRAM** (`final_summary_table.csv` / `final_evaluation.json`): 14 mô hình cơ sở → Best single `TimeSVD++ K=128 = 0.89582` → LightGBM Stacking **`Test RMSE = 0.88431`** (`MAE = 0.68019`).
   - **Giai đoạn 2 — VPS RTX 3090 24 GB VRAM (KẾT QUẢ CHÍNH CUỐI CÙNG)** (`final_summary_table_3090.csv` / `final_evaluation_3090.json` / `phase6_score.json`): **38 mô hình cơ sở (6 họ)** → Best single `C++ OpenMP Full TimeSVD++ K=200 = 0.892283` → Super-Ensemble 3 tầng **`Test RMSE = 0.878560`** (`Test MAE = 0.673494`, `Val Nested OOF = 0.877968`).
   - 👉 Trong Abstract & Conclusion **phải nêu kết quả chính `0.878560`**, và nhắc `0.88431` như mốc Giai đoạn 1 để thấy rõ bước nhảy `-0.00575` RMSE khi mở rộng lên 6 họ mô hình!

2. **Số lượng đặc trưng Stacking chính xác là `96` đặc trưng** *(đếm đúng từ `results/final_evaluation_3090.json`)*:
   - `38` dự đoán cơ sở + `8` thống kê phân bố (`mean, std, min, max, range, q25, q75, iqr`) + `5` trung bình họ (`fam_timesvd, fam_rbm, fam_deep, fam_als, fam_nbr`) + `4` độ lệch so với TimeSVD++ + `28` đặc trưng từ 4 RBM (`p1..p5, var, entropy`) + `13` đặc trưng ngữ cảnh/thời gian từ `train`.

3. **Trọng số Super-Ensemble Level-3 (5-fold Nested CV):**
   - **`71.6%` Residual Meta-MLP GPU** (`Val OOF = 0.878120`) + **`28.4%` XGBoost** (`Val OOF = 0.878992`), còn Ridge/LightGBM/CatBoost nhận trọng số `0%` ở tầng trộn cuối (nhưng đã đóng góp trong so sánh & phân tích).

4. **Ghi chú trung thực về `XGBoost` (bắt buộc giữ đúng như báo cáo gốc):**
   - Trên VPS, `XGBoost 3.4.1` được build với CUDA 13.3 trong khi driver hỗ trợ CUDA 12.8 nên cả 15 lượt fit tự chuyển sang CPU. Điểm `0.878560` dùng dự đoán XGBoost CPU (toàn bộ 16/16 unit tests PASS, trong đó có test chống ghi nhầm nhãn GPU).

5. **Đối chiếu khoa học với mốc BellKor `0.8567` (điểm cộng rất lớn trước giảng viên):**
   - **Tuyệt đối không** nói vượt `0.8567` hay so 1:1 trực tiếp.
   - Giải thích rõ 3 yếu tố: (a) Nhãn tập `Quiz/Test 2009` (`qualifying.txt`) không bao giờ công bố; nhóm phải tách sạch `1.41M` dòng `probe.txt` cuối 2005 khỏi `train` → theo Koren (2009), `probe` khó hơn Quiz khoảng `0.008–0.015` RMSE; (b) Chưa nạp `2.81M` cặp không nhãn `qualifying.txt` làm implicit feedback; (c) Quy mô 38 mô hình / 1 RTX 3090 / <1 ngày so với >800 mô hình / 3 năm của BellKor. Trên cùng mặt bằng `probe`, khoảng cách thực chỉ còn `~0.010–0.014` và nhóm vượt xa Cinematch (`0.9525`) tới `-0.0739`.

6. **Kiểm chứng Zero-Leakage & Kỹ thuật phần mềm:**
   - Giao thức tách bằng khóa 64-bit `(movie << 32) | user` đảm bảo `train ∩ val = ∅`, `train ∩ test = ∅`, `val ∩ test = ∅`.
   - Cổng khóa `src/training/phase6_guard.py` ghi nhận file [`results/phase6_opened.json`](../results/phase6_opened.json) (chữ ký SHA-256 vector dự đoán trước khi mở nhãn `probe_test`).
   - Kết quả kiểm thử: **16/16 unit tests PASS** ([`logs/pytest_final.log`](../logs/pytest_final.log)), bao gồm test hồi quy sửa sự cố `NaN` ở epoch 4 của bản C++ OpenMP đầu tiên.

---

## 3. Khung sườn Báo cáo Chuẩn IEEE (`\documentclass[conference]{IEEEtran}`)

Nên viết khoảng **6–8 trang** 2 cột (`IEEEtran`, dùng tiếng Việt với XeLaTeX/Overleaf hoặc tiếng Anh học thuật tùy nhóm thống nhất):

1. **Abstract & Keywords:** Tóm tắt bài toán Netflix Prize (100.48M ratings, 98.82% sparsity), giao thức Zero-Leakage Official Probe, 38 mô hình đa họ trên RTX 3090, Super-Ensemble 3 tầng đạt **Test RMSE `0.878560` / MAE `0.673494`**, và phát hiện phản trực giác về vai trò của Deep Learning ở tầng Base vs tầng Stacking.
2. **I. Giới thiệu (Introduction):** Bối cảnh bài toán gợi ý tường minh, ý nghĩa mốc lịch sử Cinematch (`0.9525`) & BellKor (`0.8567`), giới hạn dữ liệu hậu-2009, và 4 đóng góp chính của nhóm.
3. **II. Tổng quan Nghiên cứu (Related Work):** Tóm tắt ngắn gọn 6 trường phái dựa trên bảng Mục 2 của `RESEARCH_REPORT.md` (Neighborhood, Matrix Factorization/TimeSVD++, ALS-WR/BPMF, Conditional Softmax RBM, Neural/Graph RecSys, Multi-level Stacking).
4. **III. Phân tích Dữ liệu & Giao thức Chống Rò rỉ (Dataset & Zero-Leakage Protocol):**
   - Thống kê `100,480,507` ratings (`480,189 × 17,770`), phân phối 1–5 sao, hiện tượng **Temporal Shift** (`train` TB `3.6033` → `probe` TB `3.6750`).
   - Thiết kế tách `train` (`99,072,112`) / `probe_val` (`704,198`) / `probe_test` (`704,197`, niêm phong SHA-256) và tối ưu bộ nhớ CSR ~0.9 GB RAM.
5. **IV. Phương pháp Đề xuất & Kiến trúc Hệ thống (Methodology):**
   - Tóm lược công thức cốt lõi của các họ trụ cột: **C++ OpenMP Full TimeSVD++**, **GPU BPMF Gibbs Sampling (BMA 60 mẫu)**, **Salakhutdinov CondSoftmax RBM (per-movie norm)**, **Sparse I-AutoRec / DeepTemporalFM / 4-Head HistoryAttention**, và **Super-Ensemble 3 tầng (96 đặc trưng + Nested CV 5×4 + Residual Meta-MLP GPU)**.
   - Nêu ngắn gọn bài học sửa lỗi kỹ thuật (sửa chuẩn hóa RBM từ batch sang per-movie giảm `-0.0127`; sửa `NaN` epoch 4 ở C++ OpenMP bằng cập nhật `Y` hiện hành có khóa theo phim).
6. **V. Kết quả Thực nghiệm & Phân tích (Experiments & Analysis):**
   - **Bảng I:** Kết quả các mô hình tiêu biểu qua 6 họ & tiến trình từ Giai đoạn 1 (RTX 3050: `0.88431`) → Giai đoạn 2 (RTX 3090: `0.878560`) *(nguồn: `final_summary_table_3090.csv`)*.
   - **Hình 1 & Hình 2:** `model_rmse_comparison.png` và `validation_rmse_per_epoch.png` (có thể thêm `training_loss_per_epoch.png`).
   - **Hình 3 & Bảng II (Ablation Study):** `error_correlation_heatmap.png` + `ablation_study.png` + bảng 7 dòng Ridge Ablation (chứng minh giá trị của RBM `+0.00050` dù RMSE đơn `0.9279`).
   - **Hình 4 & Bảng III (Error Analysis):** `error_analysis_breakdown.png` + bảng lỗi theo 1–5 sao (`1★: 1.9368` vs `4★: 0.5492`) + lát cắt user cold-start (`1.0289`) vs power user (`0.7698`).
7. **VI. Thảo luận: Đối chiếu Mốc BellKor 2009 & Bài học Khoa học (Discussion):**
   - Bảng đối chiếu công bằng BellKor 2009 (`0.8567` Quiz) vs Nghiên cứu này (`0.87856` Probe).
   - Vì sao Deep Learning đơn lẻ thua `TimeSVD++`/`BPMF` nhưng `Residual Meta-MLP` lại thắng GBDT ở tầng Stacking (`71.6%` trọng số).
   - Cảnh báo bẫy số liệu ảo từ Random Split 80/20 và ghi chú minh bạch XGBoost CPU fallback.
8. **VII. Kết luận & Hướng Phát triển (Conclusion & Future Work):** Tóm tắt kết quả và 3 hướng cải tiến thực chất (`qualifying.txt` unlabeled implicit, Residual Cascade Boosting, Binned Blending).
9. **References:** Dùng đúng 13 tài liệu tham khảo IEEE đã kiểm chứng ở Mục 8 của `RESEARCH_REPORT.md` (bổ sung Salakhutdinov & Mnih ICML 2008 cho BPMF).

---

## 4. Prompt mẫu dùng ngay cho Claude / AI viết LaTeX IEEE

Nếu bạn đưa repo hoặc các file này vào Claude để sinh bản nháp LaTeX, có thể copy nguyên đoạn sau:

```text
Hãy viết báo cáo khoa học hoàn chỉnh theo định dạng chuẩn IEEE 2 cột (\documentclass[conference]{IEEEtran}, hỗ trợ tiếng Việt UTF-8 trên Overleaf bằng XeLaTeX/fontspec hoặc pdflatex+babel/vietnamese) cho học phần Khai phá và Phân tích Dữ liệu (AIT3003 — UET-VNU).

NGUỒN SỰ THẬT DUY NHẤT (tuyệt đối không bịa thêm số liệu):
1. File RESEARCH_REPORT.md (ưu tiên phần RTX 3090 dòng 1–100 làm kết quả chính, lấy EDA / tổng quan học thuật / tài liệu tham khảo từ phần dưới).
2. File results/final_evaluation_3090.json và results/final_summary_table_3090.csv.
3. Slide Canva chính thức đã thuyết trình trên lớp (https://www.canva.com/design/DAHZu9NZnPU/PGGpg4DsLh-mOGE5bbpE4w/edit) và bản tham khảo chi tiết slides/Netflix_Prize_RTX3090_Presentation.html (để giữ đúng mạch lập luận và phần đối chiếu mốc BellKor 0.8567).

RÀNG BUỘC BẮT BUỘC:
- Kết quả chính thức là VPS RTX 3090: Held-Out probe_test RMSE = 0.878560, MAE = 0.673494 (Val Nested OOF = 0.877968), 38 mô hình cơ sở thuộc 6 họ, Super-Ensemble 3 tầng (96 đặc trưng meta, 71.6% Residual Meta-MLP GPU + 28.4% XGBoost CPU fallback). Nêu mốc Laptop RTX 3050 (0.88431) như Giai đoạn 1 để so sánh nâng cấp.
- Giữ ghi chú trung thực về XGBoost tự chuyển sang CPU do lệch CUDA 13.3 vs driver 12.8 và kiểm chứng 16/16 unit tests PASS + cổng niêm phong SHA-256 Phase 6.
- Chèn đủ 6 hình từ thư mục results/figures/ với caption học thuật ngắn gọn (model_rmse_comparison.png, validation_rmse_per_epoch.png, training_loss_per_epoch.png, error_correlation_heatmap.png, ablation_study.png, error_analysis_breakdown.png).
- Trình bày các bảng chuẩn booktabs (\toprule, \midrule, \bottomrule) không tràn cột, công thức toán chuẩn IEEE, và đủ 13–14 tài liệu tham khảo kiểu \bibitem IEEEtran.
```

---

## 5. Checklist trước khi nộp lên UET Portal (trước 12:00 ngày 22/12/2026)

- [ ] Biên dịch file `.tex` thành `.pdf`, kiểm tra không tràn lề cột IEEE và hình ảnh hiển thị sắc nét.
- [ ] Push file `.tex` và `.pdf` vào thư mục [`report/`](../report/) trên repo này.
- [ ] Xuất bản PDF cho **Slide thuyết trình chính thức từ Canva** (https://www.canva.com/design/DAHZu9NZnPU/PGGpg4DsLh-mOGE5bbpE4w/edit) để nộp UET Portal và lưu kèm vào thư mục [`slides/`](../slides/) nếu cần. *(Lưu ý: `Netflix_Prize_RTX3090_Presentation.html` chỉ là bản tham khảo).*
- [ ] Kiểm tra quyền truy cập GitHub: nếu cần giảng viên mở link trực tiếp từ UET Portal mà không phải add tài khoản thầy, chuyển repo từ **Private → Public** trước khi nộp!
