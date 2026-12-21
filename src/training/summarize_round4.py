"""Render final documents and figures exclusively from frozen scores and validation artifacts."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold
from src.evaluation.generate_plots import plot_model_comparison, plot_learning_curves

R=Path("results")
F=R/"figures"


def read(name):
    return json.loads((R/name).read_text())


def chart(name,fn,size):
    fig,ax=plt.subplots(figsize=size,layout="constrained")
    fn(ax)
    fig.savefig(F/name,dpi=180)
    plt.close(fig)


def main():
    meta=read("stacking_round4.json")
    test=read("phase6_score.json")
    diag=read("diagnostic_val.json")
    keys=meta["base_models"]
    y=np.load("data/processed/val_ratings.npy").astype("float64")
    x=np.column_stack([np.load(R/"predictions"/f"{k}_val.npy") for k in keys]).astype("float64")
    def rmse(p):
        return float(np.mean((y-np.clip(p,1,5))**2)**.5)
    singles={k:rmse(x[:,i]) for i,k in enumerate(keys)}
    scores=singles|meta["validation"]
    display=lambda k: "XGBoost (CPU trong lượt đóng băng)" if k=="XGBoost_GPU" else k
    table=pd.DataFrame([dict(model=display(k),val_rmse=v,test_rmse=test["rmse"] if k=="Super" else np.nan) for k,v in scores.items()])
    table.to_csv(R/"final_summary_table_3090.csv",index=False)
    hist={f.stem:json.loads(f.read_text()) for f in (R/"histories").glob("*.json")}
    (R/"training_histories_3090.json").write_text(json.dumps(hist,indent=2))
    # Representative curves, with the complete histories alongside the charts.
    curves={k:v for k,v in sorted(hist.items()) if any(s in k for s in
            ("K200","K400","K128","H200","H512","H192"))}
    plot_learning_curves(curves,F)
    plot_model_comparison(table,F)
    def corr(ax):
        c=np.corrcoef(np.clip(x,1,5)-y[:,None],rowvar=False)
        labels=[k.split("_")[0] for k in keys]
        im=ax.imshow(c,vmin=min(.7,float(c.min())),vmax=1,cmap="viridis")
        ax.set_xticks(range(len(keys)),labels,rotation=90,fontsize=7)
        ax.set_yticks(range(len(keys)),labels,fontsize=7)
        ax.set_title("Tương quan sai số của các mô hình trên probe_val")
        ax.figure.colorbar(im,ax=ax,shrink=.75)
    chart("error_correlation_heatmap.png",corr,(10,9))
    drop_groups={"Đầy đủ":(),"Bỏ Vòng 4":("E27c_","E27d_","E32","E33"),"Bỏ Attention":("E33",),"Bỏ BPMF":("E27",),
                 "Bỏ TimeSVD++":("E22a","E22b","E22c","E32"),"Bỏ RBM":("E23",),"Bỏ ALS":("E25b","E25c","E25d","E25e","E25f","E25g","E25h")}
    ab={}
    for label,prefix in drop_groups.items():
        keep=[i for i,k in enumerate(keys) if not k.startswith(prefix)]
        subset=x[:,keep]
        p=np.empty_like(y)
        for fit,va in KFold(5,shuffle=True,random_state=42).split(y):
            p[va]=Ridge(alpha=50).fit(subset[fit],y[fit]).predict(subset[va])
        ab[label]=rmse(p)
    def plot_ab(ax):
        labels=list(ab)[1:]
        ax.barh(labels,[1000*(ab[k]-ab["Đầy đủ"]) for k in labels],color="#287b80")
        ax.axvline(0,color="black",linewidth=.8)
        ax.set_xlabel("Chênh lệch RMSE × 1.000 so với đủ mô hình")
        ax.set_title("Loại từng họ mô hình, fit lại Ridge trên cùng 5 fold")
    chart("ablation_study.png",plot_ab,(8,4))
    def plot_err(ax):
        rows=test["by_rating"]
        bars=ax.bar(list(rows),[v["rmse"] for v in rows.values()],color="#5279ae")
        ax.bar_label(bars,fmt="%.3f")
        ax.set(xlabel="Điểm thật",ylabel="RMSE",title="Sai số Super-Ensemble theo số sao trên probe_test")
        ax.margins(y=.12)
    chart("error_analysis_breakdown.png",plot_err,(7,4))
    payload=dict(validation=scores,phase6=test,ridge_ablation=ab,level3=meta)
    (R/"final_evaluation_3090.json").write_text(json.dumps(payload,indent=2))
    backend_note = ("Trong lượt đóng băng, XGBoost 3.4.1 được build với CUDA 13.3. Driver hỗ trợ CUDA 12.8. "
                    "Cả 15 lượt fit XGBoost báo tự chuyển sang CPU. Khóa XGBoost_GPU trong artifact gốc biểu thị "
                    "cấu hình yêu cầu. Điểm test 0,878560 dùng dự đoán XGBoost CPU.")
    if (R/"xgboost_gpu_validation.json").exists():
        gpu=read("xgboost_gpu_validation.json")
        backend_note+=f" Thử nghiệm bổ sung XGBoost {gpu['version']} đạt {gpu['rmse']:.6f} OOF trên probe_val, xác nhận CUDA trong cả năm fold. Thử nghiệm này độc lập với kết quả test đã đóng băng."
    payload["backend_note"]=backend_note
    (R/"final_evaluation_3090.json").write_text(json.dumps(payload,indent=2))
    model_table="\n".join(f"| {display(k)} | {v:.6f} |" for k,v in scores.items())
    ab_table="\n".join(f"| {k} | {v:.6f} | {v-ab['Đầy đủ']:+.6f} |" for k,v in ab.items())
    er_table="\n".join(f"| {k} | {v['n']:,} | {v['rmse']:.6f} | {v['mean_error']:+.4f} |" for k,v in test["by_rating"].items())
    weights=", ".join(f"{display(k)} {v:.1%}" for k,v in meta["weights"].items())
    best=min(singles,key=singles.get)
    common=f"Super-Ensemble đạt **RMSE {test['rmse']:.6f}**, MAE {test['mae']:.6f} trên {test['n']:,} dòng probe_test. RMSE nested OOF trên probe_val là **{scores['Super']:.6f}**."
    common+=" "+backend_note
    text=f"""# Nghiên cứu Netflix Prize trên RTX 3090

{common} Mục tiêu nghiên cứu là cố gắng đạt RMSE dưới **0,856** trên giao thức đã công bố. Chênh lệch RMSE thực đo trừ 0,856 là **{test["rmse"]-0.856:+.6f}**. Mô hình đơn tốt nhất trên validation là {best} ({singles[best]:.6f}). Bảng kết quả gồm {len(keys)} mô hình cơ sở và sáu kết quả ensemble.

## Dữ liệu và thiết kế thực nghiệm

Bộ gốc có 100.480.507 đánh giá. Tách toàn bộ cặp trong official probe khỏi train, còn 99.072.112 dòng. Chia official probe với seed 42 thành 704.198 dòng validation và 704.197 dòng test. Validation dùng cho chọn checkpoint, so sánh mô hình và học ensemble. Từ Vòng 4, các trainer chỉ lấy ID và ngày của truy vấn test để sinh dự đoán. Cổng Phase 6 ghi dấu mở độc quyền và SHA-256 vector dự đoán trước khi đọc nhãn.

Laptop RTX 3050 từng đạt 0,88431 trên cùng probe_test theo bàn giao. Các runner Vòng 1–3 từng gọi loader nạp cả nhãn test khi chuẩn bị truy vấn. Việc chấm duy nhất một lần ở đây áp dụng cho Super-Ensemble của lượt tiếp quản RTX 3090. Mốc 0,8567 của cuộc thi dùng dữ liệu chấm khác nên chỉ mang ý nghĩa lịch sử.

## Mô hình và kết quả

Trước Vòng 4, Ridge và LightGBM chẩn đoán trên {len(diag['single'])} mô hình đạt {diag['ridge']:.6f} và {diag['lightgbm']:.6f} OOF. BPMF Vòng 4 fit temporal bias 50 bins trong 25 epoch, lấy phần dư rồi chạy 15 bước burn-in và lấy trung bình 60 mẫu. K=200 dùng alpha=2,0, K=300 dùng alpha=2,5. Bộ lấy mẫu kế thừa xấp xỉ chuẩn cho phần đường chéo Bartlett khi số bậc tự do lớn.

TimeSVD++ C++ dùng bias người dùng và phim, bin thời gian, tần suất theo ngày, hệ số tỉ lệ người dùng/ngày, độ trôi tuyến tính theo dev(t), vector người dùng theo ngày và lịch sử implicit train. K=200/400 lần lượt dùng regularization 0,035/0,045, 50 epoch, hệ số suy giảm learning rate 0,95 và hai epoch đầu khởi động bias. Checkpoint chọn trên validation. Khóa theo phim đồng bộ hóa cập nhật chia sẻ. Lịch OpenMP động có thể làm lần huấn luyện mới lệch nhẹ. Thử nghiệm này dùng implicit từ train. E33 dùng Attention bốn đầu để ước lượng phần dư của baseline từ lịch sử train. Khi huấn luyện, mỗi truy vấn lấy 24 mẫu và che toàn bộ mục trùng phim đích. Khi đánh giá, mô hình lấy trung bình bốn lượt, mỗi lượt 48 mẫu. Ablation qualifying chưa chạy.

| Mô hình | RMSE probe_val |
|---|---:|
{model_table}

Các dòng cơ sở là điểm trên tập chọn mô hình. Các dòng Level 2 là OOF có điều kiện trên bộ dự đoán cơ sở đã cố định. Với Level 3, mỗi fold ngoài giữ riêng toàn bộ nhãn của fold đó. Các fold trong tạo dự đoán để học trọng số trên phần train của fold ngoài. Sau đó trọng số cuối được fit trên toàn bộ dự đoán Level-2 OOF. Trọng số cuối gồm {weights}. Các meta-learner dùng siêu tham số cố định, cây học phần dư của Ridge. Dữ liệu ngữ cảnh lấy từ train, kèm phân phối RBM năm lớp.

## Ablation và phân tích sai số

Mỗi dòng loại đúng nhóm cột tương ứng rồi fit lại Ridge với alpha=50 và cùng cách chia 5 fold. Chênh lệch dương nghĩa là bỏ nhóm đó làm tăng lỗi.

| Cấu hình | OOF RMSE | Chênh lệch |
|---|---:|---:|
{ab_table}

| Sao thật | Số dòng test | RMSE | Sai lệch trung bình (thật − dự đoán) |
|---:|---:|---:|---:|
{er_table}

E24a/b có dấu hiệu overfit sớm, E24c/d cải thiện sau điều chỉnh regularization và kích thước ẩn. E23a/b kém E23c/d trên validation. E26a/b cho thấy tăng chiều embedding và thêm regularization chưa bảo đảm giảm lỗi. Các cấu hình này thay nhiều tham số đồng thời, nên chưa tách được tác động nhân quả của từng tham số. Lượt C++ đầu đóng băng Y suốt epoch xuất hiện NaN ở epoch 4. Test hồi quy với nhiều lịch sử trùng nhau phát hiện sự mất ổn định. Lượt chính lấy Y hiện hành dưới khóa từng phim.

## Câu hỏi phản biện

**Có thể so trực tiếp với nhà vô địch năm 2009 không?** Hai split có tập người chấm và phim khác nhau. Kết luận định lượng trong nghiên cứu dựa trên cùng official probe và seed 42.

**OOF có loại bỏ toàn bộ thiên lệch chọn mô hình không?** Các meta-learner cross-fit, nhưng checkpoint cơ sở từng được chọn trên probe_val. Đây là giới hạn của ước lượng validation. Holdout cũng từng được dùng trong dự án laptop.

**Vì sao một mô hình đơn kém hơn vẫn được giữ?** Sai số có thể bổ sung cho họ mô hình khác. Kiểm tra bằng bảng ablation theo họ và ma trận tương quan trong results/figures.

**Có thể tái lập đến đâu?** Mã, cấu hình fold, lịch sử, bảng số và dấu mở Phase 6 được đóng gói. Cần dữ liệu gốc để huấn luyện lại. Lịch thực thi OpenMP và phép tính GPU có thể tạo sai khác nhỏ.

"""
    def section(path,body):
        p=Path(path)
        original=p.read_text()
        marker="<!-- end-rtx3090 -->"
        if marker in original:
            original=original.split(marker,1)[1].lstrip()
        if original.startswith("## Hồ sơ lịch sử"):
            original=original.split("\n",2)[2].lstrip()
        title = "Hồ sơ lịch sử bàn giao trước Phase 6" if path=="AI-HANDOFF.md" else "Hồ sơ lịch sử của lượt laptop RTX 3050"
        p.write_text(body.rstrip()+"\n\n"+marker+"\n\n## "+title+"\n\n"+original)
    section("RESEARCH_REPORT.md",text)
    section("README.md",f"""# Netflix Prize RMSE Research · RTX 3090

{common}

Xem RESEARCH_REPORT.md để đọc phương pháp, ablation, phân tích lỗi và phản biện. EXPERIMENT_LOG.md cùng results/experiments.jsonl ghi các cấu hình đã chạy. Kết quả RTX 3090 nằm ở results/final_evaluation_3090.json và results/final_summary_table_3090.csv.

Trên bản thực nghiệm mới, chuẩn bị dữ liệu theo src/preprocessing/prepare_netflix.py và hoàn thành các trainer Vòng 1–3. Chạy từ thư mục gốc:

```bash
python -m src.training.diagnose_val
python -m src.training.run_3090_round4_gpu
python -m src.training.run_round4_cpp
python -m src.training.run_history_attention
python -m pytest tests -v
python -m src.training.run_3090_suite --stage ensemble
python -m src.training.summarize_round4
```

Lệnh ensemble mở Phase 6 sau khi đóng băng dự đoán. Gói kết quả đã có dấu mở nên chỉ dùng kết quả đã ghi khi tạo lại báo cáo. Dữ liệu, checkpoint và các mảng dự đoán lớn được loại khỏi ZIP.""")
    section("EXPERIMENT_LOG.md",f"""# Nhật ký RTX 3090

1. CPU hoàn thành E06 và E09. Kiểm kê {len(diag['single'])} mô hình trước Vòng 4. Chẩn đoán Ridge {diag['ridge']:.6f}, LightGBM {diag['lightgbm']:.6f} trên probe_val.
2. BPMF K=200/300 chạy trên GPU và TimeSVD++ K=200/400 chạy bằng OpenMP. Lượt C++ đầu phân kỳ ở epoch 4. Log sự cố nằm ở logs/E32a_diverged.log. Lượt đã sửa cập nhật implicit theo từng người dùng.
3. Fit năm meta-learner và Super-Ensemble lồng fold. {common}
4. Chi tiết epoch nằm ở results/histories và thời lượng huấn luyện ở results/experiments.csv. Bảng dưới dùng RMSE validation cho mô hình cơ sở và OOF cho ensemble.

| Mô hình | RMSE probe_val |
|---|---:|
{model_table}""")
    section("AI-HANDOFF.md",f"""# Bàn giao kết quả RTX 3090

{common} Chi tiết trong RESEARCH_REPORT.md và results/final_evaluation_3090.json. Dấu mở Phase 6 ở results/phase6_opened.json. Hãy kiểm tra gói ZIP đã về máy trước khi Destroy instance 65758925.""".strip())


if __name__=="__main__":
    main()
