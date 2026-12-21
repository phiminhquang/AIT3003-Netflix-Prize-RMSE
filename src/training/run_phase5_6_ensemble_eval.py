"""Phase 5 (Ensemble & Stacking) + Phase 6 (Independent Probe-Test Final Evaluation,
Ablation Study, Error Analysis, and Publication Figures)."""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from src.ensemble.blending import (
    compute_error_correlation,
    fit_gbdt_stacker,
    fit_ridge_blend,
    fit_simplex_nnls_blend,
)
from src.evaluation.generate_plots import (
    plot_ablation_study,
    plot_error_analysis,
    plot_error_correlation_heatmap,
    plot_learning_curves,
    plot_model_comparison,
)
from src.evaluation.metrics import clip_predictions, error_breakdown_by_bins, mae, rmse
from src.preprocessing.dataset_loader import load_metadata, load_split
from src.utils.tracking import PROJECT_ROOT, get_logger, record_experiment, set_global_seed


def compute_train_stats(tr, n_users: int, n_movies: int) -> dict[str, np.ndarray]:
    """Compute strictly train-only user/movie/temporal statistics for stacking & error slicing."""
    u_cnt = np.bincount(tr.users, minlength=n_users).astype(np.float64)
    m_cnt = np.bincount(tr.movies, minlength=n_movies).astype(np.float64)

    r_f = tr.ratings.astype(np.float64)
    g_mean = float(np.mean(r_f))
    u_sum = np.bincount(tr.users, weights=r_f, minlength=n_users)
    u_sq = np.bincount(tr.users, weights=r_f * r_f, minlength=n_users)
    u_mean = np.where(u_cnt > 0, u_sum / np.maximum(u_cnt, 1.0), g_mean)
    u_var = np.where(u_cnt > 1, np.maximum(u_sq / np.maximum(u_cnt, 1.0) - u_mean * u_mean, 0.0), 1.0)
    u_std = np.sqrt(u_var)

    m_sum = np.bincount(tr.movies, weights=r_f, minlength=n_movies)
    m_sq = np.bincount(tr.movies, weights=r_f * r_f, minlength=n_movies)
    m_mean = np.where(m_cnt > 0, m_sum / np.maximum(m_cnt, 1.0), g_mean)
    m_var = np.where(m_cnt > 1, np.maximum(m_sq / np.maximum(m_cnt, 1.0) - m_mean * m_mean, 0.0), 1.0)
    m_std = np.sqrt(m_var)

    g_day = float(np.mean(tr.days, dtype=np.float64))
    u_day_sum = np.bincount(tr.users, weights=tr.days.astype(np.float64), minlength=n_users)
    u_mean_day = np.where(u_cnt > 0, u_day_sum / np.maximum(u_cnt, 1.0), g_day)

    yr_path = PROJECT_ROOT / "data/processed/movie_release_years.npy"
    movie_years = np.load(yr_path) if yr_path.exists() else np.full(n_movies, -1, dtype=np.int16)

    return {
        "u_cnt": u_cnt,
        "m_cnt": m_cnt,
        "u_mean": u_mean,
        "u_std": u_std,
        "m_mean": m_mean,
        "m_std": m_std,
        "u_mean_day": u_mean_day,
        "movie_release_years": movie_years,
    }


def run_phase5_and_6() -> None:
    set_global_seed(42)
    logger = get_logger("phase5_6_final", PROJECT_ROOT / "logs/phase5_6_final.log")
    meta = load_metadata()
    n_users, n_movies = meta["n_users"], meta["n_movies"]
    split_tag = meta["split_protocol"]
    pred_dir = PROJECT_ROOT / "results/predictions"
    fig_dir = PROJECT_ROOT / "results/figures"

    tr = load_split("train")
    va = load_split("val")
    te = load_split("test")
    train_stats = compute_train_stats(tr, n_users, n_movies)
    del tr

    # Discover all saved model predictions
    model_order = [
        ("E01_GlobalMean", "Global Mean"),
        ("E02_MovieMean", "Movie Mean (Reg)"),
        ("E03_UserMean", "User Mean (Reg)"),
        ("E04_BaselineBias", "Baseline Bias (ALS)"),
        ("E05_ItemKNN_Residual", "Item-KNN (Residual)"),
        ("E06_BiasedMF_K64", "Biased MF (K=64)"),
        ("E07_BiasedMF_K128", "Biased MF (K=128)"),
        ("E08_ALS_WR_K32", "ALS-WR (K=32)"),
        ("E09_SVDpp_K64", "SVD++ (K=64)"),
        ("E10_TimeSVDpp_K64", "TimeSVD++ (K=64)"),
        ("E11a_TimeSVDpp_K128_s42", "TimeSVD++ Tuned (K=128, s42)"),
        ("E11b_TimeSVDpp_K128_s123", "TimeSVD++ Tuned (K=128, b45, s123)"),
        ("E11c_TimeSVDpp_K200_Reg038", "TimeSVD++ OverReg (K=200, Reg=0.038)"),
        ("E11d_TimeSVDpp_K200_Reg018", "TimeSVD++ SweetSpot (K=200, Reg=0.018)"),
        ("E12_SparseIAutoRec_H96", "Sparse I-AutoRec (H=96, GPU)"),
        ("E12b_SparseIAutoRec_H96_HighReg", "Sparse I-AutoRec HighReg (H=96, GPU)"),
        ("E13_DeepUserDAE", "Deep User DAE (384-256, GPU)"),
        ("E14_TemporalNeuMF", "Temporal NeuMF (GPU)"),
        ("E15_ExplicitLightGCN", "Explicit LightGCN (K=48, L=2)"),
    ]

    val_preds: dict[str, np.ndarray] = {}
    test_preds: dict[str, np.ndarray] = {}
    display_map: dict[str, str] = {}

    for key, label in model_order:
        vp_path = pred_dir / f"{key}_val.npy"
        tp_path = pred_dir / f"{key}_test.npy"
        if vp_path.exists() and tp_path.exists():
            val_preds[key] = np.load(vp_path)
            test_preds[key] = np.load(tp_path)
            display_map[key] = label
        else:
            logger.warning("Missing predictions for %s; skipping.", key)

    # Ensemble candidates: strong diverse models (excluding trivial global/mean baselines)
    ensemble_keys = [
        k for k in [
            "E05_ItemKNN_Residual",
            "E07_BiasedMF_K128",
            "E08_ALS_WR_K32",
            "E09_SVDpp_K64",
            "E10_TimeSVDpp_K64",
            "E11a_TimeSVDpp_K128_s42",
            "E11b_TimeSVDpp_K128_s123",
            "E11c_TimeSVDpp_K200_Reg038",
            "E11d_TimeSVDpp_K200_Reg018",
            "E12_SparseIAutoRec_H96",
            "E12b_SparseIAutoRec_H96_HighReg",
            "E13_DeepUserDAE",
            "E14_TemporalNeuMF",
            "E15_ExplicitLightGCN",
        ]
        if k in val_preds
    ]
    ens_val_dict = {display_map[k]: val_preds[k] for k in ensemble_keys}
    ens_test_dict = {display_map[k]: test_preds[k] for k in ensemble_keys}

    # Phase 5.1: Residual Error Correlation Analysis on probe_val
    corr_names, corr_mat = compute_error_correlation(va.ratings, ens_val_dict)
    plot_error_correlation_heatmap(corr_names, corr_mat, fig_dir)

    # Phase 5.2: Convex Simplex NNLS Blend (fit strictly on probe_val)
    logger.info("=== Phase 5: Fitting Simplex NNLS Blend ===")
    t0 = time.perf_counter()
    nnls_res = fit_simplex_nnls_blend(ens_val_dict, va.ratings, ens_test_dict, n_splits=5, seed=42)
    dt_nnls = time.perf_counter() - t0
    logger.info("Simplex NNLS OOF Val RMSE=%.5f | weights=%s", nnls_res["val_oof_rmse"], nnls_res["weights"])

    # Phase 5.3: Ridge Linear Blend (fit strictly on probe_val)
    logger.info("=== Phase 5: Fitting Ridge Linear Blend ===")
    t0 = time.perf_counter()
    ridge_res = fit_ridge_blend(ens_val_dict, va.ratings, ens_test_dict, alpha=100.0, n_splits=5, seed=42)
    dt_ridge = time.perf_counter() - t0
    logger.info("Ridge Blend OOF Val RMSE=%.5f | weights=%s", ridge_res["val_oof_rmse"], ridge_res["weights"])

    # Phase 5.4: Context-Aware LightGBM Stacking (5-fold CV strictly on probe_val)
    logger.info("=== Phase 5: Fitting Context-Aware LightGBM Stacker ===")
    t0 = time.perf_counter()
    lgb_res = fit_gbdt_stacker(
        ens_val_dict, va.users, va.movies, va.days, va.ratings,
        ens_test_dict, te.users, te.movies, te.days, train_stats,
        n_splits=5, seed=42,
    )
    dt_lgb = time.perf_counter() - t0
    logger.info("LightGBM Stacking OOF Val RMSE=%.5f | top features=%s", lgb_res["val_oof_rmse"], lgb_res["feature_importance_gain"][:6])

    # Phase 5.5: Hybrid Meta-Blend (Ridge + LightGBM Stacker, weight optimized on Val OOF)
    best_w = 0.5
    best_hyb_rmse = float("inf")
    for w in np.linspace(0.0, 1.0, 101):
        p = w * lgb_res["val_oof_preds"] + (1.0 - w) * ridge_res["val_oof_preds"]
        r = rmse(va.ratings, p)
        if r < best_hyb_rmse:
            best_hyb_rmse = r
            best_w = float(w)
    hyb_val = clip_predictions(best_w * lgb_res["val_oof_preds"] + (1.0 - best_w) * ridge_res["val_oof_preds"]).astype(np.float32)
    hyb_test = clip_predictions(best_w * lgb_res["test_preds"] + (1.0 - best_w) * ridge_res["test_preds"]).astype(np.float32)
    logger.info("Hybrid Final Ensemble (w_lgb=%.2f) OOF Val RMSE=%.5f", best_w, best_hyb_rmse)

    # =========================================================================
    # PHASE 6: FINAL ONE-TIME EVALUATION ON STRICTLY HELD-OUT PROBE_TEST
    # =========================================================================
    logger.info("=== Phase 6: Unsealing held-out Probe-Test (N=%d) for Final Evaluation ===", len(te.ratings))
    summary_rows: list[dict] = []

    for key, label in model_order:
        if key not in val_preds:
            continue
        vr = rmse(va.ratings, val_preds[key])
        vm = mae(va.ratings, val_preds[key])
        tr_r = rmse(te.ratings, test_preds[key])
        tr_m = mae(te.ratings, test_preds[key])
        summary_rows.append({
            "id": key.split("_")[0],
            "model": label,
            "val_rmse": round(vr, 6),
            "val_mae": round(vm, 6),
            "test_rmse": round(tr_r, 6),
            "test_mae": round(tr_m, 6),
        })

    for eid, label, vp, tp, dt_sec, params in [
        ("E16", "Ensemble: Simplex NNLS", nnls_res["val_oof_preds"], nnls_res["test_preds"], dt_nnls, {"n_models": len(ensemble_keys)}),
        ("E17", "Ensemble: Ridge Linear Blend", ridge_res["val_oof_preds"], ridge_res["test_preds"], dt_ridge, {"alpha": 100.0, "n_models": len(ensemble_keys)}),
        ("E18", "Ensemble: LightGBM Context Stacking", lgb_res["val_oof_preds"], lgb_res["test_preds"], dt_lgb, {"n_models": len(ensemble_keys), "n_features": len(lgb_res["feature_names"])}),
        ("E19", "Ensemble: Final Hybrid (LGB + Ridge)", hyb_val, hyb_test, dt_ridge + dt_lgb, {"w_lgb": round(best_w, 3)}),
    ]:
        vr, vm = rmse(va.ratings, vp), mae(va.ratings, vp)
        tr_r, tr_m = rmse(te.ratings, tp), mae(te.ratings, tp)
        summary_rows.append({
            "id": eid,
            "model": label,
            "val_rmse": round(vr, 6),
            "val_mae": round(vm, 6),
            "test_rmse": round(tr_r, 6),
            "test_mae": round(tr_m, 6),
        })
        record_experiment(
            eid, label, split_tag, params, vr, vm, dt_sec,
            test_rmse=tr_r, test_mae=tr_m, notes="Phase 5/6 Ensemble evaluated once on held-out probe_test",
        )
        logger.info("%s %-36s | Val RMSE=%.5f | Test RMSE=%.5f | Test MAE=%.5f", eid, label, vr, tr_r, tr_m)

    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(PROJECT_ROOT / "results/final_summary_table.csv", index=False)

    # Ablation Study (progressive component contribution on probe_test)
    ablation_specs = [
        ("1. Global Mean", val_preds.get("E01_GlobalMean"), test_preds.get("E01_GlobalMean")),
        ("2. +User/Movie Bias", val_preds.get("E04_BaselineBias"), test_preds.get("E04_BaselineBias")),
        ("3. +Biased MF (K=128)", val_preds.get("E07_BiasedMF_K128"), test_preds.get("E07_BiasedMF_K128")),
        ("4. +Implicit Feedback (SVD++)", val_preds.get("E09_SVDpp_K64"), test_preds.get("E09_SVDpp_K64")),
        ("5. +Temporal Dynamics (TimeSVD++)", val_preds.get("E10_TimeSVDpp_K64"), test_preds.get("E10_TimeSVDpp_K64")),
        ("6. +Refined TimeSVD++ (K=200, Reg=0.018)", val_preds.get("E11d_TimeSVDpp_K200_Reg018") if "E11d_TimeSVDpp_K200_Reg018" in val_preds else val_preds.get("E11b_TimeSVDpp_K128_s123"), test_preds.get("E11d_TimeSVDpp_K200_Reg018") if "E11d_TimeSVDpp_K200_Reg018" in test_preds else test_preds.get("E11b_TimeSVDpp_K128_s123")),
        ("7. +Multi-Family Ridge Blend", ridge_res["val_oof_preds"], ridge_res["test_preds"]),
        ("8. +Context GBDT Stacking (Final)", hyb_val, hyb_test),
    ]
    ablation_rows = []
    for stage, vp, tp in ablation_specs:
        if vp is None or tp is None:
            continue
        ablation_rows.append({
            "stage": stage,
            "val_rmse": round(rmse(va.ratings, vp), 6),
            "test_rmse": round(rmse(te.ratings, tp), 6),
            "test_mae": round(mae(te.ratings, tp), 6),
        })

    # Additional Ablation: MF-only Blend vs MF + Deep Learning Blend vs All
    mf_only_keys = [k for k in ["E06_BiasedMF_K64", "E07_BiasedMF_K128", "E08_ALS_WR_K32", "E09_SVDpp_K64", "E10_TimeSVDpp_K64", "E11a_TimeSVDpp_K128_s42", "E11b_TimeSVDpp_K128_s123", "E11c_TimeSVDpp_K200_Reg038", "E11d_TimeSVDpp_K200_Reg018"] if k in val_preds]
    dl_keys = [k for k in ["E12_SparseIAutoRec_H96", "E12b_SparseIAutoRec_H96_HighReg", "E13_DeepUserDAE", "E14_TemporalNeuMF"] if k in val_preds]
    mf_blend = fit_ridge_blend({k: val_preds[k] for k in mf_only_keys}, va.ratings, {k: test_preds[k] for k in mf_only_keys})
    mfdl_keys = mf_only_keys + dl_keys
    mfdl_blend = fit_ridge_blend({k: val_preds[k] for k in mfdl_keys}, va.ratings, {k: test_preds[k] for k in mfdl_keys})
    family_ablation = {
        "mf_only_ridge_val_rmse": round(mf_blend["val_oof_rmse"], 6),
        "mf_only_ridge_test_rmse": round(rmse(te.ratings, mf_blend["test_preds"]), 6),
        "mf_plus_dl_ridge_val_rmse": round(mfdl_blend["val_oof_rmse"], 6),
        "mf_plus_dl_ridge_test_rmse": round(rmse(te.ratings, mfdl_blend["test_preds"]), 6),
        "all_models_ridge_test_rmse": round(rmse(te.ratings, ridge_res["test_preds"]), 6),
        "final_hybrid_test_rmse": round(rmse(te.ratings, hyb_test), 6),
    }

    # Error Analysis on Final Best Model (hyb_test)
    best_test_pred = hyb_test
    error_report = {
        "overall_test_rmse": round(rmse(te.ratings, best_test_pred), 6),
        "overall_test_mae": round(mae(te.ratings, best_test_pred), 6),
        "by_user_activity": error_breakdown_by_bins(
            te.ratings, best_test_pred, train_stats["u_cnt"][te.users],
            bins=[0, 10, 50, 200, 500, 100000],
            labels=["<10", "10-49", "50-199", "200-499", "500+"],
        ),
        "by_movie_popularity": error_breakdown_by_bins(
            te.ratings, best_test_pred, train_stats["m_cnt"][te.movies],
            bins=[0, 500, 2000, 10000, 50000, 500000],
            labels=["<500", "500-2k", "2k-10k", "10k-50k", "50k+"],
        ),
        "by_true_rating": error_breakdown_by_bins(
            te.ratings, best_test_pred, te.ratings,
            bins=[1, 2, 3, 4, 5, 6],
            labels=["1 sao", "2 sao", "3 sao", "4 sao", "5 sao"],
        ),
        "by_time_period": error_breakdown_by_bins(
            te.ratings, best_test_pred, te.days,
            bins=[0, 800, 1400, 1800, 2100, 2500],
            labels=["1999-2001", "2002-2003", "2004", "2005 H1", "2005 H2"],
        ),
    }

    # Generate all charts
    histories_path = PROJECT_ROOT / "results/training_histories.json"
    if histories_path.exists():
        histories = json.loads(histories_path.read_text(encoding="utf-8"))
        plot_learning_curves(histories, fig_dir)
    plot_model_comparison(summary_df, fig_dir)
    plot_ablation_study(ablation_rows, fig_dir)
    plot_error_analysis(error_report, fig_dir)

    final_bundle = {
        "metadata": meta,
        "summary_table": summary_rows,
        "ridge_weights": ridge_res["weights"],
        "nnls_weights": nnls_res["weights"],
        "lgb_top_features": lgb_res["feature_importance_gain"][:15],
        "hybrid_w_lgb": best_w,
        "ablation_study": ablation_rows,
        "family_ablation": family_ablation,
        "error_analysis": error_report,
        "error_correlation_models": corr_names,
        "error_correlation_matrix": [[round(float(x), 4) for x in row] for row in corr_mat],
    }
    (PROJECT_ROOT / "results/final_evaluation.json").write_text(
        json.dumps(final_bundle, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    logger.info("Phase 5 & 6 COMPLETE! Final Test RMSE = %.5f | Test MAE = %.5f",
                error_report["overall_test_rmse"], error_report["overall_test_mae"])


if __name__ == "__main__":
    run_phase5_and_6()
