"""RTX 3090 Power Suite Runner — Multi-Family Netflix Prize Research Pipeline.

Stages (can be invoked independently or sequentially with automatic resume):
  --stage base      : Fast baselines + Koren Bias + GPU Exact Item-Item Pearson KNN (E01-E05, E20)
  --stage gpu       : GPU Conditional RBM (H=128, H=256), Residual I-AutoRec (H=512, H=768),
                      NVIDIA DeepRec 6-layer SELU + Refeeding, GPU Batched ALS-WR (K=128, K=256)
  --stage cpu       : Corrected TimeSVD++ v2 (K=128, K=256, K=384, HighReg K=200),
                      Koren Integrated Neighborhood + SVD++ (Top-300 Exact GPU neighbors),
                      Asymmetric SVD (Factorized Neighborhood NSVD), SVD++ (K=64)
  --stage ensemble  : Level-2 Context-Aware Super-Stacking (Ridge, LightGBM, XGBoost GPU,
                      CatBoost GPU, Residual Meta-MLP GPU) + Level-3 Super-Blend +
                      Phase 6 Held-Out Test Evaluation, Ablation Study & Publication Figures.
"""

from __future__ import annotations

import argparse
import gc
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from src.ensemble.blending import compute_error_correlation
from src.ensemble.super_stacking import (
    build_rich_meta_features,
    fit_catboost_gpu_meta,
    fit_lgb_meta,
    fit_mlp_gpu_meta,
    fit_ridge_meta,
    fit_super_blend,
    fit_xgb_gpu_meta,
)
from src.evaluation.generate_plots import (
    plot_ablation_study,
    plot_error_analysis,
    plot_error_correlation_heatmap,
    plot_learning_curves,
    plot_model_comparison,
)
from src.evaluation.metrics import clip_predictions, error_breakdown_by_bins, mae, rmse
from src.models.baselines import BaselineBiasModel, GlobalMeanModel, MovieMeanModel, UserMeanModel
from src.models.deep_3090 import DeepRecNVIDIA, ResidualIAutoRec3090
from src.models.gpu_als_knn import (
    GPUBatchedALSWR,
    compute_exact_item_similarity_gpu,
    predict_exact_item_knn,
)
from src.models.mf_numba import BiasedMF, SVDPlusPlus, _shuffle_within_users
from src.models.rbm_gpu import ConditionalSoftmaxRBM
from src.models.timesvdpp_v2 import (
    AsymmetricSVD,
    KorenIntegratedModel,
    TimeSVDPlusPlusV2,
    _build_user_day_and_freq_index,
)
from src.preprocessing.dataset_loader import (
    load_metadata,
    load_split,
    load_query,
    load_train_movie_csr,
    load_train_user_csr,
)
from src.training.run_phase5_6_ensemble_eval import compute_train_stats
from src.utils.tracking import PROJECT_ROOT, get_logger, record_experiment, set_global_seed


def preds_exist(key: str) -> bool:
    pdir = PROJECT_ROOT / "results/predictions"
    return (pdir / f"{key}_val.npy").exists() and (pdir / f"{key}_test.npy").exists()


def save_preds(key: str, val_p: np.ndarray, test_p: np.ndarray) -> None:
    pdir = PROJECT_ROOT / "results/predictions"
    pdir.mkdir(parents=True, exist_ok=True)
    np.save(pdir / f"{key}_val.npy", val_p.astype(np.float32))
    np.save(pdir / f"{key}_test.npy", test_p.astype(np.float32))


def save_history(name: str, hist: list[dict]) -> None:
    hdir = PROJECT_ROOT / "results/histories"
    hdir.mkdir(parents=True, exist_ok=True)
    (hdir / f"{name}.json").write_text(json.dumps(hist, indent=2), encoding="utf-8")


def ensure_baseline_bias(tr, va, te, n_users: int, n_movies: int, logger) -> tuple[float, np.ndarray, np.ndarray]:
    """Fit or load Koren Regularized Baseline Bias (mu, b_u, b_i)."""
    ckpt = PROJECT_ROOT / "checkpoints/E04_BaselineBias_3090.npz"
    if ckpt.exists():
        d = np.load(ckpt)
        return float(d["mu"]), d["b_u"], d["b_i"]
    logger.info("=== Fitting Koren Regularized Baseline Bias (ALS, reg_u=12, reg_i=25, iters=15) ===")
    bb = BaselineBiasModel(n_users, n_movies, reg_u=12.0, reg_i=25.0, n_iters=15)
    bb.fit(tr.users, tr.movies, tr.ratings, va.users, va.movies, va.ratings)
    ckpt.parent.mkdir(parents=True, exist_ok=True)
    np.savez(ckpt, mu=bb.mu, b_u=bb.b_u.astype(np.float32), b_i=bb.b_i.astype(np.float32))
    save_preds("E04_BaselineBias", bb.predict(va.users, va.movies), bb.predict(te.users, te.movies))
    return float(bb.mu), bb.b_u.astype(np.float32), bb.b_i.astype(np.float32)


def run_base_stage(logger) -> None:
    meta = load_metadata()
    n_users, n_movies = meta["n_users"], meta["n_movies"]
    split_tag = meta["split_protocol"]
    tr = load_split("train")
    va = load_split("val")
    te = load_query("test")

    # Fast Group 1 baselines
    if not preds_exist("E01_GlobalMean"):
        m = GlobalMeanModel().fit(tr.ratings)
        save_preds("E01_GlobalMean", m.predict(len(va.ratings)), m.predict(len(te.users)))
    if not preds_exist("E02_MovieMean"):
        m = MovieMeanModel(n_movies, reg=10.0).fit(tr.movies, tr.ratings)
        save_preds("E02_MovieMean", m.predict(va.movies), m.predict(te.movies))
    if not preds_exist("E03_UserMean"):
        m = UserMeanModel(n_users, reg=10.0).fit(tr.users, tr.ratings)
        save_preds("E03_UserMean", m.predict(va.users), m.predict(te.users))

    mu, b_u, b_i = ensure_baseline_bias(tr, va, te, n_users, n_movies, logger)
    del tr
    gc.collect()

    # E20: Exact GPU Item-Item Pearson Residual KNN + Top-300 neighbors export
    nbr_ckpt = PROJECT_ROOT / "checkpoints/exact_item_top300.npz"
    if not preds_exist("E20_ExactItemKNN_GPU") or not nbr_ckpt.exists():
        u_csr = load_train_user_csr()
        t0 = time.perf_counter()
        sim_full, top_idx, top_sim = compute_exact_item_similarity_gpu(
            u_csr.indptr, u_csr.indices, u_csr.ratings, mu, b_u, b_i,
            n_movies=n_movies, shrink=100.0, top_k=300, device="cuda", logger=logger,
        )
        nbr_ckpt.parent.mkdir(parents=True, exist_ok=True)
        np.savez(nbr_ckpt, top_idx=top_idx, top_sim=top_sim)

        vp = predict_exact_item_knn(
            va.users, va.movies, u_csr.indptr, u_csr.indices, u_csr.ratings,
            mu, b_u, b_i, sim_full, k_neighbors=35, shrink_pred=0.5, sim_power=1.5,
        )
        tp = predict_exact_item_knn(
            te.users, te.movies, u_csr.indptr, u_csr.indices, u_csr.ratings,
            mu, b_u, b_i, sim_full, k_neighbors=35, shrink_pred=0.5, sim_power=1.5,
        )
        dt = time.perf_counter() - t0
        save_preds("E20_ExactItemKNN_GPU", vp, tp)
        vr, vm = rmse(va.ratings, vp), mae(va.ratings, vp)
        record_experiment(
            "E20", "ExactItemKNN_GPU", split_tag,
            {"shrink": 100.0, "k_neighbors": 35, "sim_power": 1.5, "exact_gpu": True},
            vr, vm, dt, notes="RTX 3090 Exact 17770x17770 shrunk Pearson residual Item-KNN",
        )
        logger.info("E20 ExactItemKNN_GPU | val_rmse=%.5f | val_mae=%.5f | %.1fs", vr, vm, dt)
        del sim_full, top_idx, top_sim, u_csr
        gc.collect()


def run_gpu_stage(logger) -> None:
    meta = load_metadata()
    n_users, n_movies = meta["n_users"], meta["n_movies"]
    split_tag = meta["split_protocol"]
    ckpt_dir = PROJECT_ROOT / "checkpoints"
    pdir = PROJECT_ROOT / "results/predictions"

    va = load_split("val")
    te = load_query("test")
    bb_d = np.load(ckpt_dir / "E04_BaselineBias_3090.npz")
    mu, b_u, b_i = float(bb_d["mu"]), bb_d["b_u"], bb_d["b_i"]

    u_csr = load_train_user_csr()

    # E23a: Conditional Softmax RBM (H=128, CD1->CD9) on RTX 3090
    if not preds_exist("E23a_CondRBM_H128"):
        logger.info("=== E23a: Training Conditional Softmax RBM (H=128, Annealed CD1->CD9, RTX 3090) ===")
        t0 = time.perf_counter()
        rbm = ConditionalSoftmaxRBM(
            n_users=n_users, n_movies=n_movies, n_hidden=128,
            lr_w=0.004, lr_bv=0.008, lr_bh=0.008, lr_d=0.002,
            weight_decay=0.001, batch_users=512, n_epochs=32, patience=4, device="cuda", seed=42,
        ).fit(u_csr.indptr, u_csr.indices, u_csr.ratings, va.users, va.movies, va.ratings, ckpt_dir / "E23a_CondRBM_H128.pt", logger)
        vp, vprobs = rbm.predict_with_probs(va.users, va.movies, u_csr.indptr, u_csr.indices, u_csr.ratings)
        tp, tprobs = rbm.predict_with_probs(te.users, te.movies, u_csr.indptr, u_csr.indices, u_csr.ratings)
        dt = time.perf_counter() - t0
        save_preds("E23a_CondRBM_H128", vp, tp)
        np.save(pdir / "E23a_CondRBM_H128_val_probs.npy", vprobs)
        np.save(pdir / "E23a_CondRBM_H128_test_probs.npy", tprobs)
        save_history("CondRBM_H128", rbm.history)
        vr, vm = rmse(va.ratings, vp), mae(va.ratings, vp)
        record_experiment(
            "E23a", "CondSoftmaxRBM_H128", split_tag,
            {"H": 128, "schedule": "CD1->CD3->CD5->CD9", "best_epoch": rbm.best_epoch, "seed": 42},
            vr, vm, dt, history=rbm.history, notes="Salakhutdinov ICML 2007 Conditional Softmax RBM (RTX 3090)",
        )
        logger.info("E23a CondRBM_H128 DONE | val_rmse=%.5f | %.1fs", vr, dt)
        del rbm
        torch.cuda.empty_cache()

    # E23b: Conditional Softmax RBM (H=256, seed=123)
    if not preds_exist("E23b_CondRBM_H256"):
        logger.info("=== E23b: Training Conditional Softmax RBM (H=256, Annealed CD1->CD9, RTX 3090) ===")
        t0 = time.perf_counter()
        rbm2 = ConditionalSoftmaxRBM(
            n_users=n_users, n_movies=n_movies, n_hidden=256,
            lr_w=0.0035, lr_bv=0.008, lr_bh=0.008, lr_d=0.0018,
            weight_decay=0.0012, batch_users=512, n_epochs=32, patience=4, device="cuda", seed=123,
        ).fit(u_csr.indptr, u_csr.indices, u_csr.ratings, va.users, va.movies, va.ratings, ckpt_dir / "E23b_CondRBM_H256.pt", logger)
        vp, vprobs = rbm2.predict_with_probs(va.users, va.movies, u_csr.indptr, u_csr.indices, u_csr.ratings)
        tp, tprobs = rbm2.predict_with_probs(te.users, te.movies, u_csr.indptr, u_csr.indices, u_csr.ratings)
        dt = time.perf_counter() - t0
        save_preds("E23b_CondRBM_H256", vp, tp)
        np.save(pdir / "E23b_CondRBM_H256_val_probs.npy", vprobs)
        np.save(pdir / "E23b_CondRBM_H256_test_probs.npy", tprobs)
        save_history("CondRBM_H256", rbm2.history)
        vr, vm = rmse(va.ratings, vp), mae(va.ratings, vp)
        record_experiment(
            "E23b", "CondSoftmaxRBM_H256", split_tag,
            {"H": 256, "schedule": "CD1->CD3->CD5->CD9", "best_epoch": rbm2.best_epoch, "seed": 123},
            vr, vm, dt, history=rbm2.history, notes="Higher-capacity Conditional Softmax RBM H=256 (RTX 3090)",
        )
        logger.info("E23b CondRBM_H256 DONE | val_rmse=%.5f | %.1fs", vr, dt)
        del rbm2
        torch.cuda.empty_cache()

    # E25a: NVIDIA DeepRec (6-layer SELU + Iterative Dense Refeeding on Baseline Residuals)
    if not preds_exist("E25a_DeepRec_NVIDIA"):
        logger.info("=== E25a: Training NVIDIA DeepRec (512-512-1024 SELU + Dense Refeeding, RTX 3090) ===")
        t0 = time.perf_counter()
        drec = DeepRecNVIDIA(
            n_users=n_users, n_movies=n_movies, mu=mu, b_u=b_u, b_i=b_i,
            layers=(512, 512, 1024), dropout=0.65, lr=0.0025, weight_decay=1e-4,
            batch_users=256, n_epochs=16, refeeding_steps=1, patience=3, device="cuda", seed=42,
        ).fit(u_csr.indptr, u_csr.indices, u_csr.ratings, va.users, va.movies, va.ratings, ckpt_dir / "E25a_DeepRec_NVIDIA.pt", logger)
        vp = drec.predict(va.users, va.movies, u_csr.indptr, u_csr.indices, u_csr.ratings)
        tp = drec.predict(te.users, te.movies, u_csr.indptr, u_csr.indices, u_csr.ratings)
        dt = time.perf_counter() - t0
        save_preds("E25a_DeepRec_NVIDIA", vp, tp)
        save_history("DeepRec_NVIDIA", drec.history)
        vr, vm = rmse(va.ratings, vp), mae(va.ratings, vp)
        record_experiment(
            "E25a", "DeepRec_NVIDIA_6L_SELU", split_tag,
            {"layers": "512-512-1024", "dropout": 0.65, "refeeding": 1, "best_epoch": drec.best_epoch},
            vr, vm, dt, history=drec.history, notes="Kuchaiev & Ginsburg 2017 DeepRec 6-layer SELU + Dense Refeeding",
        )
        logger.info("E25a DeepRec_NVIDIA DONE | val_rmse=%.5f | %.1fs", vr, dt)
        del drec
        torch.cuda.empty_cache()

    # Load movie CSR for GPU Batched ALS-WR & Residual I-AutoRec
    m_csr = load_train_movie_csr()

    # E25b: GPU Batched ALS-WR (K=128)
    if not preds_exist("E25b_GPU_ALS_K128"):
        logger.info("=== E25b: Training GPU Batched ALS-WR (K=128, reg=0.065, RTX 3090) ===")
        t0 = time.perf_counter()
        als128 = GPUBatchedALSWR(
            n_users, n_movies, n_factors=128, reg_lambda=0.065, n_epochs=15, patience=3, device="cuda", seed=42,
        ).fit(
            u_csr.indptr, u_csr.indices, u_csr.ratings,
            m_csr.indptr, m_csr.indices, m_csr.ratings,
            va.users, va.movies, va.ratings, ckpt_dir / "E25b_GPU_ALS_K128.npz", logger,
        )
        vp, tp = als128.predict(va.users, va.movies), als128.predict(te.users, te.movies)
        dt = time.perf_counter() - t0
        save_preds("E25b_GPU_ALS_K128", vp, tp)
        save_history("GPU_ALS_K128", als128.history)
        vr, vm = rmse(va.ratings, vp), mae(va.ratings, vp)
        record_experiment(
            "E25b", "GPU_ALS_WR_K128", split_tag,
            {"K": 128, "reg_lambda": 0.065, "best_epoch": als128.best_epoch},
            vr, vm, dt, history=als128.history, notes="Zhou et al. 2008 ALS-WR K=128 batched CUDA Cholesky",
        )
        logger.info("E25b GPU_ALS_K128 DONE | val_rmse=%.5f | %.1fs", vr, dt)
        del als128
        torch.cuda.empty_cache()

    # E25c: GPU Batched ALS-WR (K=256, reg=0.075)
    if not preds_exist("E25c_GPU_ALS_K256"):
        logger.info("=== E25c: Training GPU Batched ALS-WR (K=256, reg=0.075, RTX 3090) ===")
        t0 = time.perf_counter()
        als256 = GPUBatchedALSWR(
            n_users, n_movies, n_factors=256, reg_lambda=0.075, n_epochs=15, patience=3, device="cuda", seed=123,
        ).fit(
            u_csr.indptr, u_csr.indices, u_csr.ratings,
            m_csr.indptr, m_csr.indices, m_csr.ratings,
            va.users, va.movies, va.ratings, ckpt_dir / "E25c_GPU_ALS_K256.npz", logger,
        )
        vp, tp = als256.predict(va.users, va.movies), als256.predict(te.users, te.movies)
        dt = time.perf_counter() - t0
        save_preds("E25c_GPU_ALS_K256", vp, tp)
        save_history("GPU_ALS_K256", als256.history)
        vr, vm = rmse(va.ratings, vp), mae(va.ratings, vp)
        record_experiment(
            "E25c", "GPU_ALS_WR_K256", split_tag,
            {"K": 256, "reg_lambda": 0.075, "best_epoch": als256.best_epoch},
            vr, vm, dt, history=als256.history, notes="High-rank ALS-WR K=256 on RTX 3090",
        )
        logger.info("E25c GPU_ALS_K256 DONE | val_rmse=%.5f | %.1fs", vr, dt)
        del als256
        torch.cuda.empty_cache()

    del u_csr
    gc.collect()

    # E24a: Residual Sparse I-AutoRec (H=512, RTX 3090 24 GB)
    if not preds_exist("E24a_ResidualIAutoRec_H512"):
        logger.info("=== E24a: Training Residual Sparse I-AutoRec (H=512, RTX 3090) ===")
        t0 = time.perf_counter()
        ia = ResidualIAutoRec3090(
            n_users=n_users, n_movies=n_movies, mu=mu, b_u=b_u, b_i=b_i,
            hidden_dim=512, dropout=0.45, input_mask_prob=0.25,
            lr=0.0018, weight_decay=1.5e-3, batch_movies=128, max_ratings_per_batch=900_000,
            n_epochs=14, patience=3, device="cuda", seed=42,
        ).fit(m_csr.indptr, m_csr.indices, m_csr.ratings, va.users, va.movies, va.ratings, ckpt_dir / "E24a_ResidualIAutoRec_H512.pt", logger)
        vp = ia.predict(va.users, va.movies, m_csr.indptr, m_csr.indices, m_csr.ratings)
        tp = ia.predict(te.users, te.movies, m_csr.indptr, m_csr.indices, m_csr.ratings)
        dt = time.perf_counter() - t0
        save_preds("E24a_ResidualIAutoRec_H512", vp, tp)
        save_history("ResidualIAutoRec_H512", ia.history)
        vr, vm = rmse(va.ratings, vp), mae(va.ratings, vp)
        record_experiment(
            "E24a", "ResidualIAutoRec_H512", split_tag,
            {"H": 512, "dropout": 0.45, "mask": 0.25, "lr": 0.0018, "best_epoch": ia.best_epoch},
            vr, vm, dt, history=ia.history, notes="Full-scale H=512 I-AutoRec on Koren baseline residuals (RTX 3090)",
        )
        logger.info("E24a ResidualIAutoRec_H512 DONE | val_rmse=%.5f | %.1fs", vr, dt)
        del ia
        torch.cuda.empty_cache()

    # E24b: Residual Sparse I-AutoRec (H=768, Stronger Reg, seed=123)
    if not preds_exist("E24b_ResidualIAutoRec_H768"):
        logger.info("=== E24b: Training Residual Sparse I-AutoRec (H=768, RTX 3090) ===")
        t0 = time.perf_counter()
        ia2 = ResidualIAutoRec3090(
            n_users=n_users, n_movies=n_movies, mu=mu, b_u=b_u, b_i=b_i,
            hidden_dim=768, dropout=0.50, input_mask_prob=0.30,
            lr=0.0015, weight_decay=2.0e-3, batch_movies=96, max_ratings_per_batch=800_000,
            n_epochs=14, patience=3, device="cuda", seed=123,
        ).fit(m_csr.indptr, m_csr.indices, m_csr.ratings, va.users, va.movies, va.ratings, ckpt_dir / "E24b_ResidualIAutoRec_H768.pt", logger)
        vp = ia2.predict(va.users, va.movies, m_csr.indptr, m_csr.indices, m_csr.ratings)
        tp = ia2.predict(te.users, te.movies, m_csr.indptr, m_csr.indices, m_csr.ratings)
        dt = time.perf_counter() - t0
        save_preds("E24b_ResidualIAutoRec_H768", vp, tp)
        save_history("ResidualIAutoRec_H768", ia2.history)
        vr, vm = rmse(va.ratings, vp), mae(va.ratings, vp)
        record_experiment(
            "E24b", "ResidualIAutoRec_H768", split_tag,
            {"H": 768, "dropout": 0.50, "mask": 0.30, "lr": 0.0015, "best_epoch": ia2.best_epoch},
            vr, vm, dt, history=ia2.history, notes="Ultra-wide H=768 Residual I-AutoRec (RTX 3090)",
        )
        logger.info("E24b ResidualIAutoRec_H768 DONE | val_rmse=%.5f | %.1fs", vr, dt)
        del ia2, m_csr
        gc.collect()
        torch.cuda.empty_cache()


def run_cpu_stage(logger) -> None:
    meta = load_metadata()
    n_users, n_movies = meta["n_users"], meta["n_movies"]
    split_tag = meta["split_protocol"]
    ckpt_dir = PROJECT_ROOT / "checkpoints"

    va = load_split("val")
    te = load_query("test")
    u_csr = load_train_user_csr()
    bb_d = np.load(ckpt_dir / "E04_BaselineBias_3090.npz")
    base_bu, base_bi = bb_d["b_u"], bb_d["b_i"]
    nbr_d = np.load(ckpt_dir / "exact_item_top300.npz")
    top_idx = nbr_d["top_idx"]

    # E21: Koren Integrated Neighborhood (Top-300 Exact GPU neighbors) + Temporal Bias + SVD++ (K=64)
    if not preds_exist("E21_KorenIntegrated_K64_N300"):
        logger.info("=== E21: Training Koren Integrated Neighborhood + SVD++ (K=64, Top-300 neighbors) ===")
        t0 = time.perf_counter()
        ki = KorenIntegratedModel(
            n_users=n_users, n_movies=n_movies, top_nbr_idx=top_idx,
            base_bu=base_bu, base_bi=base_bi,
            n_factors=64, n_bins=35, lr_b=0.006, lr_f=0.0065, lr_nbr=0.005,
            reg_b=0.008, reg_f=0.025, reg_nbr=0.015, lr_decay=0.91,
            n_epochs=24, patience=3, avg_top_k=3, seed=42,
        )
        vp, tp = ki.fit_and_predict(
            u_csr.indptr, u_csr.indices, u_csr.ratings, u_csr.days,
            va.users, va.movies, va.ratings, va.days,
            te.users, te.movies, te.days,
            ckpt_dir / "E21_KorenIntegrated_K64_N300.npz", logger,
        )
        dt = time.perf_counter() - t0
        save_preds("E21_KorenIntegrated_K64_N300", vp, tp)
        save_history("KorenIntegrated_K64_N300", ki.history)
        vr, vm = rmse(va.ratings, vp), mae(va.ratings, vp)
        record_experiment(
            "E21", "KorenIntegrated_K64_N300", split_tag,
            {"K": 64, "top_nbr": 300, "n_bins": 35, "best_epoch": ki.best_epoch},
            vr, vm, dt, history=ki.history,
            notes="Koren KDD 2008 Eq.16 Integrated Neighborhood (w_ij, c_ij) + Temporal Bias + SVD++",
        )
        logger.info("E21 KorenIntegrated DONE | val_rmse=%.5f | %.1fs", vr, dt)
        del ki
        gc.collect()

    # Skip E21b by default (save ~2.5h CPU time for high-rank TimeSVD++ v2 K=128/256/384 & AsymmetricSVD)
    if False and not preds_exist("E21b_KorenIntegrated_K128_N300"):
        logger.info("=== E21b: Training Koren Integrated Neighborhood + SVD++ (K=128, Top-300 neighbors) ===")
        t0 = time.perf_counter()
        ki2 = KorenIntegratedModel(
            n_users=n_users, n_movies=n_movies, top_nbr_idx=top_idx,
            base_bu=base_bu, base_bi=base_bi,
            n_factors=128, n_bins=45, lr_b=0.0055, lr_f=0.006, lr_nbr=0.0045,
            reg_b=0.009, reg_f=0.022, reg_nbr=0.018, lr_decay=0.91,
            n_epochs=24, patience=3, avg_top_k=3, seed=123,
        )
        vp, tp = ki2.fit_and_predict(
            u_csr.indptr, u_csr.indices, u_csr.ratings, u_csr.days,
            va.users, va.movies, va.ratings, va.days,
            te.users, te.movies, te.days,
            ckpt_dir / "E21b_KorenIntegrated_K128_N300.npz", logger,
        )
        dt = time.perf_counter() - t0
        save_preds("E21b_KorenIntegrated_K128_N300", vp, tp)
        save_history("KorenIntegrated_K128_N300", ki2.history)
        vr, vm = rmse(va.ratings, vp), mae(va.ratings, vp)
        record_experiment(
            "E21b", "KorenIntegrated_K128_N300", split_tag,
            {"K": 128, "top_nbr": 300, "n_bins": 45, "best_epoch": ki2.best_epoch, "seed": 123},
            vr, vm, dt, history=ki2.history,
            notes="High-rank Koren Integrated Neighborhood K=128 + Top-300 GPU neighbors",
        )
        logger.info("E21b KorenIntegrated K=128 DONE | val_rmse=%.5f | %.1fs", vr, dt)
        del ki2
        gc.collect()

    # E22a: TimeSVD++ v2 (K=128, bins=35, seed=42)
    if not preds_exist("E22a_TimeSVDppV2_K128"):
        logger.info("=== E22a: Training TimeSVD++ v2 (K=128, bins=35, corrected Y decay + b_i_freq + c_ut) ===")
        t0 = time.perf_counter()
        m = TimeSVDPlusPlusV2(
            n_users, n_movies, n_factors=128, n_bins=35, n_freq_bins=8,
            lr_b=0.007, lr_alpha=0.00003, lr_but=0.005, lr_p=0.0075, lr_q=0.0075, lr_y=0.0075,
            reg_b=0.008, reg_alpha=0.06, reg_but=0.008, reg_p=0.020, reg_q=0.020, reg_y=0.015,
            lr_decay=0.92, n_epochs=28, patience=4, avg_top_k=3, seed=42,
        )
        vp, tp = m.fit_and_predict(
            u_csr.indptr, u_csr.indices, u_csr.ratings, u_csr.days,
            va.users, va.movies, va.ratings, va.days,
            te.users, te.movies, te.days,
            ckpt_dir / "E22a_TimeSVDppV2_K128.npz", logger,
        )
        dt = time.perf_counter() - t0
        save_preds("E22a_TimeSVDppV2_K128", vp, tp)
        save_history("TimeSVD++v2_K128", m.history)
        vr, vm = rmse(va.ratings, vp), mae(va.ratings, vp)
        record_experiment(
            "E22a", "TimeSVDppV2_K128", split_tag,
            {"K": 128, "bins": 35, "reg_p": 0.020, "reg_y": 0.015, "best_epoch": m.best_epoch},
            vr, vm, dt, history=m.history,
            notes="Corrected TimeSVD++ v2 (exact deg Y-decay, b_i_freq, c_ut, nearest-day smooth, top-3 avg)",
        )
        logger.info("E22a TimeSVD++v2 K=128 DONE | val_rmse=%.5f | %.1fs", vr, dt)
        del m
        gc.collect()

    # E22b: TimeSVD++ v2 (K=256, bins=45, seed=123)
    if not preds_exist("E22b_TimeSVDppV2_K256"):
        logger.info("=== E22b: Training TimeSVD++ v2 (K=256, bins=45, seed=123) ===")
        t0 = time.perf_counter()
        m = TimeSVDPlusPlusV2(
            n_users, n_movies, n_factors=256, n_bins=45, n_freq_bins=8,
            lr_b=0.0068, lr_alpha=0.00003, lr_but=0.005, lr_p=0.0072, lr_q=0.0072, lr_y=0.0072,
            reg_b=0.008, reg_alpha=0.06, reg_but=0.008, reg_p=0.018, reg_q=0.018, reg_y=0.014,
            lr_decay=0.92, n_epochs=28, patience=4, avg_top_k=3, seed=123,
        )
        vp, tp = m.fit_and_predict(
            u_csr.indptr, u_csr.indices, u_csr.ratings, u_csr.days,
            va.users, va.movies, va.ratings, va.days,
            te.users, te.movies, te.days,
            ckpt_dir / "E22b_TimeSVDppV2_K256.npz", logger,
        )
        dt = time.perf_counter() - t0
        save_preds("E22b_TimeSVDppV2_K256", vp, tp)
        save_history("TimeSVD++v2_K256", m.history)
        vr, vm = rmse(va.ratings, vp), mae(va.ratings, vp)
        record_experiment(
            "E22b", "TimeSVDppV2_K256", split_tag,
            {"K": 256, "bins": 45, "reg_p": 0.018, "reg_y": 0.014, "best_epoch": m.best_epoch, "seed": 123},
            vr, vm, dt, history=m.history,
            notes="High-rank TimeSVD++ v2 K=256, 45 temporal bins",
        )
        logger.info("E22b TimeSVD++v2 K=256 DONE | val_rmse=%.5f | %.1fs", vr, dt)
        del m
        gc.collect()

    # E22c: TimeSVD++ v2 (K=384, bins=60, seed=777)
    if not preds_exist("E22c_TimeSVDppV2_K384"):
        logger.info("=== E22c: Training TimeSVD++ v2 (K=384, bins=60, seed=777) ===")
        t0 = time.perf_counter()
        m = TimeSVDPlusPlusV2(
            n_users, n_movies, n_factors=384, n_bins=60, n_freq_bins=8,
            lr_b=0.0065, lr_alpha=0.000028, lr_but=0.0048, lr_p=0.0068, lr_q=0.0068, lr_y=0.0068,
            reg_b=0.009, reg_alpha=0.065, reg_but=0.009, reg_p=0.016, reg_q=0.016, reg_y=0.012,
            lr_decay=0.925, n_epochs=28, patience=4, avg_top_k=3, seed=777,
        )
        vp, tp = m.fit_and_predict(
            u_csr.indptr, u_csr.indices, u_csr.ratings, u_csr.days,
            va.users, va.movies, va.ratings, va.days,
            te.users, te.movies, te.days,
            ckpt_dir / "E22c_TimeSVDppV2_K384.npz", logger,
        )
        dt = time.perf_counter() - t0
        save_preds("E22c_TimeSVDppV2_K384", vp, tp)
        save_history("TimeSVD++v2_K384", m.history)
        vr, vm = rmse(va.ratings, vp), mae(va.ratings, vp)
        record_experiment(
            "E22c", "TimeSVDppV2_K384", split_tag,
            {"K": 384, "bins": 60, "reg_p": 0.016, "reg_y": 0.012, "best_epoch": m.best_epoch, "seed": 777},
            vr, vm, dt, history=m.history,
            notes="Ultra-high-rank TimeSVD++ v2 K=384, 60 temporal bins (64 GB RAM unlocked)",
        )
        logger.info("E22c TimeSVD++v2 K=384 DONE | val_rmse=%.5f | %.1fs", vr, dt)
        del m
        gc.collect()

    # E22d: Asymmetric SVD / Factorized Neighborhood (NSVD, K=128)
    if not preds_exist("E22d_AsymmetricSVD_K128"):
        logger.info("=== E22d: Training Asymmetric SVD / Factorized Neighborhood (K=128) ===")
        t0 = time.perf_counter()
        asvd = AsymmetricSVD(
            n_users, n_movies, base_bu=base_bu, base_bi=base_bi,
            n_factors=128, n_bins=30, lr_b=0.006, lr_f=0.005,
            reg_b=0.008, reg_f=0.025, lr_decay=0.92, n_epochs=24, patience=3, avg_top_k=3, seed=42,
        )
        vp, tp = asvd.fit_and_predict(
            u_csr.indptr, u_csr.indices, u_csr.ratings, u_csr.days,
            va.users, va.movies, va.ratings, va.days,
            te.users, te.movies, te.days,
            ckpt_dir / "E22d_AsymmetricSVD_K128.npz", logger,
        )
        dt = time.perf_counter() - t0
        save_preds("E22d_AsymmetricSVD_K128", vp, tp)
        save_history("AsymmetricSVD_K128", asvd.history)
        vr, vm = rmse(va.ratings, vp), mae(va.ratings, vp)
        record_experiment(
            "E22d", "AsymmetricSVD_K128", split_tag,
            {"K": 128, "n_bins": 30, "best_epoch": asvd.best_epoch},
            vr, vm, dt, history=asvd.history,
            notes="Paterek 2007 / Koren 2008 Asymmetric SVD (factorized item-based user representation)",
        )
        logger.info("E22d AsymmetricSVD DONE | val_rmse=%.5f | %.1fs", vr, dt)
        del asvd
        gc.collect()

    # Also regenerate fast baseline BiasedMF K=64 & SVD++ K=64 for clean ablation continuity
    u_m_s, u_r_s, _ = _shuffle_within_users(u_csr.indptr, u_csr.indices, u_csr.ratings, u_csr.days, seed=42)
    if not preds_exist("E06_BiasedMF_K64"):
        t0 = time.perf_counter()
        mf64 = BiasedMF(
            n_users, n_movies, n_factors=64, lr_b=0.007, lr_f=0.008,
            reg_b=0.008, reg_f=0.025, lr_decay=0.94, n_epochs=24, patience=3, seed=42,
        ).fit_csr(u_csr.indptr, u_m_s, u_r_s, va.users, va.movies, va.ratings, ckpt_dir / "E06_BiasedMF_K64.npz", logger)
        save_preds("E06_BiasedMF_K64", mf64.predict(va.users, va.movies), mf64.predict(te.users, te.movies))
        save_history("BiasedMF_K64", mf64.history)
        del mf64
    if not preds_exist("E09_SVDpp_K64"):
        t0 = time.perf_counter()
        svdpp = SVDPlusPlus(
            n_users, n_movies, n_factors=64, lr_b=0.007, lr_f=0.0075, lr_y=0.0075,
            reg_b=0.006, reg_f=0.022, reg_y=0.022, lr_decay=0.93, n_epochs=24, patience=3, seed=42,
        ).fit(u_csr.indptr, u_m_s, u_r_s, va.users, va.movies, va.ratings, ckpt_dir / "E09_SVDpp_K64.npz", logger)
        save_preds(
            "E09_SVDpp_K64",
            svdpp.predict(va.users, va.movies, u_csr.indptr, u_m_s),
            svdpp.predict(te.users, te.movies, u_csr.indptr, u_m_s),
        )
        save_history("SVD++_K64", svdpp.history)
        del svdpp
    del u_m_s, u_r_s, u_csr
    gc.collect()


def run_ensemble_stage(logger) -> None:
    from src.ensemble.round4_stacking import run
    from src.training.phase6_guard import score_once

    frozen = run(logger)
    result = score_once(PROJECT_ROOT / "results", PROJECT_ROOT / "data/processed/test_ratings.npy", frozen)
    logger.info("Phase 6 frozen Super-Ensemble RMSE %.6f", result["rmse"])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=["base", "gpu", "cpu", "ensemble", "all"], default="all")
    args = parser.parse_args()
    logger = get_logger("rtx3090_suite", PROJECT_ROOT / "logs/rtx3090_suite.log")

    if args.stage in ("base", "all"):
        run_base_stage(logger)
    if args.stage in ("gpu", "all"):
        run_gpu_stage(logger)
    if args.stage in ("cpu", "all"):
        run_cpu_stage(logger)
    if args.stage in ("ensemble", "all"):
        run_ensemble_stage(logger)


if __name__ == "__main__":
    main()
