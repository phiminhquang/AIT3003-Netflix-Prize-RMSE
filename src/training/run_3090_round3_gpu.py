"""Round-3 RTX 3090 GPU Power Models:

1. E27a / E27b: GPU Bayesian Probabilistic Matrix Factorization (BPMF, Salakhutdinov & Mnih
   ICML 2008) via exact CUDA Cholesky Gibbs Sampling on Temporal-Detrended Residuals (K=64, K=128).
2. E25g / E25h: Temporal-Detrended GPU Batched ALS-WR (K=192, K=320) — combining exact
   closed-form ALS ridge optimization with Koren temporal dynamics.
3. E24e: Movie-Mean Sparse I-AutoRec (H=256, StrongReg) on RTX 3090 (fixes residual bias
   rigidity and improves on laptop E12b=0.9229).
4. E26b: Strongly Regularized Deep Temporal Factorization Machine (K=192, wd=0.025) fixing
   Epoch-3 overfit of E26a (0.9200).
"""

from __future__ import annotations

import gc
import time

import numpy as np
import torch

from src.evaluation.metrics import mae, rmse
from src.models.deep_models import SparseIAutoRecTrainer
from src.models.gpu_bpmf_and_tals import (
    GPUBPMF,
    TemporalBiasModel,
    TemporalDetrendedGPUALS,
)
from src.models.gpu_deep_temporal_fm import GPUTemporalDeepFMTrainer
from src.preprocessing.dataset_loader import (
    load_metadata,
    load_split,
    load_query,
    load_train_movie_csr,
    load_train_user_csr,
)
from src.training.run_3090_suite import preds_exist, save_history, save_preds
from src.utils.tracking import PROJECT_ROOT, get_logger, record_experiment, set_global_seed


def run_round3_gpu() -> None:
    set_global_seed(42)
    logger = get_logger("rtx3090_round3_gpu", PROJECT_ROOT / "logs/train_gpu_r3.log")
    meta = load_metadata()
    n_users, n_movies = meta["n_users"], meta["n_movies"]
    split_tag = meta["split_protocol"]
    ckpt_dir = PROJECT_ROOT / "checkpoints"

    va = load_split("val")
    te = load_query("test")
    u_csr = load_train_user_csr()
    m_csr = load_train_movie_csr()

    # Step 1: Fit Temporal Bias Model strictly on train to produce temporal-detrended residuals
    logger.info("=== Step 1: Fitting Koren Temporal Bias Model for Detrended ALS & BPMF ===")
    tb_model = TemporalBiasModel(n_users, n_movies, n_bins=45, n_freq_bins=8, n_epochs=16, seed=42)
    tb_model.fit(
        u_csr.indptr, u_csr.indices, u_csr.ratings, u_csr.days,
        va.users, va.movies, va.ratings, va.days, logger=logger,
    )
    val_tbias = tb_model.predict(va.users, va.movies, va.days)
    test_tbias = tb_model.predict(te.users, te.movies, te.days)

    # Compute train residuals for user-CSR and movie-CSR
    u_ids_full = np.repeat(np.arange(n_users, dtype=np.int32), np.diff(u_csr.indptr))
    u_tbias = tb_model.predict(u_ids_full, u_csr.indices, u_csr.days)
    u_resids = (u_csr.ratings.astype(np.float32) - u_tbias).astype(np.float32)
    del u_ids_full, u_tbias

    m_ids_full = np.repeat(np.arange(n_movies, dtype=np.int16), np.diff(m_csr.indptr))
    m_tbias = tb_model.predict(m_csr.indices, m_ids_full, m_csr.days)
    m_resids = (m_csr.ratings.astype(np.float32) - m_tbias).astype(np.float32)
    del m_ids_full, m_tbias, tb_model
    gc.collect()

    # 1. E25g: Temporal-Detrended GPU ALS-WR (K=192, reg=0.052)
    if not preds_exist("E25g_TemporalALS_K192"):
        logger.info("=== E25g: Temporal-Detrended GPU ALS-WR (K=192, reg=0.052) ===")
        t0 = time.perf_counter()
        tals = TemporalDetrendedGPUALS(n_users, n_movies, n_factors=192, reg_lambda=0.052, n_epochs=26, patience=3, device="cuda", seed=42)
        vp, tp = tals.fit_and_predict(
            u_csr.indptr, u_csr.indices, u_resids,
            m_csr.indptr, m_csr.indices, m_resids,
            va.users, va.movies, va.ratings, val_tbias,
            te.users, te.movies, test_tbias, logger=logger,
        )
        dt = time.perf_counter() - t0
        save_preds("E25g_TemporalALS_K192", vp, tp)
        save_history("TemporalALS_K192", tals.history)
        vr, vm = rmse(va.ratings, vp), mae(va.ratings, vp)
        record_experiment(
            "E25g", "TemporalDetrendedALS_K192", split_tag,
            {"K": 192, "reg_lambda": 0.052, "best_epoch": tals.best_epoch},
            vr, vm, dt, history=tals.history,
            notes="Novel hybrid: Koren Temporal Bias detrending + exact GPU Batched ALS-WR K=192",
        )
        logger.info("E25g TemporalALS_K192 DONE | val_rmse=%.5f | %.1fs", vr, dt)
        del tals
        torch.cuda.empty_cache()

    # 2. E25h: Temporal-Detrended GPU ALS-WR (K=320, reg=0.056)
    if not preds_exist("E25h_TemporalALS_K320"):
        logger.info("=== E25h: Temporal-Detrended GPU ALS-WR (K=320, reg=0.056) ===")
        t0 = time.perf_counter()
        tals2 = TemporalDetrendedGPUALS(n_users, n_movies, n_factors=320, reg_lambda=0.056, n_epochs=24, patience=3, device="cuda", seed=123)
        vp, tp = tals2.fit_and_predict(
            u_csr.indptr, u_csr.indices, u_resids,
            m_csr.indptr, m_csr.indices, m_resids,
            va.users, va.movies, va.ratings, val_tbias,
            te.users, te.movies, test_tbias, logger=logger,
        )
        dt = time.perf_counter() - t0
        save_preds("E25h_TemporalALS_K320", vp, tp)
        save_history("TemporalALS_K320", tals2.history)
        vr, vm = rmse(va.ratings, vp), mae(va.ratings, vp)
        record_experiment(
            "E25h", "TemporalDetrendedALS_K320", split_tag,
            {"K": 320, "reg_lambda": 0.056, "best_epoch": tals2.best_epoch, "seed": 123},
            vr, vm, dt, history=tals2.history,
            notes="High-rank Temporal-Detrended GPU Batched ALS-WR K=320",
        )
        logger.info("E25h TemporalALS_K320 DONE | val_rmse=%.5f | %.1fs", vr, dt)
        del tals2
        torch.cuda.empty_cache()

    # 3. E27a: GPU Bayesian Probabilistic Matrix Factorization (BPMF, K=64, Gibbs BMA)
    if not preds_exist("E27a_GPU_BPMF_K64"):
        logger.info("=== E27a: GPU BPMF (Salakhutdinov & Mnih ICML 2008, K=64, Gibbs BMA) ===")
        t0 = time.perf_counter()
        bpmf = GPUBPMF(n_users, n_movies, n_factors=64, alpha_obs=2.0, burn_in=10, n_samples=32, device="cuda", seed=42)
        vp, tp = bpmf.fit_and_predict(
            u_csr.indptr, u_csr.indices, u_resids,
            m_csr.indptr, m_csr.indices, m_resids,
            va.users, va.movies, va.ratings, val_tbias,
            te.users, te.movies, test_tbias, logger=logger,
        )
        dt = time.perf_counter() - t0
        save_preds("E27a_GPU_BPMF_K64", vp, tp)
        save_history("GPU_BPMF_K64", bpmf.history)
        vr, vm = rmse(va.ratings, vp), mae(va.ratings, vp)
        record_experiment(
            "E27a", "GPU_BPMF_K64_Temporal", split_tag,
            {"K": 64, "alpha_obs": 2.0, "burn_in": 10, "n_samples": 32},
            vr, vm, dt, history=bpmf.history,
            notes="Salakhutdinov & Mnih ICML 2008 BPMF via exact CUDA Cholesky Gibbs BMA on temporal residuals",
        )
        logger.info("E27a GPU_BPMF_K64 DONE | val_rmse=%.5f | %.1fs", vr, dt)
        del bpmf
        torch.cuda.empty_cache()

    # 4. E27b: GPU BPMF (K=128, Gibbs BMA, seed=123)
    if not preds_exist("E27b_GPU_BPMF_K128"):
        logger.info("=== E27b: GPU BPMF (K=128, Gibbs BMA, seed=123) ===")
        t0 = time.perf_counter()
        bpmf2 = GPUBPMF(n_users, n_movies, n_factors=128, alpha_obs=2.0, burn_in=10, n_samples=30, device="cuda", seed=123)
        vp, tp = bpmf2.fit_and_predict(
            u_csr.indptr, u_csr.indices, u_resids,
            m_csr.indptr, m_csr.indices, m_resids,
            va.users, va.movies, va.ratings, val_tbias,
            te.users, te.movies, test_tbias, logger=logger,
        )
        dt = time.perf_counter() - t0
        save_preds("E27b_GPU_BPMF_K128", vp, tp)
        save_history("GPU_BPMF_K128", bpmf2.history)
        vr, vm = rmse(va.ratings, vp), mae(va.ratings, vp)
        record_experiment(
            "E27b", "GPU_BPMF_K128_Temporal", split_tag,
            {"K": 128, "alpha_obs": 2.0, "burn_in": 10, "n_samples": 30, "seed": 123},
            vr, vm, dt, history=bpmf2.history,
            notes="High-rank Bayesian PMF K=128 exact CUDA Gibbs Sampling BMA",
        )
        logger.info("E27b GPU_BPMF_K128 DONE | val_rmse=%.5f | %.1fs", vr, dt)
        del bpmf2
        torch.cuda.empty_cache()

    del u_resids, m_resids
    gc.collect()

    # 5. E24e: Movie-Mean Sparse I-AutoRec (H=256, strong reg) on RTX 3090
    if not preds_exist("E24e_SparseIAutoRec_H256"):
        logger.info("=== E24e: Sparse I-AutoRec (H=256, movie-mean centered, RTX 3090) ===")
        t0 = time.perf_counter()
        ia = SparseIAutoRecTrainer(
            n_users=n_users, n_movies=n_movies, hidden_dim=256, dropout=0.50,
            lr=0.0012, weight_decay=4e-3, batch_movies=128, max_ratings_per_batch=800_000,
            n_epochs=14, patience=3, input_mask_prob=0.35, device="cuda", seed=77,
        ).fit(m_csr.indptr, m_csr.indices, m_csr.ratings, va.users, va.movies, va.ratings, ckpt_dir / "E24e_SparseIAutoRec_H256.pt", logger)
        vp = ia.predict(va.users, va.movies, m_csr.indptr, m_csr.indices, m_csr.ratings)
        tp = ia.predict(te.users, te.movies, m_csr.indptr, m_csr.indices, m_csr.ratings)
        dt = time.perf_counter() - t0
        save_preds("E24e_SparseIAutoRec_H256", vp, tp)
        save_history("SparseIAutoRec_H256", ia.history)
        vr, vm = rmse(va.ratings, vp), mae(va.ratings, vp)
        record_experiment(
            "E24e", "SparseIAutoRec_H256", split_tag,
            {"H": 256, "dropout": 0.50, "mask": 0.35, "wd": 0.004, "best_epoch": ia.best_epoch},
            vr, vm, dt, history=ia.history,
            notes="Full RTX 3090 Sparse I-AutoRec H=256 (unlocked from laptop 4GB H=96 cap)",
        )
        logger.info("E24e SparseIAutoRec_H256 DONE | val_rmse=%.5f | %.1fs", vr, dt)
        del ia
        torch.cuda.empty_cache()

    del m_csr
    gc.collect()

    # 6. E26b: Strongly Regularized Deep Temporal FM (K=192, wd=0.025, lr=0.0012)
    if not preds_exist("E26b_DeepTemporalFM_K192_StrongReg"):
        logger.info("=== E26b: Strong-Reg Deep Temporal FM (K=192, wd=0.025, lr=0.0012) ===")
        tr = load_split("train")
        t0 = time.perf_counter()
        dtfm = GPUTemporalDeepFMTrainer(
            n_users=n_users, n_movies=n_movies, n_bins=45, k_dim=192, mlp_dim=256,
            dropout=0.45, lr=0.0012, weight_decay=0.025, batch_size=262_144,
            n_epochs=14, patience=3, device="cuda", seed=123,
        )
        vp, tp = dtfm.fit_and_predict(
            tr.users, tr.movies, tr.ratings, tr.days,
            u_csr.indptr, u_csr.days,
            va.users, va.movies, va.ratings, va.days,
            te.users, te.movies, te.days,
            ckpt_dir / "E26b_DeepTemporalFM_K192_StrongReg.pt", logger,
        )
        dt = time.perf_counter() - t0
        save_preds("E26b_DeepTemporalFM_K192_StrongReg", vp, tp)
        save_history("DeepTemporalFM_K192_StrongReg", dtfm.history)
        vr, vm = rmse(va.ratings, vp), mae(va.ratings, vp)
        record_experiment(
            "E26b", "DeepTemporalFM_K192_StrongReg", split_tag,
            {"K": 192, "wd": 0.025, "dropout": 0.45, "lr": 0.0012, "best_epoch": dtfm.best_epoch},
            vr, vm, dt, history=dtfm.history,
            notes="Round-3 strong-reg Deep Temporal FM fixing E26a Ep-3 overfitting",
        )
        logger.info("E26b DeepTemporalFM_K192_StrongReg DONE | val_rmse=%.5f | %.1fs", vr, dt)
        del dtfm, tr
        gc.collect()
        torch.cuda.empty_cache()

    logger.info("ROUND-3 GPU SUITE COMPLETE!")


if __name__ == "__main__":
    run_round3_gpu()
