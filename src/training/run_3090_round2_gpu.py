"""Round-2 High-Accuracy GPU Suite on RTX 3090 (hypothesis-driven improvements over Round 1).

1. E23c / E23d: Salakhutdinov Conditional Softmax RBM (H=200, H=300) with per-movie count
   gradient normalization (fixes Round-1 underfitting from batch_users=512 scaling).
2. E25d / E25e / E25f: GPU Batched ALS-WR at Zhou et al. (2008) sweet-spot reg (0.052-0.058),
   high rank K=128 / K=256 / K=400, 25-28 epochs.
3. E24c / E24d: Strongly Regularized Residual I-AutoRec (H=192, H=320, wd=0.018, drop=0.55)
   addressing Epoch-3 overfitting observed in H=512/H=768.
4. E26a: Deep Temporal Factorization Machine (Wide&Deep + Temporal Dynamics, K=128) on RTX 3090.
"""

from __future__ import annotations

import gc
import time

import numpy as np
import torch

from src.evaluation.metrics import mae, rmse
from src.models.deep_3090 import ResidualIAutoRec3090
from src.models.gpu_als_knn import GPUBatchedALSWR
from src.models.gpu_deep_temporal_fm import GPUTemporalDeepFMTrainer
from src.models.rbm_salakhutdinov import SalakhutdinovCondRBM
from src.preprocessing.dataset_loader import (
    load_metadata,
    load_split,
    load_query,
    load_train_movie_csr,
    load_train_user_csr,
)
from src.training.run_3090_suite import preds_exist, save_history, save_preds
from src.utils.tracking import PROJECT_ROOT, get_logger, record_experiment, set_global_seed


def run_round2_gpu() -> None:
    set_global_seed(42)
    logger = get_logger("rtx3090_round2_gpu", PROJECT_ROOT / "logs/train_gpu_r2.log")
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

    # 1. E23c: Salakhutdinov Conditional Softmax RBM (H=200, per-movie norm)
    if not preds_exist("E23c_SalakhutdinovRBM_H200"):
        logger.info("=== E23c: Salakhutdinov CondSoftmax RBM (H=200, per-movie count norm) ===")
        t0 = time.perf_counter()
        rbm = SalakhutdinovCondRBM(
            n_users=n_users, n_movies=n_movies, n_hidden=200,
            lr_w=0.045, lr_bv=0.06, lr_bh=0.04, lr_d=0.015,
            weight_decay=0.0005, batch_users=256, n_epochs=36, patience=5, device="cuda", seed=777,
        ).fit(u_csr.indptr, u_csr.indices, u_csr.ratings, va.users, va.movies, va.ratings, ckpt_dir / "E23c_SalakhutdinovRBM_H200.pt", logger)
        vp, vprobs = rbm.predict_with_probs(va.users, va.movies, u_csr.indptr, u_csr.indices, u_csr.ratings)
        tp, tprobs = rbm.predict_with_probs(te.users, te.movies, u_csr.indptr, u_csr.indices, u_csr.ratings)
        dt = time.perf_counter() - t0
        save_preds("E23c_SalakhutdinovRBM_H200", vp, tp)
        np.save(pdir / "E23c_SalakhutdinovRBM_H200_val_probs.npy", vprobs)
        np.save(pdir / "E23c_SalakhutdinovRBM_H200_test_probs.npy", tprobs)
        save_history("SalakhutdinovRBM_H200", rbm.history)
        vr, vm = rmse(va.ratings, vp), mae(va.ratings, vp)
        record_experiment(
            "E23c", "SalakhutdinovRBM_H200", split_tag,
            {"H": 200, "per_movie_norm": True, "lr_w": 0.045, "best_epoch": rbm.best_epoch},
            vr, vm, dt, history=rbm.history,
            notes="Round-2 hypothesis fix: per-movie gradient normalization (Salakhutdinov ICML 2007)",
        )
        logger.info("E23c SalakhutdinovRBM_H200 DONE | val_rmse=%.5f | %.1fs", vr, dt)
        del rbm
        torch.cuda.empty_cache()

    # 2. E23d: Salakhutdinov Conditional Softmax RBM (H=300, seed=2026)
    if not preds_exist("E23d_SalakhutdinovRBM_H300"):
        logger.info("=== E23d: Salakhutdinov CondSoftmax RBM (H=300, per-movie count norm) ===")
        t0 = time.perf_counter()
        rbm2 = SalakhutdinovCondRBM(
            n_users=n_users, n_movies=n_movies, n_hidden=300,
            lr_w=0.04, lr_bv=0.055, lr_bh=0.035, lr_d=0.012,
            weight_decay=0.0006, batch_users=256, n_epochs=36, patience=5, device="cuda", seed=2026,
        ).fit(u_csr.indptr, u_csr.indices, u_csr.ratings, va.users, va.movies, va.ratings, ckpt_dir / "E23d_SalakhutdinovRBM_H300.pt", logger)
        vp, vprobs = rbm2.predict_with_probs(va.users, va.movies, u_csr.indptr, u_csr.indices, u_csr.ratings)
        tp, tprobs = rbm2.predict_with_probs(te.users, te.movies, u_csr.indptr, u_csr.indices, u_csr.ratings)
        dt = time.perf_counter() - t0
        save_preds("E23d_SalakhutdinovRBM_H300", vp, tp)
        np.save(pdir / "E23d_SalakhutdinovRBM_H300_val_probs.npy", vprobs)
        np.save(pdir / "E23d_SalakhutdinovRBM_H300_test_probs.npy", tprobs)
        save_history("SalakhutdinovRBM_H300", rbm2.history)
        vr, vm = rmse(va.ratings, vp), mae(va.ratings, vp)
        record_experiment(
            "E23d", "SalakhutdinovRBM_H300", split_tag,
            {"H": 300, "per_movie_norm": True, "lr_w": 0.04, "best_epoch": rbm2.best_epoch, "seed": 2026},
            vr, vm, dt, history=rbm2.history,
            notes="High-capacity Salakhutdinov Conditional Softmax RBM H=300",
        )
        logger.info("E23d SalakhutdinovRBM_H300 DONE | val_rmse=%.5f | %.1fs", vr, dt)
        del rbm2
        torch.cuda.empty_cache()

    # 3. Sweet-spot High-Rank GPU ALS-WR (Zhou et al. 2008: reg_lambda ~ 0.052-0.058, 25-28 epochs)
    m_csr = load_train_movie_csr()
    for eid, key, k_dim, reg_l, n_ep, sd in [
        ("E25d", "E25d_GPU_ALS_K128_Reg052", 128, 0.052, 28, 77),
        ("E25e", "E25e_GPU_ALS_K256_Reg055", 256, 0.055, 28, 99),
        ("E25f", "E25f_GPU_ALS_K400_Reg058", 400, 0.058, 25, 2026),
    ]:
        if not preds_exist(key):
            logger.info("=== %s: GPU Batched ALS-WR (K=%d, reg=%.3f, %d epochs) ===", eid, k_dim, reg_l, n_ep)
            t0 = time.perf_counter()
            als = GPUBatchedALSWR(
                n_users, n_movies, n_factors=k_dim, reg_lambda=reg_l, n_epochs=n_ep, patience=3, device="cuda", seed=sd,
            ).fit(
                u_csr.indptr, u_csr.indices, u_csr.ratings,
                m_csr.indptr, m_csr.indices, m_csr.ratings,
                va.users, va.movies, va.ratings, ckpt_dir / f"{key}.npz", logger,
            )
            vp, tp = als.predict(va.users, va.movies), als.predict(te.users, te.movies)
            dt = time.perf_counter() - t0
            save_preds(key, vp, tp)
            save_history(key, als.history)
            vr, vm = rmse(va.ratings, vp), mae(va.ratings, vp)
            record_experiment(
                eid, key, split_tag,
                {"K": k_dim, "reg_lambda": reg_l, "best_epoch": als.best_epoch, "seed": sd},
                vr, vm, dt, history=als.history,
                notes="Round-2 Zhou et al. 2008 sweet-spot reg GPU ALS-WR",
            )
            logger.info("%s DONE | val_rmse=%.5f | %.1fs", key, vr, dt)
            del als
            torch.cuda.empty_cache()

    # 4. Strongly Regularized Residual I-AutoRec (fixing Ep-3 overfitting in E24a/b)
    for eid, key, h_dim, drop, mask_p, wd, lr, sd in [
        ("E24c", "E24c_IAutoRec_H192_StrongReg", 192, 0.55, 0.35, 0.015, 0.0012, 77),
        ("E24d", "E24d_IAutoRec_H320_StrongReg", 320, 0.58, 0.38, 0.022, 0.0010, 99),
    ]:
        if not preds_exist(key):
            logger.info("=== %s: StrongReg Residual I-AutoRec (H=%d, wd=%.3f, drop=%.2f) ===", eid, h_dim, wd, drop)
            t0 = time.perf_counter()
            ia = ResidualIAutoRec3090(
                n_users=n_users, n_movies=n_movies, mu=mu, b_u=b_u, b_i=b_i,
                hidden_dim=h_dim, dropout=drop, input_mask_prob=mask_p,
                lr=lr, weight_decay=wd, batch_movies=128, max_ratings_per_batch=800_000,
                n_epochs=16, patience=3, device="cuda", seed=sd,
            ).fit(m_csr.indptr, m_csr.indices, m_csr.ratings, va.users, va.movies, va.ratings, ckpt_dir / f"{key}.pt", logger)
            vp = ia.predict(va.users, va.movies, m_csr.indptr, m_csr.indices, m_csr.ratings)
            tp = ia.predict(te.users, te.movies, m_csr.indptr, m_csr.indices, m_csr.ratings)
            dt = time.perf_counter() - t0
            save_preds(key, vp, tp)
            save_history(key, ia.history)
            vr, vm = rmse(va.ratings, vp), mae(va.ratings, vp)
            record_experiment(
                eid, key, split_tag,
                {"H": h_dim, "wd": wd, "dropout": drop, "mask": mask_p, "lr": lr, "best_epoch": ia.best_epoch},
                vr, vm, dt, history=ia.history,
                notes="Round-2 strong-regularization I-AutoRec addressing Ep-3 overfit",
            )
            logger.info("%s DONE | val_rmse=%.5f | %.1fs", key, vr, dt)
            del ia
            torch.cuda.empty_cache()

    del m_csr
    gc.collect()

    # 5. E26a: Deep Temporal Factorization Machine (Wide&Deep + Temporal Context) on RTX 3090
    if not preds_exist("E26a_DeepTemporalFM_K128"):
        logger.info("=== E26a: Training Deep Temporal Factorization Machine (K=128, RTX 3090) ===")
        tr = load_split("train")
        t0 = time.perf_counter()
        dtfm = GPUTemporalDeepFMTrainer(
            n_users=n_users, n_movies=n_movies, n_bins=45, k_dim=128, mlp_dim=256,
            dropout=0.30, lr=0.0028, weight_decay=3e-4, batch_size=262_144,
            n_epochs=12, patience=3, device="cuda", seed=42,
        )
        vp, tp = dtfm.fit_and_predict(
            tr.users, tr.movies, tr.ratings, tr.days,
            u_csr.indptr, u_csr.days,
            va.users, va.movies, va.ratings, va.days,
            te.users, te.movies, te.days,
            ckpt_dir / "E26a_DeepTemporalFM_K128.pt", logger,
        )
        dt = time.perf_counter() - t0
        save_preds("E26a_DeepTemporalFM_K128", vp, tp)
        save_history("DeepTemporalFM_K128", dtfm.history)
        vr, vm = rmse(va.ratings, vp), mae(va.ratings, vp)
        record_experiment(
            "E26a", "DeepTemporalFM_K128", split_tag,
            {"K": 128, "mlp": "256-128", "n_bins": 45, "best_epoch": dtfm.best_epoch},
            vr, vm, dt, history=dtfm.history,
            notes="Modern Wide&Deep Temporal Factorization Machine (RTX 3090)",
        )
        logger.info("E26a DeepTemporalFM DONE | val_rmse=%.5f | %.1fs", vr, dt)
        del dtfm, tr
        gc.collect()
        torch.cuda.empty_cache()

    logger.info("ROUND-2 GPU SUITE COMPLETE!")


if __name__ == "__main__":
    run_round2_gpu()
