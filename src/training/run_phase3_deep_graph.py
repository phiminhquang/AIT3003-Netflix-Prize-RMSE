"""Phase 3 (Part 2): Deep Learning Models on NVIDIA RTX 3050 (4 GB VRAM) + Graph Explicit Model."""

from __future__ import annotations

import gc
import json
import time

import numpy as np
import torch

from src.evaluation.metrics import mae, rmse
from src.models.deep_models import (
    DeepUserAutoencoderTrainer,
    SparseIAutoRecTrainer,
    TemporalNeuMFTrainer,
)
from src.models.graph_model import ExplicitLightGCN
from src.models.mf_numba import _shuffle_within_users
from src.preprocessing.dataset_loader import (
    load_metadata,
    load_split,
    load_train_movie_csr,
    load_train_user_csr,
)
from src.utils.tracking import PROJECT_ROOT, get_logger, record_experiment, set_global_seed


def preds_exist(name: str) -> bool:
    pred_dir = PROJECT_ROOT / "results/predictions"
    return (pred_dir / f"{name}_val.npy").exists() and (pred_dir / f"{name}_test.npy").exists()


def save_preds(name: str, val_p: np.ndarray, test_p: np.ndarray) -> None:
    pred_dir = PROJECT_ROOT / "results/predictions"
    pred_dir.mkdir(parents=True, exist_ok=True)
    np.save(pred_dir / f"{name}_val.npy", val_p.astype(np.float32))
    np.save(pred_dir / f"{name}_test.npy", test_p.astype(np.float32))


def _save_histories(histories: dict) -> None:
    p = PROJECT_ROOT / "results/training_histories.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(histories, indent=2), encoding="utf-8")


def run_deep_and_graph() -> None:
    set_global_seed(42)
    logger = get_logger("phase3_deep_graph", PROJECT_ROOT / "logs/phase3_deep_graph.log")
    meta = load_metadata()
    n_users, n_movies = meta["n_users"], meta["n_movies"]
    split_tag = meta["split_protocol"]
    ckpt_dir = PROJECT_ROOT / "checkpoints"

    logger.info(
        "CUDA available=%s | Device=%s",
        torch.cuda.is_available(),
        torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
    )

    va = load_split("val")
    te = load_split("test")
    u_csr = load_train_user_csr()
    m_csr = load_train_movie_csr()

    histories_path = PROJECT_ROOT / "results/training_histories.json"
    histories = json.loads(histories_path.read_text(encoding="utf-8")) if histories_path.exists() else {}

    # E12: Sparse Observed-Only I-AutoRec (H=96, dynamic rating-budget batching <= 240K -> ~1.6 GB VRAM)
    if not preds_exist("E12_SparseIAutoRec_H96"):
        logger.info("=== E12: Training Sparse I-AutoRec (H=96, dynamic batch <=240K) on RTX 3050 GPU ===")
        t0 = time.perf_counter()
        iautorec = SparseIAutoRecTrainer(
            n_users=n_users, n_movies=n_movies, hidden_dim=96, dropout=0.25,
            lr=0.004, weight_decay=1e-4, batch_movies=64, max_ratings_per_batch=240_000,
            n_epochs=16, patience=3, input_mask_prob=0.15, device="cuda", seed=42,
        ).fit(
            m_csr.indptr, m_csr.indices, m_csr.ratings,
            va.users, va.movies, va.ratings, ckpt_dir / "E12_SparseIAutoRec_H96.pt", logger,
        )
        vp = iautorec.predict(va.users, va.movies, m_csr.indptr, m_csr.indices, m_csr.ratings)
        tp = iautorec.predict(te.users, te.movies, m_csr.indptr, m_csr.indices, m_csr.ratings)
        dt = time.perf_counter() - t0
        save_preds("E12_SparseIAutoRec_H96", vp, tp)
        histories["SparseIAutoRec_H96"] = iautorec.history
        _save_histories(histories)
        record_experiment(
            "E12", "SparseIAutoRec_H96", split_tag,
            {"hidden_dim": 96, "dropout": 0.25, "input_mask": 0.15, "lr": 0.004, "max_ratings_batch": 240000, "best_epoch": iautorec.best_epoch},
            rmse(va.ratings, vp), mae(va.ratings, vp), dt, history=iautorec.history,
            notes="Group 3 Exact Sparse Masked Item-AutoRec on RTX 3050 CUDA AMP (VRAM-optimized H=96)",
        )
        del iautorec
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # E13: Deep User Denoising Autoencoder (NVIDIA DeepRec / SELU) on RTX 3050 CUDA (< 300 MB VRAM)
    if not preds_exist("E13_DeepUserDAE"):
        logger.info("=== E13: Training Deep User Denoising Autoencoder (384-256) on RTX 3050 GPU ===")
        t0 = time.perf_counter()
        udae = DeepUserAutoencoderTrainer(
            n_users=n_users, n_movies=n_movies, h1=384, h2=256, dropout=0.45,
            input_mask_prob=0.25, lr=0.0025, weight_decay=2e-4, batch_users=512,
            n_epochs=16, patience=3, device="cuda", seed=42,
        ).fit(
            u_csr.indptr, u_csr.indices, u_csr.ratings,
            va.users, va.movies, va.ratings, ckpt_dir / "E13_DeepUserDAE.pt", logger,
        )
        vp = udae.predict(va.users, va.movies, u_csr.indptr, u_csr.indices, u_csr.ratings)
        tp = udae.predict(te.users, te.movies, u_csr.indptr, u_csr.indices, u_csr.ratings)
        dt = time.perf_counter() - t0
        save_preds("E13_DeepUserDAE", vp, tp)
        histories["DeepUserDAE_384_256"] = udae.history
        _save_histories(histories)
        record_experiment(
            "E13", "DeepUserDAE_384_256", split_tag,
            {"h1": 384, "h2": 256, "dropout": 0.45, "input_mask": 0.25, "lr": 0.0025, "best_epoch": udae.best_epoch},
            rmse(va.ratings, vp), mae(va.ratings, vp), dt, history=udae.history,
            notes="Group 3 Deep SELU User Denoising Autoencoder on RTX 3050 CUDA AMP",
        )
        del udae
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # E14: Temporal NeuMF (NCF + Temporal Context) on RTX 3050 CUDA (< 900 MB VRAM)
    if not preds_exist("E14_TemporalNeuMF"):
        logger.info("=== E14: Training TemporalNeuMF on RTX 3050 GPU ===")
        tr = load_split("train")
        t0 = time.perf_counter()
        neumf = TemporalNeuMFTrainer(
            n_users=n_users, n_movies=n_movies, n_time_bins=30, gmf_dim=48, mlp_dim=32,
            lr=0.003, weight_decay=5e-5, batch_size=65536, n_epochs=8, patience=2,
            device="cuda", seed=42,
        ).fit(
            tr.users, tr.movies, tr.ratings, tr.days,
            va.users, va.movies, va.ratings, va.days, ckpt_dir / "E14_TemporalNeuMF.pt", logger,
        )
        vp = neumf.predict(va.users, va.movies, va.days)
        tp = neumf.predict(te.users, te.movies, te.days)
        dt = time.perf_counter() - t0
        save_preds("E14_TemporalNeuMF", vp, tp)
        histories["TemporalNeuMF"] = neumf.history
        _save_histories(histories)
        record_experiment(
            "E14", "TemporalNeuMF", split_tag,
            {"gmf_dim": 48, "mlp_dim": 32, "batch_size": 65536, "lr": 0.003, "best_epoch": neumf.best_epoch},
            rmse(va.ratings, vp), mae(va.ratings, vp), dt, history=neumf.history,
            notes="Group 3 Neural Collaborative Filtering + Temporal Context on RTX 3050 CUDA",
        )
        del neumf, tr
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # E15: Explicit LightGCN (Group 4 Graph-based Explicit Rating Model, 12-core parallel)
    if not preds_exist("E15_ExplicitLightGCN"):
        logger.info("=== E15: Training ExplicitLightGCN (K=48, L=2) ===")
        u_movies_shuf, u_ratings_shuf, _ = _shuffle_within_users(
            u_csr.indptr, u_csr.indices, u_csr.ratings, u_csr.days, seed=42
        )
        t0 = time.perf_counter()
        lgcn = ExplicitLightGCN(
            n_users=n_users, n_movies=n_movies, n_factors=48, n_layers=2, alpha_graph=0.35,
            lr=0.008, reg_b=0.008, reg_f=0.025, lr_decay=0.92, n_epochs=16, patience=3, seed=42,
        ).fit(
            u_csr.indptr, u_movies_shuf, u_ratings_shuf, m_csr.indptr, m_csr.indices,
            va.users, va.movies, va.ratings, ckpt_dir / "E15_ExplicitLightGCN.npz", logger,
        )
        vp = lgcn.predict(va.users, va.movies)
        tp = lgcn.predict(te.users, te.movies)
        dt = time.perf_counter() - t0
        save_preds("E15_ExplicitLightGCN", vp, tp)
        histories["ExplicitLightGCN_K48_L2"] = lgcn.history
        _save_histories(histories)
        record_experiment(
            "E15", "ExplicitLightGCN_K48_L2", split_tag,
            {"K": 48, "layers": 2, "alpha_graph": 0.35, "best_epoch": lgcn.best_epoch},
            rmse(va.ratings, vp), mae(va.ratings, vp), dt, history=lgcn.history,
            notes="Group 4 2-layer Bipartite Graph Convolution adapted for explicit MSE rating",
        )
        del lgcn

    logger.info("Phase 3 (Deep Learning & Graph) COMPLETE!")


if __name__ == "__main__":
    run_deep_and_graph()
