"""Phase 4b: Hypothesis-Driven Refinement (Regularization Sweep & High-Capacity TimeSVD++).

Experimental findings:
- E11a (K=128, reg_f=0.0123) -> val_rmse=0.89560
- E11b (K=128, reg_f=0.0141, b45) -> val_rmse=0.89501
- E11c (K=200, reg_f=0.038) -> val_rmse~0.906 at Ep 16 (over-regularized / underfitting)
- Therefore optimal regularization lies in [0.015, 0.020].
- E11d tests K=200 with sweet-spot reg_f=0.018, n_bins=45, lr_f=0.0085.
- E12b tests stronger regularization on Sparse I-AutoRec to prevent Ep-3 overfitting.
"""

from __future__ import annotations

import gc
import json
import time

import numpy as np
import torch

from src.evaluation.metrics import mae, rmse
from src.models.deep_models import SparseIAutoRecTrainer
from src.models.mf_numba import TimeSVDPlusPlus, _shuffle_within_users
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
    p.write_text(json.dumps(histories, indent=2), encoding="utf-8")


def run_refinement() -> None:
    set_global_seed(42)
    logger = get_logger("phase4b_refinement", PROJECT_ROOT / "logs/phase4b_refinement.log")
    meta = load_metadata()
    n_users, n_movies = meta["n_users"], meta["n_movies"]
    split_tag = meta["split_protocol"]
    ckpt_dir = PROJECT_ROOT / "checkpoints"

    va = load_split("val")
    te = load_split("test")
    u_csr = load_train_user_csr()
    u_movies_shuf, u_ratings_shuf, u_days_shuf = _shuffle_within_users(
        u_csr.indptr, u_csr.indices, u_csr.ratings, u_csr.days, seed=77
    )
    u_indptr = u_csr.indptr
    del u_csr
    gc.collect()

    histories_path = PROJECT_ROOT / "results/training_histories.json"
    histories = json.loads(histories_path.read_text(encoding="utf-8")) if histories_path.exists() else {}

    # E11c: Evaluate already-trained checkpoint (K=200, reg_f=0.038 — demonstrates over-regularization)
    e11c_ckpt = ckpt_dir / "E11c_TimeSVDpp_K200_Reg038.npz"
    if not preds_exist("E11c_TimeSVDpp_K200_Reg038") and e11c_ckpt.exists():
        logger.info("=== E11c: Loading saved checkpoint (K=200, reg_f=0.038, Ep 16) ===")
        m = TimeSVDPlusPlus(n_users, n_movies, n_factors=200, n_bins=30)
        m.load(e11c_ckpt)
        vp = m.predict(va.users, va.movies, va.days, u_indptr, u_movies_shuf)
        tp = m.predict(te.users, te.movies, te.days, u_indptr, u_movies_shuf)
        save_preds("E11c_TimeSVDpp_K200_Reg038", vp, tp)
        vr, vm = rmse(va.ratings, vp), mae(va.ratings, vp)
        record_experiment(
            "E11c", "TimeSVD++_K200_Reg038", split_tag,
            {"K": 200, "reg_f": 0.038, "lr_f": 0.0065, "n_bins": 30, "stopped_epoch": 16},
            vr, vm, 540.0,
            notes="Ablation/negative test: reg_f=0.038 over-regularizes K=200 (worse than reg_f=0.014-0.022)",
        )
        logger.info("E11c TimeSVD++(K=200, reg_f=0.038) | val_rmse=%.5f | val_mae=%.5f", vr, vm)
        del m
        gc.collect()

    # E11d: Sweet-spot High-Capacity TimeSVD++ (K=200, reg_f=0.018, lr_f=0.0085, n_bins=45, seed=99)
    if not preds_exist("E11d_TimeSVDpp_K200_Reg018"):
        logger.info("=== E11d: Training Sweet-Spot TimeSVD++ (K=200, reg_f=0.018, n_bins=45, seed=99) ===")
        t0 = time.perf_counter()
        m = TimeSVDPlusPlus(
            n_users, n_movies, n_factors=200, n_bins=45, beta=0.4,
            lr_b=0.007, lr_alpha=0.000035, lr_but=0.0055,
            lr_f=0.0085, lr_y=0.0085,
            reg_b=0.008, reg_alpha=0.06, reg_but=0.007,
            reg_f=0.018, reg_y=0.018,
            lr_decay=0.91, n_epochs=24, patience=3, seed=99,
        ).fit(
            u_indptr, u_movies_shuf, u_ratings_shuf, u_days_shuf,
            va.users, va.movies, va.ratings, va.days,
            ckpt_dir / "E11d_TimeSVDpp_K200_Reg018.npz", logger,
        )
        vp = m.predict(va.users, va.movies, va.days, u_indptr, u_movies_shuf)
        tp = m.predict(te.users, te.movies, te.days, u_indptr, u_movies_shuf)
        dt = time.perf_counter() - t0
        save_preds("E11d_TimeSVDpp_K200_Reg018", vp, tp)
        histories["TimeSVD++_K200_Reg018"] = m.history
        _save_histories(histories)
        record_experiment(
            "E11d", "TimeSVD++_K200_Reg018", split_tag,
            {"K": 200, "reg_f": 0.018, "lr_f": 0.0085, "n_bins": 45, "seed": 99, "best_epoch": m.best_epoch},
            rmse(va.ratings, vp), mae(va.ratings, vp), dt, history=m.history,
            notes="Phase 4b Sweet-spot high-capacity TimeSVD++ K=200 (reg_f=0.018, 45 temporal bins)",
        )
        del m
        gc.collect()

    del u_movies_shuf, u_ratings_shuf, u_days_shuf
    gc.collect()

    # E12b: Refined Sparse I-AutoRec (stronger regularization & slower LR to prevent Ep3 overfitting)
    if not preds_exist("E12b_SparseIAutoRec_H96_HighReg"):
        m_csr = load_train_movie_csr()
        logger.info("=== E12b: Training Refined Sparse I-AutoRec (H=96, HighReg, GPU) ===")
        t0 = time.perf_counter()
        ia = SparseIAutoRecTrainer(
            n_users=n_users, n_movies=n_movies, hidden_dim=96, dropout=0.45,
            lr=0.0015, weight_decay=2e-3, batch_movies=64, max_ratings_per_batch=240_000,
            n_epochs=10, patience=2, input_mask_prob=0.30, device="cuda", seed=99,
        ).fit(
            m_csr.indptr, m_csr.indices, m_csr.ratings,
            va.users, va.movies, va.ratings,
            ckpt_dir / "E12b_SparseIAutoRec_H96_HighReg.pt", logger,
        )
        vp = ia.predict(va.users, va.movies, m_csr.indptr, m_csr.indices, m_csr.ratings)
        tp = ia.predict(te.users, te.movies, m_csr.indptr, m_csr.indices, m_csr.ratings)
        dt = time.perf_counter() - t0
        save_preds("E12b_SparseIAutoRec_H96_HighReg", vp, tp)
        histories["SparseIAutoRec_H96_HighReg"] = ia.history
        _save_histories(histories)
        record_experiment(
            "E12b", "SparseIAutoRec_H96_HighReg", split_tag,
            {"hidden_dim": 96, "dropout": 0.45, "input_mask": 0.30, "lr": 0.0015, "wd": 0.002, "best_epoch": ia.best_epoch},
            rmse(va.ratings, vp), mae(va.ratings, vp), dt, history=ia.history,
            notes="Phase 4b Regularized Sparse I-AutoRec addressing epoch-3 overfitting",
        )
        del ia, m_csr
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    logger.info("Phase 4b Refinement COMPLETE!")


if __name__ == "__main__":
    run_refinement()
