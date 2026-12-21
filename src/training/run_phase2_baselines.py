"""Phase 2: Train and evaluate Group 1 Baseline Models on the full Netflix Prize dataset."""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix
from sklearn.decomposition import TruncatedSVD

from src.evaluation.metrics import clip_predictions, mae, rmse
from src.models.baselines import (
    BaselineBiasModel,
    GlobalMeanModel,
    MovieMeanModel,
    UserMeanModel,
    _build_item_similarity_from_factors,
    _compute_item_knn_predictions,
)
from src.preprocessing.dataset_loader import load_metadata, load_split, load_train_user_csr
from src.utils.tracking import PROJECT_ROOT, get_logger, record_experiment, set_global_seed


def save_preds(name: str, val_p: np.ndarray, test_p: np.ndarray) -> None:
    pred_dir = PROJECT_ROOT / "results/predictions"
    pred_dir.mkdir(parents=True, exist_ok=True)
    np.save(pred_dir / f"{name}_val.npy", val_p.astype(np.float32))
    np.save(pred_dir / f"{name}_test.npy", test_p.astype(np.float32))


def run_phase2() -> None:
    set_global_seed(42)
    logger = get_logger("phase2_baselines", PROJECT_ROOT / "logs/phase2_baselines.log")
    meta = load_metadata()
    n_users, n_movies = meta["n_users"], meta["n_movies"]
    split_tag = meta["split_protocol"]

    logger.info("Loading train/val/test splits (N_train=%d, N_val=%d)...", meta["train_ratings"], meta["val_ratings"])
    tr = load_split("train")
    va = load_split("val")
    te = load_split("test")
    u_csr = load_train_user_csr()

    histories_path = PROJECT_ROOT / "results/training_histories.json"
    histories = json.loads(histories_path.read_text(encoding="utf-8")) if histories_path.exists() else {}

    # E01: Global Mean
    t0 = time.perf_counter()
    m1 = GlobalMeanModel().fit(tr.ratings)
    vp = m1.predict(len(va.ratings))
    tp = m1.predict(len(te.ratings))
    dt = time.perf_counter() - t0
    v_rmse, v_mae = rmse(va.ratings, vp), mae(va.ratings, vp)
    save_preds("E01_GlobalMean", vp, tp)
    record_experiment("E01", "GlobalMean", split_tag, {"mu": round(m1.mu, 5)}, v_rmse, v_mae, dt, notes="Group 1 baseline")
    logger.info("E01 GlobalMean | val_rmse=%.5f | val_mae=%.5f | %.2fs", v_rmse, v_mae, dt)

    # E02: Movie Mean (regularized)
    t0 = time.perf_counter()
    m2 = MovieMeanModel(n_movies, reg=10.0).fit(tr.movies, tr.ratings)
    vp = m2.predict(va.movies)
    tp = m2.predict(te.movies)
    dt = time.perf_counter() - t0
    v_rmse, v_mae = rmse(va.ratings, vp), mae(va.ratings, vp)
    save_preds("E02_MovieMean", vp, tp)
    record_experiment("E02", "MovieMean_Reg", split_tag, {"reg": 10.0}, v_rmse, v_mae, dt, notes="Group 1 regularized item mean")
    logger.info("E02 MovieMean  | val_rmse=%.5f | val_mae=%.5f | %.2fs", v_rmse, v_mae, dt)

    # E03: User Mean (regularized)
    t0 = time.perf_counter()
    m3 = UserMeanModel(n_users, reg=10.0).fit(tr.users, tr.ratings)
    vp = m3.predict(va.users)
    tp = m3.predict(te.users)
    dt = time.perf_counter() - t0
    v_rmse, v_mae = rmse(va.ratings, vp), mae(va.ratings, vp)
    save_preds("E03_UserMean", vp, tp)
    record_experiment("E03", "UserMean_Reg", split_tag, {"reg": 10.0}, v_rmse, v_mae, dt, notes="Group 1 regularized user mean")
    logger.info("E03 UserMean   | val_rmse=%.5f | val_mae=%.5f | %.2fs", v_rmse, v_mae, dt)

    # E04: Alternating Regularized User+Movie Bias (Koren 2009 Baseline)
    t0 = time.perf_counter()
    m4 = BaselineBiasModel(n_users, n_movies, reg_u=12.0, reg_i=25.0, n_iters=12).fit(
        tr.users, tr.movies, tr.ratings, va.users, va.movies, va.ratings
    )
    vp = m4.predict(va.users, va.movies)
    tp = m4.predict(te.users, te.movies)
    dt = time.perf_counter() - t0
    v_rmse, v_mae = rmse(va.ratings, vp), mae(va.ratings, vp)
    save_preds("E04_BaselineBias", vp, tp)
    histories["BaselineBias_ALS"] = m4.history
    record_experiment(
        "E04", "BaselineBias_ALS", split_tag,
        {"reg_u": 12.0, "reg_i": 25.0, "n_iters": 12},
        v_rmse, v_mae, dt, history=m4.history,
        notes="Group 1 Koren alternating user+movie bias",
    )
    logger.info("E04 BaselineBias | val_rmse=%.5f | val_mae=%.5f | %.2fs", v_rmse, v_mae, dt)

    # E05: Item-Based Collaborative Filtering (Shrunk Residual Item-KNN)
    logger.info("E05 Building residual sparse matrix & computing Shrunk Item-KNN similarities...")
    t0 = time.perf_counter()
    residuals = (tr.ratings.astype(np.float32) - (m4.mu + m4.b_u[tr.users] + m4.b_i[tr.movies])).astype(np.float32)
    R_res = csr_matrix((residuals, (tr.users, tr.movies)), shape=(n_users, n_movies), dtype=np.float32)
    del residuals

    # Low-rank residual spectral projection (d=48) gives noise-filtered item-item similarity in <30s
    svd = TruncatedSVD(n_components=48, n_iter=4, random_state=42)
    svd.fit(R_res)
    item_vecs = (svd.components_.T * svd.singular_values_).astype(np.float32)
    item_counts = np.bincount(tr.movies, minlength=n_movies).astype(np.float32)
    del R_res

    sim_mat = _build_item_similarity_from_factors(item_vecs, item_counts, shrink_sim=50.0)
    vp = _compute_item_knn_predictions(
        va.users, va.movies, u_csr.indptr, u_csr.indices, u_csr.ratings,
        m4.mu, m4.b_u, m4.b_i, sim_mat, k_neighbors=40, shrink_pred=2.5,
    )
    tp = _compute_item_knn_predictions(
        te.users, te.movies, u_csr.indptr, u_csr.indices, u_csr.ratings,
        m4.mu, m4.b_u, m4.b_i, sim_mat, k_neighbors=40, shrink_pred=2.5,
    )
    del sim_mat
    dt = time.perf_counter() - t0
    v_rmse, v_mae = rmse(va.ratings, vp), mae(va.ratings, vp)
    save_preds("E05_ItemKNN_Residual", vp, tp)
    record_experiment(
        "E05", "ItemKNN_Residual", split_tag,
        {"svd_dim": 48, "k_neighbors": 40, "shrink_sim": 50.0, "shrink_pred": 2.5},
        v_rmse, v_mae, dt, notes="Group 1 Item-based CF on baseline residuals",
    )
    logger.info("E05 ItemKNN_Residual | val_rmse=%.5f | val_mae=%.5f | %.2fs", v_rmse, v_mae, dt)

    histories_path.write_text(json.dumps(histories, indent=2), encoding="utf-8")
    logger.info("Phase 2 Baselines COMPLETE!")


if __name__ == "__main__":
    run_phase2()
