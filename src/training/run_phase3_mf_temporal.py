"""Phase 3 & 4: Matrix Factorization, Temporal Dynamics (TimeSVD++), and Optuna Tuning.

All CPU models leverage 12-core Hogwild parallel user-CSR SGD with Numba AVX2 fastmath.
"""

from __future__ import annotations

import gc
import json
import time

import numpy as np
import optuna

from src.evaluation.metrics import mae, rmse
from src.models.mf_numba import (
    ALS_WR,
    BiasedMF,
    SVDPlusPlus,
    TimeSVDPlusPlus,
    _shuffle_within_users,
)
from src.preprocessing.dataset_loader import (
    load_metadata,
    load_split,
    load_train_movie_csr,
    load_train_user_csr,
)
from src.utils.tracking import PROJECT_ROOT, get_logger, record_experiment, set_global_seed

optuna.logging.set_verbosity(optuna.logging.WARNING)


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


def run_optuna_tuning(
    u_indptr: np.ndarray,
    u_movies: np.ndarray,
    u_ratings: np.ndarray,
    u_days: np.ndarray,
    va,
    n_users: int,
    n_movies: int,
    logger,
    n_trials: int = 8,
) -> dict:
    """Phase 4 Optuna HPO on TimeSVD++ (6-epoch proxy on full 99M train with TPE sampler)."""
    opt_path = PROJECT_ROOT / "results/optuna_timesvdpp.json"
    if opt_path.exists():
        saved = json.loads(opt_path.read_text(encoding="utf-8"))
        logger.info("Loaded cached Optuna best params: %s", saved["best_params"])
        return saved["best_params"]

    logger.info("=== Phase 4: Running Optuna HPO (%d trials, K=48, 6 epochs) for TimeSVD++ ===", n_trials)
    t0 = time.perf_counter()

    def objective(trial: optuna.Trial) -> float:
        lr_f = trial.suggest_float("lr_f", 0.005, 0.011, log=True)
        lr_b = trial.suggest_float("lr_b", 0.004, 0.010, log=True)
        lr_but = trial.suggest_float("lr_but", 0.002, 0.008, log=True)
        reg_f = trial.suggest_float("reg_f", 0.012, 0.040, log=True)
        reg_b = trial.suggest_float("reg_b", 0.004, 0.020, log=True)
        reg_but = trial.suggest_float("reg_but", 0.003, 0.018, log=True)
        lr_decay = trial.suggest_float("lr_decay", 0.88, 0.96)

        model = TimeSVDPlusPlus(
            n_users=n_users,
            n_movies=n_movies,
            n_factors=48,
            n_bins=30,
            lr_b=lr_b,
            lr_alpha=0.00003,
            lr_but=lr_but,
            lr_f=lr_f,
            lr_y=lr_f,
            reg_b=reg_b,
            reg_alpha=0.06,
            reg_but=reg_but,
            reg_f=reg_f,
            reg_y=reg_f,
            lr_decay=lr_decay,
            n_epochs=6,
            patience=2,
            seed=42,
        )
        model.fit(
            u_indptr, u_movies, u_ratings, u_days,
            va.users, va.movies, va.ratings, va.days,
            checkpoint_path=None, logger=None,
        )
        best = model.best_val_rmse
        logger.info(
            "  Optuna Trial %d | val_rmse=%.5f | lr_f=%.5f reg_f=%.4f lr_b=%.5f reg_b=%.4f decay=%.3f",
            trial.number, best, lr_f, reg_f, lr_b, reg_b, lr_decay,
        )
        del model
        gc.collect()
        return best

    study = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=42))
    study.optimize(objective, n_trials=n_trials)
    best_params = dict(study.best_params)
    out = {
        "best_val_rmse_proxy_6ep_K48": float(study.best_value),
        "best_params": best_params,
        "n_trials": n_trials,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "trials": [
            {"number": t.number, "value": float(t.value), "params": t.params}
            for t in study.trials if t.value is not None
        ],
    }
    opt_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    logger.info("Optuna HPO complete in %.1fs | best proxy=%.5f | params=%s", out["elapsed_sec"], study.best_value, best_params)
    return best_params


def run_phase3_and_4() -> None:
    set_global_seed(42)
    logger = get_logger("phase3_mf_temporal", PROJECT_ROOT / "logs/phase3_mf_temporal.log")
    meta = load_metadata()
    n_users, n_movies = meta["n_users"], meta["n_movies"]
    split_tag = meta["split_protocol"]
    ckpt_dir = PROJECT_ROOT / "checkpoints"

    va = load_split("val")
    te = load_split("test")
    u_csr = load_train_user_csr()

    logger.info("Shuffling intra-user rating order deterministically for Hogwild SGD...")
    u_movies_shuf, u_ratings_shuf, u_days_shuf = _shuffle_within_users(
        u_csr.indptr, u_csr.indices, u_csr.ratings, u_csr.days, seed=42
    )
    u_indptr = u_csr.indptr
    del u_csr
    gc.collect()

    histories_path = PROJECT_ROOT / "results/training_histories.json"
    histories = json.loads(histories_path.read_text(encoding="utf-8")) if histories_path.exists() else {}

    # E06: BiasedMF (K=64)
    if not preds_exist("E06_BiasedMF_K64"):
        logger.info("=== E06: Training BiasedMF (K=64, 12-core Hogwild SGD) ===")
        t0 = time.perf_counter()
        mf64 = BiasedMF(
            n_users, n_movies, n_factors=64, lr_b=0.007, lr_f=0.008,
            reg_b=0.008, reg_f=0.025, lr_decay=0.94, n_epochs=26, patience=3, seed=42,
        ).fit_csr(u_indptr, u_movies_shuf, u_ratings_shuf, va.users, va.movies, va.ratings, ckpt_dir / "E06_BiasedMF_K64.npz", logger)
        vp, tp = mf64.predict(va.users, va.movies), mf64.predict(te.users, te.movies)
        dt = time.perf_counter() - t0
        save_preds("E06_BiasedMF_K64", vp, tp)
        histories["BiasedMF_K64"] = mf64.history
        _save_histories(histories)
        record_experiment(
            "E06", "BiasedMF_K64", split_tag,
            {"K": 64, "lr_f": 0.008, "reg_f": 0.025, "best_epoch": mf64.best_epoch},
            rmse(va.ratings, vp), mae(va.ratings, vp), dt, history=mf64.history,
            notes="Group 2 FunkSVD K=64 (12-core Hogwild SGD)",
        )
        del mf64
        gc.collect()

    # E07: BiasedMF (K=128)
    if not preds_exist("E07_BiasedMF_K128"):
        logger.info("=== E07: Training BiasedMF (K=128, 12-core Hogwild SGD) ===")
        t0 = time.perf_counter()
        mf128 = BiasedMF(
            n_users, n_movies, n_factors=128, lr_b=0.007, lr_f=0.008,
            reg_b=0.008, reg_f=0.028, lr_decay=0.94, n_epochs=26, patience=3, seed=42,
        ).fit_csr(u_indptr, u_movies_shuf, u_ratings_shuf, va.users, va.movies, va.ratings, ckpt_dir / "E07_BiasedMF_K128.npz", logger)
        vp, tp = mf128.predict(va.users, va.movies), mf128.predict(te.users, te.movies)
        dt = time.perf_counter() - t0
        save_preds("E07_BiasedMF_K128", vp, tp)
        histories["BiasedMF_K128"] = mf128.history
        _save_histories(histories)
        record_experiment(
            "E07", "BiasedMF_K128", split_tag,
            {"K": 128, "lr_f": 0.008, "reg_f": 0.028, "best_epoch": mf128.best_epoch},
            rmse(va.ratings, vp), mae(va.ratings, vp), dt, history=mf128.history,
            notes="Group 2 FunkSVD K=128 (12-core Hogwild SGD)",
        )
        del mf128
        gc.collect()

    # E08: ALS-WR (K=32, Zhou et al. 2008)
    if not preds_exist("E08_ALS_WR_K32"):
        m_csr = load_train_movie_csr()
        logger.info("=== E08: Training ALS-WR (K=32) ===")
        t0 = time.perf_counter()
        als = ALS_WR(
            n_users, n_movies, n_factors=32, reg_lambda=0.065, n_epochs=10, patience=2, seed=42,
        ).fit(
            u_indptr, u_movies_shuf, u_ratings_shuf,
            m_csr.indptr, m_csr.indices, m_csr.ratings,
            va.users, va.movies, va.ratings, ckpt_dir / "E08_ALS_WR_K32.npz", logger,
        )
        vp, tp = als.predict(va.users, va.movies), als.predict(te.users, te.movies)
        dt = time.perf_counter() - t0
        save_preds("E08_ALS_WR_K32", vp, tp)
        histories["ALS_WR_K32"] = als.history
        _save_histories(histories)
        record_experiment(
            "E08", "ALS_WR_K32", split_tag,
            {"K": 32, "reg_lambda": 0.065, "best_epoch": als.best_epoch},
            rmse(va.ratings, vp), mae(va.ratings, vp), dt, history=als.history,
            notes="Group 2 Alternating Least Squares (closed-form Ridge updates)",
        )
        del als, m_csr
        gc.collect()

    # E09: SVD++ (K=64, Koren KDD 2008)
    if not preds_exist("E09_SVDpp_K64"):
        logger.info("=== E09: Training SVD++ (K=64, 12-core Hogwild SGD) ===")
        t0 = time.perf_counter()
        svdpp = SVDPlusPlus(
            n_users, n_movies, n_factors=64, lr_b=0.007, lr_f=0.0075, lr_y=0.0075,
            reg_b=0.006, reg_f=0.022, reg_y=0.022, lr_decay=0.93, n_epochs=26, patience=3, seed=42,
        ).fit(
            u_indptr, u_movies_shuf, u_ratings_shuf,
            va.users, va.movies, va.ratings, ckpt_dir / "E09_SVDpp_K64.npz", logger,
        )
        vp = svdpp.predict(va.users, va.movies, u_indptr, u_movies_shuf)
        tp = svdpp.predict(te.users, te.movies, u_indptr, u_movies_shuf)
        dt = time.perf_counter() - t0
        save_preds("E09_SVDpp_K64", vp, tp)
        histories["SVD++_K64"] = svdpp.history
        _save_histories(histories)
        record_experiment(
            "E09", "SVD++_K64", split_tag,
            {"K": 64, "lr_f": 0.0075, "reg_f": 0.022, "best_epoch": svdpp.best_epoch},
            rmse(va.ratings, vp), mae(va.ratings, vp), dt, history=svdpp.history,
            notes="Group 2 Koren SVD++ with implicit feedback from train interactions",
        )
        del svdpp
        gc.collect()

    # E10: TimeSVD++ (K=64, Koren KDD 2009)
    if not preds_exist("E10_TimeSVDpp_K64"):
        logger.info("=== E10: Training TimeSVD++ (K=64, baseline temporal config) ===")
        t0 = time.perf_counter()
        tsvd64 = TimeSVDPlusPlus(
            n_users, n_movies, n_factors=64, n_bins=30, beta=0.4,
            lr_b=0.007, lr_alpha=0.00003, lr_but=0.005, lr_f=0.0075, lr_y=0.0075,
            reg_b=0.006, reg_alpha=0.06, reg_but=0.006, reg_f=0.022, reg_y=0.022,
            lr_decay=0.93, n_epochs=26, patience=3, seed=42,
        ).fit(
            u_indptr, u_movies_shuf, u_ratings_shuf, u_days_shuf,
            va.users, va.movies, va.ratings, va.days, ckpt_dir / "E10_TimeSVDpp_K64.npz", logger,
        )
        vp = tsvd64.predict(va.users, va.movies, va.days, u_indptr, u_movies_shuf)
        tp = tsvd64.predict(te.users, te.movies, te.days, u_indptr, u_movies_shuf)
        dt = time.perf_counter() - t0
        save_preds("E10_TimeSVDpp_K64", vp, tp)
        histories["TimeSVD++_K64"] = tsvd64.history
        _save_histories(histories)
        record_experiment(
            "E10", "TimeSVD++_K64", split_tag,
            {"K": 64, "n_bins": 30, "lr_f": 0.0075, "reg_f": 0.022, "best_epoch": tsvd64.best_epoch},
            rmse(va.ratings, vp), mae(va.ratings, vp), dt, history=tsvd64.history,
            notes="Group 2 Koren TimeSVD++ with temporal drift, bins & user-day bias",
        )
        del tsvd64
        gc.collect()

    # Phase 4: Optuna HPO on TimeSVD++
    best_hp = run_optuna_tuning(
        u_indptr, u_movies_shuf, u_ratings_shuf, u_days_shuf, va, n_users, n_movies, logger, n_trials=6
    )

    # E11a: Optuna-Tuned TimeSVD++ (K=128, seed=42)
    if not preds_exist("E11a_TimeSVDpp_K128_s42"):
        logger.info("=== E11a: Training Optuna-Tuned TimeSVD++ (K=128, seed=42) ===")
        t0 = time.perf_counter()
        tsvd128_a = TimeSVDPlusPlus(
            n_users, n_movies, n_factors=128, n_bins=30, beta=0.4,
            lr_b=best_hp["lr_b"], lr_alpha=0.00003, lr_but=best_hp["lr_but"],
            lr_f=best_hp["lr_f"], lr_y=best_hp["lr_f"],
            reg_b=best_hp["reg_b"], reg_alpha=0.06, reg_but=best_hp["reg_but"],
            reg_f=best_hp["reg_f"], reg_y=best_hp["reg_f"],
            lr_decay=best_hp["lr_decay"], n_epochs=28, patience=3, seed=42,
        ).fit(
            u_indptr, u_movies_shuf, u_ratings_shuf, u_days_shuf,
            va.users, va.movies, va.ratings, va.days, ckpt_dir / "E11a_TimeSVDpp_K128_s42.npz", logger,
        )
        vp = tsvd128_a.predict(va.users, va.movies, va.days, u_indptr, u_movies_shuf)
        tp = tsvd128_a.predict(te.users, te.movies, te.days, u_indptr, u_movies_shuf)
        dt = time.perf_counter() - t0
        save_preds("E11a_TimeSVDpp_K128_s42", vp, tp)
        histories["TimeSVD++_K128_Tuned"] = tsvd128_a.history
        _save_histories(histories)
        record_experiment(
            "E11a", "TimeSVD++_K128_Tuned", split_tag,
            {"K": 128, **best_hp, "seed": 42, "best_epoch": tsvd128_a.best_epoch},
            rmse(va.ratings, vp), mae(va.ratings, vp), dt, history=tsvd128_a.history,
            notes="Phase 4 Optuna-tuned TimeSVD++ K=128 (seed 42)",
        )
        del tsvd128_a
        gc.collect()

    # E11b: Tuned TimeSVD++ (K=128, n_bins=45, seed=123) for stability & diversity
    if not preds_exist("E11b_TimeSVDpp_K128_s123"):
        logger.info("=== E11b: Training TimeSVD++ (K=128, n_bins=45, seed=123) ===")
        t0 = time.perf_counter()
        tsvd128_b = TimeSVDPlusPlus(
            n_users, n_movies, n_factors=128, n_bins=45, beta=0.4,
            lr_b=best_hp["lr_b"], lr_alpha=0.00003, lr_but=best_hp["lr_but"],
            lr_f=best_hp["lr_f"], lr_y=best_hp["lr_f"],
            reg_b=best_hp["reg_b"], reg_alpha=0.06, reg_but=best_hp["reg_but"],
            reg_f=best_hp["reg_f"] * 1.15, reg_y=best_hp["reg_f"] * 1.15,
            lr_decay=best_hp["lr_decay"], n_epochs=28, patience=3, seed=123,
        ).fit(
            u_indptr, u_movies_shuf, u_ratings_shuf, u_days_shuf,
            va.users, va.movies, va.ratings, va.days, ckpt_dir / "E11b_TimeSVDpp_K128_s123.npz", logger,
        )
        vp = tsvd128_b.predict(va.users, va.movies, va.days, u_indptr, u_movies_shuf)
        tp = tsvd128_b.predict(te.users, te.movies, te.days, u_indptr, u_movies_shuf)
        dt = time.perf_counter() - t0
        save_preds("E11b_TimeSVDpp_K128_s123", vp, tp)
        histories["TimeSVD++_K128_b45_s123"] = tsvd128_b.history
        _save_histories(histories)
        record_experiment(
            "E11b", "TimeSVD++_K128_b45_s123", split_tag,
            {"K": 128, "n_bins": 45, "seed": 123, "best_epoch": tsvd128_b.best_epoch},
            rmse(va.ratings, vp), mae(va.ratings, vp), dt, history=tsvd128_b.history,
            notes="Multi-seed stability & finer temporal binning (45 bins)",
        )
        del tsvd128_b
        gc.collect()

    logger.info("Phase 3 (MF/Temporal) & Phase 4 (Optuna) COMPLETE!")


if __name__ == "__main__":
    run_phase3_and_4()
