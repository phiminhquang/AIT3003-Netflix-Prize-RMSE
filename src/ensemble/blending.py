"""Group 5 Hybrid & Ensemble: NNLS/Ridge Linear Blending & Context-Aware LightGBM Stacking.

Strictly enforces zero test leakage:
- Linear blending weights (Ridge / NNLS) are fit ONLY on probe_val (with K-fold CV
  reporting for honest out-of-fold validation RMSE).
- Context-aware GBDT Stacking (LightGBM, inspired by BellKor / Jahrer et al. KDD 2010)
  is fit via 5-fold cross-validation ONLY on probe_val, using model predictions plus
  train-only meta-features (user activity, movie popularity, temporal drift, rating std).
- Final test predictions are computed only once in Phase 6 on strictly held-out probe_test.
"""

from __future__ import annotations

import numpy as np
import lightgbm as lgb
from scipy.optimize import minimize
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold

from src.evaluation.metrics import clip_predictions, mae, rmse


def compute_error_correlation(y_true: np.ndarray, pred_dict: dict[str, np.ndarray]) -> tuple[list[str], np.ndarray]:
    """Compute Pearson correlation matrix of prediction residuals across models."""
    names = list(pred_dict.keys())
    yt = np.asarray(y_true, dtype=np.float64)
    res_mat = np.column_stack([clip_predictions(pred_dict[k]) - yt for k in names])
    corr = np.corrcoef(res_mat, rowvar=False)
    return names, corr


def fit_ridge_blend(
    val_pred_dict: dict[str, np.ndarray],
    val_y: np.ndarray,
    test_pred_dict: dict[str, np.ndarray],
    alpha: float = 100.0,
    n_splits: int = 5,
    seed: int = 42,
) -> dict:
    """Fit Ridge Regression linear blend strictly on probe_val with 5-fold OOF verification."""
    names = list(val_pred_dict.keys())
    X_val = np.column_stack([clip_predictions(val_pred_dict[k]) for k in names])
    X_test = np.column_stack([clip_predictions(test_pred_dict[k]) for k in names])
    y_val = np.asarray(val_y, dtype=np.float64)

    kf = KFold(n_splits=n_splits, shuffle=True, random_state=seed)
    oof = np.zeros_like(y_val)
    for tr_idx, va_idx in kf.split(X_val):
        reg = Ridge(alpha=alpha)
        reg.fit(X_val[tr_idx], y_val[tr_idx])
        oof[va_idx] = reg.predict(X_val[va_idx])

    final_reg = Ridge(alpha=alpha)
    final_reg.fit(X_val, y_val)
    test_pred = clip_predictions(final_reg.predict(X_test)).astype(np.float32)

    weights = {name: float(w) for name, w in zip(names, final_reg.coef_)}
    return {
        "model_names": names,
        "weights": weights,
        "intercept": float(final_reg.intercept_),
        "val_oof_preds": clip_predictions(oof).astype(np.float32),
        "test_preds": test_pred,
        "val_oof_rmse": rmse(y_val, oof),
        "val_oof_mae": mae(y_val, oof),
    }


def fit_simplex_nnls_blend(
    val_pred_dict: dict[str, np.ndarray],
    val_y: np.ndarray,
    test_pred_dict: dict[str, np.ndarray],
    n_splits: int = 5,
    seed: int = 42,
) -> dict:
    """Convex non-negative weighted blend (weights >= 0, sum = 1) fit on probe_val."""
    names = list(val_pred_dict.keys())
    X_val = np.column_stack([clip_predictions(val_pred_dict[k]) for k in names])
    X_test = np.column_stack([clip_predictions(test_pred_dict[k]) for k in names])
    y_val = np.asarray(val_y, dtype=np.float64)
    m = len(names)

    def _solve(X: np.ndarray, y: np.ndarray) -> np.ndarray:
        def loss(w: np.ndarray) -> float:
            diff = X @ w - y
            return float(np.mean(diff * diff))

        w0 = np.full(m, 1.0 / m)
        bounds = [(0.0, 1.0)] * m
        cons = {"type": "eq", "fun": lambda w: np.sum(w) - 1.0}
        res = minimize(loss, w0, method="SLSQP", bounds=bounds, constraints=cons)
        return res.x

    kf = KFold(n_splits=n_splits, shuffle=True, random_state=seed)
    oof = np.zeros_like(y_val)
    for tr_idx, va_idx in kf.split(X_val):
        w = _solve(X_val[tr_idx], y_val[tr_idx])
        oof[va_idx] = X_val[va_idx] @ w

    w_full = _solve(X_val, y_val)
    test_pred = clip_predictions(X_test @ w_full).astype(np.float32)

    return {
        "model_names": names,
        "weights": {name: float(w) for name, w in zip(names, w_full)},
        "val_oof_preds": clip_predictions(oof).astype(np.float32),
        "test_preds": test_pred,
        "val_oof_rmse": rmse(y_val, oof),
        "val_oof_mae": mae(y_val, oof),
    }


def build_stacking_features(
    pred_dict: dict[str, np.ndarray],
    users: np.ndarray,
    movies: np.ndarray,
    days: np.ndarray,
    train_stats: dict[str, np.ndarray],
) -> tuple[np.ndarray, list[str]]:
    """Build meta-feature matrix combining base predictions + train-only context stats."""
    names = list(pred_dict.keys())
    raw_cols = [np.asarray(pred_dict[k], dtype=np.float32) for k in names]
    pred_mat = np.column_stack(raw_cols)

    # Disagreement / summary features across models
    pred_mean = pred_mat.mean(axis=1)
    pred_std = pred_mat.std(axis=1)
    pred_min = pred_mat.min(axis=1)
    pred_max = pred_mat.max(axis=1)
    pred_range = pred_max - pred_min

    # Train-only user/movie/temporal context features
    u_cnt = np.log1p(train_stats["u_cnt"][users]).astype(np.float32)
    m_cnt = np.log1p(train_stats["m_cnt"][movies]).astype(np.float32)
    u_std = train_stats["u_std"][users].astype(np.float32)
    m_std = train_stats["m_std"][movies].astype(np.float32)
    u_mean_r = train_stats["u_mean"][users].astype(np.float32)
    m_mean_r = train_stats["m_mean"][movies].astype(np.float32)
    day_f = days.astype(np.float32)
    u_day_diff = (days.astype(np.float32) - train_stats["u_mean_day"][users]).astype(np.float32)
    m_rel_yr = train_stats["movie_release_years"][movies].astype(np.float32)

    X = np.column_stack(
        [
            pred_mat,
            pred_mean,
            pred_std,
            pred_min,
            pred_max,
            pred_range,
            u_cnt,
            m_cnt,
            u_std,
            m_std,
            u_mean_r,
            m_mean_r,
            day_f,
            u_day_diff,
            m_rel_yr,
        ]
    )
    feat_names = names + [
        "pred_mean",
        "pred_std",
        "pred_min",
        "pred_max",
        "pred_range",
        "log1p_user_cnt",
        "log1p_movie_cnt",
        "user_train_std",
        "movie_train_std",
        "user_train_mean",
        "movie_train_mean",
        "rating_day",
        "user_day_diff",
        "movie_release_year",
    ]
    return X, feat_names


def fit_gbdt_stacker(
    val_pred_dict: dict[str, np.ndarray],
    val_users: np.ndarray,
    val_movies: np.ndarray,
    val_days: np.ndarray,
    val_y: np.ndarray,
    test_pred_dict: dict[str, np.ndarray],
    test_users: np.ndarray,
    test_movies: np.ndarray,
    test_days: np.ndarray,
    train_stats: dict[str, np.ndarray],
    n_splits: int = 5,
    seed: int = 42,
) -> dict:
    """5-fold CV LightGBM Context-Aware Stacker fit strictly on probe_val."""
    X_val, feat_names = build_stacking_features(val_pred_dict, val_users, val_movies, val_days, train_stats)
    X_test, _ = build_stacking_features(test_pred_dict, test_users, test_movies, test_days, train_stats)
    y_val = np.asarray(val_y, dtype=np.float64)

    kf = KFold(n_splits=n_splits, shuffle=True, random_state=seed)
    oof = np.zeros_like(y_val)
    test_accum = np.zeros(len(test_users), dtype=np.float64)
    importances = np.zeros(X_val.shape[1], dtype=np.float64)

    params = {
        "objective": "regression",
        "metric": "rmse",
        "learning_rate": 0.03,
        "num_leaves": 31,
        "min_child_samples": 120,
        "subsample": 0.8,
        "subsample_freq": 1,
        "colsample_bytree": 0.8,
        "reg_alpha": 2.0,
        "reg_lambda": 10.0,
        "n_estimators": 1500,
        "random_state": seed,
        "n_jobs": 12,
        "verbose": -1,
    }

    for fold, (tr_idx, va_idx) in enumerate(kf.split(X_val)):
        model = lgb.LGBMRegressor(**params)
        model.fit(
            X_val[tr_idx],
            y_val[tr_idx],
            eval_set=[(X_val[va_idx], y_val[va_idx])],
            callbacks=[lgb.early_stopping(stopping_rounds=50, verbose=False)],
        )
        oof[va_idx] = model.predict(X_val[va_idx])
        test_accum += model.predict(X_test) / float(n_splits)
        importances += model.booster_.feature_importance(importance_type="gain") / float(n_splits)

    feat_imp = sorted(
        [(name, float(imp)) for name, imp in zip(feat_names, importances)],
        key=lambda x: x[1],
        reverse=True,
    )
    return {
        "feature_names": feat_names,
        "feature_importance_gain": feat_imp,
        "val_oof_preds": clip_predictions(oof).astype(np.float32),
        "test_preds": clip_predictions(test_accum).astype(np.float32),
        "val_oof_rmse": rmse(y_val, oof),
        "val_oof_mae": mae(y_val, oof),
    }
