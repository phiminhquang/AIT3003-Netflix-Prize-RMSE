"""Multi-Family Level-2 Ensemble & Context-Aware Super-Stacking (RTX 3090).

Zero test leakage:
- All meta-features are computed strictly from train-only statistics + observed dates +
  out-of-sample base model predictions.
- All 5 meta-learners (Ridge, LightGBM, XGBoost GPU, CatBoost GPU, PyTorch Residual MLP)
  and the final Level-3 Super-Blend weights are fit strictly via 5-fold CV on probe_val.
- Held-out probe_test predictions are generated once after all hyperparameters & blend
  weights are frozen.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import lightgbm as lgb
import xgboost as xgb
from catboost import CatBoostRegressor
from numba import njit, prange
from scipy.optimize import minimize
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler

from src.evaluation.metrics import clip_predictions, mae, rmse


@njit(parallel=True, cache=True)
def _compute_temporal_context_features(
    target_users: np.ndarray,
    target_days: np.ndarray,
    day_indptr: np.ndarray,
    unique_days: np.ndarray,
    unique_day_counts: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute strictly train-only temporal proximity features for each (user, day)."""
    n = len(target_users)
    same_day_cnt = np.zeros(n, dtype=np.float32)
    min_abs_dt = np.full(n, 999.0, dtype=np.float32)
    signed_dt = np.zeros(n, dtype=np.float32)

    for idx in prange(n):
        u = target_users[idx]
        d = int(target_days[idx])
        s = day_indptr[u]
        e = day_indptr[u + 1]
        if e <= s:
            continue

        lo = s
        hi = e - 1
        found = -1
        while lo <= hi:
            mid = (lo + hi) >> 1
            v = int(unique_days[mid])
            if v == d:
                found = mid
                break
            elif v < d:
                lo = mid + 1
            else:
                hi = mid - 1

        if found >= 0:
            same_day_cnt[idx] = np.float32(unique_day_counts[found])
            min_abs_dt[idx] = np.float32(0.0)
            signed_dt[idx] = np.float32(0.0)
        else:
            best_abs = 9999
            best_sign = 0
            if lo < e:
                diff = d - int(unique_days[lo])
                if abs(diff) < best_abs:
                    best_abs = abs(diff)
                    best_sign = diff
            if hi >= s:
                diff = d - int(unique_days[hi])
                if abs(diff) < best_abs:
                    best_abs = abs(diff)
                    best_sign = diff
            min_abs_dt[idx] = np.float32(min(best_abs, 999))
            signed_dt[idx] = np.float32(max(min(best_sign, 999), -999))

    return np.log1p(same_day_cnt), np.log1p(min_abs_dt), signed_dt


def build_rich_meta_features(
    pred_dict: dict[str, np.ndarray],
    extra_probs: dict[str, np.ndarray],
    users: np.ndarray,
    movies: np.ndarray,
    days: np.ndarray,
    train_stats: dict[str, np.ndarray],
    day_indptr: np.ndarray,
    unique_days: np.ndarray,
    unique_day_counts: np.ndarray,
) -> tuple[np.ndarray, list[str]]:
    """Build rich Level-2 meta-feature matrix combining diverse base predictions,
    RBM 5-class probabilities/entropy, cross-family disagreements, and temporal context."""
    names = list(pred_dict.keys())
    raw_cols = [np.asarray(pred_dict[k], dtype=np.float32) for k in names]
    pred_mat = np.column_stack(raw_cols)

    # Global prediction distribution across all base models
    pred_mean = pred_mat.mean(axis=1)
    pred_std = pred_mat.std(axis=1)
    pred_min = pred_mat.min(axis=1)
    pred_max = pred_mat.max(axis=1)
    pred_range = pred_max - pred_min
    pred_q25 = np.percentile(pred_mat, 25, axis=1).astype(np.float32)
    pred_q75 = np.percentile(pred_mat, 75, axis=1).astype(np.float32)
    pred_iqr = pred_q75 - pred_q25

    cols = [pred_mat, pred_mean, pred_std, pred_min, pred_max, pred_range, pred_q25, pred_q75, pred_iqr]
    feat_names = list(names) + [
        "pred_mean", "pred_std", "pred_min", "pred_max", "pred_range",
        "pred_q25", "pred_q75", "pred_iqr",
    ]

    # Cross-family averages & disagreements (TimeSVD vs RBM vs AutoRec/Deep vs ALS vs Neighborhood)
    family_groups = {
        "fam_timesvd": [i for i, n in enumerate(names) if "TimeSVD" in n or "SVD++" in n or "Asymmetric" in n],
        "fam_rbm": [i for i, n in enumerate(names) if "RBM" in n],
        "fam_deep": [i for i, n in enumerate(names) if "AutoRec" in n or "DeepRec" in n or "NeuMF" in n],
        "fam_als": [i for i, n in enumerate(names) if "ALS" in n],
        "fam_nbr": [i for i, n in enumerate(names) if "Integrated" in n or "KNN" in n],
    }
    fam_means: dict[str, np.ndarray] = {}
    for fname, idxs in family_groups.items():
        if idxs:
            fm = pred_mat[:, idxs].mean(axis=1).astype(np.float32)
            fam_means[fname] = fm
            cols.append(fm)
            feat_names.append(fname)

    if "fam_timesvd" in fam_means:
        for other in ("fam_rbm", "fam_deep", "fam_als", "fam_nbr"):
            if other in fam_means:
                cols.append((fam_means["fam_timesvd"] - fam_means[other]).astype(np.float32))
                feat_names.append(f"diff_tsvd_{other}")

    # RBM 5-class probability distributions, entropy & predicted variance
    vals_1_5 = np.arange(1, 6, dtype=np.float32)[None, :]
    for pname, probs in extra_probs.items():
        p = np.clip(np.asarray(probs, dtype=np.float32), 1e-6, 1.0)
        exp_r = (p * vals_1_5).sum(axis=1)
        exp_r2 = (p * (vals_1_5 ** 2)).sum(axis=1)
        var_r = np.maximum(exp_r2 - exp_r * exp_r, 0.0)
        ent = -(p * np.log(p)).sum(axis=1)
        cols.extend([p, var_r.astype(np.float32), ent.astype(np.float32)])
        feat_names.extend([f"{pname}_p{k}" for k in range(1, 6)] + [f"{pname}_var", f"{pname}_ent"])

    # Strictly train-only entity & temporal context
    u_cnt = np.log1p(train_stats["u_cnt"][users]).astype(np.float32)
    m_cnt = np.log1p(train_stats["m_cnt"][movies]).astype(np.float32)
    u_std = train_stats["u_std"][users].astype(np.float32)
    m_std = train_stats["m_std"][movies].astype(np.float32)
    u_mean_r = train_stats["u_mean"][users].astype(np.float32)
    m_mean_r = train_stats["m_mean"][movies].astype(np.float32)
    day_f = days.astype(np.float32)
    u_day_diff = (day_f - train_stats["u_mean_day"][users]).astype(np.float32)
    m_rel_yr = train_stats["movie_release_years"][movies].astype(np.float32)
    rating_yr = 1999.83 + day_f / 365.25
    movie_age = np.where(m_rel_yr > 1900, np.maximum(rating_yr - m_rel_yr, 0.0), -1.0).astype(np.float32)

    same_day_log, min_dt_log, signed_dt = _compute_temporal_context_features(
        users, days, day_indptr, unique_days, unique_day_counts
    )

    cols.extend([
        u_cnt, m_cnt, u_std, m_std, u_mean_r, m_mean_r,
        day_f, u_day_diff, m_rel_yr, movie_age,
        same_day_log, min_dt_log, signed_dt,
    ])
    feat_names.extend([
        "log1p_user_cnt", "log1p_movie_cnt", "user_train_std", "movie_train_std",
        "user_train_mean", "movie_train_mean", "rating_day", "user_day_diff",
        "movie_release_year", "movie_age_at_rating",
        "log1p_same_day_train_cnt", "log1p_nearest_train_dt", "signed_nearest_dt",
    ])

    X = np.column_stack(cols).astype(np.float32)
    return X, feat_names


def fit_ridge_meta(X_val_base: np.ndarray, y_val: np.ndarray, X_test_base: np.ndarray, names: list[str], seed: int = 42) -> dict:
    kf = KFold(n_splits=5, shuffle=True, random_state=seed)
    best_alpha, best_rmse, best_oof = 100.0, float("inf"), None
    for alpha in (10.0, 50.0, 100.0, 300.0, 1000.0):
        oof = np.zeros_like(y_val, dtype=np.float64)
        for tr_i, va_i in kf.split(X_val_base):
            reg = Ridge(alpha=alpha)
            reg.fit(X_val_base[tr_i], y_val[tr_i])
            oof[va_i] = reg.predict(X_val_base[va_i])
        sc = rmse(y_val, oof)
        if sc < best_rmse:
            best_rmse, best_alpha, best_oof = sc, alpha, oof

    reg_full = Ridge(alpha=best_alpha)
    reg_full.fit(X_val_base, y_val)
    test_p = clip_predictions(reg_full.predict(X_test_base)).astype(np.float32)
    return {
        "alpha": best_alpha,
        "weights": {n: float(w) for n, w in zip(names, reg_full.coef_)},
        "intercept": float(reg_full.intercept_),
        "val_oof_preds": clip_predictions(best_oof).astype(np.float32),
        "test_preds": test_p,
        "val_oof_rmse": rmse(y_val, best_oof),
        "val_oof_mae": mae(y_val, best_oof),
    }


def fit_lgb_meta(X_val: np.ndarray, y_val: np.ndarray, X_test: np.ndarray, feat_names: list[str], seed: int = 42) -> dict:
    kf = KFold(n_splits=5, shuffle=True, random_state=seed)
    oof = np.zeros_like(y_val, dtype=np.float64)
    test_acc = np.zeros(len(X_test), dtype=np.float64)
    imps = np.zeros(X_val.shape[1], dtype=np.float64)

    params = {
        "objective": "regression",
        "metric": "rmse",
        "learning_rate": 0.025,
        "num_leaves": 63,
        "max_depth": 8,
        "min_child_samples": 150,
        "subsample": 0.8,
        "subsample_freq": 1,
        "colsample_bytree": 0.75,
        "reg_alpha": 3.0,
        "reg_lambda": 15.0,
        "n_estimators": 2500,
        "random_state": seed,
        "n_jobs": 12,
        "verbose": -1,
    }
    for tr_i, va_i in kf.split(X_val):
        m = lgb.LGBMRegressor(**params)
        m.fit(
            X_val[tr_i], y_val[tr_i],
            eval_set=[(X_val[va_i], y_val[va_i])],
            callbacks=[lgb.early_stopping(75, verbose=False)],
        )
        oof[va_i] = m.predict(X_val[va_i])
        test_acc += m.predict(X_test) / 5.0
        imps += m.booster_.feature_importance(importance_type="gain") / 5.0

    feat_imp = sorted([(n, float(v)) for n, v in zip(feat_names, imps)], key=lambda x: x[1], reverse=True)
    return {
        "feature_importance_gain": feat_imp,
        "val_oof_preds": clip_predictions(oof).astype(np.float32),
        "test_preds": clip_predictions(test_acc).astype(np.float32),
        "val_oof_rmse": rmse(y_val, oof),
        "val_oof_mae": mae(y_val, oof),
    }


def fit_xgb_gpu_meta(X_val: np.ndarray, y_val: np.ndarray, X_test: np.ndarray, seed: int = 42) -> dict:
    kf = KFold(n_splits=5, shuffle=True, random_state=seed)
    oof = np.zeros_like(y_val, dtype=np.float64)
    test_acc = np.zeros(len(X_test), dtype=np.float64)

    params = {
        "objective": "reg:squarederror",
        "eval_metric": "rmse",
        "tree_method": "hist",
        "device": "cuda" if torch.cuda.is_available() else "cpu",
        "learning_rate": 0.02,
        "max_depth": 7,
        "min_child_weight": 120,
        "subsample": 0.8,
        "colsample_bytree": 0.75,
        "reg_alpha": 3.0,
        "reg_lambda": 20.0,
        "n_estimators": 2500,
        "early_stopping_rounds": 75,
        "random_state": seed,
    }
    for tr_i, va_i in kf.split(X_val):
        m = xgb.XGBRegressor(**params)
        m.fit(X_val[tr_i], y_val[tr_i], eval_set=[(X_val[va_i], y_val[va_i])], verbose=False)
        oof[va_i] = m.predict(X_val[va_i])
        test_acc += m.predict(X_test) / 5.0

    return {
        "val_oof_preds": clip_predictions(oof).astype(np.float32),
        "test_preds": clip_predictions(test_acc).astype(np.float32),
        "val_oof_rmse": rmse(y_val, oof),
        "val_oof_mae": mae(y_val, oof),
    }


def fit_catboost_gpu_meta(X_val: np.ndarray, y_val: np.ndarray, X_test: np.ndarray, seed: int = 42) -> dict:
    kf = KFold(n_splits=5, shuffle=True, random_state=seed)
    oof = np.zeros_like(y_val, dtype=np.float64)
    test_acc = np.zeros(len(X_test), dtype=np.float64)

    for fold, (tr_i, va_i) in enumerate(kf.split(X_val)):
        m = CatBoostRegressor(
            iterations=4000,
            learning_rate=0.03,
            depth=7,
            l2_leaf_reg=15.0,
            loss_function="RMSE",
            eval_metric="RMSE",
            task_type="GPU" if torch.cuda.is_available() else "CPU",
            random_seed=seed + fold,
            verbose=False,
        )
        m.fit(X_val[tr_i], y_val[tr_i], eval_set=(X_val[va_i], y_val[va_i]), early_stopping_rounds=100, verbose=False)
        oof[va_i] = m.predict(X_val[va_i])
        test_acc += m.predict(X_test) / 5.0

    return {
        "val_oof_preds": clip_predictions(oof).astype(np.float32),
        "test_preds": clip_predictions(test_acc).astype(np.float32),
        "val_oof_rmse": rmse(y_val, oof),
        "val_oof_mae": mae(y_val, oof),
    }


class _ResidualMetaMLP(nn.Module):
    def __init__(self, in_dim: int, n_base: int) -> None:
        super().__init__()
        self.lin_skip = nn.Linear(n_base, 1)
        self.net = nn.Sequential(
            nn.Linear(in_dim, 192),
            nn.LayerNorm(192),
            nn.SiLU(),
            nn.Dropout(0.25),
            nn.Linear(192, 96),
            nn.LayerNorm(96),
            nn.SiLU(),
            nn.Dropout(0.15),
            nn.Linear(96, 1),
        )
        nn.init.constant_(self.lin_skip.weight, 1.0 / max(n_base, 1))
        nn.init.zeros_(self.lin_skip.bias)

    def forward(self, x_scaled: torch.Tensor, x_base_raw: torch.Tensor) -> torch.Tensor:
        return (self.lin_skip(x_base_raw) + self.net(x_scaled)).squeeze(-1)


def fit_mlp_gpu_meta(X_val: np.ndarray, y_val: np.ndarray, X_test: np.ndarray, n_base: int, seed: int = 42) -> dict:
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    kf = KFold(n_splits=5, shuffle=True, random_state=seed)
    oof = np.zeros_like(y_val, dtype=np.float64)
    test_acc = np.zeros(len(X_test), dtype=np.float64)

    for fold, (tr_i, va_i) in enumerate(kf.split(X_val)):
        torch.manual_seed(seed + fold)
        scaler = StandardScaler()
        X_tr_s = scaler.fit_transform(X_val[tr_i]).astype(np.float32)
        X_va_s = scaler.transform(X_val[va_i]).astype(np.float32)
        X_te_s = scaler.transform(X_test).astype(np.float32)

        X_tr_raw = X_val[tr_i, :n_base].astype(np.float32)
        X_va_raw = X_val[va_i, :n_base].astype(np.float32)
        X_te_raw = X_test[:, :n_base].astype(np.float32)
        y_tr = y_val[tr_i].astype(np.float32)
        y_va = y_val[va_i].astype(np.float64)

        model = _ResidualMetaMLP(X_val.shape[1], n_base).to(dev)
        opt = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=2e-3)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=22, eta_min=5e-5)

        t_xtr = torch.from_numpy(X_tr_s).to(dev)
        t_rtr = torch.from_numpy(X_tr_raw).to(dev)
        t_ytr = torch.from_numpy(y_tr).to(dev)
        t_xva = torch.from_numpy(X_va_s).to(dev)
        t_rva = torch.from_numpy(X_va_raw).to(dev)

        best_va_rmse = float("inf")
        best_va_p = None
        best_state = None
        bs = 4096
        n_tr = len(tr_i)

        for ep in range(22):
            model.train()
            perm = torch.randperm(n_tr, device=dev)
            for s in range(0, n_tr, bs):
                idx = perm[s : s + bs]
                opt.zero_grad(set_to_none=True)
                pred = model(t_xtr[idx], t_rtr[idx])
                loss = nn.functional.mse_loss(pred, t_ytr[idx])
                loss.backward()
                opt.step()
            sched.step()

            model.eval()
            with torch.no_grad():
                vp = model(t_xva, t_rva).cpu().numpy()
            sc = rmse(y_va, vp)
            if sc < best_va_rmse:
                best_va_rmse = sc
                best_va_p = vp.copy()
                best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

        oof[va_i] = best_va_p
        model.load_state_dict({k: v.to(dev) for k, v in best_state.items()})
        model.eval()
        with torch.no_grad():
            tp = model(torch.from_numpy(X_te_s).to(dev), torch.from_numpy(X_te_raw).to(dev)).cpu().numpy()
        test_acc += tp / 5.0

    return {
        "val_oof_preds": clip_predictions(oof).astype(np.float32),
        "test_preds": clip_predictions(test_acc).astype(np.float32),
        "val_oof_rmse": rmse(y_val, oof),
        "val_oof_mae": mae(y_val, oof),
    }


def fit_super_blend(meta_results: dict[str, dict], y_val: np.ndarray) -> dict:
    """Convex optimal Level-3 blend across diverse Level-2 meta-learners using OOF predictions."""
    names = list(meta_results.keys())
    OOF = np.column_stack([meta_results[k]["val_oof_preds"].astype(np.float64) for k in names])
    TEST = np.column_stack([meta_results[k]["test_preds"].astype(np.float64) for k in names])
    m = len(names)

    def loss(w: np.ndarray) -> float:
        d = OOF @ w - y_val
        return float(np.mean(d * d))

    res = minimize(
        loss,
        np.full(m, 1.0 / m),
        method="SLSQP",
        bounds=[(0.0, 1.0)] * m,
        constraints={"type": "eq", "fun": lambda w: np.sum(w) - 1.0},
    )
    w = res.x
    oof_blend = clip_predictions(OOF @ w).astype(np.float32)
    test_blend = clip_predictions(TEST @ w).astype(np.float32)
    return {
        "weights": {n: float(wi) for n, wi in zip(names, w)},
        "val_oof_preds": oof_blend,
        "test_preds": test_blend,
        "val_oof_rmse": rmse(y_val, oof_blend),
        "val_oof_mae": mae(y_val, oof_blend),
    }
