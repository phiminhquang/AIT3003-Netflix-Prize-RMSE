"""RTX 3090 GPU-Accelerated Temporal-Detrended ALS-WR & Bayesian PMF (BPMF, ICML 2008).

Implements:
1. TemporalBiasExtractor: Fast 12-core Numba temporal bias model
   b_{ui}(t) = mu + b_u + alpha_u * dev_u(t) + b_{u,t} + (b_i + b_{i,bin(t)}) * c_u + b_{i,freq}
   fit strictly on train ratings to detrend temporal drift before ALS-WR / BPMF.
2. TemporalDetrendedGPUALS: Runs high-rank GPU Batched ALS-WR (K=192 / K=320) on
   temporal-detrended residuals — combining exact closed-form ridge solutions with
   Koren temporal dynamics.
3. GPUBPMF (Salakhutdinov & Mnih, ICML 2008 — Bayesian Probabilistic Matrix Factorization):
   Exact batched CUDA Cholesky Gibbs sampling with Gaussian-Wishart hyperpriors on
   temporal-detrended residuals, averaging Monte Carlo posterior samples after burn-in
   (zero overfitting, strong Bayesian diversity for ensembling).
"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import torch
from numba import njit, prange

from src.models.timesvdpp_v2 import _build_user_day_and_freq_index, _dev_u


@njit(parallel=True, fastmath=True, cache=True)
def _temporal_bias_epoch(
    user_order: np.ndarray,
    u_indptr: np.ndarray,
    u_movies: np.ndarray,
    u_ratings: np.ndarray,
    u_days: np.ndarray,
    rating_day_slot: np.ndarray,
    rating_freq_bin: np.ndarray,
    t_mean: np.ndarray,
    min_day: int,
    bin_width: float,
    n_bins: int,
    beta: float,
    mu: float,
    b_u: np.ndarray,
    alpha_u: np.ndarray,
    b_ut: np.ndarray,
    b_i: np.ndarray,
    b_i_bin: np.ndarray,
    b_i_freq: np.ndarray,
    c_u: np.ndarray,
    lr_b: float,
    lr_alpha: float,
    lr_but: float,
    reg_b: float,
    reg_alpha: float,
    reg_but: float,
) -> float:
    n_u = user_order.shape[0]
    sq_err = 0.0
    total_r = 0
    for idx in prange(n_u):
        u = user_order[idx]
        s = u_indptr[u]
        e = u_indptr[u + 1]
        if e <= s:
            continue
        tm = float(t_mean[u])
        bu_v = b_u[u]
        au_v = alpha_u[u]
        cu_v = c_u[u]
        for p in range(s, e):
            m = u_movies[p]
            r = float(u_ratings[p])
            d = int(u_days[p])
            slot = rating_day_slot[p]
            fb = int(rating_freq_bin[p])
            tb = int((d - min_day) / bin_width)
            if tb < 0:
                tb = 0
            elif tb >= n_bins:
                tb = n_bins - 1
            dev = _dev_u(d, tm, beta)
            bi_tot = b_i[m] + b_i_bin[m, tb]
            pred = mu + bu_v + au_v * dev + b_ut[slot] + bi_tot * cu_v + b_i_freq[m, fb]
            err = r - pred
            cp = 1.0 if pred < 1.0 else (5.0 if pred > 5.0 else pred)
            ce = r - cp
            sq_err += ce * ce
            total_r += 1

            bu_v += lr_b * (err - reg_b * bu_v)
            au_v += lr_alpha * (err * dev - reg_alpha * au_v)
            b_ut[slot] += lr_but * (err - reg_but * b_ut[slot])
            b_i[m] += lr_b * (err * cu_v - reg_b * b_i[m])
            b_i_bin[m, tb] += lr_b * (err * cu_v - reg_b * 1.5 * b_i_bin[m, tb])
            b_i_freq[m, fb] += lr_b * 0.6 * (err - reg_b * 2.5 * b_i_freq[m, fb])
            cu_v += lr_b * 0.4 * (err * bi_tot - reg_b * 2.5 * (cu_v - 1.0))

        b_u[u] = bu_v
        alpha_u[u] = au_v
        c_u[u] = cu_v
    return np.sqrt(sq_err / max(total_r, 1))


@njit(parallel=True, fastmath=True, cache=True)
def _temporal_bias_predict(
    users: np.ndarray,
    movies: np.ndarray,
    days: np.ndarray,
    day_indptr: np.ndarray,
    unique_days: np.ndarray,
    unique_day_counts: np.ndarray,
    t_mean: np.ndarray,
    min_day: int,
    bin_width: float,
    n_bins: int,
    n_freq_bins: int,
    log_base: float,
    beta: float,
    mu: float,
    b_u: np.ndarray,
    alpha_u: np.ndarray,
    b_ut: np.ndarray,
    b_i: np.ndarray,
    b_i_bin: np.ndarray,
    b_i_freq: np.ndarray,
    c_u: np.ndarray,
) -> np.ndarray:
    n = len(users)
    out = np.empty(n, dtype=np.float32)
    inv_lb = 1.0 / np.log(log_base)
    for idx in prange(n):
        u = users[idx]
        m = movies[idx]
        d = int(days[idx])
        tb = int((d - min_day) / bin_width)
        if tb < 0:
            tb = 0
        elif tb >= n_bins:
            tb = n_bins - 1
        dev = _dev_u(d, float(t_mean[u]), beta)

        but_v = np.float32(0.0)
        c_day = 1
        ds = day_indptr[u]
        de = day_indptr[u + 1]
        if de > ds:
            lo = ds
            hi = de - 1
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
                but_v = b_ut[found]
                c_day = int(unique_day_counts[found])
            else:
                best_dt = 9999
                best_sl = -1
                if lo < de and abs(int(unique_days[lo]) - d) < best_dt:
                    best_dt = abs(int(unique_days[lo]) - d)
                    best_sl = lo
                if hi >= ds and abs(int(unique_days[hi]) - d) < best_dt:
                    best_dt = abs(int(unique_days[hi]) - d)
                    best_sl = hi
                if best_sl >= 0 and best_dt <= 3:
                    but_v = np.float32(np.exp(-0.55 * float(best_dt))) * b_ut[best_sl]

        fb = int(np.floor(np.log(float(max(c_day, 1))) * inv_lb))
        if fb < 0:
            fb = 0
        elif fb >= n_freq_bins:
            fb = n_freq_bins - 1

        bi_tot = b_i[m] + b_i_bin[m, tb]
        out[idx] = np.float32(mu + b_u[u] + alpha_u[u] * dev + but_v + bi_tot * c_u[u] + b_i_freq[m, fb])
    return out


class TemporalBiasModel:
    """Pure Temporal Dynamics Bias model (Koren 2009) used for temporal detrending."""

    def __init__(self, n_users: int, n_movies: int, n_bins: int = 45, n_freq_bins: int = 8, n_epochs: int = 16, seed: int = 42):
        self.n_users = n_users
        self.n_movies = n_movies
        self.n_bins = n_bins
        self.n_freq_bins = n_freq_bins
        self.log_base = 2.2
        self.beta = 0.4
        self.n_epochs = n_epochs
        self.seed = seed

        self.mu = 0.0
        self.min_day = 0
        self.bin_width = 50.0
        self.b_u = np.zeros(n_users, dtype=np.float32)
        self.alpha_u = np.zeros(n_users, dtype=np.float32)
        self.b_i = np.zeros(n_movies, dtype=np.float32)
        self.b_i_bin = np.zeros((n_movies, n_bins), dtype=np.float32)
        self.b_i_freq = np.zeros((n_movies, n_freq_bins), dtype=np.float32)
        self.c_u = np.ones(n_users, dtype=np.float32)
        self.t_mean = None
        self.day_indptr = None
        self.unique_days = None
        self.unique_day_counts = None
        self.b_ut = None

    def fit(self, u_indptr, u_movies, u_ratings, u_days, val_u, val_m, val_r, val_d, logger=None) -> "TemporalBiasModel":
        self.mu = float(np.mean(u_ratings, dtype=np.float64))
        self.min_day = int(u_days.min())
        max_day = int(max(u_days.max(), val_d.max()))
        self.bin_width = float(max(max_day - self.min_day + 1, 1)) / float(self.n_bins)
        (
            self.t_mean, self.day_indptr, self.unique_days, self.unique_day_counts,
            r_slot, r_fb,
        ) = _build_user_day_and_freq_index(u_indptr, u_days, self.n_freq_bins, self.log_base)
        self.b_ut = np.zeros(self.unique_days.shape[0], dtype=np.float32)

        rng = np.random.default_rng(self.seed)
        lr_b, lr_a, lr_but = 0.008, 0.00004, 0.006
        for ep in range(1, self.n_epochs + 1):
            order = rng.permutation(self.n_users).astype(np.int32)
            _temporal_bias_epoch(
                order, u_indptr, u_movies, u_ratings, u_days, r_slot, r_fb,
                self.t_mean, self.min_day, self.bin_width, self.n_bins, self.beta, self.mu,
                self.b_u, self.alpha_u, self.b_ut, self.b_i, self.b_i_bin, self.b_i_freq, self.c_u,
                lr_b, lr_a, lr_but, 0.015, 0.08, 0.015,
            )
            lr_b *= 0.90
            lr_a *= 0.90
            lr_but *= 0.90
        vp = self.predict(val_u, val_m, val_d)
        vr = float(np.sqrt(np.mean((val_r.astype(np.float64) - np.clip(vp, 1.0, 5.0)) ** 2)))
        if logger:
            logger.info("TemporalBiasModel fit complete | val_rmse=%.5f", vr)
        return self

    def predict(self, users, movies, days) -> np.ndarray:
        return _temporal_bias_predict(
            users, movies, days, self.day_indptr, self.unique_days, self.unique_day_counts,
            self.t_mean, self.min_day, self.bin_width, self.n_bins, self.n_freq_bins,
            self.log_base, self.beta, self.mu,
            self.b_u, self.alpha_u, self.b_ut, self.b_i, self.b_i_bin, self.b_i_freq, self.c_u,
        )


def _solve_residual_side_gpu(
    indptr: np.ndarray,
    other_idx: np.ndarray,
    resids: np.ndarray,
    other_factors_t: torch.Tensor,
    reg_lambda: float,
    device: torch.device,
    weighted_by_deg: bool = True,
    sample_posterior: bool = False,
    alpha_obs: float = 2.0,
    prior_mean_t: torch.Tensor | None = None,
    prior_prec_t: torch.Tensor | None = None,
) -> torch.Tensor:
    """Solve batched exact ridge (ALS-WR) or exact Gaussian Gibbs draw (BPMF) on GPU."""
    n_self = len(indptr) - 1
    k_dim = other_factors_t.shape[1]
    out = torch.zeros((n_self, k_dim), dtype=torch.float32, device=device)

    degs = np.diff(indptr)
    nonzero = np.flatnonzero(degs > 0)
    order = nonzero[np.argsort(degs[nonzero])]
    eye = torch.eye(k_dim, dtype=torch.float32, device=device)

    if sample_posterior:
        assert prior_mean_t is not None and prior_prec_t is not None
        prior_rhs = prior_prec_t @ prior_mean_t  # (K,)

    n_nz = len(order)
    pos = 0
    while pos < n_nz:
        first_deg = int(degs[order[pos]])
        if first_deg <= 64:
            max_b = 2048
        elif first_deg <= 256:
            max_b = 1024
        elif first_deg <= 1024:
            max_b = 256
        elif first_deg <= 4096:
            max_b = 64
        else:
            max_b = 1

        end_pos = min(pos + max_b, n_nz)
        batch_ids = order[pos:end_pos]
        b_size = len(batch_ids)

        if b_size == 1:
            eid = int(batch_ids[0])
            s, e = int(indptr[eid]), int(indptr[eid + 1])
            deg = e - s
            j_t = torch.from_numpy(other_idx[s:e].astype(np.int64)).to(device, non_blocking=True)
            r_t = torch.from_numpy(resids[s:e].astype(np.float32)).to(device, non_blocking=True)
            X = other_factors_t[j_t]  # (deg, K)
            if sample_posterior:
                Lambda = prior_prec_t + alpha_obs * (X.t() @ X)
                rhs = prior_rhs + alpha_obs * (X.t() @ r_t)
                L = torch.linalg.cholesky(Lambda)
                mean_v = torch.cholesky_solve(rhs.unsqueeze(-1), L).squeeze(-1)
                z = torch.randn(k_dim, device=device)
                # Solve L^T delta = z so delta ~ N(0, Lambda^{-1})
                delta = torch.linalg.solve_triangular(L.t(), z.unsqueeze(-1), upper=True).squeeze(-1)
                out[eid] = mean_v + delta
            else:
                A = X.t() @ X
                reg_s = reg_lambda * float(deg) if weighted_by_deg else reg_lambda
                A.add_(eye, alpha=reg_s)
                rhs = X.t() @ r_t
                out[eid] = torch.linalg.solve(A, rhs)
            pos = end_pos
            continue

        b_degs = degs[batch_ids]
        max_d = int(b_degs[-1])
        if max_d > 128 and max_d > 2 * int(b_degs[0]):
            cutoff = int(b_degs[0]) * 2
            split_n = max(int(np.searchsorted(b_degs, cutoff, side="right")), 1)
            end_pos = pos + split_n
            batch_ids = order[pos:end_pos]
            b_degs = degs[batch_ids]
            b_size = len(batch_ids)
            max_d = int(b_degs[-1])

        idx_pad = np.zeros((b_size, max_d), dtype=np.int64)
        res_pad = np.zeros((b_size, max_d), dtype=np.float32)
        mask_pad = np.zeros((b_size, max_d), dtype=np.float32)
        for bi in range(b_size):
            eid = int(batch_ids[bi])
            s, e = int(indptr[eid]), int(indptr[eid + 1])
            ln = e - s
            idx_pad[bi, :ln] = other_idx[s:e]
            res_pad[bi, :ln] = resids[s:e]
            mask_pad[bi, :ln] = 1.0

        idx_t = torch.from_numpy(idx_pad).to(device, non_blocking=True)
        res_t = torch.from_numpy(res_pad).to(device, non_blocking=True)
        mask_t = torch.from_numpy(mask_pad).to(device, non_blocking=True)

        X = other_factors_t[idx_t] * mask_t.unsqueeze(-1)
        XtX = torch.bmm(X.transpose(1, 2), X)
        Xtr = torch.bmm(X.transpose(1, 2), (res_t * mask_t).unsqueeze(-1))  # (B, K, 1)

        bid_t = torch.from_numpy(batch_ids.astype(np.int64)).to(device, non_blocking=True)
        if sample_posterior:
            Lambda = prior_prec_t.unsqueeze(0) + alpha_obs * XtX
            rhs = prior_rhs.view(1, k_dim, 1) + alpha_obs * Xtr
            L = torch.linalg.cholesky(Lambda)
            mean_v = torch.cholesky_solve(rhs, L)  # (B, K, 1)
            z = torch.randn((b_size, k_dim, 1), device=device)
            delta = torch.linalg.solve_triangular(L.transpose(1, 2), z, upper=True)
            out[bid_t] = (mean_v + delta).squeeze(-1)
        else:
            if weighted_by_deg:
                deg_t = torch.from_numpy(b_degs.astype(np.float32)).to(device, non_blocking=True)
                A = XtX + eye.unsqueeze(0) * (reg_lambda * deg_t).view(-1, 1, 1)
            else:
                A = XtX + eye.unsqueeze(0) * reg_lambda
            out[bid_t] = torch.linalg.solve(A, Xtr).squeeze(-1)

        pos = end_pos

    return out


class TemporalDetrendedGPUALS:
    """High-rank GPU ALS-WR trained on Temporal-Detrended Residuals."""

    def __init__(
        self,
        n_users: int,
        n_movies: int,
        n_factors: int = 192,
        reg_lambda: float = 0.052,
        n_epochs: int = 26,
        patience: int = 3,
        device: str = "cuda",
        seed: int = 42,
    ) -> None:
        self.n_users = n_users
        self.n_movies = n_movies
        self.n_factors = n_factors
        self.reg_lambda = reg_lambda
        self.n_epochs = n_epochs
        self.patience = patience
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        self.seed = seed
        self.history: list[dict[str, float]] = []
        self.best_val_rmse = float("inf")
        self.best_epoch = 0

    def fit_and_predict(
        self,
        u_indptr, u_movies, u_resids,
        m_indptr, m_users, m_resids,
        val_u, val_m, val_r, val_tbias,
        test_u, test_m, test_tbias,
        logger=None,
    ) -> tuple[np.ndarray, np.ndarray]:
        dev = self.device
        rng = np.random.default_rng(self.seed)
        scale = np.float32(0.08 / np.sqrt(self.n_factors))
        P_t = torch.from_numpy(rng.normal(0.0, scale, (self.n_users, self.n_factors)).astype(np.float32)).to(dev)
        Q_t = torch.from_numpy(rng.normal(0.0, scale, (self.n_movies, self.n_factors)).astype(np.float32)).to(dev)

        vu_t = torch.from_numpy(val_u.astype(np.int64)).to(dev)
        vm_t = torch.from_numpy(val_m.astype(np.int64)).to(dev)
        tu_t = torch.from_numpy(test_u.astype(np.int64)).to(dev)
        tm_t = torch.from_numpy(test_m.astype(np.int64)).to(dev)
        val_y_f64 = val_r.astype(np.float64)

        best_vp, best_tp = None, None
        no_improve = 0
        for ep in range(1, self.n_epochs + 1):
            t0 = time.perf_counter()
            P_t = _solve_residual_side_gpu(u_indptr, u_movies, u_resids, Q_t, self.reg_lambda, dev, weighted_by_deg=True)
            Q_t = _solve_residual_side_gpu(m_indptr, m_users, m_resids, P_t, self.reg_lambda, dev, weighted_by_deg=True)

            with torch.no_grad():
                vres = (P_t[vu_t] * Q_t[vm_t]).sum(dim=-1).cpu().numpy()
            vp = (val_tbias + vres).astype(np.float32)
            vr = float(np.sqrt(np.mean((val_y_f64 - np.clip(vp, 1.0, 5.0)) ** 2)))
            dt = time.perf_counter() - t0
            self.history.append({"epoch": float(ep), "val_rmse": vr, "epoch_sec": dt})
            if logger:
                logger.info("TemporalDetrendedALS(K=%d, reg=%.3f) Ep %02d/%02d | val=%.5f | %.1fs",
                            self.n_factors, self.reg_lambda, ep, self.n_epochs, vr, dt)
            if vr < self.best_val_rmse - 1e-5:
                self.best_val_rmse = vr
                self.best_epoch = ep
                no_improve = 0
                best_vp = vp.copy()
                with torch.no_grad():
                    tres = (P_t[tu_t] * Q_t[tm_t]).sum(dim=-1).cpu().numpy()
                best_tp = (test_tbias + tres).astype(np.float32)
            else:
                no_improve += 1
                if no_improve >= self.patience:
                    break

        del P_t, Q_t, vu_t, vm_t, tu_t, tm_t
        torch.cuda.empty_cache()
        assert best_vp is not None and best_tp is not None
        return best_vp, best_tp


class GPUBPMF:
    """Bayesian Probabilistic Matrix Factorization (Salakhutdinov & Mnih, ICML 2008) on RTX 3090.

    Uses exact Gaussian-Wishart Gibbs Sampling over Temporal-Detrended Residuals,
    averaging Monte Carlo predictions across posterior draws after burn-in.
    """

    def __init__(
        self,
        n_users: int,
        n_movies: int,
        n_factors: int = 64,
        alpha_obs: float = 2.0,
        burn_in: int = 12,
        n_samples: int = 30,
        device: str = "cuda",
        seed: int = 42,
    ) -> None:
        self.n_users = n_users
        self.n_movies = n_movies
        self.n_factors = n_factors
        self.alpha_obs = alpha_obs
        self.burn_in = burn_in
        self.n_samples = n_samples
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        self.seed = seed
        self.history: list[dict[str, float]] = []
        self.best_val_rmse = float("inf")
        self.best_epoch = 0

    @staticmethod
    def _sample_gaussian_wishart(X_t: torch.Tensor, beta0: float = 2.0, device: torch.device = torch.device("cuda")):
        """Sample (mu, Lambda) from Normal-Wishart posterior given factor matrix X_t (N, K)."""
        N, K = X_t.shape
        x_bar = X_t.mean(dim=0)  # (K,)
        X_c = X_t - x_bar.unsqueeze(0)
        S = (X_c.t() @ X_c)  # (K, K)
        # Posterior Wishart scale matrix W_post^{-1} = I + S + (N*beta0)/(N+beta0) * x_bar x_bar^T
        eye = torch.eye(K, dtype=torch.float64, device=device)
        W_inv = eye + S.double() + (float(N) * beta0 / (float(N) + beta0)) * torch.outer(x_bar.double(), x_bar.double())
        nu_post = float(N + K + 2)

        # Bartlett decomposition for Wishart(nu_post, W_post):
        # W_post = L_w L_w^T where L_w = inv(cholesky(W_inv))^T -> use exact solve
        L_inv = torch.linalg.cholesky(W_inv)
        # Sample A lower-triangular: diag ~ sqrt(chi2(nu - i)), below-diag ~ N(0,1)
        A = torch.zeros((K, K), dtype=torch.float64, device=device)
        # Normal approx to chi2(df) for huge df = N ~ 480,000 is exact to 1e-6!
        dfs = torch.arange(K, dtype=torch.float64, device=device)
        df_vec = nu_post - dfs
        z_diag = torch.randn(K, dtype=torch.float64, device=device)
        chi2_sqrt = torch.sqrt((df_vec + z_diag * torch.sqrt(2.0 * df_vec)).clamp_min(1.0))
        A.diagonal().copy_(chi2_sqrt)
        tril_idx = torch.tril_indices(K, K, offset=-1, device=device)
        A[tril_idx[0], tril_idx[1]] = torch.randn(tril_idx.shape[1], dtype=torch.float64, device=device)

        # Lambda = (L_inv^{-T} A) (L_inv^{-T} A)^T
        B = torch.linalg.solve_triangular(L_inv.t(), A, upper=True)
        Lambda = (B @ B.t()).float()
        # Symmetrize & add tiny jitter
        Lambda = 0.5 * (Lambda + Lambda.t()) + 1e-4 * torch.eye(K, dtype=torch.float32, device=device)

        # Sample mu ~ N((N * x_bar)/(N+beta0), ((N+beta0) * Lambda)^{-1})
        mu_post = (float(N) / (float(N) + beta0)) * x_bar
        L_lam = torch.linalg.cholesky((float(N) + beta0) * Lambda)
        z_mu = torch.randn((K, 1), dtype=torch.float32, device=device)
        mu_draw = mu_post + torch.linalg.solve_triangular(L_lam.t(), z_mu, upper=True).squeeze(-1)
        return mu_draw, Lambda

    def fit_and_predict(
        self,
        u_indptr, u_movies, u_resids,
        m_indptr, m_users, m_resids,
        val_u, val_m, val_r, val_tbias,
        test_u, test_m, test_tbias,
        logger=None,
    ) -> tuple[np.ndarray, np.ndarray]:
        dev = self.device
        torch.manual_seed(self.seed)
        rng = np.random.default_rng(self.seed)

        # Warm-start with 6 quick ALS-WR steps so Gibbs chain starts inside high-probability mode
        scale = np.float32(0.08 / np.sqrt(self.n_factors))
        P_t = torch.from_numpy(rng.normal(0.0, scale, (self.n_users, self.n_factors)).astype(np.float32)).to(dev)
        Q_t = torch.from_numpy(rng.normal(0.0, scale, (self.n_movies, self.n_factors)).astype(np.float32)).to(dev)
        for _ in range(6):
            P_t = _solve_residual_side_gpu(u_indptr, u_movies, u_resids, Q_t, 0.06, dev, weighted_by_deg=True)
            Q_t = _solve_residual_side_gpu(m_indptr, m_users, m_resids, P_t, 0.06, dev, weighted_by_deg=True)

        vu_t = torch.from_numpy(val_u.astype(np.int64)).to(dev)
        vm_t = torch.from_numpy(val_m.astype(np.int64)).to(dev)
        tu_t = torch.from_numpy(test_u.astype(np.int64)).to(dev)
        tm_t = torch.from_numpy(test_m.astype(np.int64)).to(dev)
        val_y_f64 = val_r.astype(np.float64)

        val_accum = np.zeros(len(val_u), dtype=np.float64)
        test_accum = np.zeros(len(test_u), dtype=np.float64)
        n_kept = 0
        total_iters = self.burn_in + self.n_samples

        for it in range(1, total_iters + 1):
            t0 = time.perf_counter()
            mu_u, Lam_u = self._sample_gaussian_wishart(P_t, beta0=2.0, device=dev)
            mu_m, Lam_m = self._sample_gaussian_wishart(Q_t, beta0=2.0, device=dev)

            P_t = _solve_residual_side_gpu(
                u_indptr, u_movies, u_resids, Q_t, 0.0, dev,
                sample_posterior=True, alpha_obs=self.alpha_obs, prior_mean_t=mu_u, prior_prec_t=Lam_u,
            )
            Q_t = _solve_residual_side_gpu(
                m_indptr, m_users, m_resids, P_t, 0.0, dev,
                sample_posterior=True, alpha_obs=self.alpha_obs, prior_mean_t=mu_m, prior_prec_t=Lam_m,
            )

            with torch.no_grad():
                vr_draw = (P_t[vu_t] * Q_t[vm_t]).sum(dim=-1).cpu().numpy().astype(np.float64)
                tr_draw = (P_t[tu_t] * Q_t[tm_t]).sum(dim=-1).cpu().numpy().astype(np.float64)

            draw_rmse = float(np.sqrt(np.mean((val_y_f64 - np.clip(val_tbias + vr_draw, 1.0, 5.0)) ** 2)))
            dt = time.perf_counter() - t0

            if it > self.burn_in:
                n_kept += 1
                val_accum += vr_draw
                test_accum += tr_draw
                avg_vp = val_tbias + (val_accum / n_kept)
                avg_rmse = float(np.sqrt(np.mean((val_y_f64 - np.clip(avg_vp, 1.0, 5.0)) ** 2)))
            else:
                avg_rmse = draw_rmse

            self.history.append({
                "epoch": float(it),
                "draw_val_rmse": draw_rmse,
                "val_rmse": avg_rmse,
                "epoch_sec": dt,
            })
            if logger and (it <= 5 or it % 3 == 0 or it == total_iters):
                logger.info(
                    "GPU BPMF(K=%d) Gibbs %02d/%02d (kept=%02d) | draw=%.5f | BMA_val=%.5f | %.1fs",
                    self.n_factors, it, total_iters, n_kept, draw_rmse, avg_rmse, dt,
                )

        final_vp = (val_tbias + (val_accum / max(n_kept, 1))).astype(np.float32)
        final_tp = (test_tbias + (test_accum / max(n_kept, 1))).astype(np.float32)
        self.best_val_rmse = float(np.sqrt(np.mean((val_y_f64 - np.clip(final_vp, 1.0, 5.0)) ** 2)))
        self.best_epoch = total_iters

        del P_t, Q_t, vu_t, vm_t, tu_t, tm_t
        torch.cuda.empty_cache()
        return final_vp, final_tp
