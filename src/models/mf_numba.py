"""Group 2 Matrix Factorization & Temporal Dynamics (12-core Hogwild Parallel Numba JIT).

Implements:
1. BiasedMF (FunkSVD via Hogwild lock-free parallel user-CSR SGD, ~5-7s/epoch on 99M)
2. SVDPlusPlus (Koren KDD 2008: parallel user-grouped O(|R(u)|) implicit SGD, ~8-12s/epoch)
3. TimeSVDPlusPlus (Koren KDD 2009: temporal item bins, temporal user drift dev_u(t),
   compact observed day-specific user bias b_{u,t}, temporal user factors, frequency
   scaling c_u, and implicit feedback y_j — ~14-20s/epoch on 99M)
4. ALS_WR (Zhou et al. 2008: Weighted-Lambda Regularized Alternating Least Squares)
"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
from numba import njit, prange


@njit(parallel=True, cache=True)
def _shuffle_within_users(
    u_indptr: np.ndarray,
    u_movies: np.ndarray,
    u_ratings: np.ndarray,
    u_days: np.ndarray,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return copies of CSR arrays with each user's ratings shuffled deterministically."""
    n_u = u_indptr.shape[0] - 1
    out_m = u_movies.copy()
    out_r = u_ratings.copy()
    out_d = u_days.copy()
    for u in prange(n_u):
        s = u_indptr[u]
        e = u_indptr[u + 1]
        deg = e - s
        if deg <= 1:
            continue
        # Fast deterministic LCG per user
        state = np.uint64(seed * 2654435761 + u * 2246822519 + 1)
        for i in range(deg - 1, 0, -1):
            state = state * np.uint64(6364136223846793005) + np.uint64(1442695040888963407)
            j = int((state >> np.uint64(33)) % np.uint64(i + 1))
            pi = s + i
            pj = s + j
            tm = out_m[pi]; out_m[pi] = out_m[pj]; out_m[pj] = tm
            tr = out_r[pi]; out_r[pi] = out_r[pj]; out_r[pj] = tr
            td = out_d[pi]; out_d[pi] = out_d[pj]; out_d[pj] = td
    return out_m, out_r, out_d


# ---------------------------------------------------------------------------
# 1. Biased Matrix Factorization (Hogwild Parallel User-CSR SGD)
# ---------------------------------------------------------------------------

@njit(parallel=True, fastmath=True, cache=True)
def _biased_mf_parallel_epoch(
    user_order: np.ndarray,
    u_indptr: np.ndarray,
    u_movies: np.ndarray,
    u_ratings: np.ndarray,
    mu: float,
    b_u: np.ndarray,
    b_i: np.ndarray,
    P: np.ndarray,
    Q: np.ndarray,
    lr_b: float,
    lr_f: float,
    reg_b: float,
    reg_f: float,
) -> float:
    n_u = user_order.shape[0]
    k_dim = P.shape[1]
    sq_err = 0.0
    total_ratings = 0

    for idx in prange(n_u):
        u = user_order[idx]
        s = u_indptr[u]
        e = u_indptr[u + 1]
        if e == s:
            continue

        bu_val = b_u[u]
        p_u = P[u].copy()

        for p in range(s, e):
            m = u_movies[p]
            r = float(u_ratings[p])

            dot = 0.0
            for f in range(k_dim):
                dot += p_u[f] * Q[m, f]

            pred = mu + bu_val + b_i[m] + dot
            err = r - pred

            c_pred = pred
            if c_pred < 1.0:
                c_pred = 1.0
            elif c_pred > 5.0:
                c_pred = 5.0
            c_err = r - c_pred
            sq_err += c_err * c_err
            total_ratings += 1

            bu_val += lr_b * (err - reg_b * bu_val)
            b_i[m] += lr_b * (err - reg_b * b_i[m])

            for f in range(k_dim):
                puf = p_u[f]
                qmf = Q[m, f]
                p_u[f] = puf + lr_f * (err * qmf - reg_f * puf)
                Q[m, f] = qmf + lr_f * (err * puf - reg_f * qmf)

        b_u[u] = bu_val
        for f in range(k_dim):
            P[u, f] = p_u[f]

    return np.sqrt(sq_err / max(total_ratings, 1))


@njit(parallel=True, fastmath=True, cache=True)
def _biased_mf_predict(
    users: np.ndarray,
    movies: np.ndarray,
    mu: float,
    b_u: np.ndarray,
    b_i: np.ndarray,
    P: np.ndarray,
    Q: np.ndarray,
) -> np.ndarray:
    n = users.shape[0]
    k_dim = P.shape[1]
    out = np.empty(n, dtype=np.float32)
    for idx in prange(n):
        u = users[idx]
        m = movies[idx]
        dot = 0.0
        for f in range(k_dim):
            dot += P[u, f] * Q[m, f]
        out[idx] = np.float32(mu + b_u[u] + b_i[m] + dot)
    return out


class BiasedMF:
    """Regularized Biased Matrix Factorization (Hogwild 12-core parallel SGD)."""

    def __init__(
        self,
        n_users: int,
        n_movies: int,
        n_factors: int = 64,
        lr_b: float = 0.007,
        lr_f: float = 0.008,
        reg_b: float = 0.008,
        reg_f: float = 0.025,
        lr_decay: float = 0.94,
        n_epochs: int = 25,
        patience: int = 3,
        seed: int = 42,
    ) -> None:
        self.n_users = n_users
        self.n_movies = n_movies
        self.n_factors = n_factors
        self.lr_b = lr_b
        self.lr_f = lr_f
        self.reg_b = reg_b
        self.reg_f = reg_f
        self.lr_decay = lr_decay
        self.n_epochs = n_epochs
        self.patience = patience
        self.seed = seed

        self.mu = 0.0
        self.b_u = np.zeros(n_users, dtype=np.float32)
        self.b_i = np.zeros(n_movies, dtype=np.float32)
        rng = np.random.default_rng(seed)
        scale = np.float32(0.06 / np.sqrt(n_factors))
        self.P = rng.normal(0.0, scale, size=(n_users, n_factors)).astype(np.float32)
        self.Q = rng.normal(0.0, scale, size=(n_movies, n_factors)).astype(np.float32)
        self.history: list[dict[str, float]] = []
        self.best_val_rmse = float("inf")
        self.best_epoch = 0

    def fit_csr(
        self,
        u_indptr: np.ndarray,
        u_movies: np.ndarray,
        u_ratings: np.ndarray,
        val_users: np.ndarray,
        val_movies: np.ndarray,
        val_ratings: np.ndarray,
        checkpoint_path: Path | None = None,
        logger=None,
    ) -> "BiasedMF":
        self.mu = float(np.mean(u_ratings, dtype=np.float64))
        rng = np.random.default_rng(self.seed)
        lr_b, lr_f = self.lr_b, self.lr_f
        no_improve = 0

        for ep in range(1, self.n_epochs + 1):
            t0 = time.perf_counter()
            user_order = rng.permutation(self.n_users).astype(np.int32)
            tr_rmse = float(
                _biased_mf_parallel_epoch(
                    user_order, u_indptr, u_movies, u_ratings,
                    self.mu, self.b_u, self.b_i, self.P, self.Q,
                    lr_b, lr_f, self.reg_b, self.reg_f,
                )
            )
            val_preds = np.clip(self.predict(val_users, val_movies), 1.0, 5.0)
            val_rmse = float(np.sqrt(np.mean((val_ratings.astype(np.float64) - val_preds) ** 2)))
            dt = time.perf_counter() - t0

            self.history.append({
                "epoch": float(ep),
                "train_rmse": tr_rmse,
                "val_rmse": val_rmse,
                "lr_f": lr_f,
                "epoch_sec": dt,
            })
            if logger:
                logger.info(
                    "BiasedMF(K=%d) Ep %02d/%02d | train_rmse=%.5f | val_rmse=%.5f | lr=%.5f | %.1fs",
                    self.n_factors, ep, self.n_epochs, tr_rmse, val_rmse, lr_f, dt,
                )

            if val_rmse < self.best_val_rmse - 1e-5:
                self.best_val_rmse = val_rmse
                self.best_epoch = ep
                no_improve = 0
                if checkpoint_path is not None:
                    self.save(checkpoint_path)
            else:
                no_improve += 1
                if no_improve >= self.patience:
                    if logger:
                        logger.info("Early stopping BiasedMF at epoch %d (best=%.5f @ ep %d)", ep, self.best_val_rmse, self.best_epoch)
                    break

            lr_b *= self.lr_decay
            lr_f *= self.lr_decay

        if checkpoint_path is not None and checkpoint_path.exists():
            self.load(checkpoint_path)
        return self

    def fit(
        self,
        tr_users: np.ndarray,
        tr_movies: np.ndarray,
        tr_ratings: np.ndarray,
        val_users: np.ndarray,
        val_movies: np.ndarray,
        val_ratings: np.ndarray,
        checkpoint_path: Path | None = None,
        logger=None,
    ) -> "BiasedMF":
        """Convenience wrapper that builds user CSR from flat arrays."""
        order = np.argsort(tr_users, kind="mergesort")
        counts = np.bincount(tr_users[order], minlength=self.n_users)
        indptr = np.zeros(self.n_users + 1, dtype=np.int64)
        np.cumsum(counts, out=indptr[1:])
        return self.fit_csr(
            indptr, tr_movies[order].copy(), tr_ratings[order].copy(),
            val_users, val_movies, val_ratings, checkpoint_path, logger,
        )

    def predict(self, users: np.ndarray, movies: np.ndarray) -> np.ndarray:
        return _biased_mf_predict(users, movies, self.mu, self.b_u, self.b_i, self.P, self.Q)

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(path, mu=self.mu, b_u=self.b_u, b_i=self.b_i, P=self.P, Q=self.Q)

    def load(self, path: Path) -> None:
        d = np.load(path)
        self.mu = float(d["mu"])
        self.b_u = d["b_u"]
        self.b_i = d["b_i"]
        self.P = d["P"]
        self.Q = d["Q"]


# ---------------------------------------------------------------------------
# 2. SVD++ (Koren KDD 2008) — Parallel Hogwild User-Grouped O(|R(u)|) SGD
# ---------------------------------------------------------------------------

@njit(parallel=True, fastmath=True, cache=True)
def _svdpp_parallel_epoch(
    user_order: np.ndarray,
    u_indptr: np.ndarray,
    u_movies: np.ndarray,
    u_ratings: np.ndarray,
    mu: float,
    b_u: np.ndarray,
    b_i: np.ndarray,
    P: np.ndarray,
    Q: np.ndarray,
    Y: np.ndarray,
    lr_b: float,
    lr_f: float,
    lr_y: float,
    reg_b: float,
    reg_f: float,
    reg_y: float,
) -> float:
    n_u = user_order.shape[0]
    k_dim = P.shape[1]
    sq_err = 0.0
    total_ratings = 0

    for idx in prange(n_u):
        u = user_order[idx]
        start = u_indptr[u]
        end = u_indptr[u + 1]
        deg = end - start
        if deg == 0:
            continue

        inv_sqrt = np.float32(1.0 / np.sqrt(float(deg)))
        x_u = np.zeros(k_dim, dtype=np.float32)
        sum_grad = np.zeros(k_dim, dtype=np.float32)
        p_u = P[u].copy()
        bu_val = b_u[u]

        for p in range(start, end):
            j = u_movies[p]
            for f in range(k_dim):
                x_u[f] += Y[j, f]
        for f in range(k_dim):
            x_u[f] *= inv_sqrt

        for p in range(start, end):
            m = u_movies[p]
            r = float(u_ratings[p])

            dot = 0.0
            for f in range(k_dim):
                dot += Q[m, f] * (p_u[f] + x_u[f])

            pred = mu + bu_val + b_i[m] + dot
            err = r - pred

            c_pred = pred
            if c_pred < 1.0:
                c_pred = 1.0
            elif c_pred > 5.0:
                c_pred = 5.0
            c_err = r - c_pred
            sq_err += c_err * c_err
            total_ratings += 1

            bu_val += lr_b * (err - reg_b * bu_val)
            b_i[m] += lr_b * (err - reg_b * b_i[m])

            for f in range(k_dim):
                puf = p_u[f]
                qmf = Q[m, f]
                u_eff = puf + x_u[f]
                sum_grad[f] += err * qmf
                p_u[f] = puf + lr_f * (err * qmf - reg_f * puf)
                Q[m, f] = qmf + lr_f * (err * u_eff - reg_f * qmf)

        b_u[u] = bu_val
        for f in range(k_dim):
            P[u, f] = p_u[f]

        scale_lr = lr_y * inv_sqrt
        for p in range(start, end):
            j = u_movies[p]
            for f in range(k_dim):
                Y[j, f] += scale_lr * sum_grad[f] - lr_y * reg_y * Y[j, f]

    return np.sqrt(sq_err / max(total_ratings, 1))


@njit(parallel=True, fastmath=True, cache=True)
def _svdpp_precompute_user_eff(
    u_indptr: np.ndarray,
    u_movies: np.ndarray,
    P: np.ndarray,
    Y: np.ndarray,
) -> np.ndarray:
    n_u, k_dim = P.shape
    P_eff = np.empty((n_u, k_dim), dtype=np.float32)
    for u in prange(n_u):
        start = u_indptr[u]
        end = u_indptr[u + 1]
        deg = end - start
        if deg == 0:
            for f in range(k_dim):
                P_eff[u, f] = P[u, f]
        else:
            inv_sqrt = np.float32(1.0 / np.sqrt(float(deg)))
            for f in range(k_dim):
                acc = np.float32(0.0)
                for p in range(start, end):
                    acc += Y[u_movies[p], f]
                P_eff[u, f] = P[u, f] + inv_sqrt * acc
    return P_eff


class SVDPlusPlus:
    """Koren (2008) SVD++ with 12-core Hogwild parallel user-grouped O(|R(u)|) SGD."""

    def __init__(
        self,
        n_users: int,
        n_movies: int,
        n_factors: int = 64,
        lr_b: float = 0.007,
        lr_f: float = 0.007,
        lr_y: float = 0.007,
        reg_b: float = 0.006,
        reg_f: float = 0.022,
        reg_y: float = 0.022,
        lr_decay: float = 0.93,
        n_epochs: int = 24,
        patience: int = 3,
        seed: int = 42,
    ) -> None:
        self.n_users = n_users
        self.n_movies = n_movies
        self.n_factors = n_factors
        self.lr_b = lr_b
        self.lr_f = lr_f
        self.lr_y = lr_y
        self.reg_b = reg_b
        self.reg_f = reg_f
        self.reg_y = reg_y
        self.lr_decay = lr_decay
        self.n_epochs = n_epochs
        self.patience = patience
        self.seed = seed

        self.mu = 0.0
        self.b_u = np.zeros(n_users, dtype=np.float32)
        self.b_i = np.zeros(n_movies, dtype=np.float32)
        rng = np.random.default_rng(seed)
        scale = np.float32(0.05 / np.sqrt(n_factors))
        self.P = rng.normal(0.0, scale, size=(n_users, n_factors)).astype(np.float32)
        self.Q = rng.normal(0.0, scale, size=(n_movies, n_factors)).astype(np.float32)
        self.Y = np.zeros((n_movies, n_factors), dtype=np.float32)
        self.history: list[dict[str, float]] = []
        self.best_val_rmse = float("inf")
        self.best_epoch = 0

    def fit(
        self,
        u_indptr: np.ndarray,
        u_movies: np.ndarray,
        u_ratings: np.ndarray,
        val_users: np.ndarray,
        val_movies: np.ndarray,
        val_ratings: np.ndarray,
        checkpoint_path: Path | None = None,
        logger=None,
    ) -> "SVDPlusPlus":
        self.mu = float(np.mean(u_ratings, dtype=np.float64))
        rng = np.random.default_rng(self.seed)
        lr_b, lr_f, lr_y = self.lr_b, self.lr_f, self.lr_y
        no_improve = 0

        for ep in range(1, self.n_epochs + 1):
            t0 = time.perf_counter()
            user_order = rng.permutation(self.n_users).astype(np.int32)
            tr_rmse = float(
                _svdpp_parallel_epoch(
                    user_order, u_indptr, u_movies, u_ratings,
                    self.mu, self.b_u, self.b_i, self.P, self.Q, self.Y,
                    lr_b, lr_f, lr_y, self.reg_b, self.reg_f, self.reg_y,
                )
            )
            val_preds = np.clip(self.predict(val_users, val_movies, u_indptr, u_movies), 1.0, 5.0)
            val_rmse = float(np.sqrt(np.mean((val_ratings.astype(np.float64) - val_preds) ** 2)))
            dt = time.perf_counter() - t0

            self.history.append({
                "epoch": float(ep),
                "train_rmse": tr_rmse,
                "val_rmse": val_rmse,
                "lr_f": lr_f,
                "epoch_sec": dt,
            })
            if logger:
                logger.info(
                    "SVD++(K=%d) Ep %02d/%02d | train_rmse=%.5f | val_rmse=%.5f | lr=%.5f | %.1fs",
                    self.n_factors, ep, self.n_epochs, tr_rmse, val_rmse, lr_f, dt,
                )

            if val_rmse < self.best_val_rmse - 1e-5:
                self.best_val_rmse = val_rmse
                self.best_epoch = ep
                no_improve = 0
                if checkpoint_path is not None:
                    self.save(checkpoint_path)
            else:
                no_improve += 1
                if no_improve >= self.patience:
                    if logger:
                        logger.info("Early stopping SVD++ at epoch %d (best=%.5f @ ep %d)", ep, self.best_val_rmse, self.best_epoch)
                    break

            lr_b *= self.lr_decay
            lr_f *= self.lr_decay
            lr_y *= self.lr_decay

        if checkpoint_path is not None and checkpoint_path.exists():
            self.load(checkpoint_path)
        return self

    def predict(
        self,
        users: np.ndarray,
        movies: np.ndarray,
        u_indptr: np.ndarray,
        u_movies: np.ndarray,
    ) -> np.ndarray:
        P_eff = _svdpp_precompute_user_eff(u_indptr, u_movies, self.P, self.Y)
        return _biased_mf_predict(users, movies, self.mu, self.b_u, self.b_i, P_eff, self.Q)

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(path, mu=self.mu, b_u=self.b_u, b_i=self.b_i, P=self.P, Q=self.Q, Y=self.Y)

    def load(self, path: Path) -> None:
        d = np.load(path)
        self.mu = float(d["mu"])
        self.b_u = d["b_u"]
        self.b_i = d["b_i"]
        self.P = d["P"]
        self.Q = d["Q"]
        self.Y = d["Y"]


# ---------------------------------------------------------------------------
# 3. TimeSVD++ (Koren KDD 2009 — 12-Core Hogwild Parallel Temporal Dynamics)
# ---------------------------------------------------------------------------

@njit(cache=True)
def _build_user_day_index(
    u_indptr: np.ndarray,
    u_days: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build compact per-user unique sorted days CSR and mean rating day t_u."""
    n_u = u_indptr.shape[0] - 1
    n_r = u_days.shape[0]
    t_mean = np.zeros(n_u, dtype=np.float32)
    day_indptr = np.zeros(n_u + 1, dtype=np.int64)

    total_unique = 0
    for u in range(n_u):
        start = u_indptr[u]
        end = u_indptr[u + 1]
        deg = end - start
        if deg == 0:
            day_indptr[u + 1] = total_unique
            continue
        s_day = 0.0
        tmp = np.sort(u_days[start:end])
        uniq = 1
        s_day += tmp[0]
        for i in range(1, deg):
            s_day += tmp[i]
            if tmp[i] != tmp[i - 1]:
                uniq += 1
        t_mean[u] = np.float32(s_day / deg)
        total_unique += uniq
        day_indptr[u + 1] = total_unique

    unique_days = np.empty(total_unique, dtype=np.int16)
    rating_day_slot = np.empty(n_r, dtype=np.int32)

    for u in range(n_u):
        start = u_indptr[u]
        end = u_indptr[u + 1]
        deg = end - start
        if deg == 0:
            continue
        d_start = day_indptr[u]
        tmp = np.sort(u_days[start:end])
        pos = d_start
        unique_days[pos] = tmp[0]
        pos += 1
        for i in range(1, deg):
            if tmp[i] != tmp[i - 1]:
                unique_days[pos] = tmp[i]
                pos += 1
        d_end = pos

        for p in range(start, end):
            target = u_days[p]
            lo = d_start
            hi = d_end - 1
            while lo <= hi:
                mid = (lo + hi) >> 1
                v = unique_days[mid]
                if v == target:
                    rating_day_slot[p] = mid
                    break
                elif v < target:
                    lo = mid + 1
                else:
                    hi = mid - 1

    return t_mean, day_indptr, unique_days, rating_day_slot


@njit(fastmath=True, cache=True)
def _calc_dev(day: int, mean_day: float, beta: float) -> float:
    diff = float(day) - mean_day
    if diff > 0.0:
        return diff ** beta
    elif diff < 0.0:
        return -((-diff) ** beta)
    return 0.0


@njit(parallel=True, fastmath=True, cache=True)
def _timesvdpp_parallel_epoch(
    user_order: np.ndarray,
    u_indptr: np.ndarray,
    u_movies: np.ndarray,
    u_ratings: np.ndarray,
    u_days: np.ndarray,
    rating_day_slot: np.ndarray,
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
    c_u: np.ndarray,
    P: np.ndarray,
    alpha_P: np.ndarray,
    Q: np.ndarray,
    Y: np.ndarray,
    lr_b: float,
    lr_alpha: float,
    lr_but: float,
    lr_f: float,
    lr_y: float,
    reg_b: float,
    reg_alpha: float,
    reg_but: float,
    reg_f: float,
    reg_y: float,
) -> float:
    n_u = user_order.shape[0]
    k_dim = P.shape[1]
    sq_err = 0.0
    total_ratings = 0

    for idx in prange(n_u):
        u = user_order[idx]
        start = u_indptr[u]
        end = u_indptr[u + 1]
        deg = end - start
        if deg == 0:
            continue

        inv_sqrt = np.float32(1.0 / np.sqrt(float(deg)))
        tm = float(t_mean[u])

        x_u = np.zeros(k_dim, dtype=np.float32)
        sum_grad = np.zeros(k_dim, dtype=np.float32)
        p_u = P[u].copy()
        ap_u = alpha_P[u].copy()
        bu_val = b_u[u]
        au_val = alpha_u[u]
        cu_val = c_u[u]

        for p in range(start, end):
            j = u_movies[p]
            for f in range(k_dim):
                x_u[f] += Y[j, f]
        for f in range(k_dim):
            x_u[f] *= inv_sqrt

        for p in range(start, end):
            m = u_movies[p]
            r = float(u_ratings[p])
            d = int(u_days[p])
            slot = rating_day_slot[p]

            tb = int((d - min_day) / bin_width)
            if tb < 0:
                tb = 0
            elif tb >= n_bins:
                tb = n_bins - 1

            dev = _calc_dev(d, tm, beta)
            bi_tot = b_i[m] + b_i_bin[m, tb]
            bias = mu + bu_val + au_val * dev + b_ut[slot] + bi_tot * cu_val

            dot = 0.0
            for f in range(k_dim):
                p_ut = p_u[f] + ap_u[f] * dev + x_u[f]
                dot += Q[m, f] * p_ut

            pred = bias + dot
            err = r - pred

            c_pred = pred
            if c_pred < 1.0:
                c_pred = 1.0
            elif c_pred > 5.0:
                c_pred = 5.0
            c_err = r - c_pred
            sq_err += c_err * c_err
            total_ratings += 1

            bu_val += lr_b * (err - reg_b * bu_val)
            au_val += lr_alpha * (err * dev - reg_alpha * au_val)
            b_ut[slot] += lr_but * (err - reg_but * b_ut[slot])

            b_i[m] += lr_b * (err * cu_val - reg_b * b_i[m])
            b_i_bin[m, tb] += lr_b * (err * cu_val - reg_b * b_i_bin[m, tb])
            cu_val += lr_b * (err * bi_tot - reg_b * (cu_val - 1.0))

            for f in range(k_dim):
                puf = p_u[f]
                apf = ap_u[f]
                qmf = Q[m, f]
                u_eff = puf + apf * dev + x_u[f]

                sum_grad[f] += err * qmf
                p_u[f] = puf + lr_f * (err * qmf - reg_f * puf)
                ap_u[f] = apf + lr_alpha * (err * qmf * dev - reg_alpha * apf)
                Q[m, f] = qmf + lr_f * (err * u_eff - reg_f * qmf)

        b_u[u] = bu_val
        alpha_u[u] = au_val
        c_u[u] = cu_val
        for f in range(k_dim):
            P[u, f] = p_u[f]
            alpha_P[u, f] = ap_u[f]

        scale_lr = lr_y * inv_sqrt
        for p in range(start, end):
            j = u_movies[p]
            for f in range(k_dim):
                Y[j, f] += scale_lr * sum_grad[f] - lr_y * reg_y * Y[j, f]

    return np.sqrt(sq_err / max(total_ratings, 1))


@njit(parallel=True, fastmath=True, cache=True)
def _timesvdpp_predict(
    users: np.ndarray,
    movies: np.ndarray,
    days: np.ndarray,
    u_indptr: np.ndarray,
    u_movies: np.ndarray,
    day_indptr: np.ndarray,
    unique_days: np.ndarray,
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
    c_u: np.ndarray,
    P: np.ndarray,
    alpha_P: np.ndarray,
    Q: np.ndarray,
    Y: np.ndarray,
) -> np.ndarray:
    n = users.shape[0]
    n_u, k_dim = P.shape
    out = np.empty(n, dtype=np.float32)

    X = np.zeros((n_u, k_dim), dtype=np.float32)
    for u in prange(n_u):
        start = u_indptr[u]
        end = u_indptr[u + 1]
        deg = end - start
        if deg > 0:
            inv_sqrt = np.float32(1.0 / np.sqrt(float(deg)))
            for f in range(k_dim):
                acc = np.float32(0.0)
                for p in range(start, end):
                    acc += Y[u_movies[p], f]
                X[u, f] = inv_sqrt * acc

    for idx in prange(n):
        u = users[idx]
        m = movies[idx]
        d = int(days[idx])

        tb = int((d - min_day) / bin_width)
        if tb < 0:
            tb = 0
        elif tb >= n_bins:
            tb = n_bins - 1

        dev = _calc_dev(d, float(t_mean[u]), beta)

        but_val = np.float32(0.0)
        lo = day_indptr[u]
        hi = day_indptr[u + 1] - 1
        while lo <= hi:
            mid = (lo + hi) >> 1
            v = unique_days[mid]
            if v == d:
                but_val = b_ut[mid]
                break
            elif v < d:
                lo = mid + 1
            else:
                hi = mid - 1

        bi_tot = b_i[m] + b_i_bin[m, tb]
        bias = mu + b_u[u] + alpha_u[u] * dev + but_val + bi_tot * c_u[u]

        dot = 0.0
        for f in range(k_dim):
            dot += Q[m, f] * (P[u, f] + alpha_P[u, f] * dev + X[u, f])

        out[idx] = np.float32(bias + dot)
    return out


class TimeSVDPlusPlus:
    """Koren (2009) TimeSVD++ with 12-core Hogwild parallel SGD & compact user-day table."""

    def __init__(
        self,
        n_users: int,
        n_movies: int,
        n_factors: int = 64,
        n_bins: int = 30,
        beta: float = 0.4,
        lr_b: float = 0.007,
        lr_alpha: float = 0.00004,
        lr_but: float = 0.005,
        lr_f: float = 0.007,
        lr_y: float = 0.007,
        reg_b: float = 0.006,
        reg_alpha: float = 0.06,
        reg_but: float = 0.006,
        reg_f: float = 0.022,
        reg_y: float = 0.022,
        lr_decay: float = 0.93,
        n_epochs: int = 24,
        patience: int = 3,
        seed: int = 42,
    ) -> None:
        self.n_users = n_users
        self.n_movies = n_movies
        self.n_factors = n_factors
        self.n_bins = n_bins
        self.beta = beta
        self.lr_b = lr_b
        self.lr_alpha = lr_alpha
        self.lr_but = lr_but
        self.lr_f = lr_f
        self.lr_y = lr_y
        self.reg_b = reg_b
        self.reg_alpha = reg_alpha
        self.reg_but = reg_but
        self.reg_f = reg_f
        self.reg_y = reg_y
        self.lr_decay = lr_decay
        self.n_epochs = n_epochs
        self.patience = patience
        self.seed = seed

        self.mu = 0.0
        self.min_day = 0
        self.bin_width = 75.0

        self.b_u = np.zeros(n_users, dtype=np.float32)
        self.alpha_u = np.zeros(n_users, dtype=np.float32)
        self.b_i = np.zeros(n_movies, dtype=np.float32)
        self.b_i_bin = np.zeros((n_movies, n_bins), dtype=np.float32)
        self.c_u = np.ones(n_users, dtype=np.float32)

        rng = np.random.default_rng(seed)
        scale = np.float32(0.05 / np.sqrt(n_factors))
        self.P = rng.normal(0.0, scale, size=(n_users, n_factors)).astype(np.float32)
        self.alpha_P = np.zeros((n_users, n_factors), dtype=np.float32)
        self.Q = rng.normal(0.0, scale, size=(n_movies, n_factors)).astype(np.float32)
        self.Y = np.zeros((n_movies, n_factors), dtype=np.float32)

        self.t_mean: np.ndarray | None = None
        self.day_indptr: np.ndarray | None = None
        self.unique_days: np.ndarray | None = None
        self.b_ut: np.ndarray | None = None

        self.history: list[dict[str, float]] = []
        self.best_val_rmse = float("inf")
        self.best_epoch = 0

    def fit(
        self,
        u_indptr: np.ndarray,
        u_movies: np.ndarray,
        u_ratings: np.ndarray,
        u_days: np.ndarray,
        val_users: np.ndarray,
        val_movies: np.ndarray,
        val_ratings: np.ndarray,
        val_days: np.ndarray,
        checkpoint_path: Path | None = None,
        logger=None,
    ) -> "TimeSVDPlusPlus":
        self.mu = float(np.mean(u_ratings, dtype=np.float64))
        self.min_day = int(u_days.min())
        max_day = int(max(u_days.max(), val_days.max()))
        self.bin_width = float(max(max_day - self.min_day + 1, 1)) / float(self.n_bins)

        t_idx0 = time.perf_counter()
        self.t_mean, self.day_indptr, self.unique_days, rating_day_slot = _build_user_day_index(
            u_indptr, u_days
        )
        self.b_ut = np.zeros(self.unique_days.shape[0], dtype=np.float32)
        if logger:
            logger.info(
                "Built compact user-day table: %d unique (u,day) slots (%.1f MB) in %.1fs",
                self.unique_days.shape[0],
                self.unique_days.shape[0] * 4 / 1e6,
                time.perf_counter() - t_idx0,
            )

        rng = np.random.default_rng(self.seed)
        lr_b, lr_alpha, lr_but, lr_f, lr_y = (
            self.lr_b, self.lr_alpha, self.lr_but, self.lr_f, self.lr_y
        )
        no_improve = 0

        for ep in range(1, self.n_epochs + 1):
            t0 = time.perf_counter()
            user_order = rng.permutation(self.n_users).astype(np.int32)
            tr_rmse = float(
                _timesvdpp_parallel_epoch(
                    user_order, u_indptr, u_movies, u_ratings, u_days, rating_day_slot,
                    self.t_mean, self.min_day, self.bin_width, self.n_bins, self.beta,
                    self.mu, self.b_u, self.alpha_u, self.b_ut, self.b_i, self.b_i_bin,
                    self.c_u, self.P, self.alpha_P, self.Q, self.Y,
                    lr_b, lr_alpha, lr_but, lr_f, lr_y,
                    self.reg_b, self.reg_alpha, self.reg_but, self.reg_f, self.reg_y,
                )
            )
            val_preds = np.clip(
                self.predict(val_users, val_movies, val_days, u_indptr, u_movies), 1.0, 5.0
            )
            val_rmse = float(np.sqrt(np.mean((val_ratings.astype(np.float64) - val_preds) ** 2)))
            dt = time.perf_counter() - t0

            self.history.append({
                "epoch": float(ep),
                "train_rmse": tr_rmse,
                "val_rmse": val_rmse,
                "lr_f": lr_f,
                "epoch_sec": dt,
            })
            if logger:
                logger.info(
                    "TimeSVD++(K=%d) Ep %02d/%02d | train_rmse=%.5f | val_rmse=%.5f | lr=%.5f | %.1fs",
                    self.n_factors, ep, self.n_epochs, tr_rmse, val_rmse, lr_f, dt,
                )

            if val_rmse < self.best_val_rmse - 1e-5:
                self.best_val_rmse = val_rmse
                self.best_epoch = ep
                no_improve = 0
                if checkpoint_path is not None:
                    self.save(checkpoint_path)
            else:
                no_improve += 1
                if no_improve >= self.patience:
                    if logger:
                        logger.info(
                            "Early stopping TimeSVD++ at epoch %d (best=%.5f @ ep %d)",
                            ep, self.best_val_rmse, self.best_epoch,
                        )
                    break

            lr_b *= self.lr_decay
            lr_alpha *= self.lr_decay
            lr_but *= self.lr_decay
            lr_f *= self.lr_decay
            lr_y *= self.lr_decay

        if checkpoint_path is not None and checkpoint_path.exists():
            self.load(checkpoint_path)
        return self

    def predict(
        self,
        users: np.ndarray,
        movies: np.ndarray,
        days: np.ndarray,
        u_indptr: np.ndarray,
        u_movies: np.ndarray,
    ) -> np.ndarray:
        assert self.t_mean is not None and self.day_indptr is not None
        assert self.unique_days is not None and self.b_ut is not None
        return _timesvdpp_predict(
            users, movies, days, u_indptr, u_movies,
            self.day_indptr, self.unique_days, self.t_mean,
            self.min_day, self.bin_width, self.n_bins, self.beta,
            self.mu, self.b_u, self.alpha_u, self.b_ut,
            self.b_i, self.b_i_bin, self.c_u,
            self.P, self.alpha_P, self.Q, self.Y,
        )

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(
            path,
            mu=self.mu,
            min_day=self.min_day,
            bin_width=self.bin_width,
            n_bins=self.n_bins,
            beta=self.beta,
            b_u=self.b_u,
            alpha_u=self.alpha_u,
            b_ut=self.b_ut,
            b_i=self.b_i,
            b_i_bin=self.b_i_bin,
            c_u=self.c_u,
            P=self.P,
            alpha_P=self.alpha_P,
            Q=self.Q,
            Y=self.Y,
            t_mean=self.t_mean,
            day_indptr=self.day_indptr,
            unique_days=self.unique_days,
        )

    def load(self, path: Path) -> None:
        d = np.load(path)
        self.mu = float(d["mu"])
        self.min_day = int(d["min_day"])
        self.bin_width = float(d["bin_width"])
        self.n_bins = int(d["n_bins"])
        self.beta = float(d["beta"])
        self.b_u = d["b_u"]
        self.alpha_u = d["alpha_u"]
        self.b_ut = d["b_ut"]
        self.b_i = d["b_i"]
        self.b_i_bin = d["b_i_bin"]
        self.c_u = d["c_u"]
        self.P = d["P"]
        self.alpha_P = d["alpha_P"]
        self.Q = d["Q"]
        self.Y = d["Y"]
        self.t_mean = d["t_mean"]
        self.day_indptr = d["day_indptr"]
        self.unique_days = d["unique_days"]


# ---------------------------------------------------------------------------
# 4. ALS Matrix Factorization (Zhou et al. 2008 — Netflix Prize ALS-WR!)
# ---------------------------------------------------------------------------

@njit(parallel=True, fastmath=True, cache=True)
def _als_update_side(
    indptr: np.ndarray,
    other_idx: np.ndarray,
    ratings: np.ndarray,
    mu: float,
    self_bias: np.ndarray,
    other_bias: np.ndarray,
    self_factors: np.ndarray,
    other_factors: np.ndarray,
    reg_lambda: float,
) -> None:
    """Weighted-lambda Regularization ALS (ALS-WR, Zhou et al. 2008)."""
    n_self, k_dim = self_factors.shape
    k_aug = k_dim + 1

    for i in prange(n_self):
        start = indptr[i]
        end = indptr[i + 1]
        deg = end - start
        if deg == 0:
            self_bias[i] = np.float32(0.0)
            for f in range(k_dim):
                self_factors[i, f] = np.float32(0.0)
            continue

        A = np.zeros((k_aug, k_aug), dtype=np.float64)
        rhs = np.zeros(k_aug, dtype=np.float64)

        for p in range(start, end):
            j = other_idx[p]
            r_adj = float(ratings[p]) - mu - float(other_bias[j])
            A[0, 0] += 1.0
            rhs[0] += r_adj
            for f in range(k_dim):
                vf = float(other_factors[j, f])
                A[0, f + 1] += vf
                A[f + 1, 0] += vf
                rhs[f + 1] += r_adj * vf
                for g in range(f, k_dim):
                    A[f + 1, g + 1] += vf * float(other_factors[j, g])

        reg = reg_lambda * float(deg)
        A[0, 0] += reg * 0.5
        for f in range(k_dim):
            A[f + 1, f + 1] += reg
            for g in range(f + 1, k_dim):
                A[g + 1, f + 1] = A[f + 1, g + 1]

        sol = np.linalg.solve(A, rhs)
        self_bias[i] = np.float32(sol[0])
        for f in range(k_dim):
            self_factors[i, f] = np.float32(sol[f + 1])


class ALS_WR:
    """Alternating Least Squares with Weighted-Lambda Regularization (Zhou et al. 2008)."""

    def __init__(
        self,
        n_users: int,
        n_movies: int,
        n_factors: int = 32,
        reg_lambda: float = 0.065,
        n_epochs: int = 12,
        patience: int = 2,
        seed: int = 42,
    ) -> None:
        self.n_users = n_users
        self.n_movies = n_movies
        self.n_factors = n_factors
        self.reg_lambda = reg_lambda
        self.n_epochs = n_epochs
        self.patience = patience
        self.seed = seed

        self.mu = 0.0
        self.b_u = np.zeros(n_users, dtype=np.float32)
        self.b_i = np.zeros(n_movies, dtype=np.float32)
        rng = np.random.default_rng(seed)
        scale = np.float32(0.1 / np.sqrt(n_factors))
        self.P = rng.normal(0.0, scale, size=(n_users, n_factors)).astype(np.float32)
        self.Q = rng.normal(0.0, scale, size=(n_movies, n_factors)).astype(np.float32)
        self.history: list[dict[str, float]] = []
        self.best_val_rmse = float("inf")
        self.best_epoch = 0

    def fit(
        self,
        u_indptr: np.ndarray,
        u_movies: np.ndarray,
        u_ratings: np.ndarray,
        m_indptr: np.ndarray,
        m_users: np.ndarray,
        m_ratings: np.ndarray,
        val_users: np.ndarray,
        val_movies: np.ndarray,
        val_ratings: np.ndarray,
        checkpoint_path: Path | None = None,
        logger=None,
    ) -> "ALS_WR":
        self.mu = float(np.mean(u_ratings, dtype=np.float64))
        no_improve = 0
        for ep in range(1, self.n_epochs + 1):
            t0 = time.perf_counter()
            _als_update_side(
                u_indptr, u_movies, u_ratings, self.mu,
                self.b_u, self.b_i, self.P, self.Q, self.reg_lambda,
            )
            _als_update_side(
                m_indptr, m_users, m_ratings, self.mu,
                self.b_i, self.b_u, self.Q, self.P, self.reg_lambda,
            )
            val_preds = np.clip(self.predict(val_users, val_movies), 1.0, 5.0)
            val_rmse = float(np.sqrt(np.mean((val_ratings.astype(np.float64) - val_preds) ** 2)))
            dt = time.perf_counter() - t0
            self.history.append({"epoch": float(ep), "train_rmse": float("nan"), "val_rmse": val_rmse, "epoch_sec": dt})
            if logger:
                logger.info("ALS-WR(K=%d) Ep %02d/%02d | val_rmse=%.5f | %.1fs", self.n_factors, ep, self.n_epochs, val_rmse, dt)
            if val_rmse < self.best_val_rmse - 1e-5:
                self.best_val_rmse = val_rmse
                self.best_epoch = ep
                no_improve = 0
                if checkpoint_path is not None:
                    self.save(checkpoint_path)
            else:
                no_improve += 1
                if no_improve >= self.patience:
                    break
        if checkpoint_path is not None and checkpoint_path.exists():
            self.load(checkpoint_path)
        return self

    def predict(self, users: np.ndarray, movies: np.ndarray) -> np.ndarray:
        return _biased_mf_predict(users, movies, self.mu, self.b_u, self.b_i, self.P, self.Q)

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(path, mu=self.mu, b_u=self.b_u, b_i=self.b_i, P=self.P, Q=self.Q)

    def load(self, path: Path) -> None:
        d = np.load(path)
        self.mu = float(d["mu"])
        self.b_u = d["b_u"]
        self.b_i = d["b_i"]
        self.P = d["P"]
        self.Q = d["Q"]
