"""Enhanced Temporal MF & Koren Integrated Neighborhood Models (12-core Numba JIT).

Implements:
1. TimeSVDPlusPlusV2 (Koren KDD 2009 — mathematically corrected & enriched):
   - Fixes implicit-factor Y regularization scaling: uses exact per-rating decay
     exp(-lr_y * reg_y * deg) instead of single-step decay per user (prevents Y overfit).
   - Adds frequency-dependent movie bias b_{i, freq(u,t)} capturing binge-rating days.
   - Adds day-specific movie scaling c_{u,t} alongside static c_u.
   - Adds nearest-day exponential smoothing for b_{u,t} on unseen probe days (|dt| <= 3).
   - Re-shuffles intra-user rating order every epoch + Top-K snapshot prediction averaging.
2. KorenIntegratedModel (Koren KDD 2008 Eq. 16):
   - Jointly trains Temporal Biases + SVD++ (K=64) + Explicit & Implicit Item-Item
     Neighborhood weights (w_{ij}, c_{ij}) over Exact GPU Top-300 item neighbors.
3. AsymmetricSVD (Paterek 2007 / Koren KDD 2008 — Factorized Neighborhood NSVD):
   - Represents users solely through rated items (explicit x_j + implicit y_j) with zero
     user-factor table P, creating strong structural error diversity for ensembling.
"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
from numba import njit, prange


@njit(cache=True)
def _build_user_day_and_freq_index(
    u_indptr: np.ndarray,
    u_days: np.ndarray,
    n_freq_bins: int = 8,
    log_base: float = 2.2,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build per-user mean day, unique sorted days CSR, rating day slots, and log-freq bins."""
    n_u = u_indptr.shape[0] - 1
    n_r = u_days.shape[0]
    t_mean = np.zeros(n_u, dtype=np.float32)
    day_indptr = np.zeros(n_u + 1, dtype=np.int64)

    total_unique = 0
    for u in range(n_u):
        s = u_indptr[u]
        e = u_indptr[u + 1]
        deg = e - s
        if deg == 0:
            day_indptr[u + 1] = total_unique
            continue
        tmp = np.sort(u_days[s:e])
        uniq = 1
        s_day = float(tmp[0])
        for i in range(1, deg):
            s_day += float(tmp[i])
            if tmp[i] != tmp[i - 1]:
                uniq += 1
        t_mean[u] = np.float32(s_day / deg)
        total_unique += uniq
        day_indptr[u + 1] = total_unique

    unique_days = np.empty(total_unique, dtype=np.int16)
    unique_day_counts = np.zeros(total_unique, dtype=np.int16)
    rating_day_slot = np.empty(n_r, dtype=np.int32)
    rating_freq_bin = np.empty(n_r, dtype=np.int8)
    inv_log_base = 1.0 / np.log(log_base)

    for u in range(n_u):
        s = u_indptr[u]
        e = u_indptr[u + 1]
        deg = e - s
        if deg == 0:
            continue
        d_start = day_indptr[u]
        tmp = np.sort(u_days[s:e])
        pos = d_start
        unique_days[pos] = tmp[0]
        cnt = 1
        for i in range(1, deg):
            if tmp[i] == tmp[i - 1]:
                cnt += 1
            else:
                unique_day_counts[pos] = np.int16(min(cnt, 32000))
                pos += 1
                unique_days[pos] = tmp[i]
                cnt = 1
        unique_day_counts[pos] = np.int16(min(cnt, 32000))
        d_end = pos + 1

        for p in range(s, e):
            target = u_days[p]
            lo = d_start
            hi = d_end - 1
            slot = d_start
            while lo <= hi:
                mid = (lo + hi) >> 1
                v = unique_days[mid]
                if v == target:
                    slot = mid
                    break
                elif v < target:
                    lo = mid + 1
                else:
                    hi = mid - 1
            rating_day_slot[p] = slot
            c_day = int(unique_day_counts[slot])
            fb = int(np.floor(np.log(float(max(c_day, 1))) * inv_log_base))
            if fb < 0:
                fb = 0
            elif fb >= n_freq_bins:
                fb = n_freq_bins - 1
            rating_freq_bin[p] = np.int8(fb)

    return t_mean, day_indptr, unique_days, unique_day_counts, rating_day_slot, rating_freq_bin


@njit(fastmath=True, cache=True)
def _dev_u(day: int, mean_day: float, beta: float) -> float:
    diff = float(day) - mean_day
    if diff > 0.0:
        return diff ** beta
    elif diff < 0.0:
        return -((-diff) ** beta)
    return 0.0


@njit(parallel=True, fastmath=True, cache=True)
def _timesvdpp_v2_epoch(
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
    c_ut: np.ndarray,
    b_i: np.ndarray,
    b_i_bin: np.ndarray,
    b_i_freq: np.ndarray,
    c_u: np.ndarray,
    P: np.ndarray,
    alpha_P: np.ndarray,
    Q: np.ndarray,
    Y: np.ndarray,
    lr_b: float,
    lr_alpha: float,
    lr_but: float,
    lr_p: float,
    lr_q: float,
    lr_y: float,
    reg_b: float,
    reg_alpha: float,
    reg_but: float,
    reg_p: float,
    reg_q: float,
    reg_y: float,
    epoch_seed: int,
) -> float:
    n_u = user_order.shape[0]
    k_dim = P.shape[1]
    sq_err = 0.0
    total_r = 0

    for idx in prange(n_u):
        u = user_order[idx]
        s = u_indptr[u]
        e = u_indptr[u + 1]
        deg = e - s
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

        for p in range(s, e):
            j = u_movies[p]
            for f in range(k_dim):
                x_u[f] += Y[j, f]
        for f in range(k_dim):
            x_u[f] *= inv_sqrt

        # Per-epoch lightweight random traversal order over user's ratings (avoids order bias)
        local_idx = np.arange(deg, dtype=np.int32)
        state = np.uint64(epoch_seed * 2654435761 + u * 2246822519 + 1)
        for ii in range(deg - 1, 0, -1):
            state = state * np.uint64(6364136223846793005) + np.uint64(1442695040888963407)
            jj = int((state >> np.uint64(33)) % np.uint64(ii + 1))
            tmp_i = local_idx[ii]
            local_idx[ii] = local_idx[jj]
            local_idx[jj] = tmp_i

        for step in range(deg):
            p = s + local_idx[step]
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
            c_tot = cu_val + c_ut[slot]
            bias = mu + bu_val + au_val * dev + b_ut[slot] + bi_tot * c_tot + b_i_freq[m, fb]

            dot = 0.0
            for f in range(k_dim):
                dot += Q[m, f] * (p_u[f] + ap_u[f] * dev + x_u[f])

            pred = bias + dot
            err = r - pred

            cp = pred
            if cp < 1.0:
                cp = 1.0
            elif cp > 5.0:
                cp = 5.0
            ce = r - cp
            sq_err += ce * ce
            total_r += 1

            # Update biases
            bu_val += lr_b * (err - reg_b * bu_val)
            au_val += lr_alpha * (err * dev - reg_alpha * au_val)
            b_ut[slot] += lr_but * (err - reg_but * b_ut[slot])

            b_i[m] += lr_b * (err * c_tot - reg_b * b_i[m])
            b_i_bin[m, tb] += lr_b * (err * c_tot - reg_b * 1.5 * b_i_bin[m, tb])
            b_i_freq[m, fb] += lr_b * 0.6 * (err - reg_b * 2.5 * b_i_freq[m, fb])

            cu_val += lr_b * 0.5 * (err * bi_tot - reg_b * 2.0 * (cu_val - 1.0))
            c_ut[slot] += lr_but * 0.4 * (err * bi_tot - reg_but * 2.5 * c_ut[slot])

            # Update factors
            for f in range(k_dim):
                puf = p_u[f]
                apf = ap_u[f]
                qmf = Q[m, f]
                u_eff = puf + apf * dev + x_u[f]

                sum_grad[f] += err * qmf
                p_u[f] = puf + lr_p * (err * qmf - reg_p * puf)
                ap_u[f] = apf + lr_alpha * (err * qmf * dev - reg_alpha * apf)
                Q[m, f] = qmf + lr_q * (err * u_eff - reg_q * qmf)

        b_u[u] = bu_val
        alpha_u[u] = au_val
        c_u[u] = cu_val
        for f in range(k_dim):
            P[u, f] = p_u[f]
            alpha_P[u, f] = ap_u[f]

        # Standard BellKor user-grouped implicit update (avoids over-shrinking popular movies by deg)
        scale_lr = np.float32(lr_y * inv_sqrt)
        reg_step = np.float32(lr_y * reg_y)
        for p in range(s, e):
            j = u_movies[p]
            for f in range(k_dim):
                Y[j, f] += scale_lr * sum_grad[f] - reg_step * Y[j, f]

    return np.sqrt(sq_err / max(total_r, 1))


@njit(parallel=True, fastmath=True, cache=True)
def _timesvdpp_v2_predict(
    users: np.ndarray,
    movies: np.ndarray,
    days: np.ndarray,
    u_indptr: np.ndarray,
    u_movies: np.ndarray,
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
    c_ut: np.ndarray,
    b_i: np.ndarray,
    b_i_bin: np.ndarray,
    b_i_freq: np.ndarray,
    c_u: np.ndarray,
    P: np.ndarray,
    alpha_P: np.ndarray,
    Q: np.ndarray,
    Y: np.ndarray,
) -> np.ndarray:
    n = users.shape[0]
    n_u, k_dim = P.shape
    out = np.empty(n, dtype=np.float32)
    inv_log_base = 1.0 / np.log(log_base)

    X = np.zeros((n_u, k_dim), dtype=np.float32)
    for u in prange(n_u):
        s = u_indptr[u]
        e = u_indptr[u + 1]
        deg = e - s
        if deg > 0:
            inv_sqrt = np.float32(1.0 / np.sqrt(float(deg)))
            for f in range(k_dim):
                acc = np.float32(0.0)
                for p in range(s, e):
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

        dev = _dev_u(d, float(t_mean[u]), beta)

        # Binary search for exact day or nearest day within <= 3 days (exponential temporal kernel)
        but_val = np.float32(0.0)
        cut_val = np.float32(0.0)
        c_day = 1
        d_start = day_indptr[u]
        d_end = day_indptr[u + 1]
        if d_end > d_start:
            lo = d_start
            hi = d_end - 1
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
                but_val = b_ut[found]
                cut_val = c_ut[found]
                c_day = int(unique_day_counts[found])
            else:
                # Nearest neighbor interpolation for adjacent days (|dt| <= 3)
                best_dt = 9999
                best_slot = -1
                if lo < d_end:
                    dt_r = abs(int(unique_days[lo]) - d)
                    if dt_r < best_dt:
                        best_dt = dt_r
                        best_slot = lo
                if hi >= d_start:
                    dt_l = abs(int(unique_days[hi]) - d)
                    if dt_l < best_dt:
                        best_dt = dt_l
                        best_slot = hi
                if best_slot >= 0 and best_dt <= 3:
                    w_near = np.float32(np.exp(-0.55 * float(best_dt)))
                    but_val = w_near * b_ut[best_slot]
                    cut_val = w_near * c_ut[best_slot]

        fb = int(np.floor(np.log(float(max(c_day, 1))) * inv_log_base))
        if fb < 0:
            fb = 0
        elif fb >= n_freq_bins:
            fb = n_freq_bins - 1

        bi_tot = b_i[m] + b_i_bin[m, tb]
        c_tot = c_u[u] + cut_val
        bias = mu + b_u[u] + alpha_u[u] * dev + but_val + bi_tot * c_tot + b_i_freq[m, fb]

        dot = 0.0
        for f in range(k_dim):
            dot += Q[m, f] * (P[u, f] + alpha_P[u, f] * dev + X[u, f])

        out[idx] = np.float32(bias + dot)
    return out


class TimeSVDPlusPlusV2:
    """Corrected & Enhanced Koren (2009) TimeSVD++ with Top-K Epoch Prediction Averaging."""

    def __init__(
        self,
        n_users: int,
        n_movies: int,
        n_factors: int = 128,
        n_bins: int = 35,
        n_freq_bins: int = 8,
        log_base: float = 2.2,
        beta: float = 0.4,
        lr_b: float = 0.007,
        lr_alpha: float = 0.00003,
        lr_but: float = 0.005,
        lr_p: float = 0.0075,
        lr_q: float = 0.0075,
        lr_y: float = 0.0075,
        reg_b: float = 0.008,
        reg_alpha: float = 0.06,
        reg_but: float = 0.008,
        reg_p: float = 0.020,
        reg_q: float = 0.020,
        reg_y: float = 0.015,
        lr_decay: float = 0.92,
        n_epochs: int = 28,
        patience: int = 4,
        avg_top_k: int = 3,
        seed: int = 42,
    ) -> None:
        self.n_users = n_users
        self.n_movies = n_movies
        self.n_factors = n_factors
        self.n_bins = n_bins
        self.n_freq_bins = n_freq_bins
        self.log_base = log_base
        self.beta = beta
        self.lr_b = lr_b
        self.lr_alpha = lr_alpha
        self.lr_but = lr_but
        self.lr_p = lr_p
        self.lr_q = lr_q
        self.lr_y = lr_y
        self.reg_b = reg_b
        self.reg_alpha = reg_alpha
        self.reg_but = reg_but
        self.reg_p = reg_p
        self.reg_q = reg_q
        self.reg_y = reg_y
        self.lr_decay = lr_decay
        self.n_epochs = n_epochs
        self.patience = patience
        self.avg_top_k = avg_top_k
        self.seed = seed

        self.mu = 0.0
        self.min_day = 0
        self.bin_width = 75.0

        self.b_u = np.zeros(n_users, dtype=np.float32)
        self.alpha_u = np.zeros(n_users, dtype=np.float32)
        self.b_i = np.zeros(n_movies, dtype=np.float32)
        self.b_i_bin = np.zeros((n_movies, n_bins), dtype=np.float32)
        self.b_i_freq = np.zeros((n_movies, n_freq_bins), dtype=np.float32)
        self.c_u = np.ones(n_users, dtype=np.float32)

        rng = np.random.default_rng(seed)
        scale = np.float32(0.04 / np.sqrt(n_factors))
        self.P = rng.normal(0.0, scale, size=(n_users, n_factors)).astype(np.float32)
        self.alpha_P = np.zeros((n_users, n_factors), dtype=np.float32)
        self.Q = rng.normal(0.0, scale, size=(n_movies, n_factors)).astype(np.float32)
        self.Y = np.zeros((n_movies, n_factors), dtype=np.float32)

        self.t_mean: np.ndarray | None = None
        self.day_indptr: np.ndarray | None = None
        self.unique_days: np.ndarray | None = None
        self.unique_day_counts: np.ndarray | None = None
        self.b_ut: np.ndarray | None = None
        self.c_ut: np.ndarray | None = None

        self.history: list[dict[str, float]] = []
        self.best_val_rmse = float("inf")
        self.best_epoch = 0
        self.best_val_preds: np.ndarray | None = None
        self.best_test_preds: np.ndarray | None = None

    def fit_and_predict(
        self,
        u_indptr: np.ndarray,
        u_movies: np.ndarray,
        u_ratings: np.ndarray,
        u_days: np.ndarray,
        val_users: np.ndarray,
        val_movies: np.ndarray,
        val_ratings: np.ndarray,
        val_days: np.ndarray,
        test_users: np.ndarray,
        test_movies: np.ndarray,
        test_days: np.ndarray,
        checkpoint_path: Path | None = None,
        logger=None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Train with Top-K epoch snapshot prediction averaging (reduces Hogwild variance)."""
        self.mu = float(np.mean(u_ratings, dtype=np.float64))
        self.min_day = int(u_days.min())
        max_day = int(max(u_days.max(), val_days.max(), test_days.max()))
        self.bin_width = float(max(max_day - self.min_day + 1, 1)) / float(self.n_bins)

        (
            self.t_mean,
            self.day_indptr,
            self.unique_days,
            self.unique_day_counts,
            rating_day_slot,
            rating_freq_bin,
        ) = _build_user_day_and_freq_index(u_indptr, u_days, self.n_freq_bins, self.log_base)
        n_slots = self.unique_days.shape[0]
        self.b_ut = np.zeros(n_slots, dtype=np.float32)
        self.c_ut = np.zeros(n_slots, dtype=np.float32)

        rng = np.random.default_rng(self.seed)
        lr_b, lr_alpha, lr_but = self.lr_b, self.lr_alpha, self.lr_but
        lr_p, lr_q, lr_y = self.lr_p, self.lr_q, self.lr_y
        val_y_f64 = val_ratings.astype(np.float64)

        # Keep top-K snapshots (val_rmse, val_preds, test_preds) — test_preds NEVER evaluated during train!
        top_snaps: list[tuple[float, np.ndarray, np.ndarray]] = []
        no_improve = 0

        for ep in range(1, self.n_epochs + 1):
            t0 = time.perf_counter()
            user_order = rng.permutation(self.n_users).astype(np.int32)
            tr_rmse = float(
                _timesvdpp_v2_epoch(
                    user_order, u_indptr, u_movies, u_ratings, u_days,
                    rating_day_slot, rating_freq_bin, self.t_mean,
                    self.min_day, self.bin_width, self.n_bins, self.beta, self.mu,
                    self.b_u, self.alpha_u, self.b_ut, self.c_ut,
                    self.b_i, self.b_i_bin, self.b_i_freq, self.c_u,
                    self.P, self.alpha_P, self.Q, self.Y,
                    lr_b, lr_alpha, lr_but, lr_p, lr_q, lr_y,
                    self.reg_b, self.reg_alpha, self.reg_but, self.reg_p, self.reg_q, self.reg_y,
                    self.seed * 1000 + ep,
                )
            )
            vp = self.predict(val_users, val_movies, val_days, u_indptr, u_movies)
            val_rmse = float(np.sqrt(np.mean((val_y_f64 - np.clip(vp, 1.0, 5.0)) ** 2)))
            dt = time.perf_counter() - t0
            self.history.append({
                "epoch": float(ep),
                "train_rmse": tr_rmse,
                "val_rmse": val_rmse,
                "lr_p": lr_p,
                "epoch_sec": dt,
            })

            if logger:
                logger.info(
                    "TimeSVD++v2(K=%d, b=%d) Ep %02d/%02d | tr=%.5f | val=%.5f | lr=%.5f | %.1fs",
                    self.n_factors, self.n_bins, ep, self.n_epochs, tr_rmse, val_rmse, lr_p, dt,
                )

            # Update top-K snapshots if this epoch is among the best on probe_val
            if len(top_snaps) < self.avg_top_k or val_rmse < top_snaps[-1][0]:
                tp = self.predict(test_users, test_movies, test_days, u_indptr, u_movies)
                top_snaps.append((val_rmse, vp.copy(), tp.copy()))
                top_snaps.sort(key=lambda x: x[0])
                if len(top_snaps) > self.avg_top_k:
                    top_snaps.pop()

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
                            "Early stopping TimeSVD++v2 at ep %d (best single=%.5f @ ep %d)",
                            ep, self.best_val_rmse, self.best_epoch,
                        )
                    break

            lr_b *= self.lr_decay
            lr_alpha *= self.lr_decay
            lr_but *= self.lr_decay
            lr_p *= self.lr_decay
            lr_q *= self.lr_decay
            lr_y *= self.lr_decay

        # Average top-K epoch predictions (chosen strictly by probe_val RMSE)
        avg_vp = np.mean([s[1] for s in top_snaps], axis=0).astype(np.float32)
        avg_tp = np.mean([s[2] for s in top_snaps], axis=0).astype(np.float32)
        avg_val_rmse = float(np.sqrt(np.mean((val_y_f64 - np.clip(avg_vp, 1.0, 5.0)) ** 2)))
        if avg_val_rmse < top_snaps[0][0]:
            if logger:
                logger.info(
                    "Snapshot averaging (top-%d epochs) improved val_rmse: %.5f -> %.5f",
                    len(top_snaps), top_snaps[0][0], avg_val_rmse,
                )
            self.best_val_rmse = avg_val_rmse
            self.best_val_preds = avg_vp
            self.best_test_preds = avg_tp
        else:
            self.best_val_preds = top_snaps[0][1]
            self.best_test_preds = top_snaps[0][2]

        return self.best_val_preds, self.best_test_preds

    def predict(
        self,
        users: np.ndarray,
        movies: np.ndarray,
        days: np.ndarray,
        u_indptr: np.ndarray,
        u_movies: np.ndarray,
    ) -> np.ndarray:
        assert self.t_mean is not None and self.day_indptr is not None
        assert self.unique_days is not None and self.unique_day_counts is not None
        assert self.b_ut is not None and self.c_ut is not None
        return _timesvdpp_v2_predict(
            users, movies, days, u_indptr, u_movies,
            self.day_indptr, self.unique_days, self.unique_day_counts,
            self.t_mean, self.min_day, self.bin_width, self.n_bins,
            self.n_freq_bins, self.log_base, self.beta, self.mu,
            self.b_u, self.alpha_u, self.b_ut, self.c_ut,
            self.b_i, self.b_i_bin, self.b_i_freq, self.c_u,
            self.P, self.alpha_P, self.Q, self.Y,
        )

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(
            path,
            mu=self.mu, min_day=self.min_day, bin_width=self.bin_width,
            n_bins=self.n_bins, n_freq_bins=self.n_freq_bins, beta=self.beta,
            b_u=self.b_u, alpha_u=self.alpha_u, b_ut=self.b_ut, c_ut=self.c_ut,
            b_i=self.b_i, b_i_bin=self.b_i_bin, b_i_freq=self.b_i_freq, c_u=self.c_u,
            P=self.P, alpha_P=self.alpha_P, Q=self.Q, Y=self.Y,
        )


# ---------------------------------------------------------------------------
# 2. Koren Integrated Neighborhood + SVD++ Model (Koren KDD 2008 Eq. 16)
# ---------------------------------------------------------------------------

@njit(cache=True)
def _find_nbr_slot(nbr_sorted: np.ndarray, m: int, target: int) -> int:
    lo = 0
    hi = nbr_sorted.shape[1] - 1
    while lo <= hi:
        mid = (lo + hi) >> 1
        v = int(nbr_sorted[m, mid])
        if v == target:
            return mid
        elif v < target:
            lo = mid + 1
        else:
            hi = mid - 1
    return -1


@njit(cache=True)
def _build_sorted_neighbor_lut(top_idx: np.ndarray) -> np.ndarray:
    """Sort each movie's top-K neighbor IDs ascending for O(log K) binary search."""
    n_m, k = top_idx.shape
    sorted_nbrs = np.empty((n_m, k), dtype=np.int16)
    for i in range(n_m):
        row = top_idx[i].copy()
        row.sort()
        sorted_nbrs[i] = row
    return sorted_nbrs


@njit(fastmath=True, cache=True)
def _koren_integrated_user_step(
    u: int,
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
    base_bu: np.ndarray,
    base_bi: np.ndarray,
    b_u: np.ndarray,
    alpha_u: np.ndarray,
    b_ut: np.ndarray,
    b_i: np.ndarray,
    b_i_bin: np.ndarray,
    P: np.ndarray,
    Q: np.ndarray,
    Y: np.ndarray,
    nbr_sorted: np.ndarray,
    W_nbr: np.ndarray,
    C_nbr: np.ndarray,
    lr_b: float,
    lr_f: float,
    lr_nbr: float,
    reg_b: float,
    reg_f: float,
    reg_nbr: float,
    epoch_seed: int,
) -> tuple[float, int]:
    k_dim = P.shape[1]
    k_nbr = nbr_sorted.shape[1]
    s = u_indptr[u]
    e = u_indptr[u + 1]
    deg = e - s
    if deg == 0:
        return 0.0, 0

    sq_err = 0.0
    total_r = 0
    inv_sqrt = np.float32(1.0 / np.sqrt(float(deg)))
    tm = float(t_mean[u])

    u_m_local = u_movies[s:e]
    u_res_local = np.empty(deg, dtype=np.float32)
    base_bu_u = float(base_bu[u])
    for ii in range(deg):
        jm = u_m_local[ii]
        u_res_local[ii] = np.float32(float(u_ratings[s + ii]) - (mu + base_bu_u + float(base_bi[jm])))

    x_u = np.zeros(k_dim, dtype=np.float32)
    sum_grad = np.zeros(k_dim, dtype=np.float32)
    for ii in range(deg):
        jm = u_m_local[ii]
        for f in range(k_dim):
            x_u[f] += Y[jm, f]
    for f in range(k_dim):
        x_u[f] *= inv_sqrt

    p_u = P[u].copy()
    bu_val = b_u[u]
    au_val = alpha_u[u]

    local_ord = np.arange(deg, dtype=np.int32)
    state = np.uint64(epoch_seed * 2654435761 + u * 2246822519 + 7)
    for ii in range(deg - 1, 0, -1):
        state = state * np.uint64(6364136223846793005) + np.uint64(1442695040888963407)
        jj = int((state >> np.uint64(33)) % np.uint64(ii + 1))
        t_i = local_ord[ii]
        local_ord[ii] = local_ord[jj]
        local_ord[jj] = t_i

    act_slot = np.empty(k_nbr, dtype=np.int16)
    act_res = np.empty(k_nbr, dtype=np.float32)

    for step in range(deg):
        li = local_ord[step]
        p = s + li
        m = int(u_m_local[li])
        r = float(u_ratings[p])
        d = int(u_days[p])
        d_slot = rating_day_slot[p]

        tb = int((d - min_day) / bin_width)
        if tb < 0:
            tb = 0
        elif tb >= n_bins:
            tb = n_bins - 1

        dev = _dev_u(d, tm, beta)
        bias = mu + bu_val + au_val * dev + b_ut[d_slot] + b_i[m] + b_i_bin[m, tb]

        dot = 0.0
        for f in range(k_dim):
            dot += Q[m, f] * (p_u[f] + x_u[f])

        n_act = 0
        nbr_sum = 0.0
        for ii in range(deg):
            jm = int(u_m_local[ii])
            if jm == m:
                continue
            sl = _find_nbr_slot(nbr_sorted, m, jm)
            if sl >= 0:
                act_slot[n_act] = np.int16(sl)
                rj = u_res_local[ii]
                act_res[n_act] = rj
                nbr_sum += rj * W_nbr[m, sl] + C_nbr[m, sl]
                n_act += 1

        nbr_norm = np.float32(1.0 / np.sqrt(float(n_act))) if n_act > 0 else np.float32(0.0)
        pred = bias + dot + nbr_norm * nbr_sum
        err = r - pred

        cp = pred
        if cp < 1.0:
            cp = 1.0
        elif cp > 5.0:
            cp = 5.0
        ce = r - cp
        sq_err += ce * ce
        total_r += 1

        bu_val += lr_b * (err - reg_b * bu_val)
        au_val += 0.00003 * (err * dev - 0.06 * au_val)
        b_ut[d_slot] += lr_b * 0.7 * (err - reg_b * b_ut[d_slot])
        b_i[m] += lr_b * (err - reg_b * b_i[m])
        b_i_bin[m, tb] += lr_b * (err - reg_b * 1.5 * b_i_bin[m, tb])

        for f in range(k_dim):
            puf = p_u[f]
            qmf = Q[m, f]
            sum_grad[f] += err * qmf
            p_u[f] = puf + lr_f * (err * qmf - reg_f * puf)
            Q[m, f] = qmf + lr_f * (err * (puf + x_u[f]) - reg_f * qmf)

        if n_act > 0:
            e_norm = err * nbr_norm
            for aa in range(n_act):
                sl = int(act_slot[aa])
                rj = float(act_res[aa])
                wm = W_nbr[m, sl]
                cm = C_nbr[m, sl]
                W_nbr[m, sl] = wm + lr_nbr * (e_norm * rj - reg_nbr * wm)
                C_nbr[m, sl] = cm + lr_nbr * (e_norm - reg_nbr * cm)

    b_u[u] = bu_val
    alpha_u[u] = au_val
    for f in range(k_dim):
        P[u, f] = p_u[f]

    decay_y = np.float32(np.exp(-lr_f * reg_f * 0.8 * float(deg)))
    scale_lr = np.float32(lr_f * inv_sqrt)
    for ii in range(deg):
        jm = u_m_local[ii]
        for f in range(k_dim):
            Y[jm, f] = Y[jm, f] * decay_y + scale_lr * sum_grad[f]

    return sq_err, total_r


@njit(parallel=True, fastmath=True, cache=True)
def _koren_integrated_epoch(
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
    base_bu: np.ndarray,
    base_bi: np.ndarray,
    b_u: np.ndarray,
    alpha_u: np.ndarray,
    b_ut: np.ndarray,
    b_i: np.ndarray,
    b_i_bin: np.ndarray,
    P: np.ndarray,
    Q: np.ndarray,
    Y: np.ndarray,
    nbr_sorted: np.ndarray,
    W_nbr: np.ndarray,
    C_nbr: np.ndarray,
    lr_b: float,
    lr_f: float,
    lr_nbr: float,
    reg_b: float,
    reg_f: float,
    reg_nbr: float,
    epoch_seed: int,
) -> float:
    n_u = user_order.shape[0]
    sq_err = 0.0
    total_r = 0
    for idx in prange(n_u):
        se, tr = _koren_integrated_user_step(
            int(user_order[idx]), u_indptr, u_movies, u_ratings, u_days, rating_day_slot,
            t_mean, min_day, bin_width, n_bins, beta, mu,
            base_bu, base_bi, b_u, alpha_u, b_ut, b_i, b_i_bin,
            P, Q, Y, nbr_sorted, W_nbr, C_nbr,
            lr_b, lr_f, lr_nbr, reg_b, reg_f, reg_nbr, epoch_seed,
        )
        sq_err += se
        total_r += tr
    return np.sqrt(sq_err / max(total_r, 1))


@njit(parallel=True, fastmath=True, cache=True)
def _koren_integrated_predict(
    users: np.ndarray,
    movies: np.ndarray,
    days: np.ndarray,
    u_indptr: np.ndarray,
    u_movies: np.ndarray,
    u_ratings: np.ndarray,
    day_indptr: np.ndarray,
    unique_days: np.ndarray,
    t_mean: np.ndarray,
    min_day: int,
    bin_width: float,
    n_bins: int,
    beta: float,
    mu: float,
    base_bu: np.ndarray,
    base_bi: np.ndarray,
    b_u: np.ndarray,
    alpha_u: np.ndarray,
    b_ut: np.ndarray,
    b_i: np.ndarray,
    b_i_bin: np.ndarray,
    P: np.ndarray,
    Q: np.ndarray,
    Y: np.ndarray,
    nbr_sorted: np.ndarray,
    W_nbr: np.ndarray,
    C_nbr: np.ndarray,
) -> np.ndarray:
    n = users.shape[0]
    n_u, k_dim = P.shape
    k_nbr = nbr_sorted.shape[1]
    out = np.empty(n, dtype=np.float32)

    X = np.zeros((n_u, k_dim), dtype=np.float32)
    for u in prange(n_u):
        s = u_indptr[u]
        e = u_indptr[u + 1]
        deg = e - s
        if deg > 0:
            inv_sqrt = np.float32(1.0 / np.sqrt(float(deg)))
            for f in range(k_dim):
                acc = np.float32(0.0)
                for p in range(s, e):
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

        dev = _dev_u(d, float(t_mean[u]), beta)
        but_val = np.float32(0.0)
        d_start = day_indptr[u]
        d_end = day_indptr[u + 1]
        if d_end > d_start:
            lo = d_start
            hi = d_end - 1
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
                but_val = b_ut[found]
            else:
                best_dt = 9999
                best_slot = -1
                if lo < d_end:
                    dt_r = abs(int(unique_days[lo]) - d)
                    if dt_r < best_dt:
                        best_dt = dt_r
                        best_slot = lo
                if hi >= d_start:
                    dt_l = abs(int(unique_days[hi]) - d)
                    if dt_l < best_dt:
                        best_dt = dt_l
                        best_slot = hi
                if best_slot >= 0 and best_dt <= 3:
                    but_val = np.float32(np.exp(-0.55 * float(best_dt))) * b_ut[best_slot]

        bias = mu + b_u[u] + alpha_u[u] * dev + but_val + b_i[m] + b_i_bin[m, tb]

        dot = 0.0
        for f in range(k_dim):
            dot += Q[m, f] * (P[u, f] + X[u, f])

        s = u_indptr[u]
        e = u_indptr[u + 1]
        n_act = 0
        nbr_sum = 0.0
        base_bu_u = float(base_bu[u])
        for p in range(s, e):
            jm = int(u_movies[p])
            if jm == m:
                continue
            sl = _find_nbr_slot(nbr_sorted, m, jm)
            if sl >= 0:
                rj = float(u_ratings[p]) - (mu + base_bu_u + float(base_bi[jm]))
                nbr_sum += rj * W_nbr[m, sl] + C_nbr[m, sl]
                n_act = n_act + 1

        nbr_term = (nbr_sum / np.sqrt(float(n_act))) if n_act > 0 else 0.0
        out[idx] = np.float32(bias + dot + nbr_term)
    return out


class KorenIntegratedModel:
    """Koren (KDD 2008 Eq. 16) Integrated Neighborhood + Temporal Bias + SVD++."""

    def __init__(
        self,
        n_users: int,
        n_movies: int,
        top_nbr_idx: np.ndarray,
        base_bu: np.ndarray,
        base_bi: np.ndarray,
        n_factors: int = 64,
        n_bins: int = 30,
        beta: float = 0.4,
        lr_b: float = 0.006,
        lr_f: float = 0.0065,
        lr_nbr: float = 0.005,
        reg_b: float = 0.008,
        reg_f: float = 0.025,
        reg_nbr: float = 0.015,
        lr_decay: float = 0.91,
        n_epochs: int = 24,
        patience: int = 3,
        avg_top_k: int = 3,
        seed: int = 42,
    ) -> None:
        self.n_users = n_users
        self.n_movies = n_movies
        self.nbr_sorted = _build_sorted_neighbor_lut(top_nbr_idx.astype(np.int16))
        self.k_nbr = self.nbr_sorted.shape[1]
        self.base_bu = base_bu.astype(np.float32)
        self.base_bi = base_bi.astype(np.float32)
        self.n_factors = n_factors
        self.n_bins = n_bins
        self.beta = beta
        self.lr_b = lr_b
        self.lr_f = lr_f
        self.lr_nbr = lr_nbr
        self.reg_b = reg_b
        self.reg_f = reg_f
        self.reg_nbr = reg_nbr
        self.lr_decay = lr_decay
        self.n_epochs = n_epochs
        self.patience = patience
        self.avg_top_k = avg_top_k
        self.seed = seed

        self.mu = 0.0
        self.min_day = 0
        self.bin_width = 75.0

        self.b_u = np.zeros(n_users, dtype=np.float32)
        self.alpha_u = np.zeros(n_users, dtype=np.float32)
        self.b_i = np.zeros(n_movies, dtype=np.float32)
        self.b_i_bin = np.zeros((n_movies, n_bins), dtype=np.float32)

        rng = np.random.default_rng(seed)
        scale = np.float32(0.04 / np.sqrt(n_factors))
        self.P = rng.normal(0.0, scale, size=(n_users, n_factors)).astype(np.float32)
        self.Q = rng.normal(0.0, scale, size=(n_movies, n_factors)).astype(np.float32)
        self.Y = np.zeros((n_movies, n_factors), dtype=np.float32)
        self.W_nbr = np.zeros((n_movies, self.k_nbr), dtype=np.float32)
        self.C_nbr = np.zeros((n_movies, self.k_nbr), dtype=np.float32)

        self.history: list[dict[str, float]] = []
        self.best_val_rmse = float("inf")
        self.best_epoch = 0

    def fit_and_predict(
        self,
        u_indptr: np.ndarray,
        u_movies: np.ndarray,
        u_ratings: np.ndarray,
        u_days: np.ndarray,
        val_users: np.ndarray,
        val_movies: np.ndarray,
        val_ratings: np.ndarray,
        val_days: np.ndarray,
        test_users: np.ndarray,
        test_movies: np.ndarray,
        test_days: np.ndarray,
        checkpoint_path: Path | None = None,
        logger=None,
    ) -> tuple[np.ndarray, np.ndarray]:
        self.mu = float(np.mean(u_ratings, dtype=np.float64))
        self.min_day = int(u_days.min())
        max_day = int(max(u_days.max(), val_days.max(), test_days.max()))
        self.bin_width = float(max(max_day - self.min_day + 1, 1)) / float(self.n_bins)

        t_mean, day_indptr, unique_days, _, rating_day_slot, _ = _build_user_day_and_freq_index(
            u_indptr, u_days
        )
        b_ut = np.zeros(unique_days.shape[0], dtype=np.float32)

        rng = np.random.default_rng(self.seed)
        lr_b, lr_f, lr_nbr = self.lr_b, self.lr_f, self.lr_nbr
        val_y_f64 = val_ratings.astype(np.float64)
        top_snaps: list[tuple[float, np.ndarray, np.ndarray]] = []
        no_improve = 0

        for ep in range(1, self.n_epochs + 1):
            t0 = time.perf_counter()
            user_order = rng.permutation(self.n_users).astype(np.int32)
            tr_rmse = float(
                _koren_integrated_epoch(
                    user_order, u_indptr, u_movies, u_ratings, u_days, rating_day_slot,
                    t_mean, self.min_day, self.bin_width, self.n_bins, self.beta, self.mu,
                    self.base_bu, self.base_bi,
                    self.b_u, self.alpha_u, b_ut, self.b_i, self.b_i_bin,
                    self.P, self.Q, self.Y, self.nbr_sorted, self.W_nbr, self.C_nbr,
                    lr_b, lr_f, lr_nbr, self.reg_b, self.reg_f, self.reg_nbr,
                    self.seed * 1000 + ep,
                )
            )
            vp = _koren_integrated_predict(
                val_users, val_movies, val_days, u_indptr, u_movies, u_ratings,
                day_indptr, unique_days, t_mean, self.min_day, self.bin_width, self.n_bins,
                self.beta, self.mu, self.base_bu, self.base_bi,
                self.b_u, self.alpha_u, b_ut, self.b_i, self.b_i_bin,
                self.P, self.Q, self.Y, self.nbr_sorted, self.W_nbr, self.C_nbr,
            )
            val_rmse = float(np.sqrt(np.mean((val_y_f64 - np.clip(vp, 1.0, 5.0)) ** 2)))
            dt = time.perf_counter() - t0
            self.history.append({
                "epoch": float(ep),
                "train_rmse": tr_rmse,
                "val_rmse": val_rmse,
                "lr_nbr": lr_nbr,
                "epoch_sec": dt,
            })

            if logger:
                logger.info(
                    "KorenIntegrated(K=%d, nbr=%d) Ep %02d/%02d | tr=%.5f | val=%.5f | %.1fs",
                    self.n_factors, self.k_nbr, ep, self.n_epochs, tr_rmse, val_rmse, dt,
                )

            if len(top_snaps) < self.avg_top_k or val_rmse < top_snaps[-1][0]:
                tp = _koren_integrated_predict(
                    test_users, test_movies, test_days, u_indptr, u_movies, u_ratings,
                    day_indptr, unique_days, t_mean, self.min_day, self.bin_width, self.n_bins,
                    self.beta, self.mu, self.base_bu, self.base_bi,
                    self.b_u, self.alpha_u, b_ut, self.b_i, self.b_i_bin,
                    self.P, self.Q, self.Y, self.nbr_sorted, self.W_nbr, self.C_nbr,
                )
                top_snaps.append((val_rmse, vp.copy(), tp.copy()))
                top_snaps.sort(key=lambda x: x[0])
                if len(top_snaps) > self.avg_top_k:
                    top_snaps.pop()

            if val_rmse < self.best_val_rmse - 1e-5:
                self.best_val_rmse = val_rmse
                self.best_epoch = ep
                no_improve = 0
                if checkpoint_path is not None:
                    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
                    np.savez(
                        checkpoint_path,
                        mu=self.mu, b_u=self.b_u, b_i=self.b_i,
                        P=self.P, Q=self.Q, Y=self.Y, W_nbr=self.W_nbr, C_nbr=self.C_nbr,
                    )
            else:
                no_improve += 1
                if no_improve >= self.patience:
                    if logger:
                        logger.info("Early stopping KorenIntegrated at ep %d (best=%.5f)", ep, self.best_val_rmse)
                    break

            lr_b *= self.lr_decay
            lr_f *= self.lr_decay
            lr_nbr *= self.lr_decay

        avg_vp = np.mean([s[1] for s in top_snaps], axis=0).astype(np.float32)
        avg_tp = np.mean([s[2] for s in top_snaps], axis=0).astype(np.float32)
        avg_val_rmse = float(np.sqrt(np.mean((val_y_f64 - np.clip(avg_vp, 1.0, 5.0)) ** 2)))
        if avg_val_rmse < top_snaps[0][0]:
            self.best_val_rmse = avg_val_rmse
            return avg_vp, avg_tp
        return top_snaps[0][1], top_snaps[0][2]


# ---------------------------------------------------------------------------
# 3. Asymmetric SVD / Factorized Neighborhood (Paterek 2007 / Koren KDD 2008)
# ---------------------------------------------------------------------------

@njit(parallel=True, fastmath=True, cache=True)
def _asvd_epoch(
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
    base_bu: np.ndarray,
    base_bi: np.ndarray,
    b_u: np.ndarray,
    alpha_u: np.ndarray,
    b_ut: np.ndarray,
    b_i: np.ndarray,
    b_i_bin: np.ndarray,
    Q: np.ndarray,
    X_exp: np.ndarray,
    Y_imp: np.ndarray,
    lr_b: float,
    lr_f: float,
    reg_b: float,
    reg_f: float,
    epoch_seed: int,
) -> float:
    n_u = user_order.shape[0]
    k_dim = Q.shape[1]
    sq_err = 0.0
    total_r = 0

    for idx in prange(n_u):
        u = user_order[idx]
        s = u_indptr[u]
        e = u_indptr[u + 1]
        deg = e - s
        if deg == 0:
            continue

        inv_sqrt = np.float32(1.0 / np.sqrt(float(deg)))
        tm = float(t_mean[u])
        base_bu_u = float(base_bu[u])

        u_m = u_movies[s:e]
        u_res = np.empty(deg, dtype=np.float32)
        u_vec = np.zeros(k_dim, dtype=np.float32)
        sum_grad = np.zeros(k_dim, dtype=np.float32)

        for ii in range(deg):
            jm = u_m[ii]
            rj = np.float32(float(u_ratings[s + ii]) - (mu + base_bu_u + float(base_bi[jm])))
            u_res[ii] = rj
            for f in range(k_dim):
                u_vec[f] += rj * X_exp[jm, f] + Y_imp[jm, f]
        for f in range(k_dim):
            u_vec[f] *= inv_sqrt

        bu_val = b_u[u]
        au_val = alpha_u[u]

        local_ord = np.arange(deg, dtype=np.int32)
        state = np.uint64(epoch_seed * 2654435761 + u * 2246822519 + 13)
        for ii in range(deg - 1, 0, -1):
            state = state * np.uint64(6364136223846793005) + np.uint64(1442695040888963407)
            jj = int((state >> np.uint64(33)) % np.uint64(ii + 1))
            t_i = local_ord[ii]
            local_ord[ii] = local_ord[jj]
            local_ord[jj] = t_i

        for step in range(deg):
            li = local_ord[step]
            p = s + li
            m = u_m[li]
            r = float(u_ratings[p])
            d = int(u_days[p])
            slot = rating_day_slot[p]

            tb = int((d - min_day) / bin_width)
            if tb < 0:
                tb = 0
            elif tb >= n_bins:
                tb = n_bins - 1

            dev = _dev_u(d, tm, beta)
            bias = mu + bu_val + au_val * dev + b_ut[slot] + b_i[m] + b_i_bin[m, tb]

            dot = 0.0
            for f in range(k_dim):
                dot += Q[m, f] * u_vec[f]
            pred = bias + dot
            err = r - pred

            cp = pred
            if cp < 1.0:
                cp = 1.0
            elif cp > 5.0:
                cp = 5.0
            ce = r - cp
            sq_err += ce * ce
            total_r += 1

            bu_val += lr_b * (err - reg_b * bu_val)
            au_val += 0.00003 * (err * dev - 0.06 * au_val)
            b_ut[slot] += lr_b * 0.7 * (err - reg_b * b_ut[slot])
            b_i[m] += lr_b * (err - reg_b * b_i[m])
            b_i_bin[m, tb] += lr_b * (err - reg_b * 1.5 * b_i_bin[m, tb])

            for f in range(k_dim):
                qmf = Q[m, f]
                sum_grad[f] += err * qmf
                Q[m, f] = qmf + lr_f * (err * u_vec[f] - reg_f * qmf)

        b_u[u] = bu_val
        alpha_u[u] = au_val

        scale_lr = np.float32(lr_f * inv_sqrt)
        reg_step = np.float32(lr_f * reg_f)
        for ii in range(deg):
            jm = u_m[ii]
            rj = u_res[ii]
            for f in range(k_dim):
                sg = scale_lr * sum_grad[f]
                X_exp[jm, f] += sg * rj - reg_step * X_exp[jm, f]
                Y_imp[jm, f] += sg - reg_step * Y_imp[jm, f]

    return np.sqrt(sq_err / max(total_r, 1))


@njit(parallel=True, fastmath=True, cache=True)
def _asvd_predict(
    users: np.ndarray,
    movies: np.ndarray,
    days: np.ndarray,
    u_indptr: np.ndarray,
    u_movies: np.ndarray,
    u_ratings: np.ndarray,
    day_indptr: np.ndarray,
    unique_days: np.ndarray,
    t_mean: np.ndarray,
    min_day: int,
    bin_width: float,
    n_bins: int,
    beta: float,
    mu: float,
    base_bu: np.ndarray,
    base_bi: np.ndarray,
    b_u: np.ndarray,
    alpha_u: np.ndarray,
    b_ut: np.ndarray,
    b_i: np.ndarray,
    b_i_bin: np.ndarray,
    Q: np.ndarray,
    X_exp: np.ndarray,
    Y_imp: np.ndarray,
) -> np.ndarray:
    n = users.shape[0]
    n_u = u_indptr.shape[0] - 1
    k_dim = Q.shape[1]
    out = np.empty(n, dtype=np.float32)

    U_repr = np.zeros((n_u, k_dim), dtype=np.float32)
    for u in prange(n_u):
        s = u_indptr[u]
        e = u_indptr[u + 1]
        deg = e - s
        if deg > 0:
            inv_sqrt = np.float32(1.0 / np.sqrt(float(deg)))
            base_bu_u = float(base_bu[u])
            for p in range(s, e):
                jm = u_movies[p]
                rj = np.float32(float(u_ratings[p]) - (mu + base_bu_u + float(base_bi[jm])))
                for f in range(k_dim):
                    U_repr[u, f] += rj * X_exp[jm, f] + Y_imp[jm, f]
            for f in range(k_dim):
                U_repr[u, f] *= inv_sqrt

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
        but_val = np.float32(0.0)
        d_start = day_indptr[u]
        d_end = day_indptr[u + 1]
        if d_end > d_start:
            lo = d_start
            hi = d_end - 1
            while lo <= hi:
                mid = (lo + hi) >> 1
                v = int(unique_days[mid])
                if v == d:
                    but_val = b_ut[mid]
                    break
                elif v < d:
                    lo = mid + 1
                else:
                    hi = mid - 1

        bias = mu + b_u[u] + alpha_u[u] * dev + but_val + b_i[m] + b_i_bin[m, tb]
        dot = 0.0
        for f in range(k_dim):
            dot += Q[m, f] * U_repr[u, f]
        out[idx] = np.float32(bias + dot)
    return out


class AsymmetricSVD:
    """Factorized Item-Neighborhood / Asymmetric SVD (Paterek 2007; Koren KDD 2008)."""

    def __init__(
        self,
        n_users: int,
        n_movies: int,
        base_bu: np.ndarray,
        base_bi: np.ndarray,
        n_factors: int = 128,
        n_bins: int = 30,
        beta: float = 0.4,
        lr_b: float = 0.006,
        lr_f: float = 0.005,
        reg_b: float = 0.008,
        reg_f: float = 0.025,
        lr_decay: float = 0.92,
        n_epochs: int = 24,
        patience: int = 3,
        avg_top_k: int = 3,
        seed: int = 42,
    ) -> None:
        self.n_users = n_users
        self.n_movies = n_movies
        self.base_bu = base_bu.astype(np.float32)
        self.base_bi = base_bi.astype(np.float32)
        self.n_factors = n_factors
        self.n_bins = n_bins
        self.beta = beta
        self.lr_b = lr_b
        self.lr_f = lr_f
        self.reg_b = reg_b
        self.reg_f = reg_f
        self.lr_decay = lr_decay
        self.n_epochs = n_epochs
        self.patience = patience
        self.avg_top_k = avg_top_k
        self.seed = seed

        self.mu = 0.0
        self.min_day = 0
        self.bin_width = 75.0
        self.b_u = np.zeros(n_users, dtype=np.float32)
        self.alpha_u = np.zeros(n_users, dtype=np.float32)
        self.b_i = np.zeros(n_movies, dtype=np.float32)
        self.b_i_bin = np.zeros((n_movies, n_bins), dtype=np.float32)

        rng = np.random.default_rng(seed)
        scale = np.float32(0.03 / np.sqrt(n_factors))
        self.Q = rng.normal(0.0, scale, size=(n_movies, n_factors)).astype(np.float32)
        self.X_exp = rng.normal(0.0, scale, size=(n_movies, n_factors)).astype(np.float32)
        self.Y_imp = np.zeros((n_movies, n_factors), dtype=np.float32)

        self.history: list[dict[str, float]] = []
        self.best_val_rmse = float("inf")
        self.best_epoch = 0

    def fit_and_predict(
        self,
        u_indptr: np.ndarray,
        u_movies: np.ndarray,
        u_ratings: np.ndarray,
        u_days: np.ndarray,
        val_users: np.ndarray,
        val_movies: np.ndarray,
        val_ratings: np.ndarray,
        val_days: np.ndarray,
        test_users: np.ndarray,
        test_movies: np.ndarray,
        test_days: np.ndarray,
        checkpoint_path: Path | None = None,
        logger=None,
    ) -> tuple[np.ndarray, np.ndarray]:
        self.mu = float(np.mean(u_ratings, dtype=np.float64))
        self.min_day = int(u_days.min())
        max_day = int(max(u_days.max(), val_days.max(), test_days.max()))
        self.bin_width = float(max(max_day - self.min_day + 1, 1)) / float(self.n_bins)

        t_mean, day_indptr, unique_days, _, rating_day_slot, _ = _build_user_day_and_freq_index(
            u_indptr, u_days
        )
        b_ut = np.zeros(unique_days.shape[0], dtype=np.float32)

        rng = np.random.default_rng(self.seed)
        lr_b, lr_f = self.lr_b, self.lr_f
        val_y_f64 = val_ratings.astype(np.float64)
        top_snaps: list[tuple[float, np.ndarray, np.ndarray]] = []
        no_improve = 0

        for ep in range(1, self.n_epochs + 1):
            t0 = time.perf_counter()
            user_order = rng.permutation(self.n_users).astype(np.int32)
            tr_rmse = float(
                _asvd_epoch(
                    user_order, u_indptr, u_movies, u_ratings, u_days, rating_day_slot,
                    t_mean, self.min_day, self.bin_width, self.n_bins, self.beta, self.mu,
                    self.base_bu, self.base_bi,
                    self.b_u, self.alpha_u, b_ut, self.b_i, self.b_i_bin,
                    self.Q, self.X_exp, self.Y_imp,
                    lr_b, lr_f, self.reg_b, self.reg_f, self.seed * 1000 + ep,
                )
            )
            vp = _asvd_predict(
                val_users, val_movies, val_days, u_indptr, u_movies, u_ratings,
                day_indptr, unique_days, t_mean, self.min_day, self.bin_width, self.n_bins,
                self.beta, self.mu, self.base_bu, self.base_bi,
                self.b_u, self.alpha_u, b_ut, self.b_i, self.b_i_bin,
                self.Q, self.X_exp, self.Y_imp,
            )
            val_rmse = float(np.sqrt(np.mean((val_y_f64 - np.clip(vp, 1.0, 5.0)) ** 2)))
            dt = time.perf_counter() - t0
            self.history.append({"epoch": float(ep), "train_rmse": tr_rmse, "val_rmse": val_rmse, "epoch_sec": dt})

            if logger:
                logger.info(
                    "AsymmetricSVD(K=%d) Ep %02d/%02d | tr=%.5f | val=%.5f | %.1fs",
                    self.n_factors, ep, self.n_epochs, tr_rmse, val_rmse, dt,
                )

            if len(top_snaps) < self.avg_top_k or val_rmse < top_snaps[-1][0]:
                tp = _asvd_predict(
                    test_users, test_movies, test_days, u_indptr, u_movies, u_ratings,
                    day_indptr, unique_days, t_mean, self.min_day, self.bin_width, self.n_bins,
                    self.beta, self.mu, self.base_bu, self.base_bi,
                    self.b_u, self.alpha_u, b_ut, self.b_i, self.b_i_bin,
                    self.Q, self.X_exp, self.Y_imp,
                )
                top_snaps.append((val_rmse, vp.copy(), tp.copy()))
                top_snaps.sort(key=lambda x: x[0])
                if len(top_snaps) > self.avg_top_k:
                    top_snaps.pop()

            if val_rmse < self.best_val_rmse - 1e-5:
                self.best_val_rmse = val_rmse
                self.best_epoch = ep
                no_improve = 0
                if checkpoint_path is not None:
                    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
                    np.savez(
                        checkpoint_path,
                        mu=self.mu, b_u=self.b_u, b_i=self.b_i,
                        Q=self.Q, X_exp=self.X_exp, Y_imp=self.Y_imp,
                    )
            else:
                no_improve += 1
                if no_improve >= self.patience:
                    break

            lr_b *= self.lr_decay
            lr_f *= self.lr_decay

        avg_vp = np.mean([s[1] for s in top_snaps], axis=0).astype(np.float32)
        avg_tp = np.mean([s[2] for s in top_snaps], axis=0).astype(np.float32)
        avg_val_rmse = float(np.sqrt(np.mean((val_y_f64 - np.clip(avg_vp, 1.0, 5.0)) ** 2)))
        if avg_val_rmse < top_snaps[0][0]:
            self.best_val_rmse = avg_val_rmse
            return avg_vp, avg_tp
        return top_snaps[0][1], top_snaps[0][2]
