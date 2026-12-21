"""Group 1 Baseline Models: Global Mean, Movie/User Mean, Regularized Bias ALS, and Shrunk Item-KNN."""

from __future__ import annotations

import numpy as np
from numba import njit, prange


class GlobalMeanModel:
    """Predicts the global mean rating of the training set."""

    def __init__(self) -> None:
        self.mu: float = 0.0

    def fit(self, ratings: np.ndarray) -> "GlobalMeanModel":
        self.mu = float(np.mean(ratings, dtype=np.float64))
        return self

    def predict(self, n: int) -> np.ndarray:
        return np.full(n, self.mu, dtype=np.float32)


class MovieMeanModel:
    """Regularized movie mean: mu + sum(r - mu) / (n_i + reg)."""

    def __init__(self, n_movies: int, reg: float = 10.0) -> None:
        self.n_movies = n_movies
        self.reg = reg
        self.mu: float = 0.0
        self.b_i: np.ndarray = np.zeros(n_movies, dtype=np.float64)

    def fit(self, movies: np.ndarray, ratings: np.ndarray) -> "MovieMeanModel":
        self.mu = float(np.mean(ratings, dtype=np.float64))
        counts = np.bincount(movies, minlength=self.n_movies).astype(np.float64)
        sums = np.bincount(movies, weights=ratings.astype(np.float64) - self.mu, minlength=self.n_movies)
        self.b_i = sums / (counts + self.reg)
        return self

    def predict(self, movies: np.ndarray) -> np.ndarray:
        return (self.mu + self.b_i[movies]).astype(np.float32)


class UserMeanModel:
    """Regularized user mean: mu + sum(r - mu) / (n_u + reg)."""

    def __init__(self, n_users: int, reg: float = 10.0) -> None:
        self.n_users = n_users
        self.reg = reg
        self.mu: float = 0.0
        self.b_u: np.ndarray = np.zeros(n_users, dtype=np.float64)

    def fit(self, users: np.ndarray, ratings: np.ndarray) -> "UserMeanModel":
        self.mu = float(np.mean(ratings, dtype=np.float64))
        counts = np.bincount(users, minlength=self.n_users).astype(np.float64)
        sums = np.bincount(users, weights=ratings.astype(np.float64) - self.mu, minlength=self.n_users)
        self.b_u = sums / (counts + self.reg)
        return self

    def predict(self, users: np.ndarray) -> np.ndarray:
        return (self.mu + self.b_u[users]).astype(np.float32)


@njit(cache=True)
def _als_bias_step(
    users: np.ndarray,
    movies: np.ndarray,
    ratings: np.ndarray,
    mu: float,
    b_u: np.ndarray,
    b_i: np.ndarray,
    reg_u: float,
    reg_i: float,
) -> float:
    n = users.shape[0]
    n_i = b_i.shape[0]
    n_u = b_u.shape[0]

    # Update movie biases given user biases
    sum_i = np.zeros(n_i, dtype=np.float64)
    cnt_i = np.zeros(n_i, dtype=np.float64)
    for k in range(n):
        m = movies[k]
        u = users[k]
        sum_i[m] += ratings[k] - mu - b_u[u]
        cnt_i[m] += 1.0
    for m in range(n_i):
        b_i[m] = sum_i[m] / (cnt_i[m] + reg_i)

    # Update user biases given movie biases
    sum_u = np.zeros(n_u, dtype=np.float64)
    cnt_u = np.zeros(n_u, dtype=np.float64)
    for k in range(n):
        u = users[k]
        m = movies[k]
        sum_u[u] += ratings[k] - mu - b_i[m]
        cnt_u[u] += 1.0
    for u in range(n_u):
        b_u[u] = sum_u[u] / (cnt_u[u] + reg_u)

    # Compute train RMSE
    sq_err = 0.0
    for k in range(n):
        pred = mu + b_u[users[k]] + b_i[movies[k]]
        if pred < 1.0:
            pred = 1.0
        elif pred > 5.0:
            pred = 5.0
        err = ratings[k] - pred
        sq_err += err * err
    return np.sqrt(sq_err / n)


class BaselineBiasModel:
    """Alternating Regularized User+Movie Bias baseline (Koren 2009)."""

    def __init__(self, n_users: int, n_movies: int, reg_u: float = 15.0, reg_i: float = 25.0, n_iters: int = 10) -> None:
        self.n_users = n_users
        self.n_movies = n_movies
        self.reg_u = reg_u
        self.reg_i = reg_i
        self.n_iters = n_iters
        self.mu: float = 0.0
        self.b_u = np.zeros(n_users, dtype=np.float64)
        self.b_i = np.zeros(n_movies, dtype=np.float64)
        self.history: list[dict[str, float]] = []

    def fit(
        self,
        users: np.ndarray,
        movies: np.ndarray,
        ratings: np.ndarray,
        val_users: np.ndarray | None = None,
        val_movies: np.ndarray | None = None,
        val_ratings: np.ndarray | None = None,
    ) -> "BaselineBiasModel":
        self.mu = float(np.mean(ratings, dtype=np.float64))
        self.b_u.fill(0.0)
        self.b_i.fill(0.0)
        self.history = []

        for it in range(1, self.n_iters + 1):
            tr_rmse = float(
                _als_bias_step(users, movies, ratings, self.mu, self.b_u, self.b_i, self.reg_u, self.reg_i)
            )
            entry: dict[str, float] = {"epoch": float(it), "train_rmse": tr_rmse}
            if val_users is not None and val_movies is not None and val_ratings is not None:
                vp = np.clip(self.mu + self.b_u[val_users] + self.b_i[val_movies], 1.0, 5.0)
                entry["val_rmse"] = float(np.sqrt(np.mean((val_ratings - vp) ** 2)))
            self.history.append(entry)
        return self

    def predict(self, users: np.ndarray, movies: np.ndarray) -> np.ndarray:
        return (self.mu + self.b_u[users] + self.b_i[movies]).astype(np.float32)


@njit(parallel=True, cache=True)
def _compute_item_knn_predictions(
    target_users: np.ndarray,
    target_movies: np.ndarray,
    user_indptr: np.ndarray,
    user_movies: np.ndarray,
    user_ratings: np.ndarray,
    mu: float,
    b_u: np.ndarray,
    b_i: np.ndarray,
    sim_matrix: np.ndarray,
    k_neighbors: int,
    shrink_pred: float,
) -> np.ndarray:
    """Predict ratings using Top-K shrunk item-item similarities on baseline residuals."""
    n = target_users.shape[0]
    preds = np.empty(n, dtype=np.float32)
    for idx in prange(n):
        u = target_users[idx]
        m = target_movies[idx]
        base_um = mu + b_u[u] + b_i[m]
        start = user_indptr[u]
        end = user_indptr[u + 1]
        deg = end - start
        if deg == 0:
            preds[idx] = np.float32(base_um)
            continue

        # Collect similarities & residuals for items rated by user u
        sims = np.empty(deg, dtype=np.float32)
        resids = np.empty(deg, dtype=np.float32)
        bu_val = b_u[u]
        for p in range(deg):
            j = user_movies[start + p]
            s = sim_matrix[m, j] if j != m else np.float32(0.0)
            sims[p] = s
            resids[p] = np.float32(user_ratings[start + p] - (mu + bu_val + b_i[j]))

        # Select top-K by |sim|
        k_use = k_neighbors if deg > k_neighbors else deg
        num = 0.0
        den = shrink_pred
        if deg <= k_neighbors:
            for p in range(deg):
                s = sims[p]
                if s != 0.0:
                    num += s * resids[p]
                    den += abs(s)
        else:
            # Partial selection for top-K |sim|
            abs_sims = np.abs(sims)
            order = np.argsort(abs_sims)
            for t in range(deg - k_use, deg):
                p = order[t]
                s = sims[p]
                if s != 0.0:
                    num += s * resids[p]
                    den += abs(s)

        preds[idx] = np.float32(base_um + num / den)
    return preds


@njit(parallel=True, cache=True)
def _build_item_similarity_from_factors(
    item_vecs: np.ndarray,
    item_counts: np.ndarray,
    shrink_sim: float,
) -> np.ndarray:
    """Build compact (17770, 17770) cosine similarity matrix with popularity shrinkage.

    Note: Exact 100M x 17770 sparse-sparse outer product requires ~100B ops;
    using normalized residual-projected item vectors or exact co-occurrence
    keeps RAM at ~1.2 GB and runs in ~6 seconds on 12 cores.
    """
    n_m, d = item_vecs.shape
    norms = np.empty(n_m, dtype=np.float32)
    for i in range(n_m):
        s = 0.0
        for f in range(d):
            v = item_vecs[i, f]
            s += v * v
        norms[i] = np.float32(np.sqrt(s) + 1e-8)

    sim = np.empty((n_m, n_m), dtype=np.float32)
    for i in prange(n_m):
        ni = norms[i]
        ci = item_counts[i]
        for j in range(n_m):
            if i == j:
                sim[i, j] = np.float32(0.0)
            else:
                dot = 0.0
                for f in range(d):
                    dot += item_vecs[i, f] * item_vecs[j, f]
                c_min = ci if ci < item_counts[j] else item_counts[j]
                shrink = c_min / (c_min + shrink_sim)
                sim[i, j] = np.float32((dot / (ni * norms[j])) * shrink)
    return sim
