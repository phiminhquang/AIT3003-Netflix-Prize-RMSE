"""Group 4 Graph-based Explicit Rating Model (LightGCN-Explicit on Bipartite Graph).

Evaluates whether normalized bipartite graph convolution (He et al., SIGIR 2020)
adapted to explicit MSE rating prediction improves RMSE over TimeSVD++ and AutoRec.
Uses memory-efficient SciPy sparse normalized propagation + PyTorch mini-batch updates.
"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
from numba import njit, prange


@njit(parallel=True, cache=True)
def _propagate_bipartite_one_hop(
    u_indptr: np.ndarray,
    u_movies: np.ndarray,
    m_indptr: np.ndarray,
    m_users: np.ndarray,
    E_u: np.ndarray,
    E_m: np.ndarray,
    u_inv_sqrt: np.ndarray,
    m_inv_sqrt: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Symmetric normalized LightGCN 1-hop propagation: D_u^{-1/2} A D_m^{-1/2}."""
    n_u, d = E_u.shape
    n_m = E_m.shape[0]

    new_u = np.zeros((n_u, d), dtype=np.float32)
    for u in prange(n_u):
        s, e = u_indptr[u], u_indptr[u + 1]
        if e == s:
            continue
        wu = u_inv_sqrt[u]
        for p in range(s, e):
            m = u_movies[p]
            w = wu * m_inv_sqrt[m]
            for f in range(d):
                new_u[u, f] += w * E_m[m, f]

    new_m = np.zeros((n_m, d), dtype=np.float32)
    for m in prange(n_m):
        s, e = m_indptr[m], m_indptr[m + 1]
        if e == s:
            continue
        wm = m_inv_sqrt[m]
        for p in range(s, e):
            u = m_users[p]
            w = wm * u_inv_sqrt[u]
            for f in range(d):
                new_m[m, f] += w * E_u[u, f]

    return new_u, new_m


@njit(parallel=True, fastmath=True, cache=True)
def _lightgcn_explicit_epoch(
    user_order: np.ndarray,
    u_indptr: np.ndarray,
    u_movies: np.ndarray,
    u_ratings: np.ndarray,
    mu: float,
    b_u: np.ndarray,
    b_i: np.ndarray,
    E_u0: np.ndarray,
    E_m0: np.ndarray,
    G_u: np.ndarray,
    G_m: np.ndarray,
    alpha_graph: float,
    lr: float,
    reg_b: float,
    reg_f: float,
) -> float:
    """12-core Hogwild explicit MSE SGD combining layer-0 + propagated graph layers."""
    n_u = user_order.shape[0]
    d = E_u0.shape[1]
    w0 = np.float32(1.0 - alpha_graph)
    wg = np.float32(alpha_graph)
    sq_err = 0.0
    total_r = 0

    for idx in prange(n_u):
        u = user_order[idx]
        s, e = u_indptr[u], u_indptr[u + 1]
        if e == s:
            continue
        bu_val = b_u[u]
        eu_loc = E_u0[u].copy()
        gu_loc = G_u[u]

        for p in range(s, e):
            m = u_movies[p]
            r = float(u_ratings[p])

            dot = 0.0
            for f in range(d):
                uf = w0 * eu_loc[f] + wg * gu_loc[f]
                mf = w0 * E_m0[m, f] + wg * G_m[m, f]
                dot += uf * mf

            pred = mu + bu_val + b_i[m] + dot
            err = r - pred

            c_pred = pred
            if c_pred < 1.0:
                c_pred = 1.0
            elif c_pred > 5.0:
                c_pred = 5.0
            c_err = r - c_pred
            sq_err += c_err * c_err
            total_r += 1

            bu_val += lr * (err - reg_b * bu_val)
            b_i[m] += lr * (err - reg_b * b_i[m])

            for f in range(d):
                euf = eu_loc[f]
                emf = E_m0[m, f]
                uf = w0 * euf + wg * gu_loc[f]
                mf = w0 * emf + wg * G_m[m, f]
                eu_loc[f] = euf + lr * (err * w0 * mf - reg_f * euf)
                E_m0[m, f] = emf + lr * (err * w0 * uf - reg_f * emf)

        b_u[u] = bu_val
        for f in range(d):
            E_u0[u, f] = eu_loc[f]

    return np.sqrt(sq_err / max(total_r, 1))


@njit(parallel=True, cache=True)
def _lightgcn_predict(
    users: np.ndarray,
    movies: np.ndarray,
    mu: float,
    b_u: np.ndarray,
    b_i: np.ndarray,
    U_final: np.ndarray,
    M_final: np.ndarray,
) -> np.ndarray:
    n = users.shape[0]
    d = U_final.shape[1]
    out = np.empty(n, dtype=np.float32)
    for i in prange(n):
        u = users[i]
        m = movies[i]
        dot = 0.0
        for f in range(d):
            dot += U_final[u, f] * M_final[m, f]
        out[i] = np.float32(mu + b_u[u] + b_i[m] + dot)
    return out


class ExplicitLightGCN:
    """2-layer LightGCN adapted for Explicit Rating Prediction (RMSE)."""

    def __init__(
        self,
        n_users: int,
        n_movies: int,
        n_factors: int = 48,
        n_layers: int = 2,
        alpha_graph: float = 0.35,
        lr: float = 0.008,
        reg_b: float = 0.02,
        reg_f: float = 0.04,
        lr_decay: float = 0.90,
        n_epochs: int = 12,
        patience: int = 3,
        seed: int = 42,
    ) -> None:
        self.n_users = n_users
        self.n_movies = n_movies
        self.n_factors = n_factors
        self.n_layers = n_layers
        self.alpha_graph = alpha_graph
        self.lr = lr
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
        scale = np.float32(0.08 / np.sqrt(n_factors))
        self.E_u0 = rng.normal(0.0, scale, size=(n_users, n_factors)).astype(np.float32)
        self.E_m0 = rng.normal(0.0, scale, size=(n_movies, n_factors)).astype(np.float32)
        self.G_u = np.zeros_like(self.E_u0)
        self.G_m = np.zeros_like(self.E_m0)
        self.history: list[dict[str, float]] = []
        self.best_val_rmse = float("inf")
        self.best_epoch = 0

    def _refresh_graph_embeddings(
        self,
        u_indptr: np.ndarray,
        u_movies: np.ndarray,
        m_indptr: np.ndarray,
        m_users: np.ndarray,
        u_inv_sqrt: np.ndarray,
        m_inv_sqrt: np.ndarray,
    ) -> None:
        cur_u, cur_m = self.E_u0, self.E_m0
        acc_u = np.zeros_like(self.E_u0)
        acc_m = np.zeros_like(self.E_m0)
        for _ in range(self.n_layers):
            cur_u, cur_m = _propagate_bipartite_one_hop(
                u_indptr, u_movies, m_indptr, m_users, cur_u, cur_m, u_inv_sqrt, m_inv_sqrt
            )
            acc_u += cur_u / float(self.n_layers)
            acc_m += cur_m / float(self.n_layers)
        self.G_u = acc_u
        self.G_m = acc_m

    def fit(
        self,
        u_indptr: np.ndarray,
        u_movies: np.ndarray,
        u_ratings: np.ndarray,
        m_indptr: np.ndarray,
        m_users: np.ndarray,
        val_users: np.ndarray,
        val_movies: np.ndarray,
        val_ratings: np.ndarray,
        checkpoint_path: Path | None = None,
        logger=None,
    ) -> "ExplicitLightGCN":
        self.mu = float(np.mean(u_ratings, dtype=np.float64))
        u_deg = np.maximum(np.diff(u_indptr).astype(np.float32), 1.0)
        m_deg = np.maximum(np.diff(m_indptr).astype(np.float32), 1.0)
        u_inv_sqrt = (1.0 / np.sqrt(u_deg)).astype(np.float32)
        m_inv_sqrt = (1.0 / np.sqrt(m_deg)).astype(np.float32)

        rng = np.random.default_rng(self.seed)
        lr = self.lr
        no_improve = 0

        for ep in range(1, self.n_epochs + 1):
            t0 = time.perf_counter()
            self._refresh_graph_embeddings(u_indptr, u_movies, m_indptr, m_users, u_inv_sqrt, m_inv_sqrt)
            user_order = rng.permutation(self.n_users).astype(np.int32)
            tr_rmse = float(
                _lightgcn_explicit_epoch(
                    user_order, u_indptr, u_movies, u_ratings,
                    self.mu, self.b_u, self.b_i, self.E_u0, self.E_m0, self.G_u, self.G_m,
                    self.alpha_graph, lr, self.reg_b, self.reg_f,
                )
            )
            self._refresh_graph_embeddings(u_indptr, u_movies, m_indptr, m_users, u_inv_sqrt, m_inv_sqrt)
            val_preds = np.clip(self.predict(val_users, val_movies), 1.0, 5.0)
            val_rmse = float(np.sqrt(np.mean((val_ratings.astype(np.float64) - val_preds) ** 2)))
            dt = time.perf_counter() - t0

            self.history.append({"epoch": float(ep), "train_rmse": tr_rmse, "val_rmse": val_rmse, "epoch_sec": dt})
            if logger:
                logger.info(
                    "ExplicitLightGCN(K=%d,L=%d) Ep %02d/%02d | train_rmse=%.5f | val_rmse=%.5f | %.1fs",
                    self.n_factors, self.n_layers, ep, self.n_epochs, tr_rmse, val_rmse, dt,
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
                    break
            lr *= self.lr_decay

        if checkpoint_path is not None and checkpoint_path.exists():
            self.load(checkpoint_path)
        return self

    def predict(self, users: np.ndarray, movies: np.ndarray) -> np.ndarray:
        U_final = (1.0 - self.alpha_graph) * self.E_u0 + self.alpha_graph * self.G_u
        M_final = (1.0 - self.alpha_graph) * self.E_m0 + self.alpha_graph * self.G_m
        return _lightgcn_predict(users, movies, self.mu, self.b_u, self.b_i, U_final, M_final)

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(path, mu=self.mu, b_u=self.b_u, b_i=self.b_i, E_u0=self.E_u0, E_m0=self.E_m0, G_u=self.G_u, G_m=self.G_m)

    def load(self, path: Path) -> None:
        d = np.load(path)
        self.mu = float(d["mu"])
        self.b_u = d["b_u"]
        self.b_i = d["b_i"]
        self.E_u0 = d["E_u0"]
        self.E_m0 = d["E_m0"]
        self.G_u = d["G_u"]
        self.G_m = d["G_m"]
