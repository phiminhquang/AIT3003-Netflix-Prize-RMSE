"""Round-2 High-Accuracy GPU Models on RTX 3090 (24 GB VRAM):

1. SalakhutdinovCondRBM: Conditional Softmax RBM with exact per-movie count gradient
   normalization (Salakhutdinov, Mnih & Hinton ICML 2007) — eliminates rare-movie
   underfitting seen when dividing by batch_users, targeting ~0.90x RMSE with strong
   non-MF diversity + 5-class probability distributions.
2. GPUTemporalBiasedMF: High-speed PyTorch CUDA Temporal Matrix Factorization with
   cosine learning rate, Huber+MSE hybrid loss, and multi-rank diversity (K=192)
   for extra ensemble diversity.
"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class SalakhutdinovCondRBM:
    """Conditional Softmax RBM with per-movie count normalization (Salakhutdinov ICML 2007)."""

    def __init__(
        self,
        n_users: int,
        n_movies: int = 17770,
        n_hidden: int = 200,
        n_ratings: int = 5,
        lr_w: float = 0.045,
        lr_bv: float = 0.06,
        lr_bh: float = 0.04,
        lr_d: float = 0.015,
        weight_decay: float = 0.0005,
        batch_users: int = 256,
        n_epochs: int = 38,
        patience: int = 5,
        device: str = "cuda",
        seed: int = 777,
    ) -> None:
        self.n_users = n_users
        self.n_movies = n_movies
        self.n_hidden = n_hidden
        self.n_ratings = n_ratings
        self.lr_w = lr_w
        self.lr_bv = lr_bv
        self.lr_bh = lr_bh
        self.lr_d = lr_d
        self.weight_decay = weight_decay
        self.batch_users = batch_users
        self.n_epochs = n_epochs
        self.patience = patience
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        self.seed = seed

        gen = torch.Generator(device=self.device).manual_seed(seed)
        self.W = torch.randn((n_movies * n_ratings, n_hidden), device=self.device, generator=gen) * 0.01
        self.D = torch.zeros((n_movies, n_hidden), device=self.device)
        self.bv = torch.zeros((n_movies, n_ratings), device=self.device)
        self.bh = torch.zeros(n_hidden, device=self.device)
        self.rating_values = torch.arange(1, n_ratings + 1, dtype=torch.float32, device=self.device)

        self.history: list[dict[str, float]] = []
        self.best_val_rmse = float("inf")
        self.best_epoch = 0

    def _init_visible_bias(self, u_movies: np.ndarray, u_ratings: np.ndarray) -> None:
        counts = np.zeros((self.n_movies, self.n_ratings), dtype=np.float64)
        np.add.at(counts, (u_movies.astype(np.int64), u_ratings.astype(np.int64) - 1), 1.0)
        g_freq = counts.sum(axis=0)
        g_prob = (g_freq + 1.0) / (g_freq.sum() + self.n_ratings)
        probs = (counts + 5.0 * g_prob[None, :]) / (counts.sum(axis=1, keepdims=True) + 5.0)
        log_p = np.log(np.clip(probs, 1e-6, 1.0))
        log_p -= log_p.mean(axis=1, keepdims=True)
        self.bv = torch.from_numpy(log_p.astype(np.float32)).to(self.device)

    @staticmethod
    def _cd_steps(ep: int) -> int:
        if ep <= 14:
            return 1
        if ep <= 24:
            return 3
        if ep <= 32:
            return 5
        return 9

    def _pack_batch(self, batch_u, u_indptr, u_movies, u_ratings):
        starts = u_indptr[batch_u]
        ends = u_indptr[batch_u + 1]
        lens = ends - starts
        total = int(lens.sum())
        if total == 0:
            return None
        lu = np.repeat(np.arange(len(batch_u), dtype=np.int64), lens)
        lm = np.empty(total, dtype=np.int64)
        lr_idx = np.empty(total, dtype=np.int64)
        pos = 0
        for idx in range(len(batch_u)):
            ln = int(lens[idx])
            if ln > 0:
                s, e = int(starts[idx]), int(ends[idx])
                lm[pos : pos + ln] = u_movies[s:e]
                lr_idx[pos : pos + ln] = u_ratings[s:e] - 1
                pos += ln
        return (
            torch.from_numpy(lu).to(self.device, non_blocking=True),
            torch.from_numpy(lm).to(self.device, non_blocking=True),
            torch.from_numpy(lr_idx).to(self.device, non_blocking=True),
            len(batch_u),
        )

    @torch.no_grad()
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
    ) -> "SalakhutdinovCondRBM":
        self._init_visible_bias(u_movies, u_ratings)
        vW = torch.zeros_like(self.W)
        vD = torch.zeros_like(self.D)
        vbv = torch.zeros_like(self.bv)
        vbh = torch.zeros_like(self.bh)

        rng = np.random.default_rng(self.seed)
        active_users = np.flatnonzero(np.diff(u_indptr) > 0).astype(np.int32)
        val_y_f64 = val_ratings.astype(np.float64)

        lr_w, lr_bv, lr_bh, lr_d = self.lr_w, self.lr_bv, self.lr_bh, self.lr_d
        no_improve = 0

        for ep in range(1, self.n_epochs + 1):
            t0 = time.perf_counter()
            cd_k = self._cd_steps(ep)
            mom = 0.5 if ep <= 4 else 0.9
            perm = rng.permutation(active_users)
            W_view = self.W.view(self.n_movies, self.n_ratings, self.n_hidden)

            for b_start in range(0, len(perm), self.batch_users):
                batch_u = perm[b_start : b_start + self.batch_users]
                packed = self._pack_batch(batch_u, u_indptr, u_movies, u_ratings)
                if packed is None:
                    continue
                lu, lm, lr_idx, B = packed

                # Per-movie counts inside this minibatch (key to Salakhutdinov ICML 2007!)
                m_cnt = torch.bincount(lm, minlength=self.n_movies).float()
                active_m = m_cnt > 0
                inv_m_cnt = torch.zeros(self.n_movies, dtype=torch.float32, device=self.device)
                # Mild smoothing (+2.0) prevents noisy single-occurrence movie jumps
                inv_m_cnt[active_m] = 1.0 / (m_cnt[active_m] + 2.0)

                cond_h = torch.zeros((B, self.n_hidden), dtype=torch.float32, device=self.device)
                cond_h.index_add_(0, lu, self.D[lm])

                flat_pos = lm * self.n_ratings + lr_idx
                h_act = self.bh.unsqueeze(0) + cond_h
                h_act.index_add_(0, lu, self.W[flat_pos])
                h0_prob = torch.sigmoid(h_act)
                hk = (torch.rand_like(h0_prob) < h0_prob).float()

                bv_obs = self.bv[lm]
                W_obs = W_view[lm]
                vk_prob = None
                hk_prob = h0_prob

                for step in range(cd_k):
                    logits = bv_obs + torch.einsum("ekh,eh->ek", W_obs, hk[lu])
                    vk_prob = F.softmax(logits, dim=-1)
                    if step < cd_k - 1:
                        vk_s = torch.multinomial(vk_prob, num_samples=1).squeeze(-1)
                        h_neg = self.bh.unsqueeze(0) + cond_h
                        h_neg.index_add_(0, lu, self.W[lm * self.n_ratings + vk_s])
                        hk_prob = torch.sigmoid(h_neg)
                        hk = (torch.rand_like(hk_prob) < hk_prob).float()
                    else:
                        vW_exp = torch.einsum("ek,ekh->eh", vk_prob, W_obs)
                        h_neg = self.bh.unsqueeze(0) + cond_h
                        h_neg.index_add_(0, lu, vW_exp)
                        hk_prob = torch.sigmoid(h_neg)

                # Per-movie normalized gradient updates (only decay active movies!)
                grad_W = torch.zeros_like(self.W)
                grad_W.index_add_(0, flat_pos, h0_prob[lu])
                neg_outer = vk_prob.unsqueeze(-1) * hk_prob[lu].unsqueeze(1)
                grad_W_view = grad_W.view(self.n_movies, self.n_ratings, self.n_hidden)
                grad_W_view.index_add_(0, lm, -neg_outer)
                grad_W_view.mul_(inv_m_cnt.view(-1, 1, 1))

                grad_D = torch.zeros_like(self.D)
                grad_D.index_add_(0, lm, (h0_prob - hk_prob)[lu])
                grad_D.mul_(inv_m_cnt.view(-1, 1))

                one_hot_pos = F.one_hot(lr_idx, num_classes=self.n_ratings).float()
                grad_bv = torch.zeros_like(self.bv)
                grad_bv.index_add_(0, lm, one_hot_pos - vk_prob)
                grad_bv.mul_(inv_m_cnt.view(-1, 1))

                grad_bh = (h0_prob - hk_prob).mean(dim=0)

                # Apply weight decay only to movies appearing in this batch
                act_mask_w = active_m.float().view(-1, 1, 1)
                vW_view = vW.view(self.n_movies, self.n_ratings, self.n_hidden)
                vW_view.mul_(mom).add_(grad_W_view - self.weight_decay * W_view * act_mask_w, alpha=lr_w)
                self.W.add_(vW)

                act_mask_d = active_m.float().view(-1, 1)
                vD.mul_(mom).add_(grad_D - self.weight_decay * self.D * act_mask_d, alpha=lr_d)
                self.D.add_(vD)

                vbv.mul_(mom).add_(grad_bv, alpha=lr_bv)
                self.bv.add_(vbv)

                vbh.mul_(mom).add_(grad_bh, alpha=lr_bh)
                self.bh.add_(vbh)

            val_preds, _ = self.predict_with_probs(val_users, val_movies, u_indptr, u_movies, u_ratings)
            val_rmse = float(np.sqrt(np.mean((val_y_f64 - np.clip(val_preds, 1.0, 5.0)) ** 2)))
            dt = time.perf_counter() - t0
            self.history.append({"epoch": float(ep), "cd_k": float(cd_k), "val_rmse": val_rmse, "lr_w": lr_w, "epoch_sec": dt})

            if logger:
                logger.info(
                    "SalakhutdinovRBM(H=%d, CD-%d) Ep %02d/%02d | val_rmse=%.5f | lr=%.5f | %.1fs",
                    self.n_hidden, cd_k, ep, self.n_epochs, val_rmse, lr_w, dt,
                )

            if val_rmse < self.best_val_rmse - 1e-5:
                self.best_val_rmse = val_rmse
                self.best_epoch = ep
                no_improve = 0
                if checkpoint_path is not None:
                    self.save(checkpoint_path)
            else:
                no_improve += 1
                lr_w *= 0.80
                lr_bv *= 0.80
                lr_bh *= 0.80
                lr_d *= 0.80
                if no_improve >= self.patience and ep >= 18:
                    if logger:
                        logger.info("Early stopping SalakhutdinovRBM at ep %d (best=%.5f)", ep, self.best_val_rmse)
                    break

            if ep in (14, 24, 32):
                lr_w *= 0.72
                lr_bv *= 0.72
                lr_bh *= 0.72
                lr_d *= 0.72

        if checkpoint_path is not None and checkpoint_path.exists():
            self.load(checkpoint_path)
        return self

    @torch.no_grad()
    def compute_user_hidden_probs(self, u_indptr, u_movies, u_ratings, chunk_users: int = 8192) -> torch.Tensor:
        H_all = torch.empty((self.n_users, self.n_hidden), dtype=torch.float32, device=self.device)
        all_u = np.arange(self.n_users, dtype=np.int32)
        for s in range(0, self.n_users, chunk_users):
            e = min(s + chunk_users, self.n_users)
            packed = self._pack_batch(all_u[s:e], u_indptr, u_movies, u_ratings)
            if packed is None:
                H_all[s:e] = torch.sigmoid(self.bh).unsqueeze(0)
                continue
            lu, lm, lr_idx, B = packed
            h_act = self.bh.unsqueeze(0).expand(B, -1).clone()
            h_act.index_add_(0, lu, self.W[lm * self.n_ratings + lr_idx] + self.D[lm])
            H_all[s:e] = torch.sigmoid(h_act)
        return H_all

    @torch.no_grad()
    def predict_with_probs(self, target_users, target_movies, u_indptr, u_movies, u_ratings, batch_size: int = 131_072):
        H_all = self.compute_user_hidden_probs(u_indptr, u_movies, u_ratings)
        W_view = self.W.view(self.n_movies, self.n_ratings, self.n_hidden)
        n = len(target_users)
        preds = np.empty(n, dtype=np.float32)
        probs_out = np.empty((n, self.n_ratings), dtype=np.float32)
        for s in range(0, n, batch_size):
            e = min(s + batch_size, n)
            ut = torch.from_numpy(target_users[s:e].astype(np.int64)).to(self.device)
            mt = torch.from_numpy(target_movies[s:e].astype(np.int64)).to(self.device)
            logits = self.bv[mt] + torch.einsum("bkh,bh->bk", W_view[mt], H_all[ut])
            p = F.softmax(logits, dim=-1)
            preds[s:e] = (p * self.rating_values.unsqueeze(0)).sum(dim=-1).cpu().numpy()
            probs_out[s:e] = p.cpu().numpy()
        del H_all
        return preds, probs_out

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"W": self.W.cpu(), "D": self.D.cpu(), "bv": self.bv.cpu(), "bh": self.bh.cpu(), "best_val_rmse": self.best_val_rmse, "best_epoch": self.best_epoch}, path)

    def load(self, path: Path) -> None:
        d = torch.load(path, map_location=self.device, weights_only=False)
        self.W, self.D, self.bv, self.bh = d["W"].to(self.device), d["D"].to(self.device), d["bv"].to(self.device), d["bh"].to(self.device)
        self.best_val_rmse = float(d.get("best_val_rmse", self.best_val_rmse))
        self.best_epoch = int(d.get("best_epoch", self.best_epoch))
