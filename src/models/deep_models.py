"""Group 3 Deep Learning Models optimized for NVIDIA RTX 3050 (4 GB VRAM) + AMP.

Implements:
1. SparseIAutoRec (Sedhain et al., WWW 2015 — Exact Masked Item-Based AutoRec
   using sparse weighted EmbeddingBag + observed-only decoder dot products so
   all 480K users x 17.7K movies fit comfortably in ~2 GB VRAM).
2. DeepUserAutoencoder (Kuchaiev & Ginsburg, NVIDIA 2017 — Deep SELU Denoising
   Autoencoder for Collaborative Filtering with masked MSE loss).
3. TemporalNeuMF (Neural Collaborative Filtering + Temporal/Activity Context).
"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# 1. Sparse Observed-Only I-AutoRec (Sedhain et al., WWW 2015)
# ---------------------------------------------------------------------------

class SparseIAutoRecNet(nn.Module):
    """Exact masked Item-based AutoRec with sparse encoder & observed-only decoder."""

    def __init__(self, n_users: int, hidden_dim: int = 256, dropout: float = 0.2) -> None:
        super().__init__()
        self.n_users = n_users
        self.hidden_dim = hidden_dim

        self.enc_emb = nn.EmbeddingBag(n_users, hidden_dim, mode="sum", sparse=False)
        self.enc_bias = nn.Parameter(torch.zeros(hidden_dim))
        self.enc_norm = nn.LayerNorm(hidden_dim)
        self.dropout = nn.Dropout(dropout)

        self.dec_weight = nn.Embedding(n_users, hidden_dim)
        self.dec_bias = nn.Embedding(n_users, 1)

        nn.init.normal_(self.enc_emb.weight, mean=0.0, std=0.04)
        nn.init.normal_(self.dec_weight.weight, mean=0.0, std=0.04)
        nn.init.zeros_(self.dec_bias.weight)

    def encode(
        self,
        users: torch.Tensor,
        offsets: torch.Tensor,
        centered_ratings: torch.Tensor,
        inv_sqrt_deg: torch.Tensor,
    ) -> torch.Tensor:
        h = self.enc_emb(users, offsets, per_sample_weights=centered_ratings)
        h = h * inv_sqrt_deg.unsqueeze(1) + self.enc_bias
        h = torch.tanh(self.enc_norm(h))
        return self.dropout(h)

    def decode_pairs(self, h: torch.Tensor, batch_item_idx: torch.Tensor, target_users: torch.Tensor) -> torch.Tensor:
        h_rep = h[batch_item_idx]
        w_u = self.dec_weight(target_users)
        b_u = self.dec_bias(target_users).squeeze(-1)
        return (h_rep * w_u).sum(dim=-1) + b_u


class SparseIAutoRecTrainer:
    """Memory-efficient GPU trainer for SparseIAutoRec on full 100M Netflix ratings (< 2 GB VRAM)."""

    def __init__(
        self,
        n_users: int,
        n_movies: int,
        hidden_dim: int = 96,
        dropout: float = 0.25,
        lr: float = 0.004,
        momentum: float = 0.9,
        weight_decay: float = 1e-4,
        batch_movies: int = 64,
        max_ratings_per_batch: int = 240_000,
        n_epochs: int = 16,
        patience: int = 3,
        input_mask_prob: float = 0.15,
        device: str = "cuda",
        seed: int = 42,
    ) -> None:
        self.n_users = n_users
        self.n_movies = n_movies
        self.hidden_dim = hidden_dim
        self.dropout = dropout
        self.lr = lr
        self.momentum = momentum
        self.weight_decay = weight_decay
        self.batch_movies = batch_movies
        self.max_ratings_per_batch = max_ratings_per_batch
        self.n_epochs = n_epochs
        self.patience = patience
        self.input_mask_prob = input_mask_prob
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        self.seed = seed

        torch.manual_seed(seed)
        self.model = SparseIAutoRecNet(n_users, hidden_dim, dropout).to(self.device)
        self.movie_means = np.zeros(n_movies, dtype=np.float32)
        self.mu = 0.0
        self.history: list[dict[str, float]] = []
        self.best_val_rmse = float("inf")
        self.best_epoch = 0

    def _compute_movie_means(self, m_indptr: np.ndarray, m_ratings: np.ndarray) -> None:
        self.mu = float(np.mean(m_ratings, dtype=np.float64))
        means = np.full(self.n_movies, self.mu, dtype=np.float32)
        for m in range(self.n_movies):
            s, e = int(m_indptr[m]), int(m_indptr[m + 1])
            if e > s:
                cnt = e - s
                # Shrunk movie mean for stability
                means[m] = np.float32((float(m_ratings[s:e].sum()) + 10.0 * self.mu) / (cnt + 10.0))
        self.movie_means = means

    def _extract_movie_batch(
        self,
        movie_ids: np.ndarray,
        m_indptr: np.ndarray,
        m_users: np.ndarray,
        m_ratings: np.ndarray,
    ):
        lengths = (m_indptr[movie_ids + 1] - m_indptr[movie_ids]).astype(np.int64)
        total = int(lengths.sum())
        if total == 0:
            return None
        b_users = np.empty(total, dtype=np.int64)
        b_centered = np.empty(total, dtype=np.float32)
        b_item_pos = np.empty(total, dtype=np.int64)
        offsets = np.zeros(len(movie_ids), dtype=np.int64)

        pos = 0
        for idx, m in enumerate(movie_ids):
            offsets[idx] = pos
            s, e = int(m_indptr[m]), int(m_indptr[m + 1])
            ln = e - s
            if ln > 0:
                b_users[pos : pos + ln] = m_users[s:e]
                b_centered[pos : pos + ln] = m_ratings[s:e].astype(np.float32) - self.movie_means[m]
                b_item_pos[pos : pos + ln] = idx
                pos += ln

        inv_sqrt = (1.0 / np.sqrt(np.maximum(lengths, 1).astype(np.float32))).astype(np.float32)
        return b_users, b_centered, b_item_pos, offsets, inv_sqrt

    def _iter_dynamic_movie_batches(self, movie_perm: np.ndarray, m_indptr: np.ndarray):
        """Yield movie-ID batches bounded by both batch_movies and max_ratings_per_batch."""
        cur_batch = []
        cur_ratings = 0
        for m in movie_perm:
            cnt = int(m_indptr[m + 1] - m_indptr[m])
            if cnt == 0:
                continue
            if cur_batch and (len(cur_batch) >= self.batch_movies or cur_ratings + cnt > self.max_ratings_per_batch):
                yield np.asarray(cur_batch, dtype=np.int32)
                cur_batch = [int(m)]
                cur_ratings = cnt
            else:
                cur_batch.append(int(m))
                cur_ratings += cnt
        if cur_batch:
            yield np.asarray(cur_batch, dtype=np.int32)

    @torch.no_grad()
    def compute_all_movie_latents(
        self,
        m_indptr: np.ndarray,
        m_users: np.ndarray,
        m_ratings: np.ndarray,
    ) -> torch.Tensor:
        self.model.eval()
        all_h = torch.zeros((self.n_movies, self.hidden_dim), dtype=torch.float32, device=self.device)
        all_ids = np.arange(self.n_movies, dtype=np.int32)
        for batch_m in self._iter_dynamic_movie_batches(all_ids, m_indptr):
            pack = self._extract_movie_batch(batch_m, m_indptr, m_users, m_ratings)
            if pack is None:
                continue
            b_u, b_c, _, offsets, inv_s = pack
            u_t = torch.from_numpy(b_u).to(self.device, non_blocking=True)
            c_t = torch.from_numpy(b_c).to(self.device, non_blocking=True)
            o_t = torch.from_numpy(offsets).to(self.device, non_blocking=True)
            is_t = torch.from_numpy(inv_s).to(self.device, non_blocking=True)
            with torch.amp.autocast("cuda", enabled=(self.device.type == "cuda")):
                h = self.model.encode(u_t, o_t, c_t, is_t)
            all_h[batch_m] = h.float()
        return all_h

    @torch.no_grad()
    def predict(
        self,
        users: np.ndarray,
        movies: np.ndarray,
        m_indptr: np.ndarray,
        m_users: np.ndarray,
        m_ratings: np.ndarray,
    ) -> np.ndarray:
        all_h = self.compute_all_movie_latents(m_indptr, m_users, m_ratings)
        n = len(users)
        preds = np.empty(n, dtype=np.float32)
        chunk = 131072
        for s in range(0, n, chunk):
            e = min(s + chunk, n)
            u_t = torch.from_numpy(users[s:e].astype(np.int64)).to(self.device)
            m_t = torch.from_numpy(movies[s:e].astype(np.int64)).to(self.device)
            out = self.model.decode_pairs(all_h, m_t, u_t).cpu().numpy()
            preds[s:e] = out + self.movie_means[movies[s:e]]
        return preds

    def fit(
        self,
        m_indptr: np.ndarray,
        m_users: np.ndarray,
        m_ratings: np.ndarray,
        val_users: np.ndarray,
        val_movies: np.ndarray,
        val_ratings: np.ndarray,
        checkpoint_path: Path | None = None,
        logger=None,
    ) -> "SparseIAutoRecTrainer":
        self._compute_movie_means(m_indptr, m_ratings)
        opt = torch.optim.AdamW(
            self.model.parameters(),
            lr=self.lr,
            weight_decay=self.weight_decay,
        )
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=self.n_epochs, eta_min=self.lr * 0.1)
        scaler = torch.amp.GradScaler("cuda", enabled=(self.device.type == "cuda"))

        rng = np.random.default_rng(self.seed)
        no_improve = 0

        for ep in range(1, self.n_epochs + 1):
            t0 = time.perf_counter()
            self.model.train()
            movie_perm = rng.permutation(self.n_movies).astype(np.int32)
            total_sq = 0.0
            total_cnt = 0

            for batch_m in self._iter_dynamic_movie_batches(movie_perm, m_indptr):
                pack = self._extract_movie_batch(batch_m, m_indptr, m_users, m_ratings)
                if pack is None:
                    continue
                b_u, b_c, b_ip, offsets, inv_s = pack

                # Denoising mask on encoder inputs (helps prevent identity overfitting)
                if self.input_mask_prob > 0.0:
                    keep = (rng.random(len(b_c)) >= self.input_mask_prob).astype(np.float32)
                    enc_c = b_c * keep / (1.0 - self.input_mask_prob)
                else:
                    enc_c = b_c

                u_t = torch.from_numpy(b_u).to(self.device, non_blocking=True)
                enc_c_t = torch.from_numpy(enc_c).to(self.device, non_blocking=True)
                tgt_c_t = torch.from_numpy(b_c).to(self.device, non_blocking=True)
                ip_t = torch.from_numpy(b_ip).to(self.device, non_blocking=True)
                o_t = torch.from_numpy(offsets).to(self.device, non_blocking=True)
                is_t = torch.from_numpy(inv_s).to(self.device, non_blocking=True)

                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", enabled=(self.device.type == "cuda")):
                    h = self.model.encode(u_t, o_t, enc_c_t, is_t)
                    pred_c = self.model.decode_pairs(h, ip_t, u_t)
                    loss = F.mse_loss(pred_c, tgt_c_t)

                scaler.scale(loss).backward()
                scaler.step(opt)
                scaler.update()

                total_sq += float(loss.item()) * len(b_c)
                total_cnt += len(b_c)

            scheduler.step()
            tr_rmse = float(np.sqrt(total_sq / max(total_cnt, 1)))
            val_preds = np.clip(self.predict(val_users, val_movies, m_indptr, m_users, m_ratings), 1.0, 5.0)
            val_rmse = float(np.sqrt(np.mean((val_ratings.astype(np.float64) - val_preds) ** 2)))
            dt = time.perf_counter() - t0

            self.history.append({
                "epoch": float(ep),
                "train_rmse": tr_rmse,
                "val_rmse": val_rmse,
                "epoch_sec": dt,
            })
            if logger:
                logger.info(
                    "SparseIAutoRec(H=%d) Ep %02d/%02d | train_rmse=%.5f | val_rmse=%.5f | %.1fs",
                    self.hidden_dim, ep, self.n_epochs, tr_rmse, val_rmse, dt,
                )

            if val_rmse < self.best_val_rmse - 1e-5:
                self.best_val_rmse = val_rmse
                self.best_epoch = ep
                no_improve = 0
                if checkpoint_path is not None:
                    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
                    torch.save(
                        {"state_dict": self.model.state_dict(), "movie_means": self.movie_means, "mu": self.mu},
                        checkpoint_path,
                    )
            else:
                no_improve += 1
                if no_improve >= self.patience:
                    if logger:
                        logger.info("Early stopping SparseIAutoRec at epoch %d (best=%.5f)", ep, self.best_val_rmse)
                    break

        if checkpoint_path is not None and checkpoint_path.exists():
            ckpt = torch.load(checkpoint_path, map_location=self.device, weights_only=False)
            self.model.load_state_dict(ckpt["state_dict"])
            self.movie_means = ckpt["movie_means"]
            self.mu = float(ckpt["mu"])
        return self


# ---------------------------------------------------------------------------
# 2. Deep User Denoising Autoencoder (NVIDIA DeepRec / Kuchaiev & Ginsburg 2017)
# ---------------------------------------------------------------------------

class DeepUserAutoencoderNet(nn.Module):
    """Deep SELU Denoising Autoencoder over user rating profiles (17,770 movies)."""

    def __init__(self, n_movies: int, h1: int = 384, h2: int = 256, dropout: float = 0.45) -> None:
        super().__init__()
        self.enc_emb = nn.EmbeddingBag(n_movies, h1, mode="sum", sparse=False)
        self.enc_b1 = nn.Parameter(torch.zeros(h1))
        self.fc_enc2 = nn.Linear(h1, h2)
        self.drop = nn.Dropout(dropout)
        self.fc_dec1 = nn.Linear(h2, h1)
        self.dec_weight = nn.Embedding(n_movies, h1)
        self.dec_bias = nn.Embedding(n_movies, 1)

        nn.init.normal_(self.enc_emb.weight, mean=0.0, std=0.04)
        nn.init.normal_(self.dec_weight.weight, mean=0.0, std=0.04)
        nn.init.zeros_(self.dec_bias.weight)

    def encode_decode_latent(
        self,
        movies: torch.Tensor,
        offsets: torch.Tensor,
        centered_ratings: torch.Tensor,
        inv_sqrt_deg: torch.Tensor,
    ) -> torch.Tensor:
        h = self.enc_emb(movies, offsets, per_sample_weights=centered_ratings)
        h = F.selu(h * inv_sqrt_deg.unsqueeze(1) + self.enc_b1)
        z = F.selu(self.fc_enc2(h))
        z = self.drop(z)
        d = F.selu(self.fc_dec1(z))
        return d

    def decode_pairs(self, d: torch.Tensor, batch_user_pos: torch.Tensor, target_movies: torch.Tensor) -> torch.Tensor:
        d_rep = d[batch_user_pos]
        w_m = self.dec_weight(target_movies)
        b_m = self.dec_bias(target_movies).squeeze(-1)
        return (d_rep * w_m).sum(dim=-1) + b_m


class DeepUserAutoencoderTrainer:
    """GPU trainer for Deep User Denoising Autoencoder (< 100 MB VRAM)."""

    def __init__(
        self,
        n_users: int,
        n_movies: int,
        h1: int = 384,
        h2: int = 256,
        dropout: float = 0.45,
        input_mask_prob: float = 0.25,
        lr: float = 0.002,
        weight_decay: float = 1e-4,
        batch_users: int = 1024,
        n_epochs: int = 20,
        patience: int = 3,
        device: str = "cuda",
        seed: int = 42,
    ) -> None:
        self.n_users = n_users
        self.n_movies = n_movies
        self.h1 = h1
        self.h2 = h2
        self.dropout = dropout
        self.input_mask_prob = input_mask_prob
        self.lr = lr
        self.weight_decay = weight_decay
        self.batch_users = batch_users
        self.n_epochs = n_epochs
        self.patience = patience
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        self.seed = seed

        torch.manual_seed(seed)
        self.model = DeepUserAutoencoderNet(n_movies, h1, h2, dropout).to(self.device)
        self.user_means = np.zeros(n_users, dtype=np.float32)
        self.mu = 0.0
        self.history: list[dict[str, float]] = []
        self.best_val_rmse = float("inf")
        self.best_epoch = 0

    def _compute_user_means(self, u_indptr: np.ndarray, u_ratings: np.ndarray) -> None:
        self.mu = float(np.mean(u_ratings, dtype=np.float64))
        means = np.full(self.n_users, self.mu, dtype=np.float32)
        for u in range(self.n_users):
            s, e = int(u_indptr[u]), int(u_indptr[u + 1])
            if e > s:
                cnt = e - s
                means[u] = np.float32((float(u_ratings[s:e].sum()) + 5.0 * self.mu) / (cnt + 5.0))
        self.user_means = means

    def _extract_user_batch(
        self,
        user_ids: np.ndarray,
        u_indptr: np.ndarray,
        u_movies: np.ndarray,
        u_ratings: np.ndarray,
    ):
        lengths = (u_indptr[user_ids + 1] - u_indptr[user_ids]).astype(np.int64)
        total = int(lengths.sum())
        if total == 0:
            return None
        b_movies = np.empty(total, dtype=np.int64)
        b_centered = np.empty(total, dtype=np.float32)
        b_user_pos = np.empty(total, dtype=np.int64)
        offsets = np.zeros(len(user_ids), dtype=np.int64)

        pos = 0
        for idx, u in enumerate(user_ids):
            offsets[idx] = pos
            s, e = int(u_indptr[u]), int(u_indptr[u + 1])
            ln = e - s
            if ln > 0:
                b_movies[pos : pos + ln] = u_movies[s:e]
                b_centered[pos : pos + ln] = u_ratings[s:e].astype(np.float32) - self.user_means[u]
                b_user_pos[pos : pos + ln] = idx
                pos += ln

        inv_sqrt = (1.0 / np.sqrt(np.maximum(lengths, 1).astype(np.float32))).astype(np.float32)
        return b_movies, b_centered, b_user_pos, offsets, inv_sqrt

    @torch.no_grad()
    def predict(
        self,
        users: np.ndarray,
        movies: np.ndarray,
        u_indptr: np.ndarray,
        u_movies: np.ndarray,
        u_ratings: np.ndarray,
    ) -> np.ndarray:
        self.model.eval()
        # Group target predictions by unique users to encode each user only once
        uniq_u, inv_idx = np.unique(users, return_inverse=True)
        n_uniq = len(uniq_u)
        latents = np.empty((n_uniq, self.h1), dtype=np.float32)

        for start in range(0, n_uniq, self.batch_users):
            batch_u = uniq_u[start : start + self.batch_users]
            pack = self._extract_user_batch(batch_u, u_indptr, u_movies, u_ratings)
            if pack is None:
                latents[start : start + len(batch_u)] = 0.0
                continue
            b_m, b_c, _, offsets, inv_s = pack
            m_t = torch.from_numpy(b_m).to(self.device, non_blocking=True)
            c_t = torch.from_numpy(b_c).to(self.device, non_blocking=True)
            o_t = torch.from_numpy(offsets).to(self.device, non_blocking=True)
            is_t = torch.from_numpy(inv_s).to(self.device, non_blocking=True)
            with torch.amp.autocast("cuda", enabled=(self.device.type == "cuda")):
                d = self.model.encode_decode_latent(m_t, o_t, c_t, is_t)
            latents[start : start + len(batch_u)] = d.float().cpu().numpy()

        # Decode target pairs in chunks on GPU
        lat_t = torch.from_numpy(latents).to(self.device)
        n = len(users)
        preds = np.empty(n, dtype=np.float32)
        chunk = 131072
        for s in range(0, n, chunk):
            e = min(s + chunk, n)
            ui_t = torch.from_numpy(inv_idx[s:e].astype(np.int64)).to(self.device)
            m_t = torch.from_numpy(movies[s:e].astype(np.int64)).to(self.device)
            out = self.model.decode_pairs(lat_t, ui_t, m_t).cpu().numpy()
            preds[s:e] = out + self.user_means[users[s:e]]
        return preds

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
    ) -> "DeepUserAutoencoderTrainer":
        self._compute_user_means(u_indptr, u_ratings)
        opt = torch.optim.AdamW(self.model.parameters(), lr=self.lr, weight_decay=self.weight_decay)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=self.n_epochs, eta_min=self.lr * 0.1)
        scaler = torch.amp.GradScaler("cuda", enabled=(self.device.type == "cuda"))

        rng = np.random.default_rng(self.seed)
        no_improve = 0

        for ep in range(1, self.n_epochs + 1):
            t0 = time.perf_counter()
            self.model.train()
            user_perm = rng.permutation(self.n_users).astype(np.int32)
            total_sq = 0.0
            total_cnt = 0

            for start in range(0, self.n_users, self.batch_users):
                batch_u = user_perm[start : start + self.batch_users]
                pack = self._extract_user_batch(batch_u, u_indptr, u_movies, u_ratings)
                if pack is None:
                    continue
                b_m, b_c, b_up, offsets, inv_s = pack

                if self.input_mask_prob > 0.0:
                    keep = (rng.random(len(b_c)) >= self.input_mask_prob).astype(np.float32)
                    enc_c = b_c * keep / (1.0 - self.input_mask_prob)
                else:
                    enc_c = b_c

                m_t = torch.from_numpy(b_m).to(self.device, non_blocking=True)
                enc_c_t = torch.from_numpy(enc_c).to(self.device, non_blocking=True)
                tgt_c_t = torch.from_numpy(b_c).to(self.device, non_blocking=True)
                up_t = torch.from_numpy(b_up).to(self.device, non_blocking=True)
                o_t = torch.from_numpy(offsets).to(self.device, non_blocking=True)
                is_t = torch.from_numpy(inv_s).to(self.device, non_blocking=True)

                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", enabled=(self.device.type == "cuda")):
                    d = self.model.encode_decode_latent(m_t, o_t, enc_c_t, is_t)
                    pred_c = self.model.decode_pairs(d, up_t, m_t)
                    loss = F.mse_loss(pred_c, tgt_c_t)

                scaler.scale(loss).backward()
                scaler.step(opt)
                scaler.update()

                total_sq += float(loss.item()) * len(b_c)
                total_cnt += len(b_c)

            scheduler.step()
            tr_rmse = float(np.sqrt(total_sq / max(total_cnt, 1)))
            val_preds = np.clip(self.predict(val_users, val_movies, u_indptr, u_movies, u_ratings), 1.0, 5.0)
            val_rmse = float(np.sqrt(np.mean((val_ratings.astype(np.float64) - val_preds) ** 2)))
            dt = time.perf_counter() - t0

            self.history.append({
                "epoch": float(ep),
                "train_rmse": tr_rmse,
                "val_rmse": val_rmse,
                "epoch_sec": dt,
            })
            if logger:
                logger.info(
                    "DeepUserDAE(%d-%d) Ep %02d/%02d | train_rmse=%.5f | val_rmse=%.5f | %.1fs",
                    self.h1, self.h2, ep, self.n_epochs, tr_rmse, val_rmse, dt,
                )

            if val_rmse < self.best_val_rmse - 1e-5:
                self.best_val_rmse = val_rmse
                self.best_epoch = ep
                no_improve = 0
                if checkpoint_path is not None:
                    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
                    torch.save(
                        {"state_dict": self.model.state_dict(), "user_means": self.user_means, "mu": self.mu},
                        checkpoint_path,
                    )
            else:
                no_improve += 1
                if no_improve >= self.patience:
                    if logger:
                        logger.info("Early stopping DeepUserDAE at epoch %d (best=%.5f)", ep, self.best_val_rmse)
                    break

        if checkpoint_path is not None and checkpoint_path.exists():
            ckpt = torch.load(checkpoint_path, map_location=self.device, weights_only=False)
            self.model.load_state_dict(ckpt["state_dict"])
            self.user_means = ckpt["user_means"]
            self.mu = float(ckpt["mu"])
        return self


# ---------------------------------------------------------------------------
# 3. Temporal NeuMF (Neural Collaborative Filtering + Temporal Context)
# ---------------------------------------------------------------------------

class TemporalNeuMFNet(nn.Module):
    """GMF + Temporal Context MLP with explicit bias skip-connection."""

    def __init__(
        self,
        n_users: int,
        n_movies: int,
        n_time_bins: int = 30,
        gmf_dim: int = 48,
        mlp_dim: int = 32,
        time_dim: int = 8,
        dropout: float = 0.25,
    ) -> None:
        super().__init__()
        self.mu = nn.Parameter(torch.tensor(3.6, dtype=torch.float32))
        self.b_u = nn.Embedding(n_users, 1)
        self.b_i = nn.Embedding(n_movies, 1)
        self.b_t = nn.Embedding(n_time_bins, 1)

        self.u_gmf = nn.Embedding(n_users, gmf_dim)
        self.m_gmf = nn.Embedding(n_movies, gmf_dim)

        self.u_mlp = nn.Embedding(n_users, mlp_dim)
        self.m_mlp = nn.Embedding(n_movies, mlp_dim)
        self.t_emb = nn.Embedding(n_time_bins, time_dim)

        # Continuous context features: [norm_day, dev_u, log_u_cnt, log_m_cnt]
        in_mlp = mlp_dim * 2 + time_dim + 4
        self.mlp = nn.Sequential(
            nn.Linear(in_mlp, 128),
            nn.LayerNorm(128),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(128, 64),
            nn.LayerNorm(64),
            nn.SiLU(),
            nn.Dropout(dropout),
        )
        self.head = nn.Linear(gmf_dim + 64, 1)

        for emb in (self.u_gmf, self.m_gmf, self.u_mlp, self.m_mlp, self.t_emb):
            nn.init.normal_(emb.weight, 0.0, 0.03)
        nn.init.zeros_(self.b_u.weight)
        nn.init.zeros_(self.b_i.weight)
        nn.init.zeros_(self.b_t.weight)

    def forward(
        self,
        users: torch.Tensor,
        movies: torch.Tensor,
        time_bins: torch.Tensor,
        cont_feats: torch.Tensor,
    ) -> torch.Tensor:
        bias = self.mu + self.b_u(users).squeeze(-1) + self.b_i(movies).squeeze(-1) + self.b_t(time_bins).squeeze(-1)
        gmf = self.u_gmf(users) * self.m_gmf(movies)
        mlp_in = torch.cat([self.u_mlp(users), self.m_mlp(movies), self.t_emb(time_bins), cont_feats], dim=-1)
        mlp_out = self.mlp(mlp_in)
        interaction = self.head(torch.cat([gmf, mlp_out], dim=-1)).squeeze(-1)
        return bias + interaction


class TemporalNeuMFTrainer:
    """Mini-batch GPU trainer with AMP fp16 for TemporalNeuMF."""

    def __init__(
        self,
        n_users: int,
        n_movies: int,
        n_time_bins: int = 30,
        gmf_dim: int = 48,
        mlp_dim: int = 32,
        lr: float = 0.0025,
        weight_decay: float = 5e-5,
        batch_size: int = 65536,
        n_epochs: int = 10,
        patience: int = 2,
        device: str = "cuda",
        seed: int = 42,
    ) -> None:
        self.n_users = n_users
        self.n_movies = n_movies
        self.n_time_bins = n_time_bins
        self.lr = lr
        self.weight_decay = weight_decay
        self.batch_size = batch_size
        self.n_epochs = n_epochs
        self.patience = patience
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        self.seed = seed

        torch.manual_seed(seed)
        self.model = TemporalNeuMFNet(n_users, n_movies, n_time_bins, gmf_dim, mlp_dim).to(self.device)
        self.min_day = 0
        self.max_day = 2243
        self.u_mean_day = np.zeros(n_users, dtype=np.float32)
        self.u_log_cnt = np.zeros(n_users, dtype=np.float32)
        self.m_log_cnt = np.zeros(n_movies, dtype=np.float32)
        self.history: list[dict[str, float]] = []
        self.best_val_rmse = float("inf")
        self.best_epoch = 0

    def _fit_context_stats(self, tr_users: np.ndarray, tr_movies: np.ndarray, tr_days: np.ndarray) -> None:
        self.min_day = int(tr_days.min())
        self.max_day = int(tr_days.max())
        u_cnt = np.bincount(tr_users, minlength=self.n_users).astype(np.float64)
        m_cnt = np.bincount(tr_movies, minlength=self.n_movies).astype(np.float64)
        u_day_sum = np.bincount(tr_users, weights=tr_days.astype(np.float64), minlength=self.n_users)
        global_day_mean = float(np.mean(tr_days, dtype=np.float64))
        self.u_mean_day = np.where(u_cnt > 0, u_day_sum / np.maximum(u_cnt, 1.0), global_day_mean).astype(np.float32)
        self.u_log_cnt = (np.log1p(u_cnt) / 8.0).astype(np.float32)
        self.m_log_cnt = (np.log1p(m_cnt) / 12.0).astype(np.float32)

    def _make_batch_tensors(self, users: np.ndarray, movies: np.ndarray, days: np.ndarray):
        span = max(self.max_day - self.min_day, 1)
        norm_day = ((days.astype(np.float32) - self.min_day) / span).astype(np.float32)
        tb = np.clip((norm_day * self.n_time_bins).astype(np.int64), 0, self.n_time_bins - 1)
        diff = days.astype(np.float32) - self.u_mean_day[users]
        dev = (np.sign(diff) * (np.abs(diff) ** 0.4) / 15.0).astype(np.float32)
        cont = np.stack([norm_day, dev, self.u_log_cnt[users], self.m_log_cnt[movies]], axis=1)
        return (
            torch.from_numpy(users.astype(np.int64)).to(self.device, non_blocking=True),
            torch.from_numpy(movies.astype(np.int64)).to(self.device, non_blocking=True),
            torch.from_numpy(tb).to(self.device, non_blocking=True),
            torch.from_numpy(cont).to(self.device, non_blocking=True),
        )

    @torch.no_grad()
    def predict(self, users: np.ndarray, movies: np.ndarray, days: np.ndarray) -> np.ndarray:
        self.model.eval()
        n = len(users)
        preds = np.empty(n, dtype=np.float32)
        bs = self.batch_size * 2
        for s in range(0, n, bs):
            e = min(s + bs, n)
            u_t, m_t, tb_t, c_t = self._make_batch_tensors(users[s:e], movies[s:e], days[s:e])
            with torch.amp.autocast("cuda", enabled=(self.device.type == "cuda")):
                out = self.model(u_t, m_t, tb_t, c_t)
            preds[s:e] = out.float().cpu().numpy()
        return preds

    def fit(
        self,
        tr_users: np.ndarray,
        tr_movies: np.ndarray,
        tr_ratings: np.ndarray,
        tr_days: np.ndarray,
        val_users: np.ndarray,
        val_movies: np.ndarray,
        val_ratings: np.ndarray,
        val_days: np.ndarray,
        checkpoint_path: Path | None = None,
        logger=None,
    ) -> "TemporalNeuMFTrainer":
        self._fit_context_stats(tr_users, tr_movies, tr_days)
        with torch.no_grad():
            self.model.mu.fill_(float(np.mean(tr_ratings, dtype=np.float64)))

        opt = torch.optim.AdamW(self.model.parameters(), lr=self.lr, weight_decay=self.weight_decay)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=self.n_epochs, eta_min=self.lr * 0.1)
        scaler = torch.amp.GradScaler("cuda", enabled=(self.device.type == "cuda"))

        n = len(tr_users)
        rng = np.random.default_rng(self.seed)
        no_improve = 0

        for ep in range(1, self.n_epochs + 1):
            t0 = time.perf_counter()
            self.model.train()
            # Block-shuffle (blocks of 2048) to save RAM & avoid 99M-element int64 perm overhead
            block_sz = 2048
            n_blocks = (n + block_sz - 1) // block_sz
            b_perm = rng.permutation(n_blocks)
            total_sq = 0.0
            total_cnt = 0

            buf_u, buf_m, buf_r, buf_d = [], [], [], []
            buf_len = 0

            for b_id in b_perm:
                s = int(b_id) * block_sz
                e = min(s + block_sz, n)
                buf_u.append(tr_users[s:e])
                buf_m.append(tr_movies[s:e])
                buf_r.append(tr_ratings[s:e])
                buf_d.append(tr_days[s:e])
                buf_len += e - s

                if buf_len >= self.batch_size:
                    bu = np.concatenate(buf_u)
                    bm = np.concatenate(buf_m)
                    br = np.concatenate(buf_r).astype(np.float32)
                    bd = np.concatenate(buf_d)
                    buf_u, buf_m, buf_r, buf_d, buf_len = [], [], [], [], 0

                    u_t, m_t, tb_t, c_t = self._make_batch_tensors(bu, bm, bd)
                    r_t = torch.from_numpy(br).to(self.device, non_blocking=True)

                    opt.zero_grad(set_to_none=True)
                    with torch.amp.autocast("cuda", enabled=(self.device.type == "cuda")):
                        pred = self.model(u_t, m_t, tb_t, c_t)
                        loss = F.mse_loss(pred, r_t)

                    scaler.scale(loss).backward()
                    scaler.step(opt)
                    scaler.update()

                    total_sq += float(loss.item()) * len(br)
                    total_cnt += len(br)

            if buf_len > 0:
                bu = np.concatenate(buf_u)
                bm = np.concatenate(buf_m)
                br = np.concatenate(buf_r).astype(np.float32)
                bd = np.concatenate(buf_d)
                u_t, m_t, tb_t, c_t = self._make_batch_tensors(bu, bm, bd)
                r_t = torch.from_numpy(br).to(self.device, non_blocking=True)
                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", enabled=(self.device.type == "cuda")):
                    pred = self.model(u_t, m_t, tb_t, c_t)
                    loss = F.mse_loss(pred, r_t)
                scaler.scale(loss).backward()
                scaler.step(opt)
                scaler.update()
                total_sq += float(loss.item()) * len(br)
                total_cnt += len(br)

            scheduler.step()
            tr_rmse = float(np.sqrt(total_sq / max(total_cnt, 1)))
            val_preds = np.clip(self.predict(val_users, val_movies, val_days), 1.0, 5.0)
            val_rmse = float(np.sqrt(np.mean((val_ratings.astype(np.float64) - val_preds) ** 2)))
            dt = time.perf_counter() - t0

            self.history.append({
                "epoch": float(ep),
                "train_rmse": tr_rmse,
                "val_rmse": val_rmse,
                "epoch_sec": dt,
            })
            if logger:
                logger.info(
                    "TemporalNeuMF Ep %02d/%02d | train_rmse=%.5f | val_rmse=%.5f | %.1fs",
                    ep, self.n_epochs, tr_rmse, val_rmse, dt,
                )

            if val_rmse < self.best_val_rmse - 1e-5:
                self.best_val_rmse = val_rmse
                self.best_epoch = ep
                no_improve = 0
                if checkpoint_path is not None:
                    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
                    torch.save(
                        {
                            "state_dict": self.model.state_dict(),
                            "min_day": self.min_day,
                            "max_day": self.max_day,
                            "u_mean_day": self.u_mean_day,
                            "u_log_cnt": self.u_log_cnt,
                            "m_log_cnt": self.m_log_cnt,
                        },
                        checkpoint_path,
                    )
            else:
                no_improve += 1
                if no_improve >= self.patience:
                    if logger:
                        logger.info("Early stopping TemporalNeuMF at epoch %d (best=%.5f)", ep, self.best_val_rmse)
                    break

        if checkpoint_path is not None and checkpoint_path.exists():
            ckpt = torch.load(checkpoint_path, map_location=self.device, weights_only=False)
            self.model.load_state_dict(ckpt["state_dict"])
            self.min_day = int(ckpt["min_day"])
            self.max_day = int(ckpt["max_day"])
            self.u_mean_day = ckpt["u_mean_day"]
            self.u_log_cnt = ckpt["u_log_cnt"]
            self.m_log_cnt = ckpt["m_log_cnt"]
        return self
