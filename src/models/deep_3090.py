"""Full-scale Deep Learning Models for RTX 3090 (24 GB VRAM):

1. ResidualIAutoRec3090: High-capacity Item-based Masked AutoRec (H=512 / H=768)
   operating on Koren Baseline Residuals r_{ui} - (mu + b_u + b_i) instead of raw movie
   means, with dynamic rating-budget batching, input masking, and CosineAnnealingLR.
2. DeepRecNVIDIA: Kuchaiev & Ginsburg (NVIDIA 2017) 6-layer SELU Denoising User
   Autoencoder (17770 -> 512 -> 512 -> 1024 -> 512 -> 512 -> 17770) on baseline
   residuals with Iterative Dense Refeeding f(f(x)) and masked MSE loss.
"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# 1. Full-Scale Residual Sparse I-AutoRec (H=512 / 768 on RTX 3090 24 GB)
# ---------------------------------------------------------------------------

class ResidualIAutoRecNet(nn.Module):
    """High-capacity masked Item-AutoRec predicting baseline residuals."""

    def __init__(self, n_users: int, hidden_dim: int = 512, dropout: float = 0.45) -> None:
        super().__init__()
        self.enc_emb = nn.EmbeddingBag(n_users, hidden_dim, mode="sum", sparse=False)
        self.enc_bias = nn.Parameter(torch.zeros(hidden_dim))
        self.enc_norm = nn.LayerNorm(hidden_dim)
        self.dropout = nn.Dropout(dropout)

        self.dec_weight = nn.Embedding(n_users, hidden_dim)
        self.dec_bias = nn.Embedding(n_users, 1)

        scale = 0.04 / np.sqrt(hidden_dim / 128.0)
        nn.init.normal_(self.enc_emb.weight, mean=0.0, std=scale)
        nn.init.normal_(self.dec_weight.weight, mean=0.0, std=scale)
        nn.init.zeros_(self.dec_bias.weight)

    def encode(
        self,
        users: torch.Tensor,
        offsets: torch.Tensor,
        residuals: torch.Tensor,
        inv_sqrt_deg: torch.Tensor,
    ) -> torch.Tensor:
        h = self.enc_emb(users, offsets, per_sample_weights=residuals)
        h = h * inv_sqrt_deg.unsqueeze(1) + self.enc_bias
        h = torch.tanh(self.enc_norm(h))
        return self.dropout(h)

    def decode_pairs(self, h: torch.Tensor, batch_item_idx: torch.Tensor, target_users: torch.Tensor) -> torch.Tensor:
        return (h[batch_item_idx] * self.dec_weight(target_users)).sum(dim=-1) + self.dec_bias(target_users).squeeze(-1)


class ResidualIAutoRec3090:
    """RTX 3090 trainer for Residual Sparse I-AutoRec (H=512 / H=768)."""

    def __init__(
        self,
        n_users: int,
        n_movies: int,
        mu: float,
        b_u: np.ndarray,
        b_i: np.ndarray,
        hidden_dim: int = 512,
        dropout: float = 0.45,
        input_mask_prob: float = 0.25,
        lr: float = 0.002,
        weight_decay: float = 1e-3,
        batch_movies: int = 128,
        max_ratings_per_batch: int = 900_000,
        n_epochs: int = 14,
        patience: int = 3,
        device: str = "cuda",
        seed: int = 42,
    ) -> None:
        self.n_users = n_users
        self.n_movies = n_movies
        self.mu = float(mu)
        self.b_u = b_u.astype(np.float32)
        self.b_i = b_i.astype(np.float32)
        self.hidden_dim = hidden_dim
        self.dropout = dropout
        self.input_mask_prob = input_mask_prob
        self.lr = lr
        self.weight_decay = weight_decay
        self.batch_movies = batch_movies
        self.max_ratings_per_batch = max_ratings_per_batch
        self.n_epochs = n_epochs
        self.patience = patience
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        self.seed = seed

        torch.manual_seed(seed)
        self.model = ResidualIAutoRecNet(n_users, hidden_dim, dropout).to(self.device)
        self.history: list[dict[str, float]] = []
        self.best_val_rmse = float("inf")
        self.best_epoch = 0

    def _iter_dynamic_batches(self, movie_perm: np.ndarray, m_indptr: np.ndarray):
        cur = []
        cur_r = 0
        for m in movie_perm:
            cnt = int(m_indptr[m + 1] - m_indptr[m])
            if cnt == 0:
                continue
            if cur and (len(cur) >= self.batch_movies or cur_r + cnt > self.max_ratings_per_batch):
                yield np.asarray(cur, dtype=np.int32)
                cur = [int(m)]
                cur_r = cnt
            else:
                cur.append(int(m))
                cur_r += cnt
        if cur:
            yield np.asarray(cur, dtype=np.int32)

    def _extract_batch(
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
        b_resid = np.empty(total, dtype=np.float32)
        b_item_pos = np.empty(total, dtype=np.int64)
        offsets = np.zeros(len(movie_ids), dtype=np.int64)

        pos = 0
        for idx, m in enumerate(movie_ids):
            offsets[idx] = pos
            s, e = int(m_indptr[m]), int(m_indptr[m + 1])
            ln = e - s
            if ln > 0:
                us = m_users[s:e]
                b_users[pos : pos + ln] = us
                b_resid[pos : pos + ln] = (
                    m_ratings[s:e].astype(np.float32) - (self.mu + self.b_u[us] + self.b_i[m])
                )
                b_item_pos[pos : pos + ln] = idx
                pos += ln

        inv_sqrt = (1.0 / np.sqrt(np.maximum(lengths, 1).astype(np.float32))).astype(np.float32)
        return b_users, b_resid, b_item_pos, offsets, inv_sqrt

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
    ) -> "ResidualIAutoRec3090":
        opt = torch.optim.AdamW(self.model.parameters(), lr=self.lr, weight_decay=self.weight_decay)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=self.n_epochs, eta_min=self.lr * 0.08)
        use_amp = self.device.type == "cuda"
        scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

        rng = np.random.default_rng(self.seed)
        val_y_f64 = val_ratings.astype(np.float64)
        no_improve = 0

        for ep in range(1, self.n_epochs + 1):
            t0 = time.perf_counter()
            self.model.train()
            movie_perm = rng.permutation(self.n_movies).astype(np.int32)
            sq_err = 0.0
            n_obs = 0

            for batch_m in self._iter_dynamic_batches(movie_perm, m_indptr):
                ext = self._extract_batch(batch_m, m_indptr, m_users, m_ratings)
                if ext is None:
                    continue
                bu, br, bip, off, inv_s = ext
                t_u = torch.from_numpy(bu).to(self.device, non_blocking=True)
                t_r = torch.from_numpy(br).to(self.device, non_blocking=True)
                t_bip = torch.from_numpy(bip).to(self.device, non_blocking=True)
                t_off = torch.from_numpy(off).to(self.device, non_blocking=True)
                t_inv = torch.from_numpy(inv_s).to(self.device, non_blocking=True)

                if self.input_mask_prob > 0.0:
                    keep = (torch.rand_like(t_r) >= self.input_mask_prob).float()
                    t_r_in = t_r * (keep / (1.0 - self.input_mask_prob))
                else:
                    t_r_in = t_r

                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                    h = self.model.encode(t_u, t_off, t_r_in, t_inv)
                    pred_res = self.model.decode_pairs(h, t_bip, t_u)
                    loss = F.mse_loss(pred_res, t_r)

                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 2.0)
                scaler.step(opt)
                scaler.update()

                sq_err += float(loss.detach().item()) * len(bu)
                n_obs += len(bu)

            sched.step()
            tr_rmse = float(np.sqrt(sq_err / max(n_obs, 1)))
            val_preds = self.predict(val_users, val_movies, m_indptr, m_users, m_ratings)
            val_rmse = float(np.sqrt(np.mean((val_y_f64 - np.clip(val_preds, 1.0, 5.0)) ** 2)))
            dt = time.perf_counter() - t0
            self.history.append({
                "epoch": float(ep),
                "train_rmse": tr_rmse,
                "val_rmse": val_rmse,
                "lr": float(opt.param_groups[0]["lr"]),
                "epoch_sec": dt,
            })

            if logger:
                logger.info(
                    "ResidualIAutoRec(H=%d) Ep %02d/%02d | train_res=%.5f | val_rmse=%.5f | %.1fs",
                    self.hidden_dim, ep, self.n_epochs, tr_rmse, val_rmse, dt,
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
                        logger.info("Early stopping ResidualIAutoRec at ep %d (best=%.5f)", ep, self.best_val_rmse)
                    break

        if checkpoint_path is not None and checkpoint_path.exists():
            self.load(checkpoint_path)
        return self

    @torch.no_grad()
    def predict(
        self,
        target_users: np.ndarray,
        target_movies: np.ndarray,
        m_indptr: np.ndarray,
        m_users: np.ndarray,
        m_ratings: np.ndarray,
    ) -> np.ndarray:
        self.model.eval()
        use_amp = self.device.type == "cuda"
        all_h = torch.zeros((self.n_movies, self.hidden_dim), dtype=torch.float32, device=self.device)
        all_m = np.arange(self.n_movies, dtype=np.int32)
        for batch_m in self._iter_dynamic_batches(all_m, m_indptr):
            ext = self._extract_batch(batch_m, m_indptr, m_users, m_ratings)
            if ext is None:
                continue
            bu, br, _, off, inv_s = ext
            t_u = torch.from_numpy(bu).to(self.device, non_blocking=True)
            t_r = torch.from_numpy(br).to(self.device, non_blocking=True)
            t_off = torch.from_numpy(off).to(self.device, non_blocking=True)
            t_inv = torch.from_numpy(inv_s).to(self.device, non_blocking=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                h = self.model.encode(t_u, t_off, t_r, t_inv)
            all_h[torch.from_numpy(batch_m.astype(np.int64)).to(self.device)] = h.float()

        preds = np.empty(len(target_users), dtype=np.float32)
        chunk = 262_144
        for s in range(0, len(target_users), chunk):
            e = min(s + chunk, len(target_users))
            tu = torch.from_numpy(target_users[s:e].astype(np.int64)).to(self.device)
            tm = torch.from_numpy(target_movies[s:e].astype(np.int64)).to(self.device)
            res = self.model.decode_pairs(all_h, tm, tu).cpu().numpy()
            base = self.mu + self.b_u[target_users[s:e]] + self.b_i[target_movies[s:e]]
            preds[s:e] = (base + res).astype(np.float32)
        del all_h
        return preds

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "state_dict": self.model.state_dict(),
                "best_val_rmse": self.best_val_rmse,
                "best_epoch": self.best_epoch,
            },
            path,
        )

    def load(self, path: Path) -> None:
        d = torch.load(path, map_location=self.device, weights_only=False)
        self.model.load_state_dict(d["state_dict"])
        self.best_val_rmse = float(d.get("best_val_rmse", self.best_val_rmse))
        self.best_epoch = int(d.get("best_epoch", self.best_epoch))


# ---------------------------------------------------------------------------
# 2. NVIDIA DeepRec (Kuchaiev & Ginsburg 2017) — 6-Layer SELU + Dense Refeeding
# ---------------------------------------------------------------------------

class DeepRecNet(nn.Module):
    """6-layer constrained SELU Autoencoder (17770 -> 512 -> 512 -> 1024 -> 512 -> 512 -> 17770)."""

    def __init__(
        self,
        n_movies: int = 17770,
        layers: tuple[int, ...] = (512, 512, 1024),
        dropout: float = 0.65,
    ) -> None:
        super().__init__()
        self.n_movies = n_movies
        self.layers = layers
        self.drop = nn.Dropout(dropout)

        dims = [n_movies] + list(layers)
        self.enc_weights = nn.ParameterList()
        self.enc_biases = nn.ParameterList()
        self.dec_biases = nn.ParameterList()

        for i in range(len(dims) - 1):
            w = nn.Parameter(torch.empty(dims[i + 1], dims[i]))
            nn.init.xavier_uniform_(w)
            self.enc_weights.append(w)
            self.enc_biases.append(nn.Parameter(torch.zeros(dims[i + 1])))
            self.dec_biases.append(nn.Parameter(torch.zeros(dims[i])))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = x
        for i in range(len(self.enc_weights)):
            h = F.selu(F.linear(h, self.enc_weights[i], self.enc_biases[i]))
        h = self.drop(h)
        # Tied-weight symmetric decoder (constrained autoencoder — Kuchaiev & Ginsburg 2017)
        for i in range(len(self.enc_weights) - 1, -1, -1):
            h = F.linear(h, self.enc_weights[i].t(), self.dec_biases[i])
            if i > 0:
                h = F.selu(h)
        return h


class DeepRecNVIDIA:
    """NVIDIA DeepRec trainer on RTX 3090 with Baseline Residuals + Dense Refeeding."""

    def __init__(
        self,
        n_users: int,
        n_movies: int,
        mu: float,
        b_u: np.ndarray,
        b_i: np.ndarray,
        layers: tuple[int, ...] = (512, 512, 1024),
        dropout: float = 0.65,
        lr: float = 0.0025,
        weight_decay: float = 1e-4,
        batch_users: int = 256,
        n_epochs: int = 18,
        refeeding_steps: int = 1,
        patience: int = 3,
        device: str = "cuda",
        seed: int = 42,
    ) -> None:
        self.n_users = n_users
        self.n_movies = n_movies
        self.mu = float(mu)
        self.b_u = b_u.astype(np.float32)
        self.b_i = b_i.astype(np.float32)
        self.layers = layers
        self.dropout = dropout
        self.lr = lr
        self.weight_decay = weight_decay
        self.batch_users = batch_users
        self.n_epochs = n_epochs
        self.refeeding_steps = refeeding_steps
        self.patience = patience
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        self.seed = seed

        torch.manual_seed(seed)
        self.model = DeepRecNet(n_movies, layers, dropout).to(self.device)
        self.history: list[dict[str, float]] = []
        self.best_val_rmse = float("inf")
        self.best_epoch = 0

    def _build_dense_batch(
        self,
        batch_u: np.ndarray,
        u_indptr: np.ndarray,
        u_movies: np.ndarray,
        u_ratings: np.ndarray,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        B = len(batch_u)
        X = np.zeros((B, self.n_movies), dtype=np.float32)
        M = np.zeros((B, self.n_movies), dtype=np.float32)
        for bi, u in enumerate(batch_u):
            s, e = int(u_indptr[u]), int(u_indptr[u + 1])
            if e <= s:
                continue
            ms = u_movies[s:e]
            rs = u_ratings[s:e].astype(np.float32)
            X[bi, ms] = rs - (self.mu + self.b_u[u] + self.b_i[ms])
            M[bi, ms] = 1.0
        return (
            torch.from_numpy(X).to(self.device, non_blocking=True),
            torch.from_numpy(M).to(self.device, non_blocking=True),
        )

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
    ) -> "DeepRecNVIDIA":
        opt = torch.optim.SGD(
            self.model.parameters(), lr=self.lr, momentum=0.9, weight_decay=self.weight_decay
        )
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=self.n_epochs, eta_min=self.lr * 0.05)
        use_amp = self.device.type == "cuda"
        scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

        rng = np.random.default_rng(self.seed)
        active_users = np.flatnonzero(np.diff(u_indptr) > 0).astype(np.int32)
        val_y_f64 = val_ratings.astype(np.float64)
        no_improve = 0

        for ep in range(1, self.n_epochs + 1):
            t0 = time.perf_counter()
            self.model.train()
            perm = rng.permutation(active_users)
            sq_err = 0.0
            n_obs = 0

            for b_start in range(0, len(perm), self.batch_users):
                batch_u = perm[b_start : b_start + self.batch_users]
                X, M = self._build_dense_batch(batch_u, u_indptr, u_movies, u_ratings)
                n_m = float(M.sum().item())
                if n_m < 1.0:
                    continue

                # Step 1: Forward & masked MSE loss
                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                    out = self.model(X)
                    diff = (out - X) * M
                    loss = (diff * diff).sum() / M.sum()
                scaler.scale(loss).backward()
                scaler.step(opt)
                scaler.update()

                sq_err += float(loss.detach().item()) * n_m
                n_obs += int(n_m)

                # Step 2: Dense Refeeding (Kuchaiev & Ginsburg 2017)
                for _ in range(self.refeeding_steps):
                    opt.zero_grad(set_to_none=True)
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                        in2 = out.detach()
                        out2 = self.model(in2)
                        # Match full dense output consistency + observed accuracy
                        diff2 = (out2 - in2)
                        loss2 = (diff2 * diff2).mean() * 0.25 + (((out2 - X) * M) ** 2).sum() / M.sum()
                    scaler.scale(loss2).backward()
                    scaler.step(opt)
                    scaler.update()
                    out = out2

            sched.step()
            tr_rmse = float(np.sqrt(sq_err / max(n_obs, 1)))
            val_preds = self.predict(val_users, val_movies, u_indptr, u_movies, u_ratings)
            val_rmse = float(np.sqrt(np.mean((val_y_f64 - np.clip(val_preds, 1.0, 5.0)) ** 2)))
            dt = time.perf_counter() - t0
            self.history.append({
                "epoch": float(ep),
                "train_rmse": tr_rmse,
                "val_rmse": val_rmse,
                "lr": float(opt.param_groups[0]["lr"]),
                "epoch_sec": dt,
            })

            if logger:
                logger.info(
                    "DeepRecNVIDIA(%s) Ep %02d/%02d | train_res=%.5f | val_rmse=%.5f | %.1fs",
                    "-".join(map(str, self.layers)), ep, self.n_epochs, tr_rmse, val_rmse, dt,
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
                        logger.info("Early stopping DeepRecNVIDIA at ep %d (best=%.5f)", ep, self.best_val_rmse)
                    break

        if checkpoint_path is not None and checkpoint_path.exists():
            self.load(checkpoint_path)
        return self

    @torch.no_grad()
    def predict(
        self,
        target_users: np.ndarray,
        target_movies: np.ndarray,
        u_indptr: np.ndarray,
        u_movies: np.ndarray,
        u_ratings: np.ndarray,
        chunk_users: int = 512,
    ) -> np.ndarray:
        self.model.eval()
        use_amp = self.device.type == "cuda"
        preds = np.empty(len(target_users), dtype=np.float32)

        # Group target indices by unique users to avoid redundant forward passes
        order = np.argsort(target_users, kind="mergesort")
        u_sorted = target_users[order]
        uniq_u, first_idx, counts = np.unique(u_sorted, return_index=True, return_counts=True)

        for s in range(0, len(uniq_u), chunk_users):
            e = min(s + chunk_users, len(uniq_u))
            bu = uniq_u[s:e]
            X, _ = self._build_dense_batch(bu, u_indptr, u_movies, u_ratings)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                out = self.model(X).float()
            out_np = out.cpu().numpy()

            for local_i in range(len(bu)):
                u = int(bu[local_i])
                p0 = int(first_idx[s + local_i])
                cnt = int(counts[s + local_i])
                orig_idxs = order[p0 : p0 + cnt]
                ms = target_movies[orig_idxs]
                preds[orig_idxs] = (self.mu + self.b_u[u] + self.b_i[ms] + out_np[local_i, ms]).astype(np.float32)

        return preds

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "state_dict": self.model.state_dict(),
                "best_val_rmse": self.best_val_rmse,
                "best_epoch": self.best_epoch,
            },
            path,
        )

    def load(self, path: Path) -> None:
        d = torch.load(path, map_location=self.device, weights_only=False)
        self.model.load_state_dict(d["state_dict"])
        self.best_val_rmse = float(d.get("best_val_rmse", self.best_val_rmse))
        self.best_epoch = int(d.get("best_epoch", self.best_epoch))
