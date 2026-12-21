"""Conditional Softmax Restricted Boltzmann Machine (RBM) for Netflix Prize on RTX 3090.

Reference:
    Salakhutdinov, Mnih, & Hinton (ICML 2007), "Restricted Boltzmann Machines for
    Collaborative Filtering" — the core non-MF probabilistic model in BellKor's
    winning Netflix Prize ensemble.

Features:
- Observed-only sparse 5-way Softmax visible units (no missing-entry bias)
- Conditional implicit-feedback matrix D (binary rated-movie indicators)
- Annealed Contrastive Divergence schedule (CD-1 -> CD-3 -> CD-5 -> CD-9)
- Exports both expected rating predictions and full 5-class probability distributions
  P(r=1..5 | u, i) for downstream meta-stacking.
"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F


class ConditionalSoftmaxRBM:
    """GPU-accelerated Conditional Softmax RBM trained with Annealed CD-k."""

    def __init__(
        self,
        n_users: int,
        n_movies: int = 17770,
        n_hidden: int = 128,
        n_ratings: int = 5,
        lr_w: float = 0.004,
        lr_bv: float = 0.008,
        lr_bh: float = 0.008,
        lr_d: float = 0.002,
        weight_decay: float = 0.001,
        momentum_init: float = 0.5,
        momentum_final: float = 0.9,
        batch_users: int = 512,
        n_epochs: int = 36,
        patience: int = 5,
        device: str = "cuda",
        seed: int = 42,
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
        self.momentum_init = momentum_init
        self.momentum_final = momentum_final
        self.batch_users = batch_users
        self.n_epochs = n_epochs
        self.patience = patience
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        self.seed = seed

        gen = torch.Generator(device=self.device).manual_seed(seed)
        # W: (n_movies * 5, H) flattened for single fast index_select / index_add_
        self.W = torch.randn((n_movies * n_ratings, n_hidden), device=self.device, generator=gen) * 0.01
        self.D = torch.zeros((n_movies, n_hidden), device=self.device)
        self.bv = torch.zeros((n_movies, n_ratings), device=self.device)
        self.bh = torch.zeros(n_hidden, device=self.device)

        self.rating_values = torch.arange(1, n_ratings + 1, dtype=torch.float32, device=self.device)
        self.history: list[dict[str, float]] = []
        self.best_val_rmse = float("inf")
        self.best_epoch = 0

    def _init_visible_bias(self, u_movies: np.ndarray, u_ratings: np.ndarray) -> None:
        """Initialize visible biases to log empirical rating frequencies per movie (Salakhutdinov 2007)."""
        counts = np.zeros((self.n_movies, self.n_ratings), dtype=np.float64)
        np.add.at(counts, (u_movies.astype(np.int64), u_ratings.astype(np.int64) - 1), 1.0)
        # Laplace smoothing with global prior
        global_freq = counts.sum(axis=0)
        global_prob = (global_freq + 1.0) / (global_freq.sum() + self.n_ratings)
        probs = (counts + 5.0 * global_prob[None, :]) / (counts.sum(axis=1, keepdims=True) + 5.0)
        log_p = np.log(np.clip(probs, 1e-6, 1.0))
        log_p -= log_p.mean(axis=1, keepdims=True)
        self.bv = torch.from_numpy(log_p.astype(np.float32)).to(self.device)

    @staticmethod
    def _cd_steps_for_epoch(ep: int) -> int:
        if ep <= 12:
            return 1
        if ep <= 20:
            return 3
        if ep <= 28:
            return 5
        return 9

    def _pack_user_batch(
        self,
        batch_u: np.ndarray,
        u_indptr: np.ndarray,
        u_movies: np.ndarray,
        u_ratings: np.ndarray,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int] | None:
        starts = u_indptr[batch_u]
        ends = u_indptr[batch_u + 1]
        lens = ends - starts
        total = int(lens.sum())
        if total == 0:
            return None

        b_local_u = np.empty(total, dtype=np.int64)
        b_movies = np.empty(total, dtype=np.int64)
        b_ratings = np.empty(total, dtype=np.int64)
        pos = 0
        for idx in range(len(batch_u)):
            ln = int(lens[idx])
            if ln == 0:
                continue
            s = int(starts[idx])
            e = int(ends[idx])
            b_local_u[pos : pos + ln] = idx
            b_movies[pos : pos + ln] = u_movies[s:e]
            b_ratings[pos : pos + ln] = u_ratings[s:e] - 1  # 0..4
            pos += ln

        return (
            torch.from_numpy(b_local_u).to(self.device, non_blocking=True),
            torch.from_numpy(b_movies).to(self.device, non_blocking=True),
            torch.from_numpy(b_ratings).to(self.device, non_blocking=True),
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
    ) -> "ConditionalSoftmaxRBM":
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
            cd_k = self._cd_steps_for_epoch(ep)
            mom = self.momentum_init if ep <= 5 else self.momentum_final
            perm = rng.permutation(active_users)
            W_view = self.W.view(self.n_movies, self.n_ratings, self.n_hidden)

            for b_start in range(0, len(perm), self.batch_users):
                batch_u = perm[b_start : b_start + self.batch_users]
                packed = self._pack_user_batch(batch_u, u_indptr, u_movies, u_ratings)
                if packed is None:
                    continue
                lu, lm, lr_idx, B = packed
                inv_B = 1.0 / float(B)

                # Conditional implicit input: sum_{j in N(u)} D[j]
                cond_h = torch.zeros((B, self.n_hidden), dtype=torch.float32, device=self.device)
                cond_h.index_add_(0, lu, self.D[lm])

                # Positive phase: h0_prob = sigmoid(bh + cond_h + sum_{i} W[i, r_i])
                flat_pos = lm * self.n_ratings + lr_idx
                h_act = self.bh.unsqueeze(0) + cond_h
                h_act.index_add_(0, lu, self.W[flat_pos])
                h0_prob = torch.sigmoid(h_act)
                h_sample = (torch.rand_like(h0_prob) < h0_prob).float()

                # Positive sufficient statistics
                # Gather visible bias for observed movies once
                bv_obs = self.bv[lm]  # (E, 5)
                W_obs = W_view[lm]    # (E, 5, H)

                # Gibbs chain for cd_k steps
                hk = h_sample
                vk_prob = None
                hk_prob = h0_prob
                for step in range(cd_k):
                    # P(v_i = k | h) = softmax_k(bv[i, k] + W[i, k] . h)
                    h_for_e = hk[lu]  # (E, H)
                    logits = bv_obs + torch.einsum("ekh,eh->ek", W_obs, h_for_e)
                    vk_prob = F.softmax(logits, dim=-1)  # (E, 5)

                    if step < cd_k - 1:
                        # Sample categorical rating for intermediate Gibbs steps
                        vk_sample = torch.multinomial(vk_prob, num_samples=1).squeeze(-1)
                        flat_neg = lm * self.n_ratings + vk_sample
                        h_neg_act = self.bh.unsqueeze(0) + cond_h
                        h_neg_act.index_add_(0, lu, self.W[flat_neg])
                        hk_prob = torch.sigmoid(h_neg_act)
                        hk = (torch.rand_like(hk_prob) < hk_prob).float()
                    else:
                        # Use expected probabilities on final step for lower variance (Hinton 2010)
                        # sum_k vk_prob[e, k] * W_obs[e, k, :] -> (E, H)
                        vW_exp = torch.einsum("ek,ekh->eh", vk_prob, W_obs)
                        h_neg_act = self.bh.unsqueeze(0) + cond_h
                        h_neg_act.index_add_(0, lu, vW_exp)
                        hk_prob = torch.sigmoid(h_neg_act)

                # Compute gradients (normalized by batch size B)
                # dW: positive (at flat_pos) - negative (weighted by vk_prob)
                grad_W = torch.zeros_like(self.W)
                grad_W.index_add_(0, flat_pos, h0_prob[lu])
                # Negative phase for all 5 classes: outer(vk_prob, hk_prob[lu]) -> (E, 5, H)
                neg_outer = vk_prob.unsqueeze(-1) * hk_prob[lu].unsqueeze(1)  # (E, 5, H)
                grad_W_view = grad_W.view(self.n_movies, self.n_ratings, self.n_hidden)
                grad_W_view.index_add_(0, lm, -neg_outer)
                grad_W.mul_(inv_B)

                # dD: conditional implicit feedback gradient
                grad_D = torch.zeros_like(self.D)
                grad_D.index_add_(0, lm, (h0_prob - hk_prob)[lu])
                grad_D.mul_(inv_B)

                # dbv: positive one-hot - vk_prob
                one_hot_pos = F.one_hot(lr_idx, num_classes=self.n_ratings).float()
                grad_bv = torch.zeros_like(self.bv)
                grad_bv.index_add_(0, lm, one_hot_pos - vk_prob)
                grad_bv.mul_(inv_B)

                # dbh
                grad_bh = (h0_prob - hk_prob).mean(dim=0)

                # Momentum + weight decay parameter updates
                vW.mul_(mom).add_(grad_W - self.weight_decay * self.W, alpha=lr_w)
                self.W.add_(vW)

                vD.mul_(mom).add_(grad_D - self.weight_decay * self.D, alpha=lr_d)
                self.D.add_(vD)

                vbv.mul_(mom).add_(grad_bv, alpha=lr_bv)
                self.bv.add_(vbv)

                vbh.mul_(mom).add_(grad_bh, alpha=lr_bh)
                self.bh.add_(vbh)

            # Evaluate on probe_val
            val_preds, _ = self.predict_with_probs(val_users, val_movies, u_indptr, u_movies, u_ratings)
            val_rmse = float(np.sqrt(np.mean((val_y_f64 - np.clip(val_preds, 1.0, 5.0)) ** 2)))
            dt = time.perf_counter() - t0
            self.history.append({
                "epoch": float(ep),
                "cd_k": float(cd_k),
                "val_rmse": val_rmse,
                "lr_w": lr_w,
                "epoch_sec": dt,
            })

            if logger:
                logger.info(
                    "CondSoftmaxRBM(H=%d, CD-%d) Ep %02d/%02d | val_rmse=%.5f | lr=%.5f | %.1fs",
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
                # Gentle LR decay when plateauing
                lr_w *= 0.85
                lr_bv *= 0.85
                lr_bh *= 0.85
                lr_d *= 0.85
                if no_improve >= self.patience and ep >= 18:
                    if logger:
                        logger.info(
                            "Early stopping CondSoftmaxRBM at ep %d (best=%.5f @ ep %d)",
                            ep, self.best_val_rmse, self.best_epoch,
                        )
                    break

            # Mild annealing after CD increases
            if ep in (12, 20, 28):
                lr_w *= 0.78
                lr_bv *= 0.78
                lr_bh *= 0.78
                lr_d *= 0.78

        if checkpoint_path is not None and checkpoint_path.exists():
            self.load(checkpoint_path)
        return self

    @torch.no_grad()
    def compute_user_hidden_probs(
        self,
        u_indptr: np.ndarray,
        u_movies: np.ndarray,
        u_ratings: np.ndarray,
        chunk_users: int = 8192,
    ) -> torch.Tensor:
        """Compute hidden posteriors P(h=1 | V_u, N(u)) for all users on GPU."""
        H_all = torch.empty((self.n_users, self.n_hidden), dtype=torch.float32, device=self.device)
        all_u = np.arange(self.n_users, dtype=np.int32)
        for s in range(0, self.n_users, chunk_users):
            e = min(s + chunk_users, self.n_users)
            batch_u = all_u[s:e]
            packed = self._pack_user_batch(batch_u, u_indptr, u_movies, u_ratings)
            if packed is None:
                H_all[s:e] = torch.sigmoid(self.bh).unsqueeze(0)
                continue
            lu, lm, lr_idx, B = packed
            flat_pos = lm * self.n_ratings + lr_idx
            h_act = self.bh.unsqueeze(0).expand(B, -1).clone()
            h_act.index_add_(0, lu, self.W[flat_pos] + self.D[lm])
            H_all[s:e] = torch.sigmoid(h_act)
        return H_all

    @torch.no_grad()
    def predict_with_probs(
        self,
        target_users: np.ndarray,
        target_movies: np.ndarray,
        u_indptr: np.ndarray,
        u_movies: np.ndarray,
        u_ratings: np.ndarray,
        batch_size: int = 131_072,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return (expected_ratings, probs_5class) for target (user, movie) pairs."""
        H_all = self.compute_user_hidden_probs(u_indptr, u_movies, u_ratings)
        W_view = self.W.view(self.n_movies, self.n_ratings, self.n_hidden)
        n = len(target_users)
        preds = np.empty(n, dtype=np.float32)
        probs_out = np.empty((n, self.n_ratings), dtype=np.float32)

        for s in range(0, n, batch_size):
            e = min(s + batch_size, n)
            ut = torch.from_numpy(target_users[s:e].astype(np.int64)).to(self.device)
            mt = torch.from_numpy(target_movies[s:e].astype(np.int64)).to(self.device)
            hu = H_all[ut]  # (B, H)
            Wm = W_view[mt]  # (B, 5, H)
            logits = self.bv[mt] + torch.einsum("bkh,bh->bk", Wm, hu)
            p = F.softmax(logits, dim=-1)
            exp_r = (p * self.rating_values.unsqueeze(0)).sum(dim=-1)
            preds[s:e] = exp_r.cpu().numpy()
            probs_out[s:e] = p.cpu().numpy()

        del H_all
        return preds, probs_out

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "W": self.W.cpu(),
                "D": self.D.cpu(),
                "bv": self.bv.cpu(),
                "bh": self.bh.cpu(),
                "best_val_rmse": self.best_val_rmse,
                "best_epoch": self.best_epoch,
            },
            path,
        )

    def load(self, path: Path) -> None:
        d = torch.load(path, map_location=self.device, weights_only=False)
        self.W = d["W"].to(self.device)
        self.D = d["D"].to(self.device)
        self.bv = d["bv"].to(self.device)
        self.bh = d["bh"].to(self.device)
        self.best_val_rmse = float(d.get("best_val_rmse", self.best_val_rmse))
        self.best_epoch = int(d.get("best_epoch", self.best_epoch))
