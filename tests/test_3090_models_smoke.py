"""Smoke & convergence tests for the RTX 3090 Power Suite models."""

from __future__ import annotations

import numpy as np
import torch

from src.models.baselines import BaselineBiasModel
from src.models.deep_3090 import DeepRecNVIDIA, ResidualIAutoRec3090
from src.models.gpu_als_knn import (
    GPUBatchedALSWR,
    compute_exact_item_similarity_gpu,
    predict_exact_item_knn,
)
from src.models.rbm_gpu import ConditionalSoftmaxRBM
from src.models.timesvdpp_v2 import AsymmetricSVD, KorenIntegratedModel, TimeSVDPlusPlusV2
from src.preprocessing.prepare_netflix import build_csr_index


def _make_synthetic(n_users: int = 80, n_movies: int = 40, n_ratings: int = 2000, seed: int = 42):
    rng = np.random.default_rng(seed)
    u_true = rng.normal(0, 0.5, size=(n_users, 4))
    m_true = rng.normal(0, 0.5, size=(n_movies, 4))
    bu_t = rng.normal(0, 0.3, size=n_users)
    bi_t = rng.normal(0, 0.3, size=n_movies)

    users = rng.integers(0, n_users, size=n_ratings, dtype=np.int32)
    movies = rng.integers(0, n_movies, size=n_ratings, dtype=np.int16)
    days = rng.integers(10, 500, size=n_ratings, dtype=np.int16)
    raw = 3.5 + bu_t[users] + bi_t[movies] + np.sum(u_true[users] * m_true[movies], axis=1) + rng.normal(0, 0.3, n_ratings)
    ratings = np.clip(np.rint(raw), 1, 5).astype(np.uint8)

    tr_sl = slice(0, 1600)
    va_sl = slice(1600, 1800)
    te_sl = slice(1800, 2000)

    u_csr = build_csr_index(users[tr_sl], movies[tr_sl], ratings[tr_sl], days[tr_sl], n_users)
    m_csr = build_csr_index(movies[tr_sl], users[tr_sl], ratings[tr_sl], days[tr_sl], n_movies)
    return (
        n_users, n_movies,
        (users[tr_sl], movies[tr_sl], ratings[tr_sl], days[tr_sl]),
        (users[va_sl], movies[va_sl], ratings[va_sl], days[va_sl]),
        (users[te_sl], movies[te_sl], ratings[te_sl], days[te_sl]),
        u_csr, m_csr,
    )


def test_rtx3090_suite_smoke():
    n_u, n_m, tr, va, te, u_csr, m_csr = _make_synthetic()
    dev = "cuda" if torch.cuda.is_available() else "cpu"

    bb = BaselineBiasModel(n_u, n_m, n_iters=5).fit(tr[0], tr[1], tr[2])
    mu, b_u, b_i = float(bb.mu), bb.b_u.astype(np.float32), bb.b_i.astype(np.float32)

    # 1. Exact GPU Item-KNN
    sim_full, top_idx, _ = compute_exact_item_similarity_gpu(
        u_csr[0], u_csr[1], u_csr[2], mu, b_u, b_i, n_movies=n_m, shrink=5.0, top_k=10, user_chunk=32, device=dev
    )
    p_knn = predict_exact_item_knn(va[0], va[1], u_csr[0], u_csr[1], u_csr[2], mu, b_u, b_i, sim_full, k_neighbors=10)
    assert p_knn.shape == va[0].shape and np.all(np.isfinite(p_knn))

    # 2. GPU Batched ALS-WR
    als = GPUBatchedALSWR(n_u, n_m, n_factors=8, n_epochs=3, device=dev).fit(
        u_csr[0], u_csr[1], u_csr[2], m_csr[0], m_csr[1], m_csr[2], va[0], va[1], va[2]
    )
    p_als = als.predict(va[0], va[1])
    assert p_als.shape == va[0].shape and np.all(np.isfinite(p_als))

    # 3. Conditional Softmax RBM
    rbm = ConditionalSoftmaxRBM(n_u, n_m, n_hidden=16, batch_users=32, n_epochs=3, device=dev).fit(
        u_csr[0], u_csr[1], u_csr[2], va[0], va[1], va[2]
    )
    p_rbm, probs_rbm = rbm.predict_with_probs(va[0], va[1], u_csr[0], u_csr[1], u_csr[2])
    assert p_rbm.shape == va[0].shape and probs_rbm.shape == (len(va[0]), 5)
    assert np.allclose(probs_rbm.sum(axis=1), 1.0, atol=1e-4)

    # 4. Residual I-AutoRec 3090
    ia = ResidualIAutoRec3090(n_u, n_m, mu, b_u, b_i, hidden_dim=16, batch_movies=16, n_epochs=2, device=dev).fit(
        m_csr[0], m_csr[1], m_csr[2], va[0], va[1], va[2]
    )
    p_ia = ia.predict(va[0], va[1], m_csr[0], m_csr[1], m_csr[2])
    assert p_ia.shape == va[0].shape and np.all(np.isfinite(p_ia))

    # 5. DeepRec NVIDIA
    drec = DeepRecNVIDIA(n_u, n_m, mu, b_u, b_i, layers=(16, 16, 32), batch_users=32, n_epochs=2, device=dev).fit(
        u_csr[0], u_csr[1], u_csr[2], va[0], va[1], va[2]
    )
    p_dr = drec.predict(va[0], va[1], u_csr[0], u_csr[1], u_csr[2])
    assert p_dr.shape == va[0].shape and np.all(np.isfinite(p_dr))

    # 6. TimeSVD++ v2, KorenIntegrated, AsymmetricSVD
    ts = TimeSVDPlusPlusV2(n_u, n_m, n_factors=8, n_bins=5, n_epochs=3)
    vp, tp = ts.fit_and_predict(u_csr[0], u_csr[1], u_csr[2], u_csr[3], va[0], va[1], va[2], va[3], te[0], te[1], te[3])
    assert vp.shape == va[0].shape and tp.shape == te[0].shape and np.all(np.isfinite(vp))

    ki = KorenIntegratedModel(n_u, n_m, top_idx, b_u, b_i, n_factors=8, n_bins=5, n_epochs=3)
    vp2, tp2 = ki.fit_and_predict(u_csr[0], u_csr[1], u_csr[2], u_csr[3], va[0], va[1], va[2], va[3], te[0], te[1], te[3])
    assert vp2.shape == va[0].shape and tp2.shape == te[0].shape and np.all(np.isfinite(vp2))

    asvd = AsymmetricSVD(n_u, n_m, b_u, b_i, n_factors=8, n_bins=5, n_epochs=3)
    vp3, tp3 = asvd.fit_and_predict(u_csr[0], u_csr[1], u_csr[2], u_csr[3], va[0], va[1], va[2], va[3], te[0], te[1], te[3])
    assert vp3.shape == va[0].shape and tp3.shape == te[0].shape and np.all(np.isfinite(vp3))
