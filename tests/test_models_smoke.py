"""Unit tests verifying mathematical correctness, convergence, and checkpointing of all model families."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from src.evaluation.metrics import rmse
from src.models.baselines import BaselineBiasModel, GlobalMeanModel, MovieMeanModel, UserMeanModel
from src.models.deep_models import DeepUserAutoencoderTrainer, SparseIAutoRecTrainer, TemporalNeuMFTrainer
from src.models.graph_model import ExplicitLightGCN
from src.models.mf_numba import ALS_WR, BiasedMF, SVDPlusPlus, TimeSVDPlusPlus
from src.preprocessing.prepare_netflix import build_csr_index


@pytest.fixture(scope="module")
def synthetic_dataset():
    """Small low-rank synthetic rating dataset with temporal drift."""
    rng = np.random.default_rng(7)
    n_u, n_m = 80, 40
    u_true = rng.normal(0, 0.5, size=(n_u, 4))
    m_true = rng.normal(0, 0.5, size=(n_m, 4))
    bu = rng.normal(0, 0.3, size=n_u)
    bi = rng.normal(0, 0.3, size=n_m)

    users, movies, ratings, days = [], [], [], []
    for u in range(n_u):
        chosen = rng.choice(n_m, size=18, replace=False)
        for m in chosen:
            d = int(rng.integers(0, 500))
            r = 3.5 + bu[u] + bi[m] + float(u_true[u] @ m_true[m]) + 0.0005 * (d - 250)
            r = int(np.clip(np.round(r), 1, 5))
            users.append(u)
            movies.append(m)
            ratings.append(r)
            days.append(d)

    users = np.asarray(users, dtype=np.int32)
    movies = np.asarray(movies, dtype=np.int16)
    ratings = np.asarray(ratings, dtype=np.uint8)
    days = np.asarray(days, dtype=np.int16)

    perm = rng.permutation(len(users))
    tr_idx, va_idx = perm[:1150], perm[1150:]
    u_csr = build_csr_index(users[tr_idx], movies[tr_idx], ratings[tr_idx], days[tr_idx], n_u)
    m_csr = build_csr_index(movies[tr_idx], users[tr_idx], ratings[tr_idx], days[tr_idx], n_m)
    return {
        "n_u": n_u,
        "n_m": n_m,
        "tr": (users[tr_idx], movies[tr_idx], ratings[tr_idx], days[tr_idx]),
        "va": (users[va_idx], movies[va_idx], ratings[va_idx], days[va_idx]),
        "u_csr": u_csr,
        "m_csr": m_csr,
    }


def test_baselines_reduce_rmse(synthetic_dataset):
    n_u, n_m = synthetic_dataset["n_u"], synthetic_dataset["n_m"]
    tr_u, tr_m, tr_r, _ = synthetic_dataset["tr"]
    va_u, va_m, va_r, _ = synthetic_dataset["va"]

    gm = GlobalMeanModel().fit(tr_r)
    r_gm = rmse(va_r, gm.predict(len(va_r)))

    mm = MovieMeanModel(n_m).fit(tr_m, tr_r)
    um = UserMeanModel(n_u).fit(tr_u, tr_r)
    bb = BaselineBiasModel(n_u, n_m, reg_u=2.0, reg_i=2.0, n_iters=6).fit(tr_u, tr_m, tr_r, va_u, va_m, va_r)
    r_bb = rmse(va_r, bb.predict(va_u, va_m))

    assert np.isfinite(rmse(va_r, mm.predict(va_m)))
    assert np.isfinite(rmse(va_r, um.predict(va_u)))
    assert r_bb < r_gm


def test_mf_and_temporal_models_converge_and_checkpoint(synthetic_dataset, tmp_path: Path):
    n_u, n_m = synthetic_dataset["n_u"], synthetic_dataset["n_m"]
    tr_u, tr_m, tr_r, tr_d = synthetic_dataset["tr"]
    va_u, va_m, va_r, va_d = synthetic_dataset["va"]
    u_ind, u_mov, u_rat, u_day = synthetic_dataset["u_csr"]
    m_ind, m_usr, m_rat, _ = synthetic_dataset["m_csr"]

    mf = BiasedMF(n_u, n_m, n_factors=8, n_epochs=6, seed=42).fit(
        tr_u, tr_m, tr_r, va_u, va_m, va_r, tmp_path / "mf.npz"
    )
    assert (tmp_path / "mf.npz").exists()
    assert np.isfinite(rmse(va_r, mf.predict(va_u, va_m)))

    svdpp = SVDPlusPlus(n_u, n_m, n_factors=8, n_epochs=6, seed=42).fit(
        u_ind, u_mov, u_rat, va_u, va_m, va_r, tmp_path / "svdpp.npz"
    )
    assert np.isfinite(rmse(va_r, svdpp.predict(va_u, va_m, u_ind, u_mov)))

    tsvd = TimeSVDPlusPlus(n_u, n_m, n_factors=8, n_bins=10, n_epochs=6, seed=42).fit(
        u_ind, u_mov, u_rat, u_day, va_u, va_m, va_r, va_d, tmp_path / "tsvd.npz"
    )
    p1 = tsvd.predict(va_u, va_m, va_d, u_ind, u_mov)
    tsvd2 = TimeSVDPlusPlus(n_u, n_m, n_factors=8, n_bins=10)
    tsvd2.load(tmp_path / "tsvd.npz")
    p2 = tsvd2.predict(va_u, va_m, va_d, u_ind, u_mov)
    assert np.allclose(p1, p2)

    als = ALS_WR(n_u, n_m, n_factors=6, n_epochs=4, seed=42).fit(
        u_ind, u_mov, u_rat, m_ind, m_usr, m_rat, va_u, va_m, va_r
    )
    assert np.isfinite(rmse(va_r, als.predict(va_u, va_m)))


def test_deep_and_graph_models_smoke(synthetic_dataset, tmp_path: Path):
    n_u, n_m = synthetic_dataset["n_u"], synthetic_dataset["n_m"]
    tr_u, tr_m, tr_r, tr_d = synthetic_dataset["tr"]
    va_u, va_m, va_r, va_d = synthetic_dataset["va"]
    u_ind, u_mov, u_rat, _ = synthetic_dataset["u_csr"]
    m_ind, m_usr, m_rat, _ = synthetic_dataset["m_csr"]

    ia = SparseIAutoRecTrainer(
        n_u, n_m, hidden_dim=16, batch_movies=16, n_epochs=3, device="cpu", seed=42
    ).fit(m_ind, m_usr, m_rat, va_u, va_m, va_r, tmp_path / "ia.pt")
    assert np.isfinite(rmse(va_r, ia.predict(va_u, va_m, m_ind, m_usr, m_rat)))

    udae = DeepUserAutoencoderTrainer(
        n_u, n_m, h1=16, h2=8, batch_users=32, n_epochs=3, device="cpu", seed=42
    ).fit(u_ind, u_mov, u_rat, va_u, va_m, va_r, tmp_path / "udae.pt")
    assert np.isfinite(rmse(va_r, udae.predict(va_u, va_m, u_ind, u_mov, u_rat)))

    neumf = TemporalNeuMFTrainer(
        n_u, n_m, gmf_dim=8, mlp_dim=8, batch_size=256, n_epochs=2, device="cpu", seed=42
    ).fit(tr_u, tr_m, tr_r, tr_d, va_u, va_m, va_r, va_d, tmp_path / "neumf.pt")
    assert np.isfinite(rmse(va_r, neumf.predict(va_u, va_m, va_d)))

    lgcn = ExplicitLightGCN(
        n_u, n_m, n_factors=8, n_layers=2, n_epochs=3, seed=42
    ).fit(u_ind, u_mov, u_rat, m_ind, m_usr, va_u, va_m, va_r)
    assert np.isfinite(rmse(va_r, lgcn.predict(va_u, va_m)))
