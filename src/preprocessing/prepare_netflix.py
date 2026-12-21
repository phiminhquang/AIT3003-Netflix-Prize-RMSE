"""Memory-efficient preprocessing pipeline for the full Netflix Prize dataset.

Streams directly from nf_prize_dataset.tar.gz -> training_set.tar without
unpacking 17,770 loose text files to disk, packs all 100.48M ratings into
~900 MB of typed NumPy arrays, strictly separates official probe.txt into
probe_val (50%) and probe_test (50%) with zero leakage, and builds CSR indices
for fast CPU (Numba) and GPU (PyTorch) training.
"""

from __future__ import annotations

import json
import tarfile
import time
from datetime import date, timedelta
from pathlib import Path

import numpy as np

from src.utils.tracking import PROJECT_ROOT, get_logger

EPOCH_DATE = date(1999, 11, 1)
MAX_ORIG_USER_ID = 2_650_000


def build_date_lookup() -> dict[bytes, int]:
    """Map ASCII YYYY-MM-DD bytes (1999-11-01..2006-12-31) to int16 day offsets."""
    lookup: dict[bytes, int] = {}
    cur = EPOCH_DATE
    end = date(2006, 12, 31)
    idx = 0
    while cur <= end:
        lookup[cur.isoformat().encode("ascii")] = idx
        cur += timedelta(days=1)
        idx += 1
    return lookup


def extract_core_files(archive_path: Path, extract_dir: Path, logger) -> dict[str, Path]:
    """Extract only the top-level files from nf_prize_dataset.tar.gz."""
    extract_dir.mkdir(parents=True, exist_ok=True)
    needed = {"training_set.tar", "probe.txt", "qualifying.txt", "movie_titles.txt", "README"}
    found: dict[str, Path] = {}

    for name in needed:
        candidate = extract_dir / name
        if candidate.exists() and candidate.stat().st_size > 0:
            found[name] = candidate

    if {"training_set.tar", "probe.txt"}.issubset(found.keys()):
        logger.info("Core raw files already extracted in %s", extract_dir)
        return found

    logger.info("Extracting core files from %s ...", archive_path)
    t0 = time.perf_counter()
    with tarfile.open(archive_path, "r:gz") as tf:
        for member in tf:
            base = Path(member.name).name
            if base in needed and member.isfile():
                out_path = extract_dir / base
                if not out_path.exists():
                    logger.info("  Extracting %s (%.1f MB)...", base, member.size / 1e6)
                    src_f = tf.extractfile(member)
                    assert src_f is not None
                    with out_path.open("wb") as dst_f:
                        while True:
                            chunk = src_f.read(8 * 1024 * 1024)
                            if not chunk:
                                break
                            dst_f.write(chunk)
                found[base] = out_path

    logger.info("Extraction finished in %.1fs", time.perf_counter() - t0)
    return found


def parse_training_tar(training_tar_path: Path, logger) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Stream all 100.48M ratings directly from training_set.tar into compact arrays."""
    logger.info("Streaming ratings from %s ...", training_tar_path)
    t0 = time.perf_counter()
    date_map = build_date_lookup()

    cap = 100_600_000
    orig_users = np.empty(cap, dtype=np.int32)
    movies = np.empty(cap, dtype=np.int16)
    ratings = np.empty(cap, dtype=np.uint8)
    days = np.empty(cap, dtype=np.int16)

    pos = 0
    file_count = 0

    with tarfile.open(training_tar_path, "r:") as tf:
        for member in tf:
            if not member.isfile() or not member.name.endswith(".txt"):
                continue
            fobj = tf.extractfile(member)
            if fobj is None:
                continue
            raw = fobj.read()
            lines = raw.splitlines()
            if not lines:
                continue
            # First line is "<movie_id>:"
            movie_id = int(lines[0][:-1]) - 1  # 0-based [0..17769]
            n_lines = len(lines) - 1
            if n_lines <= 0:
                continue

            if pos + n_lines > cap:
                new_cap = int((pos + n_lines) * 1.1)
                orig_users = np.resize(orig_users, new_cap)
                movies = np.resize(movies, new_cap)
                ratings = np.resize(ratings, new_cap)
                days = np.resize(days, new_cap)
                cap = new_cap

            u_list = [0] * n_lines
            r_list = [0] * n_lines
            d_list = [0] * n_lines
            for i in range(n_lines):
                line = lines[i + 1]
                c1 = line.find(b",")
                c2 = line.find(b",", c1 + 1)
                u_list[i] = int(line[:c1])
                r_list[i] = int(line[c1 + 1 : c2])
                d_list[i] = date_map[line[c2 + 1 :]]

            end = pos + n_lines
            orig_users[pos:end] = u_list
            movies[pos:end] = movie_id
            ratings[pos:end] = r_list
            days[pos:end] = d_list
            pos = end

            file_count += 1
            if file_count % 2500 == 0:
                logger.info(
                    "  Parsed %d/17770 movies (%d ratings, %.1fs)",
                    file_count,
                    pos,
                    time.perf_counter() - t0,
                )

    orig_users = orig_users[:pos].copy()
    movies = movies[:pos].copy()
    ratings = ratings[:pos].copy()
    days = days[:pos].copy()
    logger.info("Parsed %d movies, %d total ratings in %.1fs", file_count, pos, time.perf_counter() - t0)
    return orig_users, movies, ratings, days


def parse_probe_txt(probe_path: Path, logger) -> tuple[np.ndarray, np.ndarray]:
    """Parse official probe.txt into (orig_user_ids, movie_ids_0based)."""
    logger.info("Parsing %s ...", probe_path)
    orig_users: list[int] = []
    movies: list[int] = []
    cur_movie = -1
    with probe_path.open("rb") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            if line.endswith(b":"):
                cur_movie = int(line[:-1]) - 1
            else:
                orig_users.append(int(line))
                movies.append(cur_movie)
    logger.info("Parsed %d probe pairs", len(orig_users))
    return np.asarray(orig_users, dtype=np.int32), np.asarray(movies, dtype=np.int16)


def parse_movie_titles(titles_path: Path, out_path: Path, logger) -> None:
    """Parse movie_titles.txt into a clean JSON/CSV table."""
    if not titles_path.exists():
        return
    rows = []
    with titles_path.open("r", encoding="latin-1") as f:
        for line in f:
            line = line.rstrip("\r\n")
            if not line:
                continue
            parts = line.split(",", 2)
            mid = int(parts[0]) - 1
            yr = -1 if parts[1] == "NULL" else int(parts[1])
            title = parts[2] if len(parts) > 2 else ""
            rows.append((mid, yr, title))
    years = np.full(17770, -1, dtype=np.int16)
    for mid, yr, _ in rows:
        if 0 <= mid < 17770:
            years[mid] = yr
    np.save(out_path / "movie_release_years.npy", years)
    logger.info("Saved movie_release_years.npy (%d titles parsed)", len(rows))


def build_csr_index(
    primary_ids: np.ndarray,
    secondary_ids: np.ndarray,
    ratings: np.ndarray,
    days: np.ndarray,
    n_primary: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build CSR adjacency arrays sorted by primary_id (and secondary_id)."""
    order = np.argsort(primary_ids, kind="mergesort")
    p_sorted = primary_ids[order]
    counts = np.bincount(p_sorted, minlength=n_primary)
    indptr = np.zeros(n_primary + 1, dtype=np.int64)
    np.cumsum(counts, out=indptr[1:])
    return indptr, secondary_ids[order].copy(), ratings[order].copy(), days[order].copy()


def run_preprocessing(
    archive_path: Path | None = None,
    processed_dir: Path | None = None,
    seed: int = 42,
    val_ratio: float = 0.5,
) -> dict:
    """Run full deterministic preprocessing and verification."""
    archive_path = archive_path or (PROJECT_ROOT / "data/raw/nf_prize_dataset.tar.gz")
    processed_dir = processed_dir or (PROJECT_ROOT / "data/processed")
    extract_dir = PROJECT_ROOT / "data/raw/extracted"
    processed_dir.mkdir(parents=True, exist_ok=True)

    logger = get_logger("preprocessing", PROJECT_ROOT / "logs/preprocessing.log")
    t_total = time.perf_counter()

    files = extract_core_files(archive_path, extract_dir, logger)
    orig_users, movies, ratings, days = parse_training_tar(files["training_set.tar"], logger)
    probe_orig_users, probe_movies = parse_probe_txt(files["probe.txt"], logger)

    if "movie_titles.txt" in files:
        parse_movie_titles(files["movie_titles.txt"], processed_dir, logger)

    # Remap original customer IDs to contiguous [0 .. n_users-1]
    logger.info("Remapping original customer IDs to contiguous 0-based indices...")
    unique_orig_users = np.unique(orig_users)
    n_users = int(unique_orig_users.shape[0])
    n_movies = int(movies.max()) + 1
    max_uid = int(unique_orig_users.max())

    uid_lut = np.full(max_uid + 1, -1, dtype=np.int32)
    uid_lut[unique_orig_users] = np.arange(n_users, dtype=np.int32)

    users = uid_lut[orig_users]
    probe_users = uid_lut[probe_orig_users]
    assert np.all(users >= 0), "Unmapped user in training set"
    assert np.all(probe_users >= 0), "Unmapped user in probe set"
    del orig_users, probe_orig_users, uid_lut

    # Exact separation of official probe.txt from training_set using uint64 keys
    logger.info("Separating official probe.txt from training_set (zero-leakage check)...")
    all_keys = (movies.astype(np.uint64) << np.uint64(32)) | users.astype(np.uint64)
    probe_keys = (probe_movies.astype(np.uint64) << np.uint64(32)) | probe_users.astype(np.uint64)

    probe_keys_sorted = np.sort(probe_keys)
    idx = np.searchsorted(probe_keys_sorted, all_keys)
    idx_clipped = np.minimum(idx, len(probe_keys_sorted) - 1)
    is_probe = probe_keys_sorted[idx_clipped] == all_keys

    n_probe_matched = int(np.sum(is_probe))
    logger.info("Probe pairs expected: %d | matched in training_set: %d", len(probe_keys), n_probe_matched)
    assert n_probe_matched == len(probe_keys), (
        f"Probe match mismatch: expected {len(probe_keys)}, got {n_probe_matched}"
    )

    train_mask = ~is_probe
    tr_users = users[train_mask]
    tr_movies = movies[train_mask]
    tr_ratings = ratings[train_mask]
    tr_days = days[train_mask]

    pr_users = users[is_probe]
    pr_movies = movies[is_probe]
    pr_ratings = ratings[is_probe]
    pr_days = days[is_probe]

    # Release full arrays early to keep peak RAM low
    del users, movies, ratings, days, all_keys, probe_keys, probe_keys_sorted, idx, idx_clipped, is_probe, train_mask

    # Split official probe.txt deterministically 50/50 into probe_val and probe_test
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(pr_users))
    n_val = int(round(len(pr_users) * val_ratio))
    val_idx = perm[:n_val]
    test_idx = perm[n_val:]

    val_users, val_movies, val_ratings, val_days = (
        pr_users[val_idx],
        pr_movies[val_idx],
        pr_ratings[val_idx],
        pr_days[val_idx],
    )
    test_users, test_movies, test_ratings, test_days = (
        pr_users[test_idx],
        pr_movies[test_idx],
        pr_ratings[test_idx],
        pr_days[test_idx],
    )

    # Strict zero-overlap verification
    tr_k = (tr_movies.astype(np.uint64) << np.uint64(32)) | tr_users.astype(np.uint64)
    val_k = (val_movies.astype(np.uint64) << np.uint64(32)) | val_users.astype(np.uint64)
    test_k = (test_movies.astype(np.uint64) << np.uint64(32)) | test_users.astype(np.uint64)
    assert np.intersect1d(val_k, test_k).size == 0, "Leakage between val and test!"
    # Spot check train vs val/test via sorted probe keys
    vt_sorted = np.sort(np.concatenate([val_k, test_k]))
    check_idx = np.minimum(np.searchsorted(vt_sorted, tr_k), len(vt_sorted) - 1)
    assert not np.any(vt_sorted[check_idx] == tr_k), "Leakage between train and probe!"
    del tr_k, val_k, test_k, vt_sorted, check_idx
    logger.info("Zero-leakage assertion PASSED (train ∩ val = ∅, train ∩ test = ∅, val ∩ test = ∅)")

    # Save flat arrays
    logger.info("Saving compact NumPy arrays to %s ...", processed_dir)
    for prefix, u, m, r, d in [
        ("train", tr_users, tr_movies, tr_ratings, tr_days),
        ("val", val_users, val_movies, val_ratings, val_days),
        ("test", test_users, test_movies, test_ratings, test_days),
    ]:
        np.save(processed_dir / f"{prefix}_users.npy", u)
        np.save(processed_dir / f"{prefix}_movies.npy", m)
        np.save(processed_dir / f"{prefix}_ratings.npy", r)
        np.save(processed_dir / f"{prefix}_days.npy", d)

    # Build user-CSR and movie-CSR strictly on TRAIN (for SVD++, TimeSVD++, Item-KNN, I-AutoRec)
    logger.info("Building Train User-CSR index (for SVD++ & TimeSVD++)...")
    u_indptr, u_movies, u_ratings, u_days = build_csr_index(
        tr_users, tr_movies, tr_ratings, tr_days, n_users
    )
    np.save(processed_dir / "train_user_indptr.npy", u_indptr)
    np.save(processed_dir / "train_user_movies.npy", u_movies)
    np.save(processed_dir / "train_user_ratings.npy", u_ratings)
    np.save(processed_dir / "train_user_days.npy", u_days)
    del u_indptr, u_movies, u_ratings, u_days

    logger.info("Building Train Movie-CSR index (for Item-KNN & Sparse I-AutoRec)...")
    m_indptr, m_users, m_ratings, m_days = build_csr_index(
        tr_movies, tr_users, tr_ratings, tr_days, n_movies
    )
    np.save(processed_dir / "train_movie_indptr.npy", m_indptr)
    np.save(processed_dir / "train_movie_users.npy", m_users)
    np.save(processed_dir / "train_movie_ratings.npy", m_ratings)
    np.save(processed_dir / "train_movie_days.npy", m_days)
    del m_indptr, m_users, m_ratings, m_days

    # Save rating distribution & metadata
    rating_hist = {str(k): int(np.sum(tr_ratings == k)) for k in range(1, 6)}
    total_ratings = int(len(tr_users) + len(val_users) + len(test_users))
    sparsity = 1.0 - (total_ratings / (n_users * n_movies))

    metadata = {
        "n_users": n_users,
        "n_movies": n_movies,
        "total_ratings": total_ratings,
        "train_ratings": int(len(tr_users)),
        "val_ratings": int(len(val_users)),
        "test_ratings": int(len(test_users)),
        "sparsity": round(sparsity, 6),
        "train_global_mean": float(np.mean(tr_ratings, dtype=np.float64)),
        "train_global_std": float(np.std(tr_ratings, dtype=np.float64)),
        "val_mean": float(np.mean(val_ratings, dtype=np.float64)),
        "test_mean": float(np.mean(test_ratings, dtype=np.float64)),
        "min_day": int(min(tr_days.min(), val_days.min(), test_days.min())),
        "max_day": int(max(tr_days.max(), val_days.max(), test_days.max())),
        "train_rating_histogram": rating_hist,
        "split_protocol": "official_probe_50_50_val_test_seed42",
        "seed": seed,
        "preprocessing_time_sec": round(time.perf_counter() - t_total, 2),
    }
    with (processed_dir / "metadata.json").open("w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    logger.info("Preprocessing COMPLETE in %.1fs! Summary: %s", time.perf_counter() - t_total, json.dumps(metadata))
    return metadata


if __name__ == "__main__":
    run_preprocessing()
