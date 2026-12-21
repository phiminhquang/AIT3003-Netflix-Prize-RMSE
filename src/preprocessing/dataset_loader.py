"""Fast loader for processed Netflix Prize arrays and CSR structures."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from src.utils.tracking import PROJECT_ROOT


@dataclass
class SplitData:
    users: np.ndarray
    movies: np.ndarray
    ratings: np.ndarray
    days: np.ndarray


@dataclass
class QueryData:
    users: np.ndarray
    movies: np.ndarray
    days: np.ndarray


def load_query(split: str, processed_dir: Path | None = None) -> QueryData:
    """Load query coordinates while keeping holdout labels sealed."""
    processed_dir = processed_dir or (PROJECT_ROOT / "data/processed")
    return QueryData(**{
        field: np.load(processed_dir / f"{split}_{field}.npy", mmap_mode="r")
        for field in ("users", "movies", "days")
    })


@dataclass
class CSRData:
    indptr: np.ndarray
    indices: np.ndarray
    ratings: np.ndarray
    days: np.ndarray


def load_metadata(processed_dir: Path | None = None) -> dict:
    processed_dir = processed_dir or (PROJECT_ROOT / "data/processed")
    with (processed_dir / "metadata.json").open("r", encoding="utf-8") as f:
        return json.load(f)


def load_split(split: str, processed_dir: Path | None = None, mmap: bool = False) -> SplitData:
    """Load 'train', 'val', or 'test' split arrays."""
    processed_dir = processed_dir or (PROJECT_ROOT / "data/processed")
    mode = "r" if mmap else None
    return SplitData(
        users=np.load(processed_dir / f"{split}_users.npy", mmap_mode=mode),
        movies=np.load(processed_dir / f"{split}_movies.npy", mmap_mode=mode),
        ratings=np.load(processed_dir / f"{split}_ratings.npy", mmap_mode=mode),
        days=np.load(processed_dir / f"{split}_days.npy", mmap_mode=mode),
    )


def load_train_user_csr(processed_dir: Path | None = None) -> CSRData:
    processed_dir = processed_dir or (PROJECT_ROOT / "data/processed")
    return CSRData(
        indptr=np.load(processed_dir / "train_user_indptr.npy"),
        indices=np.load(processed_dir / "train_user_movies.npy"),
        ratings=np.load(processed_dir / "train_user_ratings.npy"),
        days=np.load(processed_dir / "train_user_days.npy"),
    )


def load_train_movie_csr(processed_dir: Path | None = None) -> CSRData:
    processed_dir = processed_dir or (PROJECT_ROOT / "data/processed")
    return CSRData(
        indptr=np.load(processed_dir / "train_movie_indptr.npy"),
        indices=np.load(processed_dir / "train_movie_users.npy"),
        ratings=np.load(processed_dir / "train_movie_ratings.npy"),
        days=np.load(processed_dir / "train_movie_days.npy"),
    )
