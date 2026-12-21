"""Experiment reproducibility, logging, and append-only result tracking."""

from __future__ import annotations

import csv
import json
import logging
import os
import random
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def set_global_seed(seed: int = 42) -> None:
    """Set deterministic seeds across Python, NumPy, and PyTorch (if installed)."""
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
            torch.backends.cudnn.deterministic = False
            torch.backends.cudnn.benchmark = True
    except ImportError:
        pass


def get_logger(name: str, log_file: Path | None = None) -> logging.Logger:
    """Create a structured console + optional file logger."""
    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)
    if logger.handlers:
        return logger

    fmt = logging.Formatter(
        "[%(asctime)s] [%(levelname)s] %(name)s: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    sh = logging.StreamHandler()
    sh.setFormatter(fmt)
    logger.addHandler(sh)

    if log_file is not None:
        log_file.parent.mkdir(parents=True, exist_ok=True)
        fh = logging.FileHandler(log_file, encoding="utf-8")
        fh.setFormatter(fmt)
        logger.addHandler(fh)
    return logger


def record_experiment(
    experiment_id: str,
    model: str,
    data_split: str,
    parameters: dict[str, Any],
    val_rmse: float,
    val_mae: float,
    train_time_sec: float,
    test_rmse: float | None = None,
    test_mae: float | None = None,
    notes: str = "",
    history: list[dict[str, float]] | None = None,
    results_dir: Path | None = None,
) -> Path:
    """Append an experiment record without overwriting previous results."""
    results_dir = results_dir or (PROJECT_ROOT / "results")
    results_dir.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.now().isoformat(timespec="seconds")
    record = {
        "timestamp": timestamp,
        "experiment_id": experiment_id,
        "model": model,
        "data_split": data_split,
        "parameters": json.dumps(parameters, ensure_ascii=False, sort_keys=True),
        "val_rmse": round(float(val_rmse), 6),
        "val_mae": round(float(val_mae), 6),
        "test_rmse": "" if test_rmse is None else round(float(test_rmse), 6),
        "test_mae": "" if test_mae is None else round(float(test_mae), 6),
        "train_time_sec": round(float(train_time_sec), 2),
        "notes": notes,
    }

    csv_path = results_dir / "experiments.csv"
    write_header = not csv_path.exists()
    fieldnames = list(record.keys())
    with csv_path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if write_header:
            writer.writeheader()
        writer.writerow(record)

    jsonl_path = results_dir / "experiments.jsonl"
    full_record = dict(record)
    full_record["parameters_dict"] = parameters
    if history is not None:
        full_record["history"] = history
    with jsonl_path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(full_record, ensure_ascii=False) + "\n")

    return csv_path
