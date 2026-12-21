"""Core rating prediction metrics with strict clipping and error slicing."""

from __future__ import annotations

import numpy as np


def clip_predictions(preds: np.ndarray, min_val: float = 1.0, max_val: float = 5.0) -> np.ndarray:
    """Clip predicted ratings to the valid Netflix rating scale [1.0, 5.0]."""
    return np.clip(np.asarray(preds, dtype=np.float64), min_val, max_val)


def rmse(y_true: np.ndarray, y_pred: np.ndarray, clip: bool = True) -> float:
    """Compute Root Mean Square Error (RMSE)."""
    yt = np.asarray(y_true, dtype=np.float64)
    yp = clip_predictions(y_pred) if clip else np.asarray(y_pred, dtype=np.float64)
    if yt.shape != yp.shape:
        raise ValueError(f"Shape mismatch: y_true {yt.shape} vs y_pred {yp.shape}")
    diff = yt - yp
    return float(np.sqrt(np.mean(diff * diff)))


def mae(y_true: np.ndarray, y_pred: np.ndarray, clip: bool = True) -> float:
    """Compute Mean Absolute Error (MAE)."""
    yt = np.asarray(y_true, dtype=np.float64)
    yp = clip_predictions(y_pred) if clip else np.asarray(y_pred, dtype=np.float64)
    if yt.shape != yp.shape:
        raise ValueError(f"Shape mismatch: y_true {yt.shape} vs y_pred {yp.shape}")
    return float(np.mean(np.abs(yt - yp)))


def error_breakdown_by_bins(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    group_values: np.ndarray,
    bins: list[int | float],
    labels: list[str],
) -> list[dict[str, float | int | str]]:
    """Compute RMSE and MAE across activity/popularity/time buckets."""
    yt = np.asarray(y_true, dtype=np.float64)
    yp = clip_predictions(y_pred)
    gv = np.asarray(group_values)
    rows: list[dict[str, float | int | str]] = []
    for i, label in enumerate(labels):
        lo, hi = bins[i], bins[i + 1]
        mask = (gv >= lo) & (gv < hi)
        cnt = int(np.sum(mask))
        if cnt == 0:
            continue
        diff = yt[mask] - yp[mask]
        rows.append(
            {
                "bucket": label,
                "count": cnt,
                "rmse": float(np.sqrt(np.mean(diff * diff))),
                "mae": float(np.mean(np.abs(diff))),
                "bias_mean_err": float(np.mean(yp[mask] - yt[mask])),
            }
        )
    return rows
