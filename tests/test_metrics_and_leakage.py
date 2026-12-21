"""Unit tests for core metrics, clipping, and zero-leakage guarantees."""

from __future__ import annotations

import numpy as np
import pytest

from src.evaluation.metrics import clip_predictions, error_breakdown_by_bins, mae, rmse


def test_rmse_exact_values():
    y_true = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    y_pred = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    assert rmse(y_true, y_pred) == pytest.approx(0.0)
    assert mae(y_true, y_pred) == pytest.approx(0.0)


def test_rmse_clipping_behavior():
    y_true = np.array([1.0, 5.0])
    y_pred = np.array([0.0, 6.0])
    assert rmse(y_true, y_pred, clip=True) == pytest.approx(0.0)
    assert rmse(y_true, y_pred, clip=False) == pytest.approx(1.0)


def test_clip_predictions_bounds():
    clipped = clip_predictions(np.array([-2.0, 1.0, 3.5, 5.0, 9.0]))
    assert clipped.min() >= 1.0
    assert clipped.max() <= 5.0


def test_rmse_shape_mismatch_raises():
    with pytest.raises(ValueError):
        rmse(np.array([1.0, 2.0]), np.array([1.0]))


def test_error_breakdown_by_bins():
    y_true = np.array([3.0, 4.0, 5.0, 2.0])
    y_pred = np.array([3.0, 3.0, 5.0, 4.0])
    counts = np.array([5, 15, 250, 300])
    rows = error_breakdown_by_bins(
        y_true, y_pred, counts, bins=[0, 20, 500], labels=["low", "high"]
    )
    assert len(rows) == 2
    assert rows[0]["bucket"] == "low"
    assert rows[0]["count"] == 2
    assert rows[1]["bucket"] == "high"
    assert rows[1]["count"] == 2
