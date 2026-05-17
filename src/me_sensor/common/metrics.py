"""Regression metrics shared across surrogate training and analysis."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def mse(y_true: np.ndarray, y_pred: np.ndarray, *, sample_weight=None) -> float:
    return float(mean_squared_error(y_true, y_pred, sample_weight=sample_weight))


def rmse(y_true: np.ndarray, y_pred: np.ndarray, *, sample_weight=None) -> float:
    return float(np.sqrt(mean_squared_error(y_true, y_pred, sample_weight=sample_weight)))


def mae(y_true: np.ndarray, y_pred: np.ndarray, *, sample_weight=None) -> float:
    return float(mean_absolute_error(y_true, y_pred, sample_weight=sample_weight))


def r2(y_true: np.ndarray, y_pred: np.ndarray, *, sample_weight=None) -> float:
    return float(r2_score(y_true, y_pred, sample_weight=sample_weight))


def nrmse_pct(y_true: np.ndarray, y_pred: np.ndarray, eps: float = 1e-12) -> float:
    """RMSE divided by the RMS of the reference, expressed as a percentage."""
    rms_true = np.sqrt(np.mean(np.asarray(y_true) ** 2))
    return 100.0 * rmse(y_true, y_pred) / float(max(rms_true, eps))
