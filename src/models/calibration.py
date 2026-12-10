"""Probability calibration and threshold optimization."""

from __future__ import annotations

from typing import Any, Literal

import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import brier_score_loss, f1_score


def calibrate_prefit_model(
    fitted_model: Any,
    x_cal: Any,
    y_cal: Any,
    method: Literal["isotonic", "sigmoid"] = "sigmoid",
) -> CalibratedClassifierCV:
    """Calibrate a pre-fitted classifier on a held-out temporal calibration slice."""
    try:
        from sklearn.frozen import FrozenEstimator

        calibrator = CalibratedClassifierCV(estimator=FrozenEstimator(fitted_model), method=method)
    except ImportError:
        calibrator = CalibratedClassifierCV(estimator=fitted_model, method=method, cv="prefit")
    calibrator.fit(x_cal, y_cal)
    return calibrator


def tune_threshold_for_f1(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    min_threshold: float = 0.05,
    max_threshold: float = 0.95,
    step: float = 0.01,
) -> tuple[float, float]:
    """Find the probability threshold maximizing binary F1 score."""
    y_true_arr = np.asarray(y_true, dtype=int)
    y_prob_arr = np.asarray(y_prob, dtype=float)
    candidates = np.arange(min_threshold, max_threshold + 1e-9, step)

    best_threshold = 0.50
    best_f1 = -1.0
    for thresh in candidates:
        preds = (y_prob_arr >= thresh).astype(int)
        score = float(f1_score(y_true_arr, preds, zero_division=0))
        if score > best_f1:
            best_f1 = score
            best_threshold = float(round(float(thresh), 4))
    return best_threshold, max(best_f1, 0.0)


def tune_threshold_for_expected_value(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    arr_usd: np.ndarray | float,
    save_lift: float = 0.35,
    intervention_cost_usd: float = 250.0,
    min_threshold: float = 0.05,
    max_threshold: float = 0.95,
    step: float = 0.01,
) -> tuple[float, float]:
    """Find the probability threshold maximizing total net expected save value."""
    y_true_arr = np.asarray(y_true, dtype=int)
    y_prob_arr = np.asarray(y_prob, dtype=float)
    arr_arr = np.broadcast_to(np.asarray(arr_usd, dtype=float), y_true_arr.shape)
    candidates = np.arange(min_threshold, max_threshold + 1e-9, step)

    best_threshold = 0.50
    best_ev = float("-inf")
    for thresh in candidates:
        intervene = y_prob_arr >= thresh
        if not np.any(intervene):
            ev = 0.0
        else:
            saved_value = np.where(y_true_arr == 1, arr_arr * save_lift, 0.0)
            ev = float(np.sum(np.where(intervene, saved_value - intervention_cost_usd, 0.0)))
        if ev > best_ev:
            best_ev = ev
            best_threshold = float(round(float(thresh), 4))
    return best_threshold, float(round(best_ev, 2))


def compute_calibration_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    n_bins: int = 10,
) -> dict[str, float]:
    """Compute Brier score and Expected Calibration Error (ECE)."""
    y_true_arr = np.asarray(y_true, dtype=float)
    y_prob_arr = np.clip(np.asarray(y_prob, dtype=float), 0.0, 1.0)
    brier = float(brier_score_loss(y_true_arr, y_prob_arr))

    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = max(len(y_true_arr), 1)
    for i in range(n_bins):
        low, high = bin_edges[i], bin_edges[i + 1]
        if i == n_bins - 1:
            mask = (y_prob_arr >= low) & (y_prob_arr <= high)
        else:
            mask = (y_prob_arr >= low) & (y_prob_arr < high)
        if np.any(mask):
            acc = float(np.mean(y_true_arr[mask]))
            conf = float(np.mean(y_prob_arr[mask]))
            ece += (float(np.sum(mask)) / n) * abs(acc - conf)

    return {"brier_score": round(brier, 6), "ece": round(float(ece), 6)}
