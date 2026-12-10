"""Probability calibration and threshold optimization."""

from __future__ import annotations

from typing import Any, Literal
from sklearn.calibration import CalibratedClassifierCV


def calibrate_prefit_model(
    fitted_model: Any,
    x_cal: Any,
    y_cal: Any,
    method: Literal["isotonic", "sigmoid"] = "sigmoid",
) -> CalibratedClassifierCV:
    """Calibrate a pre-fitted classifier on a held-out temporal calibration slice."""
    calibrator = CalibratedClassifierCV(estimator=fitted_model, method=method, cv="prefit")
    calibrator.fit(x_cal, y_cal)
    return calibrator
