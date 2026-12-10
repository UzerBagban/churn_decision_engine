"""Model training, calibration, prediction, and registry."""

from src.models.baseline import (
    build_feature_preprocessor,
    build_logreg_baseline,
    train_logreg_baseline,
)
from src.models.calibration import (
    calibrate_prefit_model,
    compute_calibration_metrics,
    tune_threshold_for_expected_value,
    tune_threshold_for_f1,
)
from src.models.predictor import (
    ChurnPredictor,
    classify_risk_tier,
    predict_with_confidence,
)
from src.models.registry import (
    ModelMetadata,
    list_model_artifacts,
    load_model_artifact,
    load_model_bundle,
    load_model_metadata,
    save_model_artifact,
)
from src.models.trainer import (
    DEFAULT_XGB_PARAMS,
    TrainingResult,
    build_xgb_classifier,
    build_xgb_pipeline,
    compute_scale_pos_weight,
    evaluate_binary_classifier,
    optimize_xgb_hyperparameters,
    train_churn_model,
)

__all__ = [
    "ChurnPredictor",
    "DEFAULT_XGB_PARAMS",
    "ModelMetadata",
    "TrainingResult",
    "build_feature_preprocessor",
    "build_logreg_baseline",
    "build_xgb_classifier",
    "build_xgb_pipeline",
    "calibrate_prefit_model",
    "classify_risk_tier",
    "compute_calibration_metrics",
    "compute_scale_pos_weight",
    "evaluate_binary_classifier",
    "list_model_artifacts",
    "load_model_artifact",
    "load_model_bundle",
    "load_model_metadata",
    "optimize_xgb_hyperparameters",
    "predict_with_confidence",
    "save_model_artifact",
    "train_churn_model",
    "train_logreg_baseline",
    "tune_threshold_for_expected_value",
    "tune_threshold_for_f1",
]
