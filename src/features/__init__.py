"""Feature engineering and temporal windowing."""

from src.features.rfm_velocity import (
    CANONICAL_CATEGORICAL_FEATURES,
    CANONICAL_FEATURES,
    CANONICAL_NUMERIC_FEATURES,
    EXTENDED_NUMERIC_FEATURES,
    build_feature_matrix,
    compute_lifecycle_stage,
    compute_rfm_scores,
    compute_rfm_velocity_features,
    compute_support_ticket_features,
)
from src.features.temporal_split import (
    TemporalWindow,
    temporal_train_cal_test_split,
    walk_forward_splits,
)

__all__ = [
    "CANONICAL_CATEGORICAL_FEATURES",
    "CANONICAL_FEATURES",
    "CANONICAL_NUMERIC_FEATURES",
    "EXTENDED_NUMERIC_FEATURES",
    "TemporalWindow",
    "build_feature_matrix",
    "compute_lifecycle_stage",
    "compute_rfm_scores",
    "compute_rfm_velocity_features",
    "compute_support_ticket_features",
    "temporal_train_cal_test_split",
    "walk_forward_splits",
]
