"""XGBoost and baseline training pipeline with walk-forward HPO, fold-safe SMOTE, and calibration."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline

from src.features.temporal_split import temporal_train_cal_test_split, walk_forward_splits
from src.models.baseline import build_feature_preprocessor, build_logreg_baseline
from src.models.calibration import (
    calibrate_prefit_model,
    tune_threshold_for_expected_value,
    tune_threshold_for_f1,
)

DEFAULT_XGB_PARAMS: dict[str, Any] = {
    "n_estimators": 200,
    "max_depth": 4,
    "learning_rate": 0.05,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "eval_metric": "aucpr",
    "random_state": 42,
}


def compute_scale_pos_weight(y: np.ndarray) -> float:
    """Compute N_neg / N_pos for binary classification."""
    y_arr = np.asarray(y)
    pos = float(np.sum(y_arr == 1))
    neg = float(np.sum(y_arr == 0))
    return neg / max(pos, 1.0)


def build_xgb_classifier(y_train: np.ndarray | None = None, **params: Any) -> Any:
    """Instantiate an XGBClassifier with optional scale_pos_weight."""
    from xgboost import XGBClassifier

    defaults = dict(DEFAULT_XGB_PARAMS)
    if y_train is not None and "scale_pos_weight" not in params:
        defaults["scale_pos_weight"] = compute_scale_pos_weight(y_train)
    defaults.update(params)
    return XGBClassifier(**defaults)


def _split_feature_types(
    df: pd.DataFrame,
    feature_cols: list[str],
) -> tuple[list[str], list[str]]:
    """Partition feature_cols into numeric and categorical columns."""
    numeric_cols = [c for c in feature_cols if pd.api.types.is_numeric_dtype(df[c])]
    categorical_cols = [c for c in feature_cols if c not in numeric_cols]
    return numeric_cols, categorical_cols


def build_xgb_pipeline(
    y_train: np.ndarray | None = None,
    numeric_features: list[str] | tuple[str, ...] | None = None,
    categorical_features: list[str] | tuple[str, ...] | None = None,
    use_smote: bool = False,
    smote_k_neighbors: int = 5,
    smote_random_state: int | None = None,
    **xgb_params: Any,
) -> Any:
    """Build a fold-safe XGBoost pipeline with ColumnTransformer and optional fold-only SMOTE."""
    preprocessor = build_feature_preprocessor(
        numeric_features=numeric_features,
        categorical_features=categorical_features,
        scale_numeric=False,
    )
    seed = smote_random_state if smote_random_state is not None else int(xgb_params.get("random_state", 42))

    if use_smote:
        try:
            from imblearn.over_sampling import SMOTE
            from imblearn.pipeline import Pipeline as ImbPipeline

            effective_k = smote_k_neighbors
            if y_train is not None:
                n_minority = int(np.sum(np.asarray(y_train) == 1))
                effective_k = max(1, min(smote_k_neighbors, n_minority - 1))

            clf_params = dict(xgb_params)
            clf_params.setdefault("scale_pos_weight", 1.0)
            clf_params.setdefault("random_state", seed)
            clf = build_xgb_classifier(y_train=None, **clf_params)
            return ImbPipeline(
                steps=[
                    ("preprocessor", preprocessor),
                    ("smote", SMOTE(k_neighbors=effective_k, random_state=seed)),
                    ("clf", clf),
                ]
            )
        except ImportError:
            pass

    clf_params = dict(xgb_params)
    clf_params.setdefault("random_state", seed)
    clf = build_xgb_classifier(y_train=y_train, **clf_params)
    return Pipeline(steps=[("preprocessor", preprocessor), ("clf", clf)])


def evaluate_binary_classifier(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float = 0.50,
) -> dict[str, float]:
    """Compute ROC-AUC, PR-AUC, F1, precision, recall, and Brier score."""
    y_true_arr = np.asarray(y_true, dtype=int)
    y_prob_arr = np.clip(np.asarray(y_prob, dtype=float), 0.0, 1.0)
    y_pred = (y_prob_arr >= threshold).astype(int)

    has_both_classes = len(np.unique(y_true_arr)) > 1
    roc_auc = float(roc_auc_score(y_true_arr, y_prob_arr)) if has_both_classes else 0.5
    pr_auc = float(average_precision_score(y_true_arr, y_prob_arr)) if has_both_classes else float(np.mean(y_true_arr))

    return {
        "roc_auc": round(roc_auc, 6),
        "pr_auc": round(pr_auc, 6),
        "f1": round(float(f1_score(y_true_arr, y_pred, zero_division=0)), 6),
        "precision": round(float(precision_score(y_true_arr, y_pred, zero_division=0)), 6),
        "recall": round(float(recall_score(y_true_arr, y_pred, zero_division=0)), 6),
        "brier_score": round(float(brier_score_loss(y_true_arr, y_prob_arr)), 6),
        "threshold": round(float(threshold), 4),
    }


def _score_cv_splits(
    df: pd.DataFrame,
    splits: list[tuple[pd.Index, pd.Index]],
    feature_cols: list[str],
    numeric_cols: list[str],
    categorical_cols: list[str],
    target_col: str,
    metric: Literal["pr_auc", "roc_auc"],
    use_smote: bool,
    random_state: int,
    xgb_params: dict[str, Any],
) -> float:
    """Evaluate parameter set across walk-forward temporal splits."""
    scores: list[float] = []
    for train_idx, val_idx in splits:
        x_tr = df.loc[train_idx, feature_cols]
        y_tr = df.loc[train_idx, target_col].to_numpy(dtype=int)
        x_va = df.loc[val_idx, feature_cols]
        y_va = df.loc[val_idx, target_col].to_numpy(dtype=int)

        if len(np.unique(y_tr)) < 2 or len(np.unique(y_va)) < 2:
            continue

        pipe = build_xgb_pipeline(
            y_train=y_tr,
            numeric_features=numeric_cols,
            categorical_features=categorical_cols,
            use_smote=use_smote,
            smote_random_state=random_state,
            **xgb_params,
        )
        pipe.fit(x_tr, y_tr)
        probs = pipe.predict_proba(x_va)[:, 1]
        score = (
            float(average_precision_score(y_va, probs))
            if metric == "pr_auc"
            else float(roc_auc_score(y_va, probs))
        )
        scores.append(score)

    return float(np.mean(scores)) if scores else 0.0


def optimize_xgb_hyperparameters(
    df: pd.DataFrame,
    feature_cols: list[str],
    target_col: str = "churned",
    date_col: str = "anchor_date",
    n_trials: int = 15,
    n_splits: int = 3,
    min_train_periods: int = 2,
    metric: Literal["pr_auc", "roc_auc"] = "pr_auc",
    use_smote: bool = False,
    random_state: int = 42,
    timeout: float | None = None,
) -> dict[str, Any]:
    """Run Bayesian Optuna TPE search over walk-forward splits with graceful fallback."""
    numeric_cols, categorical_cols = _split_feature_types(df, feature_cols)
    splits = walk_forward_splits(
        df, date_col=date_col, n_splits=n_splits, min_train_periods=min_train_periods
    )

    if n_trials <= 0:
        fallback_score = _score_cv_splits(
            df,
            splits,
            feature_cols,
            numeric_cols,
            categorical_cols,
            target_col,
            metric,
            use_smote,
            random_state,
            DEFAULT_XGB_PARAMS,
        )
        return {
            "best_params": dict(DEFAULT_XGB_PARAMS),
            "best_score": round(fallback_score, 6),
            "metric": metric,
            "n_trials_completed": 0,
            "used_optuna": False,
        }

    try:
        import optuna
    except ImportError:
        fallback_score = _score_cv_splits(
            df,
            splits,
            feature_cols,
            numeric_cols,
            categorical_cols,
            target_col,
            metric,
            use_smote,
            random_state,
            DEFAULT_XGB_PARAMS,
        )
        return {
            "best_params": dict(DEFAULT_XGB_PARAMS),
            "best_score": round(fallback_score, 6),
            "metric": metric,
            "n_trials_completed": 0,
            "used_optuna": False,
        }

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    sampler = optuna.samplers.TPESampler(seed=random_state)
    study = optuna.create_study(direction="maximize", sampler=sampler)

    def objective(trial: optuna.Trial) -> float:
        params = {
            "n_estimators": trial.suggest_int("n_estimators", 100, 350, step=50),
            "max_depth": trial.suggest_int("max_depth", 3, 6),
            "learning_rate": trial.suggest_float("learning_rate", 0.02, 0.2, log=True),
            "subsample": trial.suggest_float("subsample", 0.65, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.65, 1.0),
            "min_child_weight": trial.suggest_int("min_child_weight", 1, 8),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-2, 10.0, log=True),
            "gamma": trial.suggest_float("gamma", 0.0, 1.5),
            "eval_metric": "aucpr",
            "random_state": random_state,
        }
        return _score_cv_splits(
            df,
            splits,
            feature_cols,
            numeric_cols,
            categorical_cols,
            target_col,
            metric,
            use_smote,
            random_state,
            params,
        )

    study.optimize(objective, n_trials=n_trials, timeout=timeout)
    best_params = dict(DEFAULT_XGB_PARAMS)
    best_params.update(study.best_params)
    return {
        "best_params": best_params,
        "best_score": round(float(study.best_value), 6),
        "metric": metric,
        "n_trials_completed": len(study.trials),
        "used_optuna": True,
    }


@dataclass
class TrainingResult:
    """Container for trained, calibrated churn model artifacts and evaluation metrics."""

    model: Any
    raw_pipeline: Any
    model_type: Literal["xgboost", "logistic_regression"]
    feature_names: list[str]
    transformed_feature_names: list[str]
    threshold: float
    metrics: dict[str, float]
    best_params: dict[str, Any] = field(default_factory=dict)

    @property
    def preprocessor(self) -> Any:
        """Return the fitted preprocessing transformer if present."""
        if hasattr(self.raw_pipeline, "named_steps"):
            return self.raw_pipeline.named_steps.get("preprocessor")
        return None

    @property
    def estimator(self) -> Any:
        """Return the underlying fitted classifier (e.g., XGBClassifier)."""
        if hasattr(self.raw_pipeline, "named_steps"):
            return self.raw_pipeline.named_steps.get("clf", self.raw_pipeline)
        return self.raw_pipeline


def train_churn_model(
    df: pd.DataFrame,
    feature_cols: list[str],
    target_col: str = "churned",
    date_col: str = "anchor_date",
    model_type: Literal["xgboost", "logistic_regression"] = "xgboost",
    calibration_method: Literal["isotonic", "sigmoid"] = "sigmoid",
    threshold_objective: Literal["f1", "expected_value"] = "f1",
    arr_col: str = "monetary_arr_usd",
    save_lift: float = 0.35,
    intervention_cost_usd: float = 250.0,
    n_hpo_trials: int = 0,
    hpo_metric: Literal["pr_auc", "roc_auc"] = "pr_auc",
    use_smote: bool = False,
    train_frac: float = 0.6,
    cal_frac: float = 0.2,
    random_state: int = 42,
) -> TrainingResult:
    """Train, calibrate, threshold-tune, and evaluate a churn model with strict temporal splits."""
    train_df, cal_df, test_df = temporal_train_cal_test_split(
        df, date_col=date_col, train_frac=train_frac, cal_frac=cal_frac
    )

    numeric_cols, categorical_cols = _split_feature_types(train_df, feature_cols)
    x_train = train_df[feature_cols]
    y_train = train_df[target_col].to_numpy(dtype=int)
    x_cal = cal_df[feature_cols]
    y_cal = cal_df[target_col].to_numpy(dtype=int)
    x_test = test_df[feature_cols]
    y_test = test_df[target_col].to_numpy(dtype=int)

    best_params: dict[str, Any] = {}
    unique_train_dates = pd.to_datetime(train_df[date_col], utc=True).nunique()
    cv_min_train = 1 if unique_train_dates == 3 else max(1, min(2, unique_train_dates - 1))

    if model_type == "xgboost":
        if n_hpo_trials > 0 and unique_train_dates >= 3:
            hpo_res = optimize_xgb_hyperparameters(
                train_df,
                feature_cols=feature_cols,
                target_col=target_col,
                date_col=date_col,
                n_trials=n_hpo_trials,
                n_splits=min(3, unique_train_dates - 1),
                min_train_periods=cv_min_train,
                metric=hpo_metric,
                use_smote=use_smote,
                random_state=random_state,
            )
            best_params = hpo_res["best_params"]
        else:
            best_params = dict(DEFAULT_XGB_PARAMS)

        pipeline = build_xgb_pipeline(
            y_train=y_train,
            numeric_features=numeric_cols,
            categorical_features=categorical_cols,
            use_smote=use_smote,
            smote_random_state=random_state,
            **best_params,
        )
    elif model_type == "logistic_regression":
        best_c = 1.0
        if n_hpo_trials > 0 and unique_train_dates >= 3:
            splits = walk_forward_splits(
                train_df,
                date_col=date_col,
                n_splits=min(3, unique_train_dates - 1),
                min_train_periods=cv_min_train,
            )
            best_cv = -1.0
            for candidate_c in (0.005, 0.01, 0.05, 0.1, 0.5, 1.0, 5.0):
                scores: list[float] = []
                for tr_idx, va_idx in splits:
                    y_tr_fold = train_df.loc[tr_idx, target_col].to_numpy(dtype=int)
                    y_va_fold = train_df.loc[va_idx, target_col].to_numpy(dtype=int)
                    if len(np.unique(y_tr_fold)) < 2 or len(np.unique(y_va_fold)) < 2:
                        continue
                    fold_pipe = build_logreg_baseline(
                        max_iter=1000,
                        class_weight="balanced",
                        numeric_features=numeric_cols,
                        categorical_features=categorical_cols,
                        c=candidate_c,
                    )
                    fold_pipe.fit(train_df.loc[tr_idx, feature_cols], y_tr_fold)
                    va_probs = fold_pipe.predict_proba(train_df.loc[va_idx, feature_cols])[:, 1]
                    scores.append(
                        float(average_precision_score(y_va_fold, va_probs))
                        if hpo_metric == "pr_auc"
                        else float(roc_auc_score(y_va_fold, va_probs))
                    )
                mean_score = float(np.mean(scores)) if scores else 0.0
                if mean_score > best_cv:
                    best_cv = mean_score
                    best_c = candidate_c

        best_params = {"C": best_c, "max_iter": 1000, "class_weight": "balanced"}
        pipeline = build_logreg_baseline(
            max_iter=1000,
            class_weight="balanced",
            numeric_features=numeric_cols,
            categorical_features=categorical_cols,
            c=best_c,
        )
    else:
        raise ValueError(f"Unsupported model_type: {model_type}")

    pipeline.fit(x_train, y_train)

    calibrated = calibrate_prefit_model(
        fitted_model=pipeline,
        x_cal=x_cal,
        y_cal=y_cal,
        method=calibration_method,
    )

    cal_probs = calibrated.predict_proba(x_cal)[:, 1]
    if threshold_objective == "expected_value":
        arr_vals = cal_df[arr_col].to_numpy(dtype=float) if arr_col in cal_df.columns else 10000.0
        best_threshold, _ = tune_threshold_for_expected_value(
            y_cal,
            cal_probs,
            arr_usd=arr_vals,
            save_lift=save_lift,
            intervention_cost_usd=intervention_cost_usd,
        )
    else:
        best_threshold, _ = tune_threshold_for_f1(y_cal, cal_probs)

    test_probs = calibrated.predict_proba(x_test)[:, 1]
    metrics = evaluate_binary_classifier(y_test, test_probs, threshold=best_threshold)

    pre = pipeline.named_steps.get("preprocessor") if hasattr(pipeline, "named_steps") else None
    if pre is not None and hasattr(pre, "get_feature_names_out"):
        transformed_names = [str(name) for name in pre.get_feature_names_out()]
    else:
        transformed_names = list(feature_cols)

    return TrainingResult(
        model=calibrated,
        raw_pipeline=pipeline,
        model_type=model_type,
        feature_names=list(feature_cols),
        transformed_feature_names=transformed_names,
        threshold=best_threshold,
        metrics=metrics,
        best_params=best_params,
    )
