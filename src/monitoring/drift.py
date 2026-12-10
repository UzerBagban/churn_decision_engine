"""Feature and prediction drift monitoring (PSI / KS / Evidently)."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any, Literal, Sequence

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

from src.features.rfm_velocity import CANONICAL_NUMERIC_FEATURES

DriftStatus = Literal["stable", "watch", "alert"]

PSI_WATCH_THRESHOLD = 0.10
PSI_ALERT_THRESHOLD = 0.25
DEFAULT_KS_ALPHA = 0.01


@dataclass(frozen=True)
class FeatureDriftResult:
    """Drift metrics and alert status for a single numeric feature or score column."""

    feature: str
    psi: float
    psi_status: DriftStatus
    ks_statistic: float
    ks_p_value: float
    ks_drifted: bool
    status: DriftStatus
    ref_mean: float
    cur_mean: float
    ref_std: float
    cur_std: float
    n_reference: int
    n_current: int

    def to_dict(self) -> dict[str, Any]:
        """Serialize to JSON-compatible dictionary."""
        return asdict(self)


@dataclass
class DriftReport:
    """Aggregated feature and prediction drift audit report."""

    overall_status: DriftStatus
    alert_triggered: bool
    retraining_recommended: bool
    drifted_features: list[str]
    watch_features: list[str]
    feature_results: list[FeatureDriftResult]
    prediction_drift: FeatureDriftResult | None = None
    evidently_used: bool = False
    evidently_summary: dict[str, Any] | None = None
    evidently_error: str | None = None
    psi_watch_threshold: float = PSI_WATCH_THRESHOLD
    psi_alert_threshold: float = PSI_ALERT_THRESHOLD
    ks_alpha: float = DEFAULT_KS_ALPHA
    generated_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())

    def to_dict(self) -> dict[str, Any]:
        """Serialize report to a JSON-compatible dictionary."""
        return {
            "overall_status": self.overall_status,
            "alert_triggered": self.alert_triggered,
            "retraining_recommended": self.retraining_recommended,
            "drifted_features": list(self.drifted_features),
            "watch_features": list(self.watch_features),
            "feature_results": [r.to_dict() for r in self.feature_results],
            "prediction_drift": self.prediction_drift.to_dict() if self.prediction_drift else None,
            "evidently_used": self.evidently_used,
            "evidently_summary": self.evidently_summary,
            "evidently_error": self.evidently_error,
            "psi_watch_threshold": self.psi_watch_threshold,
            "psi_alert_threshold": self.psi_alert_threshold,
            "ks_alpha": self.ks_alpha,
            "generated_at": self.generated_at,
        }

    def to_json(self, indent: int = 2) -> str:
        """Serialize report to formatted JSON."""
        return json.dumps(self.to_dict(), indent=indent)


def _clean_numeric_array(values: np.ndarray | pd.Series | Sequence[float]) -> np.ndarray:
    """Convert input sequence to a 1D float64 array excluding NaNs and infinities."""
    arr = np.asarray(values, dtype=float).ravel()
    if arr.size == 0:
        return arr
    return arr[np.isfinite(arr)]


def compute_psi(expected: np.ndarray | pd.Series | Sequence[float], actual: np.ndarray | pd.Series | Sequence[float], bins: int = 10) -> float:
    """Compute Population Stability Index (PSI) between reference and current distributions."""
    exp_arr = _clean_numeric_array(expected)
    act_arr = _clean_numeric_array(actual)
    if exp_arr.size == 0 or act_arr.size == 0:
        return 0.0

    eps = 1e-6
    quantiles = np.linspace(0.0, 1.0, max(bins, 2) + 1)
    edges = np.unique(np.quantile(exp_arr, quantiles))
    if len(edges) < 2:
        # Reference is constant; if actual shifted away from reference constant, return high PSI.
        if np.allclose(act_arr, exp_arr[0]):
            return 0.0
        return 1.0

    # Widen outer edges to +/-inf so shifted out-of-range actual observations still count
    bin_edges = edges.copy()
    bin_edges[0] = -np.inf
    bin_edges[-1] = np.inf

    exp_counts, _ = np.histogram(exp_arr, bins=bin_edges)
    act_counts, _ = np.histogram(act_arr, bins=bin_edges)
    exp_pct = np.clip(exp_counts / max(len(exp_arr), 1), eps, None)
    act_pct = np.clip(act_counts / max(len(act_arr), 1), eps, None)
    return float(round(float(np.sum((act_pct - exp_pct) * np.log(act_pct / exp_pct))), 6))


def compute_ks_test(
    expected: np.ndarray | pd.Series | Sequence[float],
    actual: np.ndarray | pd.Series | Sequence[float],
) -> tuple[float, float]:
    """Run two-sample Kolmogorov-Smirnov test and return (statistic, p_value)."""
    exp_arr = _clean_numeric_array(expected)
    act_arr = _clean_numeric_array(actual)
    if exp_arr.size == 0 or act_arr.size == 0:
        return 0.0, 1.0

    res = ks_2samp(exp_arr, act_arr)
    return round(float(res.statistic), 6), round(float(res.pvalue), 6)


def classify_psi_status(
    psi: float,
    watch_threshold: float = PSI_WATCH_THRESHOLD,
    alert_threshold: float = PSI_ALERT_THRESHOLD,
) -> DriftStatus:
    """Classify PSI according to runbook thresholds (<0.10 stable, 0.10-0.25 watch, >0.25 alert)."""
    if psi > alert_threshold:
        return "alert"
    if psi >= watch_threshold:
        return "watch"
    return "stable"


def evaluate_feature_drift(
    feature_name: str,
    reference_values: np.ndarray | pd.Series | Sequence[float],
    current_values: np.ndarray | pd.Series | Sequence[float],
    *,
    bins: int = 10,
    psi_watch_threshold: float = PSI_WATCH_THRESHOLD,
    psi_alert_threshold: float = PSI_ALERT_THRESHOLD,
    ks_alpha: float = DEFAULT_KS_ALPHA,
) -> FeatureDriftResult:
    """Compute PSI and KS drift diagnostics for a single numeric column."""
    ref_arr = _clean_numeric_array(reference_values)
    cur_arr = _clean_numeric_array(current_values)

    psi = compute_psi(ref_arr, cur_arr, bins=bins)
    psi_status = classify_psi_status(
        psi,
        watch_threshold=psi_watch_threshold,
        alert_threshold=psi_alert_threshold,
    )
    ks_stat, ks_p = compute_ks_test(ref_arr, cur_arr)
    ks_drifted = bool(ks_p < ks_alpha)

    if psi_status == "alert" or ks_drifted:
        combined_status: DriftStatus = "alert"
    elif psi_status == "watch":
        combined_status = "watch"
    else:
        combined_status = "stable"

    return FeatureDriftResult(
        feature=feature_name,
        psi=psi,
        psi_status=psi_status,
        ks_statistic=ks_stat,
        ks_p_value=ks_p,
        ks_drifted=ks_drifted,
        status=combined_status,
        ref_mean=round(float(np.mean(ref_arr)), 6) if ref_arr.size else 0.0,
        cur_mean=round(float(np.mean(cur_arr)), 6) if cur_arr.size else 0.0,
        ref_std=round(float(np.std(ref_arr)), 6) if ref_arr.size else 0.0,
        cur_std=round(float(np.std(cur_arr)), 6) if cur_arr.size else 0.0,
        n_reference=int(ref_arr.size),
        n_current=int(cur_arr.size),
    )


def _run_evidently_drift(
    reference_df: pd.DataFrame,
    current_df: pd.DataFrame,
    columns: Sequence[str],
    html_output_path: Path | None = None,
) -> tuple[bool, dict[str, Any] | None, str | None]:
    """Run Evidently v0.7+ DataDriftPreset when available, returning (used, summary, error)."""
    cols = [c for c in columns if c in reference_df.columns and c in current_df.columns]
    if not cols or reference_df.empty or current_df.empty:
        return False, None, "Insufficient overlapping columns or rows for Evidently"

    try:
        from evidently import Report
        from evidently.presets import DataDriftPreset
    except Exception as exc:
        return False, None, f"Evidently unavailable: {exc}"

    try:
        ref_slice = reference_df[cols].copy()
        cur_slice = current_df[cols].copy()
        report = Report([DataDriftPreset(columns=cols)])
        snapshot = report.run(current_data=cur_slice, reference_data=ref_slice)
        raw_dict = snapshot.dict()

        drifted_columns_count = 0
        drifted_columns_share = 0.0
        column_scores: dict[str, dict[str, Any]] = {}

        for metric in raw_dict.get("metrics", []):
            cfg = metric.get("config", {})
            val = metric.get("value")
            metric_name = str(metric.get("metric_name", ""))
            if "DriftedColumnsCount" in metric_name and isinstance(val, dict):
                drifted_columns_count = int(round(float(val.get("count", 0.0))))
                drifted_columns_share = round(float(val.get("share", 0.0)), 6)
            elif "ValueDrift" in metric_name and "column" in cfg:
                col_name = str(cfg["column"])
                method = str(cfg.get("method", ""))
                threshold = cfg.get("threshold")
                score_val = float(val) if isinstance(val, (int, float, np.number)) else None
                column_scores[col_name] = {
                    "method": method,
                    "threshold": float(threshold) if threshold is not None else None,
                    "value": round(score_val, 6) if score_val is not None else None,
                }

        if html_output_path is not None and hasattr(snapshot, "save_html"):
            html_output_path.parent.mkdir(parents=True, exist_ok=True)
            snapshot.save_html(str(html_output_path))

        summary: dict[str, Any] = {
            "backend": "evidently",
            "drifted_columns_count": drifted_columns_count,
            "drifted_columns_share": drifted_columns_share,
            "columns_evaluated": cols,
            "column_scores": column_scores,
        }
        return True, summary, None
    except Exception as exc:
        return False, None, f"Evidently execution failed, using PSI/KS fallback: {exc}"


def evaluate_drift(
    reference_df: pd.DataFrame,
    current_df: pd.DataFrame,
    *,
    feature_columns: Sequence[str] | None = None,
    prediction_col: str | None = "churn_probability",
    bins: int = 10,
    psi_watch_threshold: float = PSI_WATCH_THRESHOLD,
    psi_alert_threshold: float = PSI_ALERT_THRESHOLD,
    ks_alpha: float = DEFAULT_KS_ALPHA,
    use_evidently: bool = True,
    evidently_html_path: Path | None = None,
) -> DriftReport:
    """Evaluate feature + prediction drift using PSI/KS and optional Evidently v0.7+ Report."""
    if feature_columns is None:
        candidate_features = [
            col
            for col in CANONICAL_NUMERIC_FEATURES
            if col in reference_df.columns and col in current_df.columns
        ]
        if not candidate_features:
            candidate_features = [
                col
                for col in reference_df.columns
                if col in current_df.columns
                and col != prediction_col
                and pd.api.types.is_numeric_dtype(reference_df[col])
                and pd.api.types.is_numeric_dtype(current_df[col])
            ]
    else:
        candidate_features = [
            col
            for col in feature_columns
            if col in reference_df.columns and col in current_df.columns
        ]

    feature_results: list[FeatureDriftResult] = [
        evaluate_feature_drift(
            col,
            reference_df[col].to_numpy(dtype=float),
            current_df[col].to_numpy(dtype=float),
            bins=bins,
            psi_watch_threshold=psi_watch_threshold,
            psi_alert_threshold=psi_alert_threshold,
            ks_alpha=ks_alpha,
        )
        for col in candidate_features
    ]

    prediction_drift: FeatureDriftResult | None = None
    if (
        prediction_col
        and prediction_col in reference_df.columns
        and prediction_col in current_df.columns
    ):
        prediction_drift = evaluate_feature_drift(
            prediction_col,
            reference_df[prediction_col].to_numpy(dtype=float),
            current_df[prediction_col].to_numpy(dtype=float),
            bins=bins,
            psi_watch_threshold=psi_watch_threshold,
            psi_alert_threshold=psi_alert_threshold,
            ks_alpha=ks_alpha,
        )

    evidently_cols = list(candidate_features)
    if prediction_drift is not None and prediction_col is not None:
        evidently_cols.append(prediction_col)

    evidently_used = False
    evidently_summary: dict[str, Any] | None = None
    evidently_error: str | None = None
    if use_evidently:
        evidently_used, evidently_summary, evidently_error = _run_evidently_drift(
            reference_df=reference_df,
            current_df=current_df,
            columns=evidently_cols,
            html_output_path=evidently_html_path,
        )

    all_checks = list(feature_results) + ([prediction_drift] if prediction_drift is not None else [])
    drifted_features = [r.feature for r in all_checks if r.status == "alert"]
    watch_features = [r.feature for r in all_checks if r.status == "watch"]

    if drifted_features:
        overall_status: DriftStatus = "alert"
    elif watch_features:
        overall_status = "watch"
    else:
        overall_status = "stable"

    return DriftReport(
        overall_status=overall_status,
        alert_triggered=bool(drifted_features),
        retraining_recommended=bool(drifted_features),
        drifted_features=drifted_features,
        watch_features=watch_features,
        feature_results=feature_results,
        prediction_drift=prediction_drift,
        evidently_used=evidently_used,
        evidently_summary=evidently_summary,
        evidently_error=evidently_error,
        psi_watch_threshold=psi_watch_threshold,
        psi_alert_threshold=psi_alert_threshold,
        ks_alpha=ks_alpha,
    )
