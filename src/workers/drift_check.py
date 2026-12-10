"""Scheduled feature and prediction drift audit worker."""

from __future__ import annotations

import argparse
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
from typing import Any, Sequence
import uuid

import pandas as pd

from src.config import get_config
from src.data.db import get_sqlite_connection, query_dataframe
from src.features.temporal_split import _ensure_utc_timestamp
from src.monitoring.drift import (
    DEFAULT_KS_ALPHA,
    PSI_ALERT_THRESHOLD,
    PSI_WATCH_THRESHOLD,
    DriftReport,
    evaluate_drift,
)
from src.workers.batch_score import load_point_in_time_feature_matrix


def _infer_anchor_pair_from_db(db_path: Path | str) -> tuple[str, str]:
    """Infer (reference_anchor_date, current_anchor_date) from SQLite history."""
    pred_anchors = query_dataframe(
        db_path,
        "SELECT DISTINCT anchor_date FROM churn_predictions ORDER BY anchor_date ASC;",
        read_only=True,
    )
    if len(pred_anchors) >= 2:
        return str(pred_anchors.iloc[0]["anchor_date"]), str(pred_anchors.iloc[-1]["anchor_date"])

    label_anchors = query_dataframe(
        db_path,
        "SELECT DISTINCT anchor_date FROM churn_labels ORDER BY anchor_date ASC;",
        read_only=True,
    )
    if len(label_anchors) >= 2:
        return str(label_anchors.iloc[0]["anchor_date"]), str(label_anchors.iloc[-1]["anchor_date"])

    event_bounds = query_dataframe(
        db_path,
        "SELECT MIN(event_time) AS min_t, MAX(event_time) AS max_t FROM usage_events;",
        read_only=True,
    )
    if not event_bounds.empty and pd.notna(event_bounds.iloc[0]["max_t"]):
        max_ts = _ensure_utc_timestamp(str(event_bounds.iloc[0]["max_t"]))
        min_ts = _ensure_utc_timestamp(str(event_bounds.iloc[0]["min_t"]))
        ref_ts = max(min_ts + timedelta(days=30), max_ts - timedelta(days=30))
        if ref_ts >= max_ts:
            ref_ts = max_ts - timedelta(days=14)
        return ref_ts.isoformat(), max_ts.isoformat()

    now = datetime.now(timezone.utc)
    return (now - timedelta(days=30)).isoformat(), now.isoformat()


def load_window_features_and_predictions(
    db_path: Path | str,
    anchor_date: pd.Timestamp | str,
    *,
    observation_days: int = 90,
    status: str | None = "active",
) -> pd.DataFrame:
    """Load point-in-time features and any persisted churn_predictions at anchor_date."""
    anchor_ts = _ensure_utc_timestamp(anchor_date)
    anchor_iso = anchor_ts.isoformat()
    features_df = load_point_in_time_feature_matrix(
        db_path,
        anchor_ts,
        observation_days=observation_days,
        status=status,
    )
    if features_df.empty:
        return features_df

    preds_df = query_dataframe(
        db_path,
        """
        SELECT account_id, churn_probability, risk_tier
        FROM churn_predictions
        WHERE anchor_date = ?
        ORDER BY created_at DESC;
        """,
        params=(anchor_iso,),
        read_only=True,
    )
    if not preds_df.empty:
        preds_latest = preds_df.drop_duplicates(subset=["account_id"], keep="first")
        features_df = features_df.merge(preds_latest, on="account_id", how="left")
    return features_df


def run_drift_check(
    *,
    db_path: Path | str | None = None,
    reference_df: pd.DataFrame | None = None,
    current_df: pd.DataFrame | None = None,
    reference_anchor_date: pd.Timestamp | str | None = None,
    current_anchor_date: pd.Timestamp | str | None = None,
    feature_columns: Sequence[str] | None = None,
    prediction_col: str | None = "churn_probability",
    psi_watch_threshold: float = PSI_WATCH_THRESHOLD,
    psi_alert_threshold: float = PSI_ALERT_THRESHOLD,
    ks_alpha: float = DEFAULT_KS_ALPHA,
    use_evidently: bool = True,
    output_json_path: Path | str | None = None,
    evidently_html_path: Path | str | None = None,
    write_audit_log: bool = True,
) -> dict[str, Any]:
    """Compare reference vs current windows and emit structured JSON drift summary + alert status."""
    cfg = get_config()
    resolved_db = Path(db_path) if db_path is not None else cfg.db_path

    ref_anchor_str = str(reference_anchor_date) if reference_anchor_date is not None else None
    cur_anchor_str = str(current_anchor_date) if current_anchor_date is not None else None

    if reference_df is None or current_df is None:
        if ref_anchor_str is None or cur_anchor_str is None:
            inferred_ref, inferred_cur = _infer_anchor_pair_from_db(resolved_db)
            ref_anchor_str = ref_anchor_str or inferred_ref
            cur_anchor_str = cur_anchor_str or inferred_cur

        if reference_df is None:
            reference_df = load_window_features_and_predictions(
                resolved_db,
                ref_anchor_str,
                observation_days=cfg.observation_window_days,
            )
        if current_df is None:
            current_df = load_window_features_and_predictions(
                resolved_db,
                cur_anchor_str,
                observation_days=cfg.observation_window_days,
            )

    report: DriftReport = evaluate_drift(
        reference_df=reference_df,
        current_df=current_df,
        feature_columns=feature_columns,
        prediction_col=prediction_col,
        psi_watch_threshold=psi_watch_threshold,
        psi_alert_threshold=psi_alert_threshold,
        ks_alpha=ks_alpha,
        use_evidently=use_evidently,
        evidently_html_path=Path(evidently_html_path) if evidently_html_path else None,
    )

    payload = report.to_dict()
    payload["reference_anchor_date"] = ref_anchor_str
    payload["current_anchor_date"] = cur_anchor_str
    payload["n_reference_rows"] = int(len(reference_df))
    payload["n_current_rows"] = int(len(current_df))

    if output_json_path is not None:
        out_path = Path(output_json_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    if write_audit_log and resolved_db.exists():
        conn = get_sqlite_connection(resolved_db, read_only=False)
        try:
            with conn:
                conn.execute(
                    """
                    INSERT INTO audit_logs (
                        audit_id, actor, action, resource_type, resource_id, details_json, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?);
                    """,
                    (
                        f"audit_drift_{uuid.uuid4().hex[:12]}",
                        "drift_check_worker",
                        "drift_audit",
                        "feature_window",
                        cur_anchor_str or "dataframe_window",
                        json.dumps(
                            {
                                "overall_status": payload["overall_status"],
                                "alert_triggered": payload["alert_triggered"],
                                "drifted_features": payload["drifted_features"],
                                "watch_features": payload["watch_features"],
                                "evidently_used": payload["evidently_used"],
                            }
                        ),
                        datetime.now(timezone.utc).isoformat(),
                    ),
                )
        finally:
            conn.close()

    return payload


def build_parser() -> argparse.ArgumentParser:
    """Build CLI argument parser for the drift monitoring worker."""
    parser = argparse.ArgumentParser(description="Feature and prediction drift check worker")
    parser.add_argument("--db-path", type=Path, default=None, help="Path to SQLite database")
    parser.add_argument("--reference-anchor", type=str, default=None, help="Reference ISO anchor date")
    parser.add_argument("--current-anchor", type=str, default=None, help="Current ISO anchor date")
    parser.add_argument("--output-json", type=Path, default=None, help="Optional JSON output file path")
    parser.add_argument("--no-evidently", action="store_true", help="Disable Evidently and run PSI/KS only")
    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for scheduled drift monitoring jobs."""
    args = build_parser().parse_args(argv)
    result = run_drift_check(
        db_path=args.db_path,
        reference_anchor_date=args.reference_anchor,
        current_anchor_date=args.current_anchor,
        output_json_path=args.output_json,
        use_evidently=not args.no_evidently,
    )
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
