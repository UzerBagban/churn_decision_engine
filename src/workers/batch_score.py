"""Scheduled batch scoring and SHAP attribution worker."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any
import uuid

import numpy as np
import pandas as pd

from src.config import get_config
from src.data.db import (
    get_sqlite_connection,
    init_sqlite_schema,
    load_accounts,
    load_support_tickets,
    load_usage_events,
)
from src.explainability.shap_explainer import ShapChurnExplainer
from src.features.rfm_velocity import CANONICAL_FEATURES, build_feature_matrix
from src.features.temporal_split import _ensure_utc_timestamp
from src.models.predictor import ChurnPredictor
from src.strategy.save_engine import compute_expected_save_value, select_playbook


@dataclass
class BatchScoringResult:
    """Summary and scored predictions returned by batch scoring."""

    anchor_date: str
    model_name: str
    model_version: str
    accounts_scored: int
    risk_tier_counts: dict[str, int]
    total_arr_at_risk_usd: float
    mean_churn_probability: float
    predictions: pd.DataFrame

    def to_dict(self) -> dict[str, Any]:
        """Serialize summary metadata to JSON-compatible dictionary."""
        return {
            "anchor_date": self.anchor_date,
            "model_name": self.model_name,
            "model_version": self.model_version,
            "accounts_scored": self.accounts_scored,
            "risk_tier_counts": self.risk_tier_counts,
            "total_arr_at_risk_usd": self.total_arr_at_risk_usd,
            "mean_churn_probability": self.mean_churn_probability,
        }


def load_point_in_time_feature_matrix(
    db_path: Path | str,
    anchor_date: pd.Timestamp | str,
    *,
    observation_days: int = 90,
    status: str | None = "active",
) -> pd.DataFrame:
    """Load accounts/events/tickets from SQLite and build point-in-time features."""
    anchor_ts = _ensure_utc_timestamp(anchor_date)
    anchor_iso = anchor_ts.isoformat()

    accounts_df = load_accounts(db_path, status=status)
    if accounts_df.empty and status is not None:
        accounts_df = load_accounts(db_path, status=None)
    if accounts_df.empty:
        return pd.DataFrame()

    events_df = load_usage_events(db_path, end_time=anchor_iso)
    tickets_df = load_support_tickets(db_path, end_time=anchor_iso)

    # Enrich onboarding_completion_pct from latest event <= anchor_date if available.
    if not events_df.empty and "onboarding_completion_pct" in events_df.columns:
        ev_sorted = events_df.copy()
        ev_sorted["event_time"] = pd.to_datetime(ev_sorted["event_time"], utc=True)
        ev_sorted = ev_sorted[ev_sorted["event_time"] <= anchor_ts].sort_values("event_time")
        latest_onb = ev_sorted.groupby("account_id")["onboarding_completion_pct"].last()
        accounts_df = accounts_df.copy()
        accounts_df["onboarding_completion_pct"] = (
            accounts_df["account_id"].map(latest_onb).fillna(1.0).astype(float)
        )

    return build_feature_matrix(
        accounts_df=accounts_df,
        events_df=events_df,
        tickets_df=tickets_df,
        anchor_date=anchor_ts,
        observation_days=observation_days,
    )


def _format_driver_value(val: Any) -> float | str:
    """Format a feature value cleanly for JSON driver serialization."""
    if isinstance(val, (int, float, np.number)) and not pd.isna(val):
        return round(float(val), 6)
    return str(val)


def _compute_top_shap_drivers(
    predictor: ChurnPredictor,
    feature_df: pd.DataFrame,
    *,
    top_k: int = 5,
) -> list[list[dict[str, float | str]]]:
    """Compute top-k SHAP attributions per row, falling back gracefully for non-tree models."""
    feature_names = list(predictor.feature_names) if predictor.feature_names else [
        c for c in CANONICAL_FEATURES if c in feature_df.columns
    ]
    if feature_df.empty or not feature_names:
        return [[] for _ in range(len(feature_df))]

    aligned = predictor._align_dataframe(feature_df)

    try:
        explainer = ShapChurnExplainer(predictor.model, feature_names=feature_names)
        shap_matrix = explainer.explain_batch(aligned)
        drivers_per_row: list[list[dict[str, float | str]]] = []
        for row_idx in range(len(aligned)):
            row_vals = aligned.iloc[row_idx]
            row_shap = shap_matrix[row_idx]
            ranked = sorted(
                zip(feature_names, row_shap, [row_vals[f] for f in feature_names]),
                key=lambda item: abs(float(item[1])),
                reverse=True,
            )[:top_k]
            drivers_per_row.append(
                [
                    {
                        "feature": name,
                        "shap_value": round(float(sv), 6),
                        "value": _format_driver_value(val),
                    }
                    for name, sv, val in ranked
                ]
            )
        return drivers_per_row
    except Exception:
        # Deterministic fallback when model is not tree-based (e.g., LogisticRegression baseline).
        numeric_cols = [c for c in feature_names if pd.api.types.is_numeric_dtype(aligned[c])]
        medians = {c: float(aligned[c].median()) for c in numeric_cols}
        stds = {c: max(float(aligned[c].std(ddof=0)), 1e-6) for c in numeric_cols}
        fallback_drivers: list[list[dict[str, float | str]]] = []
        for row_idx in range(len(aligned)):
            row_vals = aligned.iloc[row_idx]
            scored: list[tuple[str, float, Any]] = []
            for name in feature_names:
                val = row_vals[name]
                if name in numeric_cols and pd.notna(val):
                    z = (float(val) - medians[name]) / stds[name]
                    scored.append((name, round(z * 0.1, 6), val))
                else:
                    scored.append((name, 0.0, val))
            ranked = sorted(scored, key=lambda item: abs(item[1]), reverse=True)[:top_k]
            fallback_drivers.append(
                [
                    {
                        "feature": name,
                        "shap_value": sv,
                        "value": _format_driver_value(val),
                    }
                    for name, sv, val in ranked
                ]
            )
        return fallback_drivers


def run_batch_scoring(
    *,
    db_path: Path | str | None = None,
    model_dir: Path | str | None = None,
    model_name: str | None = None,
    anchor_date: pd.Timestamp | str | None = None,
    predictor: ChurnPredictor | None = None,
    observation_days: int | None = None,
    top_k_drivers: int = 5,
    status: str | None = "active",
    limit: int | None = None,
    write_save_plays: bool = True,
    write_audit_log: bool = True,
) -> BatchScoringResult:
    """Load telemetry from SQLite, score accounts, explain drivers, and persist predictions."""
    cfg = get_config()
    resolved_db = Path(db_path) if db_path is not None else cfg.db_path
    resolved_model_dir = Path(model_dir) if model_dir is not None else cfg.model_dir
    if model_name is not None:
        resolved_model_name = model_name
    else:
        from src.api.app import _select_model_artifact_name

        resolved_model_name = (
            _select_model_artifact_name(resolved_model_dir, cfg.primary_model_type)
            or cfg.primary_model_type
        )
    resolved_obs_days = observation_days if observation_days is not None else cfg.observation_window_days
    anchor_ts = _ensure_utc_timestamp(anchor_date if anchor_date is not None else datetime.now(timezone.utc).isoformat())
    anchor_iso = anchor_ts.isoformat()

    init_sqlite_schema(resolved_db)

    if predictor is None:
        predictor = ChurnPredictor.from_registry(model_dir=resolved_model_dir, name=resolved_model_name)

    model_version = str(predictor.metadata.get("version", "1.0.0"))
    feature_df = load_point_in_time_feature_matrix(
        resolved_db,
        anchor_ts,
        observation_days=resolved_obs_days,
        status=status,
    )
    if limit is not None and limit > 0 and not feature_df.empty:
        feature_df = feature_df.head(limit).copy()

    if feature_df.empty:
        return BatchScoringResult(
            anchor_date=anchor_iso,
            model_name=resolved_model_name,
            model_version=model_version,
            accounts_scored=0,
            risk_tier_counts={"critical": 0, "high": 0, "medium": 0, "low": 0},
            total_arr_at_risk_usd=0.0,
            mean_churn_probability=0.0,
            predictions=pd.DataFrame(),
        )

    scored_df = predictor.predict_batch(feature_df)
    drivers_list = _compute_top_shap_drivers(predictor, feature_df, top_k=top_k_drivers)
    created_at = datetime.now(timezone.utc).isoformat()

    prediction_rows: list[tuple[Any, ...]] = []
    save_play_rows: list[tuple[Any, ...]] = []
    out_records: list[dict[str, Any]] = []

    arr_series = (
        feature_df["monetary_arr_usd"].astype(float)
        if "monetary_arr_usd" in feature_df.columns
        else feature_df.get("arr_usd", pd.Series(0.0, index=feature_df.index)).astype(float)
    )

    for idx in range(len(feature_df)):
        acct_id = str(feature_df.iloc[idx]["account_id"])
        prob = float(scored_df.iloc[idx]["churn_probability"])
        conf = float(scored_df.iloc[idx]["confidence_score"])
        tier = str(scored_df.iloc[idx]["risk_tier"])
        drivers = drivers_list[idx]
        drivers_json = json.dumps(drivers)
        pred_id = f"pred_{uuid.uuid4().hex[:16]}"
        arr_usd = float(arr_series.iloc[idx])

        prediction_rows.append(
            (
                pred_id,
                acct_id,
                anchor_iso,
                prob,
                conf,
                tier,
                model_version,
                drivers_json,
                created_at,
            )
        )

        top_driver = str(drivers[0]["feature"]) if drivers else "seat_utilization_pct"
        playbook_name, channel = select_playbook(top_driver, tier)
        esv = compute_expected_save_value(
            prob,
            arr_usd,
            save_lift=cfg.expected_save_lift,
            intervention_cost_usd=cfg.intervention_cost_usd,
        )
        if write_save_plays and tier in ("high", "critical"):
            play_id = f"play_{uuid.uuid4().hex[:16]}"
            save_play_rows.append(
                (
                    play_id,
                    acct_id,
                    pred_id,
                    playbook_name,
                    channel,
                    esv,
                    None,
                    "recommended",
                    created_at,
                    created_at,
                )
            )

        out_records.append(
            {
                "prediction_id": pred_id,
                "account_id": acct_id,
                "company_name": str(feature_df.iloc[idx].get("company_name", acct_id)),
                "anchor_date": anchor_iso,
                "churn_probability": prob,
                "confidence_score": conf,
                "risk_tier": tier,
                "predicted_churn": bool(scored_df.iloc[idx]["predicted_churn"]),
                "arr_usd": round(arr_usd, 2),
                "top_driver": top_driver,
                "top_shap_drivers": drivers,
                "playbook_name": playbook_name,
                "channel": channel,
                "expected_save_value": esv,
                "model_version": model_version,
                "created_at": created_at,
            }
        )

    risk_counts = {
        tier: int(sum(1 for r in out_records if r["risk_tier"] == tier))
        for tier in ("critical", "high", "medium", "low")
    }
    arr_at_risk = round(
        float(sum(r["arr_usd"] for r in out_records if r["risk_tier"] in ("high", "critical"))),
        2,
    )
    mean_prob = round(float(np.mean([r["churn_probability"] for r in out_records])), 4)

    conn = get_sqlite_connection(resolved_db, read_only=False)
    try:
        with conn:
            conn.executemany(
                """
                INSERT INTO churn_predictions (
                    prediction_id, account_id, anchor_date, churn_probability,
                    confidence_score, risk_tier, model_version, top_shap_drivers, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?);
                """,
                prediction_rows,
            )
            if save_play_rows:
                conn.executemany(
                    """
                    INSERT INTO save_plays (
                        play_id, account_id, prediction_id, playbook_name, channel,
                        expected_save_value, counterfactual_json, status, created_at, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
                    """,
                    save_play_rows,
                )
            if write_audit_log:
                conn.execute(
                    """
                    INSERT INTO audit_logs (
                        audit_id, actor, action, resource_type, resource_id, details_json, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?);
                    """,
                    (
                        f"audit_batch_{uuid.uuid4().hex[:12]}",
                        "batch_score_worker",
                        "batch_score",
                        "churn_predictions",
                        resolved_model_name,
                        json.dumps(
                            {
                                "anchor_date": anchor_iso,
                                "model_version": model_version,
                                "accounts_scored": len(prediction_rows),
                                "risk_tier_counts": risk_counts,
                                "total_arr_at_risk_usd": arr_at_risk,
                            }
                        ),
                        created_at,
                    ),
                )
    finally:
        conn.close()

    return BatchScoringResult(
        anchor_date=anchor_iso,
        model_name=resolved_model_name,
        model_version=model_version,
        accounts_scored=len(out_records),
        risk_tier_counts=risk_counts,
        total_arr_at_risk_usd=arr_at_risk,
        mean_churn_probability=mean_prob,
        predictions=pd.DataFrame(out_records),
    )


def build_parser() -> argparse.ArgumentParser:
    """Build CLI argument parser for the batch scoring worker."""
    parser = argparse.ArgumentParser(description="Batch churn scoring worker")
    parser.add_argument("--db-path", type=Path, default=None, help="Path to SQLite database")
    parser.add_argument("--model-dir", type=Path, default=None, help="Directory containing model artifacts")
    parser.add_argument("--model-name", type=str, default=None, help="Registered model artifact name")
    parser.add_argument("--anchor-date", type=str, default=None, help="ISO anchor timestamp for scoring")
    parser.add_argument("--limit", type=int, default=None, help="Optional cap on accounts scored")
    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for scheduled batch scoring."""
    args = build_parser().parse_args(argv)
    result = run_batch_scoring(
        db_path=args.db_path,
        model_dir=args.model_dir,
        model_name=args.model_name,
        anchor_date=args.anchor_date,
        limit=args.limit,
    )
    print(json.dumps(result.to_dict(), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
