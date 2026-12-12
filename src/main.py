"""CLI entrypoint for seeding, training, scoring, and evaluation."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any, Literal
import uuid

import pandas as pd

from src.api.app import _select_model_artifact_name, load_latest_features_from_db
from src.api.routes import _heuristic_score_and_drivers, _payload_to_feature_dict
from src.config import AppConfig, get_config
from src.data.db import (
    get_sqlite_connection,
    get_table_counts,
    init_sqlite_schema,
    load_accounts,
    load_churn_labels,
    load_support_tickets,
    load_usage_events,
)
from src.data.generator import seed_sqlite_database
from src.data.scraper import ingest_ravenstack_to_sqlite
from src.explainability.shap_explainer import ShapChurnExplainer
from src.features.rfm_velocity import CANONICAL_FEATURES, build_feature_matrix
from src.features.temporal_split import temporal_train_cal_test_split
from src.models.calibration import compute_calibration_metrics
from src.models.predictor import ChurnPredictor
from src.models.registry import ModelMetadata, load_model_bundle, save_model_artifact
from src.models.trainer import evaluate_binary_classifier, train_churn_model
from src.strategy.save_engine import persist_save_plays, prioritize_save_plays


def build_temporal_training_panel(
    db_path: Path | str,
    observation_days: int = 90,
) -> pd.DataFrame:
    """Build point-in-time feature panel joined with churn_labels across anchor dates."""
    accounts_df = load_accounts(db_path)
    events_df = load_usage_events(db_path)
    tickets_df = load_support_tickets(db_path)
    labels_df = load_churn_labels(db_path)

    if accounts_df.empty or labels_df.empty:
        raise ValueError("Database must contain accounts and churn_labels to build training panel.")

    ev_times = (
        pd.to_datetime(events_df["event_time"], utc=True)
        if not events_df.empty
        else pd.Series(dtype="datetime64[ns, UTC]")
    )
    tk_times = (
        pd.to_datetime(tickets_df["created_at"], utc=True)
        if not tickets_df.empty
        else pd.Series(dtype="datetime64[ns, UTC]")
    )

    frames: list[pd.DataFrame] = []
    for anchor_str, grp in labels_df.groupby("anchor_date"):
        anchor = pd.Timestamp(anchor_str)
        if anchor.tzinfo is None:
            anchor = anchor.tz_localize("UTC")
        else:
            anchor = anchor.tz_convert("UTC")

        ev_sub = events_df.loc[ev_times <= anchor].copy() if not events_df.empty else events_df
        tk_sub = tickets_df.loc[tk_times <= anchor].copy() if not tickets_df.empty else tickets_df

        feat_df = build_feature_matrix(
            accounts_df=accounts_df,
            events_df=ev_sub,
            tickets_df=tk_sub,
            anchor_date=anchor,
            observation_days=observation_days,
        )

        if not ev_sub.empty:
            ev_sub["_event_dt"] = pd.to_datetime(ev_sub["event_time"], utc=True)
            onb = (
                ev_sub.sort_values("_event_dt")
                .groupby("account_id")["onboarding_completion_pct"]
                .last()
            )
            feat_df["onboarding_completion_pct"] = (
                feat_df["account_id"].map(onb).fillna(0.5).astype(float)
            )
            ev30 = ev_sub[ev_sub["_event_dt"] > anchor - pd.Timedelta(days=30)]
            if not ev30.empty and "active_seats" in ev30.columns and "seats_purchased" in feat_df.columns:
                avg_seats = ev30.groupby("account_id")["active_seats"].mean()
                mapped_seats = feat_df["account_id"].map(avg_seats).fillna(0.0).astype(float)
                purchased = feat_df["seats_purchased"].astype(float).clip(lower=1.0)
                feat_df["seat_utilization_pct"] = (mapped_seats / purchased).clip(0.0, 1.5)

        merged = grp[["account_id", "churned"]].merge(feat_df, on="account_id", how="inner")
        frames.append(merged)

    if not frames:
        raise ValueError("No feature rows produced across churn_labels anchor dates.")
    return pd.concat(frames, ignore_index=True)


def run_seed(
    db_path: Path,
    n_accounts: int = 300,
    n_days: int = 120,
    seed: int = 42,
    source: Literal["scrapling", "synthetic"] = "synthetic",
    fetcher: Any = None,
) -> dict[str, int]:
    """Initialize SQLite schema and seed data via Scrapling (RavenStack) or synthetic generator."""
    if source == "scrapling":
        return ingest_ravenstack_to_sqlite(db_path=db_path, fetcher=fetcher)
    return seed_sqlite_database(db_path=db_path, n_accounts=n_accounts, n_days=n_days, seed=seed)


def run_train(
    config: AppConfig,
    db_path: Path,
    model_dir: Path,
    model_name: str = "xgb_churn_v1",
    model_type: Literal["xgboost", "logistic_regression"] = "xgboost",
    n_accounts: int = 300,
    n_days: int = 120,
    seed: int = 42,
    n_hpo_trials: int = 0,
    source: Literal["scrapling", "synthetic"] = "synthetic",
    fetcher: Any = None,
) -> dict[str, Any]:
    """Seed/load DB, build temporal feature matrix, train calibrated model, and save bundle."""
    init_sqlite_schema(db_path)
    accounts = load_accounts(db_path)
    labels = load_churn_labels(db_path)
    if accounts.empty or labels.empty:
        run_seed(
            db_path=db_path,
            n_accounts=n_accounts,
            n_days=n_days,
            seed=seed,
            source=source,
            fetcher=fetcher,
        )

    panel_df = build_temporal_training_panel(
        db_path=db_path,
        observation_days=config.observation_window_days,
    )
    feature_cols = list(CANONICAL_FEATURES)

    result = train_churn_model(
        df=panel_df,
        feature_cols=feature_cols,
        target_col="churned",
        date_col="anchor_date",
        model_type=model_type,
        calibration_method="sigmoid",
        threshold_objective="f1",
        save_lift=config.expected_save_lift,
        intervention_cost_usd=config.intervention_cost_usd,
        n_hpo_trials=n_hpo_trials,
        random_state=seed,
    )

    _, _, test_df = temporal_train_cal_test_split(panel_df, date_col="anchor_date")
    test_probs = result.model.predict_proba(test_df[feature_cols])[:, 1]
    cal_metrics = compute_calibration_metrics(test_df["churned"].to_numpy(dtype=int), test_probs)

    metadata = ModelMetadata(
        model_name=model_name,
        model_type=result.model_type,
        roc_auc=result.metrics["roc_auc"],
        pr_auc=result.metrics["pr_auc"],
        f1=result.metrics["f1"],
        brier_score=result.metrics["brier_score"],
        feature_names=result.feature_names,
        threshold=result.threshold,
        extra={
            "best_params": result.best_params,
            "calibration": cal_metrics,
            "n_training_panel_rows": int(len(panel_df)),
            "precision": result.metrics["precision"],
            "recall": result.metrics["recall"],
        },
    )
    artifact_path = save_model_artifact(
        model=result.model,
        model_dir=model_dir,
        name=model_name,
        metadata=metadata,
    )
    return {
        "artifact_path": str(artifact_path),
        "metadata_path": str(model_dir / f"{model_name}.meta.json"),
        "model_name": model_name,
        "model_type": result.model_type,
        "metrics": result.metrics,
        "calibration": cal_metrics,
        "n_panel_rows": int(len(panel_df)),
    }


def run_score(
    config: AppConfig,
    db_path: Path,
    model_dir: Path,
    model_name: str | None = None,
) -> dict[str, Any]:
    """Score DB accounts and persist predictions + prioritized save plays."""
    feat_df = load_latest_features_from_db(
        db_path=db_path,
        observation_days=config.observation_window_days,
    )
    if feat_df.empty:
        raise ValueError(f"No accounts found in SQLite database at {db_path}. Run --seed first.")

    resolved_name = model_name or _select_model_artifact_name(model_dir, config.primary_model_type)
    predictor: ChurnPredictor | None = None
    explainer: ShapChurnExplainer | None = None
    model_version = "heuristic_fallback"

    if resolved_name is not None and (model_dir / f"{resolved_name}.joblib").exists():
        model, metadata = load_model_bundle(model_dir, resolved_name)
        feature_names = [str(f) for f in metadata.get("feature_names", [])] or list(CANONICAL_FEATURES)
        predictor = ChurnPredictor(
            model=model,
            feature_names=feature_names,
            threshold=float(metadata.get("threshold", config.churn_threshold)),
            metadata=metadata,
        )
        model_version = f"{resolved_name}:{metadata.get('version', '1.0.0')}"
        try:
            explainer = ShapChurnExplainer(model, feature_names=feature_names)
        except Exception:
            explainer = None

    now_iso = datetime.now(timezone.utc).isoformat()
    anchor_iso = str(feat_df["anchor_date"].iloc[0]) if "anchor_date" in feat_df.columns else now_iso

    prediction_ids: dict[str, str] = {}
    strategy_inputs: list[dict[str, Any]] = []
    prediction_rows: list[tuple[Any, ...]] = []
    tier_counts: dict[str, int] = {"low": 0, "medium": 0, "high": 0, "critical": 0}

    for _, row in feat_df.iterrows():
        row_dict = row.to_dict()
        account_id = str(row_dict["account_id"])
        features = _payload_to_feature_dict(row_dict)
        if predictor is not None:
            pred = predictor.predict_one(features)
            prob = float(pred["churn_probability"])
            conf = float(pred["confidence_score"])
            tier = str(pred["risk_tier"])
            if explainer is not None:
                drivers = explainer.explain_instance(features, top_k=5)
            else:
                _, _, _, drivers = _heuristic_score_and_drivers(features)
        else:
            prob, conf, tier, drivers = _heuristic_score_and_drivers(features)

        tier_counts[tier] = tier_counts.get(tier, 0) + 1
        pred_id = f"pred_{uuid.uuid4().hex[:12]}"
        prediction_ids[account_id] = pred_id
        prediction_rows.append(
            (
                pred_id,
                account_id,
                anchor_iso,
                prob,
                conf,
                tier,
                model_version,
                json.dumps(drivers),
                now_iso,
            )
        )
        strategy_inputs.append(
            {
                "account_id": account_id,
                "arr_usd": float(row_dict.get("arr_usd", features["monetary_arr_usd"])),
                "churn_probability": prob,
                "risk_tier": tier,
                "top_shap_drivers": drivers,
                **features,
            }
        )

    conn = get_sqlite_connection(db_path, read_only=False)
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
            conn.execute(
                """
                INSERT INTO audit_logs (
                    audit_id, actor, action, resource_type, resource_id, details_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?);
                """,
                (
                    f"aud_{uuid.uuid4().hex[:12]}",
                    "cli_batch_scorer",
                    "batch_score",
                    "churn_predictions",
                    model_version,
                    json.dumps({"scored_accounts": len(prediction_rows), "tier_counts": tier_counts}),
                    now_iso,
                ),
            )
    finally:
        conn.close()

    recs = prioritize_save_plays(
        strategy_inputs,
        save_lift=config.expected_save_lift,
        intervention_cost_usd=config.intervention_cost_usd,
        min_expected_save_value=0.0,
    )
    play_ids = persist_save_plays(
        db_path=db_path,
        recommendations=recs,
        prediction_ids=prediction_ids,
        anchor_date=anchor_iso,
        model_version=model_version,
    )

    return {
        "scored_accounts": len(prediction_rows),
        "model_version": model_version,
        "tier_counts": tier_counts,
        "save_plays_persisted": len(play_ids),
        "total_expected_save_value_usd": round(sum(r.expected_save_value for r in recs), 2),
    }


def run_evaluate(
    config: AppConfig,
    db_path: Path,
    model_dir: Path,
    model_name: str | None = None,
    report_path: Path | None = None,
    n_hpo_trials: int = 0,
    seed: int = 42,
) -> dict[str, Any]:
    """Evaluate persisted model artifact on temporal holdout and optionally write report JSON."""
    resolved_name = model_name or _select_model_artifact_name(model_dir, config.primary_model_type)
    if resolved_name is None or not (model_dir / f"{resolved_name}.joblib").exists():
        raise FileNotFoundError(f"No trained model artifact found in {model_dir}. Run --train first.")

    model, metadata = load_model_bundle(model_dir, resolved_name)
    feature_names = [str(f) for f in metadata.get("feature_names", [])] or list(CANONICAL_FEATURES)
    threshold = float(metadata.get("threshold", config.churn_threshold))

    report: dict[str, Any] = {
        "model_name": resolved_name,
        "model_type": metadata.get("model_type"),
        "version": metadata.get("version", "1.0.0"),
        "selected_model": resolved_name,
        "roc_auc": metadata.get("roc_auc"),
        "pr_auc": metadata.get("pr_auc"),
        "f1": metadata.get("f1"),
        "brier_score": metadata.get("brier_score"),
        "threshold": threshold,
        "feature_names": feature_names,
        "created_at": metadata.get("created_at"),
        "stored_metadata_metrics": {
            "roc_auc": metadata.get("roc_auc"),
            "pr_auc": metadata.get("pr_auc"),
            "f1": metadata.get("f1"),
            "brier_score": metadata.get("brier_score"),
            "threshold": threshold,
        },
    }

    if db_path.exists():
        table_counts = get_table_counts(db_path)
        report["dataset_counts"] = table_counts
        report["data_source"] = "scrapling_ravenstack" if table_counts.get("subscriptions", 0) > 0 else "synthetic"
        labels = load_churn_labels(db_path)
        if not labels.empty:
            panel_df = build_temporal_training_panel(
                db_path=db_path,
                observation_days=config.observation_window_days,
            )
            _, _, test_df = temporal_train_cal_test_split(panel_df, date_col="anchor_date")
            y_test = test_df["churned"].to_numpy(dtype=int)
            probs = model.predict_proba(test_df[feature_names])[:, 1]
            eval_metrics = evaluate_binary_classifier(y_test, probs, threshold=threshold)
            cal_metrics = compute_calibration_metrics(y_test, probs)
            report["holdout_evaluation"] = {
                **eval_metrics,
                **cal_metrics,
                "n_panel_rows": int(len(panel_df)),
                "n_test_rows": int(len(test_df)),
            }

            # Evaluate persisted or baseline companion model for side-by-side comparison.
            comparison: dict[str, Any] = {
                str(metadata.get("model_type") or resolved_name): {
                    "model_name": resolved_name,
                    **eval_metrics,
                    **cal_metrics,
                    "best_params": metadata.get("extra", {}).get("best_params", {}),
                }
            }
            companion_type: Literal["xgboost", "logistic_regression"] = (
                "logistic_regression" if metadata.get("model_type") == "xgboost" else "xgboost"
            )
            companion_name = "logreg_baseline_v1" if companion_type == "logistic_regression" else "xgb_churn_v1"
            if (model_dir / f"{companion_name}.joblib").exists():
                comp_model, comp_meta = load_model_bundle(model_dir, companion_name)
                comp_feats = [str(f) for f in comp_meta.get("feature_names", [])] or list(CANONICAL_FEATURES)
                comp_thresh = float(comp_meta.get("threshold", config.churn_threshold))
                comp_probs = comp_model.predict_proba(test_df[comp_feats])[:, 1]
                comp_eval = evaluate_binary_classifier(y_test, comp_probs, threshold=comp_thresh)
                comp_cal = compute_calibration_metrics(y_test, comp_probs)
                comparison[companion_type] = {
                    "model_name": companion_name,
                    **comp_eval,
                    **comp_cal,
                    "best_params": comp_meta.get("extra", {}).get("best_params", {}),
                }
            else:
                comp_res = train_churn_model(
                    df=panel_df,
                    feature_cols=list(CANONICAL_FEATURES),
                    target_col="churned",
                    date_col="anchor_date",
                    model_type=companion_type,
                    calibration_method="sigmoid",
                    threshold_objective="f1",
                    save_lift=config.expected_save_lift,
                    intervention_cost_usd=config.intervention_cost_usd,
                    n_hpo_trials=n_hpo_trials,
                    random_state=seed,
                )
                comp_probs = comp_res.model.predict_proba(test_df[list(CANONICAL_FEATURES)])[:, 1]
                comp_cal = compute_calibration_metrics(y_test, comp_probs)
                comparison[companion_type] = {
                    "model_name": companion_name,
                    **comp_res.metrics,
                    **comp_cal,
                    "best_params": comp_res.best_params,
                }
            report["model_comparison"] = comparison

    if report_path is not None:
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        report["report_path"] = str(report_path)

    return report


def build_parser() -> argparse.ArgumentParser:
    """Build CLI argument parser."""
    parser = argparse.ArgumentParser(description="Churn Decision Engine CLI")
    parser.add_argument("--seed", action="store_true", help="Initialize DB schema and seed data")
    parser.add_argument(
        "--source",
        choices=["scrapling", "synthetic"],
        default="synthetic",
        help="Data source for --seed / auto-seed ('scrapling' for RavenStack, 'synthetic' for generated)",
    )
    parser.add_argument("--train", action="store_true", help="Run model training pipeline")
    parser.add_argument("--score", action="store_true", help="Run batch churn scoring")
    parser.add_argument("--evaluate", action="store_true", help="Evaluate saved model artifacts")
    parser.add_argument("--db-path", type=Path, default=None, help="Override SQLite DB path")
    parser.add_argument("--model-dir", type=Path, default=None, help="Override model artifacts directory")
    parser.add_argument("--model-name", type=str, default="xgb_churn_v1", help="Model artifact name")
    parser.add_argument(
        "--model-type",
        choices=["xgboost", "logistic_regression"],
        default=None,
        help="Model architecture to train",
    )
    parser.add_argument("--n-accounts", type=int, default=300, help="Number of synthetic accounts to seed")
    parser.add_argument("--n-days", type=int, default=120, help="Number of history days to simulate")
    parser.add_argument("--random-seed", type=int, default=42, help="Deterministic RNG seed")
    parser.add_argument("--n-hpo-trials", type=int, default=0, help="Optuna HPO trial count")
    parser.add_argument(
        "--report-path",
        type=Path,
        default=None,
        help="Optional output path for JSON evaluation report",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """Execute requested CLI actions."""
    args = build_parser().parse_args(argv)
    config = get_config()
    db_path = args.db_path or config.db_path
    model_dir = args.model_dir or config.model_dir
    resolved_model_type: Literal["xgboost", "logistic_regression"] = (
        args.model_type
        if args.model_type is not None
        else ("logistic_regression" if config.primary_model_type == "logistic_regression" else "xgboost")
    )

    results: dict[str, Any] = {}

    if args.seed:
        counts = run_seed(
            db_path=db_path,
            n_accounts=args.n_accounts,
            n_days=args.n_days,
            seed=args.random_seed,
            source=args.source,
        )
        results["seed"] = {"db_path": str(db_path), "source": args.source, "counts": counts}

    if args.train:
        results["train"] = run_train(
            config=config,
            db_path=db_path,
            model_dir=model_dir,
            model_name=args.model_name,
            model_type=resolved_model_type,
            n_accounts=args.n_accounts,
            n_days=args.n_days,
            seed=args.random_seed,
            n_hpo_trials=args.n_hpo_trials,
            source=args.source,
        )

    if args.score:
        results["score"] = run_score(
            config=config,
            db_path=db_path,
            model_dir=model_dir,
            model_name=args.model_name if (model_dir / f"{args.model_name}.joblib").exists() else None,
        )

    if args.evaluate:
        resolved_report_path = args.report_path
        if resolved_report_path is None and Path(model_dir).resolve() == Path(config.model_dir).resolve():
            resolved_report_path = Path("docs/models/model_evaluation_report.json")
        results["evaluate"] = run_evaluate(
            config=config,
            db_path=db_path,
            model_dir=model_dir,
            model_name=args.model_name if (model_dir / f"{args.model_name}.joblib").exists() else None,
            report_path=resolved_report_path,
            n_hpo_trials=args.n_hpo_trials,
            seed=args.random_seed,
        )

    if not results:
        build_parser().print_help()
        return 0

    if len(results) == 1:
        action, payload = next(iter(results.items()))
        print(json.dumps({"action": action, **payload}, indent=2))
    else:
        print(json.dumps({"actions": list(results.keys()), **results}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
