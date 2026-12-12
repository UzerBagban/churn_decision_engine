"""FastAPI application factory with lifespan resource management."""

from __future__ import annotations

import math
from contextlib import asynccontextmanager
import logging
from pathlib import Path
from typing import Any, AsyncIterator

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
import pandas as pd

from src.api.cache import HybridCache
from src.api.routes import router
from src.config import AppConfig, get_config
from src.data.db import (
    init_sqlite_schema,
    load_accounts,
    load_support_tickets,
    load_usage_events,
)
from src.data.generator import generate_synthetic_dataset
from src.explainability.counterfactuals import (
    IMMUTABLE_FEATURES,
    MUTABLE_FEATURE_BOUNDS,
    CounterfactualGenerator,
)
from src.explainability.shap_explainer import ShapChurnExplainer
from src.features.rfm_velocity import CANONICAL_FEATURES, build_feature_matrix
from src.models.predictor import ChurnPredictor
from src.models.registry import list_model_artifacts, load_model_bundle
from src.strategy.save_engine import load_intervention_config

logger = logging.getLogger(__name__)


def _init_cache(config: AppConfig) -> HybridCache:
    """Initialize Redis-backed HybridCache or fall back to in-memory TTL cache."""
    if config.redis_url:
        try:
            import redis

            client = redis.Redis.from_url(config.redis_url, decode_responses=True)
            client.ping()
            return HybridCache(redis_client=client)
        except Exception as exc:
            logger.warning("Redis unavailable; falling back to in-memory cache: %s", exc)
    return HybridCache(redis_client=None)


def _select_model_artifact_name(model_dir: Path, primary_model_type: str) -> str | None:
    """Choose the best available persisted model artifact name in model_dir."""
    artifacts = list_model_artifacts(model_dir)
    if not artifacts:
        return None
    preferred = [
        "xgb_churn_v1",
        f"{primary_model_type}_churn",
        "xgboost_churn",
        "churn_model",
    ]
    for candidate in preferred:
        if candidate in artifacts:
            return candidate
    if primary_model_type == "xgboost":
        for name in artifacts:
            if "xgb" in name.lower():
                return name
    return artifacts[0]


def load_latest_features_from_db(
    db_path: Path | str,
    account_id: str | None = None,
    observation_days: int = 90,
) -> pd.DataFrame:
    """Build point-in-time feature vectors from SQLite accounts, usage events, and support tickets."""
    path = Path(db_path)
    if not path.exists():
        return pd.DataFrame()

    accounts_df = load_accounts(path)
    if accounts_df.empty:
        return pd.DataFrame()
    if account_id is not None:
        accounts_df = accounts_df[accounts_df["account_id"] == account_id].copy()
        if accounts_df.empty:
            return pd.DataFrame()

    events_df = load_usage_events(path, account_id=account_id)
    tickets_df = load_support_tickets(path, account_id=account_id)

    timestamps: list[pd.Timestamp] = []
    if not events_df.empty:
        timestamps.append(pd.to_datetime(events_df["event_time"], utc=True).max())
    if not tickets_df.empty:
        timestamps.append(pd.to_datetime(tickets_df["created_at"], utc=True).max())
    if not timestamps and "created_at" in accounts_df.columns:
        timestamps.append(pd.to_datetime(accounts_df["created_at"], utc=True).max())

    anchor = max(timestamps) if timestamps else pd.Timestamp.now(tz="UTC")
    feat_df = build_feature_matrix(
        accounts_df=accounts_df,
        events_df=events_df,
        tickets_df=tickets_df,
        anchor_date=anchor,
        observation_days=observation_days,
    )

    if not events_df.empty:
        ev = events_df.copy()
        ev["_event_dt"] = pd.to_datetime(ev["event_time"], utc=True)
        ev = ev[ev["_event_dt"] <= anchor]
        if not ev.empty:
            onb = (
                ev.sort_values("_event_dt")
                .groupby("account_id")["onboarding_completion_pct"]
                .last()
            )
            feat_df["onboarding_completion_pct"] = (
                feat_df["account_id"].map(onb).fillna(0.5).astype(float)
            )

            ev30 = ev[ev["_event_dt"] > anchor - pd.Timedelta(days=30)]
            if not ev30.empty and "active_seats" in ev30.columns and "seats_purchased" in feat_df.columns:
                avg_seats = ev30.groupby("account_id")["active_seats"].mean()
                mapped_seats = feat_df["account_id"].map(avg_seats).fillna(0.0).astype(float)
                purchased = feat_df["seats_purchased"].astype(float).clip(lower=1.0)
                feat_df["seat_utilization_pct"] = (mapped_seats / purchased).clip(0.0, 1.5)

    return feat_df


def build_reference_training_slice(
    db_path: Path | str,
    feature_names: list[str],
    observation_days: int = 90,
) -> pd.DataFrame:
    """Build a reference feature DataFrame for CounterfactualGenerator initialization."""
    db_feats = load_latest_features_from_db(db_path, observation_days=observation_days)
    if len(db_feats) >= 10 and all(col in db_feats.columns for col in feature_names):
        return db_feats[feature_names].copy()

    synth = generate_synthetic_dataset(n_accounts=30, n_days=95, seed=42)
    anchor = pd.to_datetime(synth.usage_events["event_time"], utc=True).max()
    synth_feats = build_feature_matrix(
        accounts_df=synth.accounts,
        events_df=synth.usage_events,
        tickets_df=synth.support_tickets,
        anchor_date=anchor,
        observation_days=observation_days,
    )
    for col in feature_names:
        if col not in synth_feats.columns:
            synth_feats[col] = 0.0
    return synth_feats[feature_names].copy()


def _load_serving_artifacts(app: FastAPI, cfg: AppConfig) -> None:
    """Load trained model bundle, TreeSHAP explainer, and counterfactual config into app.state."""
    intervention_cfg = load_intervention_config()
    app.state.intervention_config = intervention_cfg

    model_name = _select_model_artifact_name(cfg.model_dir, cfg.primary_model_type)
    app.state.model = None
    app.state.model_name = model_name
    app.state.model_metadata = {}
    app.state.model_version = "heuristic_fallback"
    app.state.model_mode = "heuristic_fallback"
    app.state.predictor = None
    app.state.explainer = None
    app.state.cf_generator = None

    if model_name is None:
        return

    try:
        model, metadata = load_model_bundle(cfg.model_dir, model_name)
    except Exception as exc:
        logger.warning("Failed to load model artifact %s: %s", model_name, exc)
        return

    feature_names = [str(f) for f in metadata.get("feature_names", [])] or list(CANONICAL_FEATURES)
    threshold = float(metadata.get("threshold", cfg.churn_threshold))
    version = str(metadata.get("version", "1.0.0"))

    app.state.model = model
    app.state.model_metadata = metadata
    app.state.model_version = f"{model_name}:{version}"
    app.state.model_mode = "trained"
    app.state.predictor = ChurnPredictor(
        model=model,
        feature_names=feature_names,
        threshold=threshold,
        metadata=metadata,
    )

    try:
        app.state.explainer = ShapChurnExplainer(model, feature_names=feature_names)
    except Exception as exc:
        logger.warning("Failed to initialize TreeSHAP explainer: %s", exc)
        app.state.explainer = None


def get_or_create_counterfactual_generator(app: FastAPI) -> CounterfactualGenerator | None:
    """Lazily initialize and cache CounterfactualGenerator when a trained model is loaded."""
    if app.state.model is None or app.state.predictor is None:
        return None
    if app.state.cf_generator is not None:
        return app.state.cf_generator

    cfg: AppConfig = app.state.config
    intervention_cfg: dict[str, Any] = getattr(app.state, "intervention_config", {})
    immutable = tuple(intervention_cfg.get("immutable_features", IMMUTABLE_FEATURES))
    mutable_bounds = dict(MUTABLE_FEATURE_BOUNDS)
    for feat, bounds in dict(intervention_cfg.get("mutable_bounds", {})).items():
        if isinstance(bounds, (list, tuple)) and len(bounds) == 2:
            mutable_bounds[str(feat)] = (float(bounds[0]), float(bounds[1]))

    feature_names = app.state.predictor.feature_names or list(CANONICAL_FEATURES)
    ref_df = build_reference_training_slice(
        db_path=app.state.db_path,
        feature_names=feature_names,
        observation_days=cfg.observation_window_days,
    )
    generator = CounterfactualGenerator(
        model=app.state.model,
        training_data=ref_df,
        immutable_features=immutable,
        mutable_bounds=mutable_bounds,
        threshold=app.state.predictor.threshold,
    )
    app.state.cf_generator = generator
    return generator


def create_app(config: AppConfig | None = None) -> FastAPI:
    """Create and configure the FastAPI application."""
    cfg = config or get_config()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        if cfg.db_dialect == "sqlite":
            init_sqlite_schema(cfg.db_path)
        app.state.config = cfg
        app.state.db_path = Path(cfg.db_path)
        app.state.cache = _init_cache(cfg)
        _load_serving_artifacts(app, cfg)
        yield

    app = FastAPI(title=cfg.app_name, lifespan=lifespan)

    @app.exception_handler(RequestValidationError)
    async def validation_exception_handler(_request: Request, exc: RequestValidationError) -> JSONResponse:
        def _sanitize(obj: Any) -> Any:
            if isinstance(obj, float) and not math.isfinite(obj):
                return str(obj)
            if isinstance(obj, dict):
                return {k: _sanitize(v) for k, v in obj.items()}
            if isinstance(obj, list):
                return [_sanitize(v) for v in obj]
            return obj

        return JSONResponse(status_code=422, content={"detail": _sanitize(exc.errors())})

    allow_creds = "*" not in cfg.cors_origins
    app.add_middleware(
        CORSMiddleware,
        allow_origins=list(cfg.cors_origins),
        allow_credentials=allow_creds,
        allow_methods=["GET", "POST"],
        allow_headers=["Content-Type", "Authorization", "X-API-Key"],
    )
    app.include_router(router)
    return app
