"""Application configuration loaded from environment variables and .env."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()


@dataclass(frozen=True)
class AppConfig:
    """Centralized configuration for local-first dev and production."""

    app_name: str = field(default_factory=lambda: os.getenv("APP_NAME", "churn_decision_engine"))
    app_env: str = field(default_factory=lambda: os.getenv("APP_ENV", "development"))
    log_level: str = field(default_factory=lambda: os.getenv("LOG_LEVEL", "INFO"))

    db_dialect: str = field(default_factory=lambda: os.getenv("DB_DIALECT", "sqlite"))
    db_path: Path = field(default_factory=lambda: Path(os.getenv("DB_PATH", "./data/churn_engine.db")))
    postgres_url: str = field(
        default_factory=lambda: os.getenv(
            "POSTGRES_URL", "postgresql+asyncpg://postgres:postgres@localhost:5432/churn_engine"
        )
    )
    clickhouse_host: str = field(default_factory=lambda: os.getenv("CLICKHOUSE_HOST", "localhost"))
    clickhouse_port: int = field(default_factory=lambda: int(os.getenv("CLICKHOUSE_PORT", "8123")))
    clickhouse_database: str = field(default_factory=lambda: os.getenv("CLICKHOUSE_DATABASE", "churn_telemetry"))

    redis_url: str = field(default_factory=lambda: os.getenv("REDIS_URL", ""))

    model_dir: Path = field(default_factory=lambda: Path(os.getenv("MODEL_DIR", "./models")))
    primary_model_type: str = field(default_factory=lambda: os.getenv("PRIMARY_MODEL_TYPE", "xgboost"))
    churn_threshold: float = field(default_factory=lambda: float(os.getenv("CHURN_THRESHOLD", "0.50")))
    observation_window_days: int = field(default_factory=lambda: int(os.getenv("OBSERVATION_WINDOW_DAYS", "90")))
    buffer_window_days: int = field(default_factory=lambda: int(os.getenv("BUFFER_WINDOW_DAYS", "14")))
    prediction_horizon_days: int = field(default_factory=lambda: int(os.getenv("PREDICTION_HORIZON_DAYS", "60")))

    intervention_cost_usd: float = field(default_factory=lambda: float(os.getenv("INTERVENTION_COST_USD", "250.0")))
    expected_save_lift: float = field(default_factory=lambda: float(os.getenv("EXPECTED_SAVE_LIFT", "0.35")))

    api_host: str = field(default_factory=lambda: os.getenv("API_HOST", "0.0.0.0"))
    api_port: int = field(default_factory=lambda: int(os.getenv("API_PORT", "8000")))
    api_auth_key: str = field(default_factory=lambda: os.getenv("API_AUTH_KEY", ""))
    cors_origins: tuple[str, ...] = field(
        default_factory=lambda: tuple(
            origin.strip()
            for origin in os.getenv("CORS_ORIGINS", "http://localhost:3000,http://localhost:5173").split(",")
            if origin.strip()
        )
    )


def get_config() -> AppConfig:
    """Return an initialized AppConfig instance."""
    return AppConfig()
