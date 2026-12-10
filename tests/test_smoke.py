"""Smoke tests for config, SQLite schema, synthetic generator, and save engine."""

from pathlib import Path
from src.config import get_config
from src.data.db import get_sqlite_connection, init_sqlite_schema
from src.data.generator import generate_synthetic_accounts
from src.strategy.save_engine import compute_expected_save_value, select_playbook


def test_config_defaults() -> None:
    cfg = get_config()
    assert cfg.app_name == "churn_decision_engine"
    assert cfg.db_dialect == "sqlite"


def test_sqlite_schema_creation(tmp_path: Path) -> None:
    db_file = tmp_path / "test_churn.db"
    init_sqlite_schema(db_file)
    with get_sqlite_connection(db_file) as conn:
        tables = {
            row["name"]
            for row in conn.execute("SELECT name FROM sqlite_master WHERE type='table';").fetchall()
        }
    assert {"accounts", "churn_predictions", "save_plays", "audit_logs"}.issubset(tables)


def test_synthetic_accounts_and_save_engine() -> None:
    df = generate_synthetic_accounts(n_accounts=10, seed=7)
    assert len(df) == 10
    esv = compute_expected_save_value(0.8, 10000.0, save_lift=0.35, intervention_cost_usd=250.0)
    assert esv == 2550.0
    playbook, channel = select_playbook("seat_utilization_pct", "critical")
    assert "Seat" in playbook and channel == "csm_call"
