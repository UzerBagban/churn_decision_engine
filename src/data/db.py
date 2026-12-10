"""Local SQLite helper and production Postgres/ClickHouse adapter stubs."""

from __future__ import annotations

import sqlite3
from pathlib import Path

SQLITE_DDL = """
CREATE TABLE IF NOT EXISTS accounts (
    account_id          TEXT PRIMARY KEY,
    company_name        TEXT NOT NULL,
    industry            TEXT NOT NULL,
    plan_tier           TEXT NOT NULL,
    arr_usd             REAL NOT NULL,
    seats_purchased     INTEGER NOT NULL,
    tenure_days         INTEGER NOT NULL,
    created_at          TEXT NOT NULL,
    status              TEXT NOT NULL DEFAULT 'active'
);

CREATE TABLE IF NOT EXISTS churn_predictions (
    prediction_id       TEXT PRIMARY KEY,
    account_id          TEXT NOT NULL,
    anchor_date         TEXT NOT NULL,
    churn_probability   REAL NOT NULL,
    confidence_score    REAL NOT NULL,
    risk_tier           TEXT NOT NULL,
    model_version       TEXT NOT NULL,
    top_shap_drivers    TEXT NOT NULL,
    created_at          TEXT NOT NULL,
    FOREIGN KEY (account_id) REFERENCES accounts(account_id)
);

CREATE TABLE IF NOT EXISTS save_plays (
    play_id             TEXT PRIMARY KEY,
    account_id          TEXT NOT NULL,
    prediction_id       TEXT NOT NULL,
    playbook_name       TEXT NOT NULL,
    channel             TEXT NOT NULL,
    expected_save_value REAL NOT NULL,
    counterfactual_json TEXT,
    status              TEXT NOT NULL DEFAULT 'recommended',
    created_at          TEXT NOT NULL,
    updated_at          TEXT NOT NULL,
    FOREIGN KEY (account_id) REFERENCES accounts(account_id),
    FOREIGN KEY (prediction_id) REFERENCES churn_predictions(prediction_id)
);

CREATE TABLE IF NOT EXISTS audit_logs (
    audit_id            TEXT PRIMARY KEY,
    actor               TEXT NOT NULL,
    action              TEXT NOT NULL,
    resource_type       TEXT NOT NULL,
    resource_id         TEXT NOT NULL,
    details_json        TEXT,
    created_at          TEXT NOT NULL
);
"""


def get_sqlite_connection(db_path: Path) -> sqlite3.Connection:
    """Open a SQLite connection with foreign keys enabled."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    return conn


def init_sqlite_schema(db_path: Path) -> None:
    """Create canonical OLTP tables in SQLite."""
    with get_sqlite_connection(db_path) as conn:
        conn.executescript(SQLITE_DDL)
