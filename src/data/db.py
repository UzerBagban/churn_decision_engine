"""Local SQLite helper and production Postgres/ClickHouse adapter utilities."""

from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Any, Mapping, Sequence
import pandas as pd

CANONICAL_TABLES: tuple[str, ...] = (
    "accounts",
    "subscriptions",
    "usage_events",
    "support_tickets",
    "churn_events",
    "churn_labels",
    "churn_predictions",
    "save_plays",
    "outreach_logs",
    "audit_logs",
)

SQLITE_DDL = """
CREATE TABLE IF NOT EXISTS accounts (
    account_id          TEXT PRIMARY KEY,
    company_name        TEXT NOT NULL,
    industry            TEXT NOT NULL,
    country             TEXT NOT NULL DEFAULT 'US',
    signup_date         TEXT NOT NULL DEFAULT '',
    referral_source     TEXT NOT NULL DEFAULT 'organic',
    plan_tier           TEXT NOT NULL,
    mrr_usd             REAL NOT NULL DEFAULT 0.0,
    arr_usd             REAL NOT NULL,
    seats_purchased     INTEGER NOT NULL,
    is_trial            INTEGER NOT NULL DEFAULT 0,
    billing_frequency   TEXT NOT NULL DEFAULT 'annual',
    auto_renew_flag     INTEGER NOT NULL DEFAULT 1,
    churn_flag          INTEGER NOT NULL DEFAULT 0,
    tenure_days         INTEGER NOT NULL,
    created_at          TEXT NOT NULL,
    status              TEXT NOT NULL DEFAULT 'active'
);

CREATE TABLE IF NOT EXISTS subscriptions (
    subscription_id     TEXT PRIMARY KEY,
    account_id          TEXT NOT NULL,
    start_date          TEXT NOT NULL,
    end_date            TEXT,
    plan_tier           TEXT NOT NULL,
    seats               INTEGER NOT NULL,
    mrr_amount          REAL NOT NULL,
    arr_amount          REAL NOT NULL,
    is_trial            INTEGER NOT NULL DEFAULT 0,
    upgrade_flag        INTEGER NOT NULL DEFAULT 0,
    downgrade_flag      INTEGER NOT NULL DEFAULT 0,
    churn_flag          INTEGER NOT NULL DEFAULT 0,
    billing_frequency   TEXT NOT NULL DEFAULT 'monthly',
    auto_renew_flag     INTEGER NOT NULL DEFAULT 1,
    FOREIGN KEY (account_id) REFERENCES accounts(account_id)
);

CREATE INDEX IF NOT EXISTS idx_subscriptions_account_start
    ON subscriptions(account_id, start_date);

CREATE TABLE IF NOT EXISTS usage_events (
    event_id                    TEXT PRIMARY KEY,
    account_id                  TEXT NOT NULL,
    subscription_id             TEXT,
    feature_name                TEXT NOT NULL,
    event_time                  TEXT NOT NULL,
    event_date                  TEXT NOT NULL,
    session_id                  TEXT NOT NULL,
    usage_count                 INTEGER NOT NULL DEFAULT 1,
    usage_duration_secs         INTEGER NOT NULL DEFAULT 0,
    error_count                 INTEGER NOT NULL DEFAULT 0,
    is_beta_feature             INTEGER NOT NULL DEFAULT 0,
    active_seats                INTEGER NOT NULL DEFAULT 1,
    api_calls                   INTEGER NOT NULL DEFAULT 1,
    login_count                 INTEGER NOT NULL DEFAULT 1,
    onboarding_completion_pct   REAL NOT NULL DEFAULT 0.0,
    FOREIGN KEY (account_id) REFERENCES accounts(account_id),
    FOREIGN KEY (subscription_id) REFERENCES subscriptions(subscription_id)
);

CREATE INDEX IF NOT EXISTS idx_usage_events_account_time
    ON usage_events(account_id, event_time);

CREATE TABLE IF NOT EXISTS support_tickets (
    ticket_id                   TEXT PRIMARY KEY,
    account_id                  TEXT NOT NULL,
    created_at                  TEXT NOT NULL,
    resolved_at                 TEXT,
    priority                    TEXT NOT NULL DEFAULT 'medium',
    severity                    TEXT NOT NULL,
    sla_hours                   REAL NOT NULL,
    first_response_time_minutes REAL NOT NULL DEFAULT 0.0,
    satisfaction_score          REAL,
    escalation_flag             INTEGER NOT NULL DEFAULT 0,
    escalated                   INTEGER NOT NULL DEFAULT 0,
    status                      TEXT NOT NULL DEFAULT 'resolved',
    FOREIGN KEY (account_id) REFERENCES accounts(account_id)
);

CREATE INDEX IF NOT EXISTS idx_support_tickets_account_time
    ON support_tickets(account_id, created_at);

CREATE TABLE IF NOT EXISTS churn_events (
    churn_event_id          TEXT PRIMARY KEY,
    account_id              TEXT NOT NULL,
    churn_date              TEXT NOT NULL,
    reason_code             TEXT NOT NULL,
    refund_amount_usd       REAL NOT NULL DEFAULT 0.0,
    preceding_upgrade_flag  INTEGER NOT NULL DEFAULT 0,
    preceding_downgrade_flag INTEGER NOT NULL DEFAULT 0,
    is_reactivation         INTEGER NOT NULL DEFAULT 0,
    feedback_text           TEXT,
    FOREIGN KEY (account_id) REFERENCES accounts(account_id)
);

CREATE INDEX IF NOT EXISTS idx_churn_events_account_date
    ON churn_events(account_id, churn_date);

CREATE TABLE IF NOT EXISTS churn_labels (
    label_id            TEXT PRIMARY KEY,
    account_id          TEXT NOT NULL,
    anchor_date         TEXT NOT NULL,
    horizon_start       TEXT NOT NULL,
    horizon_end         TEXT NOT NULL,
    churned             INTEGER NOT NULL,
    cancellation_date   TEXT,
    churn_reason        TEXT,
    FOREIGN KEY (account_id) REFERENCES accounts(account_id),
    UNIQUE (account_id, anchor_date)
);

CREATE INDEX IF NOT EXISTS idx_churn_labels_anchor
    ON churn_labels(anchor_date, account_id);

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

CREATE INDEX IF NOT EXISTS idx_churn_predictions_account_date
    ON churn_predictions(account_id, anchor_date);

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

CREATE TABLE IF NOT EXISTS outreach_logs (
    outreach_id         TEXT PRIMARY KEY,
    play_id             TEXT,
    account_id          TEXT NOT NULL,
    channel             TEXT NOT NULL,
    playbook_name       TEXT NOT NULL,
    status              TEXT NOT NULL DEFAULT 'queued',
    dispatched_at       TEXT NOT NULL,
    response_at         TEXT,
    metadata_json       TEXT,
    FOREIGN KEY (account_id) REFERENCES accounts(account_id),
    FOREIGN KEY (play_id) REFERENCES save_plays(play_id)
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

CREATE VIEW IF NOT EXISTS predictions AS SELECT * FROM churn_predictions;
CREATE VIEW IF NOT EXISTS save_strategies AS SELECT * FROM save_plays;
CREATE VIEW IF NOT EXISTS account_outcomes AS SELECT * FROM churn_labels;
"""


def get_sqlite_connection(db_path: Path | str, read_only: bool = False) -> sqlite3.Connection:
    """Open a SQLite connection with foreign keys enabled (optionally read-only)."""
    path = Path(db_path)
    if read_only:
        if not path.exists():
            raise FileNotFoundError(f"SQLite database does not exist for read-only open: {path}")
        uri = f"{path.resolve().as_uri()}?mode=ro"
        conn = sqlite3.connect(uri, uri=True)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA query_only = ON;")
        conn.execute("PRAGMA foreign_keys = ON;")
        return conn

    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(path))
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    return conn


_ADDITIVE_SQLITE_MIGRATIONS: dict[str, tuple[tuple[str, str], ...]] = {
    "accounts": (
        ("country", "TEXT NOT NULL DEFAULT 'US'"),
        ("signup_date", "TEXT NOT NULL DEFAULT ''"),
        ("referral_source", "TEXT NOT NULL DEFAULT 'organic'"),
        ("mrr_usd", "REAL NOT NULL DEFAULT 0.0"),
        ("is_trial", "INTEGER NOT NULL DEFAULT 0"),
        ("billing_frequency", "TEXT NOT NULL DEFAULT 'annual'"),
        ("auto_renew_flag", "INTEGER NOT NULL DEFAULT 1"),
        ("churn_flag", "INTEGER NOT NULL DEFAULT 0"),
    ),
    "usage_events": (
        ("subscription_id", "TEXT"),
        ("event_date", "TEXT NOT NULL DEFAULT ''"),
        ("usage_count", "INTEGER NOT NULL DEFAULT 1"),
        ("usage_duration_secs", "INTEGER NOT NULL DEFAULT 0"),
        ("error_count", "INTEGER NOT NULL DEFAULT 0"),
        ("is_beta_feature", "INTEGER NOT NULL DEFAULT 0"),
    ),
    "support_tickets": (
        ("priority", "TEXT NOT NULL DEFAULT 'medium'"),
        ("first_response_time_minutes", "REAL NOT NULL DEFAULT 0.0"),
        ("satisfaction_score", "REAL"),
        ("escalation_flag", "INTEGER NOT NULL DEFAULT 0"),
    ),
}


def init_sqlite_schema(db_path: Path | str) -> None:
    """Create canonical OLTP and telemetry tables in SQLite and apply additive column migrations."""
    conn = get_sqlite_connection(db_path, read_only=False)
    try:
        with conn:
            conn.executescript(SQLITE_DDL)
            for table, column_defs in _ADDITIVE_SQLITE_MIGRATIONS.items():
                existing = {
                    row["name"]
                    for row in conn.execute(f"PRAGMA table_info({table});").fetchall()
                }
                for col_name, col_ddl in column_defs:
                    if col_name not in existing:
                        conn.execute(f"ALTER TABLE {table} ADD COLUMN {col_name} {col_ddl};")
    finally:
        conn.close()


def query_sqlite(
    db_path: Path | str,
    sql: str,
    params: Sequence[Any] | Mapping[str, Any] = (),
    *,
    read_only: bool = True,
) -> list[dict[str, Any]]:
    """Execute a parameterized SQL query against SQLite and return row dicts."""
    conn = get_sqlite_connection(db_path, read_only=read_only)
    try:
        cursor = conn.execute(sql, params)
        rows = cursor.fetchall()
        return [dict(row) for row in rows]
    finally:
        conn.close()


def query_dataframe(
    db_path: Path | str,
    sql: str,
    params: Sequence[Any] | Mapping[str, Any] = (),
    *,
    read_only: bool = True,
) -> pd.DataFrame:
    """Execute a parameterized SQL query against SQLite and return a DataFrame."""
    conn = get_sqlite_connection(db_path, read_only=read_only)
    try:
        return pd.read_sql_query(sql, conn, params=params)
    finally:
        conn.close()


def execute_write(
    db_path: Path | str,
    sql: str,
    params: Sequence[Any] | Mapping[str, Any] = (),
) -> int:
    """Execute a parameterized write statement inside a transaction."""
    conn = get_sqlite_connection(db_path, read_only=False)
    try:
        with conn:
            cursor = conn.execute(sql, params)
            return int(cursor.rowcount)
    finally:
        conn.close()


import re

_IDENT_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_ALLOWED_OPS = {"=", "<=", ">=", "<", ">"}


def _build_filtered_query(
    table: str,
    filters: Sequence[tuple[str, str, Any]],
    order_by: str,
) -> tuple[str, list[Any]]:
    """Construct a parameterized SELECT query from validated column filters."""
    if table not in CANONICAL_TABLES:
        raise ValueError(f"Unsupported table: {table}")
    order_parts = [part.strip() for part in order_by.split(",") if part.strip()]
    if not order_parts or not all(_IDENT_RE.match(part) for part in order_parts):
        raise ValueError(f"Invalid order_by clause: {order_by}")

    clauses: list[str] = []
    params: list[Any] = []
    for col, op, val in filters:
        if not _IDENT_RE.match(col):
            raise ValueError(f"Invalid column name: {col}")
        if op not in _ALLOWED_OPS:
            raise ValueError(f"Unsupported operator: {op}")
        if val is not None:
            clauses.append(f"{col} {op} ?")
            params.append(val)
    where_sql = f" WHERE {' AND '.join(clauses)}" if clauses else ""
    return f"SELECT * FROM {table}{where_sql} ORDER BY {', '.join(order_parts)};", params


def load_accounts(db_path: Path | str, status: str | None = None) -> pd.DataFrame:
    """Load accounts from SQLite using a parameterized read-only query."""
    sql, params = _build_filtered_query("accounts", [("status", "=", status)], "account_id")
    return query_dataframe(db_path, sql, params=params, read_only=True)


def load_usage_events(
    db_path: Path | str,
    account_id: str | None = None,
    end_time: str | None = None,
) -> pd.DataFrame:
    """Load usage_events from SQLite (optionally bounded by account_id and event_time <= end_time)."""
    sql, params = _build_filtered_query(
        "usage_events",
        [("account_id", "=", account_id), ("event_time", "<=", end_time)],
        "account_id, event_time",
    )
    return query_dataframe(db_path, sql, params=params, read_only=True)


def load_support_tickets(
    db_path: Path | str,
    account_id: str | None = None,
    end_time: str | None = None,
) -> pd.DataFrame:
    """Load support_tickets from SQLite (optionally bounded by account_id and created_at <= end_time)."""
    sql, params = _build_filtered_query(
        "support_tickets",
        [("account_id", "=", account_id), ("created_at", "<=", end_time)],
        "account_id, created_at",
    )
    return query_dataframe(db_path, sql, params=params, read_only=True)


def load_churn_labels(db_path: Path | str, anchor_date: str | None = None) -> pd.DataFrame:
    """Load churn_labels from SQLite (optionally filtered by anchor_date)."""
    sql, params = _build_filtered_query(
        "churn_labels",
        [("anchor_date", "=", anchor_date)],
        "anchor_date, account_id",
    )
    return query_dataframe(db_path, sql, params=params, read_only=True)


def get_table_counts(db_path: Path | str) -> dict[str, int]:
    """Return row counts for all canonical SQLite tables via read-only queries."""
    conn = get_sqlite_connection(db_path, read_only=True)
    try:
        counts: dict[str, int] = {}
        for table in CANONICAL_TABLES:
            row = conn.execute(f"SELECT COUNT(*) AS cnt FROM {table};").fetchone()
            counts[table] = int(row["cnt"]) if row is not None else 0
        return counts
    finally:
        conn.close()
