# Database Skeleton & DDL

Canonical schema for OLTP & local telemetry state (SQLite in local dev, PostgreSQL in prod via `infra/postgres/migrations/001_init_oltp.sql`) and telemetry/feature rollups (ClickHouse in prod via `infra/clickhouse/migrations/`).

## 1. OLTP & Local Telemetry Tables (SQLite / PostgreSQL)

```sql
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

CREATE TABLE IF NOT EXISTS usage_events (
    event_id                    TEXT PRIMARY KEY,
    account_id                  TEXT NOT NULL,
    feature_name                TEXT NOT NULL,
    event_time                  TEXT NOT NULL,
    event_date                  TEXT NOT NULL,
    session_id                  TEXT NOT NULL,
    active_seats                INTEGER NOT NULL DEFAULT 1,
    api_calls                   INTEGER NOT NULL DEFAULT 1,
    login_count                 INTEGER NOT NULL DEFAULT 1,
    onboarding_completion_pct   REAL NOT NULL DEFAULT 0.0,
    FOREIGN KEY (account_id) REFERENCES accounts(account_id)
);

CREATE TABLE IF NOT EXISTS support_tickets (
    ticket_id           TEXT PRIMARY KEY,
    account_id          TEXT NOT NULL,
    created_at          TEXT NOT NULL,
    resolved_at         TEXT,
    severity            TEXT NOT NULL,
    sla_hours           REAL NOT NULL,
    escalated           INTEGER NOT NULL DEFAULT 0,
    status              TEXT NOT NULL DEFAULT 'resolved',
    FOREIGN KEY (account_id) REFERENCES accounts(account_id)
);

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

CREATE TABLE IF NOT EXISTS churn_predictions (
    prediction_id       TEXT PRIMARY KEY,
    account_id          TEXT NOT NULL,
    anchor_date         TEXT NOT NULL,
    churn_probability   REAL NOT NULL,
    confidence_score    REAL NOT NULL,
    risk_tier           TEXT NOT NULL,
    model_version       TEXT NOT NULL,
    top_shap_drivers    TEXT NOT NULL, -- JSON array of {feature, shap_value, value}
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
    status              TEXT NOT NULL DEFAULT 'recommended', -- recommended|dispatched|saved|churned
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
    status              TEXT NOT NULL DEFAULT 'queued', -- queued|sent|delivered|responded|failed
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
```

## 2. Telemetry & Feature Rollups (ClickHouse)

- `raw_usage_events`: `MergeTree` partitioned by `toYYYYMM(event_time)` with `ORDER BY (account_id, event_time)`.
- `raw_support_tickets`: `MergeTree` partitioned by `toYYYYMM(created_at)` with `ORDER BY (account_id, created_at)`.
- `account_daily_features_mv`: `Materialized View` feeding `account_daily_features_agg` (`AggregatingMergeTree`) for 7d/30d/90d rolling counts, distinct features, active seats, and onboarding progress, queried via `-Merge` combinators.
- `account_daily_usage_sum_mv`: `Materialized View` feeding `account_daily_usage_sum` (`SummingMergeTree`) for daily event, API call, and login sums.
- `account_daily_tickets_mv`: `Materialized View` feeding `account_daily_tickets_agg` (`AggregatingMergeTree`) for daily ticket volume, escalations, and SLA hours.
