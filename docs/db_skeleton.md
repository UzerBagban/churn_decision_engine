# Database Skeleton & DDL

Canonical schema for OLTP state (SQLite in local dev, PostgreSQL in prod) and telemetry/feature rollups (ClickHouse in prod).

## 1. OLTP Tables (SQLite / PostgreSQL)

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
- `account_daily_features_mv`: `Materialized View` feeding `AggregatingMergeTree` for 7d/30d/90d rolling counts, active days, and support ticket SLAs, queried via `finalizeAggregation(...)`.
