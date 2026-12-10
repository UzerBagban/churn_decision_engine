-- Canonical PostgreSQL OLTP Schema for Churn Decision Engine
-- Mirrors SQLite local schema in src/data/db.py and docs/db_skeleton.md

CREATE TABLE IF NOT EXISTS accounts (
    account_id          TEXT PRIMARY KEY,
    company_name        TEXT NOT NULL,
    industry            TEXT NOT NULL,
    plan_tier           TEXT NOT NULL CHECK (plan_tier IN ('starter', 'growth', 'enterprise')),
    arr_usd             DOUBLE PRECISION NOT NULL CHECK (arr_usd >= 0.0),
    seats_purchased     INTEGER NOT NULL CHECK (seats_purchased >= 1),
    tenure_days         INTEGER NOT NULL CHECK (tenure_days >= 0),
    created_at          TIMESTAMPTZ NOT NULL,
    status              TEXT NOT NULL DEFAULT 'active' CHECK (status IN ('active', 'churned', 'paused'))
);

CREATE TABLE IF NOT EXISTS usage_events (
    event_id                    TEXT PRIMARY KEY,
    account_id                  TEXT NOT NULL REFERENCES accounts(account_id),
    feature_name                TEXT NOT NULL,
    event_time                  TIMESTAMPTZ NOT NULL,
    event_date                  DATE NOT NULL,
    session_id                  TEXT NOT NULL,
    active_seats                INTEGER NOT NULL DEFAULT 1 CHECK (active_seats >= 0),
    api_calls                   INTEGER NOT NULL DEFAULT 1 CHECK (api_calls >= 0),
    login_count                 INTEGER NOT NULL DEFAULT 1 CHECK (login_count >= 0),
    onboarding_completion_pct   DOUBLE PRECISION NOT NULL DEFAULT 0.0 CHECK (onboarding_completion_pct BETWEEN 0.0 AND 1.0)
);

CREATE INDEX IF NOT EXISTS idx_usage_events_account_time
    ON usage_events (account_id, event_time);

CREATE TABLE IF NOT EXISTS support_tickets (
    ticket_id           TEXT PRIMARY KEY,
    account_id          TEXT NOT NULL REFERENCES accounts(account_id),
    created_at          TIMESTAMPTZ NOT NULL,
    resolved_at         TIMESTAMPTZ,
    severity            TEXT NOT NULL CHECK (severity IN ('low', 'medium', 'high', 'critical')),
    sla_hours           DOUBLE PRECISION NOT NULL CHECK (sla_hours >= 0.0),
    escalated           BOOLEAN NOT NULL DEFAULT FALSE,
    status              TEXT NOT NULL DEFAULT 'resolved' CHECK (status IN ('open', 'resolved', 'escalated'))
);

CREATE INDEX IF NOT EXISTS idx_support_tickets_account_time
    ON support_tickets (account_id, created_at);

CREATE TABLE IF NOT EXISTS churn_labels (
    label_id            TEXT PRIMARY KEY,
    account_id          TEXT NOT NULL REFERENCES accounts(account_id),
    anchor_date         TIMESTAMPTZ NOT NULL,
    horizon_start       TIMESTAMPTZ NOT NULL,
    horizon_end         TIMESTAMPTZ NOT NULL,
    churned             SMALLINT NOT NULL CHECK (churned IN (0, 1)),
    cancellation_date   TIMESTAMPTZ,
    churn_reason        TEXT,
    CONSTRAINT uq_churn_labels_account_anchor UNIQUE (account_id, anchor_date)
);

CREATE INDEX IF NOT EXISTS idx_churn_labels_anchor
    ON churn_labels (anchor_date, account_id);

CREATE TABLE IF NOT EXISTS churn_predictions (
    prediction_id       TEXT PRIMARY KEY,
    account_id          TEXT NOT NULL REFERENCES accounts(account_id),
    anchor_date         TIMESTAMPTZ NOT NULL,
    churn_probability   DOUBLE PRECISION NOT NULL CHECK (churn_probability BETWEEN 0.0 AND 1.0),
    confidence_score    DOUBLE PRECISION NOT NULL CHECK (confidence_score BETWEEN 0.0 AND 1.0),
    risk_tier           TEXT NOT NULL CHECK (risk_tier IN ('low', 'medium', 'high', 'critical')),
    model_version       TEXT NOT NULL,
    top_shap_drivers    JSONB NOT NULL,
    created_at          TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_churn_predictions_account_date
    ON churn_predictions (account_id, anchor_date);

CREATE TABLE IF NOT EXISTS save_plays (
    play_id             TEXT PRIMARY KEY,
    account_id          TEXT NOT NULL REFERENCES accounts(account_id),
    prediction_id       TEXT NOT NULL REFERENCES churn_predictions(prediction_id),
    playbook_name       TEXT NOT NULL,
    channel             TEXT NOT NULL,
    expected_save_value DOUBLE PRECISION NOT NULL,
    counterfactual_json JSONB,
    status              TEXT NOT NULL DEFAULT 'recommended' CHECK (status IN ('recommended', 'dispatched', 'saved', 'churned')),
    created_at          TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at          TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS outreach_logs (
    outreach_id         TEXT PRIMARY KEY,
    play_id             TEXT REFERENCES save_plays(play_id),
    account_id          TEXT NOT NULL REFERENCES accounts(account_id),
    channel             TEXT NOT NULL,
    playbook_name       TEXT NOT NULL,
    status              TEXT NOT NULL DEFAULT 'queued' CHECK (status IN ('queued', 'sent', 'delivered', 'responded', 'failed')),
    dispatched_at       TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    response_at         TIMESTAMPTZ,
    metadata_json       JSONB
);

CREATE TABLE IF NOT EXISTS audit_logs (
    audit_id            TEXT PRIMARY KEY,
    actor               TEXT NOT NULL,
    action              TEXT NOT NULL,
    resource_type       TEXT NOT NULL,
    resource_id         TEXT NOT NULL,
    details_json        JSONB,
    created_at          TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
