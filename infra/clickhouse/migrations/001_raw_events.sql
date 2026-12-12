-- ClickHouse raw telemetry tables (MergeTree)

CREATE TABLE IF NOT EXISTS raw_usage_events (
    event_id String DEFAULT '',
    account_id String,
    subscription_id String DEFAULT '',
    feature_name String,
    event_time DateTime64(3, 'UTC'),
    session_id String,
    usage_count UInt32 DEFAULT 1,
    usage_duration_secs UInt32 DEFAULT 0,
    error_count UInt32 DEFAULT 0,
    is_beta_feature UInt8 DEFAULT 0,
    active_seats UInt32 DEFAULT 1,
    api_calls UInt32 DEFAULT 1,
    login_count UInt32 DEFAULT 1,
    onboarding_completion_pct Float32 DEFAULT 0.0
) ENGINE = MergeTree()
PARTITION BY toYYYYMM(event_time)
ORDER BY (account_id, event_time);

CREATE TABLE IF NOT EXISTS raw_support_tickets (
    ticket_id String,
    account_id String,
    created_at DateTime64(3, 'UTC'),
    resolved_at Nullable(DateTime64(3, 'UTC')),
    priority LowCardinality(String) DEFAULT 'medium',
    severity LowCardinality(String),
    sla_hours Float32,
    first_response_time_minutes Float32 DEFAULT 0.0,
    satisfaction_score Nullable(Float32),
    escalation_flag UInt8 DEFAULT 0,
    escalated UInt8 DEFAULT 0,
    status LowCardinality(String) DEFAULT 'resolved'
) ENGINE = MergeTree()
PARTITION BY toYYYYMM(created_at)
ORDER BY (account_id, created_at);

CREATE TABLE IF NOT EXISTS raw_churn_events (
    churn_event_id String,
    account_id String,
    churn_date Date,
    reason_code LowCardinality(String),
    refund_amount_usd Float32 DEFAULT 0.0,
    preceding_upgrade_flag UInt8 DEFAULT 0,
    preceding_downgrade_flag UInt8 DEFAULT 0,
    is_reactivation UInt8 DEFAULT 0,
    feedback_text Nullable(String)
) ENGINE = MergeTree()
PARTITION BY toYYYYMM(churn_date)
ORDER BY (account_id, churn_date);
