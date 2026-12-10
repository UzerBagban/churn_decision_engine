-- ClickHouse raw telemetry tables (MergeTree)

CREATE TABLE IF NOT EXISTS raw_usage_events (
    event_id String DEFAULT '',
    account_id String,
    feature_name String,
    event_time DateTime64(3, 'UTC'),
    session_id String,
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
    severity LowCardinality(String),
    sla_hours Float32,
    escalated UInt8 DEFAULT 0,
    status LowCardinality(String) DEFAULT 'resolved'
) ENGINE = MergeTree()
PARTITION BY toYYYYMM(created_at)
ORDER BY (account_id, created_at);
