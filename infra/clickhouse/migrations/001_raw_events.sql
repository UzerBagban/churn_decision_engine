CREATE TABLE IF NOT EXISTS raw_usage_events (
    account_id String,
    feature_name String,
    event_time DateTime64(3, 'UTC'),
    session_id String
) ENGINE = MergeTree()
PARTITION BY toYYYYMM(event_time)
ORDER BY (account_id, event_time);
