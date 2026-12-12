-- ClickHouse AggregatingMergeTree & SummingMergeTree Materialized Views
-- Supports leak-free 7d / 30d / 90d RFM, feature velocity, adoption breadth, and support SLA rollups.

CREATE TABLE IF NOT EXISTS account_daily_features_agg (
    account_id String,
    event_date Date,
    last_event_state AggregateFunction(max, DateTime64(3, 'UTC')),
    event_count_state AggregateFunction(count, UInt64),
    api_calls_state AggregateFunction(sum, UInt64),
    distinct_features_state AggregateFunction(uniqExact, String),
    max_active_seats_state AggregateFunction(max, UInt32),
    max_onboarding_state AggregateFunction(max, Float32)
) ENGINE = AggregatingMergeTree()
PARTITION BY toYYYYMM(event_date)
ORDER BY (account_id, event_date);

CREATE MATERIALIZED VIEW IF NOT EXISTS account_daily_features_mv
TO account_daily_features_agg
AS
SELECT
    account_id,
    toDate(event_time) AS event_date,
    maxState(event_time) AS last_event_state,
    countState(toUInt64(1)) AS event_count_state,
    sumState(toUInt64(api_calls)) AS api_calls_state,
    uniqExactState(feature_name) AS distinct_features_state,
    maxState(active_seats) AS max_active_seats_state,
    maxState(onboarding_completion_pct) AS max_onboarding_state
FROM raw_usage_events
GROUP BY account_id, event_date;

CREATE TABLE IF NOT EXISTS account_daily_usage_sum (
    account_id String,
    event_date Date,
    events_total UInt64,
    api_calls_total UInt64,
    logins_total UInt64,
    usage_count_total UInt64,
    usage_duration_secs_total UInt64,
    error_count_total UInt64
) ENGINE = SummingMergeTree()
PARTITION BY toYYYYMM(event_date)
ORDER BY (account_id, event_date);

CREATE MATERIALIZED VIEW IF NOT EXISTS account_daily_usage_sum_mv
TO account_daily_usage_sum
AS
SELECT
    account_id,
    toDate(event_time) AS event_date,
    count() AS events_total,
    sum(toUInt64(api_calls)) AS api_calls_total,
    sum(toUInt64(login_count)) AS logins_total,
    sum(toUInt64(usage_count)) AS usage_count_total,
    sum(toUInt64(usage_duration_secs)) AS usage_duration_secs_total,
    sum(toUInt64(error_count)) AS error_count_total
FROM raw_usage_events
GROUP BY account_id, event_date;

CREATE TABLE IF NOT EXISTS account_daily_tickets_agg (
    account_id String,
    ticket_date Date,
    ticket_count_state AggregateFunction(count, UInt64),
    escalated_count_state AggregateFunction(sum, UInt64),
    avg_sla_hours_state AggregateFunction(avg, Float32),
    avg_first_response_mins_state AggregateFunction(avg, Float32),
    avg_satisfaction_state AggregateFunction(avg, Float32)
) ENGINE = AggregatingMergeTree()
PARTITION BY toYYYYMM(ticket_date)
ORDER BY (account_id, ticket_date);

CREATE MATERIALIZED VIEW IF NOT EXISTS account_daily_tickets_mv
TO account_daily_tickets_agg
AS
SELECT
    account_id,
    toDate(created_at) AS ticket_date,
    countState(toUInt64(1)) AS ticket_count_state,
    sumState(toUInt64(escalated)) AS escalated_count_state,
    avgState(sla_hours) AS avg_sla_hours_state,
    avgState(first_response_time_minutes) AS avg_first_response_mins_state,
    avgState(coalesce(satisfaction_score, 0.0)) AS avg_satisfaction_state
FROM raw_support_tickets
GROUP BY account_id, ticket_date;

-- Example point-in-time rollup query (parameterize :anchor_date to enforce zero leakage):
-- SELECT
--     account_id,
--     dateDiff('day', maxMerge(last_event_state), toDateTime64(:anchor_date, 3, 'UTC')) AS recency_days,
--     countIf(event_date > addDays(toDate(:anchor_date), -7)) AS active_days_7d,
--     countIf(event_date > addDays(toDate(:anchor_date), -30)) AS frequency_30d,
--     countIf(event_date > addDays(toDate(:anchor_date), -90)) AS active_days_90d,
--     sumMergeIf(api_calls_state, event_date > addDays(toDate(:anchor_date), -7)) AS api_calls_7d,
--     sumMergeIf(api_calls_state, event_date > addDays(toDate(:anchor_date), -30)) AS api_calls_30d,
--     sumMergeIf(api_calls_state, event_date > addDays(toDate(:anchor_date), -90)) AS api_calls_90d,
--     uniqExactMergeIf(distinct_features_state, event_date > addDays(toDate(:anchor_date), -30)) / 10.0 AS adoption_breadth_pct,
--     maxMerge(max_onboarding_state) AS onboarding_completion_pct
-- FROM account_daily_features_agg
-- WHERE event_date <= toDate(:anchor_date)
--   AND event_date > addDays(toDate(:anchor_date), -90)
-- GROUP BY account_id;
