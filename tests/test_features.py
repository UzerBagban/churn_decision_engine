"""Tests for RFM scoring, 7d/30d/90d velocity, adoption curves, lifecycle stage, and temporal splits."""

from __future__ import annotations

import pandas as pd
import pytest

from src.features import (
    CANONICAL_FEATURES,
    TemporalWindow,
    build_feature_matrix,
    compute_lifecycle_stage,
    compute_rfm_scores,
    compute_rfm_velocity_features,
    compute_support_ticket_features,
    temporal_train_cal_test_split,
    walk_forward_splits,
)


def test_temporal_window_boundaries_and_labeling() -> None:
    anchor = pd.Timestamp("2026-06-01", tz="UTC")
    win = TemporalWindow(anchor_date=anchor, observation_days=90, buffer_days=14, horizon_days=60)
    assert win.observation_start < win.obs_end < win.buffer_end == win.horizon_start < win.horizon_end

    events = pd.DataFrame(
        [
            {"account_id": "a1", "event_time": "2026-02-01T00:00:00Z"},  # outside 90d obs_start
            {"account_id": "a1", "event_time": "2026-05-15T00:00:00Z"},  # inside obs
            {"account_id": "a1", "event_time": "2026-06-05T00:00:00Z"},  # inside buffer (future)
        ]
    )
    filtered = win.filter_observation_events(events, enforce_obs_start=True)
    assert len(filtered) == 1
    assert pd.Timestamp(filtered.iloc[0]["event_time"]).strftime("%Y-%m-%d") == "2026-05-15"

    accounts = pd.DataFrame([{"account_id": "a1"}, {"account_id": "a2"}, {"account_id": "a3"}])
    cancels = pd.DataFrame(
        [
            {"account_id": "a1", "canceled_at": "2026-06-05T00:00:00Z"},  # in buffer -> 0
            {"account_id": "a2", "canceled_at": "2026-07-01T00:00:00Z"},  # in horizon -> 1
            {"account_id": "a3", "canceled_at": "2026-09-15T00:00:00Z"},  # after horizon -> 0
        ]
    )
    labels = win.label_churn_events(accounts, cancels)
    assert labels.tolist() == [0, 1, 0]


def test_temporal_train_cal_test_split_strict_ordering() -> None:
    df = pd.DataFrame(
        {
            "anchor_date": ["2026-01-01", "2026-02-01", "2026-03-01", "2026-04-01", "2026-05-01"],
            "x": [1, 2, 3, 4, 5],
        }
    )
    tr, cal, te = temporal_train_cal_test_split(df, train_frac=0.6, cal_frac=0.2)
    assert pd.to_datetime(tr["anchor_date"]).max() < pd.to_datetime(cal["anchor_date"]).min()
    assert pd.to_datetime(cal["anchor_date"]).max() < pd.to_datetime(te["anchor_date"]).min()

    with pytest.raises(ValueError):
        walk_forward_splits(df.iloc[:2], n_splits=2, min_train_periods=2)


def test_rfm_velocity_7d_30d_90d_and_empty_future() -> None:
    anchor = pd.Timestamp("2026-06-01T00:00:00Z")
    events = pd.DataFrame(
        [
            {"account_id": "a1", "feature_name": "dash", "event_time": "2026-05-30T10:00:00Z", "user_id": "u1"},
            {"account_id": "a1", "feature_name": "api", "event_time": "2026-05-29T10:00:00Z", "user_id": "u2"},
            {"account_id": "a1", "feature_name": "alerts", "event_time": "2026-05-10T10:00:00Z", "user_id": "u1"},
            {"account_id": "a1", "feature_name": "exports", "event_time": "2026-03-20T10:00:00Z", "user_id": "u3"},
            {"account_id": "a1", "feature_name": "future_feat", "event_time": "2026-06-02T10:00:00Z", "user_id": "u4"},
        ]
    )
    feats = compute_rfm_velocity_features(events, anchor_date=anchor, total_core_features=10)
    assert len(feats) == 1
    row = feats.iloc[0]
    assert row["frequency_7d"] == 2
    assert row["frequency_30d"] == 3
    assert row["frequency_90d"] == 4
    assert row["events_7d"] == 2
    assert row["events_30d"] == 3
    assert row["events_90d"] == 4
    assert row["active_seats_30d"] == 2
    assert row["adoption_breadth_pct"] == pytest.approx(0.3)
    assert row["adoption_breadth_90d_pct"] == pytest.approx(0.4)
    assert row["feature_velocity_7d_vs_30d"] == pytest.approx((2 / 7.0) / (3 / 30.0))
    assert row["feature_velocity_30d_vs_90d"] == pytest.approx((3 / 30.0) / (4 / 90.0))
    assert row["feature_velocity_delta_7d_30d"] == pytest.approx((2 / 7.0) - (3 / 30.0))

    # All events strictly in future -> empty feature frame
    future_only = events[events["event_time"] > "2026-06-01T00:00:00Z"]
    empty_feats = compute_rfm_velocity_features(future_only, anchor_date=anchor)
    assert empty_feats.empty


def test_rfm_scores_support_tickets_lifecycle_and_feature_matrix() -> None:
    anchor = pd.Timestamp("2026-06-01T00:00:00Z")
    accounts = pd.DataFrame(
        [
            {
                "account_id": "a1",
                "industry": "fintech",
                "plan_tier": "enterprise",
                "arr_usd": 120000.0,
                "seats_purchased": 20,
                "created_at": "2024-01-01T00:00:00Z",
                "onboarding_completion_pct": 0.95,
            },
            {
                "account_id": "a2",
                "industry": "devtools",
                "plan_tier": "starter",
                "arr_usd": 4000.0,
                "seats_purchased": 10,
                "created_at": "2026-05-15T00:00:00Z",
                "onboarding_completion_pct": 0.30,
            },
            {
                "account_id": "a_future",
                "industry": "devtools",
                "plan_tier": "starter",
                "arr_usd": 4000.0,
                "seats_purchased": 10,
                "created_at": "2026-07-01T00:00:00Z",
                "onboarding_completion_pct": 0.10,
            },
        ]
    )
    events = pd.DataFrame(
        [
            {"account_id": "a1", "feature_name": "dash", "event_time": "2026-05-31T10:00:00Z", "user_id": "u1"},
            {"account_id": "a1", "feature_name": "api", "event_time": "2026-05-30T10:00:00Z", "user_id": "u2"},
            {"account_id": "a1", "feature_name": "alerts", "event_time": "2026-05-29T10:00:00Z", "user_id": "u3"},
            {"account_id": "a2", "feature_name": "dash", "event_time": "2026-05-20T10:00:00Z", "user_id": "u9"},
        ]
    )
    tickets = pd.DataFrame(
        [
            {"account_id": "a1", "created_at": "2026-05-20T00:00:00Z", "sla_hours": 2.0},
            {"account_id": "a2", "created_at": "2026-05-25T00:00:00Z", "sla_hours": 36.0},
            {"account_id": "a2", "created_at": "2026-06-10T00:00:00Z", "sla_hours": 100.0},  # future
        ]
    )

    t_feats = compute_support_ticket_features(tickets, anchor_date=anchor)
    assert t_feats.loc[t_feats["account_id"] == "a2", "support_tickets_30d"].iloc[0] == 1
    assert t_feats.loc[t_feats["account_id"] == "a2", "avg_ticket_sla_hours"].iloc[0] == pytest.approx(36.0)

    matrix = build_feature_matrix(accounts, events, tickets_df=tickets, anchor_date=anchor)
    assert "a_future" not in set(matrix["account_id"])
    for col in CANONICAL_FEATURES:
        assert col in matrix.columns
    assert matrix.loc[matrix["account_id"] == "a1", "lifecycle_stage"].iloc[0] == "established"
    assert matrix.loc[matrix["account_id"] == "a2", "lifecycle_stage"].iloc[0] == "onboarding"
    assert matrix.loc[matrix["account_id"] == "a1", "rfm_score"].iloc[0] > matrix.loc[matrix["account_id"] == "a2", "rfm_score"].iloc[0]

    # Constant-value tie safety for compute_rfm_scores
    tied = pd.DataFrame({"recency_days": [5.0, 5.0], "frequency_30d": [3, 3], "monetary_arr_usd": [1000.0, 1000.0]})
    scores = compute_rfm_scores(tied)
    assert (scores["rfm_score"] == 3.0).all()

    stages = compute_lifecycle_stage(pd.Series([20, 90, 220, 500]), pd.Series([0.9, 0.8, 0.9, 0.9]))
    assert stages.tolist() == ["onboarding", "adoption", "mature", "established"]
