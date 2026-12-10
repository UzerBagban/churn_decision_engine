"""Tests for temporal window boundaries and leak-free feature computation."""

import pandas as pd
from src.features.rfm_velocity import compute_rfm_velocity_features
from src.features.temporal_split import TemporalWindow, walk_forward_splits


def test_temporal_window_ordering() -> None:
    anchor = pd.Timestamp("2026-06-01", tz="UTC")
    win = TemporalWindow(anchor_date=anchor, observation_days=90, buffer_days=14, horizon_days=60)
    assert win.observation_start < win.anchor_date < win.horizon_start < win.horizon_end


def test_rfm_ignores_future_events() -> None:
    anchor = pd.Timestamp("2026-06-01", tz="UTC")
    events = pd.DataFrame(
        [
            {"account_id": "a1", "feature_name": "dash", "event_time": "2026-05-30T10:00:00Z"},
            {"account_id": "a1", "feature_name": "api", "event_time": "2026-06-05T10:00:00Z"},
        ]
    )
    feats = compute_rfm_velocity_features(events, anchor_date=anchor)
    assert len(feats) == 1
    assert feats.loc[0, "frequency_30d"] == 1


def test_walk_forward_splits_strictly_ordered() -> None:
    df = pd.DataFrame(
        {
            "anchor_date": ["2026-01-01", "2026-02-01", "2026-03-01", "2026-04-01"],
            "y": [0, 1, 0, 1],
        }
    )
    splits = walk_forward_splits(df, n_splits=2, min_train_periods=2)
    assert len(splits) == 2
    for train_idx, val_idx in splits:
        assert pd.to_datetime(df.loc[train_idx, "anchor_date"]).max() < pd.to_datetime(
            df.loc[val_idx, "anchor_date"]
        ).min()
