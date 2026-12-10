"""RFM, feature velocity, and adoption curve calculations."""

from __future__ import annotations

import pandas as pd


def compute_rfm_velocity_features(
    events_df: pd.DataFrame,
    anchor_date: pd.Timestamp,
    total_core_features: int = 10,
) -> pd.DataFrame:
    """Compute point-in-time RFM and 7d/30d velocity features strictly <= anchor_date."""
    if events_df.empty:
        return pd.DataFrame(
            columns=[
                "account_id",
                "recency_days",
                "frequency_30d",
                "feature_velocity_7d_vs_30d",
                "adoption_breadth_pct",
            ]
        )

    df = events_df.copy()
    df["event_time"] = pd.to_datetime(df["event_time"], utc=True)
    anchor = pd.Timestamp(anchor_date).tz_convert("UTC") if anchor_date.tzinfo else pd.Timestamp(anchor_date, tz="UTC")
    df = df[df["event_time"] <= anchor]

    w30_start = anchor - pd.Timedelta(days=30)
    w7_start = anchor - pd.Timedelta(days=7)

    last_event = df.groupby("account_id")["event_time"].max()
    recency = (anchor - last_event).dt.total_seconds() / 86400.0

    df_30 = df[df["event_time"] > w30_start]
    df_7 = df[df["event_time"] > w7_start]

    freq_30 = df_30.assign(day=df_30["event_time"].dt.date).groupby("account_id")["day"].nunique()
    cnt_30 = df_30.groupby("account_id").size()
    cnt_7 = df_7.groupby("account_id").size()
    breadth = df_30.groupby("account_id")["feature_name"].nunique() / max(total_core_features, 1)

    out = pd.DataFrame({"recency_days": recency}).join(
        [
            freq_30.rename("frequency_30d"),
            cnt_30.rename("_cnt_30"),
            cnt_7.rename("_cnt_7"),
            breadth.rename("adoption_breadth_pct"),
        ],
        how="left",
    ).fillna(0.0)

    out["feature_velocity_7d_vs_30d"] = (out["_cnt_7"] / 7.0) / (out["_cnt_30"] / 30.0).clip(lower=1e-6)
    out = out.drop(columns=["_cnt_30", "_cnt_7"]).reset_index()
    out["frequency_30d"] = out["frequency_30d"].astype(int)
    return out
