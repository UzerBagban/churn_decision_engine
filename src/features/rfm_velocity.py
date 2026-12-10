"""RFM scoring, 7d/30d/90d feature velocity, adoption curves, and lifecycle stage features."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.features.temporal_split import _ensure_utc_timestamp

CANONICAL_NUMERIC_FEATURES: tuple[str, ...] = (
    "recency_days",
    "frequency_30d",
    "monetary_arr_usd",
    "seat_utilization_pct",
    "feature_velocity_7d_vs_30d",
    "adoption_breadth_pct",
    "support_tickets_30d",
    "avg_ticket_sla_hours",
    "onboarding_completion_pct",
    "tenure_days",
)

CANONICAL_CATEGORICAL_FEATURES: tuple[str, ...] = (
    "plan_tier",
    "industry",
)

CANONICAL_FEATURES: tuple[str, ...] = CANONICAL_NUMERIC_FEATURES + CANONICAL_CATEGORICAL_FEATURES

EXTENDED_NUMERIC_FEATURES: tuple[str, ...] = CANONICAL_NUMERIC_FEATURES + (
    "frequency_7d",
    "frequency_90d",
    "feature_velocity_30d_vs_90d",
    "feature_velocity_delta_7d_30d",
    "feature_velocity_delta_30d_90d",
    "adoption_breadth_90d_pct",
    "adoption_curve_slope",
    "support_tickets_90d",
    "rfm_r",
    "rfm_f",
    "rfm_m",
    "rfm_score",
)

_RFM_VELOCITY_COLUMNS = [
    "account_id",
    "recency_days",
    "frequency_7d",
    "frequency_30d",
    "frequency_90d",
    "events_7d",
    "events_30d",
    "events_90d",
    "feature_velocity_7d_vs_30d",
    "feature_velocity_30d_vs_90d",
    "feature_velocity_delta_7d_30d",
    "feature_velocity_delta_30d_90d",
    "adoption_breadth_pct",
    "adoption_breadth_90d_pct",
    "adoption_curve_slope",
    "active_seats_30d",
]


def compute_rfm_velocity_features(
    events_df: pd.DataFrame,
    anchor_date: pd.Timestamp | str,
    total_core_features: int = 10,
    observation_days: int = 90,
) -> pd.DataFrame:
    """Compute point-in-time RFM, 7d/30d/90d velocity, and adoption curve features <= anchor_date."""
    if events_df.empty:
        return pd.DataFrame(columns=_RFM_VELOCITY_COLUMNS)

    anchor = _ensure_utc_timestamp(anchor_date)
    df = events_df.copy()
    df["event_time"] = pd.to_datetime(df["event_time"], utc=True)
    df = df[df["event_time"] <= anchor]

    if df.empty:
        return pd.DataFrame(columns=_RFM_VELOCITY_COLUMNS)

    w90_start = anchor - pd.Timedelta(days=max(observation_days, 1))
    w30_start = anchor - pd.Timedelta(days=30)
    w7_start = anchor - pd.Timedelta(days=7)

    last_event = df.groupby("account_id")["event_time"].max()
    recency = ((anchor - last_event).dt.total_seconds() / 86400.0).clip(lower=0.0)

    df_90 = df[df["event_time"] > w90_start]
    df_30 = df[df["event_time"] > w30_start]
    df_7 = df[df["event_time"] > w7_start]

    freq_90 = df_90.assign(_day=df_90["event_time"].dt.date).groupby("account_id")["_day"].nunique()
    freq_30 = df_30.assign(_day=df_30["event_time"].dt.date).groupby("account_id")["_day"].nunique()
    freq_7 = df_7.assign(_day=df_7["event_time"].dt.date).groupby("account_id")["_day"].nunique()

    cnt_90 = df_90.groupby("account_id").size()
    cnt_30 = df_30.groupby("account_id").size()
    cnt_7 = df_7.groupby("account_id").size()

    denom_features = max(total_core_features, 1)
    breadth_30 = (df_30.groupby("account_id")["feature_name"].nunique() / denom_features).clip(upper=1.0)
    breadth_90 = (df_90.groupby("account_id")["feature_name"].nunique() / denom_features).clip(upper=1.0)
    breadth_7 = (df_7.groupby("account_id")["feature_name"].nunique() / denom_features).clip(upper=1.0)

    seat_col = "user_id" if "user_id" in df_30.columns else ("session_id" if "session_id" in df_30.columns else None)
    if seat_col is not None and not df_30.empty:
        active_seats_30 = df_30.groupby("account_id")[seat_col].nunique()
    else:
        active_seats_30 = pd.Series(dtype=float)

    out = (
        pd.DataFrame({"recency_days": recency})
        .join(
            [
                freq_7.rename("frequency_7d"),
                freq_30.rename("frequency_30d"),
                freq_90.rename("frequency_90d"),
                cnt_7.rename("events_7d"),
                cnt_30.rename("events_30d"),
                cnt_90.rename("events_90d"),
                breadth_30.rename("adoption_breadth_pct"),
                breadth_90.rename("adoption_breadth_90d_pct"),
                breadth_7.rename("_breadth_7"),
                active_seats_30.rename("active_seats_30d"),
            ],
            how="left",
        )
        .fillna(0.0)
    )

    rate_7 = out["events_7d"] / 7.0
    rate_30 = out["events_30d"] / 30.0
    rate_90 = out["events_90d"] / float(max(observation_days, 1))

    out["feature_velocity_7d_vs_30d"] = rate_7 / rate_30.clip(lower=1e-6)
    out["feature_velocity_30d_vs_90d"] = rate_30 / rate_90.clip(lower=1e-6)
    out["feature_velocity_delta_7d_30d"] = rate_7 - rate_30
    out["feature_velocity_delta_30d_90d"] = rate_30 - rate_90
    out["adoption_curve_slope"] = out["_breadth_7"] - out["adoption_breadth_pct"]

    out = out.drop(columns=["_breadth_7"]).reset_index()
    for col in ("frequency_7d", "frequency_30d", "frequency_90d", "events_7d", "events_30d", "events_90d", "active_seats_30d"):
        out[col] = out[col].astype(int)
    return out[_RFM_VELOCITY_COLUMNS]


def _score_quintile(series: pd.Series, ascending: bool = True) -> pd.Series:
    """Assign 1..5 quantile scores safely even when values contain many ties."""
    if series.empty:
        return pd.Series(dtype=float, index=series.index)
    if series.nunique(dropna=True) <= 1:
        return pd.Series(3.0, index=series.index, dtype=float)
    pct_rank = series.rank(method="average", pct=True, ascending=ascending)
    return np.ceil(pct_rank * 5.0).clip(1.0, 5.0).astype(float)


def compute_rfm_scores(
    df: pd.DataFrame,
    recency_col: str = "recency_days",
    frequency_col: str = "frequency_30d",
    monetary_col: str = "monetary_arr_usd",
) -> pd.DataFrame:
    """Compute 1-5 RFM component scores and composite RFM score."""
    out = pd.DataFrame(index=df.index)
    out["rfm_r"] = _score_quintile(df[recency_col].astype(float), ascending=False)
    out["rfm_f"] = _score_quintile(df[frequency_col].astype(float), ascending=True)
    out["rfm_m"] = _score_quintile(df[monetary_col].astype(float), ascending=True)
    out["rfm_score"] = ((out["rfm_r"] + out["rfm_f"] + out["rfm_m"]) / 3.0).round(4)
    return out


def compute_support_ticket_features(
    tickets_df: pd.DataFrame | None,
    anchor_date: pd.Timestamp | str,
    time_col: str = "created_at",
    sla_col: str = "sla_hours",
) -> pd.DataFrame:
    """Compute point-in-time 30d/90d support ticket volume and mean SLA response hours."""
    cols = ["account_id", "support_tickets_30d", "support_tickets_90d", "avg_ticket_sla_hours"]
    if tickets_df is None or tickets_df.empty:
        return pd.DataFrame(columns=cols)

    anchor = _ensure_utc_timestamp(anchor_date)
    df = tickets_df.copy()
    resolved_time_col = time_col if time_col in df.columns else ("opened_at" if "opened_at" in df.columns else time_col)
    df[resolved_time_col] = pd.to_datetime(df[resolved_time_col], utc=True)
    df = df[df[resolved_time_col] <= anchor]
    if df.empty:
        return pd.DataFrame(columns=cols)

    w30_start = anchor - pd.Timedelta(days=30)
    w90_start = anchor - pd.Timedelta(days=90)

    df_90 = df[df[resolved_time_col] > w90_start]
    df_30 = df[df[resolved_time_col] > w30_start]

    resolved_sla = (
        sla_col
        if sla_col in df.columns
        else next((c for c in ("first_response_hours", "resolution_hours", "avg_ticket_sla_hours") if c in df.columns), None)
    )

    t30 = df_30.groupby("account_id").size().rename("support_tickets_30d")
    t90 = df_90.groupby("account_id").size().rename("support_tickets_90d")
    if resolved_sla is not None and not df_30.empty:
        sla_30 = df_30.groupby("account_id")[resolved_sla].mean().rename("avg_ticket_sla_hours")
    elif resolved_sla is not None and not df_90.empty:
        sla_30 = df_90.groupby("account_id")[resolved_sla].mean().rename("avg_ticket_sla_hours")
    else:
        sla_30 = pd.Series(dtype=float, name="avg_ticket_sla_hours")

    all_ids = pd.Index(df_90["account_id"].unique(), name="account_id")
    out = pd.DataFrame(index=all_ids).join([t30, t90, sla_30], how="left").fillna(0.0).reset_index()
    out["support_tickets_30d"] = out["support_tickets_30d"].astype(int)
    out["support_tickets_90d"] = out["support_tickets_90d"].astype(int)
    return out[cols]


def compute_lifecycle_stage(
    tenure_days: pd.Series,
    onboarding_completion_pct: pd.Series,
) -> pd.Series:
    """Classify accounts into lifecycle stages from tenure and onboarding completion."""
    tenure = tenure_days.astype(float)
    onboarding = onboarding_completion_pct.astype(float)

    stages = np.where(
        (tenure < 45.0) | (onboarding < 0.5),
        "onboarding",
        np.where(
            tenure < 180.0,
            "adoption",
            np.where(tenure < 365.0, "mature", "established"),
        ),
    )
    return pd.Series(stages, index=tenure_days.index, name="lifecycle_stage")


def build_feature_matrix(
    accounts_df: pd.DataFrame,
    events_df: pd.DataFrame,
    tickets_df: pd.DataFrame | None = None,
    anchor_date: pd.Timestamp | str | None = None,
    total_core_features: int = 10,
    observation_days: int = 90,
) -> pd.DataFrame:
    """Build point-in-time feature matrix aligning with docs/feature_catalog.md."""
    anchor = _ensure_utc_timestamp(anchor_date if anchor_date is not None else pd.Timestamp.now(tz="UTC"))
    accts = accounts_df.copy()

    if "created_at" in accts.columns:
        created = pd.to_datetime(accts["created_at"], utc=True)
        accts = accts[created <= anchor].copy()
        created = pd.to_datetime(accts["created_at"], utc=True)
        accts["tenure_days"] = ((anchor - created).dt.total_seconds() / 86400.0).clip(lower=0.0).astype(int)
    elif "tenure_days" not in accts.columns:
        accts["tenure_days"] = 0

    if "monetary_arr_usd" not in accts.columns:
        accts["monetary_arr_usd"] = accts["arr_usd"].astype(float) if "arr_usd" in accts.columns else 0.0

    if "onboarding_completion_pct" not in accts.columns:
        accts["onboarding_completion_pct"] = 1.0

    rfm_feats = compute_rfm_velocity_features(
        events_df=events_df,
        anchor_date=anchor,
        total_core_features=total_core_features,
        observation_days=observation_days,
    )
    ticket_feats = compute_support_ticket_features(tickets_df=tickets_df, anchor_date=anchor)

    merged = accts.merge(rfm_feats, on="account_id", how="left").merge(ticket_feats, on="account_id", how="left")

    # Accounts with no observed events get maximum observation recency and zero activity.
    merged["recency_days"] = merged["recency_days"].fillna(float(observation_days))
    zero_fill_cols = [
        "frequency_7d",
        "frequency_30d",
        "frequency_90d",
        "events_7d",
        "events_30d",
        "events_90d",
        "feature_velocity_7d_vs_30d",
        "feature_velocity_30d_vs_90d",
        "feature_velocity_delta_7d_30d",
        "feature_velocity_delta_30d_90d",
        "adoption_breadth_pct",
        "adoption_breadth_90d_pct",
        "adoption_curve_slope",
        "active_seats_30d",
        "support_tickets_30d",
        "support_tickets_90d",
        "avg_ticket_sla_hours",
    ]
    for col in zero_fill_cols:
        merged[col] = merged[col].fillna(0.0)

    if "seat_utilization_pct" not in accts.columns:
        seats = merged["seats_purchased"].astype(float).clip(lower=1.0) if "seats_purchased" in merged.columns else 1.0
        if "active_seats_30d" in merged.columns and (merged["active_seats_30d"] > 0).any():
            merged["seat_utilization_pct"] = (merged["active_seats_30d"] / seats).clip(0.0, 1.5)
        else:
            merged["seat_utilization_pct"] = (merged["frequency_30d"] / 30.0).clip(0.0, 1.0)

    rfm_scores = compute_rfm_scores(merged)
    for col in rfm_scores.columns:
        merged[col] = rfm_scores[col]

    merged["lifecycle_stage"] = compute_lifecycle_stage(
        merged["tenure_days"], merged["onboarding_completion_pct"]
    )
    merged["anchor_date"] = anchor
    merged["frequency_30d"] = merged["frequency_30d"].astype(int)
    merged["support_tickets_30d"] = merged["support_tickets_30d"].astype(int)
    return merged
