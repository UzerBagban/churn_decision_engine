"""Anchor-date temporal splitting to prevent data leakage."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd


def _ensure_utc_timestamp(value: pd.Timestamp | str) -> pd.Timestamp:
    """Parse a timestamp-like value into a UTC-aware pandas Timestamp."""
    ts = pd.Timestamp(value)
    if ts.tzinfo is None:
        return ts.tz_localize("UTC")
    return ts.tz_convert("UTC")


@dataclass(frozen=True)
class TemporalWindow:
    """Defines observation, buffer, and prediction horizon boundaries."""

    anchor_date: pd.Timestamp
    observation_days: int = 90
    buffer_days: int = 14
    horizon_days: int = 60

    def __post_init__(self) -> None:
        if self.observation_days <= 0:
            raise ValueError("observation_days must be > 0")
        if self.buffer_days <= 0:
            raise ValueError("buffer_days must be > 0 so obs_end < buffer_end")
        if self.horizon_days <= 0:
            raise ValueError("horizon_days must be > 0")
        object.__setattr__(self, "anchor_date", _ensure_utc_timestamp(self.anchor_date))

    @property
    def observation_start(self) -> pd.Timestamp:
        return self.anchor_date - pd.Timedelta(days=self.observation_days)

    @property
    def observation_end(self) -> pd.Timestamp:
        return self.anchor_date

    @property
    def obs_end(self) -> pd.Timestamp:
        return self.anchor_date

    @property
    def buffer_start(self) -> pd.Timestamp:
        return self.anchor_date

    @property
    def buffer_end(self) -> pd.Timestamp:
        return self.anchor_date + pd.Timedelta(days=self.buffer_days)

    @property
    def horizon_start(self) -> pd.Timestamp:
        return self.buffer_end

    @property
    def horizon_end(self) -> pd.Timestamp:
        return self.horizon_start + pd.Timedelta(days=self.horizon_days)

    def filter_observation_events(
        self,
        df: pd.DataFrame,
        time_col: str = "event_time",
        enforce_obs_start: bool = True,
    ) -> pd.DataFrame:
        """Filter records strictly to the observation window (<= anchor_date)."""
        if df.empty:
            return df.copy()
        out = df.copy()
        parsed = pd.to_datetime(out[time_col], utc=True)
        mask = parsed <= self.obs_end
        if enforce_obs_start:
            mask = mask & (parsed > self.observation_start)
        return out.loc[mask].copy()

    def label_churn_events(
        self,
        accounts_df: pd.DataFrame,
        cancellations_df: pd.DataFrame | None = None,
        account_id_col: str = "account_id",
        cancel_time_col: str = "canceled_at",
    ) -> pd.Series:
        """Compute binary churn labels strictly within (buffer_end, horizon_end]."""
        if cancellations_df is None or cancellations_df.empty:
            return pd.Series(0, index=accounts_df.index, name="churned", dtype=int)

        cancels = cancellations_df.copy()
        cancels[cancel_time_col] = pd.to_datetime(cancels[cancel_time_col], utc=True)
        in_horizon = cancels[
            (cancels[cancel_time_col] > self.horizon_start)
            & (cancels[cancel_time_col] <= self.horizon_end)
        ]
        churned_ids = set(in_horizon[account_id_col].astype(str))
        return (
            accounts_df[account_id_col]
            .astype(str)
            .isin(churned_ids)
            .astype(int)
            .rename("churned")
        )


def walk_forward_splits(
    df: pd.DataFrame,
    date_col: str = "anchor_date",
    n_splits: int = 3,
    min_train_periods: int = 2,
) -> list[tuple[pd.Index, pd.Index]]:
    """Generate expanding walk-forward temporal train/validation index splits."""
    if date_col not in df.columns:
        raise KeyError(f"Column '{date_col}' not found in DataFrame.")

    parsed_col = pd.to_datetime(df[date_col], utc=True)
    dates = sorted(parsed_col.unique())
    if len(dates) < min_train_periods + 1:
        raise ValueError("Not enough distinct anchor dates for walk-forward splitting.")

    step = max(1, (len(dates) - min_train_periods) // max(n_splits, 1))
    splits: list[tuple[pd.Index, pd.Index]] = []

    for i in range(min_train_periods, len(dates), step):
        train_cutoff = dates[i - 1]
        val_date = dates[i]
        train_idx = df.index[parsed_col <= train_cutoff]
        val_idx = df.index[parsed_col == val_date]
        if len(train_idx) > 0 and len(val_idx) > 0:
            splits.append((train_idx, val_idx))
        if len(splits) >= n_splits:
            break

    return splits


def temporal_train_cal_test_split(
    df: pd.DataFrame,
    date_col: str = "anchor_date",
    train_frac: float = 0.6,
    cal_frac: float = 0.2,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split a panel DataFrame into strictly ordered train, calibration, and test slices."""
    if date_col not in df.columns:
        raise KeyError(f"Column '{date_col}' not found in DataFrame.")
    if not (0.0 < train_frac < 1.0) or not (0.0 < cal_frac < 1.0) or (train_frac + cal_frac >= 1.0):
        raise ValueError("train_frac and cal_frac must be in (0, 1) and sum to < 1.0")

    parsed = pd.to_datetime(df[date_col], utc=True)
    dates = sorted(parsed.unique())
    if len(dates) < 3:
        raise ValueError("Need at least 3 distinct anchor dates for train/cal/test split.")

    n_dates = len(dates)
    train_end_idx = max(1, min(n_dates - 2, int(round(n_dates * train_frac))))
    cal_end_idx = max(train_end_idx + 1, min(n_dates - 1, int(round(n_dates * (train_frac + cal_frac)))))

    train_dates = set(dates[:train_end_idx])
    cal_dates = set(dates[train_end_idx:cal_end_idx])
    test_dates = set(dates[cal_end_idx:])

    train_df = df.loc[parsed.isin(train_dates)].copy()
    cal_df = df.loc[parsed.isin(cal_dates)].copy()
    test_df = df.loc[parsed.isin(test_dates)].copy()
    return train_df, cal_df, test_df
