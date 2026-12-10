"""Anchor-date temporal splitting to prevent data leakage."""

from __future__ import annotations

from dataclasses import dataclass
import pandas as pd


@dataclass(frozen=True)
class TemporalWindow:
    """Defines observation, buffer, and prediction horizon boundaries."""

    anchor_date: pd.Timestamp
    observation_days: int = 90
    buffer_days: int = 14
    horizon_days: int = 60

    @property
    def observation_start(self) -> pd.Timestamp:
        return self.anchor_date - pd.Timedelta(days=self.observation_days)

    @property
    def horizon_start(self) -> pd.Timestamp:
        return self.anchor_date + pd.Timedelta(days=self.buffer_days)

    @property
    def horizon_end(self) -> pd.Timestamp:
        return self.horizon_start + pd.Timedelta(days=self.horizon_days)


def walk_forward_splits(
    df: pd.DataFrame,
    date_col: str = "anchor_date",
    n_splits: int = 3,
    min_train_periods: int = 2,
) -> list[tuple[pd.Index, pd.Index]]:
    """Generate expanding walk-forward temporal train/validation index splits."""
    dates = sorted(pd.to_datetime(df[date_col]).unique())
    if len(dates) < min_train_periods + 1:
        raise ValueError("Not enough distinct anchor dates for walk-forward splitting.")

    step = max(1, (len(dates) - min_train_periods) // max(n_splits, 1))
    splits: list[tuple[pd.Index, pd.Index]] = []
    parsed_col = pd.to_datetime(df[date_col])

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
