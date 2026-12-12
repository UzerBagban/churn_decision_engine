"""Scrapling-powered RavenStack B2B SaaS dataset fetcher and SQLite ingestion pipeline."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
import inspect
import io
import ipaddress
import json
from pathlib import Path
from typing import Any, Mapping
import urllib.parse

MAX_CSV_BYTES = 50 * 1024 * 1024


def _validate_dataset_url(url: str) -> None:
    """Require HTTPS and block loopback/link-local/private IP targets."""
    parsed = urllib.parse.urlparse(url)
    if parsed.scheme.lower() != "https" or not parsed.hostname:
        raise ValueError(f"Dataset URL must use https:// with a valid host: {url}")
    host = parsed.hostname.lower()
    if host == "localhost" or host.endswith(".localhost"):
        raise ValueError(f"Blocked loopback dataset host: {host}")
    try:
        ip = ipaddress.ip_address(host)
        if ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_reserved:
            raise ValueError(f"Blocked non-public dataset IP: {host}")
    except ValueError as exc:
        if "Blocked" in str(exc):
            raise

import pandas as pd
from scrapling.fetchers import Fetcher

from src.data.db import get_sqlite_connection, get_table_counts, init_sqlite_schema

RAVENSTACK_URLS: dict[str, str] = {
    "accounts": (
        "https://raw.githubusercontent.com/WizardNox/"
        "End-to-End-SaaS-Analytics-Engineering-Platform/main/data/ravenstack_accounts.csv"
    ),
    "subscriptions": (
        "https://raw.githubusercontent.com/WizardNox/"
        "End-to-End-SaaS-Analytics-Engineering-Platform/main/data/ravenstack_subscriptions.csv"
    ),
    "feature_usage": (
        "https://raw.githubusercontent.com/WizardNox/"
        "End-to-End-SaaS-Analytics-Engineering-Platform/main/data/ravenstack_feature_usage.csv"
    ),
    "support_tickets": (
        "https://raw.githubusercontent.com/WizardNox/"
        "End-to-End-SaaS-Analytics-Engineering-Platform/main/data/ravenstack_support_tickets.csv"
    ),
    "churn_events": (
        "https://raw.githubusercontent.com/WizardNox/"
        "End-to-End-SaaS-Analytics-Engineering-Platform/main/data/ravenstack_churn_events.csv"
    ),
}

PLAN_TIER_MAP: dict[str, str] = {
    "basic": "starter",
    "starter": "starter",
    "pro": "growth",
    "growth": "growth",
    "enterprise": "enterprise",
}

PRIORITY_TO_SEVERITY: dict[str, str] = {
    "low": "low",
    "medium": "medium",
    "high": "high",
    "urgent": "critical",
    "critical": "critical",
}


@dataclass(frozen=True)
class RavenStackDataset:
    """Normalized multi-table RavenStack B2B SaaS dataset."""

    accounts: pd.DataFrame
    subscriptions: pd.DataFrame
    usage_events: pd.DataFrame
    support_tickets: pd.DataFrame
    churn_events: pd.DataFrame
    churn_labels: pd.DataFrame


def _coerce_bool_series(series: pd.Series) -> pd.Series:
    """Parse boolean-like series values cleanly into Python booleans."""
    if series.dtype == bool:
        return series
    return (
        series.astype(str)
        .str.strip()
        .str.lower()
        .isin({"true", "1", "yes", "y", "t"})
    )


def _to_utc_iso(value: Any, *, default_hour: int = 0) -> str | None:
    """Normalize a date or timestamp value to an ISO-8601 UTC string."""
    if value is None or pd.isna(value):
        return None
    text = str(value).strip()
    if not text or text.lower() in {"nan", "none", "nat"}:
        return None
    ts = pd.Timestamp(text)
    if ts.tzinfo is None:
        if len(text) == 10 and default_hour > 0:
            ts = ts + pd.Timedelta(hours=default_hour)
        ts = ts.tz_localize("UTC")
    else:
        ts = ts.tz_convert("UTC")
    return ts.isoformat()


def _none_if_na(value: Any) -> Any:
    """Convert pandas NA/NaN values to Python None for SQLite insertion."""
    if value is None or pd.isna(value):
        return None
    return value


def _fetch_csv_dataframe(
    url: str,
    fetcher: Any = None,
    *,
    impersonate: str | None = "chrome",
    timeout: int = 30,
) -> pd.DataFrame:
    """Fetch a CSV over HTTP via Scrapling Fetcher.get and parse it into a DataFrame."""
    _validate_dataset_url(url)
    active_fetcher = fetcher if fetcher is not None else Fetcher
    get_fn = active_fetcher.get

    kwargs: dict[str, Any] = {"timeout": timeout}
    if impersonate is not None:
        try:
            sig = inspect.signature(get_fn)
            params = sig.parameters
            accepts_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
            if "impersonate" in params or accepts_var_kw:
                kwargs["impersonate"] = impersonate
        except (TypeError, ValueError):
            pass

    try:
        response = get_fn(url, **kwargs)
    except TypeError:
        kwargs.pop("impersonate", None)
        try:
            response = get_fn(url, **kwargs)
        except TypeError:
            response = get_fn(url)

    status = getattr(response, "status", 200)
    if status is not None and int(status) >= 400:
        raise RuntimeError(f"Failed to fetch RavenStack CSV {url}: HTTP {status}")

    body = getattr(response, "body", None)
    if isinstance(body, (bytes, bytearray)) and len(body) > 0:
        if len(body) > MAX_CSV_BYTES:
            raise ValueError(f"Dataset CSV exceeds max size ({MAX_CSV_BYTES} bytes): {url}")
        return pd.read_csv(io.BytesIO(bytes(body)))

    text = getattr(response, "text", None)
    if text is not None and str(text).strip():
        raw_text = str(text)
        if len(raw_text.encode("utf-8")) > MAX_CSV_BYTES:
            raise ValueError(f"Dataset CSV exceeds max size ({MAX_CSV_BYTES} bytes): {url}")
        return pd.read_csv(io.StringIO(raw_text))

    raise ValueError(f"Empty response payload received from {url}")


def _resolve_reference_date(
    accounts_raw: pd.DataFrame,
    subscriptions_raw: pd.DataFrame,
    usage_raw: pd.DataFrame,
    tickets_raw: pd.DataFrame,
    churn_raw: pd.DataFrame,
) -> datetime:
    """Infer deterministic UTC reference date from the latest timestamp across all tables."""
    candidates: list[pd.Timestamp] = []
    for df, col in (
        (accounts_raw, "signup_date"),
        (subscriptions_raw, "start_date"),
        (subscriptions_raw, "end_date"),
        (usage_raw, "usage_date"),
        (tickets_raw, "submitted_at"),
        (churn_raw, "churn_date"),
    ):
        if col in df.columns and not df[col].dropna().empty:
            parsed = pd.to_datetime(df[col].dropna(), utc=True, errors="coerce").dropna()
            if not parsed.empty:
                candidates.append(parsed.max())
    if not candidates:
        return datetime(2024, 12, 31, 0, 0, 0, tzinfo=timezone.utc)
    max_ts = max(candidates)
    return max_ts.to_pydatetime().astimezone(timezone.utc)


def _normalize_subscriptions(subscriptions_raw: pd.DataFrame) -> pd.DataFrame:
    """Normalize RavenStack subscriptions table."""
    df = subscriptions_raw.copy()
    df["subscription_id"] = df["subscription_id"].astype(str)
    df["account_id"] = df["account_id"].astype(str)
    df["start_date"] = df["start_date"].astype(str)
    df["end_date"] = df["end_date"].apply(lambda v: None if pd.isna(v) or not str(v).strip() else str(v).strip())
    df["plan_tier"] = df["plan_tier"].astype(str)
    df["seats"] = df["seats"].astype(int).clip(lower=1)
    df["mrr_amount"] = df["mrr_amount"].astype(float).clip(lower=0.0)
    df["arr_amount"] = df["arr_amount"].astype(float).clip(lower=0.0)
    for col in ("is_trial", "upgrade_flag", "downgrade_flag", "churn_flag", "auto_renew_flag"):
        df[col] = _coerce_bool_series(df[col]).astype(int)
    df["billing_frequency"] = df["billing_frequency"].astype(str).str.strip().str.lower()
    cols = [
        "subscription_id",
        "account_id",
        "start_date",
        "end_date",
        "plan_tier",
        "seats",
        "mrr_amount",
        "arr_amount",
        "is_trial",
        "upgrade_flag",
        "downgrade_flag",
        "churn_flag",
        "billing_frequency",
        "auto_renew_flag",
    ]
    return df[cols]


def _enrich_accounts(
    accounts_raw: pd.DataFrame,
    subscriptions_df: pd.DataFrame,
    reference_date: datetime,
) -> pd.DataFrame:
    """Enrich RavenStack accounts with MRR/ARR, billing metadata, tenure, and canonical fields."""
    df = accounts_raw.copy()
    df["account_id"] = df["account_id"].astype(str)
    df["company_name"] = df["account_name"].astype(str)
    df["industry"] = df["industry"].astype(str)
    df["country"] = df["country"].astype(str)
    df["signup_date"] = df["signup_date"].astype(str)
    df["referral_source"] = df["referral_source"].astype(str)
    df["plan_tier"] = (
        df["plan_tier"]
        .astype(str)
        .str.strip()
        .str.lower()
        .map(lambda val: PLAN_TIER_MAP.get(val, "starter"))
    )
    df["seats_purchased"] = df["seats"].astype(int).clip(lower=1)
    df["is_trial"] = _coerce_bool_series(df["is_trial"]).astype(int)
    df["churn_flag"] = _coerce_bool_series(df["churn_flag"]).astype(int)

    ref_ts = pd.Timestamp(reference_date)
    if ref_ts.tzinfo is None:
        ref_ts = ref_ts.tz_localize("UTC")
    else:
        ref_ts = ref_ts.tz_convert("UTC")

    signup_dt = pd.to_datetime(df["signup_date"], utc=True)
    df["created_at"] = signup_dt.apply(lambda ts: ts.isoformat())
    df["tenure_days"] = ((ref_ts - signup_dt).dt.total_seconds() / 86400.0).clip(lower=0.0).astype(int)
    df["status"] = df["churn_flag"].map(lambda flag: "churned" if int(flag) == 1 else "active")

    # Aggregate active subscription MRR/ARR (falling back to latest subscription if all ended).
    if not subscriptions_df.empty:
        subs_sorted = subscriptions_df.sort_values(["start_date", "subscription_id"])
        active_subs = subs_sorted[subs_sorted["end_date"].isna()]

        active_sums = active_subs.groupby("account_id")[["mrr_amount", "arr_amount"]].sum()
        latest_all = subs_sorted.groupby("account_id").last()
        latest_active = active_subs.groupby("account_id").last()

        mrr_series = df["account_id"].map(active_sums["mrr_amount"]).fillna(
            df["account_id"].map(latest_all["mrr_amount"])
        ).fillna(0.0)
        arr_series = df["account_id"].map(active_sums["arr_amount"]).fillna(
            df["account_id"].map(latest_all["arr_amount"])
        ).fillna(0.0)
        billing_series = (
            df["account_id"]
            .map(latest_active["billing_frequency"])
            .fillna(df["account_id"].map(latest_all["billing_frequency"]))
            .fillna("annual")
        )
        auto_renew_series = (
            df["account_id"]
            .map(latest_active["auto_renew_flag"])
            .fillna(df["account_id"].map(latest_all["auto_renew_flag"]))
            .fillna(1)
        )
    else:
        mrr_series = pd.Series(0.0, index=df.index)
        arr_series = pd.Series(0.0, index=df.index)
        billing_series = pd.Series("annual", index=df.index)
        auto_renew_series = pd.Series(1, index=df.index)

    df["mrr_usd"] = mrr_series.astype(float).round(2)
    df["arr_usd"] = arr_series.astype(float).round(2)
    df["billing_frequency"] = billing_series.astype(str)
    df["auto_renew_flag"] = auto_renew_series.astype(int)

    cols = [
        "account_id",
        "company_name",
        "industry",
        "country",
        "signup_date",
        "referral_source",
        "plan_tier",
        "mrr_usd",
        "arr_usd",
        "seats_purchased",
        "is_trial",
        "billing_frequency",
        "auto_renew_flag",
        "churn_flag",
        "tenure_days",
        "created_at",
        "status",
    ]
    return df[cols]


def _normalize_usage_events(
    usage_raw: pd.DataFrame,
    subscriptions_df: pd.DataFrame,
    accounts_df: pd.DataFrame,
) -> pd.DataFrame:
    """Join subscription -> account_id onto feature_usage and normalize telemetry columns."""
    if usage_raw.empty:
        return pd.DataFrame(
            columns=[
                "event_id",
                "account_id",
                "subscription_id",
                "feature_name",
                "event_time",
                "event_date",
                "session_id",
                "usage_count",
                "usage_duration_secs",
                "error_count",
                "is_beta_feature",
                "active_seats",
                "api_calls",
                "login_count",
                "onboarding_completion_pct",
            ]
        )

    sub_map = subscriptions_df[["subscription_id", "account_id"]].drop_duplicates("subscription_id")
    df = usage_raw.merge(sub_map, on="subscription_id", how="inner")
    acct_meta = accounts_df[["account_id", "seats_purchased", "signup_date"]].drop_duplicates("account_id")
    df = df.merge(acct_meta, on="account_id", how="inner")

    # Disambiguate rare duplicate usage_id hashes in RavenStack while keeping deterministic PKs.
    raw_ids = df["usage_id"].astype(str)
    dup_rank = df.groupby(raw_ids).cumcount()
    df["event_id"] = [
        uid if rank == 0 else f"{uid}__{rank + 1}"
        for uid, rank in zip(raw_ids, dup_rank)
    ]

    df["event_date"] = df["usage_date"].astype(str)
    event_dt = pd.to_datetime(df["event_date"], utc=True) + pd.Timedelta(hours=12)
    df["event_time"] = event_dt.apply(lambda ts: ts.isoformat())
    df["session_id"] = "sess_" + df["subscription_id"].astype(str) + "_" + df["event_date"]
    df["usage_count"] = df["usage_count"].astype(int).clip(lower=0)
    df["usage_duration_secs"] = df["usage_duration_secs"].astype(int).clip(lower=0)
    df["error_count"] = df["error_count"].astype(int).clip(lower=0)
    df["is_beta_feature"] = _coerce_bool_series(df["is_beta_feature"]).astype(int)

    df["api_calls"] = df["usage_count"]
    df["login_count"] = (df["usage_count"] > 0).astype(int)
    df["active_seats"] = df[["usage_count", "seats_purchased"]].min(axis=1).clip(lower=1).astype(int)

    signup_dt = pd.to_datetime(df["signup_date"], utc=True)
    days_since_signup = ((event_dt - signup_dt).dt.total_seconds() / 86400.0).clip(lower=0.0)
    df["onboarding_completion_pct"] = (days_since_signup / 60.0).clip(lower=0.2, upper=1.0).round(4)

    cols = [
        "event_id",
        "account_id",
        "subscription_id",
        "feature_name",
        "event_time",
        "event_date",
        "session_id",
        "usage_count",
        "usage_duration_secs",
        "error_count",
        "is_beta_feature",
        "active_seats",
        "api_calls",
        "login_count",
        "onboarding_completion_pct",
    ]
    return df[cols]


def _normalize_support_tickets(tickets_raw: pd.DataFrame) -> pd.DataFrame:
    """Normalize RavenStack support_tickets onto canonical schema."""
    if tickets_raw.empty:
        return pd.DataFrame(
            columns=[
                "ticket_id",
                "account_id",
                "created_at",
                "resolved_at",
                "priority",
                "severity",
                "sla_hours",
                "first_response_time_minutes",
                "satisfaction_score",
                "escalation_flag",
                "escalated",
                "status",
            ]
        )

    df = tickets_raw.copy()
    df["ticket_id"] = df["ticket_id"].astype(str)
    df["account_id"] = df["account_id"].astype(str)
    df["created_at"] = df["submitted_at"].apply(lambda v: _to_utc_iso(v, default_hour=0))
    df["resolved_at"] = df["closed_at"].apply(lambda v: _to_utc_iso(v, default_hour=12))
    df["priority"] = df["priority"].astype(str).str.strip().str.lower()
    df["severity"] = df["priority"].map(lambda p: PRIORITY_TO_SEVERITY.get(p, "medium"))
    df["sla_hours"] = df["resolution_time_hours"].astype(float).clip(lower=0.0)
    df["first_response_time_minutes"] = df["first_response_time_minutes"].astype(float).clip(lower=0.0)
    df["satisfaction_score"] = df["satisfaction_score"].apply(
        lambda v: None if pd.isna(v) else float(v)
    )
    esc = _coerce_bool_series(df["escalation_flag"]).astype(int)
    df["escalation_flag"] = esc
    df["escalated"] = esc
    df["status"] = [
        "escalated" if e == 1 else ("resolved" if r is not None else "open")
        for e, r in zip(esc, df["resolved_at"])
    ]

    cols = [
        "ticket_id",
        "account_id",
        "created_at",
        "resolved_at",
        "priority",
        "severity",
        "sla_hours",
        "first_response_time_minutes",
        "satisfaction_score",
        "escalation_flag",
        "escalated",
        "status",
    ]
    return df[cols]


def _normalize_churn_events(churn_raw: pd.DataFrame) -> pd.DataFrame:
    """Normalize RavenStack churn_events table."""
    if churn_raw.empty:
        return pd.DataFrame(
            columns=[
                "churn_event_id",
                "account_id",
                "churn_date",
                "reason_code",
                "refund_amount_usd",
                "preceding_upgrade_flag",
                "preceding_downgrade_flag",
                "is_reactivation",
                "feedback_text",
            ]
        )

    df = churn_raw.copy()
    df["churn_event_id"] = df["churn_event_id"].astype(str)
    df["account_id"] = df["account_id"].astype(str)
    df["churn_date"] = df["churn_date"].astype(str)
    df["reason_code"] = df["reason_code"].astype(str)
    df["refund_amount_usd"] = df["refund_amount_usd"].astype(float).clip(lower=0.0)
    for col in ("preceding_upgrade_flag", "preceding_downgrade_flag", "is_reactivation"):
        df[col] = _coerce_bool_series(df[col]).astype(int)
    df["feedback_text"] = df["feedback_text"].apply(
        lambda v: None if pd.isna(v) or not str(v).strip() else str(v)
    )

    cols = [
        "churn_event_id",
        "account_id",
        "churn_date",
        "reason_code",
        "refund_amount_usd",
        "preceding_upgrade_flag",
        "preceding_downgrade_flag",
        "is_reactivation",
        "feedback_text",
    ]
    return df[cols]


def _derive_churn_labels(
    accounts_df: pd.DataFrame,
    subscriptions_df: pd.DataFrame,
    churn_events_df: pd.DataFrame,
    reference_date: datetime,
    *,
    buffer_days: int = 14,
    horizon_days: int = 60,
    n_anchors: int = 5,
    anchor_step_days: int = 14,
) -> pd.DataFrame:
    """Derive point-in-time churn_labels from RavenStack churn_events and subscriptions."""
    ref_ts = pd.Timestamp(reference_date)
    if ref_ts.tzinfo is None:
        ref_ts = ref_ts.tz_localize("UTC")
    else:
        ref_ts = ref_ts.tz_convert("UTC")

    latest_anchor = ref_ts - pd.Timedelta(days=buffer_days + horizon_days)
    min_signup = pd.to_datetime(accounts_df["signup_date"], utc=True).min() if not accounts_df.empty else latest_anchor
    if latest_anchor < min_signup:
        latest_anchor = ref_ts

    anchors = [
        latest_anchor - pd.Timedelta(days=anchor_step_days * (n_anchors - 1 - idx))
        for idx in range(n_anchors)
    ]
    anchors = [a for a in anchors if a >= min_signup] or [latest_anchor]

    latest_ce_map: dict[str, tuple[pd.Timestamp, str]] = {}
    if not churn_events_df.empty:
        ce = churn_events_df.copy()
        ce["_churn_dt"] = pd.to_datetime(ce["churn_date"], utc=True)
        non_react = ce[ce["is_reactivation"] == 0]
        source_ce = non_react if not non_react.empty else ce
        for acct_id, grp in source_ce.sort_values("_churn_dt").groupby("account_id"):
            last_row = grp.iloc[-1]
            latest_ce_map[str(acct_id)] = (last_row["_churn_dt"], str(last_row["reason_code"]))

    ended_sub_map: dict[str, pd.Timestamp] = {}
    if not subscriptions_df.empty:
        ended = subscriptions_df[subscriptions_df["end_date"].notna()].copy()
        if not ended.empty:
            ended["_end_dt"] = pd.to_datetime(ended["end_date"], utc=True)
            for acct_id, grp in ended.sort_values("_end_dt").groupby("account_id"):
                ended_sub_map[str(acct_id)] = grp.iloc[-1]["_end_dt"]

    label_rows: list[dict[str, Any]] = []
    label_seq = 0
    for _, acct in accounts_df.iterrows():
        acct_id = str(acct["account_id"])
        signup_dt = pd.Timestamp(acct["signup_date"], tz="UTC")
        cancel_dt: pd.Timestamp | None = None
        churn_reason: str | None = None

        if acct_id in latest_ce_map:
            cancel_dt, churn_reason = latest_ce_map[acct_id]
        elif int(acct["churn_flag"]) == 1 and acct_id in ended_sub_map:
            cancel_dt = ended_sub_map[acct_id]
            churn_reason = "subscription_ended"

        for anchor_dt in anchors:
            if signup_dt > anchor_dt:
                continue
            horizon_start = anchor_dt + pd.Timedelta(days=buffer_days)
            horizon_end = horizon_start + pd.Timedelta(days=horizon_days)
            if cancel_dt is not None and cancel_dt <= horizon_start:
                continue

            churned = int(cancel_dt is not None and horizon_start < cancel_dt <= horizon_end)
            label_seq += 1
            label_rows.append(
                {
                    "label_id": f"lbl_rs_{label_seq:06d}",
                    "account_id": acct_id,
                    "anchor_date": anchor_dt.isoformat(),
                    "horizon_start": horizon_start.isoformat(),
                    "horizon_end": horizon_end.isoformat(),
                    "churned": churned,
                    "cancellation_date": cancel_dt.isoformat() if churned and cancel_dt is not None else None,
                    "churn_reason": churn_reason if churned else None,
                }
            )

    return pd.DataFrame(
        label_rows,
        columns=[
            "label_id",
            "account_id",
            "anchor_date",
            "horizon_start",
            "horizon_end",
            "churned",
            "cancellation_date",
            "churn_reason",
        ],
    )


def fetch_ravenstack_dataset(
    urls: Mapping[str, str] | None = None,
    fetcher: Any = None,
    *,
    impersonate: str | None = "chrome",
    timeout: int = 30,
) -> RavenStackDataset:
    """Fetch all 5 linked RavenStack CSVs via Scrapling and return a normalized dataset."""
    resolved_urls = dict(RAVENSTACK_URLS)
    if urls is not None:
        resolved_urls.update(urls)

    raw_frames = {
        key: _fetch_csv_dataframe(
            resolved_urls[key],
            fetcher=fetcher,
            impersonate=impersonate,
            timeout=timeout,
        )
        for key in ("accounts", "subscriptions", "feature_usage", "support_tickets", "churn_events")
    }

    ref_date = _resolve_reference_date(
        raw_frames["accounts"],
        raw_frames["subscriptions"],
        raw_frames["feature_usage"],
        raw_frames["support_tickets"],
        raw_frames["churn_events"],
    )
    subscriptions_df = _normalize_subscriptions(raw_frames["subscriptions"])
    accounts_df = _enrich_accounts(raw_frames["accounts"], subscriptions_df, ref_date)
    usage_events_df = _normalize_usage_events(raw_frames["feature_usage"], subscriptions_df, accounts_df)
    support_tickets_df = _normalize_support_tickets(raw_frames["support_tickets"])
    churn_events_df = _normalize_churn_events(raw_frames["churn_events"])
    churn_labels_df = _derive_churn_labels(
        accounts_df=accounts_df,
        subscriptions_df=subscriptions_df,
        churn_events_df=churn_events_df,
        reference_date=ref_date,
    )

    return RavenStackDataset(
        accounts=accounts_df,
        subscriptions=subscriptions_df,
        usage_events=usage_events_df,
        support_tickets=support_tickets_df,
        churn_events=churn_events_df,
        churn_labels=churn_labels_df,
    )


def _df_to_records(df: pd.DataFrame, columns: list[str]) -> list[tuple[Any, ...]]:
    """Convert DataFrame columns to SQLite-safe tuples with None for missing values."""
    if df.empty:
        return []
    return [
        tuple(_none_if_na(val) for val in row)
        for row in df[columns].itertuples(index=False, name=None)
    ]


def ingest_ravenstack_to_sqlite(
    db_path: Path | str,
    dataset: RavenStackDataset | None = None,
    *,
    urls: Mapping[str, str] | None = None,
    fetcher: Any = None,
    impersonate: str | None = "chrome",
    timeout: int = 30,
) -> dict[str, int]:
    """Idempotently ingest the RavenStack dataset into SQLite preserving FK integrity."""
    path = Path(db_path)
    init_sqlite_schema(path)
    resolved_dataset = (
        dataset
        if dataset is not None
        else fetch_ravenstack_dataset(
            urls=urls,
            fetcher=fetcher,
            impersonate=impersonate,
            timeout=timeout,
        )
    )

    conn = get_sqlite_connection(path, read_only=False)
    try:
        with conn:
            # Clear dependent tables in reverse foreign-key order for idempotency.
            for table in (
                "outreach_logs",
                "save_plays",
                "churn_predictions",
                "churn_labels",
                "churn_events",
                "support_tickets",
                "usage_events",
                "subscriptions",
                "accounts",
                "audit_logs",
            ):
                conn.execute(f"DELETE FROM {table};")

            account_cols = [
                "account_id",
                "company_name",
                "industry",
                "country",
                "signup_date",
                "referral_source",
                "plan_tier",
                "mrr_usd",
                "arr_usd",
                "seats_purchased",
                "is_trial",
                "billing_frequency",
                "auto_renew_flag",
                "churn_flag",
                "tenure_days",
                "created_at",
                "status",
            ]
            conn.executemany(
                f"""
                INSERT INTO accounts ({', '.join(account_cols)})
                VALUES ({', '.join('?' for _ in account_cols)});
                """,
                _df_to_records(resolved_dataset.accounts, account_cols),
            )

            sub_cols = [
                "subscription_id",
                "account_id",
                "start_date",
                "end_date",
                "plan_tier",
                "seats",
                "mrr_amount",
                "arr_amount",
                "is_trial",
                "upgrade_flag",
                "downgrade_flag",
                "churn_flag",
                "billing_frequency",
                "auto_renew_flag",
            ]
            conn.executemany(
                f"""
                INSERT INTO subscriptions ({', '.join(sub_cols)})
                VALUES ({', '.join('?' for _ in sub_cols)});
                """,
                _df_to_records(resolved_dataset.subscriptions, sub_cols),
            )

            usage_cols = [
                "event_id",
                "account_id",
                "subscription_id",
                "feature_name",
                "event_time",
                "event_date",
                "session_id",
                "usage_count",
                "usage_duration_secs",
                "error_count",
                "is_beta_feature",
                "active_seats",
                "api_calls",
                "login_count",
                "onboarding_completion_pct",
            ]
            conn.executemany(
                f"""
                INSERT INTO usage_events ({', '.join(usage_cols)})
                VALUES ({', '.join('?' for _ in usage_cols)});
                """,
                _df_to_records(resolved_dataset.usage_events, usage_cols),
            )

            ticket_cols = [
                "ticket_id",
                "account_id",
                "created_at",
                "resolved_at",
                "priority",
                "severity",
                "sla_hours",
                "first_response_time_minutes",
                "satisfaction_score",
                "escalation_flag",
                "escalated",
                "status",
            ]
            conn.executemany(
                f"""
                INSERT INTO support_tickets ({', '.join(ticket_cols)})
                VALUES ({', '.join('?' for _ in ticket_cols)});
                """,
                _df_to_records(resolved_dataset.support_tickets, ticket_cols),
            )

            churn_event_cols = [
                "churn_event_id",
                "account_id",
                "churn_date",
                "reason_code",
                "refund_amount_usd",
                "preceding_upgrade_flag",
                "preceding_downgrade_flag",
                "is_reactivation",
                "feedback_text",
            ]
            conn.executemany(
                f"""
                INSERT INTO churn_events ({', '.join(churn_event_cols)})
                VALUES ({', '.join('?' for _ in churn_event_cols)});
                """,
                _df_to_records(resolved_dataset.churn_events, churn_event_cols),
            )

            label_cols = [
                "label_id",
                "account_id",
                "anchor_date",
                "horizon_start",
                "horizon_end",
                "churned",
                "cancellation_date",
                "churn_reason",
            ]
            conn.executemany(
                f"""
                INSERT INTO churn_labels ({', '.join(label_cols)})
                VALUES ({', '.join('?' for _ in label_cols)});
                """,
                _df_to_records(resolved_dataset.churn_labels, label_cols),
            )

            conn.execute(
                """
                INSERT INTO audit_logs (
                    audit_id, actor, action, resource_type, resource_id, details_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?);
                """,
                (
                    "audit_ingest_ravenstack",
                    "scrapling_ingest",
                    "ingest_ravenstack_to_sqlite",
                    "database",
                    path.name,
                    json.dumps(
                        {
                            "accounts": int(len(resolved_dataset.accounts)),
                            "subscriptions": int(len(resolved_dataset.subscriptions)),
                            "usage_events": int(len(resolved_dataset.usage_events)),
                            "support_tickets": int(len(resolved_dataset.support_tickets)),
                            "churn_events": int(len(resolved_dataset.churn_events)),
                            "churn_labels": int(len(resolved_dataset.churn_labels)),
                        }
                    ),
                    datetime.now(timezone.utc).isoformat(),
                ),
            )
    finally:
        conn.close()

    return get_table_counts(path)
