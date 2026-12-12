"""Comprehensive tests for Workstream 1 data generation, SQLite storage, and migrations."""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pandas as pd
import pytest
from sklearn.metrics import f1_score, roc_auc_score

from src.data import (
    CANONICAL_TABLES,
    RAVENSTACK_URLS,
    AccountRecord,
    ChurnEventRecord,
    ChurnLabelRecord,
    SubscriptionRecord,
    SupportTicketRecord,
    UsageEventRecord,
    execute_write,
    fetch_ravenstack_dataset,
    generate_synthetic_accounts,
    generate_synthetic_dataset,
    get_sqlite_connection,
    get_table_counts,
    ingest_ravenstack_to_sqlite,
    init_sqlite_schema,
    load_accounts,
    load_churn_labels,
    load_support_tickets,
    load_usage_events,
    query_dataframe,
    query_sqlite,
    seed_sqlite_database,
)
from src.features.rfm_velocity import compute_rfm_velocity_features
from src.features.temporal_split import walk_forward_splits
from src.models.trainer import build_xgb_classifier


def test_deterministic_generation() -> None:
    acct_a = generate_synthetic_accounts(n_accounts=40, seed=123)
    acct_b = generate_synthetic_accounts(n_accounts=40, seed=123)
    acct_c = generate_synthetic_accounts(n_accounts=40, seed=999)
    pd.testing.assert_frame_equal(acct_a, acct_b)
    assert not acct_a.equals(acct_c)

    ds_a = generate_synthetic_dataset(n_accounts=40, n_days=95, seed=123)
    ds_b = generate_synthetic_dataset(n_accounts=40, n_days=95, seed=123)
    pd.testing.assert_frame_equal(ds_a.accounts, ds_b.accounts)
    pd.testing.assert_frame_equal(ds_a.usage_events, ds_b.usage_events)
    pd.testing.assert_frame_equal(ds_a.support_tickets, ds_b.support_tickets)
    pd.testing.assert_frame_equal(ds_a.churn_labels, ds_b.churn_labels)


def test_realistic_churn_rate_and_schema_validation() -> None:
    ds = generate_synthetic_dataset(n_accounts=150, n_days=120, seed=42)
    account_churn_rate = float((ds.accounts["status"] == "churned").mean())
    label_churn_rate = float(ds.churn_labels["churned"].mean())
    assert 0.15 <= account_churn_rate <= 0.25
    assert 0.15 <= label_churn_rate <= 0.25

    # Validate sample records against Pydantic v2 contracts
    AccountRecord(**ds.accounts.iloc[0].to_dict())
    UsageEventRecord(**ds.usage_events.iloc[0].to_dict())
    SupportTicketRecord(**ds.support_tickets.iloc[0].to_dict())
    lbl_row = ds.churn_labels.iloc[0].to_dict()
    if pd.isna(lbl_row["cancellation_date"]):
        lbl_row["cancellation_date"] = None
    if pd.isna(lbl_row["churn_reason"]):
        lbl_row["churn_reason"] = None
    ChurnLabelRecord(**lbl_row)


def test_no_post_cancellation_leakage_and_90d_history() -> None:
    ds = generate_synthetic_dataset(n_accounts=120, n_days=120, seed=7)

    # Every anchor_date has >= 90 days of prior observation history
    min_event_time = pd.to_datetime(ds.usage_events["event_time"], utc=True).min()
    min_anchor = pd.to_datetime(ds.churn_labels["anchor_date"], utc=True).min()
    assert (min_anchor - min_event_time).days >= 90

    # Strict anti-leakage: zero usage events or support tickets at or after cancellation_date
    churned_cancels = (
        ds.churn_labels[ds.churn_labels["churned"] == 1][["account_id", "cancellation_date"]]
        .drop_duplicates()
    )
    assert not churned_cancels.empty

    ev_merged = ds.usage_events.merge(churned_cancels, on="account_id", how="inner")
    ev_times = pd.to_datetime(ev_merged["event_time"], utc=True)
    cancel_times = pd.to_datetime(ev_merged["cancellation_date"], utc=True)
    assert (ev_times < cancel_times).all()

    tk_merged = ds.support_tickets.merge(churned_cancels, on="account_id", how="inner")
    if not tk_merged.empty:
        tk_times = pd.to_datetime(tk_merged["created_at"], utc=True)
        tk_cancel = pd.to_datetime(tk_merged["cancellation_date"], utc=True)
        assert (tk_times < tk_cancel).all()

    # Label boundaries strictly respect (horizon_start, horizon_end]
    positive_labels = ds.churn_labels[ds.churn_labels["churned"] == 1]
    h_start = pd.to_datetime(positive_labels["horizon_start"], utc=True)
    h_end = pd.to_datetime(positive_labels["horizon_end"], utc=True)
    c_dt = pd.to_datetime(positive_labels["cancellation_date"], utc=True)
    assert ((c_dt > h_start) & (c_dt <= h_end)).all()


def test_pre_churn_signal_supports_walk_forward_ml() -> None:
    ds = generate_synthetic_dataset(n_accounts=250, n_days=120, seed=42)

    feature_frames = []
    for anchor_str, grp in ds.churn_labels.groupby("anchor_date"):
        anchor = pd.Timestamp(anchor_str)
        ev_time = pd.to_datetime(ds.usage_events["event_time"], utc=True)
        tk_time = pd.to_datetime(ds.support_tickets["created_at"], utc=True)

        ev = ds.usage_events[ev_time <= anchor]
        tk = ds.support_tickets[tk_time <= anchor]
        rfm = compute_rfm_velocity_features(ev, anchor_date=anchor)

        ev30 = ev[pd.to_datetime(ev["event_time"], utc=True) > anchor - pd.Timedelta(days=30)]
        seat_agg = ev30.groupby("account_id")["active_seats"].mean().rename("avg_active_seats")
        onb_agg = (
            ev.sort_values("event_time")
            .groupby("account_id")["onboarding_completion_pct"]
            .last()
            .rename("onboarding_completion_pct")
        )
        tk30 = tk[pd.to_datetime(tk["created_at"], utc=True) > anchor - pd.Timedelta(days=30)]
        tk_cnt = tk30.groupby("account_id").size().rename("support_tickets_30d")
        tk_sla = tk30.groupby("account_id")["sla_hours"].mean().rename("avg_ticket_sla_hours")

        merged = grp.merge(
            ds.accounts[["account_id", "arr_usd", "seats_purchased", "tenure_days"]],
            on="account_id",
            how="left",
        )
        for series in (rfm.set_index("account_id"), seat_agg, onb_agg, tk_cnt, tk_sla):
            merged = merged.merge(series, on="account_id", how="left")

        merged["seat_utilization_pct"] = (
            merged["avg_active_seats"].fillna(0.0) / merged["seats_purchased"]
        ).clip(0.0, 1.5)
        merged["support_tickets_30d"] = merged["support_tickets_30d"].fillna(0.0)
        merged["avg_ticket_sla_hours"] = merged["avg_ticket_sla_hours"].fillna(4.0)
        merged["onboarding_completion_pct"] = merged["onboarding_completion_pct"].fillna(0.5)
        feature_frames.append(merged)

    feat_df = pd.concat(feature_frames, ignore_index=True)
    feat_cols = [
        "recency_days",
        "frequency_30d",
        "arr_usd",
        "seat_utilization_pct",
        "feature_velocity_7d_vs_30d",
        "adoption_breadth_pct",
        "support_tickets_30d",
        "avg_ticket_sla_hours",
        "onboarding_completion_pct",
        "tenure_days",
    ]
    splits = walk_forward_splits(feat_df, date_col="anchor_date", n_splits=3, min_train_periods=2)
    aucs = []
    f1s = []
    for train_idx, val_idx in splits:
        X_train = feat_df.loc[train_idx, feat_cols]
        y_train = feat_df.loc[train_idx, "churned"].to_numpy()
        X_val = feat_df.loc[val_idx, feat_cols]
        y_val = feat_df.loc[val_idx, "churned"].to_numpy()
        clf = build_xgb_classifier(y_train).fit(X_train, y_train)
        probs = clf.predict_proba(X_val)[:, 1]
        aucs.append(roc_auc_score(y_val, probs))
        f1s.append(f1_score(y_val, probs >= 0.5))

    assert min(aucs) > 0.85
    assert min(f1s) > 0.80


def test_sqlite_schema_and_idempotent_seeding(tmp_path: Path) -> None:
    db_file = tmp_path / "ws1_churn.db"
    init_sqlite_schema(db_file)
    with get_sqlite_connection(db_file) as conn:
        tables = {
            row["name"]
            for row in conn.execute("SELECT name FROM sqlite_master WHERE type='table';").fetchall()
        }
    assert set(CANONICAL_TABLES).issubset(tables)

    counts_1 = seed_sqlite_database(db_file, n_accounts=50, n_days=100, seed=42)
    counts_2 = seed_sqlite_database(db_file, n_accounts=50, n_days=100, seed=42)
    assert counts_1 == counts_2
    assert counts_1["accounts"] == 50
    assert counts_1["usage_events"] > 500
    assert counts_1["support_tickets"] > 0
    assert counts_1["churn_labels"] > 50
    assert counts_1["audit_logs"] == 1

    # Re-seeding with a smaller account count leaves zero stale leftovers
    counts_3 = seed_sqlite_database(db_file, n_accounts=20, n_days=95, seed=99)
    assert counts_3["accounts"] == 20
    assert get_table_counts(db_file)["accounts"] == 20


def test_read_only_and_parameterized_queries(tmp_path: Path) -> None:
    db_file = tmp_path / "ro_test.db"
    seed_sqlite_database(db_file, n_accounts=25, n_days=95, seed=11)

    accts = load_accounts(db_file)
    assert len(accts) == 25
    churned_accts = load_accounts(db_file, status="churned")
    assert len(churned_accts) >= 1
    assert (churned_accts["status"] == "churned").all()

    first_acct = str(accts.iloc[0]["account_id"])
    ev = load_usage_events(db_file, account_id=first_acct)
    assert not ev.empty
    assert (ev["account_id"] == first_acct).all()

    labels = load_churn_labels(db_file)
    first_anchor = str(labels.iloc[0]["anchor_date"])
    ev_bounded = load_usage_events(db_file, account_id=first_acct, end_time=first_anchor)
    assert (ev_bounded["event_time"] <= first_anchor).all()
    _ = load_support_tickets(db_file, account_id=first_acct, end_time=first_anchor)

    # Parameterized query safely handles injection payloads as literal strings
    malicious = "acct_0000' OR '1'='1"
    rows = query_sqlite(
        db_file,
        "SELECT account_id FROM accounts WHERE account_id = ?;",
        (malicious,),
        read_only=True,
    )
    assert rows == []

    df_res = query_dataframe(
        db_file,
        "SELECT account_id, arr_usd FROM accounts WHERE plan_tier = ?;",
        ("enterprise",),
        read_only=True,
    )
    assert isinstance(df_res, pd.DataFrame)

    # Read-only connections reject mutations at the SQLite engine level
    with pytest.raises(sqlite3.OperationalError):
        query_sqlite(
            db_file,
            "DELETE FROM accounts WHERE account_id = ?;",
            (first_acct,),
            read_only=True,
        )

    # Parameterized write helper works on writable connection
    inserted = execute_write(
        db_file,
        """
        INSERT INTO audit_logs (audit_id, actor, action, resource_type, resource_id, details_json, created_at)
        VALUES (?, ?, ?, ?, ?, ?, ?);
        """,
        ("audit_test_1", "tester", "verify", "account", first_acct, "{}", "2026-06-01T00:00:00+00:00"),
    )
    assert inserted == 1


def test_infra_migrations_present_and_well_formed() -> None:
    pg_sql = Path("infra/postgres/migrations/001_init_oltp.sql").read_text(encoding="utf-8")
    for table in CANONICAL_TABLES:
        assert f"CREATE TABLE IF NOT EXISTS {table}" in pg_sql

    alembic_rev = Path("infra/postgres/alembic/versions/0001_init_oltp.py").read_text(encoding="utf-8")
    assert "def upgrade()" in alembic_rev and "def downgrade()" in alembic_rev
    assert "subscriptions" in alembic_rev and "churn_events" in alembic_rev

    ch_raw = Path("infra/clickhouse/migrations/001_raw_events.sql").read_text(encoding="utf-8")
    assert "raw_usage_events" in ch_raw and "raw_churn_events" in ch_raw and "MergeTree()" in ch_raw

    ch_mv = Path("infra/clickhouse/migrations/002_rfm_velocity_mv.sql").read_text(encoding="utf-8")
    assert "AggregatingMergeTree()" in ch_mv
    assert "SummingMergeTree()" in ch_mv
    assert "account_daily_features_mv" in ch_mv


class _MockScraplingResponse:
    def __init__(self, body: bytes, status: int = 200) -> None:
        self.body = body
        self.status = status
        self.text = body.decode("utf-8")


def _sample_ravenstack_csv_map() -> dict[str, bytes]:
    return {
        RAVENSTACK_URLS["accounts"]: (
            b"account_id,account_name,industry,country,signup_date,referral_source,plan_tier,seats,is_trial,churn_flag\n"
            b"A-001,Acme EdTech,EdTech,US,2024-01-10,partner,Basic,10,False,False\n"
            b"A-002,Beta FinTech,FinTech,IN,2024-02-05,organic,Pro,25,False,True\n"
            b"A-003,Gamma DevTools,DevTools,DE,2024-03-01,ads,Enterprise,50,True,False\n"
        ),
        RAVENSTACK_URLS["subscriptions"]: (
            b"subscription_id,account_id,start_date,end_date,plan_tier,seats,mrr_amount,arr_amount,is_trial,upgrade_flag,downgrade_flag,churn_flag,billing_frequency,auto_renew_flag\n"
            b"S-101,A-001,2024-01-10,,Basic,10,500,6000,False,False,False,False,monthly,True\n"
            b"S-102,A-001,2024-04-01,,Pro,15,1000,12000,False,True,False,False,annual,True\n"
            b"S-201,A-002,2024-02-05,2024-11-15,Pro,25,1500,18000,False,False,False,True,monthly,False\n"
            b"S-301,A-003,2024-03-01,,Enterprise,50,0,0,True,False,False,False,annual,True\n"
        ),
        RAVENSTACK_URLS["feature_usage"]: (
            b"usage_id,subscription_id,usage_date,feature_name,usage_count,usage_duration_secs,error_count,is_beta_feature\n"
            b"U-1,S-101,2024-06-01,feature_1,8,420,0,False\n"
            b"U-1,S-102,2024-06-02,feature_2,12,900,1,True\n"
            b"U-2,S-201,2024-07-10,feature_5,4,150,2,False\n"
            b"U-3,S-301,2024-08-15,feature_9,20,1800,0,False\n"
        ),
        RAVENSTACK_URLS["support_tickets"]: (
            b"ticket_id,account_id,submitted_at,closed_at,resolution_time_hours,priority,first_response_time_minutes,satisfaction_score,escalation_flag\n"
            b"T-1,A-001,2024-06-15,2024-06-15 06:00:00,6.0,low,25,5.0,False\n"
            b"T-2,A-002,2024-09-20,2024-09-22 12:00:00,60.0,urgent,140,,True\n"
        ),
        RAVENSTACK_URLS["churn_events"]: (
            b"churn_event_id,account_id,churn_date,reason_code,refund_amount_usd,preceding_upgrade_flag,preceding_downgrade_flag,is_reactivation,feedback_text\n"
            b"C-1,A-002,2024-11-15,support,125.5,False,True,False,Too many unresolved tickets\n"
        ),
    }


def test_scrapling_fetch_normalization_and_schemas() -> None:
    payloads = _sample_ravenstack_csv_map()

    class _SimpleFetcher:
        """Minimal fetcher without impersonate arg to verify signature fallback."""

        def __init__(self) -> None:
            self.called_urls: list[str] = []

        def get(self, url: str, timeout: int = 30) -> _MockScraplingResponse:
            self.called_urls.append(url)
            return _MockScraplingResponse(payloads[url])

    fetcher = _SimpleFetcher()
    dataset = fetch_ravenstack_dataset(fetcher=fetcher)

    assert len(fetcher.called_urls) == 5
    assert len(dataset.accounts) == 3
    assert len(dataset.subscriptions) == 4
    assert len(dataset.usage_events) == 4
    assert dataset.usage_events["event_id"].nunique() == 4
    assert len(dataset.support_tickets) == 2
    assert len(dataset.churn_events) == 1
    assert not dataset.churn_labels.empty

    # Verify subscription -> account join and account ARR enrichment
    acct1 = dataset.accounts.set_index("account_id").loc["A-001"]
    assert acct1["plan_tier"] == "growth" or acct1["plan_tier"] == "starter"
    assert acct1["arr_usd"] == 18000.0
    assert acct1["mrr_usd"] == 1500.0
    assert acct1["billing_frequency"] == "annual"
    assert acct1["status"] == "active"

    acct2 = dataset.accounts.set_index("account_id").loc["A-002"]
    assert acct2["status"] == "churned"
    assert acct2["arr_usd"] == 18000.0

    # Verify Pydantic v2 contracts across all RavenStack tables
    for row in dataset.accounts.to_dict(orient="records"):
        AccountRecord(**row)
    for row in dataset.subscriptions.to_dict(orient="records"):
        SubscriptionRecord(**row)
    for row in dataset.usage_events.to_dict(orient="records"):
        UsageEventRecord(**row)
    for row in dataset.support_tickets.to_dict(orient="records"):
        if pd.isna(row["satisfaction_score"]):
            row["satisfaction_score"] = None
        SupportTicketRecord(**row)
    for row in dataset.churn_events.to_dict(orient="records"):
        ChurnEventRecord(**row)
    for row in dataset.churn_labels.to_dict(orient="records"):
        if pd.isna(row["cancellation_date"]):
            row["cancellation_date"] = None
        if pd.isna(row["churn_reason"]):
            row["churn_reason"] = None
        ChurnLabelRecord(**row)


def test_scrapling_ingest_idempotent_and_fk_integrity(tmp_path: Path) -> None:
    payloads = _sample_ravenstack_csv_map()

    class _ChromeFetcher:
        def __init__(self) -> None:
            self.impersonate_values: list[str | None] = []

        def get(self, url: str, timeout: int = 30, impersonate: str | None = None) -> _MockScraplingResponse:
            self.impersonate_values.append(impersonate)
            return _MockScraplingResponse(payloads[url])

    db_file = tmp_path / "ravenstack.db"
    fetcher = _ChromeFetcher()
    counts_1 = ingest_ravenstack_to_sqlite(db_file, fetcher=fetcher)
    counts_2 = ingest_ravenstack_to_sqlite(db_file, fetcher=fetcher)

    assert fetcher.impersonate_values == ["chrome"] * 10
    assert counts_1 == counts_2
    assert counts_1["accounts"] == 3
    assert counts_1["subscriptions"] == 4
    assert counts_1["usage_events"] == 4
    assert counts_1["support_tickets"] == 2
    assert counts_1["churn_events"] == 1
    assert counts_1["churn_labels"] > 0
    assert counts_1["audit_logs"] == 1

    conn = get_sqlite_connection(db_file, read_only=True)
    try:
        fk_violations = conn.execute("PRAGMA foreign_key_check;").fetchall()
        assert fk_violations == []
    finally:
        conn.close()

    # Verify synthetic seeder remains compatible on the same schema
    synth_counts = seed_sqlite_database(db_file, n_accounts=15, n_days=95, seed=7)
    assert synth_counts["accounts"] == 15
    assert synth_counts["subscriptions"] == 0
    assert synth_counts["churn_events"] == 0

