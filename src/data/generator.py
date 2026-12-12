"""Synthetic B2B SaaS multi-table dataset generator and SQLite seeder."""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
import numpy as np
import pandas as pd

from src.data.db import get_sqlite_connection, get_table_counts, init_sqlite_schema

DEFAULT_REFERENCE_DATE = datetime(2026, 6, 1, 0, 0, 0, tzinfo=timezone.utc)

CORE_FEATURES: tuple[str, ...] = (
    "dashboard_view",
    "report_export",
    "api_sync",
    "team_invite",
    "alert_rule",
    "cohort_builder",
    "billing_portal",
    "sso_auth",
    "webhook_dispatch",
    "audit_export",
)

INDUSTRIES: tuple[str, ...] = ("fintech", "healthtech", "devtools", "ecommerce", "logistics")
PLAN_TIERS: tuple[str, ...] = ("starter", "growth", "enterprise")
CHURN_REASONS: tuple[str, ...] = (
    "low_adoption",
    "support_escalation",
    "seat_contraction",
    "budget_cut",
)


@dataclass(frozen=True)
class SyntheticDataset:
    """Container for deterministically generated multi-table B2B SaaS telemetry."""

    accounts: pd.DataFrame
    usage_events: pd.DataFrame
    support_tickets: pd.DataFrame
    churn_labels: pd.DataFrame


def _resolve_reference_date(reference_date: datetime | None) -> datetime:
    """Normalize reference_date to an explicit UTC-aware datetime."""
    if reference_date is None:
        return DEFAULT_REFERENCE_DATE
    if reference_date.tzinfo is None:
        return reference_date.replace(tzinfo=timezone.utc)
    return reference_date.astimezone(timezone.utc)


def _compute_anchor_dates(
    ref_date: datetime,
    buffer_days: int,
    horizon_days: int,
    n_anchors: int,
    anchor_step_days: int,
) -> list[datetime]:
    """Build ordered temporal anchor dates whose full prediction horizons fit before ref_date."""
    latest_anchor = ref_date - timedelta(days=buffer_days + horizon_days)
    return [
        latest_anchor - timedelta(days=anchor_step_days * (n_anchors - 1 - idx))
        for idx in range(n_anchors)
    ]


def _generate_account_profiles(
    n_accounts: int,
    min_tenure_days: int,
    ref_date: datetime,
    rng: np.random.Generator,
) -> tuple[list[dict[str, object]], np.ndarray, np.ndarray]:
    """Generate base B2B SaaS accounts plus latent engagement and risk propensities."""
    tiers = rng.choice(PLAN_TIERS, size=n_accounts, p=[0.45, 0.35, 0.20])
    industries = rng.choice(INDUSTRIES, size=n_accounts)
    arr_map = {"starter": (3000, 12000), "growth": (12000, 48000), "enterprise": (48000, 180000)}
    tier_risk_map = {"starter": 0.30, "growth": 0.20, "enterprise": 0.10}

    accounts_rows: list[dict[str, object]] = []
    base_engagement = np.empty(n_accounts, dtype=float)
    latent_risk = np.empty(n_accounts, dtype=float)

    low_tenure = max(min_tenure_days, 120)
    for idx in range(n_accounts):
        tier = str(tiers[idx])
        low_arr, high_arr = arr_map[tier]
        tenure = int(rng.integers(low_tenure, 1095))
        eng = float(np.clip(rng.normal(0.76, 0.11), 0.40, 0.96))
        risk = float(tier_risk_map[tier] + 0.55 * (1.0 - eng) + rng.normal(0.0, 0.08))

        base_engagement[idx] = eng
        latent_risk[idx] = risk
        accounts_rows.append(
            {
                "account_id": f"acct_{idx:04d}",
                "company_name": f"Company {idx:04d}",
                "industry": str(industries[idx]),
                "plan_tier": tier,
                "arr_usd": round(float(rng.uniform(low_arr, high_arr)), 2),
                "seats_purchased": int(rng.integers(5, 250)),
                "tenure_days": tenure,
                "created_at": (ref_date - timedelta(days=tenure)).isoformat(),
                "status": "active",
            }
        )

    return accounts_rows, base_engagement, latent_risk


def generate_synthetic_dataset(
    n_accounts: int = 300,
    n_days: int = 120,
    seed: int = 42,
    reference_date: datetime | None = None,
    observation_days: int = 90,
    buffer_days: int = 14,
    horizon_days: int = 60,
    n_anchors: int = 5,
    anchor_step_days: int = 7,
) -> SyntheticDataset:
    """Generate deterministic multi-table B2B SaaS accounts, telemetry, tickets, and churn labels."""
    if n_accounts < 1:
        raise ValueError("n_accounts must be >= 1")
    if n_days < 90:
        raise ValueError("n_days must be >= 90 to satisfy the 90-day observation window")

    rng = np.random.default_rng(seed)
    ref_date = _resolve_reference_date(reference_date)
    anchor_dates = _compute_anchor_dates(
        ref_date=ref_date,
        buffer_days=buffer_days,
        horizon_days=horizon_days,
        n_anchors=n_anchors,
        anchor_step_days=anchor_step_days,
    )
    history_start = anchor_dates[0] - timedelta(days=max(n_days, observation_days))
    total_sim_days = (ref_date - history_start).days

    accounts_rows, base_engagement, latent_risk = _generate_account_profiles(
        n_accounts=n_accounts,
        min_tenure_days=max(n_days, total_sim_days),
        ref_date=ref_date,
        rng=rng,
    )

    # Select ~22% churners weighted by latent risk so both account & label churn rates sit cleanly in 15-25%.
    target_churn_rate = float(rng.uniform(0.20, 0.24))
    n_churners = max(1, int(round(n_accounts * target_churn_rate))) if n_accounts >= 5 else 0
    weights = np.exp(3.2 * (latent_risk - np.mean(latent_risk)))
    weights = weights / np.sum(weights)
    churner_indices = (
        set(int(i) for i in rng.choice(n_accounts, size=n_churners, replace=False, p=weights))
        if n_churners > 0
        else set()
    )

    cancel_window_start = anchor_dates[1] + timedelta(days=buffer_days + 2)
    cancel_window_end = anchor_dates[-1] + timedelta(days=buffer_days + horizon_days - 2)
    cancel_span_seconds = max(int((cancel_window_end - cancel_window_start).total_seconds()), 86400)

    cancellation_dates: dict[int, datetime] = {}
    churn_reasons: dict[int, str] = {}
    for idx in sorted(churner_indices):
        offset_sec = int(rng.integers(0, cancel_span_seconds))
        cancellation_dates[idx] = cancel_window_start + timedelta(seconds=offset_sec)
        accounts_rows[idx]["status"] = "churned"
        churn_reasons[idx] = str(rng.choice(CHURN_REASONS))

    usage_rows: list[dict[str, object]] = []
    ticket_rows: list[dict[str, object]] = []
    label_rows: list[dict[str, object]] = []

    event_seq = 0
    ticket_seq = 0
    label_seq = 0

    for idx, acct in enumerate(accounts_rows):
        account_id = str(acct["account_id"])
        seats_purchased = int(acct["seats_purchased"])
        plan_tier = str(acct["plan_tier"])
        tier_api_scale = {"starter": 1.0, "growth": 1.8, "enterprise": 3.0}[plan_tier]
        cancel_dt = cancellation_dates.get(idx)
        eng = base_engagement[idx]

        # Realistic overlapping onboarding distributions + occasional non-churn dips.
        if cancel_dt is not None:
            base_onboarding = float(np.clip(rng.normal(0.50, 0.14), 0.20, 0.85))
            decay_strength = float(np.clip(rng.normal(0.68, 0.14), 0.30, 0.90))
            decay_onset_days = float(rng.uniform(75.0, 100.0))
        else:
            base_onboarding = float(np.clip(rng.normal(0.82, 0.12), 0.42, 0.99))
            decay_strength = 0.0
            decay_onset_days = 0.0

        # A small share of healthy accounts experience a temporary quiet period without churning.
        quiet_dip_start = int(rng.integers(30, max(total_sim_days - 25, 31))) if cancel_dt is None and rng.random() < 0.14 else -1

        n_acct_features = int(rng.integers(5, len(CORE_FEATURES) + 1))
        acct_features = list(rng.choice(CORE_FEATURES, size=n_acct_features, replace=False))
        decay_features = acct_features[: max(2, min(4, len(acct_features)))]

        end_dt = min(cancel_dt, ref_date) if cancel_dt is not None else ref_date
        active_span_days = max((end_dt - history_start).days, 1)

        for day_offset in range(active_span_days):
            day_dt = history_start + timedelta(days=day_offset)
            # Strict anti-leakage cutoff: never emit events at or after cancellation_date.
            if cancel_dt is not None and day_dt >= cancel_dt:
                break

            is_weekend = day_dt.weekday() >= 5
            days_to_cancel = (cancel_dt - day_dt).total_seconds() / 86400.0 if cancel_dt is not None else 9999.0

            if cancel_dt is not None and days_to_cancel <= decay_onset_days:
                decay_progress = float(
                    np.clip((decay_onset_days - days_to_cancel) / decay_onset_days, 0.0, 1.0)
                ) * decay_strength
            elif quiet_dip_start >= 0 and quiet_dip_start <= day_offset < quiet_dip_start + 21:
                decay_progress = 0.40
            else:
                decay_progress = 0.0

            p_active = eng * (0.32 if is_weekend else 0.88) * (1.0 - 0.72 * decay_progress)
            p_active = float(np.clip(p_active, 0.04, 0.94))

            progress_ratio = day_offset / max(active_span_days, 1)
            onboarding_today = float(
                np.clip(base_onboarding * (0.78 + 0.22 * progress_ratio) * (1.0 - 0.12 * decay_progress), 0.10, 1.0)
            )

            if rng.random() < p_active:
                if decay_progress > 0.35:
                    n_events = 1 if rng.random() < 0.78 else 2
                    feat_pool = decay_features
                else:
                    n_events = int(rng.integers(1, 4))
                    feat_pool = acct_features

                seat_ratio = float(
                    np.clip(
                        rng.normal(0.72 - 0.45 * decay_progress, 0.11),
                        0.05,
                        0.98,
                    )
                )
                active_seats = max(1, int(round(seats_purchased * seat_ratio)))
                api_calls = max(
                    1,
                    int(round(rng.integers(20, 95) * tier_api_scale * (1.0 - 0.78 * decay_progress))),
                )
                login_count = max(1, int(round(active_seats * rng.uniform(0.6, 1.4))))
                session_id = f"sess_{account_id}_{day_dt.strftime('%Y%m%d')}"
                chosen_features = rng.choice(feat_pool, size=n_events, replace=True)

                for ev_idx, feat_name in enumerate(chosen_features):
                    ev_time = day_dt + timedelta(
                        hours=int(rng.integers(8, 20)),
                        minutes=int(rng.integers(0, 60)),
                        seconds=ev_idx * 17,
                    )
                    if cancel_dt is not None and ev_time >= cancel_dt:
                        continue
                    event_seq += 1
                    usage_rows.append(
                        {
                            "event_id": f"evt_{event_seq:07d}",
                            "account_id": account_id,
                            "feature_name": str(feat_name),
                            "event_time": ev_time.isoformat(),
                            "event_date": ev_time.date().isoformat(),
                            "session_id": session_id,
                            "active_seats": active_seats,
                            "api_calls": api_calls,
                            "login_count": login_count,
                            "onboarding_completion_pct": round(onboarding_today, 4),
                        }
                    )

            # Support ticket generation: spike in frequency, severity, SLA, and escalation pre-churn.
            ticket_prob = 0.015 + 0.11 * decay_progress
            if rng.random() < ticket_prob:
                ticket_time = day_dt + timedelta(
                    hours=int(rng.integers(7, 19)),
                    minutes=int(rng.integers(0, 60)),
                )
                if cancel_dt is None or ticket_time < cancel_dt:
                    if decay_progress > 0.30:
                        severity = str(rng.choice(["medium", "high", "critical"], p=[0.25, 0.45, 0.30]))
                        sla_hours = round(float(rng.uniform(14.0, 48.0)), 2)
                        escalated = int(rng.random() < 0.45)
                    else:
                        severity = str(rng.choice(["low", "medium", "high"], p=[0.60, 0.32, 0.08]))
                        sla_hours = round(float(rng.uniform(1.5, 10.0)), 2)
                        escalated = int(rng.random() < 0.04)

                    resolved_time = ticket_time + timedelta(hours=sla_hours)
                    if cancel_dt is not None and resolved_time >= cancel_dt:
                        resolved_iso = None
                        ticket_status = "escalated" if escalated else "open"
                    else:
                        resolved_iso = resolved_time.isoformat()
                        ticket_status = "escalated" if escalated else "resolved"

                    ticket_seq += 1
                    ticket_rows.append(
                        {
                            "ticket_id": f"tkt_{ticket_seq:06d}",
                            "account_id": account_id,
                            "created_at": ticket_time.isoformat(),
                            "resolved_at": resolved_iso,
                            "severity": severity,
                            "sla_hours": sla_hours,
                            "escalated": escalated,
                            "status": ticket_status,
                        }
                    )

        # Anchor-date labels: only include accounts still active through the buffer boundary.
        for anchor_dt in anchor_dates:
            horizon_start = anchor_dt + timedelta(days=buffer_days)
            horizon_end = horizon_start + timedelta(days=horizon_days)
            if cancel_dt is not None and cancel_dt <= horizon_start:
                continue

            churned = int(cancel_dt is not None and horizon_start < cancel_dt <= horizon_end)
            label_seq += 1
            label_rows.append(
                {
                    "label_id": f"lbl_{label_seq:06d}",
                    "account_id": account_id,
                    "anchor_date": anchor_dt.isoformat(),
                    "horizon_start": horizon_start.isoformat(),
                    "horizon_end": horizon_end.isoformat(),
                    "churned": churned,
                    "cancellation_date": cancel_dt.isoformat() if churned and cancel_dt is not None else None,
                    "churn_reason": churn_reasons[idx] if churned else None,
                }
            )

    accounts_df = pd.DataFrame(accounts_rows)
    usage_df = pd.DataFrame(usage_rows)
    tickets_df = pd.DataFrame(ticket_rows)
    labels_df = pd.DataFrame(label_rows)
    return SyntheticDataset(
        accounts=accounts_df,
        usage_events=usage_df,
        support_tickets=tickets_df,
        churn_labels=labels_df,
    )


def generate_synthetic_accounts(
    n_accounts: int = 200,
    seed: int = 42,
    reference_date: datetime | None = None,
) -> pd.DataFrame:
    """Generate synthetic B2B SaaS account records with realistic ARR, tier, and churn status."""
    if n_accounts < 1:
        raise ValueError("n_accounts must be >= 1")
    rng = np.random.default_rng(seed)
    ref_date = _resolve_reference_date(reference_date)
    accounts_rows, _, latent_risk = _generate_account_profiles(
        n_accounts=n_accounts,
        min_tenure_days=120,
        ref_date=ref_date,
        rng=rng,
    )
    target_churn_rate = float(rng.uniform(0.19, 0.23))
    n_churners = max(1, int(round(n_accounts * target_churn_rate))) if n_accounts >= 5 else 0
    if n_churners > 0:
        weights = np.exp(4.0 * (latent_risk - np.mean(latent_risk)))
        weights = weights / np.sum(weights)
        for idx in rng.choice(n_accounts, size=n_churners, replace=False, p=weights):
            accounts_rows[int(idx)]["status"] = "churned"
    return pd.DataFrame(accounts_rows)


def seed_sqlite_database(
    db_path: Path | str,
    n_accounts: int = 300,
    n_days: int = 120,
    seed: int = 42,
) -> dict[str, int]:
    """Idempotently initialize SQLite schema and populate synthetic multi-table telemetry."""
    path = Path(db_path)
    init_sqlite_schema(path)
    dataset = generate_synthetic_dataset(n_accounts=n_accounts, n_days=n_days, seed=seed)

    conn = get_sqlite_connection(path, read_only=False)
    try:
        with conn:
            # Clear dependent tables in reverse foreign-key order so repeated runs leave no stale rows.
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

            conn.executemany(
                """
                INSERT INTO accounts (
                    account_id, company_name, industry, plan_tier, arr_usd,
                    seats_purchased, tenure_days, created_at, status
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?);
                """,
                list(
                    dataset.accounts[
                        [
                            "account_id",
                            "company_name",
                            "industry",
                            "plan_tier",
                            "arr_usd",
                            "seats_purchased",
                            "tenure_days",
                            "created_at",
                            "status",
                        ]
                    ].itertuples(index=False, name=None)
                ),
            )

            if not dataset.usage_events.empty:
                conn.executemany(
                    """
                    INSERT INTO usage_events (
                        event_id, account_id, feature_name, event_time, event_date,
                        session_id, active_seats, api_calls, login_count, onboarding_completion_pct
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
                    """,
                    list(
                        dataset.usage_events[
                            [
                                "event_id",
                                "account_id",
                                "feature_name",
                                "event_time",
                                "event_date",
                                "session_id",
                                "active_seats",
                                "api_calls",
                                "login_count",
                                "onboarding_completion_pct",
                            ]
                        ].itertuples(index=False, name=None)
                    ),
                )

            if not dataset.support_tickets.empty:
                conn.executemany(
                    """
                    INSERT INTO support_tickets (
                        ticket_id, account_id, created_at, resolved_at,
                        severity, sla_hours, escalated, status
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?);
                    """,
                    list(
                        dataset.support_tickets[
                            [
                                "ticket_id",
                                "account_id",
                                "created_at",
                                "resolved_at",
                                "severity",
                                "sla_hours",
                                "escalated",
                                "status",
                            ]
                        ].itertuples(index=False, name=None)
                    ),
                )

            if not dataset.churn_labels.empty:
                conn.executemany(
                    """
                    INSERT INTO churn_labels (
                        label_id, account_id, anchor_date, horizon_start, horizon_end,
                        churned, cancellation_date, churn_reason
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?);
                    """,
                    list(
                        dataset.churn_labels[
                            [
                                "label_id",
                                "account_id",
                                "anchor_date",
                                "horizon_start",
                                "horizon_end",
                                "churned",
                                "cancellation_date",
                                "churn_reason",
                            ]
                        ].itertuples(index=False, name=None)
                    ),
                )

            conn.execute(
                """
                INSERT INTO audit_logs (
                    audit_id, actor, action, resource_type, resource_id, details_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?);
                """,
                (
                    f"audit_seed_{seed}",
                    "system",
                    "seed_sqlite_database",
                    "database",
                    path.name,
                    json.dumps(
                        {
                            "n_accounts": n_accounts,
                            "n_days": n_days,
                            "seed": seed,
                            "usage_events": int(len(dataset.usage_events)),
                            "support_tickets": int(len(dataset.support_tickets)),
                            "churn_labels": int(len(dataset.churn_labels)),
                        }
                    ),
                    DEFAULT_REFERENCE_DATE.isoformat(),
                ),
            )
    finally:
        conn.close()

    return get_table_counts(path)
