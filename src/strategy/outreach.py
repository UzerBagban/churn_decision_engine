"""Multi-channel outreach dispatch adapters (Email, In-App, Slack, CSM Task) and outcome tracking."""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any, Literal, Mapping, Sequence
import uuid

from src.data.db import get_sqlite_connection, init_sqlite_schema, query_sqlite
from src.strategy.save_engine import SavePlayRecommendation

SUPPORTED_CHANNELS: tuple[str, ...] = ("email", "in_app", "slack", "csm_task")

CHANNEL_ALIASES: dict[str, tuple[str, ...]] = {
    "email": ("email",),
    "in_app": ("in_app",),
    "slack": ("slack",),
    "csm_task": ("csm_task",),
    "csm_call": ("csm_task",),
    "phone": ("csm_task",),
    "phone_and_slack": ("csm_task", "slack"),
    "in_app_and_email": ("in_app", "email"),
    "phone_and_email": ("csm_task", "email"),
}


def resolve_channels(channel: str) -> list[str]:
    """Normalize a single or composite channel spec into canonical adapter names."""
    normalized = channel.strip().lower()
    if normalized in CHANNEL_ALIASES:
        return list(CHANNEL_ALIASES[normalized])
    parts = [p.strip() for p in normalized.split("_and_") if p.strip()]
    resolved: list[str] = []
    for part in parts:
        for ch in CHANNEL_ALIASES.get(part, (part,)):
            if ch in SUPPORTED_CHANNELS and ch not in resolved:
                resolved.append(ch)
    return resolved or ["email"]


def _build_channel_payload(
    channel: str,
    account_id: str,
    playbook_name: str,
    message: str | None = None,
    metadata: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Build deterministic channel-specific delivery payload without external network I/O."""
    meta = dict(metadata or {})
    body = message or f"Retention playbook '{playbook_name}' triggered for account {account_id}."

    if channel == "email":
        return {
            "adapter": "email",
            "subject": f"[{playbook_name}] Recommended retention check-in for {account_id}",
            "recipient_account_id": account_id,
            "body_preview": body,
            "template_id": "retention_playbook_v1",
        }
    if channel == "in_app":
        return {
            "adapter": "in_app",
            "placement": "dashboard_banner",
            "account_id": account_id,
            "headline": playbook_name,
            "cta_label": "Schedule Guided Walkthrough",
            "body": body,
        }
    if channel == "slack":
        return {
            "adapter": "slack",
            "slack_channel": str(meta.get("slack_channel", "#retention-alerts")),
            "account_id": account_id,
            "headline": f":rotating_light: {playbook_name} ({account_id})",
            "text": body,
        }
    return {
        "adapter": "csm_task",
        "assignee_queue": str(meta.get("csm_queue", "enterprise-csm")),
        "account_id": account_id,
        "task_title": f"{playbook_name} — {account_id}",
        "priority": str(meta.get("priority", "high")),
        "due_within_hours": int(meta.get("due_within_hours", 24)),
        "notes": body,
    }


def dispatch_outreach(
    account_id: str,
    playbook_name: str,
    channel: str,
    *,
    play_id: str | None = None,
    db_path: Path | str | None = None,
    status: Literal["queued", "sent", "delivered"] = "sent",
    metadata: dict[str, Any] | None = None,
    message: str | None = None,
) -> dict[str, Any]:
    """Dispatch multi-channel retention outreach and optionally persist to SQLite."""
    outreach_id = f"out_{uuid.uuid4().hex[:12]}"
    dispatched_at = datetime.now(timezone.utc).isoformat()
    resolved_channels = resolve_channels(channel)
    channel_payloads = {
        ch: _build_channel_payload(
            channel=ch,
            account_id=account_id,
            playbook_name=playbook_name,
            message=message,
            metadata=metadata,
        )
        for ch in resolved_channels
    }

    receipt_metadata = {
        **(metadata or {}),
        "resolved_channels": resolved_channels,
        "channel_payloads": channel_payloads,
    }

    if db_path is not None:
        init_sqlite_schema(db_path)
        conn = get_sqlite_connection(db_path, read_only=False)
        try:
            with conn:
                conn.execute(
                    """
                    INSERT INTO outreach_logs (
                        outreach_id, play_id, account_id, channel, playbook_name,
                        status, dispatched_at, response_at, metadata_json
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?);
                    """,
                    (
                        outreach_id,
                        play_id,
                        account_id,
                        channel,
                        playbook_name,
                        status,
                        dispatched_at,
                        None,
                        json.dumps(receipt_metadata),
                    ),
                )
                if play_id is not None:
                    conn.execute(
                        """
                        UPDATE save_plays
                        SET status = 'dispatched', updated_at = ?
                        WHERE play_id = ?;
                        """,
                        (dispatched_at, play_id),
                    )
                conn.execute(
                    """
                    INSERT INTO audit_logs (
                        audit_id, actor, action, resource_type, resource_id, details_json, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?);
                    """,
                    (
                        f"aud_{uuid.uuid4().hex[:12]}",
                        "strategy_engine",
                        "dispatch_outreach",
                        "outreach_log",
                        outreach_id,
                        json.dumps(
                            {
                                "account_id": account_id,
                                "play_id": play_id,
                                "channel": channel,
                                "resolved_channels": resolved_channels,
                                "status": status,
                            }
                        ),
                        dispatched_at,
                    ),
                )
        finally:
            conn.close()

    return {
        "outreach_id": outreach_id,
        "play_id": play_id,
        "account_id": account_id,
        "playbook_name": playbook_name,
        "channel": channel,
        "resolved_channels": resolved_channels,
        "channel_payloads": channel_payloads,
        "status": status,
        "dispatched_at": dispatched_at,
    }


def dispatch_batch_outreach(
    db_path: Path | str,
    recommendations: Sequence[SavePlayRecommendation],
    *,
    play_ids: Mapping[str, str] | None = None,
) -> list[dict[str, Any]]:
    """Dispatch outreach across a prioritized list of SavePlayRecommendation items."""
    receipts: list[dict[str, Any]] = []
    for rec in recommendations:
        receipt = dispatch_outreach(
            account_id=rec.account_id,
            playbook_name=rec.playbook_name,
            channel=rec.channel,
            play_id=play_ids.get(rec.account_id) if play_ids else None,
            db_path=db_path,
            metadata={
                "priority_rank": rec.priority_rank,
                "expected_save_value": rec.expected_save_value,
                "top_driver": rec.top_driver,
            },
            message=rec.rationale or None,
        )
        receipts.append(receipt)
    return receipts


def record_outreach_outcome(
    db_path: Path | str,
    outreach_id: str,
    outreach_status: Literal["delivered", "responded", "failed"],
    *,
    play_outcome: Literal["saved", "churned"] | None = None,
    notes: str | None = None,
) -> dict[str, Any]:
    """Record delivery/response feedback on an outreach log and update linked save_play outcome."""
    now_iso = datetime.now(timezone.utc).isoformat()
    conn = get_sqlite_connection(db_path, read_only=False)
    try:
        row = conn.execute(
            "SELECT outreach_id, play_id, account_id, metadata_json FROM outreach_logs WHERE outreach_id = ?;",
            (outreach_id,),
        ).fetchone()
        if row is None:
            raise KeyError(f"Outreach log not found: {outreach_id}")

        existing_meta = json.loads(row["metadata_json"]) if row["metadata_json"] else {}
        if notes:
            existing_meta["outcome_notes"] = notes
        if play_outcome:
            existing_meta["play_outcome"] = play_outcome
        existing_meta["outcome_recorded_at"] = now_iso

        response_at = now_iso if outreach_status == "responded" else None
        with conn:
            conn.execute(
                """
                UPDATE outreach_logs
                SET status = ?, response_at = COALESCE(?, response_at), metadata_json = ?
                WHERE outreach_id = ?;
                """,
                (outreach_status, response_at, json.dumps(existing_meta), outreach_id),
            )
            play_id = row["play_id"]
            if play_id is not None and play_outcome is not None:
                conn.execute(
                    """
                    UPDATE save_plays
                    SET status = ?, updated_at = ?
                    WHERE play_id = ?;
                    """,
                    (play_outcome, now_iso, play_id),
                )
            conn.execute(
                """
                INSERT INTO audit_logs (
                    audit_id, actor, action, resource_type, resource_id, details_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?);
                """,
                (
                    f"aud_{uuid.uuid4().hex[:12]}",
                    "strategy_feedback",
                    "record_outreach_outcome",
                    "outreach_log",
                    outreach_id,
                    json.dumps(
                        {
                            "outreach_status": outreach_status,
                            "play_id": play_id,
                            "play_outcome": play_outcome,
                            "notes": notes,
                        }
                    ),
                    now_iso,
                ),
            )
    finally:
        conn.close()

    return {
        "outreach_id": outreach_id,
        "play_id": row["play_id"],
        "account_id": row["account_id"],
        "outreach_status": outreach_status,
        "play_outcome": play_outcome,
        "updated_at": now_iso,
    }


def list_outreach_logs(
    db_path: Path | str,
    account_id: str | None = None,
    limit: int = 100,
) -> list[dict[str, Any]]:
    """Query persisted outreach logs ordered by most recent dispatch."""
    if account_id is not None:
        return query_sqlite(
            db_path,
            """
            SELECT * FROM outreach_logs
            WHERE account_id = ?
            ORDER BY dispatched_at DESC
            LIMIT ?;
            """,
            (account_id, limit),
            read_only=True,
        )
    return query_sqlite(
        db_path,
        "SELECT * FROM outreach_logs ORDER BY dispatched_at DESC LIMIT ?;",
        (limit,),
        read_only=True,
    )


def list_save_plays(
    db_path: Path | str,
    account_id: str | None = None,
    status: str | None = None,
    limit: int = 100,
) -> list[dict[str, Any]]:
    """Query persisted save_plays ordered by expected_save_value descending."""
    clauses: list[str] = []
    params: list[Any] = []
    if account_id is not None:
        clauses.append("account_id = ?")
        params.append(account_id)
    if status is not None:
        clauses.append("status = ?")
        params.append(status)
    where_sql = f" WHERE {' AND '.join(clauses)}" if clauses else ""
    params.append(limit)
    return query_sqlite(
        db_path,
        f"SELECT * FROM save_plays{where_sql} ORDER BY expected_save_value DESC LIMIT ?;",
        params,
        read_only=True,
    )
