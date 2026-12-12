"""Multi-channel outreach dispatch adapters (Email, In-App, Slack, CSM Task, Webhook) and outcome tracking."""

from __future__ import annotations

from datetime import datetime, timezone
from email.message import EmailMessage
from email.utils import parseaddr
import hashlib
import hmac
import inspect
import ipaddress
import json
import os
from pathlib import Path
import re
import smtplib
import ssl
from typing import Any, Literal, Mapping, Sequence
import urllib.parse
import uuid

import httpx

import src.config  # noqa: F401 - ensure .env is loaded for adapter env vars
from src.data.db import get_sqlite_connection, init_sqlite_schema, query_sqlite
from src.strategy.save_engine import SavePlayRecommendation

SUPPORTED_CHANNELS: tuple[str, ...] = ("email", "in_app", "slack", "csm_task", "webhook")

CHANNEL_ALIASES: dict[str, tuple[str, ...]] = {
    "email": ("email",),
    "in_app": ("in_app",),
    "slack": ("slack",),
    "csm_task": ("csm_task",),
    "webhook": ("webhook",),
    "csm_call": ("csm_task",),
    "phone": ("csm_task",),
    "phone_and_slack": ("csm_task", "slack"),
    "in_app_and_email": ("in_app", "email"),
    "phone_and_email": ("csm_task", "email"),
}

DEFAULT_HTTP_TIMEOUT_SECONDS: float = 10.0
_TRUTHY_ENV_VALUES: frozenset[str] = frozenset({"1", "true", "yes", "on"})
_FALSY_ENV_VALUES: frozenset[str] = frozenset({"0", "false", "no", "off"})

_URL_RE = re.compile(r"(?i)\b(?:https?|wss?|smtps?|smtp)://[^\s'\"<>\]\)]+")
_SLACK_PATH_RE = re.compile(r"/services/[A-Za-z0-9_-]+/[A-Za-z0-9_-]+/[A-Za-z0-9_-]+")
_AUTH_HEADER_RE = re.compile(r"(?i)\b(Bearer|Basic)\s+[A-Za-z0-9._~+/=-]+")
_KV_SECRET_RE = re.compile(
    r"(?i)\b(password|passwd|pwd|secret|token|api_key|apikey|client_secret|authorization)\s*([=:])\s*([^\s,;'\"]+)"
)


class OutreachDeliveryError(RuntimeError):
    """Raised when a live outreach delivery fails and raise_on_error=True."""


def sanitize_error_message(error: BaseException | str, secrets: Sequence[str] = ()) -> str:
    """Return a bounded, secret-free error summary safe for persistence in outreach_logs."""
    raw = f"{type(error).__name__}: {error}" if isinstance(error, BaseException) else str(error)

    candidates: list[str] = []
    for secret in secrets:
        if secret:
            candidates.append(secret)
            encoded = urllib.parse.quote(secret, safe="")
            if encoded and encoded != secret:
                candidates.append(encoded)
    for secret in sorted(set(candidates), key=len, reverse=True):
        raw = raw.replace(secret, "[REDACTED]")

    raw = _URL_RE.sub("[REDACTED_URL]", raw)
    raw = _SLACK_PATH_RE.sub("[REDACTED_SLACK_PATH]", raw)
    raw = _AUTH_HEADER_RE.sub(r"\1 [REDACTED]", raw)
    raw = _KV_SECRET_RE.sub(r"\1\2[REDACTED]", raw)
    if len(raw) > 500:
        return raw[:497] + "..."
    return raw


def _resolve_setting(
    explicit: str | None,
    config: Any | None,
    attr_name: str,
    env_name: str,
    default: str = "",
) -> str:
    if explicit is not None:
        return str(explicit).strip()
    if config is not None:
        if isinstance(config, Mapping):
            val = config.get(attr_name)
            if val not in (None, ""):
                return str(val).strip()
        elif hasattr(config, attr_name):
            val = getattr(config, attr_name)
            if val not in (None, ""):
                return str(val).strip()
    return os.getenv(env_name, default).strip()


def _parse_optional_bool(value: str) -> bool | None:
    normalized = value.strip().lower()
    if normalized in _TRUTHY_ENV_VALUES:
        return True
    if normalized in _FALSY_ENV_VALUES:
        return False
    return None


def _is_live_mode(live: bool | None, config: Any | None = None) -> bool:
    if live is not None:
        return bool(live)
    raw = _resolve_setting(None, config, "outreach_live", "OUTREACH_LIVE")
    parsed = _parse_optional_bool(raw)
    return bool(parsed) if parsed is not None else False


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
    if channel == "webhook":
        return {
            "adapter": "webhook",
            "account_id": account_id,
            "playbook_name": playbook_name,
            "message": body,
            "metadata": meta,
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


def _validate_webhook_url(url: str) -> None:
    """Require HTTPS and block loopback/link-local/private IP webhook targets."""
    parsed = urllib.parse.urlparse(url)
    if parsed.scheme.lower() != "https" or not parsed.hostname:
        raise ValueError("Webhook URL must use https:// with a valid host")
    host = parsed.hostname.lower()
    if host == "localhost" or host.endswith(".localhost"):
        raise ValueError("Blocked loopback webhook host")
    try:
        ip = ipaddress.ip_address(host)
        if ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_reserved:
            raise ValueError("Blocked non-public webhook IP")
    except ValueError as exc:
        if "Blocked" in str(exc):
            raise


def _sanitize_header_text(value: str) -> str:
    """Reject CR/LF characters to prevent email header injection."""
    if "\r" in value or "\n" in value:
        raise ValueError("Header value contains disallowed newline characters")
    return value


def _validate_single_email(address: str, *, require_at: bool = True) -> str:
    """Validate that address is a single email without header injection or multiple recipients."""
    cleaned = _sanitize_header_text(address.strip())
    if "," in cleaned or ";" in cleaned:
        raise ValueError("Multiple email recipients are not allowed")
    if not require_at and "@" not in cleaned:
        if not cleaned or " " in cleaned:
            raise ValueError(f"Invalid sender address: {address}")
        return cleaned
    _, parsed_addr = parseaddr(cleaned)
    if not parsed_addr or "@" not in parsed_addr or any(c in parsed_addr for c in (",", ";", " ")):
        raise ValueError(f"Invalid email address: {address}")
    return parsed_addr


def send_slack_outreach(
    account_id: str,
    playbook_name: str,
    payload: Mapping[str, Any],
    *,
    outreach_id: str | None = None,
    live: bool = True,
    slack_webhook_url: str | None = None,
    timeout: float = DEFAULT_HTTP_TIMEOUT_SECONDS,
    raise_on_error: bool = False,
    config: Any | None = None,
) -> dict[str, Any]:
    """Deliver a Slack Block Kit/text outreach notification via incoming webhook."""
    webhook_url = _resolve_setting(slack_webhook_url, config, "slack_webhook_url", "SLACK_WEBHOOK_URL")
    slack_channel = str(payload.get("slack_channel", "#retention-alerts"))

    if not live or not webhook_url:
        return {
            "channel": "slack",
            "adapter": "slack_webhook",
            "mode": "dry_run",
            "status": "dry_run",
            "target": slack_channel,
        }

    headline = str(payload.get("headline", f"{playbook_name} ({account_id})"))
    text = str(payload.get("text", f"Retention playbook '{playbook_name}' triggered for account {account_id}."))
    slack_body: dict[str, Any] = {
        "text": f"{headline}: {text}",
        "blocks": [
            {
                "type": "header",
                "text": {"type": "plain_text", "text": headline[:150]},
            },
            {
                "type": "section",
                "text": {"type": "mrkdwn", "text": text},
                "fields": [
                    {"type": "mrkdwn", "text": f"*Account:*\n`{account_id}`"},
                    {"type": "mrkdwn", "text": f"*Channel:*\n{slack_channel}"},
                ],
            },
        ],
    }
    if outreach_id:
        slack_body["blocks"].append(
            {
                "type": "context",
                "elements": [{"type": "mrkdwn", "text": f"Outreach ID: `{outreach_id}`"}],
            }
        )

    try:
        _validate_webhook_url(webhook_url)
        response = httpx.post(webhook_url, json=slack_body, timeout=timeout)
        response.raise_for_status()
        return {
            "channel": "slack",
            "adapter": "slack_webhook",
            "mode": "live",
            "status": "sent",
            "status_code": int(response.status_code),
            "target": slack_channel,
        }
    except Exception as exc:
        sanitized = sanitize_error_message(exc, secrets=(webhook_url,))
        if raise_on_error:
            raise OutreachDeliveryError(sanitized) from None
        return {
            "channel": "slack",
            "adapter": "slack_webhook",
            "mode": "live",
            "status": "failed",
            "target": slack_channel,
            "error": sanitized,
        }


def send_webhook_outreach(
    channel: str,
    account_id: str,
    playbook_name: str,
    payload: Mapping[str, Any],
    *,
    outreach_id: str | None = None,
    play_id: str | None = None,
    dispatched_at: str | None = None,
    metadata: Mapping[str, Any] | None = None,
    live: bool = True,
    webhook_url: str | None = None,
    webhook_secret: str | None = None,
    cf_access_client_id: str | None = None,
    cf_access_client_secret: str | None = None,
    timeout: float = DEFAULT_HTTP_TIMEOUT_SECONDS,
    raise_on_error: bool = False,
    config: Any | None = None,
) -> dict[str, Any]:
    """Deliver in_app, csm_task, or generic outreach payloads via HTTP webhook."""
    url = _resolve_setting(webhook_url, config, "outreach_webhook_url", "OUTREACH_WEBHOOK_URL")
    secret = _resolve_setting(webhook_secret, config, "outreach_webhook_secret", "OUTREACH_WEBHOOK_SECRET")
    cf_id = _resolve_setting(cf_access_client_id, config, "cf_access_client_id", "CF_ACCESS_CLIENT_ID")
    cf_secret = _resolve_setting(
        cf_access_client_secret, config, "cf_access_client_secret", "CF_ACCESS_CLIENT_SECRET"
    )

    if not live or not url:
        return {
            "channel": channel,
            "adapter": "webhook",
            "mode": "dry_run",
            "status": "dry_run",
            "target": channel,
        }

    body: dict[str, Any] = {
        "outreach_id": outreach_id,
        "play_id": play_id,
        "account_id": account_id,
        "playbook_name": playbook_name,
        "channel": channel,
        "dispatched_at": dispatched_at or datetime.now(timezone.utc).isoformat(),
        "payload": dict(payload),
    }
    if metadata:
        body["metadata"] = dict(metadata)

    headers: dict[str, str] = {"Content-Type": "application/json"}
    if secret:
        # Match httpx.post(json=...) compact UTF-8 encoding so HMAC verifies against raw bytes.
        raw_bytes = json.dumps(
            body, ensure_ascii=False, separators=(",", ":"), allow_nan=False
        ).encode("utf-8")
        signature = hmac.new(secret.encode("utf-8"), raw_bytes, hashlib.sha256).hexdigest()
        headers["Authorization"] = f"Bearer {secret}"
        headers["X-Outreach-Signature"] = f"sha256={signature}"
    if cf_id and cf_secret:
        headers["CF-Access-Client-Id"] = cf_id
        headers["CF-Access-Client-Secret"] = cf_secret

    try:
        _validate_webhook_url(url)
        response = httpx.post(url, json=body, headers=headers, timeout=timeout)
        response.raise_for_status()
        return {
            "channel": channel,
            "adapter": "webhook",
            "mode": "live",
            "status": "sent",
            "status_code": int(response.status_code),
            "target": "outreach_webhook",
            "signed": bool(secret),
            "cf_access": bool(cf_id and cf_secret),
        }
    except Exception as exc:
        sanitized = sanitize_error_message(exc, secrets=(url, secret, cf_id, cf_secret))
        if raise_on_error:
            raise OutreachDeliveryError(sanitized) from None
        return {
            "channel": channel,
            "adapter": "webhook",
            "mode": "live",
            "status": "failed",
            "target": "outreach_webhook",
            "error": sanitized,
        }


def send_email_outreach(
    account_id: str,
    playbook_name: str,
    payload: Mapping[str, Any],
    *,
    email_to: str | None = None,
    metadata: Mapping[str, Any] | None = None,
    live: bool = True,
    smtp_host: str | None = None,
    smtp_port: int | None = None,
    smtp_user: str | None = None,
    smtp_password: str | None = None,
    smtp_from: str | None = None,
    smtp_use_tls: bool | None = None,
    timeout: float = DEFAULT_HTTP_TIMEOUT_SECONDS,
    raise_on_error: bool = False,
    config: Any | None = None,
) -> dict[str, Any]:
    """Deliver email outreach via smtplib.SMTP when SMTP_HOST and recipient are configured."""
    host = _resolve_setting(smtp_host, config, "smtp_host", "SMTP_HOST")
    port_raw = _resolve_setting(
        str(smtp_port) if smtp_port is not None else None, config, "smtp_port", "SMTP_PORT", "587"
    )
    user = _resolve_setting(smtp_user, config, "smtp_user", "SMTP_USER")
    password = _resolve_setting(smtp_password, config, "smtp_password", "SMTP_PASSWORD")
    sender = _resolve_setting(smtp_from, config, "smtp_from", "SMTP_FROM") or user or "noreply@churn-engine.local"

    meta = metadata or {}
    recipient = (
        (email_to or "").strip()
        or str(meta.get("email_to") or "").strip()
        or str(meta.get("recipient_email") or "").strip()
        or _resolve_setting(None, config, "outreach_default_email_to", "OUTREACH_DEFAULT_EMAIL_TO")
    )

    if not live or not host or not recipient:
        return {
            "channel": "email",
            "adapter": "smtp",
            "mode": "dry_run",
            "status": "dry_run",
            "target": recipient or account_id,
        }

    try:
        port = int(port_raw) if port_raw else 587
    except ValueError as exc:
        sanitized = sanitize_error_message(exc, secrets=(password,))
        if raise_on_error:
            raise OutreachDeliveryError(sanitized) from None
        return {
            "channel": "email",
            "adapter": "smtp",
            "mode": "live",
            "status": "failed",
            "target": recipient,
            "smtp_host": host,
            "error": sanitized,
        }

    if smtp_use_tls is not None:
        use_tls = bool(smtp_use_tls)
    else:
        tls_env = _resolve_setting(None, config, "smtp_use_tls", "SMTP_USE_TLS")
        parsed_tls = _parse_optional_bool(tls_env)
        use_tls = parsed_tls if parsed_tls is not None else (port == 587)

    try:
        clean_subject = _sanitize_header_text(
            str(payload.get("subject", f"[{playbook_name}] Recommended retention check-in for {account_id}"))
        )
        clean_sender = _validate_single_email(sender, require_at=(sender != user))
        clean_recipient = _validate_single_email(recipient, require_at=True)

        msg = EmailMessage()
        msg["Subject"] = clean_subject
        msg["From"] = clean_sender
        msg["To"] = clean_recipient
        msg.set_content(str(payload.get("body_preview", "")))

        if (user and password) and not use_tls:
            raise ValueError("SMTP authentication requires TLS (smtp_use_tls=True)")

        tls_context = ssl.create_default_context()
        if use_tls and port == 465 and hasattr(smtplib, "SMTP_SSL"):
            with smtplib.SMTP_SSL(host, port, timeout=timeout, context=tls_context) as server:
                if user and password:
                    server.login(user, password)
                server.send_message(msg)
        else:
            with smtplib.SMTP(host, port, timeout=timeout) as server:
                if use_tls:
                    server.ehlo()
                    if "context" in inspect.signature(server.starttls).parameters:
                        server.starttls(context=tls_context)
                    else:
                        server.starttls()
                    server.ehlo()
                if user and password:
                    server.login(user, password)
                server.send_message(msg)
        return {
            "channel": "email",
            "adapter": "smtp",
            "mode": "live",
            "status": "sent",
            "target": recipient,
            "smtp_host": host,
            "smtp_port": port,
            "tls": use_tls,
        }
    except Exception as exc:
        sanitized = sanitize_error_message(exc, secrets=(password,))
        if raise_on_error:
            raise OutreachDeliveryError(sanitized) from None
        return {
            "channel": "email",
            "adapter": "smtp",
            "mode": "live",
            "status": "failed",
            "target": recipient,
            "smtp_host": host,
            "smtp_port": port,
            "error": sanitized,
        }


def _dispatch_channel(
    channel: str,
    account_id: str,
    playbook_name: str,
    payload: Mapping[str, Any],
    *,
    outreach_id: str,
    play_id: str | None,
    dispatched_at: str,
    metadata: Mapping[str, Any] | None,
    live_enabled: bool,
    slack_webhook_url: str | None,
    webhook_url: str | None,
    webhook_secret: str | None,
    cf_access_client_id: str | None,
    cf_access_client_secret: str | None,
    smtp_host: str | None,
    smtp_port: int | None,
    smtp_user: str | None,
    smtp_password: str | None,
    smtp_from: str | None,
    smtp_use_tls: bool | None,
    email_to: str | None,
    timeout: float,
    config: Any | None,
) -> dict[str, Any]:
    if channel == "slack":
        return send_slack_outreach(
            account_id=account_id,
            playbook_name=playbook_name,
            payload=payload,
            outreach_id=outreach_id,
            live=live_enabled,
            slack_webhook_url=slack_webhook_url,
            timeout=timeout,
            raise_on_error=False,
            config=config,
        )
    if channel == "email":
        return send_email_outreach(
            account_id=account_id,
            playbook_name=playbook_name,
            payload=payload,
            email_to=email_to,
            metadata=metadata,
            live=live_enabled,
            smtp_host=smtp_host,
            smtp_port=smtp_port,
            smtp_user=smtp_user,
            smtp_password=smtp_password,
            smtp_from=smtp_from,
            smtp_use_tls=smtp_use_tls,
            timeout=timeout,
            raise_on_error=False,
            config=config,
        )
    return send_webhook_outreach(
        channel=channel,
        account_id=account_id,
        playbook_name=playbook_name,
        payload=payload,
        outreach_id=outreach_id,
        play_id=play_id,
        dispatched_at=dispatched_at,
        metadata=metadata,
        live=live_enabled,
        webhook_url=webhook_url,
        webhook_secret=webhook_secret,
        cf_access_client_id=cf_access_client_id,
        cf_access_client_secret=cf_access_client_secret,
        timeout=timeout,
        raise_on_error=False,
        config=config,
    )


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
    live: bool | None = None,
    raise_on_error: bool = False,
    timeout: float = DEFAULT_HTTP_TIMEOUT_SECONDS,
    slack_webhook_url: str | None = None,
    webhook_url: str | None = None,
    webhook_secret: str | None = None,
    cf_access_client_id: str | None = None,
    cf_access_client_secret: str | None = None,
    smtp_host: str | None = None,
    smtp_port: int | None = None,
    smtp_user: str | None = None,
    smtp_password: str | None = None,
    smtp_from: str | None = None,
    smtp_use_tls: bool | None = None,
    email_to: str | None = None,
    config: Any | None = None,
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

    live_enabled = _is_live_mode(live, config=config)
    delivery_receipts: dict[str, dict[str, Any]] = {}
    errors: dict[str, str] = {}
    for ch in resolved_channels:
        ch_receipt = _dispatch_channel(
            ch,
            account_id=account_id,
            playbook_name=playbook_name,
            payload=channel_payloads[ch],
            outreach_id=outreach_id,
            play_id=play_id,
            dispatched_at=dispatched_at,
            metadata=metadata,
            live_enabled=live_enabled,
            slack_webhook_url=slack_webhook_url,
            webhook_url=webhook_url,
            webhook_secret=webhook_secret,
            cf_access_client_id=cf_access_client_id,
            cf_access_client_secret=cf_access_client_secret,
            smtp_host=smtp_host,
            smtp_port=smtp_port,
            smtp_user=smtp_user,
            smtp_password=smtp_password,
            smtp_from=smtp_from,
            smtp_use_tls=smtp_use_tls,
            email_to=email_to,
            timeout=timeout,
            config=config,
        )
        delivery_receipts[ch] = ch_receipt
        if ch_receipt.get("status") == "failed" and ch_receipt.get("error"):
            errors[ch] = str(ch_receipt["error"])

    modes = {r["mode"] for r in delivery_receipts.values()}
    if modes == {"live"}:
        overall_mode = "live"
    elif modes == {"dry_run"}:
        overall_mode = "dry_run"
    else:
        overall_mode = "partial"

    final_status = "failed" if errors else status

    receipt_metadata: dict[str, Any] = {
        **(metadata or {}),
        "mode": overall_mode,
        "resolved_channels": resolved_channels,
        "channel_payloads": channel_payloads,
        "delivery_receipts": delivery_receipts,
    }
    if errors:
        receipt_metadata["errors"] = errors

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
                        final_status,
                        dispatched_at,
                        None,
                        json.dumps(receipt_metadata),
                    ),
                )
                if play_id is not None and final_status != "failed":
                    conn.execute(
                        """
                        UPDATE save_plays
                        SET status = 'dispatched', updated_at = ?
                        WHERE play_id = ?;
                        """,
                        (dispatched_at, play_id),
                    )
                audit_details: dict[str, Any] = {
                    "account_id": account_id,
                    "play_id": play_id,
                    "channel": channel,
                    "resolved_channels": resolved_channels,
                    "mode": overall_mode,
                    "status": final_status,
                }
                if errors:
                    audit_details["errors"] = errors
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
                        json.dumps(audit_details),
                        dispatched_at,
                    ),
                )
        finally:
            conn.close()

    if raise_on_error and errors:
        summary = "; ".join(f"{ch}: {err}" for ch, err in errors.items())
        raise OutreachDeliveryError(summary)

    result: dict[str, Any] = {
        "outreach_id": outreach_id,
        "play_id": play_id,
        "account_id": account_id,
        "playbook_name": playbook_name,
        "channel": channel,
        "resolved_channels": resolved_channels,
        "channel_payloads": channel_payloads,
        "delivery_receipts": delivery_receipts,
        "mode": overall_mode,
        "status": final_status,
        "dispatched_at": dispatched_at,
    }
    if errors:
        result["errors"] = errors
    return result


def dispatch_batch_outreach(
    db_path: Path | str,
    recommendations: Sequence[SavePlayRecommendation],
    *,
    play_ids: Mapping[str, str] | None = None,
    live: bool | None = None,
    raise_on_error: bool = False,
    config: Any | None = None,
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
            live=live,
            raise_on_error=raise_on_error,
            config=config,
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
