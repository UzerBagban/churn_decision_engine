"""Tests for save strategy engine, ROI prioritization, multi-channel outreach, and outcome tracking."""

from __future__ import annotations

import hashlib
import hmac
import json
from pathlib import Path
import smtplib

import httpx
import pytest

from src.data.db import query_sqlite
from src.data.generator import seed_sqlite_database
from src.strategy import (
    OutreachDeliveryError,
    SUPPORTED_CHANNELS,
    compute_expected_save_value,
    compute_roi_multiple,
    dispatch_batch_outreach,
    dispatch_outreach,
    list_outreach_logs,
    list_save_plays,
    load_intervention_config,
    persist_save_plays,
    prioritize_save_plays,
    record_outreach_outcome,
    resolve_channels,
    select_playbook,
    select_playbook_with_rationale,
)


def test_intervention_config_and_expected_save_value() -> None:
    cfg = load_intervention_config()
    assert cfg["default_intervention_cost_usd"] == 250.0
    assert cfg["default_save_lift"] == 0.35
    assert "monetary_arr_usd" in cfg["immutable_features"]

    esv = compute_expected_save_value(0.80, 50000.0, save_lift=0.35, intervention_cost_usd=250.0)
    assert esv == 13750.0
    assert compute_roi_multiple(esv, 250.0) == 55.0
    assert compute_roi_multiple(100.0, 0.0) == 0.0


def test_playbook_mapping_from_shap_and_counterfactuals() -> None:
    # Immutable features are skipped in favor of actionable positive SHAP risk drivers
    shap_drivers = [
        {"feature": "monetary_arr_usd", "shap_value": 0.95, "value": 120000.0},
        {"feature": "avg_ticket_sla_hours", "shap_value": 0.62, "value": 36.0},
        {"feature": "seat_utilization_pct", "shap_value": -0.15, "value": 0.8},
    ]
    cf_changes = {"avg_ticket_sla_hours": {"from": 36.0, "to": 4.0, "delta": -32.0}}
    playbook, channel, top_driver, rationale = select_playbook_with_rationale(
        shap_drivers=shap_drivers,
        risk_tier="critical",
        counterfactual_changes=cf_changes,
    )
    assert top_driver == "avg_ticket_sla_hours"
    assert playbook == "Executive Support Escalation"
    assert channel == "phone_and_slack"
    assert "36.0 -> 4.0" in rationale

    fallback_name, fallback_channel = select_playbook("unknown_feature", "critical")
    assert fallback_name == "Executive Sponsor Outreach"
    assert fallback_channel == "phone_and_email"


def test_prioritize_save_plays_ranking_and_budget() -> None:
    accounts = [
        {
            "account_id": "acct_low",
            "arr_usd": 4000.0,
            "churn_probability": 0.15,
            "top_driver": "feature_velocity_7d_vs_30d",
        },
        {
            "account_id": "acct_ent",
            "arr_usd": 120000.0,
            "churn_probability": 0.78,
            "top_shap_drivers": [{"feature": "seat_utilization_pct", "shap_value": 0.7}],
        },
        {
            "account_id": "acct_mid",
            "arr_usd": 36000.0,
            "churn_probability": 0.60,
            "top_driver": "onboarding_completion_pct",
        },
    ]
    ranked = prioritize_save_plays(
        accounts,
        save_lift=0.35,
        intervention_cost_usd=250.0,
        min_expected_save_value=0.0,
    )
    assert [r.account_id for r in ranked] == ["acct_ent", "acct_mid"]
    assert ranked[0].priority_rank == 1
    assert ranked[1].priority_rank == 2
    assert ranked[0].expected_save_value > ranked[1].expected_save_value

    budgeted = prioritize_save_plays(
        accounts,
        save_lift=0.35,
        intervention_cost_usd=250.0,
        budget_usd=300.0,
    )
    assert len(budgeted) == 1
    assert budgeted[0].account_id == "acct_ent"


def test_multichannel_outreach_persistence_and_outcome_feedback(tmp_path: Path) -> None:
    db_file = tmp_path / "strategy_test.db"
    seed_sqlite_database(db_file, n_accounts=10, n_days=95, seed=11)

    for ch in SUPPORTED_CHANNELS:
        assert resolve_channels(ch) == [ch]
    assert resolve_channels("phone_and_slack") == ["csm_task", "slack"]
    assert resolve_channels("in_app_and_email") == ["in_app", "email"]

    recs = prioritize_save_plays(
        [
            {
                "account_id": "acct_0000",
                "arr_usd": 60000.0,
                "churn_probability": 0.80,
                "top_driver": "avg_ticket_sla_hours",
                "counterfactual_changes": {"avg_ticket_sla_hours": {"from": 32.0, "to": 4.0, "delta": -28.0}},
            },
            {
                "account_id": "acct_0001",
                "arr_usd": 24000.0,
                "churn_probability": 0.55,
                "top_driver": "onboarding_completion_pct",
            },
        ]
    )
    play_ids = persist_save_plays(db_file, recs, model_version="xgb_churn_v1:1.0.0")
    assert len(play_ids) == 2

    plays = list_save_plays(db_file)
    assert len(plays) == 2
    assert plays[0]["account_id"] == "acct_0000"
    assert plays[0]["status"] == "recommended"

    play_id_map = {rec.account_id: pid for rec, pid in zip(recs, play_ids)}
    receipts = dispatch_batch_outreach(db_file, recs, play_ids=play_id_map)
    assert len(receipts) == 2
    assert receipts[0]["resolved_channels"] == ["csm_task", "slack"]
    assert set(receipts[0]["channel_payloads"].keys()) == {"csm_task", "slack"}
    assert receipts[1]["resolved_channels"] == ["in_app", "email"]

    # Standalone email dispatch without play_id
    email_receipt = dispatch_outreach(
        account_id="acct_0002",
        playbook_name="Automated Value Digest",
        channel="email",
        db_path=db_file,
    )
    assert email_receipt["resolved_channels"] == ["email"]
    assert "subject" in email_receipt["channel_payloads"]["email"]

    logs = list_outreach_logs(db_file, account_id="acct_0000")
    assert len(logs) == 1
    outreach_id = logs[0]["outreach_id"]

    # Verify save_play moved to 'dispatched'
    updated_play = list_save_plays(db_file, account_id="acct_0000")[0]
    assert updated_play["status"] == "dispatched"

    # Record outcome feedback -> saved
    outcome = record_outreach_outcome(
        db_file,
        outreach_id=outreach_id,
        outreach_status="responded",
        play_outcome="saved",
        notes="Customer attended escalation call and resolved SLA issue.",
    )
    assert outcome["outreach_status"] == "responded"
    assert outcome["play_outcome"] == "saved"

    final_play = list_save_plays(db_file, account_id="acct_0000")[0]
    assert final_play["status"] == "saved"
    final_log = list_outreach_logs(db_file, account_id="acct_0000")[0]
    assert final_log["status"] == "responded"
    assert final_log["response_at"] is not None
    meta = json.loads(final_log["metadata_json"])
    assert meta["play_outcome"] == "saved"

    audits = query_sqlite(
        db_file,
        "SELECT action FROM audit_logs WHERE resource_id = ? ORDER BY created_at;",
        (outreach_id,),
        read_only=True,
    )
    assert [a["action"] for a in audits] == ["dispatch_outreach", "record_outreach_outcome"]

    with pytest.raises(KeyError):
        record_outreach_outcome(db_file, "out_missing", "failed")


def _clear_outreach_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for var in (
        "OUTREACH_LIVE",
        "SLACK_WEBHOOK_URL",
        "OUTREACH_WEBHOOK_URL",
        "OUTREACH_WEBHOOK_SECRET",
        "CF_ACCESS_CLIENT_ID",
        "CF_ACCESS_CLIENT_SECRET",
        "SMTP_HOST",
        "SMTP_PORT",
        "SMTP_USER",
        "SMTP_PASSWORD",
        "SMTP_FROM",
        "SMTP_USE_TLS",
        "OUTREACH_DEFAULT_EMAIL_TO",
    ):
        monkeypatch.delenv(var, raising=False)


def test_outreach_dry_run_fallback_when_unset_or_disabled(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _clear_outreach_env(monkeypatch)
    db_file = tmp_path / "dry_run.db"
    seed_sqlite_database(db_file, n_accounts=3, n_days=95, seed=5)

    called = {"http": 0, "smtp": 0}

    def fail_http(*args, **kwargs):  # type: ignore[no-untyped-def]
        called["http"] += 1
        raise AssertionError("httpx.post must not be called in dry-run mode")

    def fail_smtp(*args, **kwargs):  # type: ignore[no-untyped-def]
        called["smtp"] += 1
        raise AssertionError("smtplib.SMTP must not be called in dry-run mode")

    monkeypatch.setattr(httpx, "post", fail_http)
    monkeypatch.setattr(smtplib, "SMTP", fail_smtp)

    # Unset env vars even with live=True falls back to dry_run
    receipt_unset = dispatch_outreach(
        account_id="acct_0000",
        playbook_name="Executive Support Escalation",
        channel="phone_and_slack",
        db_path=db_file,
        live=True,
    )
    assert receipt_unset["mode"] == "dry_run"
    assert receipt_unset["status"] == "sent"
    assert receipt_unset["delivery_receipts"]["slack"]["mode"] == "dry_run"
    assert receipt_unset["delivery_receipts"]["csm_task"]["mode"] == "dry_run"

    # Configured env vars but live disabled (live=False or OUTREACH_LIVE=false) stays dry_run
    monkeypatch.setenv("SLACK_WEBHOOK_URL", "https://hooks.slack.com/services/T111/B222/SECRET")
    monkeypatch.setenv("OUTREACH_WEBHOOK_URL", "https://webhook.example.com/ingest?token=abc")
    monkeypatch.setenv("SMTP_HOST", "smtp.example.com")
    monkeypatch.setenv("OUTREACH_DEFAULT_EMAIL_TO", "csm@example.com")
    monkeypatch.setenv("OUTREACH_LIVE", "false")

    receipt_disabled = dispatch_outreach(
        account_id="acct_0000",
        playbook_name="Automated Value Digest",
        channel="in_app_and_email",
        db_path=db_file,
    )
    assert receipt_disabled["mode"] == "dry_run"
    assert receipt_disabled["delivery_receipts"]["in_app"]["mode"] == "dry_run"
    assert receipt_disabled["delivery_receipts"]["email"]["mode"] == "dry_run"
    assert called == {"http": 0, "smtp": 0}


def test_live_slack_adapter_via_httpx(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _clear_outreach_env(monkeypatch)
    db_file = tmp_path / "slack_live.db"
    seed_sqlite_database(db_file, n_accounts=3, n_days=95, seed=7)

    slack_url = "https://hooks.slack.com/services/T0001/B0002/SUPERSECRETTOKEN"
    monkeypatch.setenv("SLACK_WEBHOOK_URL", slack_url)
    monkeypatch.setenv("OUTREACH_LIVE", "true")

    captured: list[dict[str, object]] = []

    def fake_post(url: str, *, json: dict | None = None, timeout: float = 0.0, **kwargs):  # type: ignore[no-untyped-def]
        captured.append({"url": url, "json": json, "timeout": timeout, **kwargs})
        req = httpx.Request("POST", url)
        return httpx.Response(200, text="ok", request=req)

    monkeypatch.setattr(httpx, "post", fake_post)

    receipt = dispatch_outreach(
        account_id="acct_0000",
        playbook_name="Executive Support Escalation",
        channel="slack",
        db_path=db_file,
        message="SLA breached twice this week.",
    )
    assert receipt["mode"] == "live"
    assert receipt["status"] == "sent"
    assert receipt["delivery_receipts"]["slack"]["mode"] == "live"
    assert receipt["delivery_receipts"]["slack"]["status_code"] == 200
    assert len(captured) == 1
    assert captured[0]["url"] == slack_url
    assert captured[0]["timeout"] == 10.0
    sent_json = captured[0]["json"]
    assert isinstance(sent_json, dict)
    assert "SLA breached twice this week." in sent_json["text"]
    assert len(sent_json["blocks"]) >= 2

    logs = list_outreach_logs(db_file, account_id="acct_0000")
    assert len(logs) == 1
    assert "SUPERSECRETTOKEN" not in logs[0]["metadata_json"]
    assert "hooks.slack.com" not in logs[0]["metadata_json"]


def test_live_webhook_adapter_with_hmac_and_cf_access_headers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _clear_outreach_env(monkeypatch)
    db_file = tmp_path / "webhook_live.db"
    seed_sqlite_database(db_file, n_accounts=3, n_days=95, seed=9)

    webhook_url = "https://api.internal.example.com/hooks/outreach?api_key=query_secret_123"
    webhook_secret = "whsec_very_secret_signing_key"
    cf_id = "cf-client-id-abc"
    cf_secret = "cf-client-secret-xyz"

    monkeypatch.setenv("OUTREACH_WEBHOOK_URL", webhook_url)
    monkeypatch.setenv("OUTREACH_WEBHOOK_SECRET", webhook_secret)
    monkeypatch.setenv("CF_ACCESS_CLIENT_ID", cf_id)
    monkeypatch.setenv("CF_ACCESS_CLIENT_SECRET", cf_secret)

    captured: list[dict[str, object]] = []

    def fake_post(url: str, *, json: dict | None = None, headers: dict | None = None, timeout: float = 0.0):  # type: ignore[no-untyped-def]
        captured.append({"url": url, "json": json, "headers": headers or {}, "timeout": timeout})
        req = httpx.Request("POST", url)
        return httpx.Response(202, json={"accepted": True}, request=req)

    monkeypatch.setattr(httpx, "post", fake_post)

    assert resolve_channels("webhook") == ["webhook"]
    receipt = dispatch_outreach(
        account_id="acct_0000",
        playbook_name="Guided Onboarding Acceleration",
        channel="in_app",
        db_path=db_file,
        live=True,
    )
    assert receipt["mode"] == "live"
    assert receipt["status"] == "sent"
    assert receipt["delivery_receipts"]["in_app"]["status_code"] == 202
    assert receipt["delivery_receipts"]["in_app"]["signed"] is True
    assert receipt["delivery_receipts"]["in_app"]["cf_access"] is True

    assert len(captured) == 1
    assert captured[0]["url"] == webhook_url
    assert captured[0]["timeout"] == 10.0
    headers = captured[0]["headers"]
    assert headers["Authorization"] == f"Bearer {webhook_secret}"
    assert headers["CF-Access-Client-Id"] == cf_id
    assert headers["CF-Access-Client-Secret"] == cf_secret

    raw_bytes = json.dumps(
        captured[0]["json"], ensure_ascii=False, separators=(",", ":"), allow_nan=False
    ).encode("utf-8")
    expected_sig = hmac.new(webhook_secret.encode("utf-8"), raw_bytes, hashlib.sha256).hexdigest()
    assert headers["X-Outreach-Signature"] == f"sha256={expected_sig}"

    logs = list_outreach_logs(db_file, account_id="acct_0000")
    meta_raw = logs[0]["metadata_json"]
    for secret in (webhook_url, "query_secret_123", webhook_secret, cf_id, cf_secret):
        assert secret not in meta_raw


def test_live_email_smtp_adapter_with_starttls(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _clear_outreach_env(monkeypatch)
    db_file = tmp_path / "smtp_live.db"
    seed_sqlite_database(db_file, n_accounts=3, n_days=95, seed=11)

    smtp_password = "smtp-super-secret-password!"
    monkeypatch.setenv("SMTP_HOST", "smtp.mailtest.local")
    monkeypatch.setenv("SMTP_PORT", "587")
    monkeypatch.setenv("SMTP_USER", "notifier@mailtest.local")
    monkeypatch.setenv("SMTP_PASSWORD", smtp_password)
    monkeypatch.setenv("SMTP_FROM", "retention@churnengine.local")
    monkeypatch.setenv("OUTREACH_DEFAULT_EMAIL_TO", "owner@acme.example")

    smtp_events: list[tuple[str, object]] = []

    class FakeSMTP:
        def __init__(self, host: str, port: int, timeout: float = 10.0) -> None:
            smtp_events.append(("init", (host, port, timeout)))

        def __enter__(self) -> "FakeSMTP":
            return self

        def __exit__(self, exc_type, exc, tb) -> None:  # type: ignore[no-untyped-def]
            smtp_events.append(("exit", None))

        def ehlo(self) -> None:
            smtp_events.append(("ehlo", None))

        def starttls(self) -> None:
            smtp_events.append(("starttls", None))

        def login(self, user: str, password: str) -> None:
            smtp_events.append(("login", (user, password)))

        def send_message(self, msg) -> None:  # type: ignore[no-untyped-def]
            smtp_events.append(("send_message", msg))

    monkeypatch.setattr(smtplib, "SMTP", FakeSMTP)

    receipt = dispatch_outreach(
        account_id="acct_0000",
        playbook_name="Automated Value Digest",
        channel="email",
        db_path=db_file,
        live=True,
        message="Usage dropped 25% over 14 days.",
    )
    assert receipt["mode"] == "live"
    assert receipt["status"] == "sent"
    assert receipt["delivery_receipts"]["email"]["tls"] is True
    assert receipt["delivery_receipts"]["email"]["target"] == "owner@acme.example"

    event_names = [name for name, _ in smtp_events]
    assert "starttls" in event_names
    assert ("login", ("notifier@mailtest.local", smtp_password)) in smtp_events
    sent_msg = dict(smtp_events)["send_message"]
    assert sent_msg["From"] == "retention@churnengine.local"
    assert sent_msg["To"] == "owner@acme.example"
    assert "Automated Value Digest" in sent_msg["Subject"]
    assert "Usage dropped 25% over 14 days." in sent_msg.get_content()

    logs = list_outreach_logs(db_file, account_id="acct_0000")
    assert smtp_password not in logs[0]["metadata_json"]


def test_outreach_failure_sanitizes_secrets_and_honors_raise_on_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _clear_outreach_env(monkeypatch)
    db_file = tmp_path / "failures.db"
    seed_sqlite_database(db_file, n_accounts=4, n_days=95, seed=13)

    recs = prioritize_save_plays(
        [
            {
                "account_id": "acct_0000",
                "arr_usd": 80000.0,
                "churn_probability": 0.85,
                "top_driver": "avg_ticket_sla_hours",
            }
        ]
    )
    play_id = persist_save_plays(db_file, recs, model_version="xgb_churn_v1:1.0.0")[0]

    slack_url = "https://hooks.slack.com/services/T999/B888/LEAKED_SLACK_TOKEN?sig=secret_qs"
    webhook_url = "https://hooks.internal.local/ingest?api_key=LEAKED_QUERY_KEY"
    webhook_secret = "LEAKED_BEARER_SECRET"
    cf_secret = "LEAKED_CF_SECRET"
    smtp_password = "LEAKED_SMTP_PASSWORD"

    monkeypatch.setenv("SLACK_WEBHOOK_URL", slack_url)
    monkeypatch.setenv("OUTREACH_WEBHOOK_URL", webhook_url)
    monkeypatch.setenv("OUTREACH_WEBHOOK_SECRET", webhook_secret)
    monkeypatch.setenv("CF_ACCESS_CLIENT_ID", "cf-id")
    monkeypatch.setenv("CF_ACCESS_CLIENT_SECRET", cf_secret)
    monkeypatch.setenv("SMTP_HOST", "smtp.fail.local")
    monkeypatch.setenv("SMTP_USER", "mailer")
    monkeypatch.setenv("SMTP_PASSWORD", smtp_password)
    monkeypatch.setenv("OUTREACH_DEFAULT_EMAIL_TO", "csm@fail.local")

    def failing_post(url: str, **kwargs):  # type: ignore[no-untyped-def]
        req = httpx.Request("POST", url)
        if "slack" in url:
            resp = httpx.Response(500, text="bad", request=req)
            raise httpx.HTTPStatusError(f"Server error for url '{url}'", request=req, response=resp)
        raise httpx.ConnectError(
            f"Connect failed for {url} with Bearer {webhook_secret} and client_secret={cf_secret}",
            request=req,
        )

    class FailingSMTP:
        def __init__(self, host: str, port: int, timeout: float = 10.0) -> None:
            pass

        def __enter__(self) -> "FailingSMTP":
            return self

        def __exit__(self, exc_type, exc, tb) -> None:  # type: ignore[no-untyped-def]
            return None

        def ehlo(self) -> None:
            pass

        def starttls(self) -> None:
            pass

        def login(self, user: str, password: str) -> None:
            raise smtplib.SMTPAuthenticationError(
                535, f"5.7.8 Auth failed for user={user} password={password}".encode("utf-8")
            )

        def send_message(self, msg) -> None:  # type: ignore[no-untyped-def]
            raise AssertionError("Should fail during login")

    monkeypatch.setattr(httpx, "post", failing_post)
    monkeypatch.setattr(smtplib, "SMTP", FailingSMTP)

    # 1. raise_on_error=False records status="failed" and leaves save_play undispatched
    receipt = dispatch_outreach(
        account_id="acct_0000",
        playbook_name="Executive Support Escalation",
        channel="phone_and_slack",
        play_id=play_id,
        db_path=db_file,
        live=True,
        raise_on_error=False,
    )
    assert receipt["status"] == "failed"
    assert receipt["delivery_receipts"]["slack"]["status"] == "failed"
    assert receipt["delivery_receipts"]["csm_task"]["status"] == "failed"

    play_after = list_save_plays(db_file, account_id="acct_0000")[0]
    assert play_after["status"] == "recommended"

    # 2. raise_on_error=True still logs failed email attempt and raises sanitized OutreachDeliveryError
    with pytest.raises(OutreachDeliveryError) as exc_info:
        dispatch_outreach(
            account_id="acct_0001",
            playbook_name="Automated Value Digest",
            channel="email",
            db_path=db_file,
            live=True,
            raise_on_error=True,
        )
    assert smtp_password not in str(exc_info.value)
    assert "[REDACTED]" in str(exc_info.value)

    all_logs = list_outreach_logs(db_file)
    assert len(all_logs) == 2
    assert all(row["status"] == "failed" for row in all_logs)

    audits = query_sqlite(
        db_file,
        "SELECT details_json FROM audit_logs WHERE action = 'dispatch_outreach';",
        read_only=True,
    )
    combined_logged = json.dumps(all_logs) + json.dumps(audits)
    for forbidden in (
        slack_url,
        "LEAKED_SLACK_TOKEN",
        "secret_qs",
        "hooks.slack.com",
        webhook_url,
        "LEAKED_QUERY_KEY",
        "hooks.internal.local",
        webhook_secret,
        cf_secret,
        smtp_password,
    ):
        assert forbidden not in combined_logged


def test_outreach_partial_mode_and_smtp_port_tls_toggle(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _clear_outreach_env(monkeypatch)
    db_file = tmp_path / "partial.db"
    seed_sqlite_database(db_file, n_accounts=2, n_days=95, seed=17)

    # Partial live mode: Slack configured, csm_task webhook unset
    monkeypatch.setenv("SLACK_WEBHOOK_URL", "https://hooks.slack.com/services/T1/B2/TOK")

    def fake_post(url: str, *, json: dict | None = None, timeout: float = 0.0, **kwargs):  # type: ignore[no-untyped-def]
        return httpx.Response(200, text="ok", request=httpx.Request("POST", url))

    monkeypatch.setattr(httpx, "post", fake_post)

    partial = dispatch_outreach(
        account_id="acct_0000",
        playbook_name="Executive Support Escalation",
        channel="phone_and_slack",
        db_path=db_file,
        live=True,
    )
    assert partial["mode"] == "partial"
    assert partial["status"] == "sent"
    assert partial["delivery_receipts"]["slack"]["mode"] == "live"
    assert partial["delivery_receipts"]["csm_task"]["mode"] == "dry_run"

    # SMTP port 2525 without TLS flag should not call starttls()
    smtp_calls: list[str] = []

    class PlainSMTP:
        def __init__(self, host: str, port: int, timeout: float = 10.0) -> None:
            smtp_calls.append(f"init:{port}")

        def __enter__(self) -> "PlainSMTP":
            return self

        def __exit__(self, exc_type, exc, tb) -> None:  # type: ignore[no-untyped-def]
            return None

        def ehlo(self) -> None:
            smtp_calls.append("ehlo")

        def starttls(self) -> None:
            smtp_calls.append("starttls")

        def login(self, user: str, password: str) -> None:
            smtp_calls.append("login")

        def send_message(self, msg) -> None:  # type: ignore[no-untyped-def]
            smtp_calls.append("send_message")

    monkeypatch.setattr(smtplib, "SMTP", PlainSMTP)
    monkeypatch.setenv("SMTP_HOST", "localhost")
    monkeypatch.setenv("SMTP_PORT", "2525")

    email_receipt = dispatch_outreach(
        account_id="acct_0001",
        playbook_name="Automated Value Digest",
        channel="email",
        db_path=db_file,
        live=True,
        email_to="direct@acme.example",
    )
    assert email_receipt["delivery_receipts"]["email"]["tls"] is False
    assert "starttls" not in smtp_calls
    assert "send_message" in smtp_calls
