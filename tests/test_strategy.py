"""Tests for save strategy engine, ROI prioritization, multi-channel outreach, and outcome tracking."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.data.db import query_sqlite
from src.data.generator import seed_sqlite_database
from src.strategy import (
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
