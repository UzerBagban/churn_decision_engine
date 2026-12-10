"""Expected-value prioritization and personalized save playbook selection."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any, Mapping, Sequence
import uuid

import yaml

from src.data.db import get_sqlite_connection, init_sqlite_schema
from src.explainability.counterfactuals import IMMUTABLE_FEATURES
from src.models.predictor import classify_risk_tier

DEFAULT_INTERVENTION_CONFIG: dict[str, Any] = {
    "default_intervention_cost_usd": 250.0,
    "default_save_lift": 0.35,
    "immutable_features": list(IMMUTABLE_FEATURES),
    "mutable_bounds": {
        "seat_utilization_pct": [0.05, 1.0],
        "onboarding_completion_pct": [0.0, 1.0],
        "avg_ticket_sla_hours": [0.5, 72.0],
    },
}

PLAYBOOK_CATALOG: dict[str, dict[str, Any]] = {
    "seat_utilization_pct": {
        "playbook_name": "Seat Adoption & Enablement Workshop",
        "channel": "csm_call",
        "action_summary": "Run a guided seat-activation workshop and license reallocation review.",
        "save_lift": 0.38,
        "intervention_cost_usd": 250.0,
    },
    "onboarding_completion_pct": {
        "playbook_name": "Guided Onboarding Concierge",
        "channel": "in_app_and_email",
        "action_summary": "Deliver milestone checklist nudges and 1:1 onboarding setup assistance.",
        "save_lift": 0.40,
        "intervention_cost_usd": 180.0,
    },
    "avg_ticket_sla_hours": {
        "playbook_name": "Executive Support Escalation",
        "channel": "phone_and_slack",
        "action_summary": "Escalate aged support tickets to senior engineers with SLA guarantees.",
        "save_lift": 0.36,
        "intervention_cost_usd": 300.0,
    },
    "support_tickets_30d": {
        "playbook_name": "Proactive Technical Health Check",
        "channel": "csm_call",
        "action_summary": "Conduct root-cause triage across recurring support incidents.",
        "save_lift": 0.35,
        "intervention_cost_usd": 250.0,
    },
    "feature_velocity_7d_vs_30d": {
        "playbook_name": "Value Reinforcement & Feature Walkthrough",
        "channel": "email",
        "action_summary": "Send tailored workflow recipes highlighting underused high-value features.",
        "save_lift": 0.30,
        "intervention_cost_usd": 120.0,
    },
    "recency_days": {
        "playbook_name": "Re-Engagement & Executive Check-In",
        "channel": "email",
        "action_summary": "Trigger automated re-engagement sequence with ROI benchmark summary.",
        "save_lift": 0.32,
        "intervention_cost_usd": 150.0,
    },
    "frequency_30d": {
        "playbook_name": "Habit Loop & Workflow Activation",
        "channel": "in_app",
        "action_summary": "Launch in-app scheduled digest and team workflow reminders.",
        "save_lift": 0.30,
        "intervention_cost_usd": 100.0,
    },
    "adoption_breadth_pct": {
        "playbook_name": "Multi-Feature Value Expansion Session",
        "channel": "csm_call",
        "action_summary": "Pair account champions with solutions engineering to unlock adjacent modules.",
        "save_lift": 0.35,
        "intervention_cost_usd": 250.0,
    },
}


def load_intervention_config(config_path: Path | str | None = None) -> dict[str, Any]:
    """Load intervention parameters from configs/interventions.yaml with safe defaults."""
    resolved = (
        Path(config_path)
        if config_path is not None
        else Path(__file__).resolve().parents[2] / "configs" / "interventions.yaml"
    )
    config = dict(DEFAULT_INTERVENTION_CONFIG)
    if resolved.exists():
        raw = yaml.safe_load(resolved.read_text(encoding="utf-8")) or {}
        strategy_cfg = raw.get("strategy", raw) if isinstance(raw, dict) else {}
        if isinstance(strategy_cfg, dict):
            config.update(strategy_cfg)
    return config


@dataclass(frozen=True)
class SavePlayRecommendation:
    """Prioritized retention intervention for an at-risk account."""

    account_id: str
    playbook_name: str
    channel: str
    expected_save_value: float
    priority_rank: int
    churn_probability: float = 0.0
    arr_usd: float = 0.0
    risk_tier: str = "medium"
    top_driver: str = ""
    counterfactual_actions: dict[str, Any] = field(default_factory=dict)
    rationale: str = ""
    intervention_cost_usd: float = 250.0
    save_lift: float = 0.35
    roi_multiple: float = 0.0


def compute_expected_save_value(
    churn_probability: float,
    arr_usd: float,
    save_lift: float = 0.35,
    intervention_cost_usd: float = 250.0,
) -> float:
    """Compute Expected Save Value = P(churn) * ARR * save_lift - intervention_cost."""
    return round((churn_probability * arr_usd * save_lift) - intervention_cost_usd, 2)


def compute_roi_multiple(
    expected_save_value: float,
    intervention_cost_usd: float = 250.0,
) -> float:
    """Compute net expected return multiple relative to intervention cost."""
    if intervention_cost_usd <= 0.0:
        return 0.0
    return round(expected_save_value / intervention_cost_usd, 2)


def select_playbook(
    top_driver: str,
    risk_tier: str,
    counterfactual_changes: Mapping[str, Any] | None = None,
) -> tuple[str, str]:
    """Map top churn driver, counterfactual lever, and risk tier to (playbook_name, channel)."""
    if top_driver in PLAYBOOK_CATALOG:
        entry = PLAYBOOK_CATALOG[top_driver]
        return str(entry["playbook_name"]), str(entry["channel"])
    if counterfactual_changes:
        for lever in counterfactual_changes:
            if lever in PLAYBOOK_CATALOG:
                entry = PLAYBOOK_CATALOG[lever]
                return str(entry["playbook_name"]), str(entry["channel"])
    if risk_tier == "critical":
        return ("Executive Sponsor Outreach", "phone_and_email")
    if risk_tier == "high":
        return ("CSM Retention Intervention", "csm_call")
    return ("Automated Value Digest", "email")


def select_top_risk_driver(
    shap_drivers: Sequence[Mapping[str, Any]] | None = None,
    counterfactual_changes: Mapping[str, Any] | None = None,
    features: Mapping[str, Any] | None = None,
) -> str:
    """Select the primary actionable churn risk driver from SHAP, counterfactuals, or features."""
    immutable = set(IMMUTABLE_FEATURES)
    if shap_drivers:
        positive_actionable = [
            d
            for d in shap_drivers
            if float(d.get("shap_value", 0.0)) > 0.0 and str(d.get("feature", "")) not in immutable
        ]
        if positive_actionable:
            best = max(positive_actionable, key=lambda d: float(d.get("shap_value", 0.0)))
            return str(best["feature"])

        any_actionable = [
            d for d in shap_drivers if str(d.get("feature", "")) not in immutable
        ]
        if any_actionable:
            best = max(any_actionable, key=lambda d: abs(float(d.get("shap_value", 0.0))))
            return str(best["feature"])

        return str(shap_drivers[0].get("feature", "seat_utilization_pct"))

    if counterfactual_changes:
        for feat in counterfactual_changes:
            if feat in PLAYBOOK_CATALOG:
                return str(feat)
        return str(next(iter(counterfactual_changes.keys())))

    if features:
        if float(features.get("seat_utilization_pct", 1.0)) < 0.45:
            return "seat_utilization_pct"
        if float(features.get("onboarding_completion_pct", 1.0)) < 0.70:
            return "onboarding_completion_pct"
        if float(features.get("avg_ticket_sla_hours", 0.0)) > 16.0:
            return "avg_ticket_sla_hours"
        if float(features.get("recency_days", 0.0)) > 25.0:
            return "recency_days"
        if float(features.get("feature_velocity_7d_vs_30d", 1.0)) < 0.70:
            return "feature_velocity_7d_vs_30d"

    return "seat_utilization_pct"


def _format_counterfactual_summary(counterfactual_changes: Mapping[str, Any] | None) -> str:
    """Format counterfactual target deltas into a concise human-readable action string."""
    if not counterfactual_changes:
        return ""
    parts: list[str] = []
    for feat, spec in list(counterfactual_changes.items())[:3]:
        if isinstance(spec, Mapping) and "from" in spec and "to" in spec:
            parts.append(f"{feat}: {spec['from']} -> {spec['to']}")
        else:
            parts.append(f"{feat}: target {spec}")
    return "; ".join(parts)


def select_playbook_with_rationale(
    shap_drivers: Sequence[Mapping[str, Any]] | None,
    risk_tier: str,
    counterfactual_changes: Mapping[str, Any] | None = None,
    features: Mapping[str, Any] | None = None,
) -> tuple[str, str, str, str]:
    """Select playbook and channel alongside top driver and human-readable rationale."""
    top_driver = select_top_risk_driver(
        shap_drivers=shap_drivers,
        counterfactual_changes=counterfactual_changes,
        features=features,
    )
    playbook_name, channel = select_playbook(
        top_driver=top_driver,
        risk_tier=risk_tier,
        counterfactual_changes=counterfactual_changes,
    )
    catalog_entry = PLAYBOOK_CATALOG.get(top_driver, {})
    action_summary = str(
        catalog_entry.get("action_summary", "Engage account stakeholders with targeted retention outreach.")
    )
    cf_text = _format_counterfactual_summary(counterfactual_changes)
    if cf_text:
        rationale = f"Primary risk driver '{top_driver}' ({risk_tier} tier). {action_summary} Recourse targets: {cf_text}."
    else:
        rationale = f"Primary risk driver '{top_driver}' ({risk_tier} tier). {action_summary}"
    return playbook_name, channel, top_driver, rationale


def _extract_counterfactual_changes(account: Mapping[str, Any]) -> dict[str, Any]:
    """Normalize counterfactual change dictionaries from varied input shapes."""
    direct = account.get("counterfactual_changes") or account.get("counterfactual_actions")
    if isinstance(direct, Mapping):
        return dict(direct)
    cfs = account.get("counterfactuals")
    if isinstance(cfs, Sequence) and cfs and isinstance(cfs[0], Mapping):
        first_changes = cfs[0].get("changes")
        if isinstance(first_changes, Mapping):
            return dict(first_changes)
    return {}


def prioritize_save_plays(
    accounts: Sequence[Mapping[str, Any]],
    save_lift: float = 0.35,
    intervention_cost_usd: float = 250.0,
    max_plays: int | None = None,
    budget_usd: float | None = None,
    min_expected_save_value: float | None = None,
) -> list[SavePlayRecommendation]:
    """Rank accounts by Expected Save Value and assign personalized playbooks."""
    if not accounts:
        return []

    scored_candidates: list[dict[str, Any]] = []
    for acct in accounts:
        account_id = str(acct["account_id"])
        prob = float(acct.get("churn_probability", 0.0))
        arr = float(acct.get("arr_usd", acct.get("monetary_arr_usd", 0.0)))
        tier = str(acct.get("risk_tier") or classify_risk_tier(prob))
        shap_drivers = acct.get("top_shap_drivers") or acct.get("shap_attributions")
        cf_changes = _extract_counterfactual_changes(acct)

        explicit_driver = acct.get("top_driver")
        if explicit_driver:
            top_driver = str(explicit_driver)
            playbook_name, channel = select_playbook(
                top_driver=top_driver,
                risk_tier=tier,
                counterfactual_changes=cf_changes,
            )
            _, _, _, rationale = select_playbook_with_rationale(
                shap_drivers=[{"feature": top_driver, "shap_value": 1.0}],
                risk_tier=tier,
                counterfactual_changes=cf_changes,
                features=acct,
            )
        else:
            playbook_name, channel, top_driver, rationale = select_playbook_with_rationale(
                shap_drivers=shap_drivers,
                risk_tier=tier,
                counterfactual_changes=cf_changes,
                features=acct,
            )

        acct_lift = float(acct.get("save_lift", save_lift))
        acct_cost = float(acct.get("intervention_cost_usd", intervention_cost_usd))
        esv = compute_expected_save_value(
            churn_probability=prob,
            arr_usd=arr,
            save_lift=acct_lift,
            intervention_cost_usd=acct_cost,
        )
        if min_expected_save_value is not None and esv < min_expected_save_value:
            continue

        scored_candidates.append(
            {
                "account_id": account_id,
                "playbook_name": playbook_name,
                "channel": channel,
                "expected_save_value": esv,
                "churn_probability": round(prob, 6),
                "arr_usd": round(arr, 2),
                "risk_tier": tier,
                "top_driver": top_driver,
                "counterfactual_actions": cf_changes,
                "rationale": rationale,
                "intervention_cost_usd": round(acct_cost, 2),
                "save_lift": round(acct_lift, 4),
                "roi_multiple": compute_roi_multiple(esv, acct_cost),
            }
        )

    scored_candidates.sort(
        key=lambda item: (
            -float(item["expected_save_value"]),
            -float(item["arr_usd"]),
            -float(item["churn_probability"]),
            str(item["account_id"]),
        )
    )

    selected: list[SavePlayRecommendation] = []
    spent_budget = 0.0
    for item in scored_candidates:
        cost = float(item["intervention_cost_usd"])
        if budget_usd is not None and (spent_budget + cost) > budget_usd + 1e-9:
            continue
        spent_budget += cost
        rank = len(selected) + 1
        selected.append(
            SavePlayRecommendation(
                account_id=str(item["account_id"]),
                playbook_name=str(item["playbook_name"]),
                channel=str(item["channel"]),
                expected_save_value=float(item["expected_save_value"]),
                priority_rank=rank,
                churn_probability=float(item["churn_probability"]),
                arr_usd=float(item["arr_usd"]),
                risk_tier=str(item["risk_tier"]),
                top_driver=str(item["top_driver"]),
                counterfactual_actions=dict(item["counterfactual_actions"]),
                rationale=str(item["rationale"]),
                intervention_cost_usd=cost,
                save_lift=float(item["save_lift"]),
                roi_multiple=float(item["roi_multiple"]),
            )
        )
        if max_plays is not None and len(selected) >= max_plays:
            break

    return selected


def persist_save_plays(
    db_path: Path | str,
    recommendations: Sequence[SavePlayRecommendation],
    prediction_ids: Mapping[str, str] | None = None,
    anchor_date: str | None = None,
    model_version: str = "heuristic_fallback",
) -> list[str]:
    """Persist prioritized save plays into SQLite save_plays (creating parent prediction rows if needed)."""
    if not recommendations:
        return []

    init_sqlite_schema(db_path)
    now_iso = datetime.now(timezone.utc).isoformat()
    anchor_iso = anchor_date or now_iso
    play_ids: list[str] = []

    conn = get_sqlite_connection(db_path, read_only=False)
    try:
        with conn:
            for rec in recommendations:
                pred_id = prediction_ids.get(rec.account_id) if prediction_ids else None
                if pred_id is None:
                    row = conn.execute(
                        """
                        SELECT prediction_id FROM churn_predictions
                        WHERE account_id = ?
                        ORDER BY created_at DESC
                        LIMIT 1;
                        """,
                        (rec.account_id,),
                    ).fetchone()
                    if row is not None:
                        pred_id = str(row["prediction_id"])
                    else:
                        pred_id = f"pred_{uuid.uuid4().hex[:12]}"
                        confidence = round(abs(rec.churn_probability - 0.5) * 2.0, 4)
                        drivers_json = json.dumps(
                            [{"feature": rec.top_driver or "seat_utilization_pct", "shap_value": 0.0, "value": 0.0}]
                        )
                        conn.execute(
                            """
                            INSERT INTO churn_predictions (
                                prediction_id, account_id, anchor_date, churn_probability,
                                confidence_score, risk_tier, model_version, top_shap_drivers, created_at
                            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?);
                            """,
                            (
                                pred_id,
                                rec.account_id,
                                anchor_iso,
                                rec.churn_probability,
                                confidence,
                                rec.risk_tier,
                                model_version,
                                drivers_json,
                                now_iso,
                            ),
                        )

                play_id = f"play_{uuid.uuid4().hex[:12]}"
                cf_payload = {
                    "top_driver": rec.top_driver,
                    "priority_rank": rec.priority_rank,
                    "rationale": rec.rationale,
                    "changes": rec.counterfactual_actions,
                }
                conn.execute(
                    """
                    INSERT INTO save_plays (
                        play_id, account_id, prediction_id, playbook_name, channel,
                        expected_save_value, counterfactual_json, status, created_at, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
                    """,
                    (
                        play_id,
                        rec.account_id,
                        pred_id,
                        rec.playbook_name,
                        rec.channel,
                        rec.expected_save_value,
                        json.dumps(cf_payload),
                        "recommended",
                        now_iso,
                        now_iso,
                    ),
                )
                play_ids.append(play_id)
    finally:
        conn.close()

    return play_ids
