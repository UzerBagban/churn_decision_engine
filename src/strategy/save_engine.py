"""Expected-value prioritization and personalized save playbook selection."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class SavePlayRecommendation:
    """Prioritized retention intervention for an at-risk account."""

    account_id: str
    playbook_name: str
    channel: str
    expected_save_value: float
    priority_rank: int


def compute_expected_save_value(
    churn_probability: float,
    arr_usd: float,
    save_lift: float = 0.35,
    intervention_cost_usd: float = 250.0,
) -> float:
    """Compute Expected Save Value = P(churn) * ARR * save_lift - intervention_cost."""
    return round((churn_probability * arr_usd * save_lift) - intervention_cost_usd, 2)


def select_playbook(top_driver: str, risk_tier: str) -> tuple[str, str]:
    """Map top churn driver and risk tier to (playbook_name, channel)."""
    driver_map = {
        "seat_utilization_pct": ("Seat Adoption & Enablement Workshop", "csm_call"),
        "onboarding_completion_pct": ("Guided Onboarding Concierge", "in_app_and_email"),
        "avg_ticket_sla_hours": ("Executive Support Escalation", "phone_and_slack"),
        "support_tickets_30d": ("Proactive Technical Health Check", "csm_call"),
        "feature_velocity_7d_vs_30d": ("Value Reinforcement & Feature Walkthrough", "email"),
    }
    if top_driver in driver_map:
        return driver_map[top_driver]
    if risk_tier == "critical":
        return ("Executive Sponsor Outreach", "phone_and_email")
    return ("Automated Value Digest", "email")
