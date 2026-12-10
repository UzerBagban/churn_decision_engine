"""Actionable counterfactual recourse with immutable firmographic locks."""

from __future__ import annotations

from typing import Any

IMMUTABLE_FEATURES = ("monetary_arr_usd", "tenure_days", "plan_tier", "industry")

MUTABLE_FEATURE_BOUNDS: dict[str, tuple[float, float]] = {
    "recency_days": (0.0, 90.0),
    "frequency_30d": (0.0, 30.0),
    "seat_utilization_pct": (0.05, 1.0),
    "feature_velocity_7d_vs_30d": (0.1, 3.0),
    "adoption_breadth_pct": (0.0, 1.0),
    "support_tickets_30d": (0.0, 50.0),
    "avg_ticket_sla_hours": (0.5, 72.0),
    "onboarding_completion_pct": (0.0, 1.0),
}


def build_actionable_features_list(all_features: list[str]) -> list[str]:
    """Filter out immutable firmographics so counterfactuals only suggest actionable levers."""
    return [feat for feat in all_features if feat not in IMMUTABLE_FEATURES]


def generate_counterfactual_stub(features: dict[str, Any]) -> dict[str, Any]:
    """Return a deterministic actionable recommendation placeholder when DiCE is run offline."""
    suggestions: dict[str, Any] = {}
    if float(features.get("seat_utilization_pct", 1.0)) < 0.5:
        suggestions["seat_utilization_pct"] = 0.65
    if float(features.get("onboarding_completion_pct", 1.0)) < 0.8:
        suggestions["onboarding_completion_pct"] = 0.90
    if float(features.get("avg_ticket_sla_hours", 0.0)) > 12.0:
        suggestions["avg_ticket_sla_hours"] = 4.0
    return suggestions
