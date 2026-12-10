"""Customer save strategy engine and outreach dispatch."""

from src.strategy.outreach import (
    CHANNEL_ALIASES,
    SUPPORTED_CHANNELS,
    dispatch_batch_outreach,
    dispatch_outreach,
    list_outreach_logs,
    list_save_plays,
    record_outreach_outcome,
    resolve_channels,
)
from src.strategy.save_engine import (
    DEFAULT_INTERVENTION_CONFIG,
    PLAYBOOK_CATALOG,
    SavePlayRecommendation,
    compute_expected_save_value,
    compute_roi_multiple,
    load_intervention_config,
    persist_save_plays,
    prioritize_save_plays,
    select_playbook,
    select_playbook_with_rationale,
    select_top_risk_driver,
)

__all__ = [
    "CHANNEL_ALIASES",
    "DEFAULT_INTERVENTION_CONFIG",
    "PLAYBOOK_CATALOG",
    "SUPPORTED_CHANNELS",
    "SavePlayRecommendation",
    "compute_expected_save_value",
    "compute_roi_multiple",
    "dispatch_batch_outreach",
    "dispatch_outreach",
    "list_outreach_logs",
    "list_save_plays",
    "load_intervention_config",
    "persist_save_plays",
    "prioritize_save_plays",
    "record_outreach_outcome",
    "resolve_channels",
    "select_playbook",
    "select_playbook_with_rationale",
    "select_top_risk_driver",
]
