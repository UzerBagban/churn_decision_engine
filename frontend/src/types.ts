export interface HealthResponse {
  status: string;
  app: string;
  env: string;
  db_dialect: string;
  model_loaded: boolean;
  model_mode: string;
  model_name: string | null;
  explainer_ready: boolean;
  cache_backend: string;
}

export interface ModelEvaluationResponse {
  status: string;
  source?: string;
  model_name?: string | null;
  model_type?: string | null;
  version?: string | null;
  roc_auc?: number | null;
  pr_auc?: number | null;
  f1?: number | null;
  brier_score?: number | null;
  threshold?: number | null;
}

export interface CustomerSummary {
  account_id: string;
  company_name: string;
  industry: string;
  plan_tier: string;
  arr_usd: number;
  seats_purchased: number;
  tenure_days: number;
  status: string;
  latest_churn_probability: number | null;
  latest_confidence_score: number | null;
  risk_tier: string | null;
  recommended_playbook: string | null;
  expected_save_value_usd: number | null;
  prediction_anchor_date: string | null;
}

export interface CustomersResponse {
  total: number;
  limit: number;
  offset: number;
  customers: CustomerSummary[];
}

export interface ShapDriver {
  feature: string;
  shap_value: number;
  value: number | string;
}

export interface CounterfactualOption {
  churn_probability: number;
  changes: Record<string, { from?: number; to?: number } | Record<string, number>>;
  values: Record<string, unknown>;
}

export interface ExplainResponse {
  account_id: string;
  churn_probability: number;
  risk_tier: string;
  model_version: string;
  shap_attributions: ShapDriver[];
  counterfactuals: CounterfactualOption[];
  target_probability: number;
  immutable_features: string[];
  features_to_vary: string[];
  backend: string;
  recommended_playbook: string;
  channel: string;
  rationale: string;
}

export interface StrategyItem {
  account_id: string;
  priority_rank: number;
  playbook_name: string;
  channel: string;
  expected_save_value_usd: number;
  churn_probability: number;
  arr_usd: number;
  risk_tier: string;
  top_driver: string;
  rationale: string;
  intervention_cost_usd: number;
  save_lift: number;
  roi_multiple: number;
  status: string;
}

export interface StrategiesResponse {
  total: number;
  total_expected_save_value_usd: number;
  total_intervention_cost_usd: number;
  strategies: StrategyItem[];
}

export interface PredictRequestPayload {
  account_id: string;
  arr_usd: number;
  recency_days: number;
  frequency_30d: number;
  seat_utilization_pct: number;
  feature_velocity_7d_vs_30d: number;
  adoption_breadth_pct: number;
  support_tickets_30d: number;
  avg_ticket_sla_hours: number;
  onboarding_completion_pct: number;
  tenure_days: number;
  plan_tier: "starter" | "growth" | "enterprise";
  industry: string;
}

export interface PredictResponse {
  account_id: string;
  churn_probability: number;
  confidence_score: number;
  risk_tier: string;
  top_shap_drivers: ShapDriver[];
  recommended_playbook: string;
  channel: string;
  expected_save_value_usd: number;
  model_version: string;
  cached: boolean;
}
