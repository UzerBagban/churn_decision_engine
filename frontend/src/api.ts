import type {
  CustomersResponse,
  ExplainResponse,
  HealthResponse,
  ModelEvaluationResponse,
  PredictRequestPayload,
  PredictResponse,
  StrategiesResponse,
} from "./types";

async function requestJson<T>(url: string, init?: RequestInit): Promise<T> {
  const res = await fetch(url, {
    headers: { "Content-Type": "application/json" },
    ...init,
  });
  if (!res.ok) {
    const text = await res.text();
    throw new Error(`${res.status} ${res.statusText}: ${text}`);
  }
  return (await res.json()) as T;
}

export const api = {
  health: () => requestJson<HealthResponse>("/api/health"),
  modelEvaluation: () => requestJson<ModelEvaluationResponse>("/api/model-evaluation"),
  customers: (params: { risk_tier?: string; search?: string; limit?: number } = {}) => {
    const qs = new URLSearchParams();
    if (params.risk_tier && params.risk_tier !== "all") qs.set("risk_tier", params.risk_tier);
    if (params.search?.trim()) qs.set("search", params.search.trim());
    qs.set("limit", String(params.limit ?? 100));
    return requestJson<CustomersResponse>(`/api/customers?${qs.toString()}`);
  },
  explain: (accountId: string) =>
    requestJson<ExplainResponse>("/api/explain", {
      method: "POST",
      body: JSON.stringify({ account_id: accountId, top_k: 6, total_cfs: 2, method: "auto" }),
    }),
  predict: (payload: PredictRequestPayload) =>
    requestJson<PredictResponse>("/api/predict", {
      method: "POST",
      body: JSON.stringify(payload),
    }),
  strategies: (limit = 50) => requestJson<StrategiesResponse>(`/api/strategies?limit=${limit}`),
  prioritizeStrategies: (params: {
    budget_usd?: number | null;
    min_expected_save_value?: number | null;
    max_plays?: number;
  }) =>
    requestJson<StrategiesResponse>("/api/strategies/prioritize", {
      method: "POST",
      body: JSON.stringify(params),
    }),
  dispatchOutreach: (accountId: string, playbookName: string, channel: string) =>
    requestJson<{ status: string; account_id: string }>("/api/outreach/dispatch", {
      method: "POST",
      body: JSON.stringify({
        account_id: accountId,
        playbook_name: playbookName,
        channel,
      }),
    }),
};
