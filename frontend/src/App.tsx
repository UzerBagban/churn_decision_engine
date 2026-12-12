import { useEffect, useMemo, useState } from "react";
import {
  Activity,
  AlertTriangle,
  ArrowUpDown,
  BookOpen,
  CheckCircle2,
  DollarSign,
  Play,
  Search,
  Send,
  ShieldAlert,
  Sliders,
  Sparkles,
  Users,
} from "lucide-react";
import { api } from "./api";
import type {
  CustomerSummary,
  ExplainResponse,
  HealthResponse,
  ModelEvaluationResponse,
  PredictRequestPayload,
  PredictResponse,
  StrategiesResponse,
} from "./types";

const RISK_BADGE: Record<string, string> = {
  critical: "bg-rose-500/15 text-rose-300 border-rose-500/30",
  high: "bg-amber-500/15 text-amber-300 border-amber-500/30",
  medium: "bg-sky-500/15 text-sky-300 border-sky-500/30",
  low: "bg-emerald-500/15 text-emerald-300 border-emerald-500/30",
};

const SIM_PRESETS: Record<string, { label: string; payload: PredictRequestPayload }> = {
  healthy: {
    label: "Healthy Enterprise",
    payload: {
      account_id: "sim_healthy",
      arr_usd: 120000,
      recency_days: 1,
      frequency_30d: 26,
      seat_utilization_pct: 0.88,
      feature_velocity_7d_vs_30d: 1.15,
      adoption_breadth_pct: 0.85,
      support_tickets_30d: 1,
      avg_ticket_sla_hours: 2.5,
      onboarding_completion_pct: 1.0,
      tenure_days: 540,
      plan_tier: "enterprise",
      industry: "fintech",
    },
  },
  at_risk: {
    label: "At-Risk Growth",
    payload: {
      account_id: "sim_at_risk",
      arr_usd: 48000,
      recency_days: 22,
      frequency_30d: 8,
      seat_utilization_pct: 0.35,
      feature_velocity_7d_vs_30d: 0.6,
      adoption_breadth_pct: 0.4,
      support_tickets_30d: 4,
      avg_ticket_sla_hours: 18,
      onboarding_completion_pct: 0.65,
      tenure_days: 210,
      plan_tier: "growth",
      industry: "devtools",
    },
  },
  critical: {
    label: "Critical Onboarding",
    payload: {
      account_id: "sim_critical",
      arr_usd: 36000,
      recency_days: 48,
      frequency_30d: 2,
      seat_utilization_pct: 0.12,
      feature_velocity_7d_vs_30d: 0.2,
      adoption_breadth_pct: 0.15,
      support_tickets_30d: 9,
      avg_ticket_sla_hours: 42,
      onboarding_completion_pct: 0.25,
      tenure_days: 45,
      plan_tier: "starter",
      industry: "ecommerce",
    },
  },
};

const fmtCurrency = (val: number | null | undefined) =>
  val == null ? "—" : `$${val.toLocaleString(undefined, { maximumFractionDigits: 0 })}`;

const fmtPct = (val: number | null | undefined) =>
  val == null ? "—" : `${(val * 100).toFixed(1)}%`;

type SortKey = "arr_usd" | "latest_churn_probability" | "expected_save_value_usd";

export default function App() {
  const [tab, setTab] = useState<"accounts" | "strategies" | "simulator" | "info">("accounts");
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [evalMetrics, setEvalMetrics] = useState<ModelEvaluationResponse | null>(null);
  const [customers, setCustomers] = useState<CustomerSummary[]>([]);
  const [totalCustomers, setTotalCustomers] = useState(0);
  const [strategies, setStrategies] = useState<StrategiesResponse | null>(null);
  const [riskFilter, setRiskFilter] = useState("all");
  const [search, setSearch] = useState("");
  const [sortBy, setSortBy] = useState<SortKey>("latest_churn_probability");
  const [sortAsc, setSortAsc] = useState(false);
  const [selectedId, setSelectedId] = useState<string | null>(null);
  const [explanation, setExplanation] = useState<ExplainResponse | null>(null);
  const [explainLoading, setExplainLoading] = useState(false);
  const [dispatchMsg, setDispatchMsg] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);

  const [budgetInput, setBudgetInput] = useState<string>("");
  const [minEsvInput, setMinEsvInput] = useState<string>("");
  const [simInput, setSimInput] = useState<PredictRequestPayload>(SIM_PRESETS.at_risk.payload);
  const [simResult, setSimResult] = useState<PredictResponse | null>(null);

  useEffect(() => {
    Promise.all([api.health(), api.modelEvaluation(), api.strategies(50)])
      .then(([h, m, s]) => {
        setHealth(h);
        setEvalMetrics(m);
        setStrategies(s);
      })
      .catch((e: unknown) => setError(String(e)));
  }, []);

  useEffect(() => {
    api
      .customers({ risk_tier: riskFilter, search, limit: 100 })
      .then((res) => {
        setCustomers(res.customers);
        setTotalCustomers(res.total);
        const stillExists = res.customers.some((c) => c.account_id === selectedId);
        if (!stillExists) {
          setSelectedId(res.customers[0]?.account_id ?? null);
          if (res.customers.length === 0) setExplanation(null);
        }
      })
      .catch((e: unknown) => setError(String(e)));
  }, [riskFilter, search]);

  useEffect(() => {
    if (!selectedId) return;
    setExplainLoading(true);
    setDispatchMsg(null);
    api
      .explain(selectedId)
      .then(setExplanation)
      .catch((e: unknown) => setError(String(e)))
      .finally(() => setExplainLoading(false));
  }, [selectedId]);

  const sortedCustomers = useMemo(() => {
    return [...customers].sort((a, b) => {
      const av = a[sortBy] ?? -1;
      const bv = b[sortBy] ?? -1;
      return sortAsc ? av - bv : bv - av;
    });
  }, [customers, sortBy, sortAsc]);

  const toggleSort = (key: SortKey) => {
    if (sortBy === key) {
      setSortAsc(!sortAsc);
    } else {
      setSortBy(key);
      setSortAsc(false);
    }
  };

  const handleDispatch = async (accountId: string, playbook: string, channel: string) => {
    try {
      const res = await api.dispatchOutreach(accountId, playbook, channel);
      setDispatchMsg(`Outreach dispatched (${res.status}) for ${res.account_id}`);
      const updated = await api.strategies(50);
      setStrategies(updated);
    } catch (e: unknown) {
      setError(String(e));
    }
  };

  const handleOptimizeStrategies = async () => {
    try {
      const budget = budgetInput.trim() ? Number(budgetInput) : null;
      const minEsv = minEsvInput.trim() ? Number(minEsvInput) : null;
      const res = await api.prioritizeStrategies({
        budget_usd: budget !== null && Number.isFinite(budget) ? budget : null,
        min_expected_save_value: minEsv !== null && Number.isFinite(minEsv) ? minEsv : null,
        max_plays: 50,
      });
      setStrategies(res);
    } catch (e: unknown) {
      setError(String(e));
    }
  };

  const handleSimulate = async () => {
    try {
      const res = await api.predict(simInput);
      setSimResult(res);
    } catch (e: unknown) {
      setError(String(e));
    }
  };

  const highRiskCount = customers.filter(
    (c) => c.risk_tier === "critical" || c.risk_tier === "high",
  ).length;

  const maxAbsShap = useMemo(() => {
    if (!explanation?.shap_attributions.length) return 1;
    return Math.max(...explanation.shap_attributions.map((d) => Math.abs(d.shap_value)), 0.01);
  }, [explanation]);

  return (
    <div className="min-h-screen bg-slate-950 text-slate-100">
      <header className="border-b border-slate-800 bg-slate-900/75 backdrop-blur">
        <div className="mx-auto flex max-w-7xl flex-wrap items-center justify-between gap-4 px-6 py-4">
          <div className="flex items-center gap-3">
            <div className="flex h-10 w-10 items-center justify-center rounded-xl bg-indigo-500/20 text-indigo-400">
              <ShieldAlert className="h-5 w-5" />
            </div>
            <div>
              <h1 className="text-lg font-semibold tracking-tight">Churn Decision Engine</h1>
              <p className="text-xs text-slate-400">
                Explainable AI Retention &amp; Expected Save Value Prioritization
              </p>
            </div>
          </div>

          <div className="flex flex-wrap items-center gap-2.5 text-xs">
            <span className="inline-flex items-center gap-1.5 rounded-full border border-slate-700 bg-slate-800 px-3 py-1">
              <CheckCircle2
                className={`h-3.5 w-3.5 ${health?.status === "ok" ? "text-emerald-400" : "text-rose-400"}`}
              />
              API: {health?.status ?? "connecting"} ({health?.model_mode ?? "—"})
            </span>
            {evalMetrics?.roc_auc != null && (
              <span className="rounded-full border border-indigo-500/30 bg-indigo-500/10 px-3 py-1 text-indigo-300">
                ROC-AUC {evalMetrics.roc_auc.toFixed(3)} · F1 {(evalMetrics.f1 ?? 0).toFixed(3)}
              </span>
            )}
          </div>
        </div>
      </header>

      <main className="mx-auto max-w-7xl space-y-6 px-6 py-6">
        {error && (
          <div className="flex items-center justify-between rounded-lg border border-rose-500/40 bg-rose-500/10 px-4 py-3 text-sm text-rose-200">
            <span>{error}</span>
            <button onClick={() => setError(null)} className="text-xs underline">
              Dismiss
            </button>
          </div>
        )}

        <section className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-4">
          <KpiCard icon={<Users className="h-4 w-4 text-sky-400" />} label="Tracked Accounts" value={String(totalCustomers)} />
          <KpiCard icon={<AlertTriangle className="h-4 w-4 text-rose-400" />} label="High / Critical Risk" value={String(highRiskCount)} />
          <KpiCard
            icon={<DollarSign className="h-4 w-4 text-emerald-400" />}
            label="Total Expected Save Value"
            value={fmtCurrency(strategies?.total_expected_save_value_usd)}
          />
          <KpiCard
            icon={<Activity className="h-4 w-4 text-indigo-400" />}
            label="Model Brier / PR-AUC"
            value={
              evalMetrics?.brier_score != null
                ? `${evalMetrics.brier_score.toFixed(4)} / ${(evalMetrics.pr_auc ?? 0).toFixed(3)}`
                : "Pending"
            }
          />
        </section>

        <nav className="flex gap-2 border-b border-slate-800 pb-2">
          {(
            [
              ["accounts", "Accounts & TreeSHAP", Users],
              ["strategies", "Save Strategies", Sparkles],
              ["simulator", "What-If Simulator", Sliders],
              ["info", "Project Info & Guide", BookOpen],
            ] as const
          ).map(([key, label, Icon]) => (
            <button
              key={key}
              onClick={() => setTab(key)}
              className={`inline-flex items-center gap-2 rounded-lg px-4 py-2 text-sm font-medium transition ${
                tab === key
                  ? "bg-indigo-600 text-white"
                  : "text-slate-400 hover:bg-slate-800 hover:text-slate-200"
              }`}
            >
              <Icon className="h-4 w-4" />
              {label}
            </button>
          ))}
        </nav>

        {tab === "accounts" && (
          <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
            <div className="space-y-4 lg:col-span-7">
              <div className="flex flex-wrap items-center gap-3">
                <div className="relative flex-1">
                  <Search className="absolute top-2.5 left-3 h-4 w-4 text-slate-400" />
                  <input
                    value={search}
                    onChange={(e) => setSearch(e.target.value)}
                    placeholder="Search account ID or company..."
                    className="w-full rounded-lg border border-slate-700 bg-slate-900 py-2 pr-3 pl-9 text-sm focus:border-indigo-500 focus:outline-none"
                  />
                </div>
                <select
                  value={riskFilter}
                  onChange={(e) => setRiskFilter(e.target.value)}
                  className="rounded-lg border border-slate-700 bg-slate-900 px-3 py-2 text-sm"
                >
                  <option value="all">All Risk Tiers</option>
                  <option value="critical">Critical</option>
                  <option value="high">High</option>
                  <option value="medium">Medium</option>
                  <option value="low">Low</option>
                </select>
              </div>

              <div className="overflow-hidden rounded-xl border border-slate-800 bg-slate-900/60">
                <table className="w-full text-left text-sm">
                  <thead className="border-b border-slate-800 bg-slate-900 text-xs uppercase text-slate-400">
                    <tr>
                      <th className="px-4 py-3">Account</th>
                      <th className="cursor-pointer px-4 py-3 hover:text-slate-200" onClick={() => toggleSort("arr_usd")}>
                        <span className="inline-flex items-center gap-1">ARR <ArrowUpDown className="h-3 w-3" /></span>
                      </th>
                      <th className="cursor-pointer px-4 py-3 hover:text-slate-200" onClick={() => toggleSort("latest_churn_probability")}>
                        <span className="inline-flex items-center gap-1">Churn Prob <ArrowUpDown className="h-3 w-3" /></span>
                      </th>
                      <th className="px-4 py-3">Risk</th>
                      <th className="cursor-pointer px-4 py-3 hover:text-slate-200" onClick={() => toggleSort("expected_save_value_usd")}>
                        <span className="inline-flex items-center gap-1">ESV <ArrowUpDown className="h-3 w-3" /></span>
                      </th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-800/70">
                    {sortedCustomers.map((c) => {
                      const tier = c.risk_tier ?? "low";
                      const active = selectedId === c.account_id;
                      return (
                        <tr
                          key={c.account_id}
                          onClick={() => setSelectedId(c.account_id)}
                          className={`cursor-pointer transition ${
                            active ? "bg-indigo-500/15" : "hover:bg-slate-800/50"
                          }`}
                        >
                          <td className="px-4 py-3">
                            <div className="font-medium text-slate-100">{c.company_name}</div>
                            <div className="text-xs text-slate-400">
                              {c.account_id} · {c.plan_tier} · {c.industry}
                            </div>
                          </td>
                          <td className="px-4 py-3">{fmtCurrency(c.arr_usd)}</td>
                          <td className="px-4 py-3 font-mono">{fmtPct(c.latest_churn_probability)}</td>
                          <td className="px-4 py-3">
                            <span
                              className={`inline-block rounded-full border px-2.5 py-0.5 text-xs capitalize ${RISK_BADGE[tier] ?? RISK_BADGE.low}`}
                            >
                              {tier}
                            </span>
                          </td>
                          <td className="px-4 py-3 text-emerald-300">
                            {fmtCurrency(c.expected_save_value_usd)}
                          </td>
                        </tr>
                      );
                    })}
                    {sortedCustomers.length === 0 && (
                      <tr>
                        <td colSpan={5} className="px-4 py-8 text-center text-slate-500">
                          No accounts match the current filter.
                        </td>
                      </tr>
                    )}
                  </tbody>
                </table>
              </div>
            </div>

            <div className="rounded-xl border border-slate-800 bg-slate-900/60 p-5 lg:col-span-5">
              {explainLoading && <p className="text-sm text-slate-400">Computing TreeSHAP &amp; recourse...</p>}
              {!explainLoading && !explanation && (
                <p className="text-sm text-slate-400">Select an account to inspect TreeSHAP drivers and recourse.</p>
              )}
              {!explainLoading && explanation && (
                <div className="space-y-5">
                  <div className="flex items-start justify-between">
                    <div>
                      <h2 className="text-base font-semibold">{explanation.account_id}</h2>
                      <p className="text-xs text-slate-400">
                        Model: {explanation.model_version} · Backend: {explanation.backend}
                      </p>
                    </div>
                    <div className="text-right">
                      <div className="text-2xl font-bold text-rose-300">
                        {fmtPct(explanation.churn_probability)}
                      </div>
                      <span
                        className={`inline-block rounded-full border px-2 py-0.5 text-xs capitalize ${RISK_BADGE[explanation.risk_tier] ?? RISK_BADGE.low}`}
                      >
                        {explanation.risk_tier}
                      </span>
                    </div>
                  </div>

                  <div>
                    <div className="mb-2 flex items-center justify-between text-xs">
                      <span className="font-semibold uppercase tracking-wider text-slate-400">
                        TreeSHAP Attribution Waterfall
                      </span>
                      <span className="text-slate-500">← Retains | Churn Risk →</span>
                    </div>
                    <div className="space-y-2.5">
                      {explanation.shap_attributions.map((d) => {
                        const positive = d.shap_value >= 0;
                        const pctWidth = Math.min((Math.abs(d.shap_value) / maxAbsShap) * 50, 50);
                        return (
                          <div key={d.feature} className="text-xs">
                            <div className="mb-1 flex justify-between text-slate-300">
                              <span>
                                {d.feature} <span className="text-slate-500">({String(d.value)})</span>
                              </span>
                              <span className={positive ? "text-rose-300" : "text-emerald-300"}>
                                {positive ? "+" : ""}
                                {d.shap_value.toFixed(4)}
                              </span>
                            </div>
                            <div className="relative h-2 w-full rounded bg-slate-800">
                              <div className="absolute top-0 left-1/2 h-2 w-px bg-slate-600" />
                              <div
                                className={`absolute top-0 h-2 rounded ${positive ? "bg-rose-500" : "bg-emerald-500"}`}
                                style={{
                                  width: `${Math.max(pctWidth, 3)}%`,
                                  left: positive ? "50%" : `${50 - Math.max(pctWidth, 3)}%`,
                                }}
                              />
                            </div>
                          </div>
                        );
                      })}
                    </div>
                  </div>

                  <div className="rounded-lg border border-slate-800 bg-slate-950/60 p-3">
                    <div className="text-xs font-semibold text-indigo-300">
                      Recommended Save Play: {explanation.recommended_playbook}
                    </div>
                    <p className="mt-1 text-xs text-slate-400">{explanation.rationale}</p>
                    <button
                      onClick={() =>
                        handleDispatch(
                          explanation.account_id,
                          explanation.recommended_playbook,
                          explanation.channel,
                        )
                      }
                      className="mt-3 inline-flex items-center gap-1.5 rounded-lg bg-indigo-600 px-3 py-1.5 text-xs font-medium text-white hover:bg-indigo-500"
                    >
                      <Send className="h-3.5 w-3.5" />
                      Dispatch via {explanation.channel}
                    </button>
                    {dispatchMsg && <p className="mt-2 text-xs text-emerald-400">{dispatchMsg}</p>}
                  </div>

                  {explanation.counterfactuals.length > 0 && (
                    <div>
                      <h3 className="mb-2 text-xs font-semibold uppercase tracking-wider text-slate-400">
                        Actionable Counterfactual Recourse
                      </h3>
                      <div className="space-y-2">
                        {explanation.counterfactuals.map((cf, idx) => (
                          <div
                            key={idx}
                            className="rounded-lg border border-slate-800 bg-slate-950/50 p-3 text-xs"
                          >
                            <div className="mb-1.5 font-medium text-emerald-300">
                              Option {idx + 1} → Target Churn Prob {fmtPct(cf.churn_probability)}
                            </div>
                            <div className="flex flex-wrap gap-1.5">
                              {Object.entries(cf.changes).map(([feat, delta]) => (
                                <span
                                  key={feat}
                                  className="rounded border border-slate-700 bg-slate-900 px-2 py-0.5 text-slate-300"
                                >
                                  <span className="text-slate-400">{feat}:</span>{" "}
                                  {delta.from ?? "?"} → <strong className="text-emerald-300">{delta.to ?? "?"}</strong>
                                </span>
                              ))}
                            </div>
                          </div>
                        ))}
                      </div>
                    </div>
                  )}
                </div>
              )}
            </div>
          </div>
        )}

        {tab === "strategies" && strategies && (
          <div className="space-y-4">
            <div className="flex flex-wrap items-end gap-3 rounded-xl border border-slate-800 bg-slate-900/60 p-4 text-xs">
              <label className="space-y-1">
                <span className="block text-slate-400">Intervention Budget (USD)</span>
                <input
                  type="number"
                  min={0}
                  placeholder="e.g. 5000"
                  value={budgetInput}
                  onChange={(e) => setBudgetInput(e.target.value)}
                  className="rounded-lg border border-slate-700 bg-slate-950 px-3 py-1.5 text-sm"
                />
              </label>
              <label className="space-y-1">
                <span className="block text-slate-400">Min Expected Save Value (USD)</span>
                <input
                  type="number"
                  min={0}
                  placeholder="e.g. 1000"
                  value={minEsvInput}
                  onChange={(e) => setMinEsvInput(e.target.value)}
                  className="rounded-lg border border-slate-700 bg-slate-950 px-3 py-1.5 text-sm"
                />
              </label>
              <button
                onClick={handleOptimizeStrategies}
                className="rounded-lg bg-indigo-600 px-4 py-2 text-xs font-medium text-white hover:bg-indigo-500"
              >
                Optimize Queue
              </button>
              <span className="ml-auto text-slate-400">
                Total Cost: <strong>{fmtCurrency(strategies.total_intervention_cost_usd)}</strong> ·
                Total ESV: <strong className="text-emerald-300">{fmtCurrency(strategies.total_expected_save_value_usd)}</strong>
              </span>
            </div>

            <div className="overflow-hidden rounded-xl border border-slate-800 bg-slate-900/60">
              <table className="w-full text-left text-sm">
                <thead className="border-b border-slate-800 bg-slate-900 text-xs uppercase text-slate-400">
                  <tr>
                    <th className="px-4 py-3">Rank</th>
                    <th className="px-4 py-3">Account</th>
                    <th className="px-4 py-3">Playbook</th>
                    <th className="px-4 py-3">Expected Save Value</th>
                    <th className="px-4 py-3">ROI</th>
                    <th className="px-4 py-3">Status</th>
                    <th className="px-4 py-3">Action</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-800/70">
                  {strategies.strategies.map((s) => (
                    <tr key={`${s.account_id}-${s.priority_rank}`} className="hover:bg-slate-800/40">
                      <td className="px-4 py-3 font-mono text-slate-400">#{s.priority_rank}</td>
                      <td className="px-4 py-3 font-medium">{s.account_id}</td>
                      <td className="px-4 py-3">
                        <div>{s.playbook_name}</div>
                        <div className="text-xs text-slate-400">{s.channel}</div>
                      </td>
                      <td className="px-4 py-3 font-semibold text-emerald-300">
                        {fmtCurrency(s.expected_save_value_usd)}
                      </td>
                      <td className="px-4 py-3 font-mono">{s.roi_multiple.toFixed(1)}x</td>
                      <td className="px-4 py-3">
                        <span className="rounded-full border border-slate-700 bg-slate-800 px-2.5 py-0.5 text-xs">
                          {s.status}
                        </span>
                      </td>
                      <td className="px-4 py-3">
                        <button
                          onClick={() => handleDispatch(s.account_id, s.playbook_name, s.channel)}
                          className="rounded border border-indigo-500/40 bg-indigo-500/10 px-2.5 py-1 text-xs text-indigo-300 hover:bg-indigo-500/20"
                        >
                          Dispatch
                        </button>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        )}

        {tab === "simulator" && (
          <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
            <div className="space-y-4 rounded-xl border border-slate-800 bg-slate-900/60 p-5">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <h2 className="text-base font-semibold">Live Churn &amp; Save-Value Simulator</h2>
                <div className="flex flex-wrap gap-1.5">
                  {Object.entries(SIM_PRESETS).map(([k, preset]) => (
                    <button
                      key={k}
                      onClick={() => setSimInput(preset.payload)}
                      className="rounded-md border border-slate-700 bg-slate-800 px-2.5 py-1 text-xs text-slate-300 hover:border-indigo-500"
                    >
                      {preset.label}
                    </button>
                  ))}
                </div>
              </div>

              <div className="grid grid-cols-2 gap-3 text-sm">
                {(
                  [
                    ["arr_usd", "ARR (USD)"],
                    ["recency_days", "Recency (days)"],
                    ["frequency_30d", "Frequency (30d)"],
                    ["seat_utilization_pct", "Seat Utilization (0-1)"],
                    ["feature_velocity_7d_vs_30d", "Feature Velocity"],
                    ["onboarding_completion_pct", "Onboarding (0-1)"],
                    ["support_tickets_30d", "Support Tickets (30d)"],
                    ["avg_ticket_sla_hours", "Avg Ticket SLA (hrs)"],
                  ] as const
                ).map(([field, label]) => (
                  <label key={field} className="space-y-1">
                    <span className="text-xs text-slate-400">{label}</span>
                    <input
                      type="number"
                      step="any"
                      value={simInput[field]}
                      onChange={(e) => {
                        const val = Number(e.target.value);
                        setSimInput({ ...simInput, [field]: Number.isFinite(val) ? val : 0 });
                      }}
                      className="w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-1.5 text-sm"
                    />
                  </label>
                ))}
              </div>
              <button
                onClick={handleSimulate}
                className="inline-flex items-center gap-2 rounded-lg bg-indigo-600 px-4 py-2 text-sm font-medium text-white hover:bg-indigo-500"
              >
                <Play className="h-4 w-4" />
                Run Live Prediction
              </button>
            </div>

            <div className="rounded-xl border border-slate-800 bg-slate-900/60 p-5">
              {!simResult ? (
                <p className="text-sm text-slate-400">
                  Choose a preset or adjust behavioral levers and click &ldquo;Run Live Prediction&rdquo; to score via{" "}
                  <code>/api/predict</code>.
                </p>
              ) : (
                <div className="space-y-4">
                  <div className="flex items-center justify-between">
                    <div>
                      <div className="text-xs text-slate-400">Predicted Churn Probability</div>
                      <div className="text-3xl font-bold text-rose-300">
                        {fmtPct(simResult.churn_probability)}
                      </div>
                    </div>
                    <div className="text-right">
                      <div className="text-xs text-slate-400">Expected Save Value</div>
                      <div className="text-2xl font-bold text-emerald-300">
                        {fmtCurrency(simResult.expected_save_value_usd)}
                      </div>
                    </div>
                  </div>
                  <div className="text-xs text-slate-300">
                    Playbook: <strong>{simResult.recommended_playbook}</strong> ({simResult.channel}) ·
                    Model: {simResult.model_version}
                  </div>
                  {simResult.top_shap_drivers.length > 0 && (
                    <div className="space-y-1.5 border-t border-slate-800 pt-3">
                      <div className="text-xs font-semibold uppercase tracking-wider text-slate-400">
                        Top TreeSHAP Drivers
                      </div>
                      {simResult.top_shap_drivers.map((d) => (
                        <div key={d.feature} className="flex justify-between text-xs">
                          <span className="text-slate-300">
                            {d.feature} ({String(d.value)})
                          </span>
                          <span className={d.shap_value >= 0 ? "text-rose-300" : "text-emerald-300"}>
                            {d.shap_value >= 0 ? "+" : ""}
                            {d.shap_value.toFixed(4)}
                          </span>
                        </div>
                      ))}
                    </div>
                  )}
                </div>
              )}
            </div>
          </div>
        )}

        {tab === "info" && (
          <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
            <div className="space-y-4 rounded-xl border border-slate-800 bg-slate-900/60 p-6">
              <h2 className="text-base font-semibold text-slate-100">What This Project Does</h2>
              <p className="text-sm leading-relaxed text-slate-300">
                <strong>Churn Decision Engine</strong> is an explainable AI retention platform for B2B SaaS teams.
                It predicts which accounts are likely to churn, explains <em>why</em> using TreeSHAP feature
                attributions, generates actionable counterfactual recourse (with immutable firmographics locked),
                and prioritizes Customer Success outreach by <strong>Expected Save Value</strong>.
              </p>
              <div className="space-y-2 rounded-lg border border-slate-800 bg-slate-950/60 p-4 text-xs text-slate-300">
                <div className="font-semibold text-indigo-300">Decision Formula</div>
                <code>Expected Save Value = P(churn) × ARR × expected_save_lift − intervention_cost</code>
                <p className="text-slate-400">
                  Accounts are ranked by net expected value so retention budgets target high-impact saves first.
                </p>
              </div>
              <div className="space-y-2 text-xs text-slate-300">
                <div className="font-semibold uppercase tracking-wider text-slate-400">How to Use Each Tab</div>
                <ul className="list-disc space-y-1.5 pl-4">
                  <li>
                    <strong>Accounts &amp; TreeSHAP:</strong> Filter by risk tier or search by ID/company, sort by ARR,
                    Churn Prob, or ESV, and click any row to inspect local TreeSHAP drivers, counterfactual options,
                    and dispatch a save play.
                  </li>
                  <li>
                    <strong>Save Strategies:</strong> Enter an optional intervention budget or minimum ESV threshold
                    and click <em>Optimize Queue</em> to rank plays, then dispatch outreach via Slack, webhook, or SMTP.
                  </li>
                  <li>
                    <strong>What-If Simulator:</strong> Load a preset profile or adjust behavioral levers (seat
                    utilization, recency, onboarding, ticket SLA) to test live predictions and SHAP drivers.
                  </li>
                </ul>
              </div>
            </div>

            <div className="space-y-4 rounded-xl border border-slate-800 bg-slate-900/60 p-6">
              <h2 className="text-base font-semibold text-slate-100">Pipeline, CLI &amp; Architecture</h2>
              <div className="space-y-2 text-xs text-slate-300">
                <div className="font-semibold uppercase tracking-wider text-slate-400">CLI Commands</div>
                <div className="space-y-1.5 rounded-lg border border-slate-800 bg-slate-950/80 p-3 font-mono text-slate-300">
                  <div>python -m src.main --seed &nbsp;&nbsp;&nbsp;&nbsp;# Ingest RavenStack / synthetic data</div>
                  <div>python -m src.main --train &nbsp;&nbsp;&nbsp;# Walk-forward XGBoost + calibration</div>
                  <div>python -m src.main --score &nbsp;&nbsp;&nbsp;# Batch score &amp; persist save plays</div>
                  <div>python -m src.main --evaluate # Evaluate holdout ROC-AUC / F1 / Brier</div>
                </div>
              </div>
              <div className="space-y-2 text-xs text-slate-300">
                <div className="font-semibold uppercase tracking-wider text-slate-400">Core Stack</div>
                <ul className="list-disc space-y-1 pl-4 text-slate-300">
                  <li><strong>Ingestion:</strong> Scrapling (<code>src/data/scraper.py</code>) + SQLite / PostgreSQL + ClickHouse</li>
                  <li><strong>Modeling &amp; XAI:</strong> XGBoost, Logistic Regression, CalibratedClassifierCV, TreeSHAP, DiCE</li>
                  <li><strong>Serving &amp; Cache:</strong> FastAPI (<code>/api/*</code>), HybridCache (Redis + in-memory TTL)</li>
                  <li><strong>Security &amp; Ops:</strong> SHA-256 artifact verification, optional <code>API_AUTH_KEY</code>, Cloudflare One Tunnel + Access</li>
                </ul>
              </div>
            </div>
          </div>
        )}
      </main>
    </div>
  );
}

function KpiCard({ icon, label, value }: { icon: React.ReactNode; label: string; value: string }) {
  return (
    <div className="rounded-xl border border-slate-800 bg-slate-900/60 p-4">
      <div className="flex items-center justify-between text-xs text-slate-400">
        <span>{label}</span>
        {icon}
      </div>
      <div className="mt-2 text-2xl font-semibold text-slate-100">{value}</div>
    </div>
  );
}
