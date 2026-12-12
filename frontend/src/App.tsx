import { useEffect, useState } from "react";
import {
  Activity,
  AlertTriangle,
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

const fmtCurrency = (val: number | null | undefined) =>
  val == null ? "—" : `$${val.toLocaleString(undefined, { maximumFractionDigits: 0 })}`;

const fmtPct = (val: number | null | undefined) =>
  val == null ? "—" : `${(val * 100).toFixed(1)}%`;

export default function App() {
  const [tab, setTab] = useState<"accounts" | "strategies" | "simulator">("accounts");
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [evalMetrics, setEvalMetrics] = useState<ModelEvaluationResponse | null>(null);
  const [customers, setCustomers] = useState<CustomerSummary[]>([]);
  const [totalCustomers, setTotalCustomers] = useState(0);
  const [strategies, setStrategies] = useState<StrategiesResponse | null>(null);
  const [riskFilter, setRiskFilter] = useState("all");
  const [search, setSearch] = useState("");
  const [selectedId, setSelectedId] = useState<string | null>(null);
  const [explanation, setExplanation] = useState<ExplainResponse | null>(null);
  const [explainLoading, setExplainLoading] = useState(false);
  const [dispatchMsg, setDispatchMsg] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);

  const [simInput, setSimInput] = useState<PredictRequestPayload>({
    account_id: "sim_001",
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
    industry: "fintech",
  });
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
        if (!selectedId && res.customers.length > 0) {
          setSelectedId(res.customers[0].account_id);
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

  return (
    <div className="min-h-screen bg-slate-950 text-slate-100">
      <header className="border-b border-slate-800 bg-slate-900/70 backdrop-blur">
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

          <div className="flex flex-wrap items-center gap-3 text-xs">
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
                      <th className="px-4 py-3">ARR</th>
                      <th className="px-4 py-3">Churn Prob</th>
                      <th className="px-4 py-3">Risk</th>
                      <th className="px-4 py-3">ESV</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-800/70">
                    {customers.map((c) => {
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
                    {customers.length === 0 && (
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
                    <h3 className="mb-2 text-xs font-semibold uppercase tracking-wider text-slate-400">
                      Local TreeSHAP Drivers
                    </h3>
                    <div className="space-y-2">
                      {explanation.shap_attributions.map((d) => {
                        const positive = d.shap_value >= 0;
                        const width = Math.min(Math.abs(d.shap_value) * 180, 100);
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
                            <div className="h-1.5 w-full rounded bg-slate-800">
                              <div
                                className={`h-1.5 rounded ${positive ? "bg-rose-500" : "bg-emerald-500"}`}
                                style={{ width: `${Math.max(width, 6)}%` }}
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
                            <div className="mb-1 font-medium text-emerald-300">
                              Option {idx + 1} → Target Prob {fmtPct(cf.churn_probability)}
                            </div>
                            <ul className="space-y-0.5 text-slate-300">
                              {Object.entries(cf.changes).map(([feat, delta]) => (
                                <li key={feat}>
                                  <span className="text-slate-400">{feat}:</span>{" "}
                                  {JSON.stringify(delta)}
                                </li>
                              ))}
                            </ul>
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
          <div className="overflow-hidden rounded-xl border border-slate-800 bg-slate-900/60">
            <table className="w-full text-left text-sm">
              <thead className="border-b border-slate-800 bg-slate-900 text-xs uppercase text-slate-400">
                <tr>
                  <th className="px-4 py-3">Rank</th>
                  <th className="px-4 py-3">Account</th>
                  <th className="px-4 py-3">Playbook</th>
                  <th className="px-4 py-3">Channel</th>
                  <th className="px-4 py-3">Expected Save Value</th>
                  <th className="px-4 py-3">ROI</th>
                  <th className="px-4 py-3">Status</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-800/70">
                {strategies.strategies.map((s) => (
                  <tr key={`${s.account_id}-${s.priority_rank}`} className="hover:bg-slate-800/40">
                    <td className="px-4 py-3 font-mono text-slate-400">#{s.priority_rank}</td>
                    <td className="px-4 py-3 font-medium">{s.account_id}</td>
                    <td className="px-4 py-3">{s.playbook_name}</td>
                    <td className="px-4 py-3 text-xs text-slate-400">{s.channel}</td>
                    <td className="px-4 py-3 font-semibold text-emerald-300">
                      {fmtCurrency(s.expected_save_value_usd)}
                    </td>
                    <td className="px-4 py-3 font-mono">{s.roi_multiple.toFixed(1)}x</td>
                    <td className="px-4 py-3">
                      <span className="rounded-full border border-slate-700 bg-slate-800 px-2.5 py-0.5 text-xs">
                        {s.status}
                      </span>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}

        {tab === "simulator" && (
          <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
            <div className="space-y-4 rounded-xl border border-slate-800 bg-slate-900/60 p-5">
              <h2 className="text-base font-semibold">Live Churn &amp; Save-Value Simulator</h2>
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
                      onChange={(e) =>
                        setSimInput({ ...simInput, [field]: Number(e.target.value) })
                      }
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
                  Adjust behavioral levers and click &ldquo;Run Live Prediction&rdquo; to score via{" "}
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
                </div>
              )}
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
