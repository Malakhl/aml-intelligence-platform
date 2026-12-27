import React from "react";
import { Link } from "react-router-dom";
import { useQuery } from "@tanstack/react-query";
import {
  Area,
  AreaChart,
  CartesianGrid,
  Cell,
  Pie,
  PieChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import {
  ArrowRight,
  CheckCircle2,
  CircleAlert,
  FileText,
  Layers,
  Plus,
  Search,
  ShieldCheck,
  TriangleAlert,
} from "lucide-react";
import { fetchAlerts, fetchDatasets, fetchHealth, fetchInvestigations, fetchReports } from "../api/client";
import { ErrorAlert, LoadingState } from "../components/common/ErrorAlert";
import { RiskBadge, shortRecordId } from "../components/common/RiskBadge";
import { ActionPill, CHART_TOOLTIP, datasetName, formatDate, StatCard, StatusPill } from "../components/common/Ui";
import { useAmlContext } from "../context/AmlContext";
import type { RiskTier } from "../types/aml";

const TIERS: Array<{ tier: RiskTier; label: string; color: string }> = [
  { tier: "LOW", label: "Low", color: "#2f7bf6" },
  { tier: "MEDIUM", label: "Medium", color: "#1f9d8f" },
  { tier: "HIGH", label: "High", color: "#f59542" },
  { tier: "CRITICAL", label: "Critical", color: "#e02f3f" },
];
const DEPENDENCY_NAMES: Record<string, string> = { sqlite: "Database", neo4j: "Neo4j", mlflow: "MLflow" };

export function OverviewPage(): React.ReactElement {
  const { datasetId, analystName } = useAmlContext();

  const healthQuery = useQuery({ queryKey: ["health"], queryFn: ({ signal }) => fetchHealth(signal) });
  const datasetsQuery = useQuery({ queryKey: ["datasets"], queryFn: ({ signal }) => fetchDatasets(signal) });
  const topAlertsQuery = useQuery({
    queryKey: ["alerts", "overview", datasetId],
    queryFn: ({ signal }) =>
      fetchAlerts(
        { dataset_id: datasetId, page: 1, page_size: 200, sort_by: "risk_score", sort_order: "desc" },
        signal,
      ),
  });
  const investigationsQuery = useQuery({
    queryKey: ["investigations", "overview"],
    queryFn: ({ signal }) => fetchInvestigations({ page: 1, page_size: 5 }, signal),
  });
  const reportsQuery = useQuery({
    queryKey: ["reports", "overview"],
    queryFn: ({ signal }) => fetchReports({ page: 1, page_size: 1 }, signal),
  });

  if (datasetsQuery.isLoading) {
    return <LoadingState label="Loading the overview..." />;
  }
  if (datasetsQuery.error) {
    return (
      <ErrorAlert
        error={datasetsQuery.error}
        titleFallback="The backend is not reachable"
        onRetry={() => void datasetsQuery.refetch()}
      />
    );
  }

  const datasets = datasetsQuery.data ?? [];
  const counts = datasets.find((d) => d.dataset_id === datasetId)?.scored_counts_by_tier ?? {};
  const scored = Object.values(counts).reduce((a, b) => a + b, 0);
  const elevated = (counts.HIGH ?? 0) + (counts.CRITICAL ?? 0);
  const allElevated = datasets.reduce(
    (sum, d) => sum + (d.scored_counts_by_tier.HIGH ?? 0) + (d.scored_counts_by_tier.CRITICAL ?? 0),
    0,
  );
  const tierData = TIERS.map((t) => ({ ...t, count: counts[t.tier] ?? 0 }));

  const byStep = new Map<number, { count: number; peak: number }>();
  for (const item of topAlertsQuery.data?.items ?? []) {
    const old = byStep.get(item.temporal_index) ?? { count: 0, peak: 0 };
    byStep.set(item.temporal_index, { count: old.count + 1, peak: Math.max(old.peak, item.risk_score) });
  }
  const trend = [...byStep.entries()].sort((a, b) => a[0] - b[0]).map(([step, v]) => ({ step, ...v }));
  const topAlerts = (topAlertsQuery.data?.items ?? []).slice(0, 5);
  const investigations = investigationsQuery.data?.items ?? [];

  const health = [
    { name: "API", ok: healthQuery.isSuccess },
    ...Object.entries(healthQuery.data?.dependencies ?? {}).map(([name, dep]) => ({
      name: DEPENDENCY_NAMES[name] ?? name,
      ok: dep.status === "healthy" || dep.status === "ok",
    })),
  ];

  return (
    <div className="space-y-5">
      <section className="relative overflow-hidden rounded-xl bg-gradient-to-r from-brand-900 via-brand-700 to-brand-500 px-6 py-7 text-white">
        <ShieldCheck className="absolute -right-4 -top-8 h-52 w-52 text-white/10" aria-hidden />
        <ShieldCheck className="absolute right-44 top-6 hidden h-28 w-28 text-white/10 md:block" aria-hidden />
        <h1 className="relative text-2xl font-bold tracking-tight">Welcome back, {analystName.split(" ")[0]} 👋</h1>
        <p className="relative mt-1 text-sm text-blue-100">
          Here is the state of your AML platform. The charts show {datasetName(datasetId)}.
        </p>
      </section>

      <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 xl:grid-cols-4">
        <StatCard icon={Layers} tone="blue" value={String(datasets.length)} label="Datasets" />
        <StatCard icon={TriangleAlert} tone="red" value={allElevated.toLocaleString("en-US")} label="High or critical alerts" />
        <StatCard
          icon={Search}
          tone="teal"
          value={investigationsQuery.data ? investigationsQuery.data.total.toLocaleString("en-US") : "–"}
          label="Investigations"
        />
        <StatCard
          icon={FileText}
          tone="violet"
          value={reportsQuery.data ? reportsQuery.data.total.toLocaleString("en-US") : "–"}
          label="SAR reports"
        />
      </div>

      <div className="grid grid-cols-1 gap-5 xl:grid-cols-12">
        <section className="panel-card xl:col-span-6">
          <div className="panel-header">
            <div>
              <h2 className="font-semibold text-slate-900">Highest-Risk Alerts Over Time</h2>
              <p className="text-xs text-slate-600">
                Top 200 alerts: count and peak score per unique step ({datasetId === "paysim" ? "1 step = 1 hour" : "1 step ≈ 2 weeks"})
              </p>
            </div>
          </div>
          <div
            className="h-64 p-4"
            data-testid="overview-temporal-chart"
            data-steps={trend.map((d) => d.step).join(",")}
          >
            <ResponsiveContainer width="100%" height="100%">
              <AreaChart data={trend} margin={{ top: 8, right: 12, left: -18, bottom: 0 }}>
                <defs>
                  <linearGradient id="alert-fill" x1="0" y1="0" x2="0" y2="1">
                    <stop offset="0%" stopColor="#2f7bf6" stopOpacity={0.3} />
                    <stop offset="100%" stopColor="#2f7bf6" stopOpacity={0.03} />
                  </linearGradient>
                </defs>
                <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" vertical={false} />
                <XAxis dataKey="step" tick={{ fill: "#475569", fontSize: 11 }} tickLine={false} />
                <YAxis allowDecimals={false} tick={{ fill: "#475569", fontSize: 11 }} tickLine={false} axisLine={false} />
                <Tooltip
                  contentStyle={CHART_TOOLTIP}
                  labelFormatter={(step) => `Step ${step}`}
                  formatter={(value, _name, item) => [`${value} (peak score ${item.payload.peak.toFixed(1)})`, "Alerts"]}
                />
                <Area isAnimationActive={false} dataKey="count" stroke="#2f7bf6" strokeWidth={2} fill="url(#alert-fill)" dot={{ r: 2.5, fill: "#2f7bf6" }} />
              </AreaChart>
            </ResponsiveContainer>
          </div>
        </section>

        <section className="panel-card xl:col-span-3">
          <div className="panel-header">
            <h2 className="font-semibold text-slate-900">Risk Distribution</h2>
          </div>
          <div className="flex flex-col items-center gap-3 p-4">
            <div className="relative h-36 w-36">
              <ResponsiveContainer width="100%" height="100%">
                <PieChart>
                  <Pie isAnimationActive={false} data={tierData} dataKey="count" nameKey="label" innerRadius="70%" outerRadius="100%" startAngle={90} endAngle={-270}>
                    {tierData.map((t) => (
                      <Cell key={t.tier} fill={t.color} />
                    ))}
                  </Pie>
                  <Tooltip contentStyle={CHART_TOOLTIP} formatter={(v) => Number(v).toLocaleString("en-US")} />
                </PieChart>
              </ResponsiveContainer>
              <div className="pointer-events-none absolute inset-0 flex flex-col items-center justify-center text-center">
                <span className="text-xl font-bold">{scored ? `${((elevated / scored) * 100).toFixed(1)}%` : "–"}</span>
                <span className="text-[11px] leading-tight text-slate-600">high or<br />critical</span>
              </div>
            </div>
            <ul className="w-full space-y-1.5 text-sm">
              {tierData.map((t) => (
                <li key={t.tier} className="flex items-center justify-between">
                  <span className="flex items-center gap-2 text-slate-700">
                    <span className="h-2.5 w-2.5 rounded-full" style={{ backgroundColor: t.color }} />
                    {t.label}
                  </span>
                  <span className="tabular-nums text-slate-900">{t.count.toLocaleString("en-US")}</span>
                </li>
              ))}
            </ul>
          </div>
        </section>

        <div className="space-y-5 xl:col-span-3">
          <section className="panel-card p-5">
            <h2 className="mb-3 font-semibold text-slate-900">Quick Action</h2>
            <Link to="/investigations" className="btn-primary w-full">
              <Plus className="h-4 w-4" /> New Investigation
            </Link>
          </section>
          <section className="panel-card p-5">
            <h2 className="mb-3 font-semibold text-slate-900">System Health</h2>
            {healthQuery.isLoading ? (
              <p className="text-sm text-slate-600">Checking...</p>
            ) : (
              <ul className="space-y-3 text-sm text-slate-700">
                {health.map((item) => (
                  <li key={item.name} className="flex items-center gap-2.5">
                    {item.ok ? (
                      <CheckCircle2 className="h-5 w-5 text-emerald-600" />
                    ) : (
                      <CircleAlert className="h-5 w-5 text-rose-600" />
                    )}
                    {item.name} {item.ok ? "online" : "not available"}
                  </li>
                ))}
              </ul>
            )}
          </section>
        </div>
      </div>

      <section className="panel-card overflow-hidden">
        <div className="panel-header">
          <h2 className="font-semibold text-slate-900">Recent Investigations</h2>
          <Link to="/investigations" className="inline-flex items-center gap-1 text-sm font-medium text-brand-600 hover:underline">
            View all <ArrowRight className="h-4 w-4" />
          </Link>
        </div>
        {investigationsQuery.error ? (
          <div className="p-4"><ErrorAlert error={investigationsQuery.error} titleFallback="Investigations could not be loaded" /></div>
        ) : investigations.length === 0 ? (
          <p className="p-6 text-center text-sm text-slate-600">
            {investigationsQuery.isLoading ? "Loading..." : "No investigation yet. Start one with New Investigation."}
          </p>
        ) : (
          <div className="overflow-x-auto">
            <table className="data-table">
              <thead>
                <tr>
                  <th>Investigation</th><th>Dataset</th><th>Transaction</th><th>Suggested action</th><th>Status</th><th>Date</th>
                </tr>
              </thead>
              <tbody>
                {investigations.map((inv) => (
                  <tr key={inv.investigation_id} className="hover:bg-brand-50/60">
                    <td>
                      <Link className="font-medium text-brand-600 hover:underline" to={`/cases/${inv.dataset_id}/${encodeURIComponent(inv.record_id)}?inv=${encodeURIComponent(inv.investigation_id)}`}>
                        {shortRecordId(inv.investigation_id, 12, 5)}
                      </Link>
                    </td>
                    <td>{datasetName(inv.dataset_id)}</td>
                    <td title={inv.record_id}>{shortRecordId(inv.record_id, 6, 6)}</td>
                    <td><ActionPill action={inv.recommended_action} /></td>
                    <td><StatusPill status={inv.status} /></td>
                    <td className="whitespace-nowrap">{formatDate(inv.created_at)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </section>

      <section className="panel-card overflow-hidden">
        <div className="panel-header">
          <h2 className="font-semibold text-slate-900">Alerts to Review First</h2>
          <Link to="/alerts" className="inline-flex items-center gap-1 text-sm font-medium text-brand-600 hover:underline">
            View all <ArrowRight className="h-4 w-4" />
          </Link>
        </div>
        {topAlertsQuery.error ? (
          <div className="p-4"><ErrorAlert error={topAlertsQuery.error} titleFallback="Alerts could not be loaded" /></div>
        ) : topAlerts.length === 0 ? (
          <p className="p-6 text-center text-sm text-slate-600">
            {topAlertsQuery.isLoading ? "Loading..." : `No scored transaction for ${datasetName(datasetId)}.`}
          </p>
        ) : (
          <ul className="divide-y divide-slate-100">
            {topAlerts.map((item) => (
              <li key={item.record_id} className="flex flex-wrap items-center justify-between gap-3 px-5 py-3 text-sm">
                <span className="min-w-0 truncate text-slate-800">{item.entity_focus_label}</span>
                <span className="flex items-center gap-3">
                  <RiskBadge tier={item.risk_tier} score={item.risk_score} />
                  <Link to={`/cases/${item.dataset_id}/${encodeURIComponent(item.record_id)}`} className="btn-light">
                    Open
                  </Link>
                </span>
              </li>
            ))}
          </ul>
        )}
      </section>
    </div>
  );
}
