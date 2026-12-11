import React, { useState } from "react";
import { Link } from "react-router-dom";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { ArrowRight, CheckCircle2, Database, Play, Server, ShieldAlert } from "lucide-react";
import {
  fetchAlerts,
  fetchDatasets,
  fetchHealth,
  fetchIngestJob,
  fetchInvestigations,
  triggerIngest,
} from "../api/client";
import { ErrorAlert, LoadingState } from "../components/common/ErrorAlert";
import { DispositionBadge, OntologyPill, RiskBadge, shortRecordId } from "../components/common/RiskBadge";
import { useAmlContext } from "../context/AmlContext";
import type { RiskTier } from "../types/aml";

const TIER_ORDER: RiskTier[] = ["CRITICAL", "HIGH", "MEDIUM", "LOW"];
const TIER_COLORS: Record<RiskTier, string> = {
  CRITICAL: "#f43f5e",
  HIGH: "#f59e0b",
  MEDIUM: "#38bdf8",
  LOW: "#10b981",
};

export function OverviewPage(): React.ReactElement {
  const { datasetId } = useAmlContext();
  const queryClient = useQueryClient();
  const [activeJobId, setActiveJobId] = useState<string | null>(null);

  const healthQuery = useQuery({
    queryKey: ["health"],
    queryFn: ({ signal }) => fetchHealth(signal),
  });

  const datasetsQuery = useQuery({
    queryKey: ["datasets"],
    queryFn: ({ signal }) => fetchDatasets(signal),
  });

  const topAlertsQuery = useQuery({
    queryKey: ["alerts", "overview", datasetId],
    queryFn: ({ signal }) =>
      fetchAlerts(
        {
          dataset_id: datasetId,
          page: 1,
          page_size: 20,
          sort_by: "risk_score",
          sort_order: "desc",
        },
        signal,
      ),
  });

  const recentInvQuery = useQuery({
    queryKey: ["investigations", "overview", datasetId],
    queryFn: ({ signal }) =>
      fetchInvestigations({ dataset_id: datasetId, page: 1, page_size: 5 }, signal),
  });

  const ingestMutation = useMutation({
    mutationFn: () =>
      triggerIngest(datasetId, {
        dry_run: true,
        skip_neo4j: true,
      }),
    onSuccess: (job) => {
      setActiveJobId(job.job_id);
      void queryClient.invalidateQueries({ queryKey: ["datasets"] });
    },
  });

  const jobQuery = useQuery({
    queryKey: ["ingest-job", activeJobId],
    queryFn: ({ signal }) => fetchIngestJob(activeJobId!, signal),
    enabled: Boolean(activeJobId),
    refetchInterval: (q) => {
      const st = q.state.data?.status;
      return st === "completed" || st === "failed" ? false : 1000;
    },
  });

  if (datasetsQuery.isLoading || healthQuery.isLoading) {
    return <LoadingState label="Loading AML platform telemetry..." />;
  }

  const primaryError = datasetsQuery.error || healthQuery.error || topAlertsQuery.error;
  if (primaryError && !datasetsQuery.data) {
    return <ErrorAlert error={primaryError} titleFallback="Backend Telemetry Unavailable" />;
  }

  const activeDs = datasetsQuery.data?.find((d) => d.dataset_id === datasetId);
  const tierChartData = TIER_ORDER.map((tier) => ({
    tier,
    count: activeDs?.scored_counts_by_tier[tier] ?? 0,
    color: TIER_COLORS[tier],
  }));

  const temporalByStep = new Map<number, { count: number; maxScore: number; sumScore: number }>();
  for (const item of topAlertsQuery.data?.items ?? []) {
    const existing = temporalByStep.get(item.temporal_index);
    if (existing) {
      existing.count += 1;
      existing.sumScore += item.risk_score;
      if (item.risk_score > existing.maxScore) {
        existing.maxScore = item.risk_score;
      }
    } else {
      temporalByStep.set(item.temporal_index, {
        count: 1,
        maxScore: item.risk_score,
        sumScore: item.risk_score,
      });
    }
  }
  const temporalActivityData = Array.from(temporalByStep.entries())
    .sort((a, b) => a[0] - b[0])
    .map(([step, agg]) => ({
      step,
      max_risk_score: Number(agg.maxScore.toFixed(1)),
      mean_risk_score: Number((agg.sumScore / agg.count).toFixed(1)),
      alert_count: agg.count,
    }));

  const deps = healthQuery.data?.dependencies ?? {};

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-4">
        <div>
          <h1 className="text-xl font-bold tracking-tight text-white">
            AML Detection &amp; Triage Overview
          </h1>
          <p className="text-xs text-slate-400">
            Active Ontology Domain: <strong className="text-slate-200">{datasetId.toUpperCase()}</strong>
            {activeDs && ` · Prediction unit: ${activeDs.prediction_unit}`}
          </p>
        </div>

        <button
          type="button"
          onClick={() => ingestMutation.mutate()}
          disabled={ingestMutation.isPending}
          className="inline-flex items-center gap-2 rounded-lg border border-sky-500/40 bg-sky-950/50 px-3.5 py-2 text-xs font-semibold text-sky-200 hover:bg-sky-900/60 disabled:opacity-50"
        >
          <Play className="h-3.5 w-3.5 text-sky-400" />
          <span>{ingestMutation.isPending ? "Queuing Verification..." : "Verify Dataset Dry-Run"}</span>
        </button>
      </div>

      {Boolean(ingestMutation.error) && (
        <ErrorAlert error={ingestMutation.error} titleFallback="Ingestion Verification Error" />
      )}

      {jobQuery.data && (
        <div className="panel-card p-3 text-xs flex flex-wrap items-center justify-between gap-2 border-sky-500/30">
          <div className="flex items-center gap-2">
            <CheckCircle2 className="h-4 w-4 text-sky-400" />
            <span>
              Validation Job <code className="font-mono text-sky-300">{jobQuery.data.job_id}</code>:{" "}
              <strong className="uppercase">{jobQuery.data.status}</strong>
            </span>
          </div>
          {jobQuery.data.error && <span className="text-rose-300">{jobQuery.data.error}</span>}
        </div>
      )}

      {/* Backend Health & Dataset Provenance Row */}
      <div className="grid grid-cols-1 md:grid-cols-2 xl:grid-cols-4 gap-4">
        <div className="panel-card p-4 space-y-2">
          <div className="flex items-center justify-between text-xs text-slate-400">
            <span>Backend Service Readiness</span>
            <Server className="h-4 w-4 text-sky-400" />
          </div>
          <div className="text-lg font-bold text-white uppercase">
            {healthQuery.data?.status ?? "unknown"}
          </div>
          <div className="flex flex-wrap gap-1.5 text-[11px] font-mono">
            {Object.entries(deps).map(([name, st]) => (
              <span
                key={name}
                className={`rounded border px-2 py-0.5 ${
                  st.status === "healthy" || st.status === "ok"
                    ? "border-emerald-500/40 bg-emerald-950/50 text-emerald-300"
                    : st.status === "unconfigured"
                      ? "border-slate-700 bg-slate-900 text-slate-400"
                      : "border-amber-500/40 bg-amber-950/50 text-amber-300"
                }`}
              >
                {name}: {st.status}
              </span>
            ))}
          </div>
        </div>

        <div className="panel-card p-4 space-y-2">
          <div className="flex items-center justify-between text-xs text-slate-400">
            <span>Dataset Ingestion Provenance</span>
            <Database className="h-4 w-4 text-cyan-400" />
          </div>
          <div className="text-lg font-bold font-mono text-white">
            {activeDs?.raw_record_count?.toLocaleString() ?? "Not Ingested"}{" "}
            <span className="text-xs font-normal text-slate-400">records</span>
          </div>
          {activeDs && <OntologyPill ontology={activeDs.graph_ontology} />}
        </div>

        <div className="panel-card p-4 space-y-2">
          <div className="text-xs text-slate-400">Strict Temporal Split Windows</div>
          {activeDs ? (
            <div className="space-y-1 font-mono text-xs">
              <div className="flex justify-between">
                <span className="text-slate-400">Train Cutoff:</span>
                <span className="text-slate-100">&le; {activeDs.train_cutoff}</span>
              </div>
              <div className="flex justify-between">
                <span className="text-slate-400">Validation Cutoff:</span>
                <span className="text-slate-100">&le; {activeDs.val_cutoff}</span>
              </div>
              <div className="flex justify-between">
                <span className="text-slate-400">Operational Test:</span>
                <span className="text-sky-300">&ge; {activeDs.test_start_step}</span>
              </div>
            </div>
          ) : (
            <div className="text-xs text-slate-500">No dataset metadata loaded</div>
          )}
        </div>

        <div className="panel-card p-4 space-y-2">
          <div className="flex items-center justify-between text-xs text-slate-400">
            <span>High/Critical Alert Volume</span>
            <ShieldAlert className="h-4 w-4 text-rose-400" />
          </div>
          <div className="text-lg font-bold font-mono text-rose-300">
            {(
              (activeDs?.scored_counts_by_tier["CRITICAL"] ?? 0) +
              (activeDs?.scored_counts_by_tier["HIGH"] ?? 0)
            ).toLocaleString()}
          </div>
          <p className="text-[11px] text-slate-400 line-clamp-2">
            {activeDs?.operational_mode ?? "Causal scoring enabled"}
          </p>
        </div>
      </div>

      {/* Charts Row */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        <div className="panel-card">
          <div className="panel-header">
            <h2 className="text-sm font-semibold text-white">Scored Alert Volume by Risk Tier</h2>
            <span className="font-mono text-xs text-slate-400">{datasetId}</span>
          </div>
          <div className="p-4 h-64">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={tierChartData} margin={{ top: 10, right: 16, left: 0, bottom: 8 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" vertical={false} />
                <XAxis dataKey="tier" tick={{ fill: "#cbd5e1", fontSize: 12 }} />
                <YAxis allowDecimals={false} tick={{ fill: "#94a3b8", fontSize: 11 }} />
                <Tooltip
                  contentStyle={{
                    backgroundColor: "#091224",
                    borderColor: "#334155",
                    borderRadius: "0.5rem",
                    fontSize: "12px",
                  }}
                />
                <Bar dataKey="count" radius={[6, 6, 0, 0]}>
                  {tierChartData.map((entry) => (
                    <Cell key={entry.tier} fill={entry.color} />
                  ))}
                </Bar>
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>

        <div className="panel-card">
          <div className="panel-header">
            <h2 className="text-sm font-semibold text-white">
              Top Alerts Temporal Risk Profile ({datasetId === "paysim" ? "step" : "time_step"})
            </h2>
            <span className="font-mono text-xs text-slate-400">Peak score per unique step</span>
          </div>
          <div className="p-4 h-64" data-testid="overview-temporal-chart" data-steps={temporalActivityData.map((d) => d.step).join(",")}>
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={temporalActivityData} margin={{ top: 10, right: 16, left: 0, bottom: 8 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" vertical={false} />
                <XAxis dataKey="step" tick={{ fill: "#cbd5e1", fontSize: 11 }} />
                <YAxis domain={[0, 100]} tick={{ fill: "#94a3b8", fontSize: 11 }} />
                <Tooltip
                  contentStyle={{
                    backgroundColor: "#091224",
                    borderColor: "#334155",
                    borderRadius: "0.5rem",
                    fontSize: "12px",
                    color: "#f1f5f9",
                  }}
                  formatter={(value: number | string, _name, props) => {
                    const p = props?.payload as (typeof temporalActivityData)[number] | undefined;
                    if (!p) return [value, "Peak Risk Score"];
                    return [
                      `${value} (mean ${p.mean_risk_score}, ${p.alert_count} top alert${p.alert_count > 1 ? "s" : ""})`,
                      "Peak Risk Score",
                    ];
                  }}
                  labelFormatter={(lbl) => `Step ${lbl}`}
                />
                <Bar dataKey="max_risk_score" name="Peak Risk Score" fill="#38bdf8" radius={[4, 4, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>
      </div>

      {/* Bottom Shortcuts: Critical Queue & Recent Investigations */}
      <div className="grid grid-cols-1 xl:grid-cols-2 gap-6">
        <div className="panel-card overflow-hidden">
          <div className="panel-header">
            <h2 className="text-sm font-semibold text-white">Priority Alert Queue</h2>
            <Link to="/alerts" className="inline-flex items-center gap-1 text-xs text-sky-400 hover:text-sky-300">
              <span>View all alerts</span>
              <ArrowRight className="h-3.5 w-3.5" />
            </Link>
          </div>
          <div className="divide-y divide-slate-800/80">
            {(topAlertsQuery.data?.items ?? []).slice(0, 5).map((item) => (
              <div key={item.record_id} className="px-4 py-3 flex items-center justify-between gap-3 text-xs">
                <div className="min-w-0">
                  <div className="font-medium text-slate-100 truncate">{item.entity_focus_label}</div>
                  <div className="font-mono text-[11px] text-slate-400">
                    {shortRecordId(item.record_id)} · {item.split} · t={item.temporal_index}
                  </div>
                </div>
                <div className="flex items-center gap-2 shrink-0">
                  <RiskBadge tier={item.risk_tier} score={item.risk_score} />
                  <Link
                    to={`/cases/${item.dataset_id}/${encodeURIComponent(item.record_id)}`}
                    className="rounded border border-slate-700 bg-navy-950 px-2.5 py-1 text-sky-300 hover:border-sky-500/60"
                  >
                    Investigate
                  </Link>
                </div>
              </div>
            ))}
            {(topAlertsQuery.data?.items ?? []).length === 0 && (
              <div className="p-6 text-center text-xs text-slate-500">
                No scored records available for {datasetId}.
              </div>
            )}
          </div>
        </div>

        <div className="panel-card overflow-hidden">
          <div className="panel-header">
            <h2 className="text-sm font-semibold text-white">Recent Multi-Agent Investigations</h2>
            <Link
              to="/investigations"
              className="inline-flex items-center gap-1 text-xs text-sky-400 hover:text-sky-300"
            >
              <span>Agent console</span>
              <ArrowRight className="h-3.5 w-3.5" />
            </Link>
          </div>
          <div className="divide-y divide-slate-800/80">
            {(recentInvQuery.data?.items ?? []).map((inv) => (
              <div key={inv.investigation_id} className="px-4 py-3 flex items-center justify-between gap-3 text-xs">
                <div className="min-w-0">
                  <div className="font-mono text-slate-100">{inv.investigation_id}</div>
                  <div className="font-mono text-[11px] text-slate-400 truncate">
                    record: {shortRecordId(inv.record_id)} · {inv.recommended_action}
                  </div>
                </div>
                <div className="flex items-center gap-2 shrink-0">
                  <DispositionBadge disposition={inv.analyst_disposition} />
                  <Link
                    to={`/cases/${inv.dataset_id}/${encodeURIComponent(inv.record_id)}`}
                    className="rounded border border-slate-700 bg-navy-950 px-2.5 py-1 text-sky-300 hover:border-sky-500/60"
                  >
                    Open
                  </Link>
                </div>
              </div>
            ))}
            {(recentInvQuery.data?.items ?? []).length === 0 && (
              <div className="p-6 text-center text-xs text-slate-500">
                No persisted investigations yet for {datasetId}. Launch one from Case Workbench.
              </div>
            )}
          </div>
        </div>
      </div>

      {activeDs && (
        <div className="panel-card p-4 text-xs text-slate-400">
          <strong className="text-slate-200">Dataset Semantics Caveat:</strong>{" "}
          {activeDs.label_semantics_disclaimer}
        </div>
      )}
    </div>
  );
}
