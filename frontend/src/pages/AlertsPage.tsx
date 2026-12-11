import React, { useEffect, useState } from "react";
import { Link } from "react-router-dom";
import { useQuery } from "@tanstack/react-query";
import { ArrowUpDown, ChevronLeft, ChevronRight, ExternalLink, Filter } from "lucide-react";
import { fetchAlerts } from "../api/client";
import { EmptyState, ErrorAlert, LoadingState } from "../components/common/ErrorAlert";
import { RiskBadge, shortRecordId } from "../components/common/RiskBadge";
import { useAmlContext } from "../context/AmlContext";
import type { RiskTier } from "../types/aml";

export function AlertsPage(): React.ReactElement {
  const { datasetId } = useAmlContext();

  const [split, setSplit] = useState<string>("");
  const [riskTier, setRiskTier] = useState<string>("");
  const [minScore, setMinScore] = useState<number>(0);
  const [sortBy, setSortBy] = useState<
    "risk_score" | "temporal_index" | "calibrated_probability" | "graph_contrib_ratio"
  >("risk_score");
  const [sortOrder, setSortOrder] = useState<"asc" | "desc">("desc");
  const [page, setPage] = useState<number>(1);
  const [pageSize, setPageSize] = useState<number>(25);

  useEffect(() => {
    setPage(1);
  }, [datasetId, split, riskTier, minScore, sortBy, sortOrder, pageSize]);

  const alertsQuery = useQuery({
    queryKey: ["alerts", datasetId, split, riskTier, minScore, sortBy, sortOrder, page, pageSize],
    queryFn: ({ signal }) =>
      fetchAlerts(
        {
          dataset_id: datasetId,
          split: split || undefined,
          risk_tier: riskTier || undefined,
          min_score: minScore,
          sort_by: sortBy,
          sort_order: sortOrder,
          page,
          page_size: pageSize,
        },
        signal,
      ),
  });

  const data = alertsQuery.data;
  const totalPages = data ? Math.max(1, Math.ceil(data.total / data.page_size)) : 1;

  return (
    <div className="space-y-5">
      <div className="flex flex-wrap items-center justify-between gap-4">
        <div>
          <h1 className="text-xl font-bold tracking-tight text-white">Alert Triage &amp; Risk Queue</h1>
          <p className="text-xs text-slate-400">
            Zero ground-truth labels exposed · Calibrated risk prioritization for{" "}
            <strong className="text-slate-200">{datasetId}</strong>
          </p>
        </div>
        {data && (
          <div className="font-mono text-xs text-slate-300">
            Total matched: <span className="text-sky-300 font-semibold">{data.total.toLocaleString()}</span>
          </div>
        )}
      </div>

      {/* Filter Bar */}
      <div className="panel-card p-4 grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-6 gap-3 text-xs">
        <label className="space-y-1">
          <span className="flex items-center gap-1 text-slate-400">
            <Filter className="h-3 w-3" /> Split
          </span>
          <select
            aria-label="Filter by split"
            value={split}
            onChange={(e) => setSplit(e.target.value)}
            className="w-full rounded-lg border border-slate-700 bg-navy-950 px-2.5 py-1.5 text-slate-100"
          >
            <option value="">All Splits</option>
            <option value="test">test (Operational)</option>
            <option value="val">val</option>
            <option value="train">train</option>
          </select>
        </label>

        <label className="space-y-1">
          <span className="block text-slate-400">Risk Tier</span>
          <select
            aria-label="Filter by risk tier"
            value={riskTier}
            onChange={(e) => setRiskTier(e.target.value)}
            className="w-full rounded-lg border border-slate-700 bg-navy-950 px-2.5 py-1.5 text-slate-100"
          >
            <option value="">All Tiers</option>
            {(["CRITICAL", "HIGH", "MEDIUM", "LOW"] as RiskTier[]).map((t) => (
              <option key={t} value={t}>
                {t}
              </option>
            ))}
          </select>
        </label>

        <label className="space-y-1">
          <span className="block text-slate-400">Min Score ({minScore})</span>
          <input
            type="range"
            aria-label="Minimum risk score"
            min={0}
            max={95}
            step={5}
            value={minScore}
            onChange={(e) => setMinScore(Number(e.target.value))}
            className="w-full accent-sky-400 mt-2"
          />
        </label>

        <label className="space-y-1">
          <span className="flex items-center gap-1 text-slate-400">
            <ArrowUpDown className="h-3 w-3" /> Sort Field
          </span>
          <select
            aria-label="Sort field"
            value={sortBy}
            onChange={(e) => setSortBy(e.target.value as typeof sortBy)}
            className="w-full rounded-lg border border-slate-700 bg-navy-950 px-2.5 py-1.5 text-slate-100"
          >
            <option value="risk_score">Risk Score</option>
            <option value="temporal_index">Temporal Step</option>
            <option value="calibrated_probability">Calibrated Prob</option>
            <option value="graph_contrib_ratio">Graph Contribution</option>
          </select>
        </label>

        <label className="space-y-1">
          <span className="block text-slate-400">Order</span>
          <select
            aria-label="Sort order"
            value={sortOrder}
            onChange={(e) => setSortOrder(e.target.value as "asc" | "desc")}
            className="w-full rounded-lg border border-slate-700 bg-navy-950 px-2.5 py-1.5 text-slate-100"
          >
            <option value="desc">Descending</option>
            <option value="asc">Ascending</option>
          </select>
        </label>

        <label className="space-y-1">
          <span className="block text-slate-400">Page Size</span>
          <select
            aria-label="Page size"
            value={pageSize}
            onChange={(e) => setPageSize(Number(e.target.value))}
            className="w-full rounded-lg border border-slate-700 bg-navy-950 px-2.5 py-1.5 text-slate-100"
          >
            {[10, 25, 50, 100].map((n) => (
              <option key={n} value={n}>
                {n} rows
              </option>
            ))}
          </select>
        </label>
      </div>

      {alertsQuery.isLoading ? (
        <LoadingState label="Querying paginated alert triage queue..." />
      ) : alertsQuery.error ? (
        <ErrorAlert
          error={alertsQuery.error}
          titleFallback="Failed to load alert queue"
          onRetry={() => void alertsQuery.refetch()}
        />
      ) : !data || data.items.length === 0 ? (
        <EmptyState
          title="No alerts match current filter criteria"
          description="Try lowering the minimum risk score or switching split/tier filters."
        />
      ) : (
        <div className="panel-card overflow-hidden">
          <div className="overflow-x-auto">
            <table className="w-full text-left text-xs">
              <thead className="border-b border-slate-800 bg-navy-950/90 text-[11px] uppercase tracking-wider text-slate-400">
                <tr>
                  <th className="px-4 py-3">Focal Entity &amp; Record ID</th>
                  <th className="px-3 py-3">Split / Step</th>
                  <th className="px-3 py-3">Risk Score</th>
                  <th className="px-3 py-3">Graph Share</th>
                  <th className="px-3 py-3">Top SHAP Driver</th>
                  <th className="px-4 py-3 text-right">Workbench</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-800/70">
                {data.items.map((item) => {
                  const topShap = item.top_attributions[0];
                  return (
                    <tr key={`${item.record_id}-${item.model_run_id}`} className="hover:bg-navy-800/40 transition-colors">
                      <td className="px-4 py-3">
                        <div className="font-medium text-slate-100">{item.entity_focus_label}</div>
                        <div className="font-mono text-[11px] text-slate-400" title={item.record_id}>
                          {shortRecordId(item.record_id, 18, 12)}
                        </div>
                      </td>
                      <td className="px-3 py-3 font-mono text-slate-300">
                        <div>{item.split}</div>
                        <div className="text-[11px] text-slate-500">t={item.temporal_index}</div>
                      </td>
                      <td className="px-3 py-3">
                        <RiskBadge tier={item.risk_tier} score={item.risk_score} />
                        <div className="mt-1 font-mono text-[10px] text-slate-400">
                          cal.p={(item.calibrated_probability * 100).toFixed(1)}%
                        </div>
                      </td>
                      <td className="px-3 py-3 font-mono text-amber-300">
                        {(item.graph_contrib_ratio * 100).toFixed(1)}%
                      </td>
                      <td className="px-3 py-3 max-w-xs">
                        {topShap ? (
                          <div>
                            <div className="text-slate-200 truncate" title={topShap.display_label}>
                              {topShap.display_label}
                            </div>
                            <div
                              className={`font-mono text-[11px] ${
                                topShap.shap_value >= 0 ? "text-rose-300" : "text-emerald-300"
                              }`}
                            >
                              SHAP {topShap.shap_value >= 0 ? "+" : ""}
                              {topShap.shap_value.toFixed(4)}
                            </div>
                          </div>
                        ) : (
                          <span className="text-slate-500">N/A</span>
                        )}
                      </td>
                      <td className="px-4 py-3 text-right">
                        <Link
                          to={`/cases/${item.dataset_id}/${encodeURIComponent(item.record_id)}`}
                          className="inline-flex items-center gap-1 rounded-lg border border-sky-500/40 bg-sky-950/50 px-3 py-1.5 font-medium text-sky-200 hover:bg-sky-900/60"
                        >
                          <span>Case</span>
                          <ExternalLink className="h-3 w-3" />
                        </Link>
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>

          <div className="border-t border-slate-800 px-4 py-3 flex items-center justify-between text-xs text-slate-400">
            <span>
              Page <strong className="text-slate-200">{data.page}</strong> of{" "}
              <strong className="text-slate-200">{totalPages}</strong> ({data.total} total)
            </span>
            <div className="flex items-center gap-2">
              <button
                type="button"
                disabled={page <= 1}
                onClick={() => setPage((p) => Math.max(1, p - 1))}
                className="inline-flex items-center gap-1 rounded-lg border border-slate-700 bg-navy-950 px-2.5 py-1 text-slate-200 disabled:opacity-40"
              >
                <ChevronLeft className="h-3.5 w-3.5" /> Prev
              </button>
              <button
                type="button"
                disabled={page >= totalPages}
                onClick={() => setPage((p) => Math.min(totalPages, p + 1))}
                className="inline-flex items-center gap-1 rounded-lg border border-slate-700 bg-navy-950 px-2.5 py-1 text-slate-200 disabled:opacity-40"
              >
                Next <ChevronRight className="h-3.5 w-3.5" />
              </button>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
