import React, { useEffect, useState } from "react";
import { Link } from "react-router-dom";
import { useQuery } from "@tanstack/react-query";
import { ArrowUpDown, ChevronLeft, ChevronRight, ExternalLink, Filter } from "lucide-react";
import { fetchAlerts } from "../api/client";
import { EmptyState, ErrorAlert, LoadingState } from "../components/common/ErrorAlert";
import { RiskBadge, shortRecordId } from "../components/common/RiskBadge";
import { datasetName } from "../components/common/Ui";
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
          <h1 className="text-2xl font-bold tracking-tight text-slate-900">Alerts</h1>
          <p className="mt-0.5 text-sm text-slate-600">
            {datasetName(datasetId)} transactions, highest risk first.
          </p>
        </div>
        {data && (
          <div className="text-sm text-slate-700">
            Found: <span className="text-blue-700 font-semibold">{data.total.toLocaleString()}</span>
          </div>
        )}
      </div>

      {/* Filter Bar */}
      <div className="panel-card p-4 grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-6 gap-3 text-xs">
        <label className="space-y-1">
          <span className="flex items-center gap-1 text-slate-600">
            <Filter className="h-3 w-3" /> Data period
          </span>
          <select
            aria-label="Filter by split"
            value={split}
            onChange={(e) => setSplit(e.target.value)}
            className="w-full rounded-lg border border-slate-300 bg-white px-2.5 py-1.5 text-slate-900"
          >
            <option value="">All periods</option>
            <option value="test">Test</option>
            <option value="val">Validation</option>
            <option value="train">Training</option>
          </select>
        </label>

        <label className="space-y-1">
          <span className="block text-slate-600">Risk level</span>
          <select
            aria-label="Filter by risk tier"
            value={riskTier}
            onChange={(e) => setRiskTier(e.target.value)}
            className="w-full rounded-lg border border-slate-300 bg-white px-2.5 py-1.5 text-slate-900"
          >
            <option value="">All levels</option>
            {(["CRITICAL", "HIGH", "MEDIUM", "LOW"] as RiskTier[]).map((t) => (
              <option key={t} value={t}>
                {t}
              </option>
            ))}
          </select>
        </label>

        <label className="space-y-1">
          <span className="block text-slate-600">Minimum score ({minScore})</span>
          <input
            type="range"
            aria-label="Minimum risk score"
            min={0}
            max={95}
            step={5}
            value={minScore}
            onChange={(e) => setMinScore(Number(e.target.value))}
            className="w-full accent-blue-600 mt-2"
          />
        </label>

        <label className="space-y-1">
          <span className="flex items-center gap-1 text-slate-600">
            <ArrowUpDown className="h-3 w-3" /> Sort by
          </span>
          <select
            aria-label="Sort field"
            value={sortBy}
            onChange={(e) => setSortBy(e.target.value as typeof sortBy)}
            className="w-full rounded-lg border border-slate-300 bg-white px-2.5 py-1.5 text-slate-900"
          >
            <option value="risk_score">Risk Score</option>
            <option value="temporal_index">Time step</option>
            <option value="calibrated_probability">Model output</option>
            <option value="graph_contrib_ratio">Graph Contribution</option>
          </select>
        </label>

        <label className="space-y-1">
          <span className="block text-slate-600">Order</span>
          <select
            aria-label="Sort order"
            value={sortOrder}
            onChange={(e) => setSortOrder(e.target.value as "asc" | "desc")}
            className="w-full rounded-lg border border-slate-300 bg-white px-2.5 py-1.5 text-slate-900"
          >
            <option value="desc">Descending</option>
            <option value="asc">Ascending</option>
          </select>
        </label>

        <label className="space-y-1">
          <span className="block text-slate-600">Rows per page</span>
          <select
            aria-label="Page size"
            value={pageSize}
            onChange={(e) => setPageSize(Number(e.target.value))}
            className="w-full rounded-lg border border-slate-300 bg-white px-2.5 py-1.5 text-slate-900"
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
        <LoadingState label="Loading alerts..." />
      ) : alertsQuery.error ? (
        <ErrorAlert
          error={alertsQuery.error}
          titleFallback="Alerts could not be loaded"
          onRetry={() => void alertsQuery.refetch()}
        />
      ) : !data || data.items.length === 0 ? (
        <EmptyState
          title="No alert matches these filters"
          description="Lower the minimum score or change a filter."
        />
      ) : (
        <div className="panel-card overflow-hidden">
          <div className="overflow-x-auto">
            <table className="w-full text-left text-sm">
              <thead className="border-b border-slate-200 bg-slate-50 text-xs text-slate-600">
                <tr>
                  <th className="px-4 py-3">Transaction</th>
                  <th className="px-3 py-3">Period / step</th>
                  <th className="px-3 py-3">Risk Score</th>
                  <th className="px-3 py-3">Network share</th>
                  <th className="px-3 py-3">Main reason</th>
                  <th className="px-4 py-3 text-right">Details</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-200">
                {data.items.map((item) => {
                  const topShap = item.top_attributions[0];
                  return (
                    <tr key={`${item.record_id}-${item.model_run_id}`} className="hover:bg-blue-50/60 transition-colors">
                      <td className="px-4 py-3">
                        <div className="font-medium text-slate-900">{item.entity_focus_label}</div>
                        <div className="text-xs text-slate-600" title={item.record_id}>
                          {shortRecordId(item.record_id, 18, 12)}
                        </div>
                      </td>
                      <td className="px-3 py-3 text-slate-700">
                        <div>{item.split}</div>
                        <div className="text-xs text-slate-600">t={item.temporal_index}</div>
                      </td>
                      <td className="px-3 py-3">
                        <RiskBadge tier={item.risk_tier} score={item.risk_score} />
                        <div className="mt-1 text-xs text-slate-600">
                          model output {item.calibrated_probability.toFixed(3)}
                        </div>
                      </td>
                      <td className="px-3 py-3 text-amber-700">
                        {(item.graph_contrib_ratio * 100).toFixed(1)}%
                      </td>
                      <td className="px-3 py-3 max-w-xs">
                        {topShap ? (
                          <div>
                            <div className="text-slate-800 truncate" title={topShap.display_label}>
                              {topShap.display_label}
                            </div>
                            <div
                              className={`text-xs ${
                                topShap.shap_value >= 0 ? "text-rose-700" : "text-emerald-700"
                              }`}
                            >
                              SHAP {topShap.shap_value >= 0 ? "+" : ""}
                              {topShap.shap_value.toFixed(4)}
                            </div>
                          </div>
                        ) : (
                          <span className="text-slate-600">N/A</span>
                        )}
                      </td>
                      <td className="px-4 py-3 text-right">
                        <Link
                          to={`/cases/${item.dataset_id}/${encodeURIComponent(item.record_id)}`}
                          className="inline-flex items-center gap-1 rounded-lg border border-blue-200 bg-blue-50 px-3 py-1.5 font-medium text-blue-700 hover:bg-blue-100"
                        >
                          <span>Open</span>
                          <ExternalLink className="h-3 w-3" />
                        </Link>
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>

          <div className="border-t border-slate-200 px-4 py-3 flex items-center justify-between text-xs text-slate-600">
            <span>
              Page <strong className="text-slate-800">{data.page}</strong> of{" "}
              <strong className="text-slate-800">{totalPages}</strong> ({data.total} total)
            </span>
            <div className="flex items-center gap-2">
              <button
                type="button"
                disabled={page <= 1}
                onClick={() => setPage((p) => Math.max(1, p - 1))}
                className="inline-flex items-center gap-1 rounded-lg border border-slate-300 bg-white px-2.5 py-1 text-slate-800 disabled:opacity-40"
              >
                <ChevronLeft className="h-3.5 w-3.5" /> Prev
              </button>
              <button
                type="button"
                disabled={page >= totalPages}
                onClick={() => setPage((p) => Math.min(totalPages, p + 1))}
                className="inline-flex items-center gap-1 rounded-lg border border-slate-300 bg-white px-2.5 py-1 text-slate-800 disabled:opacity-40"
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
