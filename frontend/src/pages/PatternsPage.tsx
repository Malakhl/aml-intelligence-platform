import React, { useEffect, useState } from "react";
import { Link } from "react-router-dom";
import { useQuery } from "@tanstack/react-query";
import { AlertCircle, ExternalLink, Radar, ShieldAlert } from "lucide-react";
import { fetchAlerts, fetchPatterns } from "../api/client";
import { EmptyState, ErrorAlert, LoadingState } from "../components/common/ErrorAlert";
import { OntologyPill, shortRecordId } from "../components/common/RiskBadge";
import { patternName } from "../components/common/Ui";
import { useAmlContext } from "../context/AmlContext";
import type { PatternType } from "../types/aml";

const ALL_PATTERNS: PatternType[] = [
  "LAYERING",
  "SMURFING_STRUCTURING",
  "CIRCULAR_TRANSACTIONS",
  "FAN_IN",
  "FAN_OUT",
  "RAPID_TRANSFERS",
];

export function PatternsPage(): React.ReactElement {
  const { datasetId } = useAmlContext();
  const [selectedRecordId, setSelectedRecordId] = useState<string>("");
  const [manualRecordId, setManualRecordId] = useState<string>("");
  const [hops, setHops] = useState<number>(2);

  const alertsQuery = useQuery({
    queryKey: ["alerts", "pattern-picker", datasetId],
    queryFn: ({ signal }) =>
      fetchAlerts(
        { dataset_id: datasetId, page: 1, page_size: 15, sort_by: "risk_score", sort_order: "desc" },
        signal,
      ),
  });

  useEffect(() => {
    const first = alertsQuery.data?.items[0]?.record_id ?? "";
    setSelectedRecordId(first);
    setManualRecordId(first);
  }, [datasetId, alertsQuery.data]);

  const patternsQuery = useQuery({
    queryKey: ["patterns", datasetId, selectedRecordId, hops],
    queryFn: ({ signal }) => fetchPatterns(datasetId, selectedRecordId, { hops, max_nodes: 150 }, signal),
    enabled: Boolean(selectedRecordId),
  });

  const report = patternsQuery.data;

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-4">
        <div>
          <h1 className="text-2xl font-bold tracking-tight text-slate-900">
            Pattern Details
          </h1>
          <p className="mt-0.5 text-sm text-slate-600">
            Six known patterns, searched with fixed rules around one transaction.
          </p>
        </div>

        {selectedRecordId && (
          <Link
            to={`/cases/${datasetId}/${encodeURIComponent(selectedRecordId)}`}
            className="inline-flex items-center gap-1.5 rounded-lg border border-blue-200 bg-blue-50 px-3 py-1.5 text-xs font-medium text-blue-700 hover:bg-blue-100"
          >
            <span>Open Investigation</span>
            <ExternalLink className="h-3.5 w-3.5" />
          </Link>
        )}
      </div>

      {/* Record Selector & Manual Query */}
      <div className="panel-card p-4 grid grid-cols-1 lg:grid-cols-12 gap-3 text-xs items-end">
        <label className="lg:col-span-5 space-y-1">
          <span className="block text-slate-600 font-medium">Choose one of the highest risks</span>
          <select
            value={selectedRecordId}
            onChange={(e) => {
              setSelectedRecordId(e.target.value);
              setManualRecordId(e.target.value);
            }}
            className="w-full rounded-lg border border-slate-300 bg-white px-3 py-2 text-xs text-slate-900"
          >
            {(alertsQuery.data?.items ?? []).map((item) => (
              <option key={item.record_id} value={item.record_id}>
                {item.entity_focus_label} (score {item.risk_score.toFixed(1)})
              </option>
            ))}
          </select>
        </label>

        <form
          className="lg:col-span-5 flex gap-2 items-end"
          onSubmit={(e) => {
            e.preventDefault();
            if (manualRecordId.trim()) {
              setSelectedRecordId(manualRecordId.trim());
            }
          }}
        >
          <label className="flex-1 space-y-1">
            <span className="block text-slate-600 font-medium">Or enter a transaction ID</span>
            <input
              type="text"
              value={manualRecordId}
              onChange={(e) => setManualRecordId(e.target.value)}
              className="w-full rounded-lg border border-slate-300 bg-white px-3 py-2 font-mono text-xs text-slate-900"
            />
          </label>
          <button
            type="submit"
            className="rounded-lg bg-brand-700 px-3.5 py-2 font-semibold text-white hover:bg-brand-800"
          >
            Search
          </button>
        </form>

        <label className="lg:col-span-2 space-y-1">
          <span className="block text-slate-600 font-medium">Distance ({hops})</span>
          <input
            type="range"
            min={1}
            max={3}
            value={hops}
            onChange={(e) => setHops(Number(e.target.value))}
            className="w-full accent-blue-600"
          />
        </label>
      </div>

      {patternsQuery.isLoading ? (
        <LoadingState label="Searching for patterns..." />
      ) : patternsQuery.error ? (
        <ErrorAlert error={patternsQuery.error} titleFallback="The search could not finish" />
      ) : !report ? (
        <EmptyState
          title="Choose a transaction"
          description="Use the list, or enter an ID."
        />
      ) : (
        <>
          {/* Category Count Grid */}
          <div className="grid grid-cols-2 md:grid-cols-3 xl:grid-cols-6 gap-3">
            {ALL_PATTERNS.map((pat) => {
              const count = report.pattern_counts[pat] ?? 0;
              return (
                <div
                  key={pat}
                  className={`panel-card p-3 space-y-1 ${
                    count > 0 ? "border-amber-200 bg-amber-50" : ""
                  }`}
                >
                  <div className="truncate text-sm text-slate-700" title={pat}>
                    {patternName(pat)}
                  </div>
                  <div
                    className={`text-xl font-bold font-mono ${
                      count > 0 ? "text-amber-700" : "text-slate-400"
                    }`}
                  >
                    {count}
                  </div>
                </div>
              );
            })}
          </div>

          {/* Subgraph Evaluation Scope */}
          <div className="panel-card p-4 text-xs flex flex-wrap items-center justify-between gap-3">
            <div className="flex flex-wrap items-center gap-3">
              <OntologyPill ontology={report.graph_ontology} />
              <span className="font-mono text-slate-700">
                Checked: <strong>{report.node_count_evaluated}</strong> points,{" "}
                <strong>{report.edge_count_evaluated}</strong> links
              </span>
              {report.truncated_by_complexity_guard && (
                <span className="rounded border border-amber-200 bg-amber-50 px-2 py-0.5 text-amber-700">
                  Size limit reached
                </span>
              )}
            </div>
            <span className="text-slate-600">{report.complexity_notes}</span>
          </div>

          {/* Detected Findings Cards */}
          {report.patterns_detected.length === 0 ? (
            <EmptyState
              title="No known pattern found"
              description="None of the six patterns appears around this transaction."
            />
          ) : (
            <div className="space-y-4">
              {report.patterns_detected.map((finding, idx) => (
                <div key={`${finding.pattern_type}-${idx}`} className="panel-card p-4 space-y-3 text-xs">
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <div className="flex items-center gap-2">
                      <Radar className="h-4 w-4 text-amber-600" />
                      <span className="font-mono text-sm font-bold text-amber-700">
                        {patternName(finding.pattern_type)}
                      </span>
                      <span className="rounded border border-slate-300 bg-white px-2 py-0.5 font-mono text-xs text-slate-700">
                        window: {finding.temporal_window}
                      </span>
                    </div>
                    <div className="flex items-center gap-2">
                      <span className="text-slate-600">Rule strength:</span>
                      <span className="rounded bg-rose-50 border border-rose-200 px-2 py-0.5 font-mono font-semibold text-rose-700">
                        {(finding.rule_strength * 100).toFixed(1)}%
                      </span>
                    </div>
                  </div>

                  <p className="text-slate-800 leading-relaxed">{finding.evidence_details}</p>

                  <div className="grid grid-cols-1 md:grid-cols-3 gap-3">
                    <div className="rounded-lg border border-slate-200 bg-slate-50 p-3 space-y-1">
                      <div className="text-slate-600 font-semibold">Accounts or transactions ({finding.involved_nodes.length})</div>
                      <div className="font-mono text-xs text-cyan-700 break-all">
                        {finding.involved_nodes.slice(0, 12).join(", ")}
                        {finding.involved_nodes.length > 12 ? ` (+${finding.involved_nodes.length - 12} more)` : ""}
                      </div>
                    </div>

                    <div className="rounded-lg border border-slate-200 bg-slate-50 p-3 space-y-1">
                      <div className="text-slate-600 font-semibold">Links ({finding.relevant_edges.length})</div>
                      <div className="font-mono text-xs text-indigo-700 break-all">
                        {finding.relevant_edges.slice(0, 8).map((eid) => shortRecordId(eid, 12, 8)).join(", ")}
                        {finding.relevant_edges.length > 8 ? ` (+${finding.relevant_edges.length - 8} more)` : ""}
                      </div>
                    </div>

                    <div className="rounded-lg border border-slate-200 bg-slate-50 p-3 space-y-1">
                      <div className="text-slate-600 font-semibold">Measures</div>
                      <div className="font-mono text-xs text-slate-800 space-y-0.5">
                        {Object.entries({ ...finding.amounts, ...finding.metrics }).map(([k, v]) => (
                          <div key={k} className="flex justify-between gap-2">
                            <span className="text-slate-600">{k}:</span>
                            <span>{typeof v === "number" ? Number(v.toFixed(4)) : String(v)}</span>
                          </div>
                        ))}
                      </div>
                    </div>
                  </div>

                  <div className="flex items-start gap-1.5 text-xs text-amber-700 border-t border-slate-200 pt-2">
                    <AlertCircle className="h-3.5 w-3.5 shrink-0 text-amber-600 mt-0.5" />
                    <span>
                      <strong>Rule:</strong> {finding.detection_rule} · {finding.disclaimer}
                    </span>
                  </div>
                </div>
              ))}
            </div>
          )}

          {/* Mandatory Pattern Limitations Footer */}
          <div className="panel-card p-4 space-y-2 text-xs">
            <div className="flex items-center gap-2 font-semibold text-amber-700">
              <ShieldAlert className="h-4 w-4 text-amber-600" />
              <span>Limits of These Rules</span>
            </div>
            <p className="text-slate-700">{report.disclaimer}</p>
            <ul className="list-disc pl-5 text-slate-600 space-y-1">
              {report.limitations.map((lim, i) => (
                <li key={i}>{lim}</li>
              ))}
            </ul>
          </div>
        </>
      )}
    </div>
  );
}
