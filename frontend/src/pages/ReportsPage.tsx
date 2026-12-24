import React, { useEffect, useState } from "react";
import { Link } from "react-router-dom";
import { useQuery } from "@tanstack/react-query";
import { ChevronLeft, ChevronRight, FileText, ShieldAlert, ShieldCheck } from "lucide-react";
import { fetchReports, fetchSarReport } from "../api/client";
import { EmptyState, ErrorAlert, LoadingState } from "../components/common/ErrorAlert";
import { DispositionBadge, OntologyPill, RiskBadge, shortRecordId } from "../components/common/RiskBadge";
import { SarExportButtons } from "../components/reports/SarExportButtons";
import { useAmlContext } from "../context/AmlContext";

export function ReportsPage(): React.ReactElement {
  const { datasetId } = useAmlContext();
  const [scopeAll, setScopeAll] = useState<boolean>(true);
  const [page, setPage] = useState<number>(1);
  const [selectedInvId, setSelectedInvId] = useState<string>("");

  const listQuery = useQuery({
    queryKey: ["reports", "page", scopeAll ? "all" : datasetId, page],
    queryFn: ({ signal }) =>
      fetchReports(
        {
          dataset_id: scopeAll ? undefined : datasetId,
          page,
          page_size: 20,
        },
        signal,
      ),
  });

  useEffect(() => {
    const items = listQuery.data?.items ?? [];
    if (items.length === 0) {
      setSelectedInvId("");
      return;
    }
    if (!selectedInvId || !items.some((i) => i.investigation_id === selectedInvId)) {
      setSelectedInvId(items[0].investigation_id);
    }
  }, [listQuery.data]);

  const sarQuery = useQuery({
    queryKey: ["sar-report", selectedInvId],
    queryFn: ({ signal }) => fetchSarReport(selectedInvId, signal),
    enabled: Boolean(selectedInvId),
  });

  const listData = listQuery.data;
  const totalPages = listData ? Math.max(1, Math.ceil(listData.total / listData.page_size)) : 1;
  const sar = sarQuery.data;

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-4">
        <div>
          <h1 className="text-xl font-bold tracking-tight text-white">Structured SAR Reports &amp; Exports</h1>
          <p className="text-xs text-slate-400">
            12-section Suspicious Activity Reports isolating raw quantitative facts from AI-compiled narrative
          </p>
        </div>

        <div className="inline-flex rounded-lg border border-slate-700 bg-navy-900 p-0.5 text-xs">
          <button
            type="button"
            onClick={() => {
              setScopeAll(false);
              setPage(1);
            }}
            className={`rounded-md px-3 py-1 font-medium ${
              !scopeAll ? "bg-sky-500/20 text-sky-200" : "text-slate-400"
            }`}
          >
            Active ({datasetId})
          </button>
          <button
            type="button"
            onClick={() => {
              setScopeAll(true);
              setPage(1);
            }}
            className={`rounded-md px-3 py-1 font-medium ${
              scopeAll ? "bg-sky-500/20 text-sky-200" : "text-slate-400"
            }`}
          >
            All Datasets
          </button>
        </div>
      </div>

      {listQuery.isLoading ? (
        <LoadingState label="Loading structured SAR registry..." />
      ) : listQuery.error ? (
        <ErrorAlert error={listQuery.error} titleFallback="Failed to Load SAR Reports" />
      ) : !listData || listData.items.length === 0 ? (
        <EmptyState
          title="No SAR reports available"
          description="Execute a 4-agent investigation in Case Workbench to generate a grounded SAR packet."
          action={
            <Link
              to="/alerts"
              className="rounded-lg bg-sky-600 px-3.5 py-1.5 text-xs font-semibold text-white hover:bg-sky-500"
            >
              Open Alert Triage Queue
            </Link>
          }
        />
      ) : (
        <div className="grid grid-cols-1 xl:grid-cols-12 gap-6">
          {/* Left Reports List */}
          <div className="xl:col-span-4 panel-card overflow-hidden flex flex-col">
            <div className="panel-header">
              <span className="text-sm font-semibold text-white">Available SARs ({listData.total})</span>
            </div>
            <div className="divide-y divide-slate-800/80 flex-1">
              {listData.items.map((item) => {
                const active = item.investigation_id === selectedInvId;
                return (
                  <button
                    key={item.report_id}
                    type="button"
                    onClick={() => setSelectedInvId(item.investigation_id)}
                    className={`w-full text-left p-4 text-xs space-y-1.5 transition-colors ${
                      active ? "bg-sky-950/40 border-l-2 border-l-sky-400" : "hover:bg-navy-800/40"
                    }`}
                  >
                    <div className="flex items-center justify-between gap-2">
                      <span className="font-mono font-semibold text-sky-300">{item.report_id}</span>
                      <DispositionBadge disposition={item.analyst_disposition} />
                    </div>
                    <div className="font-mono text-[11px] text-slate-400">
                      {item.dataset_id} · {shortRecordId(item.record_id, 14, 8)}
                    </div>
                    <div className="flex items-center justify-between text-[11px]">
                      <span className="text-amber-300 font-mono">{item.recommended_action}</span>
                      <span className="text-slate-400">
                        {item.grounding_verified ? "Grounded" : "Warnings"}
                      </span>
                    </div>
                  </button>
                );
              })}
            </div>

            <div className="border-t border-slate-800 px-4 py-3 flex items-center justify-between text-xs text-slate-400">
              <span>Page {listData.page} / {totalPages}</span>
              <div className="flex items-center gap-1.5">
                <button
                  type="button"
                  disabled={page <= 1}
                  onClick={() => setPage((p) => Math.max(1, p - 1))}
                  className="rounded border border-slate-700 bg-navy-950 p-1 text-slate-200 disabled:opacity-40"
                >
                  <ChevronLeft className="h-3.5 w-3.5" />
                </button>
                <button
                  type="button"
                  disabled={page >= totalPages}
                  onClick={() => setPage((p) => Math.min(totalPages, p + 1))}
                  className="rounded border border-slate-700 bg-navy-950 p-1 text-slate-200 disabled:opacity-40"
                >
                  <ChevronRight className="h-3.5 w-3.5" />
                </button>
              </div>
            </div>
          </div>

          {/* Right Rich SAR Structured Preview + JSON / HTML / PDF Export */}
          <div className="xl:col-span-8 space-y-4">
            {sarQuery.isLoading ? (
              <LoadingState label="Assembling 12-section structured SAR packet..." />
            ) : sarQuery.error ? (
              <ErrorAlert error={sarQuery.error} titleFallback="Failed to Preview SAR Report" />
            ) : sar ? (
              <div className="space-y-4" data-testid="sar-preview-container">
                {/* Export & Header Card */}
                <div className="panel-card p-5 space-y-4">
                  <div className="flex flex-wrap items-start justify-between gap-4">
                    <div className="space-y-1">
                      <div className="flex flex-wrap items-center gap-2">
                        <FileText className="h-5 w-5 text-sky-400" />
                        <h2 className="text-base font-bold font-mono text-white">{sar.header.report_id}</h2>
                        <OntologyPill ontology={sar.header.graph_ontology} />
                      </div>
                      <p className="font-mono text-xs text-slate-400">
                        {sar.raw_quantitative_evidence.identifiers.focal_record_id}
                      </p>
                    </div>
                    <SarExportButtons investigationId={sar.header.investigation_id} />
                  </div>

                  <div className="grid grid-cols-2 sm:grid-cols-4 gap-3 rounded-lg border border-slate-800 bg-navy-950/70 p-3 text-xs">
                    <div>
                      <div className="text-slate-400">Risk Tier / Score</div>
                      <div className="mt-1">
                        <RiskBadge
                          tier={sar.raw_quantitative_evidence.risk_scoring.risk_tier}
                          score={sar.raw_quantitative_evidence.risk_scoring.risk_score}
                        />
                      </div>
                    </div>
                    <div>
                      <div className="text-slate-400">Recommended Action</div>
                      <div className="mt-1 font-mono font-semibold text-amber-300">
                        {sar.raw_quantitative_evidence.risk_scoring.recommended_action}
                      </div>
                    </div>
                    <div>
                      <div className="text-slate-400">Analyst Disposition</div>
                      <div className="mt-1">
                        <DispositionBadge disposition={sar.analyst_review.analyst_disposition} />
                      </div>
                    </div>
                    <div>
                      <div className="text-slate-400">Subgraph Evaluated</div>
                      <div className="mt-1 font-mono text-slate-200">
                        {sar.raw_quantitative_evidence.subgraph_summary.node_count} nodes /{" "}
                        {sar.raw_quantitative_evidence.subgraph_summary.edge_count} edges
                      </div>
                    </div>
                  </div>
                </div>

                {sar.case_file && (
                  <div className="panel-card p-5 space-y-3 text-xs" data-testid="sar-case-explanation">
                    <h3 className="border-b border-slate-800 pb-2 text-sm font-bold text-slate-100">
                      Case Explanation
                    </h3>
                    <p className="text-slate-400">{sar.case_file.explanation.source_note}</p>
                    {sar.case_file.explanation.paragraphs.map((item) => (
                      <div key={item.title}>
                        <h4 className="font-semibold text-slate-200">{item.title}</h4>
                        <p className="mt-0.5 leading-relaxed text-slate-300">{item.text}</p>
                      </div>
                    ))}
                    <div>
                      <h4 className="font-semibold text-slate-200">Analyst checklist</h4>
                      <ul className="mt-0.5 list-disc space-y-0.5 pl-4 text-slate-300">
                        {sar.case_file.review_checklist.map((item) => (
                          <li key={item}>{item}</li>
                        ))}
                      </ul>
                    </div>
                    <div data-testid="sar-export-check">
                      <h4 className="font-semibold text-slate-200">Second check at export</h4>
                      <p
                        className={`mt-0.5 ${
                          sar.case_file.export_check.passed ? "text-emerald-300" : "text-amber-200"
                        }`}
                      >
                        {sar.case_file.export_check.passed
                          ? "The stored report still matches the evidence recomputed for this export."
                          : "The stored report did not pass the check against recomputed evidence."}
                      </p>
                      {sar.case_file.export_check.issues.length > 0 && (
                        <ul className="mt-0.5 list-disc space-y-0.5 pl-4 text-amber-200">
                          {sar.case_file.export_check.issues.map((item) => (
                            <li key={item}>{item}</li>
                          ))}
                        </ul>
                      )}
                    </div>
                    {sar.case_file.key_tables.map((table) => (
                      <div key={table.title} data-testid="sar-key-table">
                        <h4 className="font-semibold text-slate-200">{table.title}</h4>
                        <div className="mt-1 overflow-x-auto rounded border border-slate-800">
                          <table className="w-full text-left font-mono text-[11px]">
                            <thead className="bg-navy-950 text-slate-400">
                              <tr>
                                {table.columns.map((column) => (
                                  <th key={column} className="px-2 py-1 font-medium">
                                    {column}
                                  </th>
                                ))}
                              </tr>
                            </thead>
                            <tbody className="divide-y divide-slate-800 text-slate-300">
                              {table.rows.map((row, rowIndex) => (
                                <tr key={rowIndex}>
                                  {row.map((cell, cellIndex) => (
                                    <td key={cellIndex} className="px-2 py-1 align-top">
                                      {cell}
                                    </td>
                                  ))}
                                </tr>
                              ))}
                            </tbody>
                          </table>
                        </div>
                        {table.total_rows > table.rows.length && (
                          <p className="mt-0.5 text-slate-400">
                            {table.rows.length} of {table.total_rows} rows shown.
                          </p>
                        )}
                      </div>
                    ))}
                    {sar.case_file.information_not_in_dataset.length > 0 && (
                      <div>
                        <h4 className="font-semibold text-slate-200">Information not in the dataset</h4>
                        <ul className="mt-0.5 list-disc space-y-0.5 pl-4 text-slate-300">
                          {sar.case_file.information_not_in_dataset.map((item) => (
                            <li key={item}>{item}</li>
                          ))}
                        </ul>
                      </div>
                    )}
                  </div>
                )}

                {/* Section A: Raw Quantitative Evidence (Strictly Separated) */}
                <div className="panel-card p-5 space-y-3 text-xs border-cyan-500/30">
                  <div className="flex items-center justify-between border-b border-slate-800 pb-2">
                    <h3 className="text-sm font-bold text-cyan-300 uppercase tracking-wide">
                      A. Raw Quantitative Evidence (Unedited Deterministic Facts)
                    </h3>
                    <span className="font-mono text-slate-400">
                      Graph Share: {(sar.raw_quantitative_evidence.shap_explanation.graph_contribution_ratio * 100).toFixed(1)}%
                    </span>
                  </div>

                  <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
                    <div className="space-y-1.5">
                      <div className="font-semibold text-slate-200">
                        Detected Patterns ({sar.raw_quantitative_evidence.detected_graph_patterns.length})
                      </div>
                      {sar.raw_quantitative_evidence.detected_graph_patterns.length === 0 ? (
                        <p className="text-slate-400">No patterns detected above configured thresholds.</p>
                      ) : (
                        sar.raw_quantitative_evidence.detected_graph_patterns.map((p, idx) => (
                          <div key={idx} className="rounded border border-slate-800 bg-navy-950 p-2">
                            <div className="font-mono font-semibold text-amber-300">
                              {p.pattern_type} ({(p.rule_strength * 100).toFixed(0)}%)
                            </div>
                            <p className="text-slate-300 mt-0.5">{p.evidence_details}</p>
                          </div>
                        ))
                      )}
                    </div>

                    <div className="space-y-1.5">
                      <div className="font-semibold text-slate-200">Top Local TreeSHAP Attributions</div>
                      {sar.raw_quantitative_evidence.shap_explanation.anonymized_caveat && (
                        <p className="text-[11px] text-indigo-300">
                          {sar.raw_quantitative_evidence.shap_explanation.anonymized_caveat}
                        </p>
                      )}
                      <div className="space-y-1 font-mono text-[11px]">
                        {sar.raw_quantitative_evidence.shap_explanation.top_attributions.slice(0, 6).map((a) => (
                          <div key={a.feature_name} className="flex justify-between gap-2 rounded bg-navy-950 px-2 py-1">
                            <span className="text-slate-300 truncate">{a.display_label}</span>
                            <span className={a.shap_value >= 0 ? "text-rose-300" : "text-emerald-300"}>
                              {a.shap_value >= 0 ? "+" : ""}
                              {a.shap_value.toFixed(4)}
                            </span>
                          </div>
                        ))}
                      </div>
                    </div>
                  </div>
                </div>

                {/* Section B: Verified Claims & AI-Compiled Narrative */}
                <div className="panel-card p-5 space-y-3 text-xs border-sky-500/30">
                  <div className="flex items-center justify-between border-b border-slate-800 pb-2">
                    <h3 className="text-sm font-bold text-sky-300 uppercase tracking-wide">
                      B. Verified Grounded Claims &amp; AI-Compiled Narrative
                    </h3>
                    {sar.verified_grounded_claims.grounding_verified ? (
                      <span className="inline-flex items-center gap-1 text-emerald-300 font-semibold">
                        <ShieldCheck className="h-4 w-4" /> Grounding Verified
                      </span>
                    ) : (
                      <span className="inline-flex items-center gap-1 text-amber-300 font-semibold">
                        <ShieldAlert className="h-4 w-4" /> Grounding Warnings
                      </span>
                    )}
                  </div>

                  {sar.verified_grounded_claims.grounding_warnings.length > 0 && (
                    <ul className="list-disc space-y-0.5 pl-4 text-amber-200">
                      {sar.verified_grounded_claims.grounding_warnings.map((item) => (
                        <li key={item}>{item}</li>
                      ))}
                    </ul>
                  )}

                  <p className="text-slate-100 leading-relaxed">
                    {sar.compiled_agent_narrative.executive_summary}
                  </p>

                  <div className="space-y-1.5">
                    <div className="font-semibold text-slate-300">Analyst Review Notes (Section 11)</div>
                    <div className="rounded border border-slate-800 bg-navy-950 p-3 text-slate-200">
                      {sar.analyst_review.analyst_notes}
                    </div>
                  </div>

                  <div className="rounded-lg border border-amber-500/30 bg-amber-950/30 p-3 text-[11px] text-amber-200">
                    {sar.disclaimers_and_limitations.legal_non_proof_caveat}
                  </div>
                </div>
              </div>
            ) : null}
          </div>
        </div>
      )}
    </div>
  );
}
