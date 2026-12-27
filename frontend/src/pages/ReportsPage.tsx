import React, { useState } from "react";
import { Link, useSearchParams } from "react-router-dom";
import { useQuery } from "@tanstack/react-query";
import { FileText, ShieldAlert, ShieldCheck } from "lucide-react";
import { fetchReports, fetchSarReport } from "../api/client";
import { EmptyState, ErrorAlert, LoadingState } from "../components/common/ErrorAlert";
import { DispositionBadge, OntologyPill, RiskBadge, shortRecordId } from "../components/common/RiskBadge";
import { ActionPill, datasetName, formatDate, PageHeader, Pager, patternName } from "../components/common/Ui";
import { SarExportButtons } from "../components/reports/SarExportButtons";
import type { DatasetId } from "../types/aml";

const PAGE_SIZE = 8;

export function ReportsPage(): React.ReactElement {
  const [searchParams, setSearchParams] = useSearchParams();
  const [scope, setScope] = useState<DatasetId | "">("");
  const [page, setPage] = useState<number>(1);

  const listQuery = useQuery({
    queryKey: ["reports", "page", scope, page],
    queryFn: ({ signal }) => fetchReports({ dataset_id: scope || undefined, page, page_size: PAGE_SIZE }, signal),
  });
  const listData = listQuery.data;
  const selectedInvId = searchParams.get("id") ?? listData?.items[0]?.investigation_id ?? "";

  const sarQuery = useQuery({
    queryKey: ["sar-report", selectedInvId],
    queryFn: ({ signal }) => fetchSarReport(selectedInvId, signal),
    enabled: Boolean(selectedInvId),
  });
  const sar = sarQuery.data;

  return (
    <div className="space-y-5">
      <PageHeader title="SAR Reports" description="Draft suspicious activity reports, ready for an analyst to review.">
        <select
          aria-label="Filter by dataset"
          value={scope}
          onChange={(e) => {
            setScope(e.target.value as DatasetId | "");
            setPage(1);
            setSearchParams({}, { replace: true });
          }}
          className="field w-auto py-2"
        >
          <option value="">All datasets</option>
          <option value="paysim">PaySim</option>
          <option value="elliptic">Elliptic</option>
        </select>
      </PageHeader>

      {listQuery.isLoading ? (
        <LoadingState label="Loading reports..." />
      ) : listQuery.error ? (
        <ErrorAlert error={listQuery.error} titleFallback="Reports could not be loaded" />
      ) : !listData || listData.items.length === 0 ? (
        <EmptyState
          title="No report yet"
          description="A report is created at the end of each investigation."
          action={
            <Link to="/investigations" className="btn-primary">
              New Investigation
            </Link>
          }
        />
      ) : (
        <>
          <section className="panel-card overflow-hidden">
            <div className="overflow-x-auto">
              <table className="data-table">
                <thead>
                  <tr>
                    <th>Report</th>
                    <th>Dataset</th>
                    <th>Transaction</th>
                    <th>Suggested action</th>
                    <th>Analyst decision</th>
                    <th>Evidence check</th>
                    <th>Generated on</th>
                    <th>Actions</th>
                  </tr>
                </thead>
                <tbody>
                  {listData.items.map((item) => {
                    const active = item.investigation_id === selectedInvId;
                    return (
                      <tr key={item.report_id} className={active ? "bg-brand-50" : "hover:bg-brand-50/60"}>
                        <td className="font-medium text-slate-900" title={item.report_id}>
                          {shortRecordId(item.report_id, 10, 5)}
                        </td>
                        <td>{datasetName(item.dataset_id)}</td>
                        <td title={item.record_id}>{shortRecordId(item.record_id, 6, 6)}</td>
                        <td>
                          <ActionPill action={item.recommended_action} />
                        </td>
                        <td>
                          <DispositionBadge disposition={item.analyst_disposition} />
                        </td>
                        <td>{item.grounding_verified ? "Passed" : "Warnings"}</td>
                        <td className="whitespace-nowrap">{formatDate(item.created_at)}</td>
                        <td>
                          <button
                            type="button"
                            aria-pressed={active}
                            onClick={() => setSearchParams({ id: item.investigation_id }, { replace: true })}
                            className="btn-light text-brand-600"
                          >
                            View
                          </button>
                        </td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
            <Pager
              page={page}
              totalPages={Math.max(1, Math.ceil(listData.total / PAGE_SIZE))}
              total={listData.total}
              onChange={(next) => {
                setPage(next);
                setSearchParams({}, { replace: true });
              }}
            />
          </section>

          <h2 className="text-lg font-semibold text-slate-900">Report Preview</h2>
            {sarQuery.isLoading ? (
              <LoadingState label="Preparing the report..." />
            ) : sarQuery.error ? (
              <ErrorAlert error={sarQuery.error} titleFallback="The report could not be shown" />
            ) : sar ? (
              <div className="space-y-4" data-testid="sar-preview-container">
                {/* Export & Header Card */}
                <div className="panel-card p-5 space-y-4">
                  <div className="flex flex-wrap items-start justify-between gap-4">
                    <div className="space-y-1">
                      <div className="flex flex-wrap items-center gap-2">
                        <FileText className="h-6 w-6 text-brand-600" />
                        <h3 className="text-base font-bold text-slate-900">Suspicious Activity Report {sar.header.report_id.slice(-12)}</h3>
                        <OntologyPill ontology={sar.header.graph_ontology} />
                      </div>
                      <p className="break-all text-xs text-slate-600">
                        Transaction {sar.raw_quantitative_evidence.identifiers.focal_record_id}
                      </p>
                    </div>
                    <SarExportButtons investigationId={sar.header.investigation_id} />
                  </div>

                  <div className="grid grid-cols-2 sm:grid-cols-4 gap-4 border-t border-slate-100 pt-4 text-sm">
                    <div>
                      <div className="text-slate-600">Risk score</div>
                      <div className="mt-1">
                        <RiskBadge
                          tier={sar.raw_quantitative_evidence.risk_scoring.risk_tier}
                          score={sar.raw_quantitative_evidence.risk_scoring.risk_score}
                        />
                      </div>
                    </div>
                    <div>
                      <div className="text-slate-600">Suggested action</div>
                      <div className="mt-1">
                        <ActionPill action={sar.raw_quantitative_evidence.risk_scoring.recommended_action} />
                      </div>
                    </div>
                    <div>
                      <div className="text-slate-600">Analyst decision</div>
                      <div className="mt-1">
                        <DispositionBadge disposition={sar.analyst_review.analyst_disposition} />
                      </div>
                    </div>
                    <div>
                      <div className="text-slate-600">Network checked</div>
                      <div className="mt-1 text-slate-800">
                        {sar.raw_quantitative_evidence.subgraph_summary.node_count} points,{" "}
                        {sar.raw_quantitative_evidence.subgraph_summary.edge_count} links
                      </div>
                    </div>
                  </div>
                </div>

                {sar.case_file && (
                  <div className="panel-card p-5 space-y-4 text-sm" data-testid="sar-case-explanation">
                    <h3 className="border-b border-slate-200 pb-2 text-base font-semibold text-slate-900">
                      Case Explanation
                    </h3>
                    <p className="text-slate-600">{sar.case_file.explanation.source_note}</p>
                    {sar.case_file.explanation.paragraphs.map((item) => (
                      <div key={item.title}>
                        <h4 className="font-semibold text-slate-800">{item.title}</h4>
                        <p className="mt-0.5 leading-relaxed text-slate-700">{item.text}</p>
                      </div>
                    ))}
                    <div>
                      <h4 className="font-semibold text-slate-800">Analyst checklist</h4>
                      <ul className="mt-0.5 list-disc space-y-0.5 pl-4 text-slate-700">
                        {sar.case_file.review_checklist.map((item) => (
                          <li key={item}>{item}</li>
                        ))}
                      </ul>
                    </div>
                    <div data-testid="sar-export-check">
                      <h4 className="font-semibold text-slate-800">Second check at export</h4>
                      <p
                        className={`mt-0.5 ${
                          sar.case_file.export_check.passed ? "text-emerald-700" : "text-amber-700"
                        }`}
                      >
                        {sar.case_file.export_check.passed
                          ? "The stored report still matches the evidence recomputed for this export."
                          : "The stored report did not pass the check against recomputed evidence."}
                      </p>
                      {sar.case_file.export_check.issues.length > 0 && (
                        <ul className="mt-0.5 list-disc space-y-0.5 pl-4 text-amber-700">
                          {sar.case_file.export_check.issues.map((item) => (
                            <li key={item}>{item}</li>
                          ))}
                        </ul>
                      )}
                    </div>
                    {sar.case_file.key_tables.map((table) => (
                      <div key={table.title} data-testid="sar-key-table">
                        <h4 className="font-semibold text-slate-800">{table.title}</h4>
                        <div className="mt-1 overflow-x-auto rounded border border-slate-200">
                          <table className="w-full text-left text-xs">
                            <thead className="bg-slate-50 text-slate-600">
                              <tr>
                                {table.columns.map((column) => (
                                  <th key={column} className="px-2 py-1 font-medium">
                                    {column}
                                  </th>
                                ))}
                              </tr>
                            </thead>
                            <tbody className="divide-y divide-slate-200 text-slate-700">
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
                          <p className="mt-0.5 text-slate-600">
                            {table.rows.length} of {table.total_rows} rows shown.
                          </p>
                        )}
                      </div>
                    ))}
                    {sar.case_file.information_not_in_dataset.length > 0 && (
                      <div>
                        <h4 className="font-semibold text-slate-800">Information not in the dataset</h4>
                        <ul className="mt-0.5 list-disc space-y-0.5 pl-4 text-slate-700">
                          {sar.case_file.information_not_in_dataset.map((item) => (
                            <li key={item}>{item}</li>
                          ))}
                        </ul>
                      </div>
                    )}
                  </div>
                )}

                {/* Section A: Raw Quantitative Evidence (Strictly Separated) */}
                <div className="panel-card p-5 space-y-4 text-sm">
                  <div className="flex items-center justify-between border-b border-slate-200 pb-2">
                    <h3 className="text-base font-semibold text-slate-900">
                      A. Raw Quantitative Evidence (facts from the code)
                    </h3>
                    <span className="text-slate-600">
                      Share explained by the network: {(sar.raw_quantitative_evidence.shap_explanation.graph_contribution_ratio * 100).toFixed(1)}%
                    </span>
                  </div>

                  <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
                    <div className="space-y-1.5">
                      <div className="font-semibold text-slate-800">
                        Patterns found ({sar.raw_quantitative_evidence.detected_graph_patterns.length})
                      </div>
                      {sar.raw_quantitative_evidence.detected_graph_patterns.length === 0 ? (
                        <p className="text-slate-600">No known pattern found.</p>
                      ) : (
                        sar.raw_quantitative_evidence.detected_graph_patterns.map((p, idx) => (
                          <div key={idx} className="rounded border border-slate-200 bg-slate-50 p-2">
                            <div className="font-semibold text-slate-900">
                              {patternName(p.pattern_type)} (rule strength {(p.rule_strength * 100).toFixed(0)}%)
                            </div>
                            <p className="text-slate-700 mt-0.5">{p.evidence_details}</p>
                          </div>
                        ))
                      )}
                    </div>

                    <div className="space-y-1.5">
                      <div className="font-semibold text-slate-800">Main reasons for the score (SHAP)</div>
                      {sar.raw_quantitative_evidence.shap_explanation.anonymized_caveat && (
                        <p className="text-xs text-slate-600">
                          {sar.raw_quantitative_evidence.shap_explanation.anonymized_caveat}
                        </p>
                      )}
                      <div className="space-y-1 text-xs">
                        {sar.raw_quantitative_evidence.shap_explanation.top_attributions.slice(0, 6).map((a) => (
                          <div key={a.feature_name} className="flex justify-between gap-2 rounded bg-slate-50 px-2 py-1">
                            <span className="text-slate-700 truncate">{a.display_label}</span>
                            <span className={a.shap_value >= 0 ? "text-rose-700" : "text-emerald-700"}>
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
                <div className="panel-card p-5 space-y-4 text-sm">
                  <div className="flex items-center justify-between border-b border-slate-200 pb-2">
                    <h3 className="text-base font-semibold text-slate-900">
                      B. Verified Grounded Claims &amp; AI-Compiled Narrative
                    </h3>
                    {sar.verified_grounded_claims.grounding_verified ? (
                      <span className="inline-flex items-center gap-1 text-emerald-700 font-semibold">
                        <ShieldCheck className="h-4 w-4" /> Evidence check passed
                      </span>
                    ) : (
                      <span className="inline-flex items-center gap-1 text-amber-700 font-semibold">
                        <ShieldAlert className="h-4 w-4" /> Evidence check: warnings
                      </span>
                    )}
                  </div>

                  {sar.verified_grounded_claims.grounding_warnings.length > 0 && (
                    <ul className="list-disc space-y-0.5 pl-4 text-amber-700">
                      {sar.verified_grounded_claims.grounding_warnings.map((item) => (
                        <li key={item}>{item}</li>
                      ))}
                    </ul>
                  )}

                  <p className="text-slate-900 leading-relaxed">
                    {sar.compiled_agent_narrative.executive_summary}
                  </p>

                  <div className="space-y-1.5">
                    <div className="font-semibold text-slate-700">Analyst notes</div>
                    <div className="rounded border border-slate-200 bg-slate-50 p-3 text-slate-800">
                      {sar.analyst_review.analyst_notes}
                    </div>
                  </div>

                  <div className="rounded-lg border border-amber-200 bg-amber-50 p-3 text-xs text-amber-700">
                    {sar.disclaimers_and_limitations.legal_non_proof_caveat}
                  </div>
                </div>
              </div>
            ) : null}
        </>
      )}
    </div>
  );
}
