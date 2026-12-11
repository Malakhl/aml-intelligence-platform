import React, { useEffect, useState } from "react";
import { Link } from "react-router-dom";
import { useMutation, useQuery } from "@tanstack/react-query";
import {
  Bot,
  CheckCircle2,
  ChevronLeft,
  ChevronRight,
  ExternalLink,
  FileText,
  GitBranch,
  Loader2,
  Play,
  ShieldAlert,
  ShieldCheck,
  Sparkles,
  XCircle,
} from "lucide-react";
import {
  fetchAlerts,
  fetchCaseDetail,
  fetchInvestigations,
  runPlannedCopilotQuery,
} from "../api/client";
import { EmptyState, ErrorAlert, LoadingState } from "../components/common/ErrorAlert";
import { DispositionBadge, shortRecordId } from "../components/common/RiskBadge";
import { AgentTimeline } from "../components/investigation/AgentTimeline";
import { useAmlContext } from "../context/AmlContext";
import type { DatasetId, InvestigationSummaryItem, PlanQueryResponse } from "../types/aml";

const SAMPLE_QUESTIONS: string[] = [
  "Why was this record flagged and which SHAP features contributed most?",
  "Inspect the bounded subgraph NetworkX centrality and detect AML graph patterns.",
  "Evaluate configured typology prerequisites and execute a full verified SAR investigation.",
];

export function InvestigationsPage(): React.ReactElement {
  const { datasetId } = useAmlContext();
  const [scopeAll, setScopeAll] = useState<boolean>(false);
  const [page, setPage] = useState<number>(1);
  const [selectedItem, setSelectedItem] = useState<InvestigationSummaryItem | null>(null);

  // Analyst Copilot (Phase 09 Dynamic Planner & Bounded Tool Use) state
  const [copilotDataset, setCopilotDataset] = useState<DatasetId>(datasetId);
  const [copilotRecordId, setCopilotRecordId] = useState<string>("");
  const [copilotQuestion, setCopilotQuestion] = useState<string>(SAMPLE_QUESTIONS[0]);
  const [copilotMaxTurns, setCopilotMaxTurns] = useState<number>(5);
  const [copilotResult, setCopilotResult] = useState<PlanQueryResponse | null>(null);

  useEffect(() => {
    setCopilotDataset(datasetId);
  }, [datasetId]);

  const sampleAlertsQuery = useQuery({
    queryKey: ["copilot-sample-alerts", copilotDataset],
    queryFn: ({ signal }) =>
      fetchAlerts({ dataset_id: copilotDataset, split: "test", page: 1, page_size: 5 }, signal),
  });

  useEffect(() => {
    if (!copilotRecordId && sampleAlertsQuery.data?.items?.length) {
      setCopilotRecordId(sampleAlertsQuery.data.items[0].record_id);
    }
  }, [sampleAlertsQuery.data, copilotRecordId]);

  const copilotMutation = useMutation({
    mutationFn: () =>
      runPlannedCopilotQuery({
        question: copilotQuestion.trim(),
        dataset_id: copilotDataset,
        record_id: copilotRecordId.trim(),
        max_turns: copilotMaxTurns,
        mode: "auto",
      }),
    onSuccess: (res) => {
      setCopilotResult(res);
    },
  });

  const listQuery = useQuery({
    queryKey: ["investigations", "page", scopeAll ? "all" : datasetId, page],
    queryFn: ({ signal }) =>
      fetchInvestigations(
        {
          dataset_id: scopeAll ? undefined : datasetId,
          page,
          page_size: 20,
        },
        signal,
      ),
  });

  const detailQuery = useQuery({
    queryKey: ["investigation-trace-detail", selectedItem?.dataset_id, selectedItem?.record_id],
    queryFn: ({ signal }) =>
      fetchCaseDetail(selectedItem!.dataset_id, selectedItem!.record_id, { hops: 2, max_nodes: 60 }, signal),
    enabled: Boolean(selectedItem),
  });

  const data = listQuery.data;
  const totalPages = data ? Math.max(1, Math.ceil(data.total / data.page_size)) : 1;

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-4">
        <div>
          <h1 className="text-xl font-bold tracking-tight text-white">
            Multi-Agent Monitoring &amp; Investigation Cases
          </h1>
          <p className="text-xs text-slate-400">
            Persisted 4-agent LangGraph runs, deterministic verifier audits, latency telemetry &amp; human sign-off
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

      {/* Phase 09: Analyst Copilot (Dynamic Pydantic v2 Planner & Bounded Tool Use) */}
      <section className="panel-card p-5 space-y-4" data-testid="analyst-copilot-panel">
        <div className="flex flex-wrap items-center justify-between gap-3 border-b border-slate-800 pb-3">
          <div className="flex items-center gap-2.5">
            <Sparkles className="h-4 w-4 text-sky-400" />
            <div>
              <h2 className="text-sm font-semibold text-white">
                Analyst Copilot (Dynamic Planner &amp; Bounded Tool Use)
              </h2>
              <p className="text-[11px] text-slate-400">
                Two-phase Pydantic v2 JSON Plan (Literal tool allowlist) + bounded max_turns execution loop (zero ground-truth labels)
              </p>
            </div>
          </div>
          {copilotResult && (
            <div className="flex flex-wrap items-center gap-2 text-[11px] font-mono">
              <span className="rounded border border-sky-500/40 bg-sky-950/30 px-2 py-0.5 text-sky-200">
                planner: {copilotResult.plan.planning_mode}
              </span>
              <span className="rounded border border-emerald-500/40 bg-emerald-950/30 px-2 py-0.5 text-emerald-200">
                turns: {copilotResult.turns_executed} / {copilotResult.max_turns}
              </span>
              <span className="rounded border border-slate-700 bg-navy-950 px-2 py-0.5 text-slate-300">
                stop: {copilotResult.stop_reason}
              </span>
            </div>
          )}
        </div>

        <form
          onSubmit={(e) => {
            e.preventDefault();
            if (!copilotQuestion.trim() || !copilotRecordId.trim()) return;
            copilotMutation.mutate();
          }}
          className="grid grid-cols-1 lg:grid-cols-12 gap-3 text-xs"
        >
          <div className="lg:col-span-2 space-y-1">
            <label htmlFor="copilot-dataset" className="block text-[11px] font-medium text-slate-400">
              Dataset Ontology
            </label>
            <select
              id="copilot-dataset"
              value={copilotDataset}
              onChange={(e) => {
                setCopilotDataset(e.target.value as DatasetId);
                setCopilotRecordId("");
              }}
              className="w-full rounded-lg border border-slate-700 bg-navy-950 px-2.5 py-2 text-slate-100"
            >
              <option value="paysim">paysim (Account-Transfer)</option>
              <option value="elliptic">elliptic (Tx-Dependency)</option>
            </select>
          </div>

          <div className="lg:col-span-4 space-y-1">
            <label htmlFor="copilot-record-id" className="block text-[11px] font-medium text-slate-400">
              Target Record ID
            </label>
            <div className="flex gap-1.5">
              <input
                id="copilot-record-id"
                type="text"
                value={copilotRecordId}
                onChange={(e) => setCopilotRecordId(e.target.value)}
                placeholder="Enter PaySim record_id or Elliptic txId..."
                className="min-w-0 flex-1 rounded-lg border border-slate-700 bg-navy-950 px-2.5 py-2 font-mono text-[11px] text-slate-100"
                required
              />
              {sampleAlertsQuery.data?.items && sampleAlertsQuery.data.items.length > 0 && (
                <select
                  aria-label="Pick top alert record"
                  value=""
                  onChange={(e) => {
                    if (e.target.value) setCopilotRecordId(e.target.value);
                  }}
                  className="w-28 rounded-lg border border-slate-700 bg-navy-950 px-2 py-2 text-[11px] text-slate-300"
                >
                  <option value="">Top Alerts...</option>
                  {sampleAlertsQuery.data.items.map((a) => (
                    <option key={a.record_id} value={a.record_id}>
                      {shortRecordId(a.record_id, 6, 4)} ({a.risk_score.toFixed(1)})
                    </option>
                  ))}
                </select>
              )}
            </div>
          </div>

          <div className="lg:col-span-4 space-y-1">
            <label htmlFor="copilot-question" className="block text-[11px] font-medium text-slate-400">
              Analyst Question
            </label>
            <input
              id="copilot-question"
              type="text"
              value={copilotQuestion}
              onChange={(e) => setCopilotQuestion(e.target.value)}
              placeholder="Ask about risk drivers, subgraph centrality, patterns, or run SAR..."
              className="w-full rounded-lg border border-slate-700 bg-navy-950 px-3 py-2 text-slate-100"
              required
            />
          </div>

          <div className="lg:col-span-2 flex items-end gap-2">
            <div className="w-20 space-y-1">
              <label htmlFor="copilot-max-turns" className="block text-[11px] font-medium text-slate-400">
                max_turns
              </label>
              <input
                id="copilot-max-turns"
                type="number"
                min={1}
                max={10}
                value={copilotMaxTurns}
                onChange={(e) => setCopilotMaxTurns(Math.max(1, Math.min(10, Number(e.target.value) || 5)))}
                className="w-full rounded-lg border border-slate-700 bg-navy-950 px-2 py-2 font-mono text-slate-100"
              />
            </div>
            <button
              type="submit"
              disabled={copilotMutation.isPending || !copilotRecordId.trim()}
              className="flex-1 inline-flex items-center justify-center gap-1.5 rounded-lg bg-sky-600 px-3 py-2 font-semibold text-white hover:bg-sky-500 disabled:opacity-50"
            >
              {copilotMutation.isPending ? (
                <Loader2 className="h-3.5 w-3.5 animate-spin" />
              ) : (
                <Play className="h-3.5 w-3.5" />
              )}
              <span>Run Plan</span>
            </button>
          </div>
        </form>

        <div className="flex flex-wrap gap-2">
          {SAMPLE_QUESTIONS.map((q) => (
            <button
              key={q}
              type="button"
              onClick={() => setCopilotQuestion(q)}
              className="rounded-md border border-slate-800 bg-navy-950/70 px-2.5 py-1 text-[11px] text-slate-300 hover:border-sky-500/40 hover:text-sky-200"
            >
              {q}
            </button>
          ))}
        </div>

        {copilotMutation.error && (
          <ErrorAlert error={copilotMutation.error} titleFallback="Copilot Plan Execution Failed" />
        )}

        {copilotResult && (
          <div className="grid grid-cols-1 lg:grid-cols-12 gap-4 pt-2 border-t border-slate-800/80" data-testid="copilot-results">
            {/* Validated Pydantic v2 Plan & Bounded Step Trace */}
            <div className="lg:col-span-6 space-y-2">
              <div className="text-xs font-semibold text-slate-200">
                1. Pydantic v2 Plan &amp; Bounded Execution Trace
              </div>
              <div className="space-y-2 max-h-72 overflow-y-auto pr-1">
                {copilotResult.step_traces.map((st) => (
                  <div key={`${st.step}-${st.tool}`} className="rounded-lg border border-slate-800 bg-navy-950/80 p-3 text-xs space-y-1">
                    <div className="flex items-center justify-between gap-2 font-mono">
                      <span className="font-semibold text-sky-300">
                        Step {st.step}: {st.tool}
                      </span>
                      <span
                        className={`inline-flex items-center gap-1 rounded px-1.5 py-0.5 text-[10px] ${
                          st.status === "success"
                            ? "bg-emerald-950/60 text-emerald-300"
                            : st.status === "failed"
                              ? "bg-rose-950/60 text-rose-300"
                              : "bg-slate-800 text-slate-300"
                        }`}
                      >
                        {st.status === "success" && <CheckCircle2 className="h-3 w-3" />}
                        {st.status === "failed" && <XCircle className="h-3 w-3" />}
                        {st.status} · {st.duration_ms.toFixed(1)} ms
                      </span>
                    </div>
                    <p className="text-[11px] text-slate-300">{st.description}</p>
                    <div className="font-mono text-[10px] text-slate-400 break-all">
                      args={JSON.stringify(st.args)}
                      {st.injected_context_tools.length > 0 && ` | prior_context=${JSON.stringify(st.injected_context_tools)}`}
                    </div>
                    {st.error && <div className="text-[11px] text-rose-300 font-mono">error: {st.error}</div>}
                  </div>
                ))}
              </div>
            </div>

            {/* Grounded Answer Synthesis */}
            <div className="lg:col-span-6 space-y-2">
              <div className="text-xs font-semibold text-slate-200">
                2. Synthesized Grounded Answer (Zero Ground Truth)
              </div>
              <pre className="whitespace-pre-wrap rounded-lg border border-slate-800 bg-navy-950/80 p-3 font-mono text-[11px] leading-relaxed text-slate-200 max-h-72 overflow-y-auto">
                {copilotResult.grounded_answer}
              </pre>
            </div>
          </div>
        )}
      </section>

      {listQuery.isLoading ? (
        <LoadingState label="Loading persisted multi-agent investigation logs..." />
      ) : listQuery.error ? (
        <ErrorAlert error={listQuery.error} titleFallback="Failed to Load Investigations" />
      ) : !data || data.items.length === 0 ? (
        <EmptyState
          title="No persisted multi-agent investigations yet"
          description="Open any alert inside the Case Workbench and click Run Investigation to execute the 4-agent LangGraph pipeline."
          action={
            <Link
              to="/alerts"
              className="rounded-lg bg-sky-600 px-3.5 py-1.5 text-xs font-semibold text-white hover:bg-sky-500"
            >
              Browse Alert Queue
            </Link>
          }
        />
      ) : (
        <div className="grid grid-cols-1 xl:grid-cols-12 gap-6">
          <div className="xl:col-span-7 panel-card overflow-hidden">
            <div className="overflow-x-auto">
              <table className="w-full text-left text-xs">
                <thead className="border-b border-slate-800 bg-navy-950/90 text-[11px] uppercase tracking-wider text-slate-400">
                  <tr>
                    <th className="px-4 py-3">Investigation &amp; Record</th>
                    <th className="px-3 py-3">Grounding</th>
                    <th className="px-3 py-3">Recommended</th>
                    <th className="px-3 py-3">Disposition</th>
                    <th className="px-4 py-3 text-right">Actions</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-800/70">
                  {data.items.map((inv) => {
                    const active = selectedItem?.investigation_id === inv.investigation_id;
                    return (
                      <tr
                        key={inv.investigation_id}
                        className={`cursor-pointer transition-colors ${
                          active ? "bg-sky-950/40" : "hover:bg-navy-800/40"
                        }`}
                        onClick={() => {
                          setSelectedItem(inv);
                          setCopilotDataset(inv.dataset_id);
                          setCopilotRecordId(inv.record_id);
                        }}
                      >
                        <td className="px-4 py-3">
                          <div className="font-mono font-semibold text-sky-300">
                            {inv.investigation_id}
                          </div>
                          <div className="font-mono text-[11px] text-slate-400">
                            {inv.dataset_id} · {shortRecordId(inv.record_id, 14, 10)}
                          </div>
                        </td>
                        <td className="px-3 py-3">
                          {inv.grounding_verified ? (
                            <span className="inline-flex items-center gap-1 text-emerald-300 font-mono">
                              <ShieldCheck className="h-3.5 w-3.5" /> Verified
                            </span>
                          ) : (
                            <span className="inline-flex items-center gap-1 text-amber-300 font-mono">
                              <ShieldAlert className="h-3.5 w-3.5" /> Warnings
                            </span>
                          )}
                        </td>
                        <td className="px-3 py-3 font-mono text-slate-200">{inv.recommended_action}</td>
                        <td className="px-3 py-3">
                          <DispositionBadge disposition={inv.analyst_disposition} />
                        </td>
                        <td className="px-4 py-3 text-right space-x-2">
                          <Link
                            to={`/cases/${inv.dataset_id}/${encodeURIComponent(inv.record_id)}`}
                            onClick={(e) => e.stopPropagation()}
                            className="inline-flex items-center gap-1 rounded border border-slate-700 bg-navy-950 px-2 py-1 text-sky-300 hover:border-sky-500/60"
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
                Page {data.page} / {totalPages} ({data.total} total)
              </span>
              <div className="flex items-center gap-2">
                <button
                  type="button"
                  disabled={page <= 1}
                  onClick={() => setPage((p) => Math.max(1, p - 1))}
                  className="inline-flex items-center gap-1 rounded border border-slate-700 bg-navy-950 px-2.5 py-1 text-slate-200 disabled:opacity-40"
                >
                  <ChevronLeft className="h-3.5 w-3.5" /> Prev
                </button>
                <button
                  type="button"
                  disabled={page >= totalPages}
                  onClick={() => setPage((p) => Math.min(totalPages, p + 1))}
                  className="inline-flex items-center gap-1 rounded border border-slate-700 bg-navy-950 px-2.5 py-1 text-slate-200 disabled:opacity-40"
                >
                  Next <ChevronRight className="h-3.5 w-3.5" />
                </button>
              </div>
            </div>
          </div>

          {/* Right Execution Trace Drawer */}
          <div className="xl:col-span-5 space-y-4">
            {!selectedItem ? (
              <EmptyState
                title="Select an investigation row"
                description="Click any persisted investigation on the left to inspect its 4-agent LangGraph execution traces and verifier audit."
              />
            ) : detailQuery.isLoading ? (
              <LoadingState label="Loading agent execution traces..." />
            ) : detailQuery.error ? (
              <ErrorAlert error={detailQuery.error} titleFallback="Failed to load execution traces" />
            ) : detailQuery.data?.latest_investigation ? (
              <div className="space-y-4">
                <AgentTimeline
                  traces={detailQuery.data.latest_investigation.traces}
                  executionMode={detailQuery.data.latest_investigation.execution_mode}
                />

                {detailQuery.data.latest_investigation.reflection_trace &&
                  detailQuery.data.latest_investigation.reflection_trace.length > 0 && (
                    <div className="panel-card p-4 space-y-2 text-xs" data-testid="reflection-trace-panel">
                      <div className="flex items-center gap-2 font-semibold text-white">
                        <GitBranch className="h-4 w-4 text-sky-400" />
                        <span>
                          Reflection Loop Trace ({detailQuery.data.latest_investigation.reflection_trace.length} pass
                          {detailQuery.data.latest_investigation.reflection_trace.length > 1 ? "es" : ""})
                        </span>
                      </div>
                      <div className="space-y-2">
                        {detailQuery.data.latest_investigation.reflection_trace.map((entry, idx) => {
                          const verPassed = Boolean(entry.verifier_passed);
                          const codes = Array.isArray(entry.diagnostic_codes)
                            ? (entry.diagnostic_codes as string[])
                            : [];
                          return (
                            <div
                              key={`${String(entry.version ?? idx)}-${idx}`}
                              className="rounded-lg border border-slate-800 bg-navy-950/80 p-2.5 space-y-1"
                            >
                              <div className="flex items-center justify-between font-mono text-[11px]">
                                <span className="font-semibold text-sky-300">
                                  {String(entry.version ?? `V${idx + 1}`)} (iter {String(entry.iteration ?? idx + 1)} / max_retries{" "}
                                  {String(entry.max_retries ?? 1)})
                                </span>
                                <span className={verPassed ? "text-emerald-300" : "text-amber-300"}>
                                  {verPassed ? "Verifier: PASS" : `Verifier Critique (${codes.join(", ") || "FAIL"})`}
                                </span>
                              </div>
                              <p className="text-[11px] text-slate-300 line-clamp-2">
                                {String(entry.draft_executive_summary ?? "")}
                              </p>
                            </div>
                          );
                        })}
                      </div>
                    </div>
                  )}

                <div className="panel-card p-4 space-y-3 text-xs">
                  <div className="flex items-center justify-between">
                    <div className="flex items-center gap-2 font-semibold text-white">
                      <Bot className="h-4 w-4 text-sky-400" />
                      <span>Trace Telemetry ({detailQuery.data.latest_investigation.traces.length} steps)</span>
                    </div>
                    <Link
                      to="/reports"
                      className="inline-flex items-center gap-1 text-sky-400 hover:text-sky-300"
                    >
                      <FileText className="h-3.5 w-3.5" /> View SAR
                    </Link>
                  </div>
                  <div className="space-y-2 max-h-80 overflow-y-auto pr-1">
                    {detailQuery.data.latest_investigation.traces.map((tr) => (
                      <div key={tr.trace_id} className="rounded-lg border border-slate-800 bg-navy-950/80 p-3 space-y-1">
                        <div className="flex justify-between font-mono">
                          <span className="font-semibold text-sky-300">
                            #{tr.step_order} {tr.agent_name}
                          </span>
                          <span className="text-slate-400">
                            {tr.latency_ms.toFixed(1)} ms (iter {tr.iteration})
                          </span>
                        </div>
                        <div className="font-mono text-[11px] text-slate-400">
                          Tokens:{" "}
                          {tr.token_usage ? JSON.stringify(tr.token_usage) : "deterministic / 0 external tokens"}
                        </div>
                      </div>
                    ))}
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
