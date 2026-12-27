import React, { useState } from "react";
import { Link, useSearchParams } from "react-router-dom";
import { useQuery } from "@tanstack/react-query";
import { fetchCaseDetail, fetchInvestigations } from "../api/client";
import { EmptyState, ErrorAlert, LoadingState } from "../components/common/ErrorAlert";
import { shortRecordId } from "../components/common/RiskBadge";
import { datasetName, formatDate, formatDuration, PageHeader, StatusPill } from "../components/common/Ui";
import { AgentTimeline } from "../components/investigation/AgentTimeline";
import { CopilotPanel } from "../components/investigation/CopilotPanel";
import { ReActStepsPanel } from "../components/investigation/ReActStepsPanel";

export function AgentExecutionPage(): React.ReactElement {
  const [searchParams, setSearchParams] = useSearchParams();
  const [showTrace, setShowTrace] = useState(false);

  const listQuery = useQuery({
    queryKey: ["investigations", "agent-page"],
    queryFn: ({ signal }) => fetchInvestigations({ page: 1, page_size: 100 }, signal),
  });
  const items = listQuery.data?.items ?? [];
  const selected = items.find((i) => i.investigation_id === searchParams.get("id")) ?? items[0];

  // The API returns agent steps with the case, for its latest investigation only.
  const detailQuery = useQuery({
    queryKey: ["investigation-trace-detail", selected?.dataset_id, selected?.record_id],
    queryFn: ({ signal }) =>
      fetchCaseDetail(selected!.dataset_id, selected!.record_id, { hops: 2, max_nodes: 60 }, signal),
    enabled: Boolean(selected),
  });
  const inv = detailQuery.data?.latest_investigation;
  const reflection = inv?.reflection_trace ?? [];
  const reactTools = new Set<string>();
  for (const step of inv?.pattern_analysis?.execution_trace ?? []) {
    for (const call of Array.isArray(step.tool_calls) ? step.tool_calls : []) {
      if (typeof call?.tool_name === "string") reactTools.add(call.tool_name);
    }
  }
  const agentTime =
    (inv?.traces ?? []).reduce((sum, t) => sum + t.latency_ms, 0) + (inv?.pattern_analysis?.latency_ms ?? 0);

  return (
    <div className="space-y-5">
      <PageHeader title="Agent Execution" description="What each agent did, in order, for one investigation.">
        {items.length > 0 && (
          <label className="flex items-center gap-2 text-sm text-slate-700">
            Investigation
            <select
              className="field w-auto max-w-xs"
              value={selected?.investigation_id ?? ""}
              onChange={(e) => {
                setSearchParams({ id: e.target.value }, { replace: true });
                setShowTrace(false);
              }}
            >
              {items.map((i) => (
                <option key={i.investigation_id} value={i.investigation_id}>
                  {datasetName(i.dataset_id)} {i.investigation_id.slice(-12)}, {formatDate(i.created_at)}
                </option>
              ))}
            </select>
          </label>
        )}
      </PageHeader>

      {listQuery.isLoading || detailQuery.isLoading ? (
        <LoadingState label="Loading the agent steps. This can take a few seconds." />
      ) : listQuery.error || detailQuery.error ? (
        <ErrorAlert error={listQuery.error ?? detailQuery.error} titleFallback="The agent steps could not be loaded" />
      ) : !selected || !inv ? (
        <EmptyState
          title="No investigation yet"
          description="Start an investigation to see the agents at work."
          action={
            <Link to="/investigations" className="btn-primary">
              New Investigation
            </Link>
          }
        />
      ) : (
        <>
          {inv.investigation_id !== selected.investigation_id && (
            <p className="rounded-lg border border-amber-200 bg-amber-50 p-3 text-sm text-amber-900">
              This transaction was investigated again later. The steps below belong to the latest investigation,{" "}
              {inv.investigation_id}.
            </p>
          )}
          <div className="grid grid-cols-1 items-start gap-5 xl:grid-cols-12">
            <div className="xl:col-span-7">
              <AgentTimeline
                traces={inv.traces}
                executionMode={inv.execution_mode}
                patternAnalysis={inv.pattern_analysis}
              />
            </div>
            <section className="panel-card p-5 text-sm xl:col-span-5">
              <div className="flex items-center justify-between gap-3">
                <h2 className="text-base font-semibold text-slate-900">Execution Details</h2>
                <StatusPill status={inv.status} />
              </div>
              <dl className="mt-4 divide-y divide-slate-100">
                {[
                  ["Provider", inv.actual_provider ?? "not recorded"],
                  ["Provider requested", inv.requested_provider ?? "not recorded"],
                  ["Agent time, added up", formatDuration(agentTime)],
                  ["Corrections after checking", reflection.length > 0 ? String(reflection.length - 1) : "not recorded"],
                  ["Report check", inv.grounding_verified ? "Passed" : "Warnings"],
                  ["Tools in the code", "Neo4j, NetworkX, XGBoost, SHAP, AML rules"],
                  ["Tools chosen by the agent", reactTools.size > 0 ? [...reactTools].join(", ") : "none in this run"],
                ].map(([label, value]) => (
                  <div key={label} className="flex justify-between gap-4 py-2.5">
                    <dt className="text-slate-600">{label}</dt>
                    <dd className="break-words text-right font-medium text-slate-900">{value}</dd>
                  </div>
                ))}
              </dl>
              <div className="mt-4 flex flex-wrap gap-2">
                <button
                  type="button"
                  aria-expanded={showTrace}
                  onClick={() => setShowTrace((v) => !v)}
                  className="btn-primary flex-1"
                >
                  {showTrace ? "Hide Full Trace" : "View Full Trace"}
                </button>
                <Link
                  to={`/cases/${inv.dataset_id}/${encodeURIComponent(inv.record_id)}?tab=report`}
                  className="btn-light flex-1 text-sm"
                >
                  Open Report
                </Link>
              </div>
            </section>
          </div>

          {showTrace && (
            <section className="panel-card overflow-x-auto" data-testid="full-trace">
              <table className="data-table">
                <thead>
                  <tr>
                    <th>Step</th>
                    <th>Agent in the code</th>
                    <th>Time</th>
                    <th>Provider</th>
                    <th>Model</th>
                    <th>Tokens in / out</th>
                    <th>Fallback reason</th>
                  </tr>
                </thead>
                <tbody>
                  {inv.traces.map((t) => (
                    <tr key={t.trace_id}>
                      <td>{t.step_order}</td>
                      <td>{t.agent_name}</td>
                      <td className="whitespace-nowrap">{formatDuration(t.latency_ms)}</td>
                      <td>{String(t.token_usage?.actual_provider ?? "not recorded")}</td>
                      <td>{String(t.token_usage?.model ?? "not recorded")}</td>
                      <td>
                        {String(t.token_usage?.prompt_tokens ?? "–")} / {String(t.token_usage?.completion_tokens ?? "–")}
                      </td>
                      <td>{String(t.token_usage?.fallback_reason ?? "–")}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </section>
          )}

          <div className="grid grid-cols-1 items-start gap-5 xl:grid-cols-2">
            <ReActStepsPanel analysis={inv.pattern_analysis} fallbackReason={inv.pattern_agent_fallback_reason} />
            {reflection.length > 0 && (
              <section className="panel-card p-5 text-sm" data-testid="reflection-trace-panel">
                <h2 className="font-semibold text-slate-900">Report Check</h2>
                <p className="text-xs text-slate-600">
                  A program compares each claim with the evidence. The agent may correct its text once.
                </p>
                <ol className="mt-3 space-y-3">
                  {reflection.map((entry, index) => {
                    const passed = Boolean(entry.verifier_passed);
                    const codes = Array.isArray(entry.diagnostic_codes) ? entry.diagnostic_codes.join(", ") : "";
                    return (
                      <li key={index} className="rounded-lg border border-slate-200 p-3">
                        <div className="flex flex-wrap justify-between gap-2 font-medium">
                          <span className="text-slate-900">
                            {String(entry.version ?? `V${index + 1}`)} (iter {String(entry.iteration ?? index + 1)} /
                            max_retries {String(entry.max_retries ?? 1)})
                          </span>
                          <span className={passed ? "text-emerald-700" : "text-amber-700"}>
                            {passed ? "Verifier: PASS" : `Verifier: ${codes || "FAIL"}`}
                          </span>
                        </div>
                        <p className="mt-1 line-clamp-3 text-slate-600">{String(entry.draft_executive_summary ?? "")}</p>
                      </li>
                    );
                  })}
                </ol>
                <p className="mt-3 text-xs text-slate-600">Transaction {shortRecordId(inv.record_id, 10, 8)}</p>
              </section>
            )}
          </div>
        </>
      )}

      <CopilotPanel />
    </div>
  );
}
