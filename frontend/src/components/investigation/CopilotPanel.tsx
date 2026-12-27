import React, { useEffect, useState } from "react";
import { useMutation, useQuery } from "@tanstack/react-query";
import { CheckCircle2, Loader2, Play, Sparkles, XCircle } from "lucide-react";
import { fetchAlerts, runPlannedCopilotQuery } from "../../api/client";
import { useAmlContext } from "../../context/AmlContext";
import type { DatasetId, PlanQueryResponse } from "../../types/aml";
import { ErrorAlert } from "../common/ErrorAlert";
import { shortRecordId } from "../common/RiskBadge";

const SAMPLE_QUESTIONS: string[] = [
  "Why was this transaction flagged, and which features mattered most?",
  "Show the network around this transaction and the patterns found in it.",
  "Which AML rules apply here? Run a full investigation.",
];

/** Question box. The backend allows a fixed list of tools and limits the number of steps. */
export function CopilotPanel(): React.ReactElement {
  const { datasetId } = useAmlContext();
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

  return (
    <section className="panel-card p-5 space-y-4 text-sm" data-testid="analyst-copilot-panel">
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-slate-200 pb-3">
        <div className="flex items-center gap-2.5">
          <Sparkles className="h-4 w-4 text-blue-600" />
          <div>
            <h2 className="text-sm font-semibold text-slate-900">
              Ask About a Transaction
            </h2>
            <p className="text-xs text-slate-500">
              The assistant plans which tools to use, runs them, then answers from their results.
            </p>
          </div>
        </div>
        {copilotResult && (
          <div className="flex flex-wrap items-center gap-2 text-xs font-mono">
            <span className="rounded border border-blue-200 bg-blue-50 px-2 py-0.5 text-blue-700">
              planner: {copilotResult.plan.planning_mode}
            </span>
            <span className="rounded border border-emerald-200 bg-emerald-50 px-2 py-0.5 text-emerald-700">
              turns: {copilotResult.turns_executed} / {copilotResult.max_turns}
            </span>
            <span className="rounded border border-slate-300 bg-white px-2 py-0.5 text-slate-700">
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
          <label htmlFor="copilot-dataset" className="block text-xs font-medium text-slate-500">
            Dataset
          </label>
          <select
            id="copilot-dataset"
            value={copilotDataset}
            onChange={(e) => {
              setCopilotDataset(e.target.value as DatasetId);
              setCopilotRecordId("");
            }}
            className="w-full rounded-lg border border-slate-300 bg-white px-2.5 py-2 text-slate-900"
          >
            <option value="paysim">PaySim</option>
            <option value="elliptic">Elliptic</option>
          </select>
        </div>

        <div className="lg:col-span-4 space-y-1">
          <label htmlFor="copilot-record-id" className="block text-xs font-medium text-slate-500">
            Target Record ID
          </label>
          <div className="flex gap-1.5">
            <input
              id="copilot-record-id"
              type="text"
              value={copilotRecordId}
              onChange={(e) => setCopilotRecordId(e.target.value)}
              placeholder="Enter PaySim record_id or Elliptic txId..."
              className="min-w-0 flex-1 rounded-lg border border-slate-300 bg-white px-2.5 py-2 font-mono text-xs text-slate-900"
              required
            />
            {sampleAlertsQuery.data?.items && sampleAlertsQuery.data.items.length > 0 && (
              <select
                aria-label="Pick top alert record"
                value=""
                onChange={(e) => {
                  if (e.target.value) setCopilotRecordId(e.target.value);
                }}
                className="w-28 rounded-lg border border-slate-300 bg-white px-2 py-2 text-xs text-slate-700"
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
          <label htmlFor="copilot-question" className="block text-xs font-medium text-slate-500">
            Your question
          </label>
          <input
            id="copilot-question"
            type="text"
            value={copilotQuestion}
            onChange={(e) => setCopilotQuestion(e.target.value)}
            placeholder="Ask about risk drivers, subgraph centrality, patterns, or run SAR..."
            className="w-full rounded-lg border border-slate-300 bg-white px-3 py-2 text-slate-900"
            required
          />
        </div>

        <div className="lg:col-span-2 flex items-end gap-2">
          <div className="w-20 space-y-1">
            <label htmlFor="copilot-max-turns" className="block text-xs font-medium text-slate-500">
              Max steps
            </label>
            <input
              id="copilot-max-turns"
              type="number"
              min={1}
              max={10}
              value={copilotMaxTurns}
              onChange={(e) => setCopilotMaxTurns(Math.max(1, Math.min(10, Number(e.target.value) || 5)))}
              className="w-full rounded-lg border border-slate-300 bg-white px-2 py-2 font-mono text-slate-900"
            />
          </div>
          <button
            type="submit"
            disabled={copilotMutation.isPending || !copilotRecordId.trim()}
            className="flex-1 inline-flex items-center justify-center gap-1.5 rounded-lg bg-brand-700 px-3 py-2 font-semibold text-white hover:bg-brand-800 disabled:opacity-50"
          >
            {copilotMutation.isPending ? (
              <Loader2 className="h-3.5 w-3.5 animate-spin" />
            ) : (
              <Play className="h-3.5 w-3.5" />
            )}
            <span className="whitespace-nowrap">Run Plan</span>
          </button>
        </div>
      </form>

      <div className="flex flex-wrap gap-2">
        {SAMPLE_QUESTIONS.map((q) => (
          <button
            key={q}
            type="button"
            onClick={() => setCopilotQuestion(q)}
            className="rounded-md border border-slate-200 bg-slate-50 px-2.5 py-1 text-left text-xs text-slate-700 hover:border-blue-200 hover:text-blue-700"
          >
            {q}
          </button>
        ))}
      </div>

      {copilotMutation.error && (
        <ErrorAlert error={copilotMutation.error} titleFallback="The question could not be answered" />
      )}

      {copilotResult && (
        <div className="grid grid-cols-1 lg:grid-cols-12 gap-4 pt-2 border-t border-slate-200" data-testid="copilot-results">
          {/* Validated Pydantic v2 Plan & Bounded Step Trace */}
          <div className="lg:col-span-6 space-y-2">
            <div className="text-xs font-semibold text-slate-800">
              1. Steps taken
            </div>
            <div className="space-y-2 max-h-72 overflow-y-auto pr-1">
              {copilotResult.step_traces.map((st) => (
                <div key={`${st.step}-${st.tool}`} className="rounded-lg border border-slate-200 bg-slate-50 p-3 text-xs space-y-1">
                  <div className="flex items-center justify-between gap-2 font-mono">
                    <span className="font-semibold text-blue-700">
                      Step {st.step}: {st.tool}
                    </span>
                    <span
                      className={`inline-flex items-center gap-1 rounded px-1.5 py-0.5 text-xs ${
                        st.status === "success"
                          ? "bg-emerald-50 text-emerald-700"
                          : st.status === "failed"
                            ? "bg-rose-50 text-rose-700"
                            : "bg-slate-100 text-slate-700"
                      }`}
                    >
                      {st.status === "success" && <CheckCircle2 className="h-3 w-3" />}
                      {st.status === "failed" && <XCircle className="h-3 w-3" />}
                      {st.status} · {st.duration_ms.toFixed(1)} ms
                    </span>
                  </div>
                  <p className="text-xs text-slate-700">{st.description}</p>
                  <div className="font-mono text-xs text-slate-500 break-all">
                    args={JSON.stringify(st.args)}
                    {st.injected_context_tools.length > 0 && ` | prior_context=${JSON.stringify(st.injected_context_tools)}`}
                  </div>
                  {st.error && <div className="text-xs text-rose-700 font-mono">error: {st.error}</div>}
                </div>
              ))}
            </div>
          </div>

          {/* Grounded Answer Synthesis */}
          <div className="lg:col-span-6 space-y-2">
            <div className="text-xs font-semibold text-slate-800">
              2. Answer
            </div>
            <pre className="whitespace-pre-wrap rounded-lg border border-slate-200 bg-slate-50 p-3 font-sans text-sm leading-relaxed text-slate-800 max-h-72 overflow-y-auto">
              {copilotResult.grounded_answer}
            </pre>
          </div>
        </div>
      )}
    </section>
  );
}
