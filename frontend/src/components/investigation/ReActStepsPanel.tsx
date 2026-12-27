import React from "react";
import { CheckCircle2, CircleAlert, Wrench } from "lucide-react";
import type { PatternAnalysisResult } from "../../types/aml";
import { formatDuration } from "../common/Ui";

interface ToolCall {
  tool_name?: string;
  arguments?: Record<string, unknown>;
  status?: string;
  observation_summary?: string;
}

const TOOL_TEXT: Record<string, string> = {
  get_case_subgraph: "Read the network around the transaction",
  detect_aml_patterns: "Look for known patterns in this network",
  get_typology_rules: "Read the AML rules that may apply",
};

/** Steps the Pattern Detector really took: tool chosen, then what the tool returned. */
export function ReActStepsPanel({
  analysis,
  fallbackReason,
}: {
  analysis?: PatternAnalysisResult | null;
  fallbackReason?: string | null;
}): React.ReactElement {
  if (!analysis) {
    return (
      <section className="panel-card p-5 text-sm" data-testid="react-steps-panel">
        <h3 className="font-semibold text-slate-900">Pattern Detector: ReAct Steps</h3>
        <p className="mt-1 text-slate-600">
          {fallbackReason
            ? `The agent could not finish, so the fixed rules were used. Reason: ${fallbackReason}`
            : "This investigation used the fixed rules only, so there are no ReAct steps to show."}
        </p>
      </section>
    );
  }

  const reason = fallbackReason ?? analysis.fallback_reason;
  return (
    <section className="panel-card" data-testid="react-steps-panel">
      <div className="panel-header flex-wrap">
        <div>
          <h3 className="font-semibold text-slate-900">Pattern Detector: ReAct Steps</h3>
          <p className="text-xs text-slate-600">
            {analysis.provider} / {analysis.model} • {analysis.iterations} turns • {formatDuration(analysis.latency_ms)}
          </p>
        </div>
        <span
          className={`rounded-md px-2.5 py-1 text-xs font-medium ${
            analysis.deterministic_fallback_used ? "bg-amber-100 text-amber-800" : "bg-emerald-100 text-emerald-800"
          }`}
        >
          {analysis.deterministic_fallback_used ? "Fixed rules used instead" : "Completed by the agent"}
        </span>
      </div>
      <div className="space-y-4 p-5 text-sm">
        {reason && <p className="rounded-lg bg-amber-50 p-3 text-amber-800">Reason: {reason}</p>}
        <ol className="space-y-3">
          {analysis.execution_trace.map((step, index) => {
            const calls = Array.isArray(step.tool_calls) ? (step.tool_calls as ToolCall[]) : [];
            return (
              <li key={index} className="rounded-lg border border-slate-200 p-3">
                <div className="font-medium text-slate-900">Turn {String(step.iteration ?? index + 1)}</div>
                {calls.length === 0 ? (
                  <p className="mt-1 text-slate-600">The agent had enough information and gave its answer.</p>
                ) : (
                  calls.map((call, callIndex) => {
                    const ok = call.status === "ok";
                    return (
                      <div key={callIndex} className="mt-2 space-y-1">
                        <p className="flex items-start gap-2 text-slate-800">
                          <Wrench className="mt-0.5 h-4 w-4 shrink-0 text-brand-600" aria-hidden />
                          <span>
                            {TOOL_TEXT[call.tool_name ?? ""] ?? "Use a tool"}{" "}
                            <code className="text-xs text-slate-600">{call.tool_name}</code>
                          </span>
                        </p>
                        <p className="flex items-start gap-2 text-slate-700">
                          {ok ? (
                            <CheckCircle2 className="mt-0.5 h-4 w-4 shrink-0 text-emerald-600" aria-hidden />
                          ) : (
                            <CircleAlert className="mt-0.5 h-4 w-4 shrink-0 text-amber-600" aria-hidden />
                          )}
                          <span>Result: {call.observation_summary ?? call.status ?? "not recorded"}</span>
                        </p>
                      </div>
                    );
                  })
                )}
              </li>
            );
          })}
        </ol>
        {analysis.analyst_interpretation && (
          <div>
            <h4 className="font-medium text-slate-900">What the agent wrote</h4>
            <p className="mt-1 leading-relaxed text-slate-700">{analysis.analyst_interpretation}</p>
          </div>
        )}
        <p className="border-t border-slate-100 pt-3 text-xs text-slate-600">
          The patterns come from the fixed rules. The agent cannot add, remove or change a pattern or the risk score.
        </p>
      </div>
    </section>
  );
}
