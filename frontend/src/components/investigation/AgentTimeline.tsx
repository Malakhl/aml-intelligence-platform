import React from "react";
import { Check, Clock, Loader2 } from "lucide-react";
import type {
  AgentName,
  InvestigationTraceItem,
  PatternAnalysisResult,
  SseInvestigationEvent,
} from "../../types/aml";
import { formatDuration } from "../common/Ui";

type StepName = AgentName | "pattern_detector";

/** The four roles of the project, plus Compliance. The text says what code does and what the agent does. */
const STEPS: Array<{ name: StepName; title: string; text: string }> = [
  {
    name: "triage_agent",
    title: "Graph Builder Agent",
    text: "Code builds the network with Neo4j and NetworkX. The agent summarises it.",
  },
  {
    name: "pattern_detector",
    title: "Pattern Detector Agent",
    text: "Fixed rules find patterns such as layering or fan-in. In ReAct mode, the agent chooses the tools.",
  },
  {
    name: "explainability_agent",
    title: "Risk Evaluator Agent",
    text: "The XGBoost model gives the score. The agent explains it with SHAP values.",
  },
  {
    name: "compliance_agent",
    title: "Compliance Agent (additional)",
    text: "Compares the case with the configured AML rules.",
  },
  {
    name: "supervisor_narrator_agent",
    title: "SAR Generator Agent",
    text: "Writes the report. A program then checks each claim against the evidence.",
  },
];

function providerLabel(provider: unknown, model: unknown): string | undefined {
  if (typeof provider !== "string" || !provider) return undefined;
  return typeof model === "string" && model && model !== provider ? `${provider} / ${model}` : provider;
}

export function AgentTimeline({
  traces,
  liveEvents = [],
  isStreaming = false,
  executionMode,
  patternAnalysis,
}: {
  traces: InvestigationTraceItem[];
  liveEvents?: SseInvestigationEvent[];
  isStreaming?: boolean;
  executionMode?: string;
  patternAnalysis?: PatternAnalysisResult | null;
}): React.ReactElement {
  const done = new Map<string, { latencyMs: number; note: string }>();
  const providers = new Map<string, string>();

  for (const t of traces) {
    const provider = providerLabel(t.token_usage?.actual_provider, t.token_usage?.model);
    if (provider) providers.set(t.agent_name, provider);
    done.set(t.agent_name, { latencyMs: t.latency_ms, note: `iter ${t.iteration}` });
  }
  const started = new Set<string>();
  for (const ev of liveEvents) {
    if (ev.event === "agent_started") {
      started.add(ev.data.agent_name);
    } else if (ev.event === "agent_completed") {
      done.set(ev.data.agent_name, { latencyMs: ev.data.latency_ms, note: `iter ${ev.data.iteration}` });
    }
  }
  if (patternAnalysis) {
    const turns = patternAnalysis.iterations;
    done.set("pattern_detector", {
      latencyMs: patternAnalysis.latency_ms,
      note: `${turns} ${turns === 1 ? "turn" : "turns"}`,
    });
    const provider = providerLabel(patternAnalysis.provider, patternAnalysis.model);
    if (provider) providers.set("pattern_detector", provider);
  }

  return (
    <div className="panel-card" data-testid="agent-timeline">
      <div className="panel-header flex-wrap">
        <h3 className="font-semibold text-slate-900">Agent Steps</h3>
        {executionMode && (
          <span className="rounded-md bg-slate-100 px-2.5 py-1 text-xs text-slate-700">
            report source: {executionMode}
          </span>
        )}
      </div>

      <ol className="p-5">
        {STEPS.map((step, index) => {
          const result = done.get(step.name);
          const running = isStreaming && started.has(step.name) && !result;
          // Runs without a ReAct trace still used the rule-based detector.
          const rulesOnly = step.name === "pattern_detector" && !result && traces.length > 0;
          const complete = Boolean(result) || rulesOnly;
          return (
            <li key={step.name} className="relative flex gap-4 pb-6 last:pb-0">
              {index < STEPS.length - 1 && (
                <span
                  aria-hidden
                  className={`absolute left-4 top-8 h-[calc(100%-2rem)] w-0.5 ${complete ? "bg-emerald-300" : "bg-slate-200"}`}
                />
              )}
              <span
                className={`flex h-8 w-8 shrink-0 items-center justify-center rounded-full ${
                  complete
                    ? "bg-emerald-600 text-white"
                    : running
                      ? "bg-brand-100 text-brand-600"
                      : "bg-slate-100 text-slate-500"
                }`}
              >
                {complete ? (
                  <Check className="h-4 w-4" aria-hidden />
                ) : running ? (
                  <Loader2 className="h-4 w-4 animate-spin" aria-hidden />
                ) : (
                  <Clock className="h-4 w-4" aria-hidden />
                )}
              </span>
              <div className="min-w-0 text-sm">
                <div className="font-semibold text-slate-900">{step.title}</div>
                <div className="text-emerald-800">
                  {result ? (
                    <>
                      Completed • {formatDuration(result.latencyMs)} ({result.note})
                    </>
                  ) : rulesOnly ? (
                    "Completed by the fixed rules"
                  ) : (
                    <span className="text-slate-600">{running ? "Running..." : "Not started"}</span>
                  )}
                </div>
                <p className="mt-0.5 text-slate-600">{step.text}</p>
                {result && (
                  <p className="mt-0.5 break-words text-xs text-slate-600">
                    provider: {providers.get(step.name) ?? "not recorded"}
                  </p>
                )}
              </div>
            </li>
          );
        })}
      </ol>
    </div>
  );
}
