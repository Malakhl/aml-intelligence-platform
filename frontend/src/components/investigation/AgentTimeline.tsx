import React from "react";
import { CheckCircle2, Clock, Cpu, Loader2 } from "lucide-react";
import type { AgentName, InvestigationTraceItem, SseInvestigationEvent } from "../../types/aml";

const AGENT_ORDER: Array<{ name: AgentName; title: string; subtitle: string }> = [
  { name: "triage_agent", title: "1. Triage & Pattern Agent", subtitle: "Subgraph topology & deterministic patterns" },
  { name: "explainability_agent", title: "2. Explainability Agent", subtitle: "TreeSHAP attribution & anonymized caveats" },
  { name: "compliance_agent", title: "3. Compliance Policy Agent", subtitle: "config/typologies.yaml rules & disposition" },
  { name: "supervisor_narrator_agent", title: "4. Supervisor Narrator", subtitle: "Sentence-bound report + verifier audit" },
];

export function AgentTimeline({
  traces,
  liveEvents = [],
  isStreaming = false,
  executionMode,
}: {
  traces: InvestigationTraceItem[];
  liveEvents?: SseInvestigationEvent[];
  isStreaming?: boolean;
  executionMode?: string;
}): React.ReactElement {
  const completedByAgent = new Map<string, { latencyMs: number; iteration: number }>();
  const providerByAgent = new Map<string, string>();

  for (const t of traces) {
    const provider = t.token_usage?.actual_provider;
    const model = t.token_usage?.model;
    if (typeof provider === "string" && provider) {
      providerByAgent.set(
        t.agent_name,
        typeof model === "string" && model && model !== provider ? `${provider} / ${model}` : provider,
      );
    }
    completedByAgent.set(t.agent_name, { latencyMs: t.latency_ms, iteration: t.iteration });
  }
  const startedAgents = new Set<string>();
  for (const ev of liveEvents) {
    if (ev.event === "agent_started") {
      startedAgents.add(ev.data.agent_name);
    } else if (ev.event === "agent_completed") {
      completedByAgent.set(ev.data.agent_name, {
        latencyMs: ev.data.latency_ms,
        iteration: ev.data.iteration,
      });
    }
  }

  return (
    <div className="panel-card" data-testid="agent-timeline">
      <div className="panel-header">
        <div className="flex items-center gap-2">
          <Cpu className="h-4 w-4 text-sky-400" />
          <h3 className="text-sm font-semibold text-white">4-Agent LangGraph Execution Timeline</h3>
        </div>
        {executionMode && (
          <span className="rounded border border-slate-700 bg-navy-950 px-2 py-0.5 font-mono text-[11px] text-slate-300">
            report source: {executionMode}
          </span>
        )}
      </div>

      <div className="p-4 grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-3">
        {AGENT_ORDER.map((agent) => {
          const done = completedByAgent.get(agent.name);
          const running = isStreaming && startedAgents.has(agent.name) && !done;
          return (
            <div
              key={agent.name}
              className={`rounded-lg border p-3 text-xs transition-colors ${
                done
                  ? "border-emerald-500/40 bg-emerald-950/20"
                  : running
                    ? "border-sky-500/50 bg-sky-950/30"
                    : "border-slate-800 bg-navy-950/60"
              }`}
            >
              <div className="flex items-center justify-between gap-2 mb-1">
                <span className="font-semibold text-slate-100">{agent.title}</span>
                {done ? (
                  <CheckCircle2 className="h-4 w-4 shrink-0 text-emerald-400" />
                ) : running ? (
                  <Loader2 className="h-4 w-4 shrink-0 animate-spin text-sky-400" />
                ) : (
                  <Clock className="h-4 w-4 shrink-0 text-slate-500" />
                )}
              </div>
              <p className="text-[11px] text-slate-400">{agent.subtitle}</p>
              <div className="mt-2 font-mono text-[11px] text-slate-300">
                {done
                  ? `${done.latencyMs.toFixed(1)} ms (iter ${done.iteration})`
                  : running
                    ? "Loading recorded step..."
                    : "Pending"}
              </div>
              {done && (
                <div className="mt-1 break-words font-mono text-[11px] text-slate-400">
                  provider: {providerByAgent.get(agent.name) ?? "not recorded"}
                </div>
              )}
            </div>
          );
        })}
      </div>
    </div>
  );
}
