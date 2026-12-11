import React, { useState } from "react";
import { NavLink } from "react-router-dom";
import { useQuery } from "@tanstack/react-query";
import {
  Activity,
  AlertOctagon,
  BarChart3,
  Bot,
  Eye,
  EyeOff,
  FileText,
  KeyRound,
  LayoutDashboard,
  Network,
  Radar,
  ShieldAlert,
} from "lucide-react";
import { fetchHealth } from "../../api/client";
import { useAmlContext } from "../../context/AmlContext";
import type { DatasetId } from "../../types/aml";
import { OntologyPill } from "../common/RiskBadge";

const NAV_ITEMS = [
  { to: "/", label: "Overview", icon: LayoutDashboard, end: true },
  { to: "/alerts", label: "Alert Triage", icon: ShieldAlert },
  { to: "/explorer", label: "Case Workbench", icon: Network },
  { to: "/patterns", label: "Pattern Detection", icon: Radar },
  { to: "/models", label: "Model Observatory", icon: BarChart3 },
  { to: "/investigations", label: "Agent Monitoring", icon: Bot },
  { to: "/reports", label: "SAR Reports", icon: FileText },
];

export function AppShell({ children }: { children: React.ReactNode }): React.ReactElement {
  const {
    datasetId,
    setDatasetId,
    graphOntology,
    researchOverlayEnabled,
    setResearchOverlayEnabled,
    apiKey,
    setApiKey,
  } = useAmlContext();

  const [showKeyInput, setShowKeyInput] = useState(false);

  const healthQuery = useQuery({
    queryKey: ["health"],
    queryFn: ({ signal }) => fetchHealth(signal),
    retry: 1,
    staleTime: 30_000,
  });

  const isHealthy = healthQuery.data?.status === "ok";

  return (
    <div className="min-h-screen bg-navy-950 text-slate-100 flex flex-col lg:flex-row">
      {/* Persistent Left Sidebar Navigation */}
      <aside className="w-full lg:w-64 shrink-0 border-b lg:border-b-0 lg:border-r border-slate-800/80 bg-navy-900 flex flex-col">
        <div className="px-5 py-4 border-b border-slate-800/80 flex items-center gap-3">
          <div className="flex h-9 w-9 items-center justify-center rounded-lg bg-sky-500/15 border border-sky-400/30 text-sky-400">
            <Activity className="h-5 w-5" />
          </div>
          <div>
            <div className="text-sm font-semibold tracking-tight text-white">AML Intelligence</div>
            <div className="text-[11px] font-mono text-slate-400">Dual-Ontology Graph XAI</div>
          </div>
        </div>

        <nav aria-label="Primary navigation" className="p-3 space-y-1 flex-1">
          {NAV_ITEMS.map(({ to, label, icon: Icon, end }) => (
            <NavLink
              key={to}
              to={to}
              end={end}
              className={({ isActive }) =>
                `flex items-center gap-2.5 rounded-lg px-3 py-2 text-sm font-medium transition-colors ${
                  isActive
                    ? "bg-sky-500/15 text-sky-300 border border-sky-500/30"
                    : "text-slate-400 hover:bg-navy-800/80 hover:text-slate-200 border border-transparent"
                }`
              }
            >
              <Icon className="h-4 w-4 shrink-0" />
              <span>{label}</span>
            </NavLink>
          ))}
        </nav>

        <div className="p-4 border-t border-slate-800/80 text-xs text-slate-400 space-y-2">
          <div className="flex items-center justify-between">
            <span>Operational Mode</span>
            <span className="font-mono text-emerald-400">
              {researchOverlayEnabled ? "AUDIT OVERLAY" : "BLIND INFERENCE"}
            </span>
          </div>
          <div className="flex items-center justify-between">
            <span>Backend API</span>
            <span className="inline-flex items-center gap-1.5 font-mono">
              <span
                className={`h-2 w-2 rounded-full ${
                  healthQuery.isLoading
                    ? "bg-amber-400 animate-pulse"
                    : isHealthy
                      ? "bg-emerald-400"
                      : "bg-rose-500"
                }`}
              />
              {healthQuery.isLoading ? "Checking" : isHealthy ? "Online" : "Offline"}
            </span>
          </div>
          {healthQuery.data && (
            <div className="flex items-center justify-between text-[11px] text-slate-500">
              <span>Agent LLM</span>
              <span className="font-mono text-slate-300">{healthQuery.data.llm_provider}</span>
            </div>
          )}
        </div>
      </aside>

      {/* Main Content Area */}
      <div className="flex-1 flex flex-col min-w-0">
        {/* Top Controls Header */}
        <header className="sticky top-0 z-20 border-b border-slate-800/80 bg-navy-900/95 backdrop-blur px-4 lg:px-6 py-3">
          <div className="flex flex-wrap items-center justify-between gap-3">
            {/* Dataset Context Switcher + Ontology Indicator Pill */}
            <div className="flex flex-wrap items-center gap-3">
              <div
                role="group"
                aria-label="Dataset context switcher"
                className="inline-flex rounded-lg border border-slate-700/80 bg-navy-950 p-0.5"
              >
                {(
                  [
                    { id: "paysim", label: "PaySim — Account Network" },
                    { id: "elliptic", label: "Elliptic — Bitcoin Tx Graph" },
                  ] as Array<{ id: DatasetId; label: string }>
                ).map((item) => {
                  const active = datasetId === item.id;
                  return (
                    <button
                      key={item.id}
                      type="button"
                      onClick={() => setDatasetId(item.id)}
                      className={`rounded-md px-3 py-1.5 text-xs font-medium transition-colors ${
                        active
                          ? "bg-sky-500/20 text-sky-200 border border-sky-500/40 shadow-sm"
                          : "text-slate-400 hover:text-slate-200 border border-transparent"
                      }`}
                    >
                      {item.label}
                    </button>
                  );
                })}
              </div>

              <OntologyPill ontology={graphOntology} />
            </div>

            {/* Right Controls: Optional API Key + Research Audit Overlay Toggle */}
            <div className="flex flex-wrap items-center gap-2">
              <button
                type="button"
                onClick={() => setShowKeyInput((prev) => !prev)}
                className={`inline-flex items-center gap-1.5 rounded-lg border px-2.5 py-1.5 text-xs font-medium transition-colors ${
                  apiKey
                    ? "border-emerald-500/40 bg-emerald-950/40 text-emerald-300"
                    : "border-slate-700 bg-navy-950 text-slate-400 hover:text-slate-200"
                }`}
                title="Configure optional X-API-Key header"
              >
                <KeyRound className="h-3.5 w-3.5" />
                <span>{apiKey ? "API Key Set" : "API Key"}</span>
              </button>

              <button
                type="button"
                role="switch"
                aria-checked={researchOverlayEnabled}
                onClick={() => setResearchOverlayEnabled(!researchOverlayEnabled)}
                data-testid="research-overlay-toggle"
                className={`inline-flex items-center gap-1.5 rounded-lg border px-3 py-1.5 text-xs font-medium transition-colors ${
                  researchOverlayEnabled
                    ? "border-amber-500/50 bg-amber-950/60 text-amber-200"
                    : "border-slate-700 bg-navy-950 text-slate-300 hover:border-slate-600"
                }`}
              >
                {researchOverlayEnabled ? (
                  <Eye className="h-3.5 w-3.5 text-amber-400" />
                ) : (
                  <EyeOff className="h-3.5 w-3.5 text-slate-400" />
                )}
                <span>Research Audit Overlay: {researchOverlayEnabled ? "ON" : "OFF"}</span>
              </button>
            </div>
          </div>

          {showKeyInput && (
            <div className="mt-2 flex items-center gap-2 border-t border-slate-800/80 pt-2">
              <label htmlFor="api-key-input" className="text-xs text-slate-400">
                Optional X-API-Key:
              </label>
              <input
                id="api-key-input"
                type="password"
                value={apiKey}
                onChange={(e) => setApiKey(e.target.value)}
                placeholder="Matches server API_AUTH_KEY if enabled"
                className="w-64 rounded-md border border-slate-700 bg-navy-950 px-2.5 py-1 text-xs text-slate-100 placeholder:text-slate-500 focus:border-sky-500 focus:outline-none"
              />
              {apiKey && (
                <button
                  type="button"
                  onClick={() => setApiKey("")}
                  className="text-xs text-slate-400 hover:text-slate-200"
                >
                  Clear
                </button>
              )}
            </div>
          )}
        </header>

        {/* Unmistakable Persistent Proxy Ground-Truth Disclaimer Banner */}
        <div
          data-testid="research-disclaimer-banner"
          className="border-b border-amber-500/30 bg-amber-950/30 px-4 lg:px-6 py-2 text-xs text-amber-200 flex items-start sm:items-center gap-2"
        >
          <AlertOctagon className="h-4 w-4 shrink-0 text-amber-400 mt-0.5 sm:mt-0" />
          <span>
            <strong>Research Proxy Caveat:</strong> PaySim{" "}
            <code className="font-mono text-amber-100">isFraud</code> and Elliptic{" "}
            <code className="font-mono text-amber-100">illicit</code> are behavioral / forensic{" "}
            <strong>proxy labels</strong> — NOT confirmed AML proof. Risk scores, deterministic graph
            patterns, and AI summaries prioritize analyst triage only.
          </span>
        </div>

        {/* Route Content */}
        <main className="flex-1 p-4 lg:p-6 max-w-[1600px] w-full mx-auto">{children}</main>
      </div>
    </div>
  );
}
