import React from "react";
import type { DispositionStatus, GraphOntology, RiskTier } from "../../types/aml";

const RISK_STYLES: Record<RiskTier, string> = {
  CRITICAL: "border-rose-500/40 bg-rose-950/70 text-rose-300",
  HIGH: "border-amber-500/40 bg-amber-950/70 text-amber-300",
  MEDIUM: "border-sky-500/40 bg-sky-950/70 text-sky-300",
  LOW: "border-emerald-500/40 bg-emerald-950/70 text-emerald-300",
};

export function RiskBadge({
  tier,
  score,
}: {
  tier: RiskTier;
  score?: number;
}): React.ReactElement {
  return (
    <span
      className={`inline-flex items-center gap-1.5 rounded-md border px-2 py-0.5 font-mono text-xs font-semibold tracking-wide ${RISK_STYLES[tier]}`}
    >
      <span>{tier}</span>
      {score !== undefined && <span className="opacity-85">({score.toFixed(1)})</span>}
    </span>
  );
}

const DISP_STYLES: Record<string, string> = {
  PENDING: "border-slate-600/50 bg-slate-800/70 text-slate-300",
  CONFIRMED_SUSPICIOUS: "border-rose-500/40 bg-rose-950/60 text-rose-300",
  FALSE_POSITIVE: "border-emerald-500/40 bg-emerald-950/60 text-emerald-300",
  ESCALATED: "border-amber-500/40 bg-amber-950/60 text-amber-200",
};

export function DispositionBadge({
  disposition,
}: {
  disposition?: DispositionStatus | string | null;
}): React.ReactElement {
  const val = disposition || "PENDING";
  const cls = DISP_STYLES[val] ?? DISP_STYLES.PENDING;
  return (
    <span className={`inline-flex items-center rounded-md border px-2 py-0.5 font-mono text-xs font-medium ${cls}`}>
      {val}
    </span>
  );
}

export function OntologyPill({
  ontology,
}: {
  ontology: GraphOntology;
}): React.ReactElement {
  const isPaysim = ontology === "account_transfer_network";
  return (
    <span
      data-testid="ontology-indicator-pill"
      className={`inline-flex items-center gap-1.5 rounded-full border px-2.5 py-0.5 font-mono text-xs font-medium ${
        isPaysim
          ? "border-cyan-500/40 bg-cyan-950/60 text-cyan-300"
          : "border-indigo-500/40 bg-indigo-950/60 text-indigo-300"
      }`}
    >
      <span className={`h-1.5 w-1.5 rounded-full ${isPaysim ? "bg-cyan-400" : "bg-indigo-400"}`} />
      <span>{ontology}</span>
    </span>
  );
}

export function formatMoney(amount: number): string {
  return new Intl.NumberFormat("en-US", {
    style: "currency",
    currency: "USD",
    maximumFractionDigits: 2,
  }).format(amount);
}

export function formatPercent(value: number | null | undefined, digits = 1): string {
  if (value === null || value === undefined || Number.isNaN(value)) {
    return "N/A";
  }
  return `${(value * 100).toFixed(digits)}%`;
}

export function shortRecordId(id: string, head = 16, tail = 10): string {
  if (id.length <= head + tail + 3) return id;
  return `${id.slice(0, head)}...${id.slice(-tail)}`;
}
