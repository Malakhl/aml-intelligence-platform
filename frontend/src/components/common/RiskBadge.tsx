import React from "react";
import type { DispositionStatus, GraphOntology, RiskTier } from "../../types/aml";

const RISK_STYLES: Record<RiskTier, string> = {
  CRITICAL: "bg-rose-100 text-rose-800",
  HIGH: "bg-orange-100 text-orange-800",
  MEDIUM: "bg-teal-100 text-teal-800",
  LOW: "bg-blue-100 text-blue-800",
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
      className={`inline-flex items-center gap-1.5 whitespace-nowrap rounded-md px-2.5 py-1 text-xs font-semibold ${RISK_STYLES[tier]}`}
    >
      <span>{tier}</span>
      {score !== undefined && <span className="opacity-85">({score.toFixed(1)})</span>}
    </span>
  );
}

const DISP_NAMES: Record<string, string> = {
  PENDING: "Waiting",
  CONFIRMED_SUSPICIOUS: "Suspicious",
  FALSE_POSITIVE: "False alarm",
  ESCALATED: "Escalated",
};

const DISP_STYLES: Record<string, string> = {
  PENDING: "border-slate-300 bg-slate-100 text-slate-700",
  CONFIRMED_SUSPICIOUS: "border-rose-200 bg-rose-50 text-rose-700",
  FALSE_POSITIVE: "border-emerald-200 bg-emerald-50 text-emerald-700",
  ESCALATED: "border-amber-200 bg-amber-50 text-amber-700",
};

export function DispositionBadge({
  disposition,
}: {
  disposition?: DispositionStatus | string | null;
}): React.ReactElement {
  const val = disposition || "PENDING";
  const cls = DISP_STYLES[val] ?? DISP_STYLES.PENDING;
  return (
    <span className={`inline-flex items-center rounded-md border px-2 py-0.5 text-xs font-medium ${cls}`}>
      <span title={val}>{DISP_NAMES[val] ?? val}</span>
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
      className={`inline-flex items-center gap-1.5 rounded-full border px-2.5 py-0.5 text-xs font-medium ${
        isPaysim
          ? "border-cyan-200 bg-cyan-50 text-cyan-700"
          : "border-indigo-200 bg-indigo-50 text-indigo-700"
      }`}
    >
      <span className={`h-1.5 w-1.5 rounded-full ${isPaysim ? "bg-cyan-400" : "bg-indigo-400"}`} />
      <span title={ontology}>
        {isPaysim ? "PaySim: transfers between accounts" : "Elliptic: links between transactions"}
        <span className="sr-only"> ({ontology})</span>
      </span>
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
