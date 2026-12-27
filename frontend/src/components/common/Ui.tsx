import React from "react";
import type { LucideIcon } from "lucide-react";

export const CHART_TOOLTIP = {
  backgroundColor: "#ffffff",
  borderColor: "#e2e8f0",
  borderRadius: "0.5rem",
  fontSize: "12px",
  color: "#0f172a",
};

export function PageHeader({
  title,
  description,
  children,
}: {
  title: string;
  description?: React.ReactNode;
  children?: React.ReactNode;
}): React.ReactElement {
  return (
    <div className="flex flex-wrap items-center justify-between gap-4">
      <div>
        <h1 className="text-2xl font-bold tracking-tight text-slate-900">{title}</h1>
        {description && <p className="mt-0.5 text-sm text-slate-600">{description}</p>}
      </div>
      {children && <div className="flex flex-wrap items-center gap-2">{children}</div>}
    </div>
  );
}

const TONES = {
  blue: "bg-brand-100 text-brand-600",
  red: "bg-rose-100 text-rose-600",
  teal: "bg-teal-100 text-teal-700",
  violet: "bg-violet-100 text-violet-700",
  amber: "bg-amber-100 text-amber-700",
};

export function StatCard({
  icon: Icon,
  tone,
  value,
  label,
}: {
  icon: LucideIcon;
  tone: keyof typeof TONES;
  value: string;
  label: string;
}): React.ReactElement {
  return (
    <div className="panel-card flex items-center gap-4 p-4">
      <span className={`flex h-12 w-12 shrink-0 items-center justify-center rounded-full ${TONES[tone]}`}>
        <Icon className="h-6 w-6" aria-hidden />
      </span>
      <div className="min-w-0">
        <div className="text-2xl font-bold tabular-nums text-slate-900">{value}</div>
        <div className="text-sm text-slate-600">{label}</div>
      </div>
    </div>
  );
}

export function StatusPill({ status }: { status: string }): React.ReactElement {
  const s = status.toUpperCase();
  const [label, tone] =
    s === "COMPLETED"
      ? ["Completed", "bg-emerald-100 text-emerald-800"]
      : s === "COMPLETED_WITH_WARNINGS"
        ? ["Completed with warnings", "bg-amber-100 text-amber-800"]
        : s === "FAILED"
          ? ["Failed", "bg-rose-100 text-rose-800"]
          : [status, "bg-slate-100 text-slate-700"];
  return (
    <span className={`inline-flex whitespace-nowrap rounded-md px-2.5 py-1 text-xs font-medium ${tone}`}>
      {label}
    </span>
  );
}

const ACTIONS: Record<string, [string, string]> = {
  ESCALATE_STR_REVIEW: ["Escalate for review", "bg-rose-100 text-rose-800"],
  ENHANCED_DUE_DILIGENCE: ["Check further", "bg-amber-100 text-amber-800"],
  MONITOR: ["Monitor", "bg-blue-100 text-blue-800"],
  DISMISS_LOW_RISK: ["Low risk", "bg-emerald-100 text-emerald-800"],
};

/** Plain wording for the action code. The code itself stays available as the tooltip. */
export function ActionPill({ action }: { action: string }): React.ReactElement {
  const [label, tone] = ACTIONS[action] ?? [action, "bg-slate-100 text-slate-700"];
  return (
    <span
      title={action}
      className={`inline-flex whitespace-nowrap rounded-md px-2.5 py-1 text-xs font-medium ${tone}`}
    >
      {label}
    </span>
  );
}

const PATTERN_NAMES: Record<string, string> = {
  LAYERING: "Layering",
  SMURFING_STRUCTURING: "Smurfing",
  CIRCULAR_TRANSACTIONS: "Circular transfers",
  FAN_IN: "Fan-in",
  FAN_OUT: "Fan-out",
  RAPID_TRANSFERS: "Rapid transfers",
};

export function patternName(type: string): string {
  return PATTERN_NAMES[type] ?? type;
}

export function datasetName(id: string): string {
  return id === "paysim" ? "PaySim" : id === "elliptic" ? "Elliptic" : id;
}

export function formatDate(iso: string | null | undefined, withTime = false): string {
  if (!iso) return "–";
  const d = new Date(iso);
  if (Number.isNaN(d.getTime())) return iso;
  return withTime
    ? d.toLocaleString("en-GB", { dateStyle: "medium", timeStyle: "short" })
    : d.toLocaleDateString("en-GB", { dateStyle: "medium" });
}

export function formatDuration(ms: number): string {
  return ms >= 1000 ? `${(ms / 1000).toFixed(1)} s` : `${ms.toFixed(1)} ms`;
}

/** Ring that shows one real percentage. */
export function PercentRing({
  percent,
  label,
  color = "#1f9d8f",
}: {
  percent: number;
  label: string;
  color?: string;
}): React.ReactElement {
  const safe = Math.max(0, Math.min(100, percent));
  const length = 2 * Math.PI * 42;
  return (
    <svg viewBox="0 0 100 100" className="h-32 w-32" role="img" aria-label={`${label}: ${safe.toFixed(1)}%`}>
      <circle cx="50" cy="50" r="42" fill="none" stroke="#e2ecf7" strokeWidth="10" />
      <circle
        cx="50"
        cy="50"
        r="42"
        fill="none"
        stroke={color}
        strokeWidth="10"
        strokeLinecap="round"
        strokeDasharray={`${(safe / 100) * length} ${length}`}
        transform="rotate(-90 50 50)"
      />
      <text x="50" y="56" textAnchor="middle" fontSize="17" fontWeight="700" fill="#0f172a">
        {safe.toFixed(1)}%
      </text>
    </svg>
  );
}

export function Tabs<T extends string>({
  tabs,
  active,
  onChange,
  label,
}: {
  tabs: Array<{ id: T; label: string }>;
  active: T;
  onChange: (id: T) => void;
  label: string;
}): React.ReactElement {
  return (
    <div role="tablist" aria-label={label} className="flex gap-1 overflow-x-auto overflow-y-hidden border-b border-slate-200">
      {tabs.map((tab) => (
        <button
          key={tab.id}
          type="button"
          role="tab"
          aria-selected={active === tab.id}
          onClick={() => onChange(tab.id)}
          className={`-mb-px whitespace-nowrap border-b-2 px-4 py-2.5 text-sm font-medium transition-colors ${
            active === tab.id
              ? "border-brand-500 text-brand-600"
              : "border-transparent text-slate-600 hover:text-slate-900"
          }`}
        >
          {tab.label}
        </button>
      ))}
    </div>
  );
}

export function Pager({
  page,
  totalPages,
  total,
  onChange,
}: {
  page: number;
  totalPages: number;
  total: number;
  onChange: (page: number) => void;
}): React.ReactElement {
  return (
    <div className="flex items-center justify-between gap-3 border-t border-slate-100 px-5 py-3 text-sm text-slate-600">
      <span>
        Page {page} of {totalPages} ({total.toLocaleString("en-US")} in total)
      </span>
      <div className="flex gap-2">
        <button type="button" disabled={page <= 1} onClick={() => onChange(page - 1)} className="btn-light">
          Previous
        </button>
        <button type="button" disabled={page >= totalPages} onClick={() => onChange(page + 1)} className="btn-light">
          Next
        </button>
      </div>
    </div>
  );
}
