import React, { useState } from "react";
import { Link, NavLink, useNavigate } from "react-router-dom";
import { useQuery } from "@tanstack/react-query";
import {
  Activity,
  BarChart3,
  Bell,
  Bot,
  Database,
  Eye,
  EyeOff,
  FileText,
  History,
  Home,
  Info,
  Network,
  Search,
  Settings,
  ShieldCheck,
  TriangleAlert,
  type LucideIcon,
} from "lucide-react";
import { fetchHealth } from "../../api/client";
import { useAmlContext } from "../../context/AmlContext";
import type { DatasetId } from "../../types/aml";
import { OntologyPill } from "../common/RiskBadge";

interface NavItem {
  to: string;
  label: string;
  icon: LucideIcon;
  end?: boolean;
}

const MAIN_NAV: NavItem[] = [
  { to: "/", label: "Overview", icon: Home, end: true },
  { to: "/datasets", label: "Datasets", icon: Database },
  { to: "/alerts", label: "Alerts", icon: TriangleAlert },
  { to: "/investigations", label: "Investigations", icon: Search },
  { to: "/graph", label: "Graph Explorer", icon: Network },
  { to: "/reports", label: "SAR Reports", icon: FileText },
];

const TOOLS_NAV: NavItem[] = [
  { to: "/models", label: "Models & Explainability", icon: BarChart3 },
  { to: "/agents", label: "Agent Execution", icon: Bot },
  { to: "/monitoring", label: "Monitoring", icon: Activity },
  { to: "/audit-logs", label: "Audit Logs", icon: History },
  { to: "/settings", label: "Settings", icon: Settings },
];

/** Page that a typed ID belongs to, or null when the text is not a known kind of ID. */
export function pathForId(text: string): string | null {
  const id = text.trim();
  if (/^inv_[\w-]+$/.test(id)) return `/reports?id=${encodeURIComponent(id)}`;
  if (/^sar_inv_[\w-]+$/.test(id)) return `/reports?id=${encodeURIComponent(id.slice(4))}`;
  if (/^ps_[\w-]+$/.test(id)) return `/cases/paysim/${encodeURIComponent(id)}`;
  if (/^\d+$/.test(id)) return `/cases/elliptic/${encodeURIComponent(id)}`;
  return null;
}

export function initials(name: string): string {
  return name
    .split(/\s+/)
    .filter(Boolean)
    .slice(0, 2)
    .map((part) => part[0].toUpperCase())
    .join("");
}

function NavList({ items }: { items: NavItem[] }): React.ReactElement {
  return (
    <>
      {items.map(({ to, label, icon: Icon, end }) => (
        <NavLink
          key={to}
          to={to}
          end={end}
          className={({ isActive }) =>
            `flex shrink-0 items-center gap-3 rounded-lg px-3 py-2.5 text-sm font-medium transition-colors ${
              isActive ? "bg-brand-600 text-white" : "text-blue-100 hover:bg-white/10 hover:text-white"
            }`
          }
        >
          <Icon className="h-4 w-4 shrink-0" aria-hidden />
          <span className="whitespace-nowrap">{label}</span>
        </NavLink>
      ))}
    </>
  );
}

export function AppShell({ children }: { children: React.ReactNode }): React.ReactElement {
  const {
    datasetId,
    setDatasetId,
    graphOntology,
    researchOverlayEnabled,
    setResearchOverlayEnabled,
    analystName,
  } = useAmlContext();
  const navigate = useNavigate();
  const [searchText, setSearchText] = useState("");
  const [searchError, setSearchError] = useState(false);

  const healthQuery = useQuery({
    queryKey: ["health"],
    queryFn: ({ signal }) => fetchHealth(signal),
    retry: 1,
    staleTime: 30_000,
  });
  const [healthText, healthDot] = healthQuery.isLoading
    ? ["Checking system", "bg-amber-500"]
    : healthQuery.data?.status === "ok"
      ? ["System Online", "bg-emerald-500"]
      : healthQuery.data
        ? ["System Degraded", "bg-amber-500"]
        : ["System Offline", "bg-rose-500"];

  return (
    <div className="flex min-h-screen flex-col lg:flex-row">
      <aside className="flex w-full shrink-0 flex-col bg-brand-900 text-white lg:sticky lg:top-0 lg:h-screen lg:w-60">
        <Link to="/" className="flex items-center gap-3 px-5 py-4 lg:py-5">
          <ShieldCheck className="h-8 w-8 text-brand-500" aria-hidden />
          <span className="text-lg font-semibold tracking-tight">AML Intelligence</span>
        </Link>

        <nav
          aria-label="Primary navigation"
          className="flex gap-1 overflow-x-auto px-3 pb-3 lg:flex-1 lg:flex-col lg:overflow-y-auto"
        >
          <NavList items={MAIN_NAV} />
          <div className="my-2 hidden border-t border-white/15 lg:block" />
          <NavList items={TOOLS_NAV} />
        </nav>

        <Link
          to="/settings"
          className="hidden items-center gap-3 border-t border-white/15 px-5 py-4 hover:bg-white/5 lg:flex"
        >
          <span className="flex h-9 w-9 items-center justify-center rounded-full bg-brand-500 text-sm font-semibold">
            {initials(analystName)}
          </span>
          <span className="min-w-0">
            <span className="block truncate text-sm font-semibold">{analystName}</span>
            <span className="block text-xs text-blue-200">Analyst</span>
          </span>
        </Link>
      </aside>

      <div className="flex min-w-0 flex-1 flex-col">
        <header className="sticky top-0 z-20 border-b border-slate-200 bg-white px-4 py-3 lg:px-6">
          <div className="flex flex-wrap items-center justify-between gap-3">
            <form
              role="search"
              className="relative w-full max-w-sm"
              onSubmit={(e) => {
                e.preventDefault();
                const path = pathForId(searchText);
                setSearchError(!path && Boolean(searchText.trim()));
                if (path) {
                  setSearchText("");
                  navigate(path);
                }
              }}
            >
              <Search className="pointer-events-none absolute left-3 top-2.5 h-4 w-4 text-slate-400" aria-hidden />
              <input
                type="search"
                aria-label="Search by transaction or investigation ID"
                value={searchText}
                onChange={(e) => {
                  setSearchText(e.target.value);
                  setSearchError(false);
                }}
                placeholder="Search a transaction or investigation ID"
                className="w-full rounded-lg border border-slate-200 bg-slate-50 py-2 pl-9 pr-3 text-sm placeholder:text-slate-500 focus:border-brand-500 focus:bg-white focus:outline-none"
              />
              {searchError && (
                <p role="alert" className="absolute left-0 top-full z-10 mt-1 rounded-lg border border-slate-200 bg-white p-2.5 text-xs text-slate-700 shadow-card">
                  Enter a full ID: a PaySim record (ps_…), an Elliptic number, or an investigation (inv_…).
                </p>
              )}
            </form>

            <div className="flex flex-wrap items-center gap-3">
              <div role="group" aria-label="Active dataset" className="inline-flex rounded-lg bg-slate-100 p-1">
                {(
                  [
                    { id: "paysim", label: "PaySim" },
                    { id: "elliptic", label: "Elliptic" },
                  ] as Array<{ id: DatasetId; label: string }>
                ).map((item) => (
                  <button
                    key={item.id}
                    type="button"
                    aria-pressed={datasetId === item.id}
                    onClick={() => setDatasetId(item.id)}
                    className={`rounded-md px-3 py-1 text-sm font-medium transition-colors ${
                      datasetId === item.id
                        ? "bg-white text-brand-600 shadow-sm"
                        : "text-slate-600 hover:text-slate-900"
                    }`}
                  >
                    {item.label}
                  </button>
                ))}
              </div>

              <Link to="/monitoring" className="inline-flex items-center gap-2 text-sm text-slate-700 hover:text-brand-600">
                <span className={`h-2.5 w-2.5 rounded-full ${healthDot}`} />
                {healthText}
              </Link>

              <button
                type="button"
                role="switch"
                aria-checked={researchOverlayEnabled}
                aria-label="Research audit overlay"
                title={`Research audit overlay: ${researchOverlayEnabled ? "on" : "off"}`}
                onClick={() => setResearchOverlayEnabled(!researchOverlayEnabled)}
                data-testid="research-overlay-toggle"
                className={`rounded-lg p-2 ${
                  researchOverlayEnabled ? "bg-amber-100 text-amber-800" : "text-slate-600 hover:bg-slate-100"
                }`}
              >
                {researchOverlayEnabled ? <Eye className="h-5 w-5" /> : <EyeOff className="h-5 w-5" />}
              </button>
              <Link to="/alerts" aria-label="Open alerts" className="rounded-lg p-2 text-slate-600 hover:bg-slate-100">
                <Bell className="h-5 w-5" />
              </Link>
              <Link
                to="/settings"
                aria-label="Open settings"
                className="flex h-9 w-9 items-center justify-center rounded-full bg-brand-700 text-sm font-semibold text-white"
              >
                {initials(analystName)}
              </Link>
            </div>
          </div>
        </header>

        <div
          data-testid="research-disclaimer-banner"
          className="flex flex-wrap items-center justify-between gap-2 border-b border-blue-100 bg-brand-50 px-4 py-2 text-xs text-slate-700 lg:px-6"
        >
          <span className="flex items-start gap-2">
            <Info className="mt-px h-4 w-4 shrink-0 text-brand-600" aria-hidden />
            <span>
              Dataset labels are proxy labels, not confirmed AML proof. A risk score only helps decide
              which cases to review first.
            </span>
          </span>
          <OntologyPill ontology={graphOntology} />
        </div>

        <main className="mx-auto w-full max-w-[1600px] flex-1 p-4 lg:p-6">{children}</main>
      </div>
    </div>
  );
}
