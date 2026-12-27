import React from "react";
import { Link } from "react-router-dom";
import { useQuery } from "@tanstack/react-query";
import { CheckCircle2, CircleAlert, ClipboardList, FileCheck2, Search, ShieldAlert } from "lucide-react";
import { fetchHealth, fetchInvestigations } from "../api/client";
import { ErrorAlert, LoadingState } from "../components/common/ErrorAlert";
import { PageHeader, StatCard } from "../components/common/Ui";

const NAMES: Record<string, [string, string]> = {
  sqlite: ["Database (SQLite)", "Scores, investigations and reports"],
  neo4j: ["Neo4j", "Network of accounts and transactions"],
  mlflow: ["MLflow", "Trained models"],
};
const SOURCES: Record<string, string> = {
  llm: "Written with the AI model",
  mixed: "Partly with the AI model",
  deterministic: "Fixed rules, as requested",
  deterministic_fallback: "Fixed rules (no AI model used)",
};

export function MonitoringPage(): React.ReactElement {
  const healthQuery = useQuery({
    queryKey: ["health"],
    queryFn: ({ signal }) => fetchHealth(signal),
    refetchInterval: 30_000,
  });
  const listQuery = useQuery({
    queryKey: ["investigations", "monitoring"],
    queryFn: ({ signal }) => fetchInvestigations({ page: 1, page_size: 200 }, signal),
  });

  const items = listQuery.data?.items ?? [];
  const sources = new Map<string, number>();
  for (const i of items) sources.set(i.execution_mode, (sources.get(i.execution_mode) ?? 0) + 1);
  const services = [
    { name: "API", text: "Backend of the platform", ok: healthQuery.isSuccess, detail: "" },
    ...Object.entries(healthQuery.data?.dependencies ?? {}).map(([key, dep]) => ({
      name: NAMES[key]?.[0] ?? key,
      text: NAMES[key]?.[1] ?? "",
      ok: dep.status === "healthy" || dep.status === "ok",
      detail: dep.detail ?? "",
    })),
  ];

  return (
    <div className="space-y-5">
      <PageHeader title="Monitoring" description="State of the services and of the investigations. Checked every 30 seconds." />

      {healthQuery.isLoading ? (
        <LoadingState label="Checking the services..." />
      ) : (
        <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 xl:grid-cols-4">
          {services.map((s) => (
            <section key={s.name} className="panel-card p-5">
              <div className="flex items-center gap-2 font-semibold text-slate-900">
                {s.ok ? (
                  <CheckCircle2 className="h-5 w-5 text-emerald-600" aria-hidden />
                ) : (
                  <CircleAlert className="h-5 w-5 text-rose-600" aria-hidden />
                )}
                {s.name}
              </div>
              <p className="mt-1 text-sm text-slate-600">{s.text}</p>
              <p className={`mt-2 text-sm font-medium ${s.ok ? "text-emerald-700" : "text-rose-700"}`}>
                {s.ok ? "Online" : s.detail || "Not available"}
              </p>
            </section>
          ))}
        </div>
      )}

      {listQuery.error ? (
        <ErrorAlert error={listQuery.error} titleFallback="Investigations could not be loaded" />
      ) : listQuery.data ? (
        <>
          <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 xl:grid-cols-4">
            <StatCard icon={Search} tone="blue" value={String(listQuery.data.total)} label="Investigations" />
            <StatCard
              icon={FileCheck2}
              tone="teal"
              value={String(items.filter((i) => i.grounding_verified).length)}
              label="Reports that passed the check"
            />
            <StatCard
              icon={ShieldAlert}
              tone="red"
              value={String(items.filter((i) => !i.grounding_verified).length)}
              label="Reports with warnings"
            />
            <StatCard
              icon={ClipboardList}
              tone="amber"
              value={String(items.filter((i) => !i.analyst_disposition || i.analyst_disposition === "PENDING").length)}
              label="Waiting for an analyst decision"
            />
          </div>

          <section className="panel-card p-5">
            <h2 className="font-semibold text-slate-900">How the Reports Were Written</h2>
            {items.length === 0 ? (
              <p className="mt-2 text-sm text-slate-600">
                No investigation yet. <Link to="/investigations" className="text-brand-600 underline">Start one</Link>.
              </p>
            ) : (
              <ul className="mt-4 space-y-4 text-sm">
                {[...sources.entries()]
                  .sort((a, b) => b[1] - a[1])
                  .map(([source, count]) => (
                    <li key={source}>
                      <div className="flex justify-between gap-3">
                        <span className="text-slate-800">{SOURCES[source] ?? source}</span>
                        <span className="tabular-nums text-slate-900">{count}</span>
                      </div>
                      <div className="mt-1.5 h-2 rounded-full bg-slate-100">
                        <div className="h-2 rounded-full bg-brand-500" style={{ width: `${(count / items.length) * 100}%` }} />
                      </div>
                    </li>
                  ))}
              </ul>
            )}
          </section>
        </>
      ) : null}
    </div>
  );
}
