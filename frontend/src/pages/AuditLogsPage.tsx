import React, { useState } from "react";
import { Link } from "react-router-dom";
import { useQuery } from "@tanstack/react-query";
import { fetchDatasets, fetchInvestigations, fetchModels } from "../api/client";
import { ErrorAlert, LoadingState } from "../components/common/ErrorAlert";
import { shortRecordId } from "../components/common/RiskBadge";
import { datasetName, formatDate, PageHeader, Pager } from "../components/common/Ui";
import type { DatasetMetadataResponse, InvestigationSummaryItem, ModelRunSummary } from "../types/aml";

interface LogEntry {
  date: string;
  user: string;
  action: string;
  details: string;
  link?: string;
}

const PAGE_SIZE = 10;

/** History rebuilt from saved records. Page views and exports are not recorded by the platform. */
export function buildLog(
  investigations: InvestigationSummaryItem[],
  models: ModelRunSummary[],
  datasets: DatasetMetadataResponse[],
): LogEntry[] {
  const log: LogEntry[] = [];
  for (const i of investigations) {
    const name = `${datasetName(i.dataset_id)}, ${shortRecordId(i.investigation_id, 12, 5)}`;
    const link = `/cases/${i.dataset_id}/${encodeURIComponent(i.record_id)}?inv=${encodeURIComponent(i.investigation_id)}`;
    log.push({
      date: i.created_at,
      user: "Platform",
      action: i.status === "FAILED" ? "Investigation failed" : "Investigation completed",
      details: name,
      link,
    });
    if (i.analyst_disposition) {
      log.push({
        date: i.updated_at,
        user: "Analyst",
        action: "Decision saved",
        details: `${name}: ${i.analyst_disposition}`,
        link,
      });
    }
  }
  for (const m of models) {
    if (m.created_at) {
      log.push({ date: m.created_at, user: "Platform", action: "Model saved", details: m.run_id, link: "/models" });
    }
  }
  for (const d of datasets) {
    if (d.ingested_at) {
      log.push({
        date: d.ingested_at,
        user: "Platform",
        action: "Dataset loaded",
        details: `${datasetName(d.dataset_id)}, ${d.raw_record_count?.toLocaleString("en-US") ?? "–"} records`,
        link: "/datasets",
      });
    }
  }
  return log.sort((a, b) => Date.parse(b.date) - Date.parse(a.date));
}

export function AuditLogsPage(): React.ReactElement {
  const [action, setAction] = useState("");
  const [user, setUser] = useState("");
  const [page, setPage] = useState(1);

  const investigations = useQuery({
    queryKey: ["investigations", "audit"],
    queryFn: ({ signal }) => fetchInvestigations({ page: 1, page_size: 200 }, signal),
  });
  const models = useQuery({ queryKey: ["models", "all"], queryFn: ({ signal }) => fetchModels(undefined, signal) });
  const datasets = useQuery({ queryKey: ["datasets"], queryFn: ({ signal }) => fetchDatasets(signal) });

  const error = investigations.error ?? models.error ?? datasets.error;
  if (investigations.isLoading || models.isLoading || datasets.isLoading) {
    return <LoadingState label="Loading the history..." />;
  }
  if (error) return <ErrorAlert error={error} titleFallback="The history could not be loaded" />;

  const all = buildLog(investigations.data?.items ?? [], models.data ?? [], datasets.data ?? []);
  const rows = all.filter((e) => (!action || e.action === action) && (!user || e.user === user));
  const filters = [
    { label: "All actions", value: action, set: setAction, options: [...new Set(all.map((e) => e.action))] },
    { label: "All users", value: user, set: setUser, options: [...new Set(all.map((e) => e.user))] },
  ];

  return (
    <div className="space-y-5">
      <PageHeader
        title="Audit Logs"
        description="Built from the saved investigations, decisions, models and datasets. Page views and exports are not recorded."
      >
        {filters.map((f) => (
          <select
            key={f.label}
            aria-label={f.label}
            value={f.value}
            onChange={(e) => {
              f.set(e.target.value);
              setPage(1);
            }}
            className="field w-auto py-2"
          >
            <option value="">{f.label}</option>
            {f.options.map((o) => (
              <option key={o}>{o}</option>
            ))}
          </select>
        ))}
      </PageHeader>

      <section className="panel-card overflow-hidden">
        <div className="overflow-x-auto">
          <table className="data-table">
            <thead>
              <tr>
                <th>Date</th>
                <th>User</th>
                <th>Action</th>
                <th>Details</th>
              </tr>
            </thead>
            <tbody>
              {rows.slice((page - 1) * PAGE_SIZE, page * PAGE_SIZE).map((e, index) => (
                <tr key={`${e.date}-${index}`} className="hover:bg-brand-50/60">
                  <td className="whitespace-nowrap">{formatDate(e.date, true)}</td>
                  <td>{e.user}</td>
                  <td className="whitespace-nowrap">{e.action}</td>
                  <td className="break-words">
                    {e.link ? (
                      <Link to={e.link} className="text-brand-600 hover:underline">
                        {e.details}
                      </Link>
                    ) : (
                      e.details
                    )}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
          {rows.length === 0 && <p className="p-8 text-center text-sm text-slate-600">Nothing matches these filters.</p>}
        </div>
        <Pager
          page={page}
          totalPages={Math.max(1, Math.ceil(rows.length / PAGE_SIZE))}
          total={rows.length}
          onChange={setPage}
        />
      </section>
    </div>
  );
}
