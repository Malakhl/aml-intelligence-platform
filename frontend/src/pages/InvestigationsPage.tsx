import React, { useEffect, useState } from "react";
import { Link, useNavigate } from "react-router-dom";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { Info, Loader2, Play } from "lucide-react";
import { fetchAlerts, fetchInvestigations, runInvestigation } from "../api/client";
import { ErrorAlert, LoadingState } from "../components/common/ErrorAlert";
import { shortRecordId } from "../components/common/RiskBadge";
import { ActionPill, datasetName, formatDate, PageHeader, Pager, StatusPill } from "../components/common/Ui";
import { useAmlContext } from "../context/AmlContext";
import type { DatasetId } from "../types/aml";

const PAGE_SIZE = 10;

export function InvestigationsPage(): React.ReactElement {
  const { datasetId, setDatasetId } = useAmlContext();
  const navigate = useNavigate();
  const queryClient = useQueryClient();
  const [recordId, setRecordId] = useState("");
  const [mode, setMode] = useState<"auto" | "deterministic">("auto");
  const [scope, setScope] = useState<DatasetId | "">("");
  const [page, setPage] = useState(1);

  useEffect(() => setRecordId(""), [datasetId]);

  const alertsQuery = useQuery({
    queryKey: ["alerts", "investigation-form", datasetId],
    queryFn: ({ signal }) =>
      fetchAlerts(
        { dataset_id: datasetId, page: 1, page_size: 10, sort_by: "risk_score", sort_order: "desc" },
        signal,
      ),
  });
  const listQuery = useQuery({
    queryKey: ["investigations", "page", scope, page],
    queryFn: ({ signal }) =>
      fetchInvestigations({ dataset_id: scope || undefined, page, page_size: PAGE_SIZE }, signal),
  });

  const start = useMutation({
    mutationFn: () => runInvestigation(datasetId, recordId.trim(), { mode, hops: 2, max_nodes: 120 }),
    onSuccess: (detail) => {
      for (const key of ["case", "investigations", "investigation-trace-detail", "reports"]) {
        void queryClient.invalidateQueries({ queryKey: [key] });
      }
      navigate(`/cases/${detail.dataset_id}/${encodeURIComponent(detail.record_id)}?tab=agents`);
    },
  });

  const data = listQuery.data;
  const items = data?.items ?? [];

  return (
    <div className="space-y-5">
      <PageHeader title="Investigations" description="Choose a transaction and let the agents examine it." />

      <div className="grid grid-cols-1 items-start gap-5 xl:grid-cols-12">
        <form
          className="panel-card space-y-4 p-5 xl:col-span-4"
          onSubmit={(e) => {
            e.preventDefault();
            if (recordId.trim()) start.mutate();
          }}
        >
          <h2 className="text-lg font-semibold text-slate-900">New Investigation</h2>
          <label className="block space-y-1.5 text-sm font-medium text-slate-800">
            <span>Dataset</span>
            <select
              value={datasetId}
              onChange={(e) => setDatasetId(e.target.value as DatasetId)}
              disabled={start.isPending}
              className="field"
            >
              <option value="paysim">PaySim</option>
              <option value="elliptic">Elliptic</option>
            </select>
          </label>
          <label className="block space-y-1.5 text-sm font-medium text-slate-800">
            <span>Transaction ID</span>
            <input
              value={recordId}
              onChange={(e) => setRecordId(e.target.value)}
              disabled={start.isPending}
              placeholder={datasetId === "paysim" ? "Starts with ps_" : "Example: 71988716"}
              className="field"
              required
            />
          </label>
          {(alertsQuery.data?.items?.length ?? 0) > 0 && (
            <label className="block space-y-1.5 text-sm font-medium text-slate-800">
              <span>Or choose one of the highest risks</span>
              <select
                value={alertsQuery.data!.items.some((a) => a.record_id === recordId) ? recordId : ""}
                onChange={(e) => setRecordId(e.target.value)}
                disabled={start.isPending}
                className="field"
              >
                <option value="">Select a transaction</option>
                {alertsQuery.data!.items.map((a) => (
                  <option key={a.record_id} value={a.record_id}>
                    {a.entity_focus_label} (score {a.risk_score.toFixed(1)})
                  </option>
                ))}
              </select>
            </label>
          )}
          <label className="block space-y-1.5 text-sm font-medium text-slate-800">
            <span>Investigation Mode</span>
            <select
              value={mode}
              onChange={(e) => setMode(e.target.value as typeof mode)}
              disabled={start.isPending}
              className="field"
            >
              <option value="auto">Full investigation, with the AI model</option>
              <option value="deterministic">Without the AI model, faster</option>
            </select>
          </label>
          <p className="flex items-start gap-2.5 rounded-lg bg-brand-50 p-3 text-sm text-slate-700">
            <Info className="mt-0.5 h-4 w-4 shrink-0 text-brand-600" aria-hidden />
            {mode === "auto"
              ? "The system loads the transaction first, then starts the agents. This can take about a minute."
              : "The system loads the transaction first, then runs every step with fixed rules only."}
          </p>
          <button type="submit" disabled={start.isPending || !recordId.trim()} className="btn-primary w-full">
            {start.isPending ? <Loader2 className="h-4 w-4 animate-spin" /> : <Play className="h-4 w-4" />}
            {start.isPending ? "Agents are working..." : "Start Investigation"}
          </button>
          {start.error && <ErrorAlert error={start.error} titleFallback="The investigation could not start" />}
        </form>

        <section className="panel-card overflow-hidden xl:col-span-8">
          <div className="panel-header">
            <h2 className="font-semibold text-slate-900">Recent Investigations</h2>
            <select
              aria-label="Filter by dataset"
              value={scope}
              onChange={(e) => {
                setScope(e.target.value as DatasetId | "");
                setPage(1);
              }}
              className="field w-auto py-1.5"
            >
              <option value="">All datasets</option>
              <option value="paysim">PaySim</option>
              <option value="elliptic">Elliptic</option>
            </select>
          </div>
          {listQuery.isLoading ? (
            <LoadingState label="Loading investigations..." />
          ) : listQuery.error ? (
            <div className="p-4">
              <ErrorAlert error={listQuery.error} titleFallback="Investigations could not be loaded" />
            </div>
          ) : items.length === 0 ? (
            <p className="p-8 text-center text-sm text-slate-600">No investigation yet. Start one with the form.</p>
          ) : (
            <>
              <div className="overflow-x-auto">
                <table className="data-table">
                  <thead>
                    <tr>
                      <th>Investigation</th>
                      <th>Dataset</th>
                      <th>Transaction</th>
                      <th>Suggested action</th>
                      <th>Status</th>
                      <th>Date</th>
                    </tr>
                  </thead>
                  <tbody>
                    {items.map((inv) => (
                      <tr key={inv.investigation_id} className="hover:bg-brand-50/60">
                        <td>
                          <Link
                            to={`/cases/${inv.dataset_id}/${encodeURIComponent(inv.record_id)}?inv=${encodeURIComponent(inv.investigation_id)}`}
                            title={inv.investigation_id}
                            className="font-medium text-brand-600 hover:underline"
                          >
                            {shortRecordId(inv.investigation_id, 12, 5)}
                          </Link>
                        </td>
                        <td>{datasetName(inv.dataset_id)}</td>
                        <td title={inv.record_id}>{shortRecordId(inv.record_id, 6, 6)}</td>
                        <td>
                          <ActionPill action={inv.recommended_action} />
                        </td>
                        <td>
                          <StatusPill status={inv.status} />
                        </td>
                        <td className="whitespace-nowrap">{formatDate(inv.created_at)}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
              <Pager
                page={page}
                totalPages={Math.max(1, Math.ceil(data!.total / PAGE_SIZE))}
                total={data!.total}
                onChange={setPage}
              />
            </>
          )}
        </section>
      </div>
    </div>
  );
}
