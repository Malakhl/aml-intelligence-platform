import React, { useState } from "react";
import { useMutation, useQueries, useQuery } from "@tanstack/react-query";
import { Bar, BarChart, CartesianGrid, Legend, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { Bitcoin, CheckCircle2, CircleAlert, Network, Play } from "lucide-react";
import { fetchDatasets, fetchIngestJob, fetchModelEvaluation, fetchModels, triggerIngest } from "../api/client";
import { EmptyState, ErrorAlert, LoadingState } from "../components/common/ErrorAlert";
import { CHART_TOOLTIP, datasetName, formatDate, PageHeader, PercentRing } from "../components/common/Ui";
import { useAmlContext } from "../context/AmlContext";
import type { DatasetMetadataResponse } from "../types/aml";

const ABOUT: Record<string, { subtitle: string; text: string }> = {
  paysim: { subtitle: "Mobile money transfers", text: "A simulation of transfers between accounts. It is not real bank data." },
  elliptic: { subtitle: "Bitcoin transactions", text: "Real Bitcoin transactions. The names of the features are hidden by the publisher." },
};
const TIERS = ["LOW", "MEDIUM", "HIGH", "CRITICAL"];

function scoredTotal(ds: DatasetMetadataResponse): number {
  return Object.values(ds.scored_counts_by_tier).reduce((a, b) => a + b, 0);
}

export function DatasetsPage(): React.ReactElement {
  const { datasetId, setDatasetId } = useAmlContext();
  const [jobId, setJobId] = useState<string | null>(null);

  const datasetsQuery = useQuery({ queryKey: ["datasets"], queryFn: ({ signal }) => fetchDatasets(signal) });
  const modelsQuery = useQuery({ queryKey: ["models", "all"], queryFn: ({ signal }) => fetchModels(undefined, signal) });
  const datasets = datasetsQuery.data ?? [];

  const mainRuns = datasets.map((ds) =>
    modelsQuery.data?.find(
      (m) => m.dataset_id === ds.dataset_id && m.model_family === "xgboost" && m.feature_track.includes("causal"),
    ),
  );
  const evaluations = useQueries({
    queries: mainRuns.map((run) => ({
      queryKey: ["model-evaluation", run?.run_id],
      queryFn: ({ signal }: { signal: AbortSignal }) => fetchModelEvaluation(run!.run_id, signal),
      enabled: Boolean(run),
    })),
  });

  const check = useMutation({
    mutationFn: () => triggerIngest(datasetId, { dry_run: true, skip_neo4j: true }),
    onSuccess: (job) => setJobId(job.job_id),
  });
  const jobQuery = useQuery({
    queryKey: ["ingest-job", jobId],
    queryFn: ({ signal }) => fetchIngestJob(jobId!, signal),
    enabled: Boolean(jobId),
    refetchInterval: (q) => (["completed", "failed"].includes(q.state.data?.status ?? "") ? false : 1000),
  });

  if (datasetsQuery.isLoading) return <LoadingState label="Loading datasets..." />;
  if (datasetsQuery.error) return <ErrorAlert error={datasetsQuery.error} titleFallback="Datasets could not be loaded" />;
  if (datasets.length === 0) {
    return <EmptyState title="No dataset loaded" description="Run the ingestion script, then reload this page." />;
  }

  const active = datasets.find((d) => d.dataset_id === datasetId) ?? datasets[0];
  const activeScored = scoredTotal(active);
  const coverage = active.raw_record_count ? (activeScored / active.raw_record_count) * 100 : 0;
  const checks = [
    { ok: active.ingested, text: "Data loaded" },
    { ok: Boolean(active.file_sha256), text: "File fingerprint recorded" },
    { ok: active.train_cutoff < active.val_cutoff && active.val_cutoff < active.test_start_step, text: "Split by time, test data comes last" },
  ];
  const comparison = TIERS.map((tier) => {
    const row: Record<string, string | number> = { tier: tier[0] + tier.slice(1).toLowerCase() };
    for (const ds of datasets) {
      const total = scoredTotal(ds);
      row[ds.dataset_id] = total ? Number((((ds.scored_counts_by_tier[tier] ?? 0) / total) * 100).toFixed(2)) : 0;
    }
    return row;
  });

  return (
    <div className="space-y-5">
      <PageHeader title="Datasets" description="The two public datasets used by the platform. They are never mixed." />

      <div className="grid grid-cols-1 gap-5 lg:grid-cols-3">
        {datasets.map((ds, i) => {
          const Icon = ds.dataset_id === "paysim" ? Network : Bitcoin;
          const selected = ds.dataset_id === active.dataset_id;
          return (
            <section key={ds.dataset_id} className={`panel-card flex flex-col gap-4 p-5 ${selected ? "ring-2 ring-brand-500" : ""}`}>
              <div className="flex items-start justify-between">
                <span className={`flex h-16 w-16 items-center justify-center rounded-xl ${ds.dataset_id === "paysim" ? "bg-brand-100 text-brand-600" : "bg-amber-100 text-amber-600"}`}>
                  <Icon className="h-9 w-9" aria-hidden />
                </span>
                <span className={`rounded-md px-2.5 py-1 text-xs font-medium ${ds.ingested ? "bg-emerald-100 text-emerald-800" : "bg-slate-100 text-slate-700"}`}>
                  {ds.ingested ? "Active" : "Not loaded"}
                </span>
              </div>
              <div>
                <h2 className="text-lg font-semibold text-slate-900">{datasetName(ds.dataset_id)}</h2>
                <p className="text-sm text-slate-600">{ABOUT[ds.dataset_id].subtitle}</p>
                <p className="mt-2 text-sm text-slate-700">{ABOUT[ds.dataset_id].text}</p>
              </div>
              <dl className="grid grid-cols-3 gap-2">
                {[
                  ["Records", ds.raw_record_count?.toLocaleString("en-US") ?? "–"],
                  ["Model features", evaluations[i]?.data?.feature_names.length ?? "–"],
                  ["Scored", scoredTotal(ds).toLocaleString("en-US")],
                ].map(([label, value]) => (
                  <div key={label}>
                    <dd className="text-lg font-bold tabular-nums text-slate-900">{value}</dd>
                    <dt className="text-xs text-slate-600">{label}</dt>
                  </div>
                ))}
              </dl>
              <button type="button" onClick={() => setDatasetId(ds.dataset_id)} disabled={selected} className="btn-light mt-auto py-2">
                {selected ? "Selected" : `Use ${datasetName(ds.dataset_id)}`}
              </button>
            </section>
          );
        })}

        <section className="panel-card p-5">
          <h2 className="font-semibold text-slate-900">Data Checks: {datasetName(active.dataset_id)}</h2>
          <div className="my-4 flex flex-col items-center gap-1">
            <PercentRing percent={coverage} label="Records with a risk score" />
            <span className="text-center text-sm text-slate-600">of records have a risk score. Only part of the data was scored.</span>
          </div>
          <ul className="space-y-2.5 text-sm text-slate-700">
            {checks.map((c) => (
              <li key={c.text} className="flex items-center gap-2">
                {c.ok ? <CheckCircle2 className="h-5 w-5 text-emerald-600" /> : <CircleAlert className="h-5 w-5 text-rose-600" />}
                {c.text}
              </li>
            ))}
          </ul>
          <button type="button" onClick={() => check.mutate()} disabled={check.isPending} className="btn-light mt-4 w-full py-2">
            <Play className="h-4 w-4" /> {check.isPending ? "Starting..." : "Test the source files"}
          </button>
          {jobQuery.data && (
            <p className="mt-2 text-sm text-slate-700">
              Test {jobQuery.data.status}. {jobQuery.data.error ?? "No data is changed."}
            </p>
          )}
          {check.error && <div className="mt-2"><ErrorAlert error={check.error} titleFallback="The test could not start" /></div>}
        </section>
      </div>

      <div className="grid grid-cols-1 gap-5 lg:grid-cols-3">
        <section className="panel-card lg:col-span-2">
          <div className="panel-header">
            <div>
              <h2 className="font-semibold text-slate-900">Dataset Comparison</h2>
              <p className="text-xs text-slate-600">Share of scored transactions at each risk level (%)</p>
            </div>
          </div>
          <div className="h-64 p-4">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={comparison} margin={{ top: 8, right: 8, left: -12, bottom: 0 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" vertical={false} />
                <XAxis dataKey="tier" tick={{ fill: "#475569", fontSize: 12 }} tickLine={false} />
                <YAxis unit="%" tick={{ fill: "#475569", fontSize: 11 }} tickLine={false} axisLine={false} />
                <Tooltip contentStyle={CHART_TOOLTIP} formatter={(v) => `${v}%`} />
                <Legend wrapperStyle={{ fontSize: 12 }} />
                <Bar isAnimationActive={false} dataKey="paysim" name="PaySim" fill="#2f7bf6" radius={[4, 4, 0, 0]} />
                <Bar isAnimationActive={false} dataKey="elliptic" name="Elliptic" fill="#f59542" radius={[4, 4, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </section>
        <section className="panel-card p-5 text-sm">
          <h2 className="mb-3 font-semibold text-slate-900">Time Split: {datasetName(active.dataset_id)}</h2>
          <dl className="space-y-2">
            {[
              ["Training", `up to step ${active.train_cutoff}`],
              ["Validation", `up to step ${active.val_cutoff}`],
              ["Test", `from step ${active.test_start_step}`],
              ["Loaded on", formatDate(active.ingested_at)],
            ].map(([k, v]) => (
              <div key={k} className="flex justify-between gap-3">
                <dt className="text-slate-600">{k}</dt>
                <dd className="font-medium text-slate-900">{v}</dd>
              </div>
            ))}
          </dl>
          <p className="mt-4 border-t border-slate-100 pt-3 text-xs leading-relaxed text-slate-600">{active.label_semantics_disclaimer}</p>
        </section>
      </div>
    </div>
  );
}
