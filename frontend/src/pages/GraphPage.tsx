import React, { useEffect, useState } from "react";
import { Link } from "react-router-dom";
import { useQuery } from "@tanstack/react-query";
import { fetchAlerts, fetchPatterns, fetchSubgraph } from "../api/client";
import { EmptyState, ErrorAlert, LoadingState } from "../components/common/ErrorAlert";
import { RiskBadge } from "../components/common/RiskBadge";
import { datasetName, PageHeader } from "../components/common/Ui";
import { GraphExplorer } from "../components/graph/GraphExplorer";
import { useAmlContext } from "../context/AmlContext";
import type { DatasetId } from "../types/aml";

export function GraphPage(): React.ReactElement {
  const { datasetId, setDatasetId } = useAmlContext();
  const [tier, setTier] = useState("");
  const [picked, setPicked] = useState("");
  const [hops, setHops] = useState(2);
  const [patternIndex, setPatternIndex] = useState<number | null>(null);

  const alertsQuery = useQuery({
    queryKey: ["alerts", "graph-page", datasetId, tier],
    queryFn: ({ signal }) =>
      fetchAlerts(
        {
          dataset_id: datasetId,
          risk_tier: tier || undefined,
          page: 1,
          page_size: 20,
          sort_by: "risk_score",
          sort_order: "desc",
        },
        signal,
      ),
  });
  const alerts = alertsQuery.data?.items ?? [];
  const current = alerts.find((a) => a.record_id === picked) ?? alerts[0];
  const recordId = current?.record_id ?? "";

  useEffect(() => setPatternIndex(null), [recordId, hops]);

  const graphQuery = useQuery({
    queryKey: ["subgraph", datasetId, recordId, hops],
    queryFn: ({ signal }) => fetchSubgraph(datasetId, recordId, { hops, max_nodes: 120 }, signal),
    enabled: Boolean(recordId),
  });
  const patternsQuery = useQuery({
    queryKey: ["patterns", datasetId, recordId, hops, 120],
    queryFn: ({ signal }) => fetchPatterns(datasetId, recordId, { hops, max_nodes: 120 }, signal),
    enabled: Boolean(recordId),
  });

  return (
    <div className="space-y-5">
      <PageHeader title="Graph Explorer" description="See who is connected to a transaction, and which patterns appear.">
        <Link to="/patterns" className="btn-light py-2">
          Pattern details
        </Link>
      </PageHeader>

      <div className="panel-card grid grid-cols-1 gap-4 p-4 text-sm sm:grid-cols-12">
        <label className="space-y-1 sm:col-span-3">
          <span className="font-medium text-slate-800">Dataset</span>
          <select className="field" value={datasetId} onChange={(e) => setDatasetId(e.target.value as DatasetId)}>
            <option value="paysim">PaySim</option>
            <option value="elliptic">Elliptic</option>
          </select>
        </label>
        <label className="space-y-1 sm:col-span-3">
          <span className="font-medium text-slate-800">Risk level</span>
          <select className="field" value={tier} onChange={(e) => setTier(e.target.value)}>
            <option value="">All</option>
            <option value="CRITICAL">Critical</option>
            <option value="HIGH">High</option>
            <option value="MEDIUM">Medium</option>
            <option value="LOW">Low</option>
          </select>
        </label>
        <label className="space-y-1 sm:col-span-6">
          <span className="font-medium text-slate-800">Transaction (20 highest scores)</span>
          <select
            className="field"
            value={recordId}
            onChange={(e) => setPicked(e.target.value)}
            disabled={alerts.length === 0}
          >
            {alerts.map((a) => (
              <option key={a.record_id} value={a.record_id}>
                {a.entity_focus_label} (score {a.risk_score.toFixed(1)})
              </option>
            ))}
          </select>
        </label>
      </div>

      {alertsQuery.error ? (
        <ErrorAlert error={alertsQuery.error} titleFallback="Transactions could not be loaded" />
      ) : graphQuery.error ? (
        <ErrorAlert error={graphQuery.error} titleFallback="The network could not be loaded" />
      ) : alertsQuery.isSuccess && !current ? (
        <EmptyState title="No transaction at this risk level" description={`Choose another level for ${datasetName(datasetId)}.`} />
      ) : !graphQuery.data ? (
        <LoadingState label="Loading the network..." />
      ) : (
        <>
          <GraphExplorer
            subgraph={graphQuery.data}
            patterns={patternsQuery.data?.patterns_detected ?? []}
            hopDepth={hops}
            onHopDepthChange={setHops}
            highlightedPatternIndex={patternIndex}
            onSelectPatternIndex={setPatternIndex}
          />
          {current && (
            <div className="panel-card flex flex-wrap items-center justify-between gap-3 p-4 text-sm">
              <span className="flex flex-wrap items-center gap-3 text-slate-800">
                <RiskBadge tier={current.risk_tier} score={current.risk_score} />
                {current.entity_focus_label}
              </span>
              <Link
                to={`/cases/${current.dataset_id}/${encodeURIComponent(current.record_id)}`}
                className="btn-primary"
              >
                Open Investigation
              </Link>
            </div>
          )}
        </>
      )}
    </div>
  );
}
