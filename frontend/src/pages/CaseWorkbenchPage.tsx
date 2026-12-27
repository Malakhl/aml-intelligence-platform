import React, { useEffect, useMemo, useRef, useState } from "react";
import { Link, useNavigate, useParams, useSearchParams } from "react-router-dom";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { ArrowLeft, CheckCircle2, Eye, FileText, Play, ShieldAlert } from "lucide-react";
import {
  fetchCaseDetail,
  fetchEvaluationLabel,
  runInvestigation,
  streamInvestigationEvents,
} from "../api/client";
import { EmptyState, ErrorAlert, LoadingState } from "../components/common/ErrorAlert";
import { RiskBadge, shortRecordId } from "../components/common/RiskBadge";
import { ActionPill, datasetName, formatDate, patternName, Tabs } from "../components/common/Ui";
import { GraphExplorer } from "../components/graph/GraphExplorer";
import { AgentTimeline } from "../components/investigation/AgentTimeline";
import { DispositionPanel } from "../components/investigation/DispositionPanel";
import { EvidenceGroundingBadge } from "../components/investigation/EvidenceGroundingBadge";
import { NarrativePanel } from "../components/investigation/NarrativePanel";
import { ReActStepsPanel } from "../components/investigation/ReActStepsPanel";
import { SarExportButtons } from "../components/reports/SarExportButtons";
import { FeatureGroupBreakdown } from "../components/xai/FeatureGroupBreakdown";
import { ShapWaterfallChart } from "../components/xai/ShapWaterfallChart";
import { useAmlContext } from "../context/AmlContext";
import type {
  CaseDetailResponse,
  DatasetId,
  InvestigationDetailResponse,
  InvestigationReport,
  RiskTier,
  SseInvestigationEvent,
} from "../types/aml";

const TABS = [
  { id: "summary", label: "Summary" },
  { id: "network", label: "Network Analysis" },
  { id: "explain", label: "AI Explainability" },
  { id: "agents", label: "Agent Trace" },
  { id: "report", label: "Report" },
] as const;
type TabId = (typeof TABS)[number]["id"];

const TIER_COLORS: Record<RiskTier, string> = {
  LOW: "#2f7bf6",
  MEDIUM: "#1f9d8f",
  HIGH: "#f59542",
  CRITICAL: "#e02f3f",
};

function ScoreGauge({ score, tier }: { score: number; tier: RiskTier }): React.ReactElement {
  const length = Math.PI * 40;
  const share = Math.max(0, Math.min(100, score)) / 100;
  const arc = "M 10 50 A 40 40 0 0 1 90 50";
  return (
    <svg viewBox="0 0 100 56" className="h-24 w-44" aria-hidden>
      <path d={arc} fill="none" stroke="#e2ecf7" strokeWidth="10" strokeLinecap="round" />
      <path
        d={arc}
        fill="none"
        stroke={TIER_COLORS[tier]}
        strokeWidth="10"
        strokeLinecap="round"
        strokeDasharray={`${share * length} ${length}`}
      />
    </svg>
  );
}

function keyFindings(data: CaseDetailResponse, inv: InvestigationDetailResponse | null): string[] {
  const { subgraph, top_attributions } = data.assessment;
  const isPaySim = subgraph.graph_ontology === "account_transfer_network";
  const findings = data.pattern_report.patterns_detected
    .slice(0, 3)
    .map((p) => `${patternName(p.pattern_type)} pattern found by the fixed rules`);
  if (findings.length === 0) findings.push("No known pattern found in the network around it");
  findings.push(
    `${subgraph.nodes.length} ${isPaySim ? "accounts" : "transactions"} and ${subgraph.edges.length} ${
      isPaySim ? "transfers" : "links"
    } in the network around it`,
  );
  const driver = top_attributions.find((a) => a.shap_value > 0);
  if (driver) findings.push(`Main reason for the score: ${driver.display_label}`);
  if (inv?.grounding_verified) findings.push("Every claim in the report matches the evidence");
  return findings;
}

export function CaseWorkbenchPage(): React.ReactElement {
  const params = useParams<{ dataset?: string; recordId?: string }>();
  const [searchParams, setSearchParams] = useSearchParams();
  const navigate = useNavigate();
  const queryClient = useQueryClient();
  const { datasetId, setDatasetId, researchOverlayEnabled } = useAmlContext();

  const dataset: DatasetId | null =
    params.dataset === "paysim" || params.dataset === "elliptic" ? params.dataset : null;
  const recordId = params.recordId ?? "";
  const tab: TabId = TABS.find((t) => t.id === searchParams.get("tab"))?.id ?? "summary";
  const requestedInv = searchParams.get("inv");
  const setTab = (id: TabId): void =>
    setSearchParams({ ...(id === "summary" ? {} : { tab: id }), ...(requestedInv ? { inv: requestedInv } : {}) }, {
      replace: true,
    });

  useEffect(() => {
    if (dataset && dataset !== datasetId) setDatasetId(dataset);
  }, [dataset]);

  const [hops, setHops] = useState<number>(2);
  const [patternIndex, setPatternIndex] = useState<number | null>(null);
  const [focusedId, setFocusedId] = useState<string | null>(null);
  const [liveEvents, setLiveEvents] = useState<SseInvestigationEvent[]>([]);
  const [isStreaming, setIsStreaming] = useState<boolean>(false);
  const [sseError, setSseError] = useState<unknown>(null);
  const [freshInvestigation, setFreshInvestigation] = useState<InvestigationDetailResponse | null>(null);
  const sseAbortRef = useRef<AbortController | null>(null);

  useEffect(() => {
    setPatternIndex(null);
    setFocusedId(null);
    setLiveEvents([]);
    setIsStreaming(false);
    setFreshInvestigation(null);
    setSseError(null);
    return () => {
      sseAbortRef.current?.abort();
      sseAbortRef.current = null;
    };
  }, [dataset, recordId]);

  const caseQuery = useQuery({
    queryKey: ["case", dataset, recordId, hops],
    queryFn: ({ signal }) => fetchCaseDetail(dataset!, recordId, { hops, max_nodes: 120, top_k: 10 }, signal),
    enabled: Boolean(dataset && recordId),
  });

  // The dataset label is only requested when the user turns the research overlay on.
  const evalLabelQuery = useQuery({
    queryKey: ["evaluation-label", dataset, recordId],
    queryFn: ({ signal }) => fetchEvaluationLabel(dataset!, recordId, signal),
    enabled: researchOverlayEnabled && Boolean(dataset && recordId),
    retry: false,
  });

  // Run the agents, then replay their recorded steps over SSE.
  const runMutation = useMutation({
    mutationFn: async (mode: "auto" | "deterministic") => {
      sseAbortRef.current?.abort();
      const controller = new AbortController();
      sseAbortRef.current = controller;
      setLiveEvents([]);
      setSseError(null);
      const detail = await runInvestigation(dataset!, recordId, { mode, hops, max_nodes: 120 });
      if (controller.signal.aborted) return detail;
      setFreshInvestigation(detail);
      setIsStreaming(true);
      try {
        await streamInvestigationEvents(
          detail.investigation_id,
          (ev) => setLiveEvents((prev) => [...prev, ev]),
          controller.signal,
        );
      } catch (err) {
        if (!(err instanceof DOMException && err.name === "AbortError")) setSseError(err);
      } finally {
        if (sseAbortRef.current === controller) sseAbortRef.current = null;
        setIsStreaming(false);
      }
      return detail;
    },
    onSuccess: () => {
      for (const key of ["case", "investigations", "investigation-trace-detail", "reports", "sar-report"]) {
        void queryClient.invalidateQueries({ queryKey: [key] });
      }
    },
  });

  const caseData = caseQuery.data;
  const activeInv = freshInvestigation ?? caseData?.latest_investigation ?? null;
  const report = (activeInv?.final_report ?? null) as InvestigationReport | null;
  const claims = useMemo(
    () =>
      report
        ? [
            ...(report.summary_claims ?? []),
            ...(report.typology_claims ?? []),
            ...(report.next_step_claims ?? []),
          ]
        : [],
    [report],
  );

  if (!dataset || !recordId) {
    return (
      <EmptyState
        title="This address does not name a transaction"
        description="Open a transaction from Alerts or Investigations."
      />
    );
  }

  const busy = runMutation.isPending || isStreaming;
  const runButtons = (
    <div className="flex flex-wrap items-center gap-2">
      <button type="button" disabled={busy} onClick={() => runMutation.mutate("auto")} className="btn-primary">
        <Play className="h-4 w-4" />
        {runMutation.isPending ? "Running, up to 1 minute..." : activeInv ? "Run Again" : "Run Investigation"}
      </button>
      <button
        type="button"
        disabled={busy}
        onClick={() => runMutation.mutate("deterministic")}
        className="btn-light px-4 py-2.5 text-sm"
      >
        Run Without AI Model
      </button>
    </div>
  );
  const noInvestigation = (
    <div className="panel-card flex flex-col items-center gap-4 p-8 text-center">
      <div>
        <h2 className="font-semibold text-slate-900">No investigation yet</h2>
        <p className="mt-1 text-sm text-slate-600">Start one to get the agent steps and the report.</p>
      </div>
      {runButtons}
    </div>
  );

  return (
    <div className="space-y-5">
      <div className="flex flex-wrap items-start justify-between gap-4">
        <div className="flex min-w-0 items-start gap-4">
          <button type="button" onClick={() => navigate(-1)} className="btn-light mt-0.5 py-2">
            <ArrowLeft className="h-4 w-4" /> Back
          </button>
          <div className="min-w-0">
            <h1 className="break-words text-2xl font-bold tracking-tight text-slate-900">
              {activeInv ? `Investigation ${activeInv.investigation_id.slice(-12)}` : "Transaction"}
            </h1>
            <p className="text-sm text-slate-600" title={recordId}>
              {datasetName(dataset)} • Transaction {shortRecordId(recordId, 10, 8)}
              {activeInv && ` • ${formatDate(activeInv.created_at, true)}`}
            </p>
          </div>
        </div>
        {caseData && <RiskBadge tier={caseData.assessment.risk_tier} />}
      </div>

      {researchOverlayEnabled && (
        <div
          data-testid="research-audit-overlay-panel"
          className="space-y-2 rounded-xl border border-amber-200 bg-amber-50 p-4 text-sm text-amber-900"
        >
          <div className="flex items-center gap-2 font-semibold">
            <Eye className="h-4 w-4" /> Dataset label (research only)
          </div>
          {evalLabelQuery.isLoading ? (
            <p>Loading the label...</p>
          ) : evalLabelQuery.error ? (
            <ErrorAlert error={evalLabelQuery.error} titleFallback="The label is not available" />
          ) : evalLabelQuery.data ? (
            <p>
              Label: <strong>{evalLabelQuery.data.proxy_ground_truth}</strong> • Split: {evalLabelQuery.data.split} •
              Source: {evalLabelQuery.data.label_source}
            </p>
          ) : null}
        </div>
      )}

      <Tabs tabs={[...TABS]} active={tab} onChange={setTab} label="Investigation sections" />

      {requestedInv && activeInv && activeInv.investigation_id !== requestedInv && (
        <p className="rounded-lg border border-amber-200 bg-amber-50 p-3 text-sm text-amber-900">
          This page shows the latest investigation of this transaction. The older one is in{" "}
          <Link className="font-medium underline" to={`/reports?id=${encodeURIComponent(requestedInv)}`}>
            SAR Reports
          </Link>
          .
        </p>
      )}

      {Boolean(runMutation.error) && (
        <ErrorAlert error={runMutation.error} titleFallback="The investigation could not finish" />
      )}
      {Boolean(sseError) && <ErrorAlert error={sseError} titleFallback="The live steps could not be shown" />}

      {caseQuery.isLoading ? (
        <LoadingState label="Loading the transaction, its network and its explanation. This can take a few seconds." />
      ) : caseQuery.error ? (
        <ErrorAlert
          error={caseQuery.error}
          titleFallback="The transaction could not be loaded"
          onRetry={() => void caseQuery.refetch()}
        />
      ) : !caseData ? null : (
        <>
          {tab === "summary" && (
            <div className="space-y-5">
              <div className="grid grid-cols-1 gap-5 lg:grid-cols-2">
                <section className="panel-card p-5">
                  <h2 className="font-semibold text-slate-900">Risk Score</h2>
                  <div className="mt-3 flex flex-wrap items-center justify-between gap-4">
                    <div>
                      <div className="text-4xl font-bold tabular-nums text-slate-900">
                        {caseData.assessment.risk_score.toFixed(1)}
                        <span className="text-lg font-medium text-slate-600"> / 100</span>
                      </div>
                      <div className="mt-2">
                        <RiskBadge tier={caseData.assessment.risk_tier} />
                      </div>
                    </div>
                    <ScoreGauge score={caseData.assessment.risk_score} tier={caseData.assessment.risk_tier} />
                  </div>
                  <p className="mt-4 border-t border-slate-100 pt-3 text-sm text-slate-600">
                    The model gives this score to rank cases. It is not the chance that laundering took place.
                  </p>
                </section>

                <section className="panel-card p-5">
                  <h2 className="font-semibold text-slate-900">Key Findings</h2>
                  <ul className="mt-4 space-y-3 text-sm text-slate-800">
                    {keyFindings(caseData, activeInv).map((text) => (
                      <li key={text} className="flex items-start gap-2.5">
                        <CheckCircle2 className="h-5 w-5 shrink-0 text-emerald-600" aria-hidden />
                        {text}
                      </li>
                    ))}
                  </ul>
                </section>
              </div>

              {activeInv && report ? (
                <section className="panel-card p-5 text-sm">
                  <div className="flex flex-wrap items-center justify-between gap-3">
                    <h2 className="text-base font-semibold text-slate-900">Investigation Overview</h2>
                    <span className="flex items-center gap-2 text-slate-600">
                      Suggested action <ActionPill action={activeInv.recommended_action} />
                    </span>
                  </div>
                  <p className="mt-3 leading-relaxed text-slate-800">{report.executive_summary}</p>
                  <div className="mt-4 flex flex-wrap gap-2">
                    <button type="button" onClick={() => setTab("report")} className="btn-light px-4 py-2 text-sm">
                      Read the report
                    </button>
                    {runButtons}
                  </div>
                </section>
              ) : (
                noInvestigation
              )}

              <section className="panel-card p-5">
                <h2 className="font-semibold text-slate-900">Transaction</h2>
                <dl className="mt-3 grid grid-cols-1 gap-4 text-sm sm:grid-cols-2 lg:grid-cols-4">
                  {[
                    ["Description", caseData.assessment.entity_focus_label],
                    [
                      "Time step",
                      `${caseData.assessment.temporal_index} of ${dataset === "paysim" ? "743 hours" : "49"}`,
                    ],
                    ["Model output after calibration", caseData.assessment.calibrated_probability.toFixed(4)],
                    ["Model", caseData.assessment.model_run_id],
                  ].map(([label, value]) => (
                    <div key={label} className="min-w-0">
                      <dt className="text-slate-600">{label}</dt>
                      <dd className="break-words font-medium text-slate-900">{value}</dd>
                    </div>
                  ))}
                </dl>
                <p className="mt-4 text-xs text-slate-600">{caseData.assessment.label_semantics_disclaimer}</p>
              </section>
            </div>
          )}

          {tab === "network" && (
            <div className="space-y-5">
              <GraphExplorer
                subgraph={caseData.assessment.subgraph}
                patterns={caseData.pattern_report.patterns_detected}
                hopDepth={hops}
                onHopDepthChange={setHops}
                highlightedPatternIndex={patternIndex}
                onSelectPatternIndex={setPatternIndex}
                focusedRecordId={focusedId}
              />
              <section className="panel-card p-5">
                <h2 className="font-semibold text-slate-900">Patterns Found</h2>
                {caseData.pattern_report.patterns_detected.length === 0 ? (
                  <p className="mt-2 text-sm text-slate-600">No known pattern in this network.</p>
                ) : (
                  <ul className="mt-3 grid grid-cols-1 gap-3 md:grid-cols-2">
                    {caseData.pattern_report.patterns_detected.map((p, index) => (
                      <li key={`${p.pattern_type}-${index}`}>
                        <button
                          type="button"
                          aria-pressed={patternIndex === index}
                          onClick={() => setPatternIndex(patternIndex === index ? null : index)}
                          className={`h-full w-full rounded-lg border p-3 text-left text-sm ${
                            patternIndex === index
                              ? "border-violet-400 bg-violet-50"
                              : "border-slate-200 hover:border-brand-500"
                          }`}
                        >
                          <span className="flex justify-between gap-3 font-medium text-slate-900">
                            {patternName(p.pattern_type)}
                            <span className="text-slate-600">rule strength {(p.rule_strength * 100).toFixed(0)}%</span>
                          </span>
                          <span className="mt-1 block text-slate-600">{p.evidence_details}</span>
                        </button>
                      </li>
                    ))}
                  </ul>
                )}
              </section>
            </div>
          )}

          {tab === "explain" && (
            <div className="grid grid-cols-1 gap-5 xl:grid-cols-12">
              <div className="xl:col-span-7">
                <ShapWaterfallChart
                  attributions={caseData.assessment.top_attributions}
                  baseValue={caseData.assessment.shap_base_value}
                  calibratedProbability={caseData.assessment.calibrated_probability}
                  datasetId={dataset}
                />
              </div>
              <div className="xl:col-span-5">
                <FeatureGroupBreakdown
                  attributions={caseData.assessment.top_attributions}
                  graphContributionRatio={caseData.assessment.graph_contribution_ratio}
                />
              </div>
            </div>
          )}

          {tab === "agents" &&
            (!activeInv ? (
              noInvestigation
            ) : (
              <div className="space-y-5">
                <div className="grid grid-cols-1 items-start gap-5 xl:grid-cols-2">
                  <AgentTimeline
                    traces={activeInv.traces}
                    liveEvents={liveEvents}
                    isStreaming={isStreaming}
                    executionMode={activeInv.execution_mode}
                    patternAnalysis={activeInv.pattern_analysis}
                  />
                  <ReActStepsPanel
                    analysis={activeInv.pattern_analysis}
                    fallbackReason={activeInv.pattern_agent_fallback_reason}
                  />
                </div>
                {runButtons}
              </div>
            ))}

          {tab === "report" &&
            (!activeInv || !report ? (
              noInvestigation
            ) : (
              <div className="space-y-5">
                <div className="flex flex-wrap items-center justify-between gap-3">
                  <div className="flex flex-wrap items-center gap-3 text-sm text-slate-600">
                    <ActionPill action={activeInv.recommended_action} />
                    <span>report source: {activeInv.execution_mode}</span>
                    <Link
                      to={`/reports?id=${encodeURIComponent(activeInv.investigation_id)}`}
                      className="inline-flex items-center gap-1 font-medium text-brand-600 hover:underline"
                    >
                      <FileText className="h-4 w-4" /> Full SAR report
                    </Link>
                  </div>
                  <SarExportButtons investigationId={activeInv.investigation_id} compact />
                </div>

                <div className="grid grid-cols-1 items-start gap-5 xl:grid-cols-2">
                  <section className="panel-card space-y-4 p-5 text-sm">
                    <h2 className="text-base font-semibold text-slate-900">Official Report</h2>
                    <p className="leading-relaxed text-slate-800">{report.executive_summary}</p>
                    {report.typology_mapping?.length > 0 && (
                      <div>
                        <h3 className="font-semibold text-slate-900">AML rules that apply</h3>
                        <ul className="mt-1 space-y-2">
                          {report.typology_mapping.map((t) => (
                            <li key={t.typology_id} className="text-slate-700">
                              <strong className="font-medium text-slate-900">{t.typology_label}:</strong> {t.rationale}
                            </li>
                          ))}
                        </ul>
                      </div>
                    )}
                    {report.benign_alternatives?.length > 0 && (
                      <div>
                        <h3 className="font-semibold text-slate-900">Possible normal explanations</h3>
                        <ul className="mt-1 list-disc space-y-1 pl-5 text-slate-700">
                          {report.benign_alternatives.map((b) => (
                            <li key={b}>{b}</li>
                          ))}
                        </ul>
                      </div>
                    )}
                    <p className="flex items-start gap-2 border-t border-slate-100 pt-3 text-slate-600">
                      <ShieldAlert className="mt-0.5 h-4 w-4 shrink-0 text-amber-600" aria-hidden />
                      {report.limitations_and_uncertainty}
                    </p>
                  </section>

                  <DispositionPanel
                    investigationId={activeInv.investigation_id}
                    initialDisposition={activeInv.analyst_disposition}
                    initialNotes={activeInv.analyst_notes}
                    updatedAt={activeInv.updated_at}
                  />
                </div>

                <section className="panel-card p-5">
                  <h2 className="mb-3 font-semibold text-slate-900">Evidence Behind Each Claim</h2>
                  <EvidenceGroundingBadge
                    verified={activeInv.grounding_verified}
                    warnings={activeInv.grounding_warnings}
                    claims={claims}
                    onSelectEvidence={(ref) => {
                      setFocusedId(ref.record_id);
                      setTab("network");
                    }}
                  />
                </section>

                <NarrativePanel narrative={activeInv.narrative} />
              </div>
            ))}
        </>
      )}
    </div>
  );
}
