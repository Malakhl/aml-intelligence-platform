import React, { useEffect, useMemo, useRef, useState } from "react";
import { Link, useNavigate, useParams } from "react-router-dom";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import {
  Bot,
  Eye,
  FileText,
  Play,
  Radar,
  Search,
  ShieldAlert,
  Sparkles,
} from "lucide-react";
import {
  analyzeRecord,
  fetchAlerts,
  fetchCaseDetail,
  fetchEvaluationLabel,
  runInvestigation,
  streamInvestigationEvents,
} from "../api/client";
import { EmptyState, ErrorAlert, LoadingState } from "../components/common/ErrorAlert";
import { OntologyPill, RiskBadge, shortRecordId } from "../components/common/RiskBadge";
import { GraphExplorer } from "../components/graph/GraphExplorer";
import { AgentTimeline } from "../components/investigation/AgentTimeline";
import { DispositionPanel } from "../components/investigation/DispositionPanel";
import { EvidenceGroundingBadge } from "../components/investigation/EvidenceGroundingBadge";
import { NarrativePanel } from "../components/investigation/NarrativePanel";
import { SarExportButtons } from "../components/reports/SarExportButtons";
import { FeatureGroupBreakdown } from "../components/xai/FeatureGroupBreakdown";
import { ShapWaterfallChart } from "../components/xai/ShapWaterfallChart";
import { useAmlContext } from "../context/AmlContext";
import type {
  DatasetId,
  EvidenceReference,
  InvestigationDetailResponse,
  InvestigationReport,
  SseInvestigationEvent,
} from "../types/aml";

export function CaseWorkbenchPage(): React.ReactElement {
  const params = useParams<{ dataset?: string; recordId?: string }>();
  const navigate = useNavigate();
  const queryClient = useQueryClient();
  const { datasetId, setDatasetId, researchOverlayEnabled } = useAmlContext();

  const routeDataset: DatasetId | null =
    params.dataset === "paysim" || params.dataset === "elliptic" ? params.dataset : null;
  const routeRecordId = params.recordId ? decodeURIComponent(params.recordId) : null;

  useEffect(() => {
    if (routeDataset && routeDataset !== datasetId) {
      setDatasetId(routeDataset);
    }
  }, [routeDataset]);

  const effectiveDataset: DatasetId = routeDataset ?? datasetId;

  // On /explorer without an explicit :recordId, discover the top-scoring alert for the active dataset
  const topAlertPickerQuery = useQuery({
    queryKey: ["alerts", "workbench-default", effectiveDataset],
    queryFn: ({ signal }) =>
      fetchAlerts(
        {
          dataset_id: effectiveDataset,
          page: 1,
          page_size: 5,
          sort_by: "risk_score",
          sort_order: "desc",
        },
        signal,
      ),
    enabled: !routeRecordId,
  });

  const activeRecordId = routeRecordId ?? topAlertPickerQuery.data?.items[0]?.record_id ?? null;

  const [hops, setHops] = useState<number>(2);
  const [lookupInput, setLookupInput] = useState<string>("");
  const [highlightedPatternIndex, setHighlightedPatternIndex] = useState<number | null>(null);
  const [focusedEntityId, setFocusedEntityId] = useState<string | null>(null);
  const [liveEvents, setLiveEvents] = useState<SseInvestigationEvent[]>([]);
  const [isStreaming, setIsStreaming] = useState<boolean>(false);
  const [sseError, setSseError] = useState<unknown>(null);
  const [freshInvestigation, setFreshInvestigation] = useState<InvestigationDetailResponse | null>(null);
  const sseAbortRef = useRef<AbortController | null>(null);

  useEffect(() => {
    sseAbortRef.current?.abort();
    sseAbortRef.current = null;
    setHighlightedPatternIndex(null);
    setFocusedEntityId(null);
    setLiveEvents([]);
    setIsStreaming(false);
    setFreshInvestigation(null);
    setSseError(null);
  }, [effectiveDataset, activeRecordId]);

  useEffect(() => {
    return () => {
      sseAbortRef.current?.abort();
      sseAbortRef.current = null;
    };
  }, []);

  const caseQuery = useQuery({
    queryKey: ["case", effectiveDataset, activeRecordId, hops],
    queryFn: ({ signal }) =>
      fetchCaseDetail(effectiveDataset, activeRecordId!, { hops, max_nodes: 120, top_k: 10 }, signal),
    enabled: Boolean(activeRecordId),
  });

  // Quick real-time rescore test via POST /api/v1/analyze when user submits explicit record ID
  const analyzeMutation = useMutation({
    mutationFn: (recordId: string) =>
      analyzeRecord({
        dataset_id: effectiveDataset,
        record_id: recordId,
        hops,
      }),
    onSuccess: (assessment) => {
      navigate(`/cases/${assessment.dataset_id}/${encodeURIComponent(assessment.record_id)}`);
    },
  });

  // Research Audit Overlay (blind by default; ONLY queried when user explicitly flips toggle ON)
  const evalLabelQuery = useQuery({
    queryKey: ["evaluation-label", effectiveDataset, activeRecordId],
    queryFn: ({ signal }) => fetchEvaluationLabel(effectiveDataset, activeRecordId!, signal),
    enabled: researchOverlayEnabled && Boolean(activeRecordId),
    retry: false,
  });

  // Run the 4-agent investigation, then replay its recorded steps over SSE
  const runInvMutation = useMutation({
    mutationFn: async (mode: "auto" | "deterministic") => {
      sseAbortRef.current?.abort();
      const controller = new AbortController();
      sseAbortRef.current = controller;

      setLiveEvents([]);
      setSseError(null);
      const detail = await runInvestigation(effectiveDataset, activeRecordId!, {
        mode,
        hops,
        max_nodes: 120,
      });
      if (controller.signal.aborted) {
        return detail;
      }
      setFreshInvestigation(detail);
      setIsStreaming(true);
      try {
        await streamInvestigationEvents(
          detail.investigation_id,
          (ev) => {
            setLiveEvents((prev) => [...prev, ev]);
          },
          controller.signal,
        );
      } catch (err) {
        if (!(err instanceof DOMException && err.name === "AbortError")) {
          setSseError(err);
        }
      } finally {
        if (sseAbortRef.current === controller) {
          sseAbortRef.current = null;
        }
        setIsStreaming(false);
      }
      return detail;
    },
    onSuccess: () => {
      void queryClient.invalidateQueries({ queryKey: ["case", effectiveDataset, activeRecordId] });
      void queryClient.invalidateQueries({ queryKey: ["investigations"] });
      void queryClient.invalidateQueries({ queryKey: ["investigation-trace-detail"] });
      void queryClient.invalidateQueries({ queryKey: ["reports"] });
      void queryClient.invalidateQueries({ queryKey: ["sar-report"] });
    },
  });

  const caseData = caseQuery.data;
  const activeInv = freshInvestigation ?? caseData?.latest_investigation ?? null;
  const parsedReport = (activeInv?.final_report ?? null) as InvestigationReport | null;

  const allClaims = useMemo(() => {
    if (!parsedReport) return [];
    return [
      ...(parsedReport.summary_claims ?? []),
      ...(parsedReport.typology_claims ?? []),
      ...(parsedReport.next_step_claims ?? []),
    ];
  }, [parsedReport]);

  const handleSelectEvidence = (ref: EvidenceReference): void => {
    setFocusedEntityId(ref.record_id);
  };

  if (!activeRecordId && topAlertPickerQuery.isLoading) {
    return <LoadingState label={`Selecting highest-risk ${effectiveDataset} case...`} />;
  }

  if (!activeRecordId) {
    return (
      <EmptyState
        title={`No scored alerts found for ${effectiveDataset}`}
        description="Run ingestion, training, and batch scoring first or switch dataset context."
      />
    );
  }

  return (
    <div className="space-y-6">
      {/* Record Jump Bar (`POST /api/v1/analyze`) */}
      <div className="panel-card p-3 flex flex-wrap items-center justify-between gap-3 text-xs">
        <div className="flex flex-wrap items-center gap-2">
          <span className="font-semibold text-slate-300">Direct Case Lookup:</span>
          {routeDataset && routeDataset !== datasetId && (
            <button
              type="button"
              onClick={() => navigate("/explorer")}
              className="rounded border border-amber-500/40 bg-amber-950/50 px-2.5 py-1 text-amber-200 hover:bg-amber-900/50"
            >
              Jump to top {datasetId} alert
            </button>
          )}
        </div>

        <form
          className="flex flex-wrap items-center gap-2"
          onSubmit={(e) => {
            e.preventDefault();
            if (lookupInput.trim()) {
              analyzeMutation.mutate(lookupInput.trim());
            }
          }}
        >
          <div className="relative">
            <Search className="pointer-events-none absolute left-2.5 top-2 h-3.5 w-3.5 text-slate-500" />
            <input
              type="text"
              value={lookupInput}
              onChange={(e) => setLookupInput(e.target.value)}
              placeholder={`Enter ${effectiveDataset} record_id...`}
              className="w-64 rounded-lg border border-slate-700 bg-navy-950 py-1.5 pl-8 pr-3 font-mono text-xs text-slate-100 placeholder:text-slate-500 focus:border-sky-500 focus:outline-none"
            />
          </div>
          <button
            type="submit"
            disabled={analyzeMutation.isPending}
            className="rounded-lg bg-slate-800 border border-slate-600 px-3 py-1.5 font-medium text-slate-100 hover:bg-slate-700 disabled:opacity-50"
          >
            {analyzeMutation.isPending ? "Analyzing..." : "Analyze & Open"}
          </button>
        </form>
      </div>

      {Boolean(analyzeMutation.error) && (
        <ErrorAlert error={analyzeMutation.error} titleFallback="Analyze Endpoint Error" />
      )}

      {caseQuery.isLoading ? (
        <LoadingState label="Extracting k-hop causal subgraph, TreeSHAP explanation, and graph patterns..." />
      ) : caseQuery.error ? (
        <ErrorAlert
          error={caseQuery.error}
          titleFallback="Failed to Load Forensic Case"
          onRetry={() => void caseQuery.refetch()}
        />
      ) : !caseData ? null : (
        <>
          {/* Case Identity & Calibrated Score Header */}
          <div className="panel-card p-5 space-y-4">
            <div className="flex flex-wrap items-start justify-between gap-4">
              <div className="space-y-1.5">
                <div className="flex flex-wrap items-center gap-2.5">
                  <h1 className="text-lg font-bold text-white">
                    {caseData.assessment.entity_focus_label}
                  </h1>
                  <RiskBadge
                    tier={caseData.assessment.risk_tier}
                    score={caseData.assessment.risk_score}
                  />
                  <OntologyPill ontology={caseData.assessment.graph_ontology} />
                </div>
                <div className="font-mono text-xs text-slate-400 break-all">
                  record_id: <span className="text-slate-200">{caseData.record_id}</span>
                </div>
              </div>

              <div className="grid grid-cols-3 gap-4 rounded-lg border border-slate-800 bg-navy-950/90 px-4 py-2.5 text-xs">
                <div>
                  <div className="text-slate-400">Calibrated Prob</div>
                  <div className="font-mono text-sm font-bold text-sky-300">
                    {(caseData.assessment.calibrated_probability * 100).toFixed(2)}%
                  </div>
                </div>
                <div>
                  <div className="text-slate-400">Raw Prob</div>
                  <div className="font-mono text-sm font-semibold text-slate-200">
                    {(caseData.assessment.raw_probability * 100).toFixed(2)}%
                  </div>
                </div>
                <div>
                  <div className="text-slate-400">
                    {effectiveDataset === "paysim" ? "Step (1-743)" : "Time Step (1-49)"}
                  </div>
                  <div className="font-mono text-sm font-semibold text-slate-100">
                    t={caseData.assessment.temporal_index}
                  </div>
                </div>
              </div>
            </div>

            <div className="text-xs text-slate-400 flex flex-wrap items-center justify-between gap-2 border-t border-slate-800/80 pt-3">
              <span>Model Run: <code className="font-mono text-slate-300">{caseData.assessment.model_run_id}</code></span>
              <span className="text-amber-200/90">{caseData.assessment.label_semantics_disclaimer}</span>
            </div>

            {/* Strictly Isolated Research Audit Overlay (ONLY displayed when user explicitly toggles ON) */}
            {researchOverlayEnabled && (
              <div
                data-testid="research-audit-overlay-panel"
                className="rounded-lg border border-amber-500/40 bg-amber-950/30 p-3 text-xs space-y-2"
              >
                <div className="flex items-center gap-2 font-semibold text-amber-200">
                  <Eye className="h-4 w-4 text-amber-400" />
                  <span>Research Audit Ground-Truth Overlay (/api/v1/evaluation/labels)</span>
                </div>
                {evalLabelQuery.isLoading ? (
                  <p className="text-slate-300">Querying isolated evaluation audit repository...</p>
                ) : evalLabelQuery.error ? (
                  <ErrorAlert
                    error={evalLabelQuery.error}
                    titleFallback="Evaluation Label Endpoint Gated"
                  />
                ) : evalLabelQuery.data ? (
                  <div className="flex flex-wrap gap-4 font-mono text-amber-100">
                    <span>proxy_ground_truth: <strong>{evalLabelQuery.data.proxy_ground_truth}</strong></span>
                    <span>split: {evalLabelQuery.data.split}</span>
                    <span>source: {evalLabelQuery.data.label_source}</span>
                  </div>
                ) : null}
              </div>
            )}
          </div>

          {/* Interactive Ontology-Isolated Cytoscape Graph Explorer */}
          <GraphExplorer
            subgraph={caseData.assessment.subgraph}
            patterns={caseData.pattern_report.patterns_detected}
            hopDepth={hops}
            onHopDepthChange={(next) => setHops(next)}
            highlightedPatternIndex={highlightedPatternIndex}
            onSelectPatternIndex={setHighlightedPatternIndex}
            focusedRecordId={focusedEntityId}
          />

          {/* XAI Panel: Local TreeSHAP Waterfall + Tabular vs Graph Contribution */}
          <div className="grid grid-cols-1 xl:grid-cols-12 gap-6">
            <div className="xl:col-span-7">
              <ShapWaterfallChart
                attributions={caseData.assessment.top_attributions}
                baseValue={caseData.assessment.shap_base_value}
                calibratedProbability={caseData.assessment.calibrated_probability}
                datasetId={effectiveDataset}
              />
            </div>
            <div className="xl:col-span-5 space-y-6">
              <FeatureGroupBreakdown
                attributions={caseData.assessment.top_attributions}
                graphContributionRatio={caseData.assessment.graph_contribution_ratio}
              />

              {/* Compact Pattern Detection Summary Card */}
              <div className="panel-card p-4 space-y-3 text-xs">
                <div className="flex items-center justify-between">
                  <div className="flex items-center gap-2 font-semibold text-white">
                    <Radar className="h-4 w-4 text-amber-400" />
                    <span>Detected Graph Patterns ({caseData.pattern_report.patterns_detected.length})</span>
                  </div>
                  <Link to="/patterns" className="text-sky-400 hover:text-sky-300">
                    Pattern Explorer →
                  </Link>
                </div>
                {caseData.pattern_report.patterns_detected.length === 0 ? (
                  <p className="text-slate-400">No bounded graph pattern thresholds fired in this neighborhood.</p>
                ) : (
                  <div className="space-y-2">
                    {caseData.pattern_report.patterns_detected.slice(0, 4).map((pat, idx) => (
                      <button
                        key={`${pat.pattern_type}-${idx}`}
                        type="button"
                        onClick={() =>
                          setHighlightedPatternIndex((prev) => (prev === idx ? null : idx))
                        }
                        className={`w-full text-left rounded-lg border p-2.5 transition-colors ${
                          highlightedPatternIndex === idx
                            ? "border-rose-500/60 bg-rose-950/40"
                            : "border-slate-800 bg-navy-950/70 hover:border-slate-600"
                        }`}
                      >
                        <div className="flex items-center justify-between font-mono">
                          <span className="font-semibold text-amber-200">{pat.pattern_type}</span>
                          <span className="text-rose-300">{(pat.rule_strength * 100).toFixed(0)}% strength</span>
                        </div>
                        <p className="mt-1 text-slate-300 line-clamp-2">{pat.evidence_details}</p>
                      </button>
                    ))}
                  </div>
                )}
              </div>
            </div>
          </div>

          {/* 4-Agent LangGraph Investigation Execution & Verification Console */}
          <div className="panel-card p-5 space-y-5">
            <div className="flex flex-wrap items-center justify-between gap-3 border-b border-slate-800 pb-4">
              <div>
                <div className="flex items-center gap-2">
                  <Bot className="h-5 w-5 text-sky-400" />
                  <h2 className="text-base font-bold text-white">
                    Multi-Agent LangGraph Investigation &amp; SAR Preparation
                  </h2>
                </div>
                <p className="text-xs text-slate-400">
                  Closed-world evidence proposition verifier + sentence-claim binding + recorded agent steps
                </p>
              </div>

              <div className="flex flex-wrap items-center gap-2">
                <button
                  type="button"
                  disabled={runInvMutation.isPending || isStreaming}
                  onClick={() => runInvMutation.mutate("auto")}
                  className="inline-flex items-center gap-1.5 rounded-lg bg-sky-600 px-3.5 py-2 text-xs font-semibold text-white hover:bg-sky-500 disabled:opacity-50"
                >
                  <Sparkles className="h-3.5 w-3.5" />
                  <span>
                    {runInvMutation.isPending ? "Running Agents (up to 1 min)..." : "Run Investigation (Auto)"}
                  </span>
                </button>
                <button
                  type="button"
                  disabled={runInvMutation.isPending || isStreaming}
                  onClick={() => runInvMutation.mutate("deterministic")}
                  className="inline-flex items-center gap-1.5 rounded-lg border border-slate-700 bg-navy-950 px-3 py-2 text-xs font-medium text-slate-200 hover:border-slate-500 disabled:opacity-50"
                >
                  <Play className="h-3.5 w-3.5 text-emerald-400" />
                  <span>Run Deterministic Verified Mode</span>
                </button>
              </div>
            </div>

            {Boolean(runInvMutation.error) && (
              <ErrorAlert error={runInvMutation.error} titleFallback="Investigation Run Error" />
            )}
            {Boolean(sseError) && <ErrorAlert error={sseError} titleFallback="SSE Stream Error" />}

            <AgentTimeline
              traces={activeInv?.traces ?? []}
              liveEvents={liveEvents}
              isStreaming={isStreaming}
              executionMode={activeInv?.execution_mode}
            />

            {activeInv && parsedReport && (
              <div className="space-y-5">
                {/* Export Bar & Meta */}
                <div className="flex flex-wrap items-center justify-between gap-3 rounded-lg border border-slate-800 bg-navy-950/70 p-3 text-xs">
                  <div className="flex flex-wrap items-center gap-3 font-mono">
                    <span className="text-slate-300">
                      ID: <strong className="text-sky-300">{activeInv.investigation_id}</strong>
                    </span>
                    <span className="text-slate-400">
                      Recommended: <strong className="text-amber-300">{activeInv.recommended_action}</strong>
                    </span>
                    <Link
                      to="/reports"
                      className="inline-flex items-center gap-1 text-sky-400 hover:text-sky-300 font-sans"
                    >
                      <FileText className="h-3.5 w-3.5" /> Full SAR Preview
                    </Link>
                  </div>
                  <SarExportButtons investigationId={activeInv.investigation_id} compact />
                </div>

                <div className="grid grid-cols-1 xl:grid-cols-12 gap-6">
                  {/* Verified Grounded Claims */}
                  <div className="xl:col-span-6 space-y-3">
                    <h3 className="text-sm font-semibold text-white">
                      Verified Evidence Propositions ({shortRecordId(activeInv.investigation_id, 12, 6)})
                    </h3>
                    <EvidenceGroundingBadge
                      verified={activeInv.grounding_verified}
                      warnings={activeInv.grounding_warnings}
                      claims={allClaims}
                      onSelectEvidence={handleSelectEvidence}
                    />
                  </div>

                  {/* Compiled Narrative + Disposition Sign-Off */}
                  <div className="xl:col-span-6 space-y-4 text-xs">
                    <div className="panel-card p-4 space-y-3 bg-navy-950/70">
                      <h3 className="text-sm font-semibold text-white">
                        Compiled Investigative Narrative (Sentence-Claim Bound)
                      </h3>
                      <p className="text-slate-200 leading-relaxed">{parsedReport.executive_summary}</p>

                      {parsedReport.typology_mapping?.length > 0 && (
                        <div className="space-y-1.5 border-t border-slate-800 pt-2">
                          <div className="font-semibold text-slate-300">Typology Mapping:</div>
                          {parsedReport.typology_mapping.map((t) => (
                            <div key={t.typology_id} className="rounded border border-slate-800 bg-navy-900 p-2">
                              <span className="font-mono text-amber-300 font-semibold">{t.typology_label}:</span>{" "}
                              <span className="text-slate-300">{t.rationale}</span>
                            </div>
                          ))}
                        </div>
                      )}

                      {parsedReport.benign_alternatives?.length > 0 && (
                        <div className="space-y-1 border-t border-slate-800 pt-2">
                          <div className="font-semibold text-slate-300">Benign Alternative Hypotheses Considered:</div>
                          <ul className="list-disc pl-4 text-slate-400 space-y-0.5">
                            {parsedReport.benign_alternatives.map((b, i) => (
                              <li key={i}>{b}</li>
                            ))}
                          </ul>
                        </div>
                      )}

                      <div className="flex items-start gap-1.5 border-t border-slate-800 pt-2 text-[11px] text-amber-200/90">
                        <ShieldAlert className="h-3.5 w-3.5 shrink-0 text-amber-400 mt-0.5" />
                        <span>{parsedReport.limitations_and_uncertainty}</span>
                      </div>
                    </div>

                    <DispositionPanel
                      investigationId={activeInv.investigation_id}
                      initialDisposition={activeInv.analyst_disposition}
                      initialNotes={activeInv.analyst_notes}
                      updatedAt={activeInv.updated_at}
                    />
                  </div>
                </div>

                <NarrativePanel narrative={activeInv.narrative} />
              </div>
            )}
          </div>
        </>
      )}
    </div>
  );
}
