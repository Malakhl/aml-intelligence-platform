import React from "react";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { cleanup, render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { MemoryRouter } from "react-router-dom";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { AppRoutes } from "../App";
import {
  fetchCaseDetail,
  setRuntimeApiKey,
  streamInvestigationEvents,
} from "../api/client";
import { OverviewPage } from "../pages/OverviewPage";
import { ErrorAlert } from "../components/common/ErrorAlert";
import { GraphExplorer } from "../components/graph/GraphExplorer";
import { AgentTimeline } from "../components/investigation/AgentTimeline";
import { DispositionPanel } from "../components/investigation/DispositionPanel";
import { EvidenceGroundingBadge } from "../components/investigation/EvidenceGroundingBadge";
import { SarExportButtons } from "../components/reports/SarExportButtons";
import { ShapWaterfallChart } from "../components/xai/ShapWaterfallChart";
import { AmlProvider } from "../context/AmlContext";
import { AlertsPage } from "../pages/AlertsPage";
import { InvestigationsPage } from "../pages/InvestigationsPage";
import { ReportsPage } from "../pages/ReportsPage";
import type {
  EllipticTxGraphPayload,
  PaySimAccountGraphPayload,
  ShapFeatureAttribution,
  StructuredSarReport,
} from "../types/aml";

function renderWithProviders(
  ui: React.ReactElement,
  {
    initialRoute = "/",
    initialDataset = "paysim" as const,
  }: { initialRoute?: string; initialDataset?: "paysim" | "elliptic" } = {},
) {
  const client = new QueryClient({
    defaultOptions: {
      queries: { retry: false },
      mutations: { retry: false },
    },
  });

  return render(
    <QueryClientProvider client={client}>
      <AmlProvider initialDataset={initialDataset}>
        <MemoryRouter initialEntries={[initialRoute]}>{ui}</MemoryRouter>
      </AmlProvider>
    </QueryClientProvider>,
  );
}

function jsonResponse(data: unknown, status = 200, headers: Record<string, string> = {}): Response {
  return new Response(JSON.stringify(data), {
    status,
    headers: {
      "Content-Type": "application/json",
      ...headers,
    },
  });
}

const PAYSIM_GRAPH: PaySimAccountGraphPayload = {
  graph_ontology: "account_transfer_network",
  focal_record_id: `ps_${"a".repeat(64)}_0000001_${"0".repeat(16)}`,
  hop_depth: 2,
  truncated: false,
  nodes: [
    {
      node_kind: "account",
      account_id: "C1001",
      account_prefix: "C",
      in_degree_window: 1,
      out_degree_window: 3,
      total_sent_window: 120000,
      total_received_window: 1000,
    },
    {
      node_kind: "account",
      account_id: "M9002",
      account_prefix: "M",
      in_degree_window: 2,
      out_degree_window: 0,
      total_sent_window: 0,
      total_received_window: 85000,
    },
  ],
  edges: [
    {
      edge_kind: "money_transfer",
      record_id: `ps_${"a".repeat(64)}_0000001_${"0".repeat(16)}`,
      source_row_index: 1,
      file_sha256: "a".repeat(64),
      source_account: "C1001",
      target_account: "M9002",
      step: 615,
      tx_type: "TRANSFER",
      amount: 85000,
      is_focal_record: true,
    },
  ],
};

const ELLIPTIC_GRAPH: EllipticTxGraphPayload = {
  graph_ontology: "transaction_dependency_graph",
  focal_record_id: "tx_elliptic_9001",
  hop_depth: 2,
  truncated: false,
  nodes: [
    {
      node_kind: "bitcoin_transaction",
      tx_id: "tx_elliptic_9001",
      time_step: 43,
      label_at_evaluation: "masked_for_inference",
      in_degree: 2,
      out_degree: 3,
      local_pagerank: 0.0124,
      is_focal_record: true,
    },
    {
      node_kind: "bitcoin_transaction",
      tx_id: "tx_elliptic_9002",
      time_step: 43,
      label_at_evaluation: "masked_for_inference",
      in_degree: 1,
      out_degree: 0,
      local_pagerank: 0.0051,
      is_focal_record: false,
    },
  ],
  edges: [
    {
      edge_kind: "transaction_dependency",
      edge_id: "tx_elliptic_9001->tx_elliptic_9002",
      source_tx_id: "tx_elliptic_9001",
      target_tx_id: "tx_elliptic_9002",
      source_time_step: 43,
      target_time_step: 43,
      is_cross_step: false,
    },
  ],
};

const SAMPLE_SAR: StructuredSarReport = {
  case_file: {
    explanation: {
      source: "recomputed",
      source_note: "Written from evidence computed again.",
      paragraphs: [{ title: "Graph Context", text: "The transaction had 2 incoming links." }],
      evidence: [],
    },
    export_check: { passed: true, stored_as_verified: true, issues: [] },
    key_tables: [
      { title: "Key transfers", columns: ["From", "Amount"], rows: [["C_origin", "181.00"]], total_rows: 7 },
    ],
    information_not_in_dataset: ["Customer identity"],
    review_checklist: ["Collect the missing information."],
  },
  header: {
    report_id: "sar_inv_test_001",
    investigation_id: "inv_test_001",
    report_generated_at: "2026-12-05T00:00:00Z",
    investigation_created_at: "2026-12-05T00:00:00Z",
    investigation_updated_at: "2026-12-05T00:00:00Z",
    dataset_id: "elliptic",
    graph_ontology: "transaction_dependency_graph",
    temporal_index: 43,
    temporal_unit: "time_step",
    model_run_id: "el_xgb_01",
    execution_mode: "deterministic_fallback",
    investigation_status: "COMPLETED",
  },
  raw_quantitative_evidence: {
    identifiers: {
      focal_record_id: "tx_elliptic_9001",
      entity_focus_label: "Bitcoin Tx tx_elliptic_9001 @ step 43",
      account_ids: [],
      transaction_ids: ["tx_elliptic_9001"],
      transfer_record_ids: [],
      flow_edge_ids: ["tx_elliptic_9001->tx_elliptic_9002"],
    },
    focal_entity_details: {
      record_kind: "transaction_node",
      details: { tx_id: "tx_elliptic_9001", time_step: 43 },
    },
    detected_graph_patterns: [],
    pattern_counts: {},
    subgraph_summary: {
      hop_depth: 2,
      truncated: false,
      node_count: 2,
      edge_count: 1,
      sample_nodes: [],
      sample_edges: [],
    },
    risk_scoring: {
      raw_probability: 0.91,
      calibrated_probability: 0.89,
      risk_score: 89.0,
      risk_tier: "CRITICAL",
      recommended_action: "ESCALATE_STR_REVIEW",
    },
    shap_explanation: {
      shap_base_value: 0.02,
      graph_contribution_ratio: 0.14,
      top_attributions: [
        {
          feature_name: "feat_2",
          display_label: "Anonymized Local Tx Feature #2 (feat_2)",
          feature_group: "anonymized_local",
          raw_value: 1.85,
          shap_value: 0.412,
          direction: "increases_risk",
        },
      ],
      anonymized_caveat: "Elliptic features feat_2..feat_166 are anonymized.",
    },
  },
  verified_grounded_claims: {
    grounding_verified: true,
    grounding_warnings: [],
    summary_claims: [],
    typology_claims: [],
    next_step_claims: [],
  },
  compiled_agent_narrative: {
    executive_summary: "Bitcoin Tx tx_elliptic_9001 triggered elevated UTXO centrality heuristics.",
    typology_mapping: [],
    recommended_next_steps: [],
    sentence_bindings: [],
    benign_alternatives: ["Exchange internal consolidation batching."],
    agent_trace_steps: [],
  },
  analyst_review: {
    analyst_disposition: "PENDING",
    analyst_notes: "INCOMPLETE: pending analyst confirmation.",
    review_complete: false,
    incomplete_fields: ["analyst_disposition", "analyst_notes"],
  },
  disclaimers_and_limitations: {
    dataset_proxy_disclaimer: "Proxy label notice.",
    pattern_heuristic_disclaimer: "Heuristic notice.",
    investigation_limitations: "Bounded k-hop scope.",
    legal_non_proof_caveat: "Investigative prioritization only, NOT proof of money laundering.",
  },
};

describe("AML Intelligence Dashboard Phase 07 Tests", () => {
  beforeEach(() => {
    vi.restoreAllMocks();
  });

  afterEach(() => {
    vi.restoreAllMocks();
  });

  it("renders persistent Research Disclaimer Banner, switches ontology context, and toggles Research Overlay", async () => {
    const fetchMock = vi.spyOn(globalThis, "fetch").mockImplementation(async (input) => {
      const url = String(input);
      if (url.includes("/api/v1/health")) {
        return jsonResponse({ status: "ok", app_env: "development", llm_provider: "deterministic", dependencies: {} });
      }
      if (url.includes("/api/v1/datasets")) {
        return jsonResponse([]);
      }
      if (url.includes("/api/v1/alerts")) {
        return jsonResponse({ dataset_id: "paysim", total: 0, page: 1, page_size: 20, sort_by: "risk_score", sort_order: "desc", items: [] });
      }
      return jsonResponse({ total: 0, page: 1, page_size: 5, items: [] });
    });

    const user = userEvent.setup();
    renderWithProviders(<AppRoutes />, { initialRoute: "/" });

    const banner = await screen.findByTestId("research-disclaimer-banner");
    expect(banner).toHaveTextContent(/proxy labels/i);
    expect(banner).toHaveTextContent(/not confirmed AML proof/i);

    const pill = screen.getByTestId("ontology-indicator-pill");
    expect(pill).toHaveTextContent("account_transfer_network");

    const toggle = screen.getByTestId("research-overlay-toggle");
    expect(toggle).toHaveAttribute("aria-checked", "false");

    await user.click(screen.getByRole("button", { name: /Elliptic/i }));
    expect(screen.getByTestId("ontology-indicator-pill")).toHaveTextContent("transaction_dependency_graph");

    await user.click(toggle);
    expect(toggle).toHaveAttribute("aria-checked", "true");
    expect(fetchMock).toHaveBeenCalled();
  });

  it("switches GraphExplorer ontology stylesheet & inspector between PaySim and Elliptic without label conflation", () => {
    const { rerender } = render(
      <GraphExplorer
        subgraph={PAYSIM_GRAPH}
        patterns={[]}
        hopDepth={2}
        highlightedPatternIndex={null}
      />,
    );

    expect(screen.getByTestId("ontology-indicator-pill")).toHaveTextContent("account_transfer_network");
    expect(screen.getByTestId("graph-ontology-inspector")).toHaveTextContent("Account / Transfer Inspector");
    expect(screen.getByTestId("graph-ontology-inspector")).toHaveTextContent("$85,000");

    rerender(
      <GraphExplorer
        subgraph={ELLIPTIC_GRAPH}
        patterns={[]}
        hopDepth={2}
        highlightedPatternIndex={null}
      />,
    );

    expect(screen.getByTestId("ontology-indicator-pill")).toHaveTextContent("transaction_dependency_graph");
    expect(screen.getByTestId("graph-ontology-inspector")).toHaveTextContent("Bitcoin UTXO Tx Inspector");
    expect(screen.getByTestId("graph-ontology-inspector")).toHaveTextContent("masked_for_inference");
  });

  it("renders Alert Triage rows and honest SHAP waterfall attributions", async () => {
    vi.spyOn(globalThis, "fetch").mockResolvedValueOnce(
      jsonResponse({
        dataset_id: "elliptic",
        total: 1,
        page: 1,
        page_size: 25,
        sort_by: "risk_score",
        sort_order: "desc",
        items: [
          {
            dataset_id: "elliptic",
            record_id: "tx_elliptic_9001",
            split: "test",
            temporal_index: 43,
            entity_focus_label: "Bitcoin Tx tx_elliptic_9001 @ step 43",
            model_run_id: "el_xgb_01",
            feature_track: "elliptic_full_causal",
            raw_probability: 0.91,
            calibrated_probability: 0.89,
            risk_score: 89.0,
            risk_tier: "CRITICAL",
            graph_contrib_ratio: 0.145,
            top_attributions: [
              {
                feature_name: "feat_2",
                display_label: "Anonymized Local Tx Feature #2 (feat_2)",
                feature_group: "anonymized_local",
                raw_value: 1.85,
                shap_value: 0.412,
                direction: "increases_risk",
              },
            ],
            scored_at: "2026-12-05T00:00:00Z",
          },
        ],
      }),
    );

    renderWithProviders(<AlertsPage />, { initialDataset: "elliptic" });

    await waitFor(() => {
      expect(screen.getByText("Bitcoin Tx tx_elliptic_9001 @ step 43")).toBeInTheDocument();
    });
    expect(screen.getAllByText(/CRITICAL/).length).toBeGreaterThanOrEqual(2);
    expect(screen.getByText("(89.0)")).toBeInTheDocument();
    expect(screen.getByText(/14\.5%/)).toBeInTheDocument();
    expect(screen.getByText("Anonymized Local Tx Feature #2 (feat_2)")).toBeInTheDocument();

    const attrs: ShapFeatureAttribution[] = [
      {
        feature_name: "feat_2",
        display_label: "Anonymized Local Tx Feature #2 (feat_2)",
        feature_group: "anonymized_local",
        raw_value: 1.85,
        shap_value: 0.412,
        direction: "increases_risk",
      },
      {
        feature_name: "tx_pagerank_le_t",
        display_label: "Causal Prefix PageRank (<=t)",
        feature_group: "graph_topology",
        raw_value: 0.0124,
        shap_value: -0.085,
        direction: "decreases_risk",
      },
    ];
    render(
      <ShapWaterfallChart
        attributions={attrs}
        baseValue={0.02}
        calibratedProbability={0.89}
        datasetId="elliptic"
      />,
    );
    expect(screen.getByTestId("shap-waterfall-card")).toHaveTextContent(/feat_2\.\.feat_166 are anonymized/i);
  });

  it("parses RFC 7807 ProblemDetail payloads cleanly and displays X-Request-ID", async () => {
    vi.spyOn(globalThis, "fetch").mockResolvedValueOnce(
      new Response(
        JSON.stringify({
          type: "https://aml-platform.local/errors/403",
          title: "Forbidden",
          status: 403,
          detail: "Evaluation ground-truth audit endpoint is disabled.",
          request_id: "req-audit-403",
        }),
        {
          status: 403,
          headers: {
            "Content-Type": "application/problem+json",
            "X-Request-ID": "req-audit-403",
          },
        },
      ),
    );

    let capturedError: unknown = null;
    try {
      await fetchCaseDetail("paysim", "bad_id");
    } catch (err) {
      capturedError = err;
    }

    expect(capturedError).toBeTruthy();
    render(<ErrorAlert error={capturedError} />);

    const alertEl = screen.getByTestId("rfc7807-error-alert");
    expect(alertEl).toHaveTextContent("Forbidden");
    expect(alertEl).toHaveTextContent("HTTP 403");
    expect(alertEl).toHaveTextContent("RFC 7807");
    expect(alertEl).toHaveTextContent("Evaluation ground-truth audit endpoint is disabled.");
    expect(screen.getByTestId("error-request-id")).toHaveTextContent("req-audit-403");
  });

  it("renders ReportsPage preview separating raw evidence vs narrative and triggers SAR JSON/HTML/PDF downloads", async () => {
    const fetchMock = vi.spyOn(globalThis, "fetch").mockImplementation(async (input) => {
      const url = String(input);
      if (url.includes("/export?format=json")) {
        return new Response('{"sar":"ok"}', {
          status: 200,
          headers: {
            "Content-Type": "application/json",
            "Content-Disposition": 'attachment; filename="sar_inv_test_001.json"',
          },
        });
      }
      if (url.includes("/export?format=html")) {
        return new Response("<html></html>", {
          status: 200,
          headers: {
            "Content-Type": "text/html",
            "Content-Disposition": 'attachment; filename="sar_inv_test_001.html"',
          },
        });
      }
      if (url.includes("/export?format=pdf")) {
        return new Response("%PDF-1.4", {
          status: 200,
          headers: {
            "Content-Type": "application/pdf",
            "Content-Disposition": 'attachment; filename="sar_inv_test_001.pdf"',
          },
        });
      }
      if (url.includes("/api/v1/reports/inv_test_001")) {
        return jsonResponse(SAMPLE_SAR);
      }
      return jsonResponse({
        total: 1,
        page: 1,
        page_size: 20,
        items: [
          {
            report_id: "sar_inv_test_001",
            investigation_id: "inv_test_001",
            dataset_id: "elliptic",
            record_id: "tx_elliptic_9001",
            recommended_action: "ESCALATE_STR_REVIEW",
            grounding_verified: true,
            analyst_disposition: "PENDING",
            available_formats: ["json", "html", "pdf"],
            created_at: "2026-12-05T00:00:00Z",
            updated_at: "2026-12-05T00:00:00Z",
          },
        ],
      });
    });

    const user = userEvent.setup();
    renderWithProviders(<ReportsPage />, { initialDataset: "elliptic" });

    await waitFor(() => {
      expect(screen.getByTestId("sar-preview-container")).toBeInTheDocument();
    });
    const explanation = screen.getByTestId("sar-case-explanation");
    expect(explanation).toHaveTextContent("Written from evidence computed again.");
    expect(explanation).toHaveTextContent("The transaction had 2 incoming links.");
    expect(explanation).toHaveTextContent("Collect the missing information.");
    expect(screen.getByTestId("sar-export-check")).toHaveTextContent("still matches the evidence");
    expect(screen.getByTestId("sar-key-table")).toHaveTextContent("C_origin");
    expect(screen.getByTestId("sar-key-table")).toHaveTextContent("1 of 7 rows shown.");
    expect(explanation).toHaveTextContent("Customer identity");
    expect(screen.getByText(/Raw Quantitative Evidence/i)).toBeInTheDocument();
    expect(screen.getByText(/Verified Grounded Claims & AI-Compiled Narrative/i)).toBeInTheDocument();

    await user.click(screen.getByRole("button", { name: /Export JSON/i }));
    await user.click(screen.getByRole("button", { name: /Export HTML/i }));
    await user.click(screen.getByRole("button", { name: /Export PDF/i }));

    const calledUrls = fetchMock.mock.calls.map((c) => String(c[0]));
    expect(calledUrls.some((u) => u.includes("/api/v1/reports/inv_test_001/export?format=json"))).toBe(true);
    expect(calledUrls.some((u) => u.includes("/api/v1/reports/inv_test_001/export?format=html"))).toBe(true);
    expect(calledUrls.some((u) => u.includes("/api/v1/reports/inv_test_001/export?format=pdf"))).toBe(true);

    // Also test standalone compact SarExportButtons error path
    fetchMock.mockResolvedValueOnce(
      new Response(
        JSON.stringify({
          type: "https://aml-platform.local/errors/404",
          title: "Not Found",
          status: 404,
          detail: "Investigation missing.",
          request_id: "req-sar-404",
        }),
        { status: 404, headers: { "Content-Type": "application/problem+json" } },
      ),
    );
    render(<SarExportButtons investigationId="inv_missing" compact />);
    await user.click(screen.getByRole("button", { name: "PDF" }));
    await waitFor(() => {
      expect(screen.getByTestId("rfc7807-error-alert")).toHaveTextContent("Investigation missing.");
    });
  });

  it("keeps evaluation labels blind until Research Overlay is toggled ON and renders live AgentTimeline + EvidenceGroundingBadge", async () => {
    const fetchMock = vi.spyOn(globalThis, "fetch").mockImplementation(async (input) => {
      const url = String(input);
      if (url.includes("/api/v1/health")) {
        return jsonResponse({ status: "ok", app_env: "development", llm_provider: "deterministic", dependencies: {} });
      }
      if (url.includes("/api/v1/evaluation/labels")) {
        return new Response(
          JSON.stringify({
            type: "https://aml-platform.local/errors/403",
            title: "Forbidden",
            status: 403,
            detail: "Evaluation ground-truth audit endpoint is disabled (ENABLE_EVALUATION_LABEL_ENDPOINT=false).",
            request_id: "req-eval-disabled",
          }),
          { status: 403, headers: { "Content-Type": "application/problem+json", "X-Request-ID": "req-eval-disabled" } },
        );
      }
      if (url.includes("/api/v1/cases/elliptic/tx_elliptic_9001")) {
        return jsonResponse({
          dataset_id: "elliptic",
          record_id: "tx_elliptic_9001",
          assessment: {
            dataset_id: "elliptic",
            record_id: "tx_elliptic_9001",
            entity_focus_label: "Bitcoin Tx tx_elliptic_9001 @ step 43",
            graph_ontology: "transaction_dependency_graph",
            temporal_index: 43,
            model_run_id: "el_xgb_01",
            raw_probability: 0.91,
            calibrated_probability: 0.89,
            risk_score: 89.0,
            risk_tier: "CRITICAL",
            label_semantics_disclaimer: "Proxy label notice only.",
            shap_base_value: 0.02,
            top_attributions: [],
            graph_contribution_ratio: 0.14,
            subgraph: ELLIPTIC_GRAPH,
          },
          pattern_report: {
            case_id: "tx_elliptic_9001",
            dataset_id: "elliptic",
            graph_ontology: "transaction_dependency_graph",
            node_count_evaluated: 2,
            edge_count_evaluated: 1,
            patterns_detected: [],
            pattern_counts: {},
            truncated_by_complexity_guard: false,
            disclaimer: "Heuristic disclaimer.",
            complexity_notes: "Bounded",
            limitations: [],
          },
          latest_investigation: null,
        });
      }
      return jsonResponse({});
    });

    const user = userEvent.setup();
    renderWithProviders(<AppRoutes />, {
      initialRoute: "/cases/elliptic/tx_elliptic_9001",
      initialDataset: "elliptic",
    });

    await waitFor(() => {
      expect(screen.getByTestId("graph-explorer")).toBeInTheDocument();
    });

    // Blind by default: /evaluation/labels must NOT have been requested yet
    expect(fetchMock.mock.calls.some((c) => String(c[0]).includes("/evaluation/labels"))).toBe(false);

    // Toggle Research Audit Overlay ON -> queries /evaluation/labels and handles 403 cleanly
    await user.click(screen.getByTestId("research-overlay-toggle"));
    await waitFor(() => {
      expect(screen.getByTestId("research-audit-overlay-panel")).toHaveTextContent(
        "Evaluation ground-truth audit endpoint is disabled",
      );
    });

    cleanup();
    render(
      <div>
        <AgentTimeline
          traces={[]}
          isStreaming={true}
          executionMode="deterministic_fallback"
          liveEvents={[
            {
              event: "agent_started",
              data: { investigation_id: "inv_1", agent_name: "triage_agent", step_order: 1, iteration: 0 },
            },
            {
              event: "agent_completed",
              data: { investigation_id: "inv_1", agent_name: "triage_agent", step_order: 1, iteration: 0, latency_ms: 12.4 },
            },
          ]}
        />
        <EvidenceGroundingBadge
          verified={true}
          claims={[
            {
              claim_id: "CLM_RISK_1",
              section: "executive_summary",
              proposition: { subject_id: "tx_elliptic_9001", predicate: "HAS_RISK_SCORE", operator: "==", value: 89.0 },
              evidence_refs: [{ record_id: "tx_elliptic_9001", source_path: "assessment.risk_score", expected_value: 89.0 }],
              rendered_statement: "Calibrated risk score is 89.0 (CRITICAL).",
            },
          ]}
        />
      </div>,
    );

    expect(screen.getByTestId("agent-timeline")).toHaveTextContent("12.4 ms (iter 0)");
    expect(screen.getByTestId("evidence-grounding-panel")).toHaveTextContent("PROPOSITION GROUNDING VERIFIED");
  });

  it("aggregates OverviewPage temporal risk profile uniquely per step without duplicate X-axis ticks", async () => {
    vi.spyOn(globalThis, "fetch").mockImplementation(async (input) => {
      const url = String(input);
      if (url.includes("/api/v1/health")) {
        return jsonResponse({ status: "ok", app_env: "development", llm_provider: "deterministic", dependencies: {} });
      }
      if (url.includes("/api/v1/datasets")) {
        return jsonResponse([
          {
            dataset_id: "paysim",
            graph_ontology: "account_transfer_network",
            prediction_unit: "transfer_record",
            operational_mode: "Causal scoring enabled",
            train_cutoff: 500,
            val_cutoff: 600,
            test_start_step: 601,
            label_semantics_disclaimer: "Proxy label disclaimer.",
            ingested: true,
            raw_record_count: 240,
            scored_counts_by_tier: { CRITICAL: 2, HIGH: 1, MEDIUM: 0, LOW: 5 },
          },
        ]);
      }
      if (url.includes("/api/v1/alerts")) {
        return jsonResponse({
          dataset_id: "paysim",
          total: 3,
          page: 1,
          page_size: 20,
          sort_by: "risk_score",
          sort_order: "desc",
          items: [
            {
              dataset_id: "paysim",
              record_id: "ps_1",
              split: "test",
              temporal_index: 698,
              entity_focus_label: "TRANSFER A -> B @ 698",
              model_run_id: "m1",
              feature_track: "paysim_pre_tx_causal",
              raw_probability: 0.9,
              calibrated_probability: 0.9,
              risk_score: 90.0,
              risk_tier: "CRITICAL",
              graph_contrib_ratio: 0.3,
              top_attributions: [],
              scored_at: "2026-12-05T00:00:00Z",
            },
            {
              dataset_id: "paysim",
              record_id: "ps_2",
              split: "test",
              temporal_index: 658,
              entity_focus_label: "TRANSFER C -> D @ 658",
              model_run_id: "m1",
              feature_track: "paysim_pre_tx_causal",
              raw_probability: 0.88,
              calibrated_probability: 0.88,
              risk_score: 88.0,
              risk_tier: "CRITICAL",
              graph_contrib_ratio: 0.25,
              top_attributions: [],
              scored_at: "2026-12-05T00:00:00Z",
            },
            {
              dataset_id: "paysim",
              record_id: "ps_3",
              split: "test",
              temporal_index: 658,
              entity_focus_label: "CASH_OUT E -> F @ 658",
              model_run_id: "m1",
              feature_track: "paysim_pre_tx_causal",
              raw_probability: 0.72,
              calibrated_probability: 0.72,
              risk_score: 72.0,
              risk_tier: "HIGH",
              graph_contrib_ratio: 0.2,
              top_attributions: [],
              scored_at: "2026-12-05T00:00:00Z",
            },
          ],
        });
      }
      return jsonResponse({ total: 0, page: 1, page_size: 5, items: [] });
    });

    renderWithProviders(<OverviewPage />, { initialDataset: "paysim" });
    await waitFor(() => {
      expect(screen.getByTestId("overview-temporal-chart")).toBeInTheDocument();
    });
    expect(screen.getByText(/Peak score per unique step/i)).toBeInTheDocument();
    expect(screen.getByTestId("overview-temporal-chart")).toHaveAttribute("data-steps", "658,698");
  });

  it("streams SSE investigation frames with X-API-Key header and closes cleanly upon receiving done", async () => {
    const encoder = new TextEncoder();
    let cancelled = false;
    const stream = new ReadableStream<Uint8Array>({
      start(controller) {
        controller.enqueue(
          encoder.encode(
            'event: agent_started\ndata: {"investigation_id":"inv_sse_1","agent_name":"triage_agent","step_order":1,"iteration":0}\n\n' +
              'event: done\ndata: {"investigation_id":"inv_sse_1","status":"COMPLETED","grounding_verified":true,"recommended_action":"MONITOR"}\n\n' +
              'event: agent_completed\ndata: {"investigation_id":"inv_sse_1","agent_name":"late","step_order":99,"iteration":0,"latency_ms":1}\n\n',
          ),
        );
      },
      cancel() {
        cancelled = true;
      },
    });

    const fetchMock = vi.spyOn(globalThis, "fetch").mockResolvedValueOnce(
      new Response(stream, {
        status: 200,
        headers: { "Content-Type": "text/event-stream" },
      }),
    );

    setRuntimeApiKey("qa-secret-token");
    const received: string[] = [];
    const abortCtrl = new AbortController();
    try {
      await streamInvestigationEvents(
        "inv_sse_1",
        (ev) => received.push(ev.event),
        abortCtrl.signal,
      );
    } finally {
      setRuntimeApiKey("");
    }

    const reqInit = fetchMock.mock.calls[0]?.[1] as RequestInit;
    const reqHeaders = new Headers(reqInit.headers);
    expect(reqHeaders.get("X-API-Key")).toBe("qa-secret-token");
    expect(received).toEqual(["agent_started", "done"]);
    expect(cancelled).toBe(true);
  });

  it("executes Dynamic Planner Copilot queries and displays bounded traces and reflection loop on InvestigationsPage", async () => {
    const user = userEvent.setup();
    vi.spyOn(globalThis, "fetch").mockImplementation(async (input, init) => {
      const url = String(input);
      if (url.includes("/api/v1/investigations/plan-query") && init?.method === "POST") {
        return jsonResponse({
          question: "Explain SHAP risk drivers and detect AML patterns.",
          dataset_id: "elliptic",
          record_id: "tx_elliptic_9001",
          max_turns: 5,
          turns_executed: 2,
          halted_by_max_turns: false,
          halted_on_error: false,
          stop_reason: "plan_completed",
          execution_mode: "deterministic_planner",
          plan: {
            plan: [
              {
                step: 1,
                description: "Fetch SHAP explanations.",
                tool: "get_shap_explanation",
                args: { dataset_id: "elliptic", record_id: "tx_elliptic_9001" },
              },
              {
                step: 2,
                description: "Detect AML graph motifs.",
                tool: "detect_aml_patterns",
                args: { dataset_id: "elliptic", record_id: "tx_elliptic_9001" },
              },
            ],
            planning_mode: "deterministic_planner",
            rationale: "Selected SHAP and Pattern tools.",
          },
          step_traces: [
            {
              step: 1,
              timestamp: "2026-12-07T00:00:00Z",
              tool: "get_shap_explanation",
              description: "Fetch SHAP explanations.",
              args: { dataset_id: "elliptic", record_id: "tx_elliptic_9001" },
              injected_context_tools: [],
              duration_ms: 8.5,
              status: "success",
            },
            {
              step: 2,
              timestamp: "2026-12-07T00:00:01Z",
              tool: "detect_aml_patterns",
              description: "Detect AML graph motifs.",
              args: { dataset_id: "elliptic", record_id: "tx_elliptic_9001" },
              injected_context_tools: ["get_shap_explanation"],
              duration_ms: 4.2,
              status: "success",
            },
          ],
          tool_outputs: {},
          tool_schemas: [],
          grounded_answer: "Grounded AML Copilot Analysis for elliptic case tx_elliptic_9001: risk_score=91.5/100 (CRITICAL).",
        });
      }
      if (url.includes("/api/v1/alerts")) {
        return jsonResponse({
          dataset_id: "elliptic",
          total: 1,
          page: 1,
          page_size: 5,
          sort_by: "risk_score",
          sort_order: "desc",
          items: [
            {
              dataset_id: "elliptic",
              record_id: "tx_elliptic_9001",
              split: "test",
              temporal_index: 43,
              entity_focus_label: "Bitcoin Tx tx_elliptic_9001 @ time_step 43",
              model_run_id: "el_xgb_01",
              feature_track: "elliptic_full_causal",
              raw_probability: 0.91,
              calibrated_probability: 0.915,
              risk_score: 91.5,
              risk_tier: "CRITICAL",
              graph_contrib_ratio: 0.35,
              top_attributions: [],
              scored_at: "2026-12-07T00:00:00Z",
            },
          ],
        });
      }
      if (url.includes("/api/v1/cases/elliptic/tx_elliptic_9001")) {
        return jsonResponse({
          dataset_id: "elliptic",
          record_id: "tx_elliptic_9001",
          assessment: {
            dataset_id: "elliptic",
            record_id: "tx_elliptic_9001",
            entity_focus_label: "Bitcoin Tx tx_elliptic_9001 @ time_step 43",
            graph_ontology: "transaction_dependency_graph",
            temporal_index: 43,
            model_run_id: "el_xgb_01",
            raw_probability: 0.91,
            calibrated_probability: 0.915,
            risk_score: 91.5,
            risk_tier: "CRITICAL",
            label_semantics_disclaimer: "Proxy label disclaimer.",
            shap_base_value: -0.2,
            top_attributions: [],
            graph_contribution_ratio: 0.35,
            subgraph: ELLIPTIC_GRAPH,
          },
          pattern_report: {
            case_id: "tx_elliptic_9001",
            dataset_id: "elliptic",
            graph_ontology: "transaction_dependency_graph",
            node_count_evaluated: 2,
            edge_count_evaluated: 1,
            patterns_detected: [],
            pattern_counts: { LAYERING: 0 },
            truncated_by_complexity_guard: false,
            disclaimer: "Heuristic disclaimer.",
            complexity_notes: "",
            limitations: [],
          },
          latest_investigation: {
            investigation_id: "inv_el_p09_1",
            dataset_id: "elliptic",
            record_id: "tx_elliptic_9001",
            model_run_id: "el_xgb_01",
            execution_mode: "deterministic_fallback",
            status: "COMPLETED",
            grounding_verified: true,
            grounding_warnings: [],
            recommended_action: "ESCALATE_STR_REVIEW",
            created_at: "2026-12-07T00:00:00Z",
            updated_at: "2026-12-07T00:00:00Z",
            final_report: {},
            reflection_trace: [
              {
                version: "V1",
                iteration: 1,
                max_retries: 1,
                verifier_passed: false,
                diagnostic_codes: ["UNGROUNDED_NARRATIVE_ASSERTION"],
                draft_executive_summary: "Initial draft V1 flagged critique.",
              },
              {
                version: "V2",
                iteration: 2,
                max_retries: 1,
                verifier_passed: true,
                diagnostic_codes: [],
                draft_executive_summary: "Verified final report V2.",
              },
            ],
            traces: [
              {
                trace_id: "t1",
                investigation_id: "inv_el_p09_1",
                step_order: 1,
                agent_name: "supervisor_narrator_agent",
                iteration: 2,
                input_digest: {},
                output_payload: {},
                latency_ms: 5.2,
                token_usage: null,
                created_at: "2026-12-07T00:00:00Z",
              },
            ],
          },
        });
      }
      if (url.includes("/api/v1/investigations")) {
        return jsonResponse({
          total: 1,
          page: 1,
          page_size: 20,
          items: [
            {
              investigation_id: "inv_el_p09_1",
              dataset_id: "elliptic",
              record_id: "tx_elliptic_9001",
              model_run_id: "el_xgb_01",
              execution_mode: "deterministic_fallback",
              status: "COMPLETED",
              grounding_verified: true,
              grounding_warnings: [],
              recommended_action: "ESCALATE_STR_REVIEW",
              created_at: "2026-12-07T00:00:00Z",
              updated_at: "2026-12-07T00:00:00Z",
            },
          ],
        });
      }
      return jsonResponse({});
    });

    renderWithProviders(<InvestigationsPage />, { initialDataset: "elliptic" });

    expect(screen.getByTestId("analyst-copilot-panel")).toBeInTheDocument();
    await waitFor(() => {
      expect((screen.getByLabelText("Target Record ID") as HTMLInputElement).value).toBe("tx_elliptic_9001");
    });

    await user.click(screen.getByRole("button", { name: /Run Plan/i }));

    await waitFor(() => {
      expect(screen.getByTestId("copilot-results")).toBeInTheDocument();
    });
    expect(screen.getByTestId("analyst-copilot-panel")).toHaveTextContent("turns: 2 / 5");
    expect(screen.getByTestId("copilot-results")).toHaveTextContent("Step 1: get_shap_explanation");
    expect(screen.getByTestId("copilot-results")).toHaveTextContent("risk_score=91.5/100 (CRITICAL)");

    // Clicking the persisted investigation row displays its Reflection Loop Trace V1 -> V2
    await user.click(screen.getByText("inv_el_p09_1"));
    await waitFor(() => {
      expect(screen.getByTestId("reflection-trace-panel")).toBeInTheDocument();
    });
    expect(screen.getByTestId("reflection-trace-panel")).toHaveTextContent("V1 (iter 1 / max_retries 1)");
    expect(screen.getByTestId("reflection-trace-panel")).toHaveTextContent("V2 (iter 2 / max_retries 1)");
    expect(screen.getByTestId("reflection-trace-panel")).toHaveTextContent("Verifier: PASS");
  });
});

describe("audit follow-up", () => {
  afterEach(() => {
    cleanup();
    vi.unstubAllGlobals();
  });

  it("shows which provider answered for each agent", () => {
    const trace = {
      trace_id: "t1",
      investigation_id: "inv_1",
      step_order: 1,
      iteration: 1,
      input_digest: {},
      output_payload: {},
      latency_ms: 10,
      created_at: "2026-12-24T00:00:00Z",
    };
    render(
      <AgentTimeline
        traces={[
          { ...trace, agent_name: "triage_agent", token_usage: { actual_provider: "gemini", model: "m1" } },
          { ...trace, trace_id: "t2", agent_name: "compliance_agent", token_usage: null },
        ]}
      />,
    );
    expect(screen.getByTestId("agent-timeline")).toHaveTextContent("provider: gemini / m1");
    expect(screen.getByTestId("agent-timeline")).toHaveTextContent("provider: not recorded");
  });

  it("sends the version the analyst saw, then the new one after saving", async () => {
    const bodies: Array<Record<string, unknown>> = [];
    vi.stubGlobal(
      "fetch",
      vi.fn(async (_url: string, init?: RequestInit) => {
        bodies.push(JSON.parse(String(init?.body)));
        return jsonResponse({ investigation_id: "inv_1", updated_at: "v2" });
      }),
    );
    const user = userEvent.setup();
    renderWithProviders(<DispositionPanel investigationId="inv_1" updatedAt="v1" />);
    const save = () => screen.getByRole("button");
    await user.click(save());
    await waitFor(() => expect(bodies).toHaveLength(1));
    await waitFor(() => expect(save()).toBeEnabled());
    await user.click(save());
    await waitFor(() => expect(bodies).toHaveLength(2));
    expect(bodies.map((b) => b.expected_updated_at)).toEqual(["v1", "v2"]);
  });
});
