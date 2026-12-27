import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { cleanup, render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { MemoryRouter } from "react-router-dom";
import { afterEach, describe, expect, it, vi } from "vitest";
import { AppRoutes } from "../App";
import { pathForId } from "../components/layout/AppShell";
import { AgentTimeline } from "../components/investigation/AgentTimeline";
import { ReActStepsPanel } from "../components/investigation/ReActStepsPanel";
import { AmlProvider } from "../context/AmlContext";
import { buildLog } from "../pages/AuditLogsPage";
import type { InvestigationSummaryItem, PatternAnalysisResult } from "../types/aml";
// Result of a real Gemini run on Elliptic 71988716, without the raw tool output.
import reactRun from "./fixtures/pattern_react.json";

const RUN = reactRun as unknown as PatternAnalysisResult;
const INVESTIGATION: InvestigationSummaryItem = {
  investigation_id: "inv_paysim_1",
  dataset_id: "paysim",
  record_id: "ps_1",
  model_run_id: "m1",
  execution_mode: "deterministic",
  status: "COMPLETED",
  grounding_verified: true,
  grounding_warnings: [],
  recommended_action: "MONITOR",
  created_at: "2026-12-01T10:00:00Z",
  updated_at: "2026-12-02T10:00:00Z",
};

function mockApi(): string[] {
  const calls: string[] = [];
  vi.spyOn(globalThis, "fetch").mockImplementation(async (input, init) => {
    const url = String(input);
    calls.push(`${init?.method ?? "GET"} ${url}`);
    let body: unknown = { total: 0, page: 1, page_size: 10, items: [] };
    let status = 200;
    if (url.includes("/run")) {
      status = 404;
      body = { title: "Not Found", status, detail: "Record not found.", request_id: "r1", type: "t" };
    } else if (url.includes("/health")) {
      body = {
        status: "degraded",
        app_env: "test",
        llm_provider: "gemini",
        dependencies: { neo4j: { status: "unavailable", detail: "Connection refused", extra: {} } },
      };
    } else if (url.includes("/datasets") || url.includes("/models")) body = [];
    else if (url.includes("/investigations")) body = { total: 1, page: 1, page_size: 10, items: [INVESTIGATION] };
    return new Response(JSON.stringify(body), { status, headers: { "Content-Type": "application/json" } });
  });
  return calls;
}

function open(route: string): void {
  render(
    <QueryClientProvider client={new QueryClient({ defaultOptions: { queries: { retry: false } } })}>
      <AmlProvider>
        <MemoryRouter initialEntries={[route]}>
          <AppRoutes />
        </MemoryRouter>
      </AmlProvider>
    </QueryClientProvider>,
  );
}

afterEach(() => {
  cleanup();
  vi.restoreAllMocks();
  localStorage.clear();
});

describe("ReAct steps", () => {
  it("shows each tool the agent chose, in order", () => {
    render(<ReActStepsPanel analysis={RUN} />);
    const text = screen.getByTestId("react-steps-panel").textContent ?? "";
    const at = ["get_case_subgraph", "detect_aml_patterns", "get_typology_rules"].map((t) => text.indexOf(t));
    expect(at.every((i) => i >= 0)).toBe(true);
    expect([...at].sort((a, b) => a - b)).toEqual(at);
    expect(text).toContain("Completed by the agent");
  });

  it("does not claim that the agent finished when the rules replaced it", () => {
    render(
      <ReActStepsPanel analysis={{ ...RUN, deterministic_fallback_used: true, fallback_reason: "quota reached" }} />,
    );
    const panel = screen.getByTestId("react-steps-panel");
    expect(panel).toHaveTextContent("Fixed rules used instead");
    expect(panel).toHaveTextContent("quota reached");
    expect(panel).not.toHaveTextContent("Completed by the agent");
  });

  it("names the four required roles in the timeline", () => {
    render(<AgentTimeline traces={[]} patternAnalysis={RUN} />);
    const timeline = screen.getByTestId("agent-timeline");
    for (const role of ["Graph Builder", "Pattern Detector", "Risk Evaluator", "SAR Generator"]) {
      expect(timeline).toHaveTextContent(`${role} Agent`);
    }
    expect(timeline).toHaveTextContent(`provider: gemini / ${RUN.model}`);
  });
});

describe("new pages", () => {
  it.each([
    ["/datasets", "No dataset loaded"],
    ["/graph", "Graph Explorer"],
    ["/agents", "Agent Execution"],
    ["/monitoring", "Monitoring"],
    ["/audit-logs", "Audit Logs"],
    ["/settings", "Settings"],
  ])("opens %s", async (route, text) => {
    mockApi();
    open(route);
    await waitFor(() => expect(screen.getByRole("main")).toHaveTextContent(text));
  });

  it("shows the model that gave the saved scores, not the newest or the best one", async () => {
    const run = { dataset_id: "paysim", feature_track: "t", unknown_excluded_counts: {}, test_roc_auc: 1 };
    const seen: string[] = [];
    vi.spyOn(globalThis, "fetch").mockImplementation(async (input) => {
      const url = String(input);
      seen.push(url);
      let body: unknown = {};
      if (url.includes("/alerts")) body = { items: [{ model_run_id: "used" }] };
      else if (url.includes("/evaluation")) {
        body = { ...run, params: {}, feature_names: [], val_metrics: {}, test_metrics: {}, per_step_drift: [] };
      } else if (url.includes("/models")) {
        body = [
          { ...run, run_id: "newest", model_family: "random_forest", test_pr_auc: 0.99 },
          { ...run, run_id: "used", model_family: "xgboost", test_pr_auc: 0.9 },
        ];
      }
      return new Response(JSON.stringify(body), { status: 200, headers: { "Content-Type": "application/json" } });
    });
    open("/models");
    expect(await screen.findByText(/gives every risk/)).toHaveTextContent("XGBoost gives every risk score on PaySim");
    await waitFor(() => expect(seen.some((u) => u.includes("/models/used/evaluation"))).toBe(true));
    expect(seen.some((u) => u.includes("/models/newest/"))).toBe(false);
  });

  it("reports a service that is down", async () => {
    mockApi();
    open("/monitoring");
    expect(await screen.findByText("Connection refused")).toBeInTheDocument();
    expect(screen.getByText("System Degraded")).toBeInTheDocument();
  });

  it("starts an investigation in the chosen mode and shows a refusal", async () => {
    const calls = mockApi();
    const user = userEvent.setup();
    open("/investigations");
    await user.type(await screen.findByLabelText("Transaction ID"), "ps_unknown");
    await user.selectOptions(screen.getByLabelText("Investigation Mode"), "deterministic");
    expect(calls.some((c) => c.startsWith("POST"))).toBe(false);
    await user.click(screen.getByRole("button", { name: "Start Investigation" }));
    expect(await screen.findByText(/Record not found/)).toBeInTheDocument();
    expect(calls.filter((c) => c.startsWith("POST"))).toHaveLength(1);
  });

  it("logs a decision only when one was saved, newest first", () => {
    expect(buildLog([INVESTIGATION], [], []).map((e) => e.action)).toEqual(["Investigation completed"]);
    const decided = { ...INVESTIGATION, analyst_disposition: "ESCALATED" };
    expect(buildLog([decided], [], []).map((e) => e.action)).toEqual(["Decision saved", "Investigation completed"]);
  });

  it("finds the page of a typed ID", () => {
    expect(pathForId("71988716")).toBe("/cases/elliptic/71988716");
    expect(pathForId(" ps_abc ")).toBe("/cases/paysim/ps_abc");
    expect(pathForId("sar_inv_paysim_1")).toBe("/reports?id=inv_paysim_1");
    expect(pathForId("hello")).toBeNull();
  });
});
