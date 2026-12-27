import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { cleanup, render, screen, within } from "@testing-library/react";
import { MemoryRouter } from "react-router-dom";
import { afterEach, describe, expect, it, vi } from "vitest";
import { AppRoutes } from "../App";
import { AgentTimeline } from "../components/investigation/AgentTimeline";
import { NarrativePanel } from "../components/investigation/NarrativePanel";
import { AmlProvider } from "../context/AmlContext";
import type {
  CaseDetailResponse,
  InvestigationDetailResponse,
  InvestigationNarrative,
  InvestigationReport,
  SentenceClaimBinding,
} from "../types/aml";
// Real API output. `tests/integration/test_narrative_workflow.py` fails if the backend changes it.
import fixture from "./fixtures/narrative.json";

type Raw = (typeof fixture.narratives)["accepted" | "corrected" | "rejected"];

// Compile-time contract: `tsc` fails if a field is missing, extra, or has another type.
type SameKeys<A, B> = [keyof A, keyof B] extends [keyof B, keyof A] ? true : never;
const sameFields: SameKeys<typeof fixture.narratives.accepted, InvestigationNarrative> = true;

function narrativeOf(raw: Raw): InvestigationNarrative {
  return {
    ...raw,
    sentences: raw.sentences.map((sentence) => ({
      ...sentence,
      section: sentence.section as SentenceClaimBinding["section"],
    })),
  };
}

const ACCEPTED = narrativeOf(fixture.narratives.accepted);
const CORRECTED = narrativeOf(fixture.narratives.corrected);
const REJECTED = narrativeOf(fixture.narratives.rejected);
const REPORT = fixture.final_report as unknown as InvestigationReport;
const RECORD = "ps_narrative_1";

/** `narrative` is left out of the response entirely when it is undefined, as on older servers. */
function caseDetail(narrative?: InvestigationNarrative | null): CaseDetailResponse {
  const investigation: InvestigationDetailResponse = {
    investigation_id: "inv_paysim_narrative",
    dataset_id: "paysim",
    record_id: RECORD,
    model_run_id: "ps_run",
    execution_mode: "deterministic",
    status: "completed",
    grounding_verified: true,
    grounding_warnings: [],
    recommended_action: fixture.recommended_action,
    created_at: "2026-01-01T00:00:00Z",
    updated_at: "2026-01-01T00:00:00Z",
    final_report: REPORT,
    traces: [],
    ...(narrative === undefined ? {} : { narrative }),
  };
  return {
    dataset_id: "paysim",
    record_id: RECORD,
    assessment: {
      dataset_id: "paysim",
      record_id: RECORD,
      entity_focus_label: "Transfer under review",
      graph_ontology: "account_transfer_network",
      temporal_index: 700,
      model_run_id: "ps_run",
      raw_probability: 0.9,
      calibrated_probability: 0.925,
      risk_score: 92.5,
      risk_tier: "CRITICAL",
      label_semantics_disclaimer: "Proxy label notice only.",
      shap_base_value: 0.02,
      top_attributions: [],
      graph_contribution_ratio: 0.3393,
      subgraph: {
        graph_ontology: "account_transfer_network",
        focal_record_id: RECORD,
        hop_depth: 2,
        truncated: false,
        nodes: [],
        edges: [],
      },
    },
    pattern_report: {
      case_id: RECORD,
      dataset_id: "paysim",
      graph_ontology: "account_transfer_network",
      node_count_evaluated: 0,
      edge_count_evaluated: 0,
      patterns_detected: [],
      pattern_counts: {},
      truncated_by_complexity_guard: false,
      disclaimer: "Heuristic disclaimer.",
      complexity_notes: "Bounded",
      limitations: [],
    },
    latest_investigation: investigation,
  };
}

/** Render the real case page and return its HTML without the narrative panel. */
async function renderCasePage(narrative?: InvestigationNarrative | null): Promise<string> {
  vi.spyOn(globalThis, "fetch").mockImplementation(
    async (input) =>
      new Response(
        JSON.stringify(String(input).includes("/api/v1/cases/") ? caseDetail(narrative) : {}),
        { status: 200, headers: { "Content-Type": "application/json" } },
      ),
  );
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } });
  const { container } = render(
    <QueryClientProvider client={client}>
      <AmlProvider initialDataset="paysim">
        <MemoryRouter initialEntries={[`/cases/paysim/${RECORD}?tab=report`]}>
          <AppRoutes />
        </MemoryRouter>
      </AmlProvider>
    </QueryClientProvider>,
  );
  await screen.findByText(REPORT.executive_summary);
  const copy = container.cloneNode(true) as HTMLElement;
  copy.querySelector('[data-testid="narrative-panel"]')?.remove();
  return copy.innerHTML;
}

afterEach(() => {
  cleanup();
  vi.restoreAllMocks();
});

describe("LLM narrative on the case page", () => {
  it("shows an accepted narrative after, and outside, the official report", async () => {
    await renderCasePage(ACCEPTED);
    const panel = screen.getByRole("region", { name: "Additional Explanation Written by Gemini" });
    for (const sentence of ACCEPTED.sentences) {
      expect(panel).toHaveTextContent(sentence.text);
      expect(panel).toHaveTextContent(sentence.supporting_claim_ids.join(", "));
    }
    const official = screen.getByText(REPORT.executive_summary);
    expect(panel).not.toContainElement(official);
    expect(official.closest(".panel-card")).not.toContainElement(panel);
    expect(official.compareDocumentPosition(panel)).toBe(Node.DOCUMENT_POSITION_FOLLOWING);
  });

  it("says the text is neither a decision nor new evidence, and offers no action", async () => {
    await renderCasePage(ACCEPTED);
    const panel = screen.getByTestId("narrative-panel");
    expect(panel).toHaveTextContent("Not part of the official report");
    expect(panel).toHaveTextContent("It is not an AML decision and adds no new evidence.");
    expect(panel).toHaveTextContent("rely on the official report");
    expect(within(panel).queryAllByRole("button")).toHaveLength(0);
    expect(within(panel).queryAllByRole("link")).toHaveLength(0);
  });

  it("leaves the rest of the page identical whatever the narrative is", async () => {
    const pages: string[] = [];
    for (const narrative of [undefined, null, ACCEPTED, CORRECTED, REJECTED]) {
      pages.push(await renderCasePage(narrative));
      cleanup();
    }
    expect(pages[0]).toContain(fixture.recommended_action);
    expect(new Set(pages).size).toBe(1);
  });

  it.each([
    ["missing (older server)", undefined],
    ["null (feature off)", null],
    ["rejected", REJECTED],
  ])("shows only the official report when the narrative is %s", async (_name, narrative) => {
    await renderCasePage(narrative);
    expect(screen.queryByTestId("narrative-panel")).not.toBeInTheDocument();
    expect(screen.queryByText(/Written by/)).not.toBeInTheDocument();
  });

  it("shows a narrative that was accepted after one correction", () => {
    expect(CORRECTED.rejection_codes).toHaveLength(1);
    render(<NarrativePanel narrative={CORRECTED} />);
    expect(screen.getByTestId("narrative-panel")).toBeInTheDocument();
  });

  it.each([
    ["an empty object", {}],
    ["no sentences", { ...ACCEPTED, sentences: [] }],
    ["a fallback reason", { ...ACCEPTED, fallback_reason: "narrative request failed" }],
    ["no fallback field", { ...ACCEPTED, fallback_reason: undefined }],
    ["the canonical source", { ...ACCEPTED, source: "deterministic" }],
  ])("renders nothing for a payload with %s", (_name, payload) => {
    const { container } = render(
      <NarrativePanel narrative={payload as unknown as InvestigationNarrative} />,
    );
    expect(container).toBeEmptyDOMElement();
  });

  it("names another provider as it is and shows markup as plain text", () => {
    const text = "<img src=x onerror=alert(1)>";
    render(
      <NarrativePanel
        narrative={{
          ...ACCEPTED,
          source: "ollama",
          sentences: [{ ...ACCEPTED.sentences[0], text }],
        }}
      />,
    );
    const panel = screen.getByTestId("narrative-panel");
    expect(panel).toHaveTextContent("Written by ollama");
    expect(panel).toHaveTextContent(text);
    expect(panel.querySelector("img")).toBeNull();
  });

  it("uses the same fields as the API", () => {
    expect(sameFields).toBe(true);
    expect(JSON.stringify(fixture)).not.toContain("rejected_drafts");
  });
});

describe("report source label", () => {
  it.each(["deterministic", "llm", "mixed", "deterministic_fallback", "some_future_value"])(
    "shows %s as the source of the report",
    (mode) => {
      render(<AgentTimeline traces={[]} executionMode={mode} />);
      expect(screen.getByText(`report source: ${mode}`)).toBeInTheDocument();
    },
  );

  it("stays deterministic on the case page when Gemini wrote only the narrative", async () => {
    await renderCasePage(ACCEPTED);
    expect(screen.getByTestId("narrative-panel")).toBeInTheDocument();
    expect(screen.getByText("report source: deterministic")).toBeInTheDocument();
  });
});
