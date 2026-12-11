import type {
  AlertQueueItem,
  AnalyzeRequest,
  CanonicalRiskAssessment,
  CaseDetailResponse,
  DatasetId,
  DatasetMetadataResponse,
  DispositionRequest,
  EvaluationLabelAuditDTO,
  GraphSubgraphPayload,
  HealthResponse,
  IngestRequest,
  InvestigationDetailResponse,
  InvestigationRunRequest,
  JobStatusResponse,
  ModelEvaluationDetail,
  ModelRunSummary,
  PaginatedAlertsResponse,
  PaginatedInvestigationsResponse,
  PaginatedReportsResponse,
  PatternDetectionReport,
  PlanQueryRequest,
  PlanQueryResponse,
  ProblemDetail,
  SseInvestigationEvent,
  StructuredSarReport,
} from "../types/aml";

const rawBase =
  import.meta.env.VITE_API_BASE_URL !== undefined
    ? String(import.meta.env.VITE_API_BASE_URL)
    : "http://127.0.0.1:8000";

export const API_BASE_URL = rawBase.trim().replace(/\/+$/, "");

let runtimeApiKey: string = String(import.meta.env.VITE_API_AUTH_KEY ?? "").trim();

export function setRuntimeApiKey(key: string): void {
  runtimeApiKey = key.trim();
}

export function getRuntimeApiKey(): string {
  return runtimeApiKey;
}

export class ApiProblemError extends Error {
  public readonly status: number;
  public readonly problem: ProblemDetail | null;
  public readonly requestId: string | null;

  constructor(
    message: string,
    status: number,
    problem: ProblemDetail | null = null,
    requestId: string | null = null,
  ) {
    super(message);
    this.name = "ApiProblemError";
    this.status = status;
    this.problem = problem;
    this.requestId = requestId ?? problem?.request_id ?? null;
  }
}

export function buildApiUrl(path: string, params?: Record<string, string | number | boolean | undefined | null>): string {
  const normalizedPath = path.startsWith("/") ? path : `/${path}`;
  const fullPath = `${API_BASE_URL}/api/v1${normalizedPath}`;
  if (!params) {
    return fullPath;
  }
  const search = new URLSearchParams();
  for (const [k, v] of Object.entries(params)) {
    if (v !== undefined && v !== null && String(v) !== "") {
      search.set(k, String(v));
    }
  }
  const qs = search.toString();
  return qs ? `${fullPath}?${qs}` : fullPath;
}

function buildHeaders(extra?: HeadersInit): Headers {
  const headers = new Headers(extra);
  if (runtimeApiKey) {
    headers.set("X-API-Key", runtimeApiKey);
  }
  return headers;
}

async function parseErrorResponse(resp: Response): Promise<never> {
  const headerReqId = resp.headers.get("X-Request-ID");
  const contentType = resp.headers.get("content-type") ?? "";
  let parsed: ProblemDetail | null = null;
  let fallbackText = "";

  if (contentType.includes("json")) {
    try {
      const candidate = (await resp.json()) as Partial<ProblemDetail>;
      if (candidate && typeof candidate.detail === "string" && typeof candidate.title === "string") {
        parsed = {
          type: candidate.type ?? `https://aml-platform.local/errors/${resp.status}`,
          title: candidate.title,
          status: candidate.status ?? resp.status,
          detail: candidate.detail,
          request_id: candidate.request_id ?? headerReqId ?? "",
        };
      }
    } catch {
      parsed = null;
    }
  } else {
    try {
      fallbackText = await resp.text();
    } catch {
      fallbackText = "";
    }
  }

  const msg = parsed
    ? `${parsed.title} (${parsed.status}): ${parsed.detail}`
    : fallbackText || `HTTP ${resp.status} ${resp.statusText}`;
  throw new ApiProblemError(msg, resp.status, parsed, headerReqId);
}

async function apiJson<T>(
  path: string,
  options?: {
    method?: string;
    params?: Record<string, string | number | boolean | undefined | null>;
    body?: unknown;
    signal?: AbortSignal;
  },
): Promise<T> {
  const url = buildApiUrl(path, options?.params);
  const headers = buildHeaders(
    options?.body !== undefined ? { "Content-Type": "application/json" } : undefined,
  );
  const resp = await fetch(url, {
    method: options?.method ?? "GET",
    headers,
    body: options?.body !== undefined ? JSON.stringify(options.body) : undefined,
    signal: options?.signal,
  });
  if (!resp.ok) {
    return parseErrorResponse(resp);
  }
  return (await resp.json()) as T;
}

// 1. Health & Datasets
export function fetchHealth(signal?: AbortSignal): Promise<HealthResponse> {
  return apiJson<HealthResponse>("/health", { signal });
}

export function fetchDatasets(signal?: AbortSignal): Promise<DatasetMetadataResponse[]> {
  return apiJson<DatasetMetadataResponse[]>("/datasets", { signal });
}

export function triggerIngest(
  datasetId: DatasetId,
  payload: IngestRequest,
): Promise<JobStatusResponse> {
  return apiJson<JobStatusResponse>(`/datasets/${encodeURIComponent(datasetId)}/ingest`, {
    method: "POST",
    body: payload,
  });
}

export function fetchIngestJob(jobId: string, signal?: AbortSignal): Promise<JobStatusResponse> {
  return apiJson<JobStatusResponse>(`/datasets/jobs/${encodeURIComponent(jobId)}`, { signal });
}

// 2. Models & Evaluations
export function fetchModels(
  params?: { dataset_id?: DatasetId; feature_track?: string },
  signal?: AbortSignal,
): Promise<ModelRunSummary[]> {
  return apiJson<ModelRunSummary[]>("/models", { params, signal });
}

export function fetchModelEvaluation(runId: string, signal?: AbortSignal): Promise<ModelEvaluationDetail> {
  return apiJson<ModelEvaluationDetail>(`/models/${encodeURIComponent(runId)}/evaluation`, { signal });
}

// 3. Alerts, Scoring & Case Details
export interface AlertsQueryParams {
  dataset_id: DatasetId;
  split?: string;
  risk_tier?: string;
  min_score?: number;
  sort_by?: "risk_score" | "temporal_index" | "calibrated_probability" | "graph_contrib_ratio";
  sort_order?: "asc" | "desc";
  page?: number;
  page_size?: number;
}

export function fetchAlerts(
  params: AlertsQueryParams,
  signal?: AbortSignal,
): Promise<PaginatedAlertsResponse> {
  return apiJson<PaginatedAlertsResponse>("/alerts", {
    params: { ...params },
    signal,
  });
}

export function analyzeRecord(payload: AnalyzeRequest): Promise<CanonicalRiskAssessment> {
  return apiJson<CanonicalRiskAssessment>("/analyze", { method: "POST", body: payload });
}

export function fetchCaseDetail(
  datasetId: DatasetId,
  recordId: string,
  params?: { hops?: number; max_nodes?: number; top_k?: number; feature_track?: string },
  signal?: AbortSignal,
): Promise<CaseDetailResponse> {
  return apiJson<CaseDetailResponse>(
    `/cases/${encodeURIComponent(datasetId)}/${encodeURIComponent(recordId)}`,
    { params, signal },
  );
}

// 4. Isolated Graph Subgraph & Deterministic Pattern Detection
export function fetchSubgraph(
  datasetId: DatasetId,
  recordId: string,
  params?: { hops?: number; max_nodes?: number },
  signal?: AbortSignal,
): Promise<GraphSubgraphPayload> {
  return apiJson<GraphSubgraphPayload>(
    `/graph/${encodeURIComponent(datasetId)}/${encodeURIComponent(recordId)}`,
    { params, signal },
  );
}

export function fetchPatterns(
  datasetId: DatasetId,
  recordId: string,
  params?: { hops?: number; max_nodes?: number },
  signal?: AbortSignal,
): Promise<PatternDetectionReport> {
  return apiJson<PatternDetectionReport>(
    `/patterns/${encodeURIComponent(datasetId)}/${encodeURIComponent(recordId)}`,
    { params, signal },
  );
}

// 5. Investigations, SSE Streaming & Disposition
export function fetchInvestigations(
  params?: { dataset_id?: DatasetId; record_id?: string; page?: number; page_size?: number },
  signal?: AbortSignal,
): Promise<PaginatedInvestigationsResponse> {
  return apiJson<PaginatedInvestigationsResponse>("/investigations", { params, signal });
}

export function runInvestigation(
  datasetId: DatasetId,
  recordId: string,
  payload: InvestigationRunRequest = { mode: "auto" },
): Promise<InvestigationDetailResponse> {
  return apiJson<InvestigationDetailResponse>(
    `/investigations/${encodeURIComponent(datasetId)}/${encodeURIComponent(recordId)}/run`,
    { method: "POST", body: payload },
  );
}

export function runPlannedCopilotQuery(payload: PlanQueryRequest): Promise<PlanQueryResponse> {
  return apiJson<PlanQueryResponse>("/investigations/plan-query", {
    method: "POST",
    body: payload,
  });
}

export async function streamInvestigationEvents(
  investigationId: string,
  onEvent: (event: SseInvestigationEvent) => void,
  signal?: AbortSignal,
): Promise<void> {
  const url = buildApiUrl(`/investigations/${encodeURIComponent(investigationId)}/stream`);
  const resp = await fetch(url, {
    method: "GET",
    headers: buildHeaders({ Accept: "text/event-stream" }),
    signal,
  });
  if (!resp.ok) {
    await parseErrorResponse(resp);
  }
  if (!resp.body) {
    const raw = await resp.text();
    parseSseChunkBuffer(raw, onEvent);
    return;
  }

  const reader = resp.body.getReader();
  const decoder = new TextDecoder("utf-8");
  let buffer = "";
  let sawDone = false;
  try {
    while (!sawDone) {
      const { done, value } = await reader.read();
      if (done) {
        if (buffer.trim()) {
          sawDone = parseSseChunkBuffer(buffer + "\n\n", onEvent) || sawDone;
        }
        break;
      }
      buffer += decoder.decode(value, { stream: true });
      const parts = buffer.split("\n\n");
      buffer = parts.pop() ?? "";
      for (const block of parts) {
        if (parseSseBlock(block, onEvent) === "done") {
          sawDone = true;
          await reader.cancel();
          break;
        }
      }
    }
  } finally {
    reader.releaseLock();
  }
}

function parseSseChunkBuffer(text: string, onEvent: (ev: SseInvestigationEvent) => void): boolean {
  let sawDone = false;
  for (const block of text.split("\n\n")) {
    if (parseSseBlock(block, onEvent) === "done") {
      sawDone = true;
    }
  }
  return sawDone;
}

function parseSseBlock(block: string, onEvent: (ev: SseInvestigationEvent) => void): string | null {
  const trimmed = block.trim();
  if (!trimmed) return null;
  let eventName = "";
  const dataLines: string[] = [];
  for (const line of trimmed.split(/\r?\n/)) {
    if (line.startsWith("event:")) {
      eventName = line.slice(6).trim();
    } else if (line.startsWith("data:")) {
      dataLines.push(line.slice(5).trim());
    }
  }
  if (!eventName || dataLines.length === 0) return null;
  try {
    const parsedData = JSON.parse(dataLines.join("\n"));
    if (eventName === "agent_started" || eventName === "agent_completed" || eventName === "done") {
      onEvent({ event: eventName, data: parsedData } as SseInvestigationEvent);
      return eventName;
    }
  } catch {
    // Ignore malformed trailing heartbeat comment frames
  }
  return null;
}

export function updateDisposition(
  investigationId: string,
  payload: DispositionRequest,
): Promise<InvestigationDetailResponse> {
  return apiJson<InvestigationDetailResponse>(
    `/investigations/${encodeURIComponent(investigationId)}/disposition`,
    { method: "PATCH", body: payload },
  );
}

// 6. SAR Reports & Working Export Downloads
export function fetchReports(
  params?: { dataset_id?: DatasetId; page?: number; page_size?: number },
  signal?: AbortSignal,
): Promise<PaginatedReportsResponse> {
  return apiJson<PaginatedReportsResponse>("/reports", { params, signal });
}

export function fetchSarReport(investigationId: string, signal?: AbortSignal): Promise<StructuredSarReport> {
  return apiJson<StructuredSarReport>(`/reports/${encodeURIComponent(investigationId)}`, { signal });
}

export function getSarExportUrl(investigationId: string, format: "json" | "html" | "pdf"): string {
  return buildApiUrl(`/reports/${encodeURIComponent(investigationId)}/export`, { format });
}

export async function downloadSarExport(
  investigationId: string,
  format: "json" | "html" | "pdf",
): Promise<{ filename: string; bytes: number }> {
  const url = getSarExportUrl(investigationId, format);
  const resp = await fetch(url, {
    method: "GET",
    headers: buildHeaders(),
  });
  if (!resp.ok) {
    await parseErrorResponse(resp);
  }
  const blob = await resp.blob();
  const disposition = resp.headers.get("Content-Disposition") ?? "";
  const match = disposition.match(/filename="([^"]+)"/);
  const filename = match?.[1] ?? `sar_${investigationId}.${format}`;

  const objectUrl = URL.createObjectURL(blob);
  const anchor = document.createElement("a");
  anchor.href = objectUrl;
  anchor.download = filename;
  document.body.appendChild(anchor);
  try {
    anchor.click();
  } finally {
    anchor.remove();
    setTimeout(() => URL.revokeObjectURL(objectUrl), 1000);
  }

  return { filename, bytes: blob.size };
}

// 7. Strictly Gated Research Audit Evaluation Label Endpoint (403 by default)
export function fetchEvaluationLabel(
  datasetId: DatasetId,
  recordId: string,
  signal?: AbortSignal,
): Promise<EvaluationLabelAuditDTO> {
  return apiJson<EvaluationLabelAuditDTO>(
    `/evaluation/labels/${encodeURIComponent(datasetId)}/${encodeURIComponent(recordId)}`,
    { signal },
  );
}

export type { AlertQueueItem };
