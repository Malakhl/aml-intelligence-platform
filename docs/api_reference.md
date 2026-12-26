# FastAPI REST, SSE & SAR Export API Reference

Base prefix: `/api/v1` (OpenAPI 3.1 interactive docs available at `/docs` and `/redoc`).

## Security, Tracing & Error Semantics

- **Correlation Tracing**: Every request and response attaches `X-Request-ID` (propagates sanitized client header or generates a UUID hex token).
- **RFC 7807 Errors (`application/problem+json`)**: All `4xx`/`5xx` responses conform to `ProblemDetail`:
  ```json
  {
    "type": "https://aml-platform.local/errors/403",
    "title": "Forbidden",
    "status": 403,
    "detail": "Evaluation ground-truth audit endpoint is disabled (ENABLE_EVALUATION_LABEL_ENDPOINT=false).",
    "request_id": "req-1234"
  }
  ```
- **Optional Auth (`API_AUTH_KEY`)**: When `API_AUTH_KEY` is configured in `.env`, all endpoints except `GET /api/v1/health` require a constant-time verified `X-API-Key` header (returning RFC 7807 `401` on missing/invalid keys).
- **Network exposure**: Docker Compose publishes every port on `127.0.0.1`. Set `API_AUTH_KEY` before changing `BIND_ADDRESS`. There are no user accounts: `actor` is a name typed by the analyst, not a verified identity.
- **Provider errors**: with `LLM_PROVIDER=gemini`, failures during a run fall back to the deterministic provider. A provider that is not configured returns `503`.
- **Database changes**: the API refuses to start on an existing database that lacks columns, unless `DB_AUTO_MIGRATE=true`.
- **CORS (`API_CORS_ORIGINS`)**: Defaults to `http://localhost:5173,http://127.0.0.1:5173` (extended in Docker Compose with `:3000`).
- **Ground-Truth Isolation**: `EvaluationLabelRepository` is exclusively imported by `routers/evaluation.py`; operational routes never return `isFraud`, `isFlaggedFraud`, `proxy_ground_truth`, or `class`.

---

## Complete Endpoint Catalog (19 Routes)

| Method | Path | Purpose | Key Parameters / Payload | Response Schema |
| :--- | :--- | :--- | :--- | :--- |
| `GET` | `/api/v1/health` | Liveness & dependency readiness (open even with `API_AUTH_KEY`) | — | `HealthResponse` (SQLite, MLflow, Neo4j, LLM provider) |
| `GET` | `/api/v1/datasets` | List datasets, split boundaries, tier counts & caveats | — | `list[DatasetMetadataResponse]` |
| `POST` | `/api/v1/datasets/{dataset_id}/ingest` | Launch background schema validation / temporal ingest | `IngestRequest` (`dry_run`, `skip_neo4j`, `profile`) | `JobStatusResponse` (`202 Accepted`) |
| `GET` | `/api/v1/datasets/jobs/{job_id}` | Poll background ingestion job progress | `job_id` | `JobStatusResponse` |
| `GET` | `/api/v1/models` | List trained baselines, ablation tracks & MLflow runs | `dataset_id`, `feature_track` | `list[ModelRunSummary]` |
| `GET` | `/api/v1/models/{run_id}/evaluation` | Full metrics, `per_step_drift`, calibration & `global_shap` | `run_id` | `ModelEvaluationDetail` |
| `GET` | `/api/v1/alerts` | Server-paginated triage queue (zero ground truth) | `dataset_id`, `split`, `risk_tier`, `min_score`, `sort_by`, `sort_order`, `page` ($\ge 1$), `page_size` ($\le 200$) | `PaginatedAlertsResponse` |
| `POST` | `/api/v1/analyze` | Score & explain record via Common Interface | `AnalyzeRequest` (`dataset_id`, `record_id`, `feature_track`, `hops`, `max_nodes`, `top_k`) | `CanonicalRiskAssessment` |
| `GET` | `/api/v1/cases/{dataset_id}/{record_id}` | Unified forensic case packet + patterns + latest investigation | `hops` (1–3), `max_nodes`, `top_k`, `feature_track` | `CaseDetailResponse` |
| `GET` | `/api/v1/graph/{dataset_id}/{record_id}` | Discriminated k-hop causal subgraph (`PaySimAccountGraphPayload \| EllipticTxGraphPayload`) | `hops` (1–3), `max_nodes` (1–200) | `GraphSubgraphPayload` |
| `GET` | `/api/v1/patterns/{dataset_id}/{record_id}` | Deterministic 6-motif structural graph pattern scan | `hops` (1–3), `max_nodes` (1–200) | `PatternDetectionReport` |
| `GET` | `/api/v1/investigations` | Paginated persisted multi-agent investigations | `dataset_id`, `record_id`, `page`, `page_size` | `PaginatedInvestigationsResponse` |
| `POST` | `/api/v1/investigations/{dataset_id}/{record_id}/run` | Execute 4-agent LangGraph investigation & persist SQLite traces | `InvestigationRunRequest` (`mode`: `auto \| deterministic`, `hops`, `max_nodes`) | `InvestigationDetailResponse` |
| `GET` | `/api/v1/investigations/{investigation_id}/stream` | Replay of the recorded agent steps as Server-Sent Events, after the run has finished | `investigation_id` | `text/event-stream` |
| `PATCH` | `/api/v1/investigations/{investigation_id}/disposition` | Update human analyst sign-off & append immutable audit log | `DispositionRequest` (`disposition`, `notes`, `actor`, optional `expected_updated_at`; `409` if the investigation changed since) | `InvestigationDetailResponse` |
| `GET` | `/api/v1/reports` | List available SAR reports | `dataset_id`, `page`, `page_size` | `PaginatedReportsResponse` |
| `GET` | `/api/v1/reports/{investigation_id}` | Preview 12-section structured SAR JSON packet | `investigation_id` (`^[A-Za-z0-9_\-]+$`) | `StructuredSarReport` |
| `GET` | `/api/v1/reports/{investigation_id}/export` | Download sanitized SAR export attachment | `format` (`json \| html \| pdf`) | `application/json`, `text/html; charset=utf-8`, or `application/pdf` |
| `GET` | `/api/v1/evaluation/labels/{dataset_id}/{record_id}` | Isolated research-audit ground truth (`403` when `ENABLE_EVALUATION_LABEL_ENDPOINT=false`) | `dataset_id`, `record_id` | `EvaluationLabelAuditDTO` |

---

## SSE Event Format (`/api/v1/investigations/{investigation_id}/stream`)

The run endpoint returns when the investigation is complete; this stream then replays its stored steps. It does not show live progress.

Each step emits structured JSON `event:` / `data:` frames and terminates immediately after `done`:

```text
event: agent_started
data: {"investigation_id": "inv_...", "agent_name": "triage_agent", "step_order": 1, "iteration": 0}

event: agent_completed
data: {"investigation_id": "inv_...", "agent_name": "triage_agent", "step_order": 1, "iteration": 0, "latency_ms": 14.2, "token_usage": null}

event: done
data: {"investigation_id": "inv_...", "status": "COMPLETED", "grounding_verified": true, "recommended_action": "ESCALATE_STR_REVIEW"}
```

## SAR Export Guarantees (`backend/src/reporting/sar_exporter.py`)
- Strict structural separation of `raw_quantitative_evidence` (identifiers, pattern findings, calibrated probabilities, TreeSHAP) from `compiled_agent_narrative`, `analyst_review` (explicitly marking incomplete sign-offs), and `disclaimers_and_limitations`.
- Jinja2 autoescaping (`render_sar_html`) prevents HTML/XSS injection; pure-Python `fpdf2` (`render_sar_pdf`) wraps long unbroken record IDs and normalizes Unicode punctuation safely.
- `_SAFE_ID_RE` validation prevents path traversal or `Content-Disposition` header injection on `/export`.
