# Master 2 AI Systems Engineering — Course Alignment & Projet 40 Mapping

> **Platform Scope:** **AI-Based Anti-Money Laundering Detection Platform** (*Dual-Ontology Graph Analytics, Explainable Machine Learning, Verified LangGraph Multi-Agent Investigation, and Standardized MCP / Dynamic Planning*).  
> **Non-Negotiable Epistemic Rule:** Across every layer below, PaySim (`isFraud`) and Elliptic (`illicit`) labels are strictly isolated from operational inference and represent behavioral proxy indicators ONLY—never legal proof of money laundering.

---

## 1. Tricolor System Architecture (Red = Untrusted/External, Grey = LLM Inference, Green = Deterministic Systems)

Following **AI Systems Engineering** trust-boundary discipline, the platform separates **untrusted external inputs / prompts (Red)**, **probabilistic LLM reasoning & planning nodes (Grey)**, and **deterministic verification, ML scoring, graph analytics, and persistence (Green)**:

```mermaid
flowchart TB
    %% Class styles strictly enforcing Tricolor security boundaries
    classDef redInput fill:#7f1d1d,stroke:#f87171,stroke-width:2px,color:#fef2f2
    classDef greyLlm fill:#334155,stroke:#94a3b8,stroke-width:2px,color:#f8fafc
    classDef greenDet fill:#064e3b,stroke:#34d399,stroke-width:2px,color:#ecfdf5

    subgraph ExternalPlane["Red Zone: External & Untrusted Inputs"]
        ANALYST["Analyst Open-Ended Questions & Dispositions<br/>(UI / REST / MCP Client Hosts)"]:::redInput
        RAWDATA["Raw CSV Streams (PaySim 6.36M / Elliptic 203K)<br/>Unvalidated External Payloads"]:::redInput
    end

    subgraph InferencePlane["Grey Zone: Probabilistic LLM Inference & Planning"]
        PLANNER["Dynamic Plan Generator (planner_copilot.py)<br/>LLM -> InvestigationPlan JSON (Literal ToolName)"]:::greyLlm
        AGENTS["LangGraph 4-Agent Cognitive Nodes<br/>Triage | Explainability | Compliance | Narrator V1->V2"]:::greyLlm
        JUDGE["Optional Binary 0/1 LLM-as-a-Judge<br/>(Strict 0/1 JSON Only)"]:::greyLlm
    end

    subgraph DeterministicPlane["Green Zone: Deterministic Execution, Contracts & Guardrails"]
        INGEST["Causal Temporal Splitters & Label Isolation<br/>(SQLite evaluation_labels strictly gated 403)"]:::greenDet
        ML["Calibrated XGBoost + TreeSHAP Engine<br/>(Zero Future Leakage, Zero Ground Truth)"]:::greenDet
        GRAPH["Neo4j Ontology-Isolated Subgraphs +<br/>NetworkX DiGraph & 6-Pattern Detector"]:::greenDet
        TOOLS["Closed Read-Only Tool Registry (aml_tools.py)<br/>+ MCP Server (FastMCP: stdio / streamable-http)"]:::greenDet
        LOOP["Bounded Execution Loop (max_turns=5)<br/>Fail-Fast Error Halting & Schema Validation"]:::greenDet
        VERIFIER["Closed-World Verifier Gate (verifier.py)<br/>25 Predicates, Entity-Path Binding, Contradictions"]:::greenDet
        RUBRIC["Deterministic Binary Rubric Sum (0..6)<br/>& JSON / HTML (XSS-safe) / PDF SAR Export"]:::greenDet
        DB[("Operational SQLite WAL<br/>investigations + traces + reflection_trace + audit_logs")]:::greenDet
    end

    RAWDATA --> INGEST --> ML
    INGEST --> GRAPH
    ANALYST --> PLANNER
    ANALYST --> TOOLS

    PLANNER -->|"Pydantic v2 Validation<br/>Rejects unknown tools"| LOOP
    LOOP <--> TOOLS
    TOOLS --> GRAPH
    TOOLS --> ML
    TOOLS --> AGENTS

    AGENTS -->|"Draft V1"| VERIFIER
    VERIFIER -->|"External Critique / Warnings<br/>(bounded retry_count < 1)"| AGENTS
    VERIFIER -->|"Verified V2 + Reflection Trace"| RUBRIC
    JUDGE -.->|"Overrides enforced in Python"| RUBRIC
    RUBRIC --> DB
    TOOLS --> DB
```

---

## 2. Chapter-by-Chapter Course Alignment (Chapters 1–5)

### Chapter 1 — Foundations, Autonomy Spectrum & Eval-Driven Engineering

| Course Concept | Platform Implementation | Exact Evidence & Code Location |
| :--- | :--- | :--- |
| **Autonomy Spectrum** *(Deterministic Workflow -> Router -> Bounded Orchestrator -> Planning Agent)* | The platform deliberately pairs **two controlled points** on the spectrum: (1) a fixed directed LangGraph `StateGraph` (`triage_agent` + `explainability_agent` -> `compliance_agent` -> `supervisor_narrator_agent` -> `_grounding_router`) for audit-grade SAR production, and (2) an interactive 2-phase `InvestigationPlan` orchestrator bounded by `max_turns=5` for analyst ad-hoc queries. | [backend/src/agents/graph.py](file:///c:/Users/user/Desktop/aml-detection-platform/backend/src/agents/graph.py), [backend/src/agents/planner_copilot.py](file:///c:/Users/user/Desktop/aml-detection-platform/backend/src/agents/planner_copilot.py) |
| **Paradoxe de l'entreprise** | LLMs are never trusted with numeric scoring, fraud classification, or high-volume batch inference. All 6.36M PaySim transfers and 203K Elliptic nodes are scored deterministically via **calibrated XGBoost + TreeSHAP + deterministic NetworkX pattern detection**, while agents/LLMs solely organize evidence, map `config/typologies.yaml`, and answer interactive questions inside strict deterministic guardrails. | [backend/src/ml/scoring.py](file:///c:/Users/user/Desktop/aml-detection-platform/backend/src/ml/scoring.py), [backend/src/graph/pattern_detector.py](file:///c:/Users/user/Desktop/aml-detection-platform/backend/src/graph/pattern_detector.py) |
| **Human-in-the-Loop (HITL) Review Queue** | Analysts inspect prioritized alerts (`GET /api/v1/alerts`), inspect graph/SHAP evidence (`GET /api/v1/cases/{ds}/{id}`), and record formal sign-off (`PATCH /api/v1/investigations/{id}/disposition` logged in `audit_logs`). SAR export explicitly marks `review_complete=False` and `INCOMPLETE` badges whenever disposition or notes remain missing. | [backend/src/api/routers/investigations.py](file:///c:/Users/user/Desktop/aml-detection-platform/backend/src/api/routers/investigations.py), [backend/src/reporting/sar_exporter.py](file:///c:/Users/user/Desktop/aml-detection-platform/backend/src/reporting/sar_exporter.py) |
| **Strict Pydantic v2 Contracts** | `StrictBaseModel` (`extra="forbid"`) enforces schemas across inputs, graph ontologies (`PaySimAccountGraphPayload` vs discriminated `EllipticTxGraphPayload`), agent outputs (`TriageFindings`, `ExplainabilityReport`, `ComplianceAssessment`, `InvestigationReport`), dynamic plans (`InvestigationPlan`), and SAR rubrics (`SarQualityRubric`). | [backend/src/domain/contracts.py](file:///c:/Users/user/Desktop/aml-detection-platform/backend/src/domain/contracts.py), [backend/src/agents/state.py](file:///c:/Users/user/Desktop/aml-detection-platform/backend/src/agents/state.py) |
| **Objective + Binary `0/1` Rubric Evaluation** | Avoids Likert 1–5 central-tendency bias and LLM position bias via **6 strict `Literal[0, 1]` criteria** (`SarQualityRubric`). Even in optional `LLM-as-a-Judge` mode, Python enforces `@model_validator` summation (`0..6`) and applies hard deterministic overrides on `zero_ground_truth_leakage` and `verifier_grounding_passed`. Reproducible CLI benchmarks also log PR-AUC, Recall@FPR, Precision@K, Brier, ECE, and per-step drift. | [backend/src/agents/rubric_evaluator.py](file:///c:/Users/user/Desktop/aml-detection-platform/backend/src/agents/rubric_evaluator.py), [scripts/run_evaluation.py](file:///c:/Users/user/Desktop/aml-detection-platform/scripts/run_evaluation.py) |
| **Execution Traces & Observability** | Every LangGraph node emits structured `trace_id`, `step_order`, `iteration`, `latency_ms`, and `token_usage` into SQLite `agent_execution_traces`; every Copilot query records `PlanExecutionTraceItem` (`step`, `timestamp`, `tool`, `args`, `duration_ms`, `status`); and FastAPI attaches `X-Request-ID` on all responses. | [backend/src/storage/repositories.py](file:///c:/Users/user/Desktop/aml-detection-platform/backend/src/storage/repositories.py), [backend/src/api/main.py](file:///c:/Users/user/Desktop/aml-detection-platform/backend/src/api/main.py) |

---

### Chapter 2 — Reflection & External Deterministic Feedback

Naive **LLM self-critique** suffers from shared blind spots where the same weights rationalize hallucinated figures or regulatory assertions. Our Supervisor Narrator implements **Reflection with External Deterministic Feedback**:

1. **Generator (`supervisor_narrator_agent` Pass 1 -> V1):** Compiles a candidate `InvestigationReport` pairing prose sentences 1-to-1 with `SentenceClaimBinding`s and `GroundedClaim`s.
2. **External Deterministic Critique (`verifier.py`):** Evaluates V1 out-of-band in pure deterministic Python across 25 allowlisted predicates (`PREDICATE_REGISTRY`), strict `ENTITY_PATH_MISMATCH` resolution (zero `eval()`), numeric contradiction interval checking, independent re-evaluation of `config/typologies.yaml` prerequisites, and ground-truth/qualitative hallucination regex scans (`KYC`, `offshore`, `isFraud`, etc.).
3. **Bounded Retry Loop (`_grounding_router`, `max_retries = 1`):** When V1 fails verification, diagnostics become `revision_feedback`, triggering **at most 1** bounded revision loop back through compliance/narrator synthesis (`V2`) so infinite agent loops are structurally impossible.
4. **Persisted Reflection Trace (`reflection_trace`):** Every pass (`V1`, Verifier diagnostic codes & warnings, critique feedback, `V2` verified result) is persisted inside SQLite trace payloads and surfaced on `InvestigationDetailResponse` and the **Agent Monitoring** UI drawer.

**Evidence:** [backend/src/agents/nodes/supervisor_narrator_agent.py](file:///c:/Users/user/Desktop/aml-detection-platform/backend/src/agents/nodes/supervisor_narrator_agent.py), [backend/src/agents/verifier.py](file:///c:/Users/user/Desktop/aml-detection-platform/backend/src/agents/verifier.py), [backend/src/agents/graph.py](file:///c:/Users/user/Desktop/aml-detection-platform/backend/src/agents/graph.py)

---

### Chapter 3 — Bounded Tool Use, Technical Prompting & Container Sandboxing

| Course Principle | Platform Implementation | Exact Evidence & Code Location |
| :--- | :--- | :--- |
| **Closed Tool Registry** | Only 5 explicit read-only / bounded investigation tools exist (`get_case_subgraph`, `detect_aml_patterns`, `get_shap_explanation`, `get_typology_rules`, `run_sar_investigation`). No arbitrary DB write, filesystem delete, or code-execution tools exist. | [backend/src/agents/aml_tools.py](file:///c:/Users/user/Desktop/aml-detection-platform/backend/src/agents/aml_tools.py) |
| **JSON Schema Introspection** | `build_tool_json_schemas()` uses `inspect.signature`, `typing.get_type_hints`, and Pydantic `TypeAdapter` to dynamically synthesize `parameters` JSON Schemas (`properties`, `required`, `additionalProperties: false`) directly from live typed Python functions—guaranteeing zero drift between schemas and code. | [backend/src/agents/aml_tools.py](file:///c:/Users/user/Desktop/aml-detection-platform/backend/src/agents/aml_tools.py) |
| **Docstrings as Technical Prompts** | Every tool & MCP callable documents explicit argument semantics, ontology guarantees, valid bounds (`hops: 1..3`), and concrete identifier format examples (`"ps_<64hex>_0000001_<16hex>"` vs `"230425980"`). | [backend/src/agents/aml_tools.py](file:///c:/Users/user/Desktop/aml-detection-platform/backend/src/agents/aml_tools.py), [backend/src/mcp_server.py](file:///c:/Users/user/Desktop/aml-detection-platform/backend/src/mcp_server.py) |
| **Hard `max_turns` & Fail-Fast Halting** | `run_planned_copilot_query(..., max_turns=5)` enforces an explicit integer budget (`1 <= max_turns <= 10`). Exceeding the budget stops cleanly (`halted_by_max_turns=True`), and any failing tool step immediately sets `halted_on_error=True` and marks downstream steps `skipped` so corrupt state never cascades. | [backend/src/agents/planner_copilot.py](file:///c:/Users/user/Desktop/aml-detection-platform/backend/src/agents/planner_copilot.py) |
| **Sandboxed Non-Root Runtime** | Instead of unsafe `exec()`, the backend executes inside a minimal non-root Docker container (`USER amluser`, UID `10001`, read-only `./config:ro` mount, zero baked secrets) alongside strict safe dotted-path resolution in `verifier.py`. | [docker/api.Dockerfile](file:///c:/Users/user/Desktop/aml-detection-platform/docker/api.Dockerfile), [docker-compose.yml](file:///c:/Users/user/Desktop/aml-detection-platform/docker-compose.yml) |

---

### Chapter 4 — Model Context Protocol (MCP): Solving $m \times n \rightarrow m + n$

Rather than writing custom REST glue per LLM host (Claude Desktop, Cursor, OpenAI Agents, local Ollama tool wrappers), `backend/src/mcp_server.py` exposes the AML platform over the open **Model Context Protocol (JSON-RPC 2.0)** using `FastMCP` (`MCPServer`):

- **Transports Supported:**
  - `--transport stdio`: Default local JSON-RPC 2.0 transport over stdin/stdout (logs isolated strictly to `stderr` via `core/logging.py`). Verified end-to-end by [scripts/verify_mcp_client.py](file:///c:/Users/user/Desktop/aml-detection-platform/scripts/verify_mcp_client.py).
  - `--transport streamable-http`: Standards-compliant remote HTTP/SSE MCP transport (`--host`, `--port`).
- **All 3 MCP Primitives Implemented:**
  1. **Tools (Model-controlled executable functions):**
     - `get_case_subgraph(dataset_id: str, record_id: str, hops: int = 2)` — queries bounded Neo4j Cypher subgraph (with causal Parquet fallback) + computes live `networkx.DiGraph` metrics.
     - `detect_aml_patterns(dataset_id: str, record_id: str)` — runs the deterministic 6-pattern AML detector.
     - `get_shap_explanation(dataset_id: str, record_id: str)` — retrieves calibrated score + TreeSHAP attributions + graph vs tabular share.
     - `run_sar_investigation(dataset_id: str, record_id: str, mode: str = "auto")` — triggers the verified 4-agent LangGraph SAR workflow.
  2. **Resources (Application-controlled read-only context URIs):**
     - `aml://typologies` — raw read-only YAML content of `config/typologies.yaml`.
     - `aml://case/{dataset_id}/{record_id}` — sanitized operational JSON case snapshot (strictly zero `isFraud`/`class`).
  3. **Prompts (User-controlled reusable analyst workflows):**
     - `sar_compliance_review(dataset_id: str, record_id: str)` — structured compliance review template anchoring dual-ontology discipline and non-proof caveats.

---

### Chapter 5 — Dynamic Planning, Multi-Agent Specialization & Intentional Rejections

1. **Two-Phase Dynamic Planning (`planner_copilot.py`):**
   - **Phase 1 (Plan Validation):** Translates open-ended analyst questions into an ordered `InvestigationPlan` (`plan: list[PlanStep] = Field(min_length=1)`), where `PlanStep.tool` is constrained to `ToolName = Literal[...]`. Any fabricated tool name raises a Pydantic v2 `ValidationError` *before* touching any data source.
   - **Phase 2 (Chained Bounded Execution):** Iterates step-by-step up to `max_turns`, chaining prior tool keys (`step k -> step k+1`), logging millisecond latencies, enforcing fail-fast halting, and synthesizing a sanitized answer grounded strictly in executed tool results (`POST /api/v1/investigations/plan-query`, interactive UI in `InvestigationsPage.tsx`).
2. **Specialized Multi-Agent Topology (`backend/src/agents/`):**
   - **Parallel Evidence Fan-Out (Isolated Contexts):** `triage_agent` receives ONLY subgraph & 6-pattern context; `explainability_agent` receives ONLY calibrated probability, risk score, and TreeSHAP attributions.
   - **Compliance & Supervisor Convergence:** `compliance_agent` maps observed signals to `config/typologies.yaml` rules and benign alternatives; `supervisor_narrator_agent` synthesizes 1-to-1 sentence bindings and passes control through `verifier.py`.

#### Intentional Architectural Rejections in Regulated Banking AML Compliance

1. **Why `Code as Action` (`exec()` / arbitrary Python generation) is INTENTIONALLY REJECTED:**
   - Executing LLM-synthesized Python against production transaction ledgers, Parquet stores, or Neo4j instances violates financial-institution security governance (arbitrary code execution, resource exhaustion, non-deterministic floating-point/regex side effects, and impossibility of statutory audit replay).
   - Instead, we expose **strictly typed, schema-validated bounded functions** (`aml_tools.py`), parameterized bounded Cypher (`LIMIT` + causal step constraints), deterministic `networkx.DiGraph` metrics, and an `eval()`-free dotted-path resolver (`resolve_evidence_path` in `verifier.py`).
2. **Why `All-to-All Mesh` Agent Topologies are INTENTIONALLY REJECTED:**
   - Unstructured many-to-many peer chats create combinatorial token explosions, race conditions on state mutation, non-deterministic execution ordering across runs, and muddied accountability during SAR audits.
   - Banking regulators (FinCEN / FATF / EU AMLA) require reproducible state transitions, bounded execution budgets (`max_retries = 1`, `max_turns = 5`), clear per-agent trace provenance (`agent_execution_traces`), and a single deterministic verification gate prior to SAR generation.

---

## 3. Projet 40 Technology & Research Requirements Matrix

| Projet 40 / Audit Component | Role in Platform | Verified Module / Artifact |
| :--- | :--- | :--- |
| **PaySim Dataset (6.36M transfers)** | Mobile money `account_transfer_network`, causal `[t-W, t-1]` velocity & balance features (`isFraud` strictly isolated). | [datasets/paysim_adapter.py](file:///c:/Users/user/Desktop/aml-detection-platform/backend/src/datasets/paysim_adapter.py), [features/paysim_features.py](file:///c:/Users/user/Desktop/aml-detection-platform/backend/src/features/paysim_features.py) |
| **Elliptic Bitcoin Dataset (203K nodes)** | Bitcoin `transaction_dependency_graph`, causal `<= t` topology keeping `"unknown"` nodes in $G_{\le t}$, excluding `"unknown"` from supervised loss/metrics. | [datasets/elliptic_adapter.py](file:///c:/Users/user/Desktop/aml-detection-platform/backend/src/datasets/elliptic_adapter.py), [features/elliptic_features.py](file:///c:/Users/user/Desktop/aml-detection-platform/backend/src/features/elliptic_features.py) |
| **NetworkX Graph Analytics** | Causal `k`-hop extraction + live `nx.DiGraph` ego-network metrics (`density`, `pagerank`, `in_degree_centrality`, `out_degree_centrality`, `weakly_connected_components`). | [graph/networkx_builder.py](file:///c:/Users/user/Desktop/aml-detection-platform/backend/src/graph/networkx_builder.py) |
| **Neo4j Property Graph** | Ontology-separated `:PaySimAccount`/`:PAYSIM_TRANSFER` and `:EllipticTx`/`:ELLIPTIC_FLOW` storage + bounded index-backed Cypher retrieval. | [graph/neo4j_schema.py](file:///c:/Users/user/Desktop/aml-detection-platform/backend/src/graph/neo4j_schema.py), [graph/neo4j_client.py](file:///c:/Users/user/Desktop/aml-detection-platform/backend/src/graph/neo4j_client.py) |
| **Calibrated ML + Baselines** | Rule, Logistic Regression, Random Forest, Isolation Forest, and XGBoost ablations with isotonic calibration, PR-AUC, Recall@FPR, Precision@K, Brier, ECE. | [ml/trainer.py](file:///c:/Users/user/Desktop/aml-detection-platform/backend/src/ml/trainer.py), [ml/calibration.py](file:///c:/Users/user/Desktop/aml-detection-platform/backend/src/ml/calibration.py), [ml/evaluation.py](file:///c:/Users/user/Desktop/aml-detection-platform/backend/src/ml/evaluation.py) |
| **TreeSHAP Explainability** | Local & global additive feature decomposition (`tabular` vs `graph_topology`), honest anonymization for `feat_2..feat_166`. | [xai/shap_engine.py](file:///c:/Users/user/Desktop/aml-detection-platform/backend/src/xai/shap_engine.py), [xai/feature_translator.py](file:///c:/Users/user/Desktop/aml-detection-platform/backend/src/xai/feature_translator.py) |
| **4-Agent LangGraph + Verifier + Reflection** | Parallel triage/XAI + compliance + closed-world narrator + deterministic `verifier.py` + `reflection_trace` + `SarQualityRubric` (`0..6`). | [agents/graph.py](file:///c:/Users/user/Desktop/aml-detection-platform/backend/src/agents/graph.py), [agents/verifier.py](file:///c:/Users/user/Desktop/aml-detection-platform/backend/src/agents/verifier.py), [agents/rubric_evaluator.py](file:///c:/Users/user/Desktop/aml-detection-platform/backend/src/agents/rubric_evaluator.py) |
| **MCP + Dynamic Pydantic v2 Planner** | Official MCP `FastMCP` server (`stdio` & `streamable-http`), verified client harness, `InvestigationPlan`, `POST /api/v1/investigations/plan-query`, Copilot UI. | [mcp_server.py](file:///c:/Users/user/Desktop/aml-detection-platform/backend/src/mcp_server.py), [agents/planner_copilot.py](file:///c:/Users/user/Desktop/aml-detection-platform/backend/src/agents/planner_copilot.py), [scripts/verify_mcp_client.py](file:///c:/Users/user/Desktop/aml-detection-platform/scripts/verify_mcp_client.py) |
| **FastAPI, React TS, MLflow & Docker** | REST + SSE + RFC 7807 API, SAR JSON/HTML/PDF export, Vite/React + Cytoscape.js + Recharts workbench, MLflow tracking, multi-service Docker Compose. | [api/main.py](file:///c:/Users/user/Desktop/aml-detection-platform/backend/src/api/main.py), [frontend/src/pages/InvestigationsPage.tsx](file:///c:/Users/user/Desktop/aml-detection-platform/frontend/src/pages/InvestigationsPage.tsx), [docker-compose.yml](file:///c:/Users/user/Desktop/aml-detection-platform/docker-compose.yml) |
