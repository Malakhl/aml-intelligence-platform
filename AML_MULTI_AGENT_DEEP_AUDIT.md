# Deep Audit of Existing AML Multi-Agent System (Phase 1 Diagnostic)

**Audit Target:** `c:\Users\user\Desktop\aml-detection-platform\backend\src\agents\` (plus orchestrating API routes and test suites)  
**Audit Date:** 2026-12-06  
**Scope & Rules Compliance:** Strictly read-only diagnostic audit conducted directly from source code, runtime configuration (`Settings()`), read-only SQLite trace inspection, live Ollama socket check, and test inspection. Zero existing codebase files were modified or refactored.

**Allowed Status Legend (Strictly Enforced):**
- `VERIFIED`: Confirmed directly in inspected source code, configuration, tests, or read-only runtime telemetry.
- `PARTIALLY VERIFIED`: Implementation exists and executes under specific constraints (e.g., deterministic mode or mocked HTTP transport), but full live behavior or independent reasoning is incomplete.
- `NOT VERIFIED`: Runtime path exists in code (`OllamaLLMProvider`, `OpenAILLMProvider`), yet live end-to-end execution could not be confirmed (`ollama_available=False`, `openai_api_key=None`).
- `FAILED`: Concrete bug, unfulfilled architectural expectation, silent gap, or documentation-vs-code divergence observed directly.

---

## 1. Executive Summary

| Audit Dimension | Status | Core Evidence-Based Verdict |
| :--- | :--- | :--- |
| **LangGraph StateGraph Structure** | `VERIFIED` | Genuine LangGraph `StateGraph(InvestigationState)` with `MemorySaver` (`agents/graph.py` L44–64): parallel fan-out `START -> {triage_agent, explainability_agent}`, join edge `-> compliance_agent -> supervisor_narrator_agent`, and bounded 1-retry conditional edge back to `compliance_agent`. |
| **Actual Agent Autonomy & LLM Execution** | `FAILED` | Despite having LLM system prompts and `Ollama`/`OpenAI` HTTP adapters, **every agent pre-computes its complete answer (`det_payload`) in Python and injects `grounded_candidate: det_payload` directly into `user_prompt`** (`_common.py` L80–103; all 4 node files). Under current host config (`LLM_PROVIDER=deterministic`, `ollama_available=False`, `openai_key_set=False`), **zero LLM calls occur** (`DeterministicLLMProvider` validates `context_payload` directly, ignoring prompts). Even in `LLM` mode, the LLM is handed the solved output JSON rather than synthesizing from raw evidence. |
| **Runtime Resilience & Silent Fallback Behavior** | `FAILED` | No agent wraps `run_structured_step(...)` in `try/except ProviderConfigError`. Contrary to the enum name `deterministic_fallback`, **there is no automatic runtime fallback if Ollama/OpenAI fails, times out, or emits invalid JSON**—an external LLM failure crashes the entire investigation run (`HTTP 503`). Instead, `"deterministic_fallback"` simply records when `LLM_PROVIDER=deterministic` or `mode="deterministic"` was selected upfront. |
| **Verifier Rigor & Anti-Hallucination** | `PARTIALLY VERIFIED` | `agents/verifier.py` (979 lines) enforces strong closed-world structural guarantees in the 3 core report sections: 25 allowlisted predicates (`PREDICATE_REGISTRY`), strict entity-path ownership (`ENTITY_PATH_MISMATCH`), numeric contradiction intervals (`_detect_contradictions`), ground-truth/qualitative regex blocklists, and canonical sentence binding (`UNGROUNDED_NARRATIVE_ASSERTION`). **Concrete gaps:** `"NO_TYPOLOGY_MATCH"` skips false-omission checks (`L872`), non-core prose (`benign_alternatives`, `explanation_notes`, `structural_summary`) is not number/entity bound (`L932–944`), failed claim IDs still pollute `claim_by_id` (`L779`), and verbatim canonical-string equality (`L579`, `L843`) blocks legitimate LLM natural-language synthesis. |
| **Retry Loop & Inter-Agent Collaboration** | `FAILED` | `_grounding_router` (`graph.py` L31–35) routes ALL verification failures back only to `compliance_agent`. Failed claims originating in `triage_agent` or `explainability_agent` are **never re-run** and remain frozen in state; meanwhile deterministic `compliance_agent` explicitly discards upstream agents (`del triage_findings, explainability_report`, `compliance_agent.py` L49) and ignores `revision_feedback`. |

---

## 2. Actual Agent Inventory

Inspecting every file in `backend/src/agents/` (`16` Python files) confirms there are **exactly 4 agent nodes** plus **1 deterministic verification gate** (`verifier.py`, called inside Node 4 rather than modeled as a separate LangGraph node). Zero hidden or extra subagents exist.

| Agent / Component Name | File & Function / Class | Role & Actual Processing Mode | Consumed State (`InvestigationState`) | Written State Keys | Upstream Dependency Usage | LLM Call Executed Today? |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **`triage_agent`** | `nodes/triage_agent.py`<br>`triage_agent_node` (L351–403)<br>`build_deterministic_triage_payload` (L272–348) | Deterministically extracts ontology-specific subgraph claims + top 3 pattern claims (`DETECTED_GRAPH_PATTERN`, `PATTERN_HAS_RULE_STRENGTH`), wraps into `det_payload`, calls `run_structured_step` (`TriageFindings`). | `assessment`, `pattern_report` | `triage_findings`, `traces` (`[trace]`) | None (parallel entry node from `START`). | **None** in default runtime (`DeterministicLLMProvider`). In `LLM` mode, passes `grounded_candidate: det_payload` in prompt. |
| **`explainability_agent`** | `nodes/explainability_agent.py`<br>`explainability_agent_node` (L142–191)<br>`build_deterministic_explainability_payload` (L20–139) | Deterministically encodes risk score, calibrated prob, tier, graph ratio, SHAP base, top-5 SHAP & raw values, computes top-K anonymized share (`anon_abs / total_abs`), calls `run_structured_step` (`ExplainabilityReport`). | `assessment` | `explainability_report`, `traces` (`[trace]`) | None (parallel entry node from `START`). | **None** in default runtime. In `LLM` mode, passes `grounded_candidate: det_payload` in prompt. |
| **`compliance_agent`** | `nodes/compliance_agent.py`<br>`compliance_agent_node` (L152–220)<br>`build_deterministic_compliance_payload` (L40–149) | Evaluates `config/typologies.yaml` via `evaluate_typology_prerequisites()` & `expected_disposition_for_assessment()`, assigns dataset benign alternatives & combined disclaimers, calls `run_structured_step` (`ComplianceAssessment`). | `assessment`, `pattern_report`, `typology_rules`, `triage_findings`, `explainability_report`, `revision_feedback`, `retry_count` | `compliance_assessment`, `retry_count`, `traces` (`[trace]`) | **Ignored in deterministic logic** (`del triage_findings, explainability_report`, L49; `revision_feedback` unused in `det_payload`). Passed as strings into optional LLM context alongside solved `grounded_candidate`. | **None** in default runtime. Retries recompute identical `det_payload`. |
| **`supervisor_narrator_agent`** | `nodes/supervisor_narrator_agent.py`<br>`supervisor_narrator_agent_node` (L163–257)<br>`compile_closed_world_report` (L31–160) | Picks fixed `claim_id`s (`ex_risk_score`, `tr_ps_*`, `tr_pat_0_*`) to compile `InvestigationReport` + 1-to-1 `SentenceClaimBinding`s, calls `run_structured_step`, then calls `verify_investigation_report()`. | Full `InvestigationState` | `final_report`, `verification_result`, `grounding_passed`, `grounding_warnings`, `revision_feedback`, `traces` (`[trace]`) | Consumes `triage_findings`, `explainability_report`, `compliance_assessment` by hard-coded `claim_id` prefixes (L49–79) and strings (`explanation_notes`, `benign_alternatives`). | **None** in default runtime. Also acts as **host for Verifier Gate** (`L197–203`). |
| **Deterministic Gate** *(Not a separate graph node)* | `verifier.py`<br>`verify_investigation_report` (L725–953) | Invoked synchronously inside `supervisor_narrator_agent_node` (L197–203) to validate `InvestigationReport` + unused `extra_claims`. | `report_dict`, `assessment`, `pattern_report`, `typology_rules`, `extra_claims` | Returns `VerificationResult` to Node 4 (sets `grounding_passed`, `grounding_warnings`, `revision_feedback`). | Validates compiled claims against raw `assessment`, `pattern_report`, and `typology_rules`. | **Never** (100% pure deterministic Python). |

### Supporting Infrastructure Inventory (`backend/src/agents/`)
- `state.py` (L1–214): Defines `CANONICAL_AGENT_NAMES`, 25-value `PredicateName` `Literal`, `EvidenceReference`, `StructuredProposition`, `GroundedClaim`, `SentenceClaimBinding`, `TypologyMappingItem`, `RecommendedStepItem`, `TriageFindings`, `ExplainabilityReport`, `ComplianceAssessment`, `VerificationDiagnostic`, `VerificationResult`, `InvestigationReport`, and `InvestigationState(TypedDict)`. Zero ground-truth fields exist anywhere in state.
- `nodes/_common.py` (L1–125): Defines `make_grounded_claim`, `make_ref`, `run_structured_step`, and `build_trace_record`.
- `providers/base.py`, `deterministic.py`, `factory.py`, `ollama_adapter.py`, `openai_adapter.py`: Environment-driven factory + provider adapters (`create_llm_provider`, L14–37). Notice `LLMCompletionResult` in `base.py` (L42–50) is **unused dead code**.

---

## 3. Actual Workflow Diagram

Comparing code (`agents/graph.py` L44–64) against documentation (`docs/agent_protocol.md` L8–14) reveals a **documentation discrepancy**: `docs/agent_protocol.md` draws sequential `triage_agent -> explainability_agent -> compliance_agent`, whereas **actual code executes `triage_agent` and `explainability_agent` in a parallel superstep from `START`**. Furthermore, live SQLite traces (`data/db/aml_ops.db`) confirm LangGraph actually executes `"explainability_agent"` (`step_order=1`) before `"triage_agent"` (`step_order=2`) inside that parallel superstep.

```mermaid
flowchart TD
    Entry["run_investigation() / POST /api/v1/investigations/{ds}/{id}/run<br/>Initializes read-only assessment, pattern_report, typology_rules<br/>(Pre-selects Deterministic OR Ollama/OpenAI upfront)"] --> START((START))

    START -->|"Superstep 1 (Parallel Fan-Out)"| Explain["explainability_agent_node<br/>(SQLite step_order: 1)<br/>Writes: explainability_report + traces"]
    START -->|"Superstep 1 (Parallel Fan-Out)"| Triage["triage_agent_node<br/>(SQLite step_order: 2)<br/>Writes: triage_findings + traces"]

    Explain -->|"Fan-In Barrier"| Comp["compliance_agent_node<br/>(SQLite step_order: 3 / retry: 5)<br/>Note: det logic deletes upstream refs;<br/>increments retry_count if revision_feedback != None"]
    Triage -->|"Fan-In Barrier"| Comp

    Comp --> Sup["supervisor_narrator_agent_node<br/>(SQLite step_order: 4 / retry: 6)<br/>1. compile_closed_world_report(state)<br/>2. run_structured_step(provider)<br/>3. verify_investigation_report()"]

    Sup --> Router{"_grounding_router(state)<br/>not grounding_passed and retry_count < 1?"}
    Router -->|"True (retry_compliance)<br/>Bugs: cannot fix frozen triage/explain errors;<br/>det compliance ignores feedback"| Comp
    Router -->|"False (complete): passed OR retry_count >= 1"| END_NODE((END))

    END_NODE -->|"Persist to SQLite (COMPLETED / COMPLETED_WITH_WARNINGS)"| DB[("investigations + agent_execution_traces")]
    DB -->|"Separate subsequent HTTP GET /{id}/stream"| SSE["Post-hoc SSE Replay"]
```

### Verified Execution Semantics (`agents/graph.py`)
1. **Exact Execution Order (`graph.py` L50–64):**
   - **Superstep 1 (Parallel):** `triage_agent` & `explainability_agent` execute concurrently from `START` (`traces` combined via `Annotated[list[dict[str, Any]], operator.add]`, `state.py` L214). Inspecting all 3 persisted investigations in live `data/db/aml_ops.db` shows `explainability_agent` consistently lands at `step_order=1` and `triage_agent` at `step_order=2`.
   - **Superstep 2 (Sequential Join):** `compliance_agent` waits for both parallel branches (`builder.add_edge(["triage_agent", "explainability_agent"], "compliance_agent")`, L53).
   - **Superstep 3 (Compilation + Verification):** `supervisor_narrator_agent` compiles the closed-world report (`L177`), calls the configured provider (`L189`), and runs `verify_investigation_report()` (`L197–203`).
   - **Conditional Routing (`_grounding_router`, L31–35):** If `grounding_passed == False` and `retry_count < 1`, routes to `"retry_compliance"` (`compliance_agent`), increments `retry_count` to `1` (`compliance_agent.py` L166–167), and re-runs `supervisor_narrator_agent` (`iteration=2`). When `retry_count >= 1`, routes to `END` regardless of verification result, assigning `status = "COMPLETED_WITH_WARNINGS"` (`graph.py` L124).
2. **State Persistence & Failure Handling:** Uses an ephemeral in-memory `MemorySaver()` per invocation (`graph.py` L63–64); `supervisor_narrator_agent_node` catches Pydantic `ValidationError` cleanly (turning it into `grounding_passed=False` with `"SCHEMA_VALIDATION_ERROR"`, L204–228), **but does NOT catch `ProviderConfigError`**, so external HTTP/timeout/JSON errors from Ollama or OpenAI abort the entire graph and raise HTTP `503`.
3. **Can the Verifier Block an Invalid Result?**
   - **Marks Invalidity (`VERIFIED`), Does NOT Hard-Reject HTTP Persistence (`PARTIALLY VERIFIED`):** On verification failure (even after 1 retry), the workflow completes with `grounding_verified = False`, `status = "COMPLETED_WITH_WARNINGS"`, non-empty `grounding_warnings`, and `verified_claim_ids = []` (`verifier.py` L952), **still persisting and returning the unverified `final_report` in SQLite and API/SAR outputs** (`graph.py` L124–163; `test_agents_deterministic.py` L868–872). In `sar_exporter.py` (L468–472), it renders a red `GROUNDING WARNINGS` badge rather than suppressing export.

---

## 4. Agent-by-Agent Technical Audit

### 4.1 Agent 1: `triage_agent` (`backend/src/agents/nodes/triage_agent.py`)

| Criterion | Finding |
| :--- | :--- |
| **Input** | `InvestigationState["assessment"]` (`CanonicalRiskAssessment`: `dataset_id`, `graph_ontology`, `temporal_index`, `subgraph` nodes/edges) and `InvestigationState["pattern_report"]` (`PatternDetectionReport`: `patterns_detected`, `pattern_counts`, `disclaimer`). |
| **Processing** | Calls `build_deterministic_triage_payload(assessment, pattern_report)` (`L272–348`): builds `HAS_TEMPORAL_INDEX`; branches on `DatasetId.PAYSIM` (`_build_paysim_claims` L21–178: extracts `TRANSFER_HAS_TYPE/AMOUNT/STEP` on focal edge + origin `ACCOUNT_HAS_PREFIX/OUT_DEGREE/IN_DEGREE/TOTAL_SENT` + dest `IN_DEGREE/TOTAL_RECEIVED`) vs `DatasetId.ELLIPTIC` (`_build_elliptic_claims` L181–269: extracts `TX_HAS_IN_DEGREE/OUT_DEGREE/LOCAL_PAGERANK/AT_TIMESTEP` + `EDGE_IS_CROSS_STEP`); loops over `pattern_report.patterns_detected[:3]` adding `DETECTED_GRAPH_PATTERN` & `PATTERN_HAS_RULE_STRENGTH` claims (`L298–337`). Then puts the full JSON result inside `context_summary["grounded_candidate"]` and calls `run_structured_step(..., response_model=TriageFindings, deterministic_payload=det_payload)`. |
| **LLM usage** | **None (`FAILED` / deterministic rule logic in current runtime).** Tested with `LLM_PROVIDER=deterministic` (`DeterministicLLMProvider`). External `Ollama`/`OpenAI` usage is `NOT VERIFIED` live and injects pre-solved `grounded_candidate` into `user_prompt` (`L375`). |
| **Output** | `{"triage_findings": TriageFindings.model_dump(mode="json"), "traces": [trace]}` (`L400–403`). Enforces `enforce_ontology_alignment` (`state.py` L128–134). |
| **Evidence** | `nodes/triage_agent.py` L21–403; `state.py` L117–135; live SQLite traces `step_order=2`. |
| **Weaknesses** | (1) Truncates patterns to `patterns_detected[:3]` even if 4–6 structural patterns triggered (`L298`); (2) Fallback `(0, edges[0])` if focal edge missing in PaySim (`L28`) or `(0, nodes[0])` in Elliptic (`L188`) risks binding claims to wrong non-focal entity if subgraph missed focal node; (3) Elliptic only builds ONE `EDGE_IS_CROSS_STEP` claim (`L243–263`), ignoring all other neighborhood edges; (4) `structural_summary` free text is never verified by `verifier.py`; (5) No `try/except ProviderConfigError`; (6) Re-invokes `det_payload` into `user_prompt` as `grounded_candidate` answer key. |
| **Tests** | `VERIFIED` deterministic + pattern claim grounding via `tests/unit/test_agents_deterministic.py` (`test_deterministic_four_agent_e2e_*` L267–309, `test_negative_pattern_predicate_grounding` L738–821) and `tests/integration/test_investigation_pipeline.py` (L22–116). |

---

### 4.2 Agent 2: `explainability_agent` (`backend/src/agents/nodes/explainability_agent.py`)

| Criterion | Finding |
| :--- | :--- |
| **Input** | `InvestigationState["assessment"]` (`record_id`, `dataset_id`, `risk_score`, `calibrated_probability`, `risk_tier`, `graph_contribution_ratio`, `shap_base_value`, `top_attributions`). Does NOT read `pattern_report` or `subgraph`. |
| **Processing** | Calls `build_deterministic_explainability_payload(assessment)` (`L20–139`): generates 5 scalar metric claims (`ex_risk_score`, `ex_cal_prob`, `ex_risk_tier`, `ex_graph_ratio`, `ex_shap_base`); loops over `top_attributions[:5]` emitting `HAS_SHAP_ATTRIBUTION` and (if non-null) `HAS_FEATURE_RAW_VALUE` (`L86–112`); computes `anon_abs / total_abs` over all `top_attributions` (`L75–84`, `L114`); sets `anonymized_feature_dominant = (dataset_id == ELLIPTIC and anon_share >= 0.5)`; crafts dataset-specific `explanation_notes`; injects `grounded_candidate: det_payload` and calls `run_structured_step(..., response_model=ExplainabilityReport)`. |
| **LLM usage** | **None (`FAILED` / deterministic rule logic in current runtime).** Tested with `DeterministicLLMProvider`; `Ollama`/`OpenAI` live inference is `NOT VERIFIED` and receives pre-solved `grounded_candidate` (`L165`). |
| **Output** | `{"explainability_report": ExplainabilityReport.model_dump(mode="json"), "traces": [trace]}` (`L188–191`). |
| **Evidence** | `nodes/explainability_agent.py` L20–191; `state.py` L137–146; live SQLite traces `step_order=1`. |
| **Weaknesses** | (1) Denominator inconsistency: `anonymized_feature_share` divides over **Top-K** `top_attributions` (`L78–82`, `L114`), whereas `topology_feature_share` copies all-feature `graph_contribution_ratio` (`L115`); (2) Only encodes `top_attributions[:5]` (`L86`) even when `top_k=10` exists; (3) Does not mention calibration discrepancy (`TreeSHAP` explains raw uncalibrated XGBoost log-odds margin before isotonic calibration, not `calibrated_probability`); (4) `explanation_notes` is appended to `limitations_and_uncertainty` (`supervisor_narrator_agent.py` L143) where numbers aren't proposition-verified; (5) No `try/except ProviderConfigError`; (6) `grounded_candidate` leaks complete answer to LLM. |
| **Tests** | `VERIFIED` deterministic PaySim & Elliptic SHAP share assertions (`anonymized_feature_dominant is True`, `"feat_2..feat_166"` caveat check) in `tests/unit/test_agents_deterministic.py` (L286–288) and mocked Ollama/OpenAI HTTP pass-through (L823–872). |

---

### 4.3 Agent 3: `compliance_agent` (`backend/src/agents/nodes/compliance_agent.py`)

| Criterion | Finding |
| :--- | :--- |
| **Input** | `assessment`, `pattern_report`, `typology_rules` (`config/typologies.yaml`), `triage_findings`, `explainability_report`, `revision_feedback`, `retry_count`. |
| **Processing** | Determines `is_retry = revision_feedback is not None`, increments `next_retry` (`L166–168`). Calls `build_deterministic_compliance_payload(...)` (`L40–149`), which **explicitly discards upstream agent outputs** (`del triage_findings, explainability_report`, L49), iterates over `typology_rules["typologies"]`, calls `evaluate_typology_prerequisites(tid, assessment, pattern_report, typology_rules)` (`L71`), emits `MATCHES_TYPOLOGY_RULE` claims (or fallback `"NO_TYPOLOGY_MATCH"` claim `cp_typ_none`), computes `recommended_action` via `expected_disposition_for_assessment()` (`L124`), selects hardcoded static `_benign_alternatives_for_dataset()` (`L28–37`), combines disclaimers, injects `grounded_candidate: det_payload` (`L191`), and calls `run_structured_step(..., response_model=ComplianceAssessment)`. |
| **LLM usage** | **None (`FAILED` / deterministic rule logic in current runtime).** Even though `context_summary` forwards `triage_patterns`, `explainability_notes`, and `revision_feedback` to an LLM (`L188–190`), it simultaneously supplies the fully solved `grounded_candidate` (`L191`). `Ollama`/`OpenAI` live usage is `NOT VERIFIED`. |
| **Output** | `{"compliance_assessment": ComplianceAssessment.model_dump(mode="json"), "retry_count": next_retry, "traces": [trace]}` (`L216–220`). |
| **Evidence** | `nodes/compliance_agent.py` L28–220; `state.py` L149–158; live SQLite traces `step_order=3`. |
| **Weaknesses** | (1) **Deterministic bypass of Agents 1 & 2 (`L49`):** Ignores `triage_findings` and `explainability_report`, reducing multi-agent collaboration to theater in deterministic mode; (2) **Dead retry logic:** On retry (`revision_feedback != None`), deterministic payload ignores `revision_feedback` completely and returns the exact same output; (3) **`benign_alternatives` are hardcoded static strings (`L28–37`)** unrelated to the actual transaction's amount, merchant/customer prefix, or patterns (e.g., always calls PaySim high-value "account balance sweep" even on `$120` `PAYMENT`!); (4) Typology rules in `typologies.yaml` have weak prerequisites (e.g., `ELLIPTIC_UTXO_PEELING_CHAIN` triggers on `out_degree >= 1` alone without checking `LAYERING` pattern, `verifier.py` L373–377); (5) No `try/except ProviderConfigError`. |
| **Tests** | `VERIFIED` deterministic `CRITICAL -> ESCALATE_STR_REVIEW`, `HIGH -> ENHANCED_DUE_DILIGENCE`, `LOW -> NO_TYPOLOGY_MATCH + DISMISS_LOW_RISK` in `test_agents_deterministic.py` (L276–296); retry counter checked in `test_supervisor_bounded_single_retry_loop` (L363–397). |

---

### 4.4 Agent 4: `supervisor_narrator_agent` (`backend/src/agents/nodes/supervisor_narrator_agent.py`)

| Criterion | Finding |
| :--- | :--- |
| **Input** | Full `InvestigationState` (`assessment`, `pattern_report`, `typology_rules`, `triage_findings`, `explainability_report`, `compliance_assessment`, `retry_count`). |
| **Processing** | Inside `try` block (`L176–203`): calls `compile_closed_world_report(state)` (`L31–160`), which looks up hardcoded `claim_id`s (`ex_risk_score`, `ex_cal_prob`, `ex_risk_tier`, `ex_graph_ratio`, `ex_shap_0`, `tr_ps_tx_type`, `tr_ps_tx_amount`, `tr_ps_orig_out_deg` or Elliptic equivalents, plus first `tr_pat_0_*`), builds 1-to-1 `SentenceClaimBinding`s whose text equals exact canonical `rendered_statement` joins, constructs `InvestigationReport` + `extra_claims` (unused triage/XAI claims), puts solved `det_report` in `context_summary["grounded_candidate"]` (`L187`), calls `run_structured_step(..., response_model=InvestigationReport)`, and immediately calls `verify_investigation_report(...)` (`L197–203`). Catches `ValidationError` on schema failure (`L204–228`). |
| **LLM usage** | **None (`FAILED` / deterministic compilation in current runtime).** In `LLM` mode, receives pre-solved `det_report`, and any phrasing deviation by the LLM triggers `verifier.py` `UNGROUNDED_NARRATIVE_ASSERTION` / `NARRATIVE_PROPOSITION_MISMATCH` (`L579`, `L843–855`). |
| **Output** | `{"final_report", "verification_result", "grounding_passed", "grounding_warnings", "revision_feedback", "traces": [trace]}` (`L250–257`). |
| **Evidence** | `nodes/supervisor_narrator_agent.py` L31–257; `state.py` L179–191; live SQLite traces `step_order=4`. |
| **Weaknesses** | (1) **Brittle hardcoded `claim_id` coupling (`L49–65`):** Relies on literal IDs like `"ex_risk_score"`, `"tr_ps_tx_type"`, `"tr_pat_0_*"`; if an LLM alters `claim_id` naming, `summary_claims` becomes empty and raises Pydantic `ValidationError` (`min_length=1`); (2) **Dual role conflation:** Both compiles/prompts the report AND executes `verifier.py` in the same node; (3) **Catches `ValidationError` only (`L204`), not `ProviderConfigError`**, so LLM HTTP/JSON/timeout failures crash the workflow; (4) Unused compliance fallback/extra claims: `extra_claims` (`L159`) only collects unused triage/explain claims—if `compliance_agent` emitted an extra unreferenced claim not in `typology_claims`/`next_step_claims`, it would silently drop instead of being verified; (5) Retry routes back to `compliance_agent` even when Node 4 itself caused the narrative error! |
| **Tests** | `VERIFIED` deterministic compilation, `ValidationError` fallback structure not directly unit-tested (only report-level retry via `_FaultyThenCleanProvider` L332–397 and mocked OpenAI hallucination L846–872 in `test_agents_deterministic.py`). |

---

## 5. LLM Execution Audit

Inspecting `core/config.py`, `agents/providers/*.py`, `agents/nodes/_common.py`, and `api/routers/investigations.py`:

1. **Default Configuration & Live Provider Availability (`VERIFIED`):**
   - Inspecting `Settings()` on host during this audit (`[Executed during this audit]`):
     - `llm_provider = LLMProviderKind.DETERMINISTIC` (`core/config.py` L66)
     - `llm_temperature = 0.0`, `llm_timeout_seconds = 60` (`L67–68`)
     - `ollama_base_url = "http://localhost:11434"`, `ollama_model = None` (`L70–71`)
     - `openai_base_url = "https://api.openai.com/v1"`, `openai_model = None`, `openai_api_key = None` (`L73–75`)
     - Probing `http://localhost:11434/api/tags` returned **`ollama_available = False`**.
   - **Live LLM Verdict:** Real `OllamaLLMProvider` and `OpenAILLMProvider` execution against live neural language models is **`NOT VERIFIED`** (zero live executions exist in SQLite traces or evaluation reports; `docs/evaluation_report.md` 50-case audit used `DeterministicLLMProvider()` directly, `scripts/run_evaluation.py` L408).

2. **Can Ollama / OpenAI Actually Be Called in Code? (`PARTIALLY VERIFIED`):**
   - **Transport Code Exists & Tested With Mocks:** `ollama_adapter.py` (`POST /api/chat` with `"format": schema` JSON schema structured output, L59–79) and `openai_adapter.py` (`POST /chat/completions` with `"response_format": {"type": "json_object"}`, L56–78) cleanly wrap timeouts, HTTP errors, invalid JSON, and Pydantic validation failures into `ProviderConfigError` (`test_llm_provider_config.py` L74–186 using `httpx.MockTransport`).
   - **API / Practical Defects for Real LLM Inference (`FAILED`):**
     - **Pre-solved Answer Injection (`_common.py` L89–100):** All 4 agents put `"grounded_candidate": det_payload` directly inside `VERIFIED_CONTEXT_JSON`. Thus an external LLM does NOT reason from raw evidence—it sees the pre-computed answer JSON inside the prompt!
     - **OpenAI Structured Output Weakness (`openai_adapter.py` L59):** Uses coarse `{"type": "json_object"}` rather than `{"type": "json_schema", "json_schema": {..., "strict": true}}`, making deep nested Pydantic models (`GroundedClaim`, unions `float | int | str | bool | list[str]`) prone to missing keys or type mismatches under real GPT inference.
     - **Duplicate Schema Bloat in Ollama (`_common.py` L89 vs `ollama_adapter.py` L63):** `run_structured_step` dumps `response_model.model_json_schema()` inside `user_prompt` *even though* `OllamaLLMProvider` also passes `schema` inside `"format": schema`, inflating prompt token length on deeply nested schemas (which can degrade local 7B–8B quantized models).
     - **Fake Token Usage Reporting (`_common.py` L102):** `_common.py` ignores `eval_count` / `prompt_eval_count` (Ollama) and `usage` (OpenAI), logging hardcoded `{"provider": ..., "mode": "llm"}`; `base.LLMCompletionResult` (L42–50) is dead code.

3. **Does Deterministic Fallback Silently Replace LLM Execution? (`FAILED` Nuanced Finding):**
   - Two opposite behaviors occur depending on configuration:
     - **Case A (Default `"auto"` UX Confusion):** In `investigations.py` L94, `POST /run` defaults `req.mode = "auto"` (`api/schemas.py` L224) and calls `create_llm_provider(settings)`. Because `.env` sets `LLM_PROVIDER=deterministic`, clicking **"Run Investigation (Auto)"** silently executes `DeterministicLLMProvider` and labels `execution_mode = "deterministic_fallback"`—even though no LLM was ever attempted or fell back!
     - **Case B (Failure Crash When LLM Enabled):** Conversely, when `LLM_PROVIDER=ollama` or `openai` *is* configured and fails (`httpx.ReadTimeout`, invalid JSON, HTTP 500, or connection refused), **there is ZERO automatic fallback to `DeterministicLLMProvider`!** Neither `_common.py`, nor `nodes/*.py`, nor `graph.py` catches `ProviderConfigError`—the API immediately aborts with HTTP `503` (`api/main.py` L192–200).

4. **Do Invalid LLM Outputs Trigger Retries? (`PARTIALLY VERIFIED`):**
   - **Semantic / Grounding Failures (Valid Schema):** Verified via mocked `_FaultyThenCleanProvider` and `_openai_hallucinating_handler` (`test_agents_deterministic.py` L363–397, L846–872): if `InvestigationReport` passes Pydantic schema validation yet fails `verifier.py`, `_grounding_router` loops once back through `compliance_agent -> supervisor_narrator_agent`.
   - **Syntax / Pydantic Schema Failures (`FAILED`):** If an LLM emits malformed JSON or fails schema validation on Nodes 1, 2, or 3 (`triage_agent`, `explainability_agent`, `compliance_agent`), `validate_provider_json_response()` (`base.py` L16–39) raises `ProviderConfigError` immediately—**zero JSON repair or LangGraph retry occurs**. Only Node 4 catches Pydantic `ValidationError` *if* raised after `run_structured_step` (`supervisor_narrator_agent.py` L204), yet `run_structured_step` validates inside `validate_provider_json_response` first and raises `ProviderConfigError` instead of `ValidationError`! So in `Ollama`/`OpenAI` mode, **even Node 4's `except ValidationError` block at L204 is unreachable dead code against `ProviderConfigError`!**

---

## 6. Verifier Audit (`backend/src/agents/verifier.py`)

Inspected `backend/src/agents/verifier.py` (L1–979) and tests in `tests/unit/test_agents_deterministic.py` (L408–872).

### 6.1 Verified Capabilities (`VERIFIED`)

| Verification Mechanism | File & Line Numbers | What It Actually Validates | Strength / Credibility |
| :--- | :--- | :--- | :--- |
| **Allowlisted Predicate Registry** | `verifier.py` L32–116 (`_ALLOWED_PREDICATES`, `PREDICATE_REGISTRY`) | Whitelists **25 predicates** mapped to strict `re.Pattern` regexes for `source_path`, optional units, and required `attribute_key`. Rejects custom predicates (`DISALLOWED_PREDICATE`) or wrong-field paths (`PREDICATE_PATH_INCOMPATIBLE`). | High — prevents arbitrary JSON path references or invented semantic predicates. |
| **Safe Path Traversal & Entity-Path Binding** | `verifier.py` L240–304 (`resolve_evidence_path`), L468–529 | Resolves dotted/indexed paths (`segment[i]`) without `eval()`, blocking `..` and `_` private attrs. Dynamically updates `owning_entity_id` (`PaySimAccountNode.account_id`, `PaySimTransferEdge.record_id`, `EllipticTxNode.tx_id`, `EllipticFlowEdge.edge_id`, `pattern_report.case_id`). Asserts `ref.record_id == owning_entity_id` AND `proposition.subject_id == ref.record_id` (`ENTITY_PATH_MISMATCH`), plus `expected_value == resolved.value` within `1e-4` float tolerance (`EXPECTED_VALUE_MISMATCH`). | Very High — reliably blocks cross-account, cross-edge, cross-node, and cross-pattern misattribution. |
| **Proposition Operator Evaluation** | `verifier.py` L62–70, L560–574 | Re-evaluates `==`, `!=`, `>=`, `<=`, `>`, `<`, `in` directly against the resolved raw value (`PROPOSITION_MISMATCH`). | High — rejects exaggerated inequalities (e.g., asserting `>= 500000` when raw amount is `150000`). |
| **Cross-Claim Contradiction Detection** | `verifier.py` L599–700 (`_detect_contradictions`) | Groups all claims by `(subject_id, predicate, attribute_key)`; detects conflicting `==`, simultaneous `==` and `!=`, `==` outside `in` sets, and infeasible numeric intervals `[lo, hi]` across strict/inclusive inequalities (`CONTRADICTORY_CLAIMS`). Also rejects duplicate `claim_id` with different statements (`L768–777`). | High — detects logical inconsistency across claims from different agents. |
| **Independent Typology & Disposition Check** | `verifier.py` L306–384 (`evaluate_typology_prerequisites`, `expected_disposition_for_assessment`), L537–559, L895–906 | Independently re-evaluates `config/typologies.yaml` thresholds (`min_risk_score`, `allowed_tx_types`, `min_degree_threshold`, `CIRCULAR_TRANSACTIONS >= 1`, `min_tx_out_degree`, `min_local_pagerank`) and tier disposition policy rather than trusting `compliance_agent`. | High on **positive claims** — blocks fabricated typology matches and policy mismatches (`DISMISS_LOW_RISK` on `CRITICAL`). |
| **Closed-World Narrative & Safety Scan** | `verifier.py` L120–140, L192–230, L576–586, L703–722, L787–864, L915–944 | Enforces regex blocklists for ground-truth tokens (`isFraud`, `isFlaggedFraud`, `proxy_ground_truth`, etc.) and banned qualitative hallucinations (`kyc`, `offshore`, `shell company`, `sanctioned`, `proves money laundering`); forces mandatory dataset + heuristic disclaimers (`MISSING_DISCLAIMER`); binds every sentence across `executive_summary`, `typology_mapping`, and `recommended_next_steps` to `SentenceClaimBinding`s matching `render_canonical_statement()`. | Very High anti-hallucination safety for numerical/relational claims; overly rigid against natural prose (see below). |

### 6.2 Concrete Verifier False Negatives & False Positives (`FAILED` / `PARTIALLY VERIFIED`)

1. **False Negative 1 — Typology False-Omission Blind Spot (`verifier.py` L872, `FAILED`):**
   - Line 872 specifies `if tid != "NO_TYPOLOGY_MATCH":` — if an LLM returns `"NO_TYPOLOGY_MATCH"` when `PAYSIM_RAPID_PASSTHROUGH_LAYERING` or `ELLIPTIC_HIGH_CENTRALITY_HUB_FLOW` prerequisites actually held true, `verifier.py` marks the report `passed = True`!
2. **False Negative 2 — Unbound Non-Core Prose & Summary Text (`verifier.py` L932–944, `PARTIALLY VERIFIED`):**
   - `SentenceClaimBinding` only covers `executive_summary`, `typology_mapping[].rationale`, and `recommended_next_steps[].instruction`.
   - `benign_alternatives`, `limitations_and_uncertainty` remainder (which includes `explainability_report.explanation_notes`), and `TriageFindings.structural_summary` are scanned **only** against 16 regex tokens (`L120–140`). An LLM writing unverified numbers (`"$900,000 wire across 4 jurisdictions"`), fabricated counterparty types, or un-blocklisted claims (`"unlicensed mixer"`, `"high-risk jurisdiction"`) in `benign_alternatives` passes `verifier.py`.
3. **False Negative 3 — Multi-Reference Secondary Evidence Unchecked in Operator (`verifier.py` L530–531, L562):**
   - When a claim supplies multiple `evidence_refs`, loop `L469–531` verifies `owning_entity_id` and `expected_value` on every reference, **but `L562` evaluates the proposition operator solely against `refs[0]` (`resolved_primary_val`)**. Extra references can point to unrelated valid attributes without breaking the claim check.
4. **False Negative 4 — Failed Claims Pollute `claim_by_id` Lookup (`verifier.py` L768–781):**
   - Even when `_verify_single_claim` returns diagnostics (`c_diags` non-empty), `L779` still inserts `cid -> (prop_dict, rendered)` into `claim_by_id`. Consequently, downstream sentence binding diagnostics (`L832`: `missing = [cid for cid in sup_ids if cid not in claim_by_id]`) mask failed claims rather than flagging downstream narrative sentences as referencing unverified claims (overall `passed` still fails due to `c_diags`, but diagnostic attribution is muddied).
5. **False Negative 5 — Missing Per-Item Binding Consistency & Unused Compliance Claims (`verifier.py` L792, L868–893; `supervisor_narrator_agent.py` L159):**
   - `verifier.py` L792 flattens all `typology_mapping[i].rationale` strings into one corpus string and checks `sec_bindings[i]` against `sec_bindings[i].supporting_claim_ids`, without verifying that `typology_mapping[i].supporting_claim_ids` matches `sec_bindings[i].supporting_claim_ids`. Also `compile_closed_world_report` L159 omits compliance claims from `extra_claims`.
6. **False Positive (Over-Rigidity) — Verbatim Template Equality Kills Fluent LLM Reasoning (`verifier.py` L579, L843–855, `FAILED` for LLM UX):**
   - Requiring every `GroundedClaim.rendered_statement` AND `SentenceClaimBinding.text` AND section text to equal `render_canonical_statement()` verbatim (`_normalize_ws` exact string equality) means any legitimate LLM writing fluent English (e.g., summarizing two verified facts cleanly in one sentence) fails with `NARRATIVE_PROPOSITION_MISMATCH` and `UNGROUNDED_NARRATIVE_ASSERTION`.

---

## 7. Concrete Bugs and Architectural Weaknesses

| ID | Severity | Status | Exact File, Symbol & Line(s) | Technical Description of Weakness / Bug |
| :--- | :--- | :--- | :--- | :--- |
| **MA-01** | **Critical** | `FAILED` | `nodes/_common.py` L80–103; `triage_agent.py` L375; `explainability_agent.py` L165; `compliance_agent.py` L191; `supervisor_narrator_agent.py` L187 | **Prompt-Answer Injection:** Every agent injects the complete rule-computed `grounded_candidate` JSON into `user_prompt`. LLMs never reason independently over raw graph/SHAP/rule evidence—they merely echo the solved JSON answer. |
| **MA-02** | **Critical** | `FAILED` | `graph.py` L89–93; `_common.py` L96–101; `nodes/*.py` (all 4 nodes); `api/routers/investigations.py` L94 | **Misnamed Silent `deterministic_fallback` & No Runtime Resilience:** Calling `mode="auto"` defaults silently to `deterministic` (`"deterministic_fallback"`) when `.env` sets `LLM_PROVIDER=deterministic`. Conversely, when `ollama`/`openai` is enabled and fails/times out, **no node catches `ProviderConfigError`**, crashing the run with HTTP `503` instead of falling back cleanly. |
| **MA-03** | **Critical** | `FAILED` | `graph.py` L31–35, L55–61; `nodes/compliance_agent.py` L49, L170–199; `nodes/supervisor_narrator_agent.py` L49–69 | **Broken Retry Feedback Loop:** `_grounding_router` ALWAYS routes back to `compliance_agent`. If `triage_agent` or `explainability_agent` produced bad claims, they never re-execute; if `compliance_agent` runs in deterministic mode, it ignores `revision_feedback` and returns identical output; `compliance_agent` also discards `triage_findings` & `explainability_report` via `del` (`L49`). |
| **MA-04** | **High** | `FAILED` | `agents/verifier.py` L579, L843–855, L872, L932–944, L779 | **Verifier Rigidity + Loopholes:** Exact string matching against `render_canonical_statement()` blocks natural LLM prose; `"NO_TYPOLOGY_MATCH"` skips checking unmet vs met typologies (`L872`); `benign_alternatives`/`explanation_notes`/`structural_summary` allow unverified numbers/entities; failed claims still enter `claim_by_id` (`L779`). |
| **MA-05** | **High** | `FAILED` | `providers/base.py` L16–50; `providers/openai_adapter.py` L59; `providers/ollama_adapter.py` L59–79; `nodes/_common.py` L89, L102; `supervisor_narrator_agent.py` L204 | **Broken Provider Telemetry, Schema Redundancy & Dead `except ValidationError`:** `LLMCompletionResult` (`base.py` L42–50) is unused dead code; `_common.py` fabricates `token_usage` metadata without reading provider usage tokens (`eval_count` / `usage`); OpenAI adapter uses loose `json_object` rather than strict `json_schema`; Ollama gets duplicate JSON schema in prompt + `format`; `validate_provider_json_response()` wraps `ValidationError` into `ProviderConfigError`, making Node 4's `except ValidationError` (`L204`) dead code for LLM outputs. |
| **MA-06** | **Medium** | `FAILED` | `nodes/supervisor_narrator_agent.py` L49–68; `nodes/triage_agent.py` L28, L188, L298; `nodes/explainability_agent.py` L78–86 | **Fragile Hardcoded IDs & Metric Scope Bugs:** `compile_closed_world_report()` looks up literal strings (`"ex_risk_score"`, `"tr_ps_tx_type"`); if an LLM alters claim IDs, `summary_claims` empties and fails `min_length=1`. `triage_agent` caps at `patterns_detected[:3]` and risks binding to `edges[0]`/`nodes[0]` fallback if focal entity is absent. `explainability_agent` calculates `anonymized_feature_share` on Top-K while `topology_feature_share` uses all features. |
| **MA-07** | **Medium** | `FAILED` | `api/routers/investigations.py` L70–161; `docs/agent_protocol.md` L8–14 | **Post-Hoc SSE Replay & Doc Mismatch:** `POST /run` executes the entire LangGraph workflow synchronously before `GET /stream` replays finished SQLite rows (`agent_started` immediately followed by `agent_completed`). `docs/agent_protocol.md` falsely shows sequential `Triage -> Explain -> Compliance`, while actual execution runs `explainability_agent` and `triage_agent` in parallel (`step_order 1` & `2` in live SQLite). |
| **MA-08** | **Medium** | `NOT VERIFIED` | `tests/unit/test_agents_deterministic.py`; `scripts/run_evaluation.py` L374–408 | **Zero Live LLM Empirical Validation:** All automated provider tests use `httpx.MockTransport`; all `3` live SQLite investigations and `50/50` faithfulness benchmark cases executed `DeterministicLLMProvider` (all `50` sampled from `risk_score=100.0` `CRITICAL` alerts). |

---

## 8. Prioritized Improvement Roadmap (Task 6 — Minimal Safe Change Design)

**Design Constraints Respected:** Zero new unnecessary agents or external frameworks; preserves existing datasets, calibrated XGBoost/TreeSHAP pipelines, FastAPI/React endpoints & TypeScript contracts, 4-node LangGraph `StateGraph` (`triage_agent`, `explainability_agent`, `compliance_agent`, `supervisor_narrator_agent`), `DeterministicLLMProvider` offline guarantee, and strict closed-world grounding.

### Tier 1 (P0) — Core Grounding, LLM Separation, Resilience & Retry Correctness
1. **Replace `grounded_candidate` Answer Injection with a Read-Only `VerifiedFactCatalog` (`_common.py`, all 4 `nodes/*.py`):**
   - Build deterministic `EvidenceFact` entries (each with canonical `fact_id`, `source_path`, `owning_entity_id`, `raw_value`, `predicate`, `unit`) for `triage_agent` (all subgraph focal/neighbor metrics + **all** detected patterns, not truncated to 3) and `explainability_agent` (score, calibrated prob, tier, SHAP base, graph ratio, Top-10 attributions).
   - **Rule:** When `provider` is `DeterministicLLMProvider`, continue validating the full pre-built deterministic output (`build_deterministic_*`) identically so offline/CI stays 100% deterministic. When `provider` is `Ollama`/`OpenAI`, **omit `grounded_candidate` from `user_prompt`**, sending only `VerifiedFactCatalog` + ontology/proxy rules (`triage`, `explainability`), upstream outputs + `config/typologies.yaml` criteria (`compliance_agent`), and the collected verified claims (`supervisor_narrator_agent`). Instruct the LLM to select relevant `fact_id`s / `StructuredProposition`s and synthesize structured reasoning without inventing external facts.
   - Compile `GroundedClaim.rendered_statement` deterministically on the backend from validated `StructuredProposition` (`render_canonical_statement`) rather than trusting LLM spelling/formatting of proposition statements!
2. **Real Runtime Exception Handling & Explicit Fallback Policy (`_common.py`, `nodes/*.py`, `graph.py`, `api/schemas.py`):**
   - Wrap `run_structured_step()` calls in a structured retry-once + fallback helper:
     - First retry once locally on transient parse/schema failures (`ProviderConfigError` from invalid JSON/schema) with compact validation error feedback.
     - On persistent `ProviderConfigError` (timeout/unreachable/repeated invalid JSON), if `fallback_to_deterministic=True` (default for `"auto"` interactive reliability; configurable `False` in strict benchmark mode so tests can still assert `ProviderConfigError`), fall back cleanly to `det_payload`, record `execution_mode = "deterministic_fallback"`, and set `token_usage = {"provider": ..., "mode": "runtime_fallback", "fallback_reason": ...}`.
     - Fix Node 4's dead `except ValidationError` (`supervisor_narrator_agent.py` L204) by allowing Pydantic validation errors caught inside `validate_provider_json_response` to route cleanly through repair/retry before fallback.
3. **Make `compliance_agent` Consume Upstream Agents & Route Retries Precisely (`graph.py`, `compliance_agent.py`, `verifier.py`):**
   - Remove `del triage_findings, explainability_report` (`compliance_agent.py` L49): evaluate typology rules using BOTH raw metrics/patterns AND cited claim IDs from `triage_findings` / `explainability_report` (`matched_patterns`, `top_drivers`), generating transaction-specific `benign_alternatives` grounded in observed attributes (e.g., citing actual `tx_type`, `amount`, or anonymized Elliptic degree).
   - Extend `VerificationResult` with `failed_nodes: list[AgentName]`:
     - If failure is inside `summary_claims`/`narrative`/`bindings` -> route retry to `supervisor_narrator_agent` (max 1 retry) injecting concise `revision_feedback` diagnostics;
     - If failure is inside `typology_mapping`/`recommended_next_steps` -> route to `compliance_agent`;
     - If failure is inside `triage_findings` or `explainability_report` -> re-run the failing upstream branch (or mark `retry_targets`) instead of endlessly retrying `compliance_agent` with corrupted upstream state!
     - In `compile_closed_world_report`, select claims by **predicate category & priority order** (`HAS_RISK_SCORE`, `HAS_SHAP_ATTRIBUTION`, `DETECTED_GRAPH_PATTERN`, etc.) rather than hardcoded `claim_id == "ex_risk_score"`, so LLM-chosen `claim_id`s never crash compilation.
4. **Close Verifier Loopholes & Enable Constrained Fluent Prose (`verifier.py`):**
   - Enforce **NO_TYPOLOGY_MATCH completeness check** (`L872`): when `"NO_TYPOLOGY_MATCH"` is emitted, verify `evaluate_typology_prerequisites()` is `False` for every typology matching `assessment.dataset_id`.
   - Fix `claim_by_id` pollution (`L779`): only register claims that passed `_verify_single_claim()` (`if cid and not c_diags:`).
   - Add **Entity & Number Containment Guard** over free text fields (`benign_alternatives`, `TriageFindings.structural_summary`, `ExplainabilityReport.explanation_notes`, and constrained narrative prose): extract numeric tokens and identifier tokens via regex and verify every number/ID in prose exists in `assessment` / `pattern_report` / cited claims (within `1e-4` or rounding tolerance) alongside existing `_FORBIDDEN_*_PATTERNS`.
   - Keep `GroundedClaim.rendered_statement` strictly canonical, while relaxing `SentenceClaimBinding.text` in `LLM` mode to allow multi-claim natural prose synthesis **provided** every sentence passes: (a) non-empty valid `supporting_claim_ids`, (b) numeric & entity-ID containment inside cited claims, (c) zero forbidden ground-truth or qualitative tokens, and (d) deterministic fallback remains 100% canonical.

### Tier 2 (P1) — Provider Adapters, Real Telemetry & Live Streaming
5. **Upgrade Adapters & Real Token Usage (`providers/base.py`, `ollama_adapter.py`, `openai_adapter.py`, `_common.py`):**
   - Activate `LLMCompletionResult` (`base.py`) so Ollama extracts `model`, `prompt_eval_count`, `eval_count` (`_common.py` L102) and OpenAI extracts `model`, `usage.prompt_tokens`, `usage.completion_tokens`.
   - Avoid duplicating JSON schema text in `user_prompt` when Ollama uses `"format": schema`; support OpenAI `response_format={"type": "json_schema", "json_schema": {"name": ..., "strict": True, "schema": ...}}` (or normalized strict schema) with safe fallback if endpoint rejects strict mode.
6. **True Live LangGraph Streaming Option (`api/routers/investigations.py`, `frontend/src/api/client.ts`):**
   - Keep existing `POST /run` + `GET /{id}/stream` backward-compatible for inspecting already-persisted runs, while adding/upgrading an optional live stream (`POST /api/v1/investigations/{dataset_id}/{record_id}/stream` using `compiled.stream(..., stream_mode="updates")`) so `AgentTimeline.tsx` shows actual node execution progress live as Ollama/OpenAI steps complete (with final SQLite persistence on `END`).

### Tier 3 (P2) — Documentation & Typology Rule Polish
7. **Align `docs/agent_protocol.md` & Refine Elliptic Typology Rules (`config/typologies.yaml`, `docs/agent_protocol.md`):**
   - Update diagram in `docs/agent_protocol.md` L8–14 to reflect actual parallel superstep (`START -> {triage_agent, explainability_agent} -> compliance_agent`).
   - Tighten `ELLIPTIC_UTXO_PEELING_CHAIN` prerequisite (`config/typologies.yaml` L34–36, `verifier.py` L373–377) to verify `LAYERING` pattern count `>= 1` or `out_degree >= 2` rather than `out_degree >= 1`.

---

## 9. Exact Files That Would Need Modification in a Future Implementation

| File Path | Planned Modification Scope (Targeted & Additive) |
| :--- | :--- |
| `backend/src/agents/providers/base.py` | Activate `LLMCompletionResult` (model name + token counts); optional separate validation helper distinguishing syntax vs semantic schema errors. |
| `backend/src/agents/providers/ollama_adapter.py` | Return `LLMCompletionResult` extracting `prompt_eval_count` / `eval_count`; avoid duplicating `model_json_schema()` inside prompt when `"format": schema` is active. |
| `backend/src/agents/providers/openai_adapter.py` | Return `LLMCompletionResult` extracting `usage`; use structured `json_schema` `response_format` where supported while keeping `json_object` fallback. |
| `backend/src/agents/nodes/_common.py` | Replace `grounded_candidate` injection with `VerifiedFactCatalog` prompt builder for LLM mode, add 1-shot schema-repair + optional `ProviderConfigError` graceful fallback to `DeterministicLLMProvider` (preserving `strict` failure mode), and log real token/model usage. |
| `backend/src/agents/nodes/triage_agent.py` | Remove hardcoded `[:3]` pattern drop on `FactCatalog`, remove misleading `edges[0]`/`nodes[0]` non-focal fallback, expose clean raw subgraph/pattern digest for LLM synthesis. |
| `backend/src/agents/nodes/explainability_agent.py` | Align Top-K vs all-feature attribution reporting (`anonymized_feature_share`), pass raw SHAP attributions catalog to LLM without solved payload, clarify log-odds vs calibrated probability caveat. |
| `backend/src/agents/nodes/compliance_agent.py` | Stop discarding `triage_findings` / `explainability_report` (`del` L49), incorporate `revision_feedback` on retries, supply `typologies.yaml` rule specs rather than solved `grounded_candidate`. |
| `backend/src/agents/nodes/supervisor_narrator_agent.py` | Remove brittle hardcoded `claim_id` selection (`compile_closed_world_report` L49–65) in favor of predicate-based selection; include unused compliance claims in `extra_claims`; fix dead `except ValidationError` block (`L204`). |
| `backend/src/agents/state.py` | Add `failed_nodes: list[AgentName]` / `diagnostic_summary` to `VerificationResult` (default empty for backward compatibility). |
| `backend/src/agents/graph.py` | Upgrade `_grounding_router` to target failed stage(s) (`compliance_agent`, `supervisor_narrator_agent`, or bounded fallback) rather than unconditionally looping only to `compliance_agent`; pass `fallback_on_provider_error` flag cleanly. |
| `backend/src/agents/verifier.py` | Enforce `NO_TYPOLOGY_MATCH` completeness (`L872`), stop adding failed claims to `claim_by_id` (`L779`), add numeric/entity containment guard on `benign_alternatives`, `explanation_notes`, `structural_summary`, and constrained LLM prose, plus check per-item `supporting_claim_ids` alignment. |
| `backend/src/api/routers/investigations.py` & `api/schemas.py` | Add optional `strict_llm` / `allow_fallback` request option and optional true live `compiled.stream(stream_mode="updates")` SSE route while preserving existing `/run` + `/{id}/stream` contracts. |
| `config/typologies.yaml` & `docs/agent_protocol.md` | Tighten `ELLIPTIC_UTXO_PEELING_CHAIN` prerequisite and correct parallel Mermaid diagram in `docs/agent_protocol.md`. |

---

## 10. Tests Required to Prove the Improvements

To verify genuine multi-agent LLM grounding without regressing offline determinism or fast CI:

1. **No-Answer-Leakage Prompt Inspection Test (Unit):**
   - Capture exact `system_prompt` and `user_prompt` dispatched to mocked `OllamaLLMProvider` / `OpenAILLMProvider` across all 4 nodes; assert `"grounded_candidate"` does NOT appear anywhere in `user_prompt` when running LLM mode, while `VerifiedFactCatalog` and raw `typologies.yaml` rules are present.
2. **Genuine LLM Proposition & Constrained Prose Test (Unit / Mocked Realistic LLM):**
   - Mock an LLM returning non-identical `claim_id`s (e.g. `"t_01"` instead of `"tr_ps_tx_type"`) and fluent multi-claim sentences citing those `claim_id`s; assert `compile_closed_world_report` and `verifier.py` accept valid grounded prose AND extract real `prompt_tokens` / `completion_tokens` into `agent_execution_traces.token_usage_json`.
3. **Targeted Adversarial Hallucination & False-Omission Suite (`verifier.py` Unit):**
   - Verify rejection of:
     - `"NO_TYPOLOGY_MATCH"` emitted on a qualifying `CRITICAL` PaySim `TRANSFER` (`false omission`);
     - Fabricated numbers (`"$950,000"`) or invented IDs (`"C999999"`) inside `benign_alternatives`, `explanation_notes`, or `structural_summary`;
     - Narrative prose citing valid claims whose sentence contains an unverified numeric claim (`"risk score jumped to 99.9"` when claim value is `80.0`);
     - Multi-reference `evidence_refs` where `refs[1]` breaks entity consistency;
     - Failed claim ID reused inside `sentence_bindings`.
4. **Targeted Retry Routing & Runtime Fallback Resilience Test (`graph.py` Integration):**
   - Test `supervisor_narrator_agent` prose failure routes cleanly to `supervisor_narrator_agent` (not redundant `compliance_agent`), `compliance_agent` typology failure routes cleanly to `compliance_agent` with actionable `revision_feedback`, and upstream failure re-evaluates cleanly without infinite loops (`retry_count <= 1`).
   - Test `httpx.ReadTimeout` / `500` / repeated malformed JSON from `OllamaLLMProvider`: confirm **with `allow_fallback=True`** the system gracefully degrades to `DeterministicLLMProvider` (recording `mode="deterministic_runtime_fallback"` and `grounding_verified=True`), while **with `allow_fallback=False`** it raises `ProviderConfigError` (`HTTP 503`).
5. **Live Local Ollama Evaluation Script (`scripts/run_evaluation.py` Manual / Opt-In Benchmark):**
   - Stratified live benchmark (`n >= 20` alerts spanning `LOW`, `MEDIUM`, `HIGH`, `CRITICAL` across both PaySim and Elliptic) against a real local Ollama model (e.g., `qwen2.5:7b` / `llama3.1:8b`), logging Pass-1 JSON validity rate, Pass-1 verifier rejection rate by diagnostic code, Pass-2 retry recovery rate, token counts, and end-to-end latency.
6. **Live SSE Execution Stream Integration Test (`test_api_endpoints.py`):**
   - Verify real-time node event ordering (`agent_started` -> `agent_completed` arriving per LangGraph superstep before final `done`), preserving SQLite trace persistence and `X-Request-ID`.
