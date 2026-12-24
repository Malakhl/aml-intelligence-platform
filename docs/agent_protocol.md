# Four-Agent LangGraph Investigation Protocol & Verifier Specification

## 1. Execution Topology & Canonical Naming

`backend/src/agents/graph.py` compiles a 4-node directed LangGraph state graph enforcing a 1-to-1 naming contract across LangGraph node names, modules (`backend/src/agents/nodes/`), SQLite `agent_execution_traces.agent_name`, and SSE frames:

```mermaid
flowchart LR
    Start(["Scored case: assessment, patterns, rules"]) --> Triage["1. triage_agent"]
    Start --> Explain["2. explainability_agent"]
    Triage --> Comp["3. compliance_agent"]
    Explain --> Comp
    Comp --> Sup["4. supervisor_narrator_agent + verifier.py"]
    Sup -- "retry_count < 1 & grounding failed" --> Retry["back to the responsible stage"]
    Sup -- "passed or retry limit reached" --> Done(["END"])
```

`triage_agent` and `explainability_agent` run in parallel. After a failed check, the router sends the case back once, to the stage that caused the problem.

### Which component does what

Project briefs often use other names for the agents. This is the mapping to the code:

| Role in the brief | Component in the code | Uses an LLM? |
| :--- | :--- | :--- |
| Graph Builder | `graph/networkx_builder.py`, summarised by `triage_agent` | Graph: no. Summary: optional |
| Pattern Detector | `graph/pattern_detector.py`, summarised by `triage_agent`; opt-in ReAct version in `pattern_react_agent.py` | Detector: no. ReAct version: yes |
| Risk Evaluator | Calibrated XGBoost + TreeSHAP, explained by `explainability_agent` | Score: no. Explanation: optional |
| SAR Generator | `supervisor_narrator_agent` + `reporting/sar_exporter.py`; separate ReAct version in `sar_react_agent.py` | Optional |

The ReAct SAR agent is reachable as a tool and through MCP. The API run endpoint accepts only `auto` and `deterministic`.

### LLM providers

`LLM_PROVIDER` selects `deterministic` (default), `gemini`, `ollama`, or `openai`. With `gemini`, a failed or over-quota request falls back to the deterministic provider, and each trace records the provider that actually answered. A Gemini configuration without a key or model is rejected with HTTP 503 before the run starts. Ollama and OpenAI have no deterministic fallback.

### What the LLM may and may not decide

Every agent receives a `grounded_candidate` that code computed from the evidence. The LLM works inside that boundary: it cannot change the risk score, the recommended action, the evidence, or the verification result. This is a safety choice, and it has a cost: in the live Gemini run the final report was identical to the one computed by code. The LLM organises and checks known evidence; it does not discover new evidence.

### Human decision

The analyst decision is recorded after the run (`PATCH /investigations/{id}/disposition`) and is written to `audit_logs`. LangGraph does not pause and wait for a person. If the investigation changed since the analyst opened it, the API answers `409`.

---

## 2. Shared Typed State (`backend/src/agents/state.py`)

`InvestigationState` carries strictly read-only quantitative inputs and trace outputs with **zero** ground-truth labels:
- `assessment`: `CanonicalRiskAssessment` (score, calibrated probability, SHAP base/attributions, `GraphSubgraphPayload`)
- `pattern_report`: `PatternDetectionReport` (deterministic findings across 6 motifs)
- `typology_rules`: Rules & `disposition_policy` parsed from `config/typologies.yaml`
- `triage_findings`: `TriageFindings` (ontology-checked)
- `explainability_report`: `ExplainabilityReport` (SHAP share & anonymized flag)
- `compliance_assessment`: `ComplianceAssessment` (typologies, disposition, benign alternatives)
- `final_report`: `InvestigationReport` (narrative, typed claims, `sentence_bindings`, `limitations_and_uncertainty`, `benign_alternatives`, `pattern_summary`)
- `verification_result`: `VerificationResult` (`passed`, `warnings`, `diagnostics`, `verified_claim_ids`)

---

## 3. Typed Proposition & Citation Schema

Every analytical statement must compile from a `GroundedClaim` pairing a `StructuredProposition` with >=1 `EvidenceReference`:

```python
class EvidenceReference(StrictBaseModel):
    record_id: str        # Exact owning entity ID (focal record, subgraph node, subgraph edge, or case_id)
    source_path: str      # Safe dotted/indexed path into assessment or pattern_report (zero eval)
    expected_value: float | int | str | bool

class StructuredProposition(StrictBaseModel):
    subject_id: str
    predicate: PredicateName
    operator: Literal["==", "!=", ">=", "<=", ">", "<", "in"]
    value: float | int | str | bool | list[str]
    unit: str | None = None
    attribute_key: str | None = None
```

### Allowlisted `PREDICATE_REGISTRY` (`backend/src/agents/verifier.py`)

| Predicate | Valid `source_path` Pattern(s) | Scope / Unit |
| :--- | :--- | :--- |
| `HAS_RISK_SCORE` | `^risk_score$` | Focal assessment (`score_0_100`) |
| `HAS_CALIBRATED_PROBABILITY` | `^calibrated_probability$` | Focal assessment (`probability`) |
| `HAS_RISK_TIER` | `^risk_tier$` | Focal assessment (`CRITICAL/HIGH/MEDIUM/LOW`) |
| `HAS_TEMPORAL_INDEX` | `^temporal_index$` | `step` / `time_step` |
| `HAS_GRAPH_CONTRIBUTION_RATIO` | `^graph_contribution_ratio$` | `ratio` |
| `HAS_SHAP_BASE_VALUE` | `^shap_base_value$` | `log_odds` |
| `HAS_SHAP_ATTRIBUTION` | `^top_attributions\[\d+\]\.shap_value$` | Requires `attribute_key == feature_name` (`log_odds`) |
| `HAS_FEATURE_RAW_VALUE` | `^top_attributions\[\d+\]\.raw_value$` | Requires `attribute_key == feature_name` |
| `ACCOUNT_HAS_PREFIX` | `^subgraph\.nodes\[\d+\]\.account_prefix$` | PaySim node (`C`/`M`/`UNKNOWN`) |
| `ACCOUNT_HAS_IN_DEGREE` | `^subgraph\.nodes\[\d+\]\.in_degree_window$` | PaySim node (`count`) |
| `ACCOUNT_HAS_OUT_DEGREE` | `^subgraph\.nodes\[\d+\]\.out_degree_window$` | PaySim node (`count`) |
| `ACCOUNT_HAS_TOTAL_SENT` | `^subgraph\.nodes\[\d+\]\.total_sent_window$` | PaySim node (`currency_units`) |
| `ACCOUNT_HAS_TOTAL_RECEIVED` | `^subgraph\.nodes\[\d+\]\.total_received_window$` | PaySim node (`currency_units`) |
| `TRANSFER_HAS_TYPE` | `^subgraph\.edges\[\d+\]\.tx_type$` | PaySim transfer edge |
| `TRANSFER_HAS_AMOUNT` | `^subgraph\.edges\[\d+\]\.amount$` | PaySim transfer edge (`currency_units`) |
| `TRANSFER_OCCURRED_AT_STEP` | `^subgraph\.edges\[\d+\]\.step$` | PaySim transfer edge (`step`) |
| `TX_HAS_IN_DEGREE` | `^subgraph\.nodes\[\d+\]\.in_degree$` | Elliptic tx node (`count`) |
| `TX_HAS_OUT_DEGREE` | `^subgraph\.nodes\[\d+\]\.out_degree$` | Elliptic tx node (`count`) |
| `TX_HAS_LOCAL_PAGERANK` | `^subgraph\.nodes\[\d+\]\.local_pagerank$` | Elliptic tx node (`pagerank`) |
| `TX_AT_TIMESTEP` | `^subgraph\.nodes\[\d+\]\.time_step$` | Elliptic tx node (`time_step`) |
| `EDGE_IS_CROSS_STEP` | `^subgraph\.edges\[\d+\]\.is_cross_step$` | Elliptic flow edge |
| `DETECTED_GRAPH_PATTERN` | `^pattern_report\.patterns_detected\[\d+\]\.pattern_type$` | Requires `attribute_key == pattern_type` |
| `PATTERN_HAS_RULE_STRENGTH` | `^pattern_report\.patterns_detected\[\d+\]\.rule_strength$` | Requires `attribute_key == pattern_type` (`strength_0_1`) |
| `MATCHES_TYPOLOGY_RULE` | `^risk_score$`, `^subgraph\.edges\[\d+\]\.(tx_type\|amount)$`, `^subgraph\.nodes\[\d+\]\.(out_degree\|local_pagerank)$`, `^pattern_report\.patterns_detected\[\d+\]\.pattern_type$` | Re-evaluated against `config/typologies.yaml` |
| `RECOMMENDS_DISPOSITION` | `^(risk_score\|risk_tier)$` | Re-evaluated against `disposition_policy` |

---

## 4. Verifier Enforcement Rules (`verifier.py`)

`verify_investigation_report(...)` executes 6 deterministic checks prior to report acceptance:
1. **Entity-to-Path Binding (`ENTITY_PATH_MISMATCH`)**: Safely traverses `source_path` and asserts `ref.record_id == owning_entity_id` and `proposition.subject_id == ref.record_id`. Prevents citing neighbor metrics on the focal record or swapping edge/node entities.
2. **Proposition-to-Data Consistency (`PROPOSITION_MISMATCH`)**: Checks `ref.expected_value == resolved_value` (within `1e-4` float tolerance), verifies predicate-to-path/unit compatibility, evaluates `operator(resolved_value, proposition.value)`, and independently recomputes `config/typologies.yaml` prerequisites and disposition tier thresholds.
3. **Cross-Claim Contradiction Detection (`CONTRADICTORY_CLAIMS`)**: Detects conflicting assertions on any shared `(subject_id, predicate, attribute_key)` (e.g., opposing risk tiers, disjoint numeric bounds, or conflicting recommended dispositions).
4. **Closed-World Narrative Compilation (`NARRATIVE_UNGROUNDED` / `MISSING_SENTENCE_BINDING`)**: Requires every sentence across `executive_summary`, `typology_mapping`, and `recommended_next_steps` to bind via `sentence_bindings` and match canonical proposition renderings without injecting external unverified qualitative claims (e.g., `"KYC"`, `"offshore"`, `"shell company"`, `"proves money laundering"`).
5. **Ground-Truth Token Exclusion (`GROUND_TRUTH_LEAK`)**: Rejects forbidden fields/tokens (`isFraud`, `isFlaggedFraud`, `proxy_ground_truth`, `evaluation_labels`, `label_at_evaluation`).
6. **Mandatory Caveats**: Ensures dataset proxy disclaimer language and at least one benign alternative explanation are present.
