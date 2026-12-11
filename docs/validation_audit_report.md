# Technical & Scientific Validation Audit — AML Detection Platform

**Audit date:** 2026-12-08
**Auditor role:** Independent code + live-execution audit
**Repository:** `C:\Users\user\Desktop\aml-detection-platform`
**Data integrity:** Read-only audit. No writes, migrations, deletes, or overwrites were made to `data/raw/`, `data/processed/`, `data/artifacts/models/`, `data/db/aml_ops.db`, `data/db/mlflow.db`, or `aml-neo4j`. All test and probe execution used `tmp_path` or in-memory objects. Temporary scripts were written to the OS temp folder, not the project.

---

## 0. Classification Legend

| Class | Meaning in this report |
| :--- | :--- |
| **(a) Verified & Proven** | Confirmed by direct execution whose output is quoted here, or by code inspection of an unconditional code path. |
| **(b) Partially Implemented / Needs Refinement** | The mechanism exists and works, but a named requirement is only partly met or is bypassable. |
| **(c) Not Yet Proven / Caveated** | Cannot be demonstrated in this environment, or the published claim is weaker than stated. |

## Executive Matrix

| # | Area | Verdict | One-line evidence |
| :--- | :--- | :--- | :--- |
| 1 | Multi-agent autonomy / Evidence Catalog | **(b) Partially Implemented** | Every node Python-builds the *complete* target JSON (`grounded_candidate`) and hands it to the LLM; both external adapters `del context_payload` and receive the finished answer inside the prompt. |
| 2 | Live LLM execution & telemetry | **(c) Not Yet Proven** (live) / **(b)** (telemetry) | `LLM_PROVIDER=deterministic`, `OLLAMA_MODEL=` empty, `OPENAI_MODEL=` empty, no API key; Ollama probe refused. Trace `token_usage` records only `{provider, mode}` — `model`, `latency` (per call), `prompt_tokens`, `completion_tokens` are never captured. |
| 3 | Verifier robustness | **(a) Verified** for tested classes, with **3 gaps** | 27/27 targeted tests pass; adversarial probes reject fabricated IDs, predicates, contradictions, entity-path and ground-truth leaks. **Gap:** a false `NO_TYPOLOGY_MATCH` on a case with two matched typologies **passes verification**. |
| 4 | Retry & reflection routing | **(b) Partially Implemented** | Loop, bound (`retry_count ≤ 1`), and `reflection_trace` V1→V2 verified by test. But feedback is routed only to `compliance_agent`, never to the narrator that produces the failing prose, and the deterministic candidate is byte-identical on V2. |
| 5 | ML scientific validity | **(a) Verified** splits/leakage; **(c) Caveated** metric interpretation | Same test split confirmed for all PaySim/Elliptic rows. PaySim ≈0.99 PR-AUC is a **simulator artifact**: 97.04% of test fraud has `amount == oldbalanceOrg` vs **0.00%** of non-fraud; that single rule alone scores PR-AUC **0.9708** at precision 1.00. Elliptic pooled 0.7569 hides a post-step-42 collapse (macro per-step PR-AUC **0.499**). |
| 6 | SAR legal integrity & HITL | **(a) Verified & Proven** | 12-section packet separates raw evidence / grounded claims / narrative; `MANDATORY_LEGAL_NON_PROOF_CAVEAT`; `PENDING` default disposition; label audit endpoint returns **403** when disabled. |

---

## 1. Multi-Agent Autonomy & Evidence Catalog

### Verdict: (b) Partially Implemented / Needs Refinement — the `grounded_candidate` anti-pattern is still present

The user requirement is that agents receive a structured **Evidence Catalog** and *reason* from it. The implementation instead does the opposite: Python computes the final answer first, then asks the LLM to emit it.

### 1.1 Evidence: every node pre-drafts its full output

| Agent | File · function | What Python pre-computes | Where it is passed |
| :--- | :--- | :--- | :--- |
| Agent 1 Triage | `backend/src/agents/nodes/triage_agent.py` · `build_deterministic_triage_payload` (L201-278), node L281-384 | Full `TriageFindings` including every `GroundedClaim` and `structural_summary` | `context_summary["grounded_candidate"] = det_payload` (L375); `deterministic_payload=det_payload` (L382) |
| Agent 2 Explainability | `backend/src/agents/nodes/explainability_agent.py` · `build_deterministic_explainability_payload` (L20-131) | Full `ExplainabilityReport`, shares, `explanation_notes`, all claims | `grounded_candidate` (L165); `deterministic_payload=det_payload` (L172) |
| Agent 3 Compliance | `backend/src/agents/nodes/compliance_agent.py` · `build_deterministic_compliance_payload` (L40-145) | Typology matching, disposition, benign alternatives, disclaimers, all claims | `grounded_candidate` (L191); `deterministic_payload=det_payload` (L198) |
| Agent 4 Narrator | `backend/src/agents/nodes/supervisor_narrator_agent.py` · `compile_closed_world_report` (L24-155) | Entire `InvestigationReport`: executive summary, typology rationale, next steps, `sentence_bindings` | `grounded_candidate` (L187); `deterministic_payload=det_report` (L194) |

`compliance_agent.build_deterministic_compliance_payload` even discards the upstream agent outputs (`del triage_findings, explainability_report`, L49), so Agent 3's deterministic answer is not a function of Agents 1/2 at all.

### 1.2 Evidence: the LLM layer is a pass-through

- `backend/src/agents/nodes/_common.py:80-103` `run_structured_step()` embeds the whole pre-drafted JSON in the prompt under `VERIFIED_CONTEXT_JSON` (including `grounded_candidate`) **and** passes it as `context_payload`.
- `backend/src/agents/providers/ollama_adapter.py:52` and `openai_adapter.py:52` both begin with `del context_payload` — they ignore the structured payload and only send `system_prompt` + `user_prompt`, which contains the finished answer.
- `backend/src/agents/providers/deterministic.py:28-34` deletes both prompts and returns `response_model.model_validate(context_payload)`. In the configured mode, **no model is involved at all**.
- The verifier then requires exact equality with a canonical template: `verifier.py:576-586` (`NARRATIVE_PROPOSITION_MISMATCH`) and the closed-world reconstruction `verifier.py:617-660` (`UNGROUNDED_NARRATIVE_ASSERTION`). Any genuine LLM rewording of `rendered_statement` or `sentence_bindings` is therefore **rejected**. The only text an LLM can emit and still pass is text copied from the candidate.

**Conclusion:** Deterministic pre-drafting is fully coupled to the "LLM" step. The pipeline is an auditable deterministic compiler with an optional LLM echo stage — not autonomous agents reasoning over an evidence catalog. The wording "multi-agent" is defensible as *four specialised deterministic stages*; it is not defensible as *LLM agents reasoning from evidence*.

### 1.3 Actionable fixes

1. Introduce a real `EvidenceCatalog` DTO: a flat, unranked list of `(entity_id, predicate, source_path, value, unit)` rows plus raw pattern/SHAP tables. Do **not** include rendered prose or a target schema pre-filled with answers.
2. Give each agent a *tool* interface (`list_evidence(entity_id, predicate)`, `resolve(path)`) and let the model select which caveats to assert; validate selections with the existing `PREDICATE_REGISTRY` rather than diffing against a Python-built report.
3. Move `render_canonical_statement` to the renderer only; stop requiring the LLM to reproduce canonical text verbatim, or stop calling the stage an LLM.
4. If the intended design is deterministic-by-default with an LLM "explainer", rename `execution_mode` semantics and document that the LLM is non-authoritative and cannot pass verification unless it copies. That is honest and cheap.

---

## 2. Live LLM Execution & Telemetry

### Verdict: (c) Live execution not proven — no provider is configured; (b) telemetry is incomplete

### 2.1 Configuration actually present

Read from `.env` (non-secret keys only; values not printed beyond these flags):

| Setting | Value |
| :--- | :--- |
| `LLM_PROVIDER` | `deterministic` |
| `OLLAMA_BASE_URL` | `http://localhost:11434` |
| `OLLAMA_MODEL` | *(empty)* |
| `OPENAI_MODEL` | *(empty)* |
| OpenAI API key | not set |

Live probe: `curl -m 4 http://localhost:11434/api/tags` → **`OLLAMA_UNREACHABLE`**. There is no local Ollama runtime and no model name, so `OllamaLLMProvider.__init__` would raise `ProviderConfigError("OLLAMA_MODEL must be set…")` even if the daemon were up. There is no OpenAI credential.

**Therefore: no live LLM call was performed or could be performed.** All reruns in this audit executed `DeterministicLLMProvider`, whose `provider_name` is `"deterministic"` and whose `complete_structured` never instantiates a model.

### 2.2 Telemetry actually persisted

`backend/src/agents/nodes/_common.py:102`:

```python
token_usage = {"provider": provider.provider_name,
               "mode": "deterministic" if provider.provider_name == "deterministic" else "llm"}
```

- **Captured:** `provider`, `mode`; wall-clock `latency_ms` per agent (wrapped around the whole node in each `*_agent_node`, e.g. `triage_agent.py:380`).
- **Never captured:** model name, per-call latency, `prompt_tokens`, `completion_tokens`, finish reason.
- `LLMCompletionResult` in `providers/base.py:42-49` declares `model`, `prompt_tokens`, `completion_tokens` but is **never constructed anywhere** (grep: only the class definition). The Ollama/OpenAI adapters parse `data["message"]["content"]` / `choices[0].message.content` and drop the `usage` block.
- `traces` are persisted to `agent_execution_traces.token_usage_json` (`storage/repositories.py:626-638`) and streamed by SSE (`api/routers/investigations.py:167`) — so the plumbing exists, but the payload is empty of token data.

### 2.3 What deterministic fallback can and cannot prove

| Can prove | Cannot prove |
| :--- | :--- |
| LangGraph topology, fan-out/fan-in, conditional retry bound, SQLite persistence, audit logging | That any model is reachable, authenticated, or responds |
| Verifier behaviour on real and adversarial payloads | Model quality, hallucination rate, or prompt adherence |
| Determinism/reproducibility of the compiled report | Token cost, latency under inference, context-length limits |
| That the schema and disclaimers survive serialization | That the LLM would produce grounded output without the pre-filled candidate |

The 50-case "agent faithfulness audit" in `data/artifacts/evaluation/agent_faithfulness_audit.csv` was produced entirely under `deterministic` mode (all rows `retry_count=0`, sub-50 ms). Its 100% pass rate measures the deterministic compiler plus verifier, **not** LLM faithfulness.

### 2.4 Actionable fixes

1. Have adapters return `LLMCompletionResult` (parse `usage.prompt_tokens`/`completion_tokens` for OpenAI, `prompt_eval_count`/`eval_count` for Ollama) and merge it into `token_usage` with `model` and per-call `latency_ms`.
2. Add a startup health check: if `llm_provider != deterministic` and `is_available()` is false, fail fast or log a loud warning — `run_investigation` currently has **no** fallback and no availability check, so a down Ollama raises `ProviderConfigError` out of the graph.
3. Re-run the faithfulness audit under a live provider before quoting pass rates as LLM evidence.

---

## 3. Verifier Robustness & Adversarial / Edge-Case Testing

### Verdict: (a) Verified & Proven for the tested hostile classes; 3 residual gaps

### 3.1 Executed test run (exact command, exact result)

```
$ ./.venv/Scripts/python.exe -m pytest \
    tests/unit/test_agents_deterministic.py \
    tests/unit/test_temporal_leakage.py \
    tests/unit/test_contracts_and_isolation.py \
    tests/unit/test_sar_exporter.py -q
...........................                                              [100%]
27 passed
```

No DB was touched: these tests construct `tmp_path` SQLite files and in-memory assessments.

### 3.2 Attack classes actually exercised by those tests

| Attack | Test | Observed rejection |
| :--- | :--- | :--- |
| Non-allowlisted predicate (`HAS_SECRET_CLEARANCE`) | `test_negative_predicate_allowlist_and_citation_validation` | `DISALLOWED_PREDICATE` |
| Zero `evidence_refs` | same | `MISSING_EVIDENCE_REF` |
| Out-of-bounds path `top_attributions[999]` | same | `INVALID_SOURCE_PATH` / `PREDICATE_PATH_INCOMPATIBLE` |
| Predicate/path mismatch (`HAS_RISK_SCORE` ← node degree) | same | `PREDICATE_PATH_INCOMPATIBLE` |
| Tampered `expected_value` | same | `EXPECTED_VALUE_MISMATCH` |
| Fabricated `record_id` | same | `ENTITY_PATH_MISMATCH` |
| Cross-account / cross-node / cross-edge attribution | `test_negative_entity_path_binding_mismatches` | `ENTITY_PATH_MISMATCH` |
| Distorted inequality (`amount >= 500000` when 150000) | `test_negative_proposition_vs_data_and_typology_prerequisites` | `PROPOSITION_MISMATCH` |
| Unmet typology prerequisites claimed | same | `PROPOSITION_MISMATCH` |
| Wrong disposition for CRITICAL | same | `PROPOSITION_MISMATCH` |
| Contradictory intervals / tiers | `test_negative_contradictory_claims` | `CONTRADICTORY_CLAIMS` |
| Hallucinated KYC / offshore / shell-company prose, even with a forged binding | `test_negative_unsupported_qualitative_narrative_zero_numbers_zero_ids` | `UNGROUNDED_NARRATIVE_ASSERTION` / `UNSUPPORTED_QUALITATIVE_ASSERTION` |
| Missing dataset/graph disclaimers | same | `MISSING_DISCLAIMER` |
| Invented pattern name / forged strength / cross-entity pattern | `test_negative_pattern_predicate_grounding` | `PROPOSITION_MISMATCH` / `EXPECTED_VALUE_MISMATCH` / `ENTITY_PATH_MISMATCH` |
| `isFraud` / `isFlaggedFraud` in agent layer | `test_static_ast_guard_forbids_evaluation_labels_in_agents_layer` | AST guard |

### 3.3 Independent probes run for this audit

Script (temp folder) built a **clean passing** CRITICAL PaySim report (2 matched typologies), then mutated it:

| Probe | Result | Interpretation |
| :--- | :--- | :--- |
| Fabricated `typology_id` not in `typologies.yaml` | **Rejected** `PROPOSITION_MISMATCH` | Good |
| Contradictory transfer amounts on same subject (one claim carrying `attribute_key`) | **Rejected** `EXPECTED_VALUE_MISMATCH` | Caught, but by the per-claim value check, **not** by `_detect_contradictions` — see gap 3 |
| Fabricated/borrowed evidence path with wrong entity + value | **Rejected** `ENTITY_PATH_MISMATCH` | Good |
| **False `NO_TYPOLOGY_MATCH`** on a case whose deterministic evaluation matched `PAYSIM_RAPID_PASSTHROUGH_LAYERING` and `PAYSIM_SMURFING_FAN_IN_OUT` | **PASSED verification (0 diagnostics)** | **Real gap** |

### 3.4 Residual gaps (candid)

1. **False `NO_TYPOLOGY_MATCH` is unverifiable.** `verifier.py` special-cases `tid == "NO_TYPOLOGY_MATCH"` by skipping the config lookup (L672-690) and never checks that **no** configured typology actually applies. Because `typology_mapping[*].supporting_claim_ids` only has to exist in `claim_by_id` (L690-695), a real risk-score claim can "support" the null typology. Demonstrated above: an under-claiming report passes. This is a false-negative channel that could cause an analyst to dismiss a genuinely rule-matched case.
2. **Typology support is not type-checked.** A `risk_score` claim may support a typology item; the verifier does not require a `MATCHES_TYPOLOGY_RULE` proposition whose `value == typology_id`.
3. **Contradiction grouping is over-keyed.** `_detect_contradictions` groups on `(subject_id, predicate, attribute_key)`; adding an `attribute_key` to one of two conflicting claims splits them into different groups, so the cross-claim detector does not fire. It was only caught here because `expected_value` happened to be wrong. Two internally-consistent-but-conflicting claims would both pass structurally.
4. **`benign_alternatives` are free text.** They are scanned only for forbidden regexes, not bound to claims. A fabricated benign explanation (e.g. "this is a known payroll batch") with no evidence passes.
5. **`NO_TYPOLOGY_MATCH` typology label itself is not checked.** Only the ID is special-cased; the label can be arbitrary.

### 3.5 Actionable fixes

- Add `evaluate_all_typologies()` in the verifier and reject `NO_TYPOLOGY_MATCH` if any typology's prerequisites hold; require its label to equal the configured constant.
- Require at least one `MATCHES_TYPOLOGY_RULE` claim, with `proposition.value == typology_id` and `attribute_key == typology_id`, to support each mapping.
- Drop `attribute_key` from the contradiction grouping key (or split numeric-interval tracking per attribute but retain a subject/predicate-level cross-check).
- Bind benign alternatives to claims or move them to a clearly labelled "unverified analyst hypotheses" field.

---

## 4. Retry & Reflection Loop Routing

### Verdict: (b) Partially Implemented — the loop is real and bounded, but the feedback cannot remediate the fault

### 4.1 Verified mechanics

`backend/src/agents/graph.py:29-34`:

```python
def _grounding_router(state):
    if not state.get("grounding_passed", False) and int(state.get("retry_count", 0)) < 1:
        return "retry_compliance"
    return "complete"
```

Conditional edge `supervisor_narrator_agent → compliance_agent` (L74-82). `supervisor_narrator_agent.py:276` writes `revision_feedback = "; ".join(verification.warnings)`. `compliance_agent.py:164-166` reads it and bumps `retry_count`. `reflection_trace` entries are appended per narrator pass (`supervisor_narrator_agent.py:236-260`) via `Annotated[..., operator.add]` (`state.py:216`).

**Proven by** `test_supervisor_bounded_single_retry_loop` (`test_agents_deterministic.py:283-340`): a provider that injects an ungrounded sentence on pass 1 and is clean on pass 2 yields `retry_count == 1`, 6 traces with iterations `[1,1,1,1,2,2]`, `grounding_verified == True`; a provider that fails both passes stops at exactly 2 narrator calls and returns `COMPLETED_WITH_WARNINGS`. Bound enforced.

### 4.2 What is not true about the routing

| Claim | Reality |
| :--- | :--- |
| Errors are routed to the responsible stage | **No.** All failures route to `compliance_agent`, regardless of origin. Faults in `triage_agent`, `explainability_agent`, or the narrator's own prose are stamped onto compliance. |
| The agent that produced the defect receives actionable feedback | **No.** The narrator — whose `executive_summary` and `sentence_bindings` are the only prose actually verified — never reads `revision_feedback`. Grep confirms the only references are in `graph.py`, `compliance_agent.py`, `supervisor_narrator_agent.py:276` (write), and `state.py`. |
| V2 genuinely incorporates feedback | **Structurally impossible in deterministic mode.** `build_deterministic_compliance_payload` takes no feedback argument; its inputs are `assessment`, `pattern_report`, `typology_rules`. V2's payload is identical to V1's, and the narrator recompiles from that identical payload, so V2 output is byte-identical unless the LLM randomly diverges. |
| Feedback reaches the LLM meaningfully | It is placed in the compliance prompt (`compliance_agent.py:190`), but the returned object is then re-validated against canonical templates the LLM cannot reword; a corrective *prose* suggestion has nowhere to land. |

The test that "proves" recovery uses a mock provider that deliberately returns different content on the second call (`_FaultyThenCleanProvider`). That demonstrates the router, not that real feedback causes remediation.

### 4.3 Actionable fixes

1. Persist the verifier diagnostics with the offending `agent_name`/`claim_id`, and route by owner: narrator prose faults → re-prompt narrator with the diagnostics; triage claim faults → re-run triage.
2. Pass `revision_feedback` into `supervisor_narrator_agent` (it is already in state) and include it in the prompt, **or** stop claiming reflection.
3. Add a regression test that feeds a deterministic provider and asserts the retry is a no-op, so the limitation is explicit in CI rather than masked by a mock.
4. Consider `retry_count` per agent rather than global, so a second-order failure cannot consume the single budget of an unrelated stage.

---

## 5. ML Scientific Validation & Metric Interpretation (PaySim & Elliptic)

### Verdict: splits, leakage isolation, and calibration are (a) Verified; headline metric *interpretation* is (c) Caveated

### 5.1 Split parity — verified on disk

`config/datasets.yaml`: PaySim train ≤450 / val ≤590 / test ≥591; Elliptic train ≤29 / val ≤34 / test 35–49. `_split_utils.validate_split_cutoffs` asserts `test_start == val_end + 1` (no gap/overlap) and `assign_split_labels` is a pure step mapping.

Every row in `paysim_ablation_metrics.csv` reports `n_test_samples = 135550`, `test_pos_count = 1690`. Independent recount from the raw CSV for `step >= 591`: **135,550 rows, 1,690 positive, prevalence 0.01247**. Train (`step <= 450`): 6,014,717 rows, 5,057 positives. Parity confirmed.

Every row in `elliptic_ablation_metrics.csv` reports `n_test_samples = 16670`, `test_pos_count = 1083`, `unknown_excluded_test = 50834`. Independent recount from `labels_metadata.parquet`: test = 1,083 illicit / 15,587 licit / 50,834 unknown; train = 2,871 / 23,510 / 94,423; val = 591 / 2,922 / 11,948. Parity and unknown-exclusion confirmed. `txId` overlap: train∩test = 0, train∩val = 0, val∩test = 0.

### 5.2 Leakage controls — verified

- Features are physically label-free; `paysim_features.py` asserts `isFraud`, `isFlaggedFraud`, `proxy_ground_truth` are absent on input and output (`assert_columns_absent`), and excludes `newbalanceOrig/newbalanceDest` from the pre-transaction track.
- Window features are strictly prior-step: CSR query uses `[t - W, t - 1]` (`query_bounds`, `side="left"` on `t`), and `test_temporal_leakage.py` mutates same-step and future rows and asserts bit-identical features and subgraphs.
- Flipping labels leaves feature matrices identical (executed test).
- Elliptic causal subgraph is restricted to `time_step <= t` and every node label is masked to `masked_for_inference` (asserted in tests).
- Calibration/threshold fitting is validation-only: `validate_val_only_fit` raises `DataLeakageError` on any non-`val` split; XGBoost early stopping uses the val fold; test is scored once.
- **No duplicate rows across the PaySim train/test boundary**: exact match on `(step, type, amount, nameOrig, nameDest)` → **0 of 135,550** test rows.

### 5.3 PaySim: why the PR-AUC is ~0.99 — a simulator artifact, not model insight

Independent computation on the raw test slice (`step >= 591`):

| Quantity | Value |
| :--- | :--- |
| Test positives whose `amount == oldbalanceOrg` | **97.04%** (1,640 / 1,690) |
| Test negatives whose `amount == oldbalanceOrg` | **0.00%** |
| Fraud transaction types in test | `TRANSFER` 845, `CASH_OUT` 845 (100%) |
| Fraud destination prefix | `C` 1,690 / 1,690 (100%; never merchant `M`) |
| Rule: `amount == oldbalanceOrg AND type ∈ {CASH_OUT, TRANSFER}` | **PR-AUC 0.9708, precision 1.0000, recall 0.9704**, flags 1,640 |
| `isFlaggedFraud` baseline (reproduced) | PR-AUC **0.017142**, bootstrap 95% CI **[0.014609, 0.020750]** |

So a **single dataset-generation artifact** — PaySim drains the origin balance exactly on fraud — reproduces nearly the entire performance gap between the rule baseline (0.0171) and the tree models (0.9929 / 0.9988). The models' 0.9929–0.9988 is therefore a valid statement about *this simulator* and a poor statement about AML capability. Note also that `paysim_tabular_only` (0.9948) and `paysim_full_record` (0.9994) bracket the causal track, i.e. graph features add nothing measurable on top of the artifact.

**Answers to the explicit questions:**

- *Are the 0.9929 XGBoost, 0.9988 RF, and 0.0171 rule baseline on the same test split and positive definition?* **Yes.** Same 135,550-row `step >= 591` slice; same `isFraud == 1` target; rule scores `isFlaggedFraud` directly. The rule metric is reproduced exactly (0.017142) from raw data.
- *Why so high?* Simulator structure, as quantified above, not leakage: no train/test duplicates, no future-window features, labels physically excluded from `X`.
- *Bootstrap / temporal CIs?* For the rule baseline: **[0.0146, 0.0208]** (200 resamples). **No prediction vectors are persisted**, so model-level bootstrap CIs cannot be computed without re-scoring; I did **not** compute them, and no code in the repo does (`grep bootstrap|confidence_interval` finds only test-fixture helpers). Per-step drift exists (`paysim_per_step_drift.csv`, 153 test steps) and shows late steps become single-class (`skipped_single_class`), so a pooled PR-AUC is not a stable temporal estimate.
- *Actionable:* persist test scores per run to enable bootstrap CIs; add a "simulator-artifact ablation" row that confirms `amount == oldbalanceOrg` explains the score; state the artifact explicitly in the evaluation report and README rather than reporting 0.99 unqualified.

### 5.4 Elliptic: the pooled PR-AUC hides a temporal collapse

Published rows (all same test split, `illicit` = 1, `licit` = 0, `unknown` excluded):

| Track / model | PR-AUC | F1 | Brier | ECE |
| :--- | ---: | ---: | ---: | ---: |
| `elliptic_tabular_paper` XGB | **0.7621** | 0.6653 | 0.0353 | 0.0379 |
| `elliptic_local_only` XGB | 0.7592 | 0.7154 | 0.0270 | 0.0260 |
| `elliptic_full_causal` XGB | 0.7569 | **0.7103** | 0.0325 | 0.0355 |
| `elliptic_full_causal` RF | 0.7337 | 0.6985 | 0.0307 | 0.0218 |
| `elliptic_full_causal` LR | 0.2095 | 0.2853 | 0.1037 | 0.1301 |

Independent per-step decomposition of the test window (`elliptic_per_step_drift.csv`, 15 steps):

| Step range | Behaviour |
| :--- | :--- |
| 35–42 | PR-AUC 0.736–0.985; step 42 alone holds **22.07%** of all test positives |
| 43–49 | PR-AUC **0.0058–0.1136**, mean **0.0457**; F1 collapses to 0.00 at steps 43, 45, 47 |
| Pooled weighted PR-AUC | 0.7569 (as reported) |
| **Unweighted macro mean across steps** | **0.4992** |

**Answers to the explicit questions:**

- *Are 0.7621 and 0.7103 on the same test split, positive class, and time constraints?* **Same split and class:** yes (16,670 labeled nodes, 1,083 illicit, unknowns excluded identically). **But they are not the same model or track:** 0.7621 is `elliptic_tabular_paper` XGB PR-AUC; 0.7103 is `elliptic_full_causal` XGB F1. They are different metrics on different feature sets, so presenting them as a pair implies a comparison that was not run.
- *Is there a paper-aligned baseline?* Partially: `elliptic_tabular_paper` reproduces the paper's local-feature-only setup, and it actually **outperforms** the causal track by 0.005 PR-AUC — i.e. the added graph features show no measurable benefit. There is no confidence interval, so this difference is not established as either a gain or a loss.
- *Temporal honesty:* the aggregate is misleading. Operationally, from step 43 the detector is near-random, and the report should say so.
- *Actionable:* report macro/median per-step PR-AUC alongside pooled; add bootstrap CIs (requires persisted scores); rename the headline comparison to matched model+metric pairs; add a drift-aware evaluation table by step band to the evaluation report.

### 5.5 Calibration

Isotonic/sigmoid selection is validation-only and Brier/ECE are computed (`ml/calibration.py`). PaySim ECE is 6e-5 to 2e-3 (excellent, but again on an artifact-separable problem). Elliptic XGB ECE 0.026–0.038 with Brier 0.027–0.035 is plausible for a 0.065-positive-rate problem. LR is badly calibrated on Elliptic (ECE 0.130–0.201) yet its F1 is reported without caveat. No reliability-diagram numbers were re-derived here; the CSV values are read as persisted.

---

## 6. SAR Legal Integrity & Human-in-the-Loop (HITL)

### Verdict: (a) Verified & Proven

### 6.1 Structural separation — verified in `backend/src/reporting/sar_exporter.py`

`StructuredSarReport` has six top-level sections; the distinction requested is explicit:

| Section | Contents | Proves |
| :--- | :--- | :--- |
| `raw_quantitative_evidence` | identifiers, focal entity details, detected patterns, subgraph counts, `SarRiskSummary` (raw/calibrated prob, score, tier), SHAP section | **Factual data** |
| `verified_grounded_claims` | `grounding_verified`, warnings, the three claim lists | **Claim ↔ evidence citations** |
| `compiled_agent_narrative` | executive summary, typology mapping, next steps, sentence bindings, benign alternatives | **Operational narrative, clearly labelled compiled** |
| `analyst_review` | disposition, notes, `review_complete`, `incomplete_fields` | **HITL state** |
| `disclaimers_and_limitations` | dataset proxy disclaimer, pattern heuristic disclaimer, limitations, `MANDATORY_LEGAL_NON_PROOF_CAVEAT` | **Legal caveats** |

The exact legal caveat (`sar_exporter.py:31-35`):

> "MANDATORY NON-PROOF DISCLAIMER: Heuristic risk scores, TreeSHAP feature attributions, deterministic graph patterns, and AI-compiled investigation summaries represent investigative prioritization aids ONLY and do NOT constitute proof of money laundering, beneficial ownership, criminal intent, or statutory SAR filing obligation."

It is rendered in the JSON, the HTML banner (`<p><strong>Disclaimer Banner:</strong> …`), section 12, and the PDF header + section 12.

### 6.2 Operational suspicion vs. factual evidence vs. proxy label

- **Score/tier** lives only in `SarRiskSummary` and is described as a calibrated probability mapped to 0–100 (`calibrated_prob_to_risk_score`), never as guilt.
- **Proxy labels** are named in the dataset disclaimers pulled from `config/datasets.yaml` (`isFraud` "is NOT a confirmed AML label"; Elliptic illicit "NOT proof of money laundering"). The verifier enforces their presence: `verify_investigation_report` emits `MISSING_DISCLAIMER` if `label_semantics_disclaimer` or the pattern disclaimer is absent from `limitations_and_uncertainty` (`verifier.py:700-715`).
- **Ground truth in the SAR:** the only label-adjacent field is `focal_entity_details["label_at_evaluation"]`, which the domain contract restricts to `masked_for_inference` — tests assert that `"illicit"` and `"unknown"` are rejected at schema level (`test_contracts_and_isolation.py::test_elliptic_edge_identity_and_label_masking`).
- **Evaluation labels endpoint** is gated: `api/routers/evaluation.py:37` raises **403** whenever `ENABLE_EVALUATION_LABEL_ENDPOINT` is false, which is the configured default. It is the only router allowed to import `EvaluationLabelRepository`, and an AST test enforces that.

### 6.3 HITL

- New investigations persist with `analyst_disposition` unset → exporter defaults to `PENDING` and marks `analyst_disposition (still PENDING human review)` in `incomplete_fields`; empty notes become `"INCOMPLETE — Analyst review notes have not been recorded yet."` and `review_complete=False`. The pipeline **cannot** auto-close a case as suspicious.
- `PATCH /api/v1/investigations/{id}/disposition` is the only mutation path; it validates the ID format, validates the disposition against the enum (`repositories.py:537`, `update_analyst_disposition:792`), and writes an `audit_logs` row with actor and before/after semantics inside a transaction (proven by `test_deterministic_four_agent_e2e...`, which asserts `disp_cnt == 1` and rejects `NOT_A_DISPOSITION`).
- Frontend: `DispositionPanel.tsx` (explicit `PENDING` default, `actor` field), `AppShell.tsx:225` `research-disclaimer-banner`, `RiskBadge` distinguishes disposition from risk tier.

**Residual caveat (minor):** `benign_alternatives` reach the SAR as unverified prose, and the analyst disposition is free-text-adjacent (`notes`), so the human can still enter an unsupported rationale. That is appropriate for HITL (the human is the authority) but should be documented as such.

---

## 7. Consolidated Findings & Prioritised Fixes

| Priority | Finding | Area | Fix |
| :--- | :--- | :--- | :--- |
| **P1** | `grounded_candidate` pre-drafting + verbatim canonical-text requirement means the LLM cannot reason or rephrase | 1, 2 | Introduce a real evidence catalog + tool-based selection; or relabel the LLM stage as a non-authoritative renderer and drop the claim of autonomy |
| **P1** | False `NO_TYPOLOGY_MATCH` passes verification on a case with two matched typologies | 3 | Verify "no typology applies" against `typologies.yaml`; require `MATCHES_TYPOLOGY_RULE` support |
| **P1** | PaySim 0.99 PR-AUC is a simulator artifact (`amount == oldbalanceOrg`, 97.04% vs 0.00%) | 5 | Report the artifact ablation explicitly; persist scores for bootstrap CIs; qualify headline claims |
| **P2** | Retry never reaches the narrator and is a structural no-op in deterministic mode | 4 | Route by failing agent; feed diagnostics to the narrator; add a deterministic no-op regression test |
| **P2** | Elliptic pooled 0.7569 vs per-step macro 0.499; collapse after step 42; 0.7621 and 0.7103 are different tracks/metrics | 5 | Report per-step macro/median and step-band drift; compare matched model+metric pairs; add CIs |
| **P2** | Token/model/latency telemetry empty; `LLMCompletionResult` unused; no provider availability guard in `run_investigation` | 2 | Parse `usage` in both adapters; add startup health check + fail-fast or explicit fallback |
| **P3** | `benign_alternatives` and `typology_label` for `NO_TYPOLOGY_MATCH` are unverified free text | 3, 6 | Bind to claims or label as unverified hypotheses; pin the null-typology label |
| **P3** | Contradiction grouping keyed on `attribute_key` can be evaded | 3 | Group at `(subject, predicate)` for cross-claim checks |
| **P3** | Baselines and metrics reported without CIs; LR Elliptic calibration poor but F1 quoted bare | 5 | Add CIs and calibration caveats to the evaluation report |

---

## 8. Reproducibility Appendix

| Check | Command | Result |
| :--- | :--- | :--- |
| Targeted unit suites | `./.venv/Scripts/python.exe -m pytest tests/unit/test_agents_deterministic.py tests/unit/test_temporal_leakage.py tests/unit/test_contracts_and_isolation.py tests/unit/test_sar_exporter.py -q` | **27 passed** (no failures; one LangGraph pending-deprecation warning) |
| Provider config | `grep -E '^(LLM_PROVIDER\|OLLAMA_MODEL\|OPENAI_MODEL)' .env` | `deterministic`, both models empty |
| Ollama liveness | `curl -m 4 http://localhost:11434/api/tags` | unreachable |
| PaySim test-slice recount | temp read-only script over raw CSV, `step >= 591` | 135,550 rows / 1,690 pos / 97.04% artifact fraction / 0 duplicate overlap |
| Elliptic label recount | temp read-only script over `labels_metadata.parquet` | 1,083 illicit test; unknown 94,423 / 11,948 / 50,834; 0 txId overlap |
| Verifier probes | temp read-only script | 3/4 rejected; false `NO_TYPOLOGY_MATCH` **passed** |

**Not proven in this audit:** live LLM behaviour, model-level bootstrap confidence intervals, Neo4j-backed graph behaviour (not exercised), and frontend rendering (not opened in a browser).
