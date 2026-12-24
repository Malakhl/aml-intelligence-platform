# G10 — Gemini-Only Architecture Audit

- **Project:** AML Detection Platform
- **Date:** 2026-12-24
- **Scope:** audit only; no code, test, configuration, or database change
- **Verdict:** **FAIL** (for Gemini-only readiness)

**No live Gemini or Groq call was made. No provider quota was used.**

Evidence labels used in this report:

| Label | Meaning |
|---|---|
| **CODE** | Read in source, not executed |
| **TEST** | Existing test, executed under the isolation guard (Section I.1) |
| **SIM** | Temporary script outside the repository. It ran real project code against `httpx.MockTransport` responses. It shows how this code reacts to a given response, not how Google behaves |

Paths under `agents/`, `api/`, `core/`, `domain/`, `graph/`, `ml/`, `storage/`, and `datasets/` are relative to `backend/src/`.

---

## A. Executive Summary

| Question | Answer |
|---|---|
| Is Gemini-only currently achieved? | **No.** It cannot be selected: `LLM_PROVIDER=gemini` is rejected at startup. |
| Is Groq still active or reachable? | **Yes.** Groq is the *primary* provider in the local runtime configuration. Gemini is called only after Groq returns HTTP 429. |
| Is deterministic fallback preserved? | **Partly.** It works in the Pattern and SAR ReAct agents. In the LangGraph nodes it exists only inside the Groq failover wrapper and covers only some errors. |
| Is the design compatible with the Gemini Free Tier? | **Not safely.** Calls per workflow are bounded, but there is no rate limiter, no shared quota state, and no use of provider retry information. |
| Are the AML safeguards intact? | **Yes, within the audited scope.** No weakening was found. |

### Main findings

| ID | Severity | Finding |
|---|---|---|
| F1 | Critical | Gemini cannot be the primary provider. It exists only as Groq's secondary. |
| F2 | Critical | With Gemini as a direct provider, any Gemini failure in a LangGraph node aborts the investigation (HTTP 503) instead of falling back. |
| F3 | High | In the current chain, Gemini is called again after it has returned 429, once per remaining LangGraph node. |
| F4 | High | A LangGraph run in which every node fell back is still recorded as `execution_mode="llm"`. |
| F5 | High | No request pacing, concurrency limit, quota memory, or `Retry-After` handling exists for Gemini. |
| F6 | Medium | The SAR agent can restart its whole loop once, so its worst case is 16 calls, not 8. |
| F7 | Medium | Docker Compose does not pass any Groq, Gemini, failover, or pattern-mode variable to the API container. |
| F8 | Medium | With Gemini used directly, up to 500 characters of the provider error body reach fallback reasons and API errors. |
| F9 | Medium | Two unit tests open the real operational SQLite database when run normally. |

---

## B. Provider Inventory

### B.1 Runtime selection

`create_llm_provider()` in `agents/providers/factory.py:44-91` is the single provider factory.

| `LLM_PROVIDER` | Result | External |
|---|---|---|
| `deterministic` (code default) | `DeterministicLLMProvider` | No |
| `ollama` | `OllamaLLMProvider` | Local by default |
| `openai` | `OpenAILLMProvider` | Yes |
| `groq`, failover on (default) | `FailoverLLMProvider(Groq → Gemini → deterministic)` | Yes, both |
| `groq`, failover off | `GroqLLMProvider` | Yes |
| `gemini` | **Rejected** with a Pydantic `ValidationError` (SIM) | — |

Setting only Gemini credentials does not help: `LLM_PROVIDER=groq` without a Groq key raises `ProviderConfigError` (SIM).

The local `.env` selects Groq with failover enabled, and both Groq and Gemini keys are set. No values are reproduced here. The code default and `.env.example` select `deterministic`.

### B.2 Where the provider is reached

| Entry point | Path | Provider used in `auto` mode |
|---|---|---|
| `POST /investigations/{dataset}/{record}/run` | `api/routers/investigations.py:97` | Factory. `auto` is the API default (`api/schemas.py`) and the frontend default (`frontend/src/api/client.ts`) |
| `POST /investigations/plan-query` (copilot) | `agents/planner_copilot.py:203, 381` | Factory |
| MCP `run_sar_investigation` | `mcp_server.py:103` → `agents/aml_tools.py:596, 707` | Factory; also accepts `react` |
| LangGraph default | `agents/graph.py:97` | Factory |

With the current local configuration, a normal investigation started from the UI therefore calls **Groq first**.

### B.3 Groq references

| File | Function / item | Usage | Classification |
|---|---|---|---|
| `agents/providers/factory.py:9, 67-89` | `create_llm_provider` | Builds Groq as primary | **Active production dependency**; factory |
| `agents/providers/groq_adapter.py` | `GroqLLMProvider` | HTTP client for the Groq API | **Active production dependency**; adapter |
| `agents/providers/failover.py` | `FailoverLLMProvider` | Primary → secondary on 429. Provider-neutral code; Groq is named only in docstrings | **Automatic failover** |
| `core/config.py:89-91, 118, 139` | `groq_base_url`, `groq_api_key`, `groq_model` | Settings and validators | Environment variable |
| `core/config.py:93-94` | `llm_failover_enabled` | Enables the Groq-first chain | Automatic failover setting |
| `domain/enums.py:67` | `LLMProviderKind.GROQ` | Selectable provider | Active configuration |
| `.env` | Provider selector, key, model | Selects Groq | **Active runtime configuration** |
| `.env.example:41-71` | Provider, failover, and Groq blocks | Template and comments | Environment template |
| `agents/providers/base.py:97, 128, 143` | Docstrings | Describe the OpenAI-style tool format | Documentation only |
| `agents/aml_tools.py:934` | Docstring | Same | Documentation only |
| `frontend/src/types/aml.ts:491` | Comment | Example value | Documentation only |
| `agents/sar_react_agent.py:662-672` | Retry on `tool_use_failed` | Does not name Groq. The strings look like Groq error text | Requires confirmation; see F6 |
| `docs/audits/G9_GIT_SNAPSHOT_REPORT.md` | — | Historical record | Documentation only |
| `frontend/package-lock.json:3136` | Integrity hash | Accidental text match | Not a reference |

Test files with Groq references (all test-only, using mocks or fake providers):

- `tests/unit/`: `test_llm_failover.py`, `test_failover_unsigned_history.py`, `test_llm_tool_calling.py`, `test_llm_provider_config.py`, `test_gemini_aml_react_flow.py`, `test_gemini_thought_signature.py`, `test_pattern_react_agent.py`, `test_sar_react_agent.py`, `test_sar_react_hardening.py`
- `tests/integration/`: `test_pattern_agent_fallback.py`, `test_react_persistence_integration.py`

**Not found:** a Groq SDK in `pyproject.toml` or the installed packages (all adapters use `httpx`), Groq in Docker files, scripts, or `config/`. There is no `.github` directory, and no CI configuration was found.

### B.4 Gemini references

| File | Function / item | Usage | Classification |
|---|---|---|---|
| `agents/providers/gemini_adapter.py` | `GeminiLLMProvider` | OpenAI-compatible HTTP adapter | Adapter |
| `agents/providers/factory.py:17-41` | `_create_gemini_secondary` | The only production construction of Gemini | Secondary only |
| `core/config.py:95-97` | `gemini_*` settings | Base URL, key, model | Environment variable |
| `.env.example:73-76` | Comment | "used only when Groq returns HTTP 429" | Template; matches the code |

Other external route: `openai_base_url` is configurable, so the OpenAI adapter can target any compatible endpoint. A strict Gemini-only policy must cover this adapter as well.

### B.5 Gemini-primary is not Gemini-only

The present system is neither. It is **Groq-primary with a conditional Gemini secondary**. Making Gemini primary would still leave Groq reachable through the enum, factory branch, settings, and adapter.

---

## C. Gemini Compatibility (G6)

The five Gemini and failover test files total 83 tests, which equals the G6 figure. All 83 passed again in G10. **All use mocked transports.**

| # | Item | Result | Evidence |
|---|---|---|---|
| 1 | Client initialization | OK; key and model are required | CODE `gemini_adapter.py:116-138`; TEST |
| 2 | Model configuration | OK; no hardcoded model | CODE; TEST |
| 3 | Tool schemas | Closed and complete, but sent **unsanitized**: `default`, `anyOf` with `null`, `additionalProperties` | TEST `test_gemini_aml_tool_schemas.py`. **Real acceptance unverified** |
| 4 | Single tool call | OK | TEST |
| 5 | Parallel tool calls | IDs, order, and results preserved | TEST |
| 6 | Signature parsing | `extra_content` is deep-copied; malformed values are rejected | CODE `:331-345`; TEST |
| 7 | Signature preservation | Replayed on later turns, including after SAR observation compaction | TEST |
| 8 | First-call-only signature | Only the first call in a parallel turn must be signed; none are fabricated | CODE `:56-71`; TEST |
| 9 | Unsigned history | Rejected before any HTTP request | TEST |
| 10 | Cross-provider history | Groq tool history is never sent to Gemini; falls back instead | CODE `failover.py:391-411`; TEST |
| 11 | Error handling | 429, other 4xx, 5xx, timeout, and malformed output are classified | CODE `:149-194`; TEST |
| 12 | Redaction | The API key is not placed in messages. Error bodies are **not** redacted (F8) | CODE; TEST; SIM |

Remaining uncertainties:

- Whether Google accepts the exact schemas, the `json_object` mode, and the configured model.
- Whether the configured model always signs the first tool call. If it does not, every ReAct run would stop on its second turn and fall back.
- Whether real tool-call IDs are always present and unique. The adapter rejects missing or duplicate IDs.

---

## D. Deterministic Fallback (G7)

The dedicated G7 file (11 tests) passed. G10 did not reproduce the exact list of files behind the historical 194 total.

### D.1 Behavior by component

| Component | Gemini failure result | Evidence |
|---|---|---|
| Pattern ReAct agent | Falls back on any provider error; 1 call on an immediate 429 | TEST, SIM |
| SAR ReAct agent | Falls back on 429, 403, and 500, then validates the report; 1 call each | TEST, SIM |
| LangGraph nodes, current chain | Falls back if Gemini returns 429, 5xx, a timeout, or malformed output. **Aborts** on Gemini 4xx such as 403 | SIM, CODE |
| LangGraph nodes, Gemini used directly | **Always aborts** | SIM |
| Copilot planner | Falls back to the deterministic plan and answer | CODE, SIM |

### D.2 F2 — LangGraph nodes have no fallback of their own

`run_structured_step()` (`agents/nodes/_common.py:80-125`) has no error handling, and the four node functions do not catch provider errors. Fallback comes only from `FailoverLLMProvider`.

| Scenario (SIM) | Result |
|---|---|
| Gemini direct, 429 on first calls | Raises `ProviderRateLimitError` |
| Gemini direct, 429 after two good calls | Raises; the completed work is lost |
| Current chain, Groq 503 | Raises; Gemini is never tried |
| Current chain, Groq 429 then Gemini 403 | Raises `ProviderRequestError` |

`api/main.py:200` maps these errors to HTTP 503. Nothing is persisted, because saving happens after the graph completes (`agents/graph.py:280`).

**This is the most important migration risk:** replacing Groq with a plain `GeminiLLMProvider` would remove the only fallback the LangGraph nodes have.

### D.3 Reuse of the existing wrapper

SIM also tested the existing class as `FailoverLLMProvider(primary=Gemini, secondary=None)`:

| Gemini response | Result |
|---|---|
| 429 | Completes deterministically. Only the two parallel first calls reach Gemini, then it is not called again |
| 429 after two good calls | Completes; providers reported as `gemini,deterministic` |
| 503 | **Raises** |
| 403 | **Raises** |

The wrapper is a workable base for quota errors but would need to cover the other failure types.

### D.4 F4 — Misleading execution mode

`agents/graph.py:175-179` sets `execution_mode` **before** the graph runs. With both providers returning 429, all four nodes reported `deterministic_fallback`, yet the investigation reported `execution_mode="llm"` (SIM).

- The in-memory result also carries correct `actual_provider` and `deterministic_fallback_used` values.
- `save_investigation()` does not store those two fields, so the persisted record and API response show `llm`. The truth remains only in each trace's `token_usage`.
- `run_sar_investigation` in `auto` mode also omits both fields from its payload (`agents/aml_tools.py:725-738`).

This breaks the requirement that fallback must never be presented as LLM execution. The Pattern and SAR ReAct paths label fallback correctly.

### D.5 Loops

No infinite retry or fallback loop was found. A quality failure in the SAR agent (invalid JSON, failed validation, iteration limit) returns **no report** and does **not** trigger deterministic fallback. This is fail-closed, but it can use all 8 calls and produce nothing (SIM).

### D.6 Difference from the target architecture

| Target | Current |
|---|---|
| Gemini is the provider | Groq first, Gemini after a Groq 429 |
| Any Gemini failure → deterministic | True for ReAct agents; incomplete for LangGraph nodes |
| Validate the fallback output | Implemented |
| No Groq | Groq is active |

---

## E. Four-Agent Audit

The project uses two naming schemes. The LangGraph nodes are `triage_agent`, `explainability_agent`, `compliance_agent`, and `supervisor_narrator_agent`. The four roles below map onto modules as shown.

### Agent 1 — Graph Builder: **PASS**

| Check | Result | Evidence |
|---|---|---|
| NetworkX construction | Bounded hops and node limits | CODE `graph/networkx_builder.py` |
| Neo4j | Optional; falls back to local split files on connection or configuration errors | CODE `agents/aml_tools.py:106-134`; TEST with a mocked driver |
| Dataset isolation | Separate labels and relationship types | CODE `graph/neo4j_schema.py`; TEST |
| LLM dependency | None | CODE |

No live Neo4j instance was tested.

### Agent 2 — Pattern Detector: **PASS WITH LIMITATIONS**

| Check | Result | Evidence |
|---|---|---|
| Default mode | `deterministic`; ReAct is opt-in | CODE `core/config.py:66` |
| Tools | Exactly `get_case_subgraph`, `detect_aml_patterns`, `get_typology_rules` | CODE; TEST |
| Grounding | Pattern types come only from the detector; unsupported claims are dropped and recorded | CODE `pattern_react_agent.py:443-520`; TEST |
| Fallback | Works. After a 429 the rest of the workflow makes no further LLM call | TEST; SIM |

Limitations: Gemini is reachable only through Groq. Tool observations are not compacted in this agent, which increases token use.

### Agent 3 — Risk Evaluator: **PASS**

| Check | Result | Evidence |
|---|---|---|
| Scoring | Trained model, calibrator, risk score, and tier are pure ML code | CODE `ml/scoring.py:293-446` |
| SHAP | Additivity check raises on mismatch | CODE; TEST |
| Gemini dependency | **None** for score, calibration, tier, or SHAP | CODE |

The LLM only rewrites the explanation in the `explainability_agent` node. If that call fails, the workflow can abort (F2), but `POST /analyze` is unaffected. Tests used synthetic models, so production artifacts were not re-scored.

### Agent 4 — SAR Generator: **PASS WITH LIMITATIONS**

| Check | Result | Evidence |
|---|---|---|
| Tools and access | Four tools; cross-dataset and cross-record calls are denied | CODE `sar_react_agent.py:115-138`; TEST |
| Validation | Mandatory; the system re-validates if the model did not | CODE `:718-748`; TEST |
| SHA-256 binding | Report hash, dataset, and record must all match | CODE `:141-268`; TEST |
| Persistence | Refused for unvalidated or mismatched reports | TEST |
| Fallback | Works and is labelled correctly | TEST; SIM |

Limitations: the loop restart (F6). The REST API rejects `react` mode by schema, so the ReAct SAR agent is reachable through MCP and the copilot tool, not `POST /run`.

---

## F. LangGraph Audit

```text
START → triage_agent + explainability_agent (parallel)
      → compliance_agent → supervisor_narrator_agent → END
                                   └─ one bounded verifier retry
```

| Check | Result | Evidence |
|---|---|---|
| Node order and join | Matches the expected design | CODE `agents/graph.py:56-80` |
| Parallel execution | Real: two provider requests overlapped | SIM |
| Conditional routing | One verifier retry at most; routed to the responsible agent | CODE `:42-48`; SIM (8 calls maximum) |
| Quota errors causing retries | None. Retries are triggered only by the verifier | CODE; SIM |
| State after provider errors | The run aborts before persistence, so no partial record is stored | CODE |
| SQLite tracing | Written after completion with per-node telemetry | CODE; TEST |
| Human disposition | `PATCH /investigations/{id}/disposition` with an audit entry | CODE only |
| Output validation | Pydantic per node, then the closed-world verifier | CODE; TEST |

Provider-related risks: F2, F3, and F4. In addition, both parallel nodes share one provider object whose failover flags have no lock. In the 429 simulation this let both nodes call the primary before either saw the switch. The effect was one extra call, not corrupted state.

---

## G. Free Tier Safety Audit

**No live API calls were made.** The limits below (15 RPM, 250,000 TPM, 500 RPD) are your earlier observations. They were not re-verified and may have changed.

### G.1 Required mechanisms

| # | Mechanism | Status | Evidence |
|---|---|---|---|
| 1 | Handles 429 | **Yes** | `gemini_adapter.py:177` |
| 2 | Distinguishes quota from other failures | **Partly.** 429 has its own class, but `RESOURCE_EXHAUSTED` and per-minute versus per-day limits are not parsed | CODE |
| 3 | Avoids uncontrolled retries | **Yes.** One HTTP attempt per call | CODE; SIM |
| 4 | Bounded exponential backoff | **No.** Gemini has no backoff. Groq has one bounded, non-exponential retry, disabled inside failover | CODE |
| 5 | Respects provider retry information | **No** for Gemini. `Retry-After: 7` was ignored and discarded | SIM |
| 6 | Avoids unnecessary parallel requests | **No.** Two nodes call at once and there is no global limit | SIM |
| 7 | Prevents retry loops across agents | **Yes** | CODE; SIM |
| 8 | Falls back when Gemini is unusable | **Partly** (Section D) | SIM |
| 9 | Stops calling Gemini after quota exhaustion | **No** in the current LangGraph chain (F3) | SIM |
| 10 | Limits repeated calls in SAR generation | **Bounded, not minimal**: 8 iterations, 16 worst case. Validation itself makes no LLM call | CODE; SIM |

### G.2 F3 — Repeated calls after quota exhaustion

When Groq and Gemini both return 429, `FailoverLLMProvider` stays on Gemini but never records that Gemini is exhausted (`failover.py:219-262, 294`). SIM measured **4 Gemini calls, all rejected**, in one investigation. Every new investigation also starts again with no memory of the earlier exhaustion.

### G.3 Calls per operation

| Operation | Typical | Maximum | Basis |
|---|---:|---:|---|
| LangGraph, deterministic pattern mode | 4 | 8 | SIM |
| LangGraph, Pattern ReAct mode | 4 + pattern turns | 13 | 5 + 8, CODE |
| SAR ReAct agent | Varies | 16 | SIM |
| Copilot query | 2 | About 162 | 1 plan + 10 SAR ReAct steps × 16 + 1 answer; theoretical, CODE |

### G.4 RPM, RPD, and TPM

- **RPM:** at 15 RPM, about three typical investigations fit in a minute. Two worst-case runs (16 calls) exceed it. Nothing in the code paces requests.
- **RPD:** at 500 RPD, about 125 typical or 62 worst-case LangGraph investigations fit in a day. Nothing counts daily use.
- **TPM:** four synthetic requests totalled about 64 KB, or very roughly 16,000–21,000 input tokens at 3–4 bytes per token. Real cases will differ. Token use is recorded afterwards but never checked against a budget.
- **Size limits:** the tool payload cap is 2,000,000 characters (`base.py:333`), which could exceed 250,000 tokens in one request. Structured requests, including the copilot answer that embeds full tool outputs, have no size cap.

### G.5 F6 — SAR loop restart

`sar_react_agent.py:662-672` reruns the entire loop once if the error contains `tool_use_failed` or `failed to parse tool call`. A mocked Gemini error with such text produced 16 calls. Whether Gemini ever returns this text is unknown.

### G.6 Conclusion

The design is **bounded but not quota-aware**. Low, sequential use may stay under the observed limits, but the code does not enforce this.

---

## H. Security and Data Integrity

| Safeguard | Status | Evidence |
|---|---|---|
| PaySim and Elliptic ontologies separate | Intact | TEST `test_contracts_and_isolation.py`, `test_neo4j_schema_and_loader.py` |
| No cross-dataset bridges | Loaders create none; a bridge-count query exists. The live graph was not queried | CODE `graph/neo4j_schema.py:409-416` |
| Cross-dataset tool access denied | Intact in both ReAct agents | TEST |
| PaySim `isFraud` as proxy label only | Kept out of features and scoring | CODE; TEST |
| Elliptic unknown nodes | Never converted to licit; excluded from supervised loss; kept in topology | CODE `ml/trainer.py:176-235`; TEST |
| Temporal leakage protections | Intact | TEST |
| Evidence provenance | Intact | TEST `test_phase_c1_9_provenance_cache.py` |
| Grounded claims and sentence bindings | Intact | TEST |
| SHA-256 report binding and SAR validation | Intact | TEST |
| Ground-truth key blocking in tool output | Intact | CODE `agents/aml_tools.py:37-54` |
| API validation and typed errors | Intact | CODE |

Observations:

- **F8, error bodies.** `gemini_adapter.py:170` copies up to 500 characters of the response body into the exception. The failover wrapper hides this for 429 and 5xx by reporting class names only. With Gemini used directly, the text reached the SAR `fallback_reason` (SIM), and raised errors become the HTTP 503 `detail`.
- **API authentication is optional.** It is enforced only when `API_AUTH_KEY` is set, and that variable is absent from the local `.env`. An exposed API would let any caller spend provider quota.
- **Copilot arguments.** `_bind_step_args` (`planner_copilot.py:258-278`) keeps a `dataset_id` or `record_id` chosen by the LLM instead of forcing the requested case. This does not merge datasets, but it is looser than the ReAct agents.
- **Data sharing.** LLM prompts include case evidence such as record identifiers and claims. Check the provider's data-use terms before sending non-public data.

---

## I. Known Limitations

### I.1 Tests executed in G10

Isolation did not rely on the tests' own claims. A guard outside the repository blanked all provider and Neo4j credentials. It also blocked external connections, local service ports, the project databases, and writes inside the project. Five control probes confirmed that it blocks.

| Group | Files | Tests | Result |
|---|---:|---:|---|
| Provider, Gemini, failover | 7 | 113 | **PASS** |
| Pattern, SAR, G7 fallback, persistence | 6 | 115 | **PASS**, with the F9 qualification |
| AML safeguards | 13 | 115 | **PASS** |
| **Total** | **26** | **343** | **0 failures, 0 skipped** |

No test attempted an external connection.

| Item | Status |
|---|---|
| `tests/integration/test_api_react_mode_exposure.py` | **BLOCKED**, as in G8. App startup would initialize the default SQLite database. It is not counted as passed |
| Other test files, frontend tests, live validation scripts | **NOT RUN** |
| Docker, disposition endpoint, copilot limits | **STATICALLY VERIFIED** |

### I.2 F9 — Tests that open the real database

`test_groq_unavailable_fallback` and `test_in_loop_provider_error_fallback` in `tests/unit/test_sar_react_agent.py` use real fallback code with default settings. The guard blocked both from opening `data/db/aml_ops.db`.

- Normally, `connect_sqlite()` would open that file and run `PRAGMA journal_mode = WAL`.
- Both tests passed even though the block made their deterministic report fail, because they check only the status and reason. They do not prove that a fallback report was produced. The G7 tests do.
- G8 recorded only one test as unsafe for this reason, so its list was incomplete.

### I.3 Not verified

- Any real Gemini behavior: schemas, signatures, model availability, error bodies, or retry headers.
- Current Free Tier limits.
- A live Neo4j graph or a running container.
- Real case prompt sizes; the measurements used a synthetic case.
- The internal consistency of the SQLite databases.

---

## J. Recommendations

None of these were implemented.

### J.1 Required before Gemini-only deployment

1. Add Gemini as a selectable provider in the enum and factory (F1).
2. Give every LangGraph node deterministic fallback for **all** Gemini failures: 429, 5xx, timeout, 4xx, and malformed output (F2). Do this before or together with item 1.
3. Stop calling Gemini for the rest of a workflow after quota exhaustion (F3).
4. Set and persist `execution_mode` from what actually ran, and expose the fallback fields in the API (F4).
5. Remove Groq from the reachable runtime: factory branch, settings, and local configuration. Decide whether the OpenAI adapter should stay selectable.
6. Add a process-wide Gemini limiter for request rate and concurrency (F5).
7. Pass the required Gemini variables through Docker Compose if containers are used (F7).
8. Add mocked tests for Gemini as primary, covering each failure type in every node.

### J.2 Recommended improvements

1. Parse `Retry-After` and quota details, and separate per-minute from per-day exhaustion.
2. Share quota state across investigations, with a cooldown.
3. Remove or restrict the SAR loop restart (F6).
4. Redact provider error bodies before they reach API responses or stored reasons (F8).
5. Cap structured prompt size, and compact Pattern agent observations.
6. Limit SAR steps per copilot query, and bind the copilot to the requested record.
7. Isolate the two tests in F9 and the blocked G8 test with temporary databases.
8. Set `API_AUTH_KEY` wherever the API is reachable by others.

### J.3 Optional improvements

1. Run the two parallel nodes sequentially when using the Free Tier.
2. Reduce LLM calls per investigation; the nodes already compute complete deterministic content first.
3. Add a daily request counter to the health endpoint.
4. Update the README and provider docstrings after migration.
5. With explicit approval, run one minimal live request to confirm schema and signature acceptance.

---

## K. Final Verdict

# FAIL

**Gemini-only architecture is not implemented, and switching to it today would be unsafe.**

1. Groq is the active primary provider, and `LLM_PROVIDER=gemini` is rejected.
2. Using Gemini directly aborts LangGraph investigations on any Gemini failure.
3. The current chain keeps calling Gemini after quota exhaustion.
4. Fully deterministic runs can be stored as LLM runs.
5. No mechanism enforces Free Tier limits.

"PASS WITH LIMITATIONS" was not chosen because these are observed gaps in the audited capability, not only unverified details.

The verdict applies to **Gemini-only readiness**, not to the whole platform. The Gemini adapter, ReAct fallbacks, ML scoring, report validation, and AML safeguards passed the checks performed here and form a sound base for the migration.

---

## L. Integrity Check

Measured immediately before this report was created:

| Check | Result |
|---|---|
| Live API calls / quota used | None / none |
| Git status versus G10 start | Identical (66 paths) |
| Git status versus G9 | The 65 recorded paths plus the G9 report; no unexpected change |
| Contents of the 65 paths versus the snapshot | Identical |
| Project files (595; excludes `.git`, `.venv`, `node_modules`) | Size and modification time unchanged |
| `.env` | Hash prefix unchanged (`d8a2861add099026`) |
| `data/db/aml_ops.db`, `data/db/mlflow.db` | Size and modification time unchanged |
| HEAD, Git index hash, staged files, stashes | Unchanged; none staged; none stashed |
| G9 snapshot (739 files) | Size and modification time unchanged |
| New project files | This report only |

Test output and the simulation scripts were kept in a temporary directory outside the repository.

*End of G10. G11 was not started, and no recommendation was implemented.*
