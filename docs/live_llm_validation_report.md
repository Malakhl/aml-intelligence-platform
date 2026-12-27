# Live LLM Validation

## Current status (2026-12-26)

**Provider in use: Gemini (`gemini-3.5-flash-lite`). Status: ready for a supervised demonstration, with the limits below.**

| Live run | Record | Requests | Time | Tokens | Result |
|---|---|---|---|---|---|
| Four-agent workflow (`inv_paysim_0bc38c9b77d0`) | one PaySim record | 4 | about 36 s | about 41,600 | Completed, grounding verified, rubric 6/6, action `ESCALATE_STR_REVIEW` |
| ReAct SAR agent | the same record | 4 | 11.7 s | about 6,300 | Report validated; not stored |
| ReAct pattern agent (2026-12-26) | one Elliptic record (`71988716`) | 4 | 16.7 s | about 6,900 | Completed in 4 of 5 allowed turns, no fallback; not stored |

In the two PaySim runs, both on 2026-12-24, the final report was identical to the one computed by code, because the LLM works from a `grounded_candidate`.

In the Elliptic run, Gemini called `get_case_subgraph`, `detect_aml_patterns`, and `get_typology_rules`, then wrote its answer. The transactions, their order, the time step, and the `LAYERING` pattern in its summary all match the recorded evidence. The prompt suggests this tool order, and the pattern was found by the code detector, not by Gemini.

Not tested live: the four-agent workflow and the ReAct SAR agent on Elliptic, the ReAct pattern agent on PaySim, the correction loop after a rejected draft, and the optional LLM narrative (off by default). These paths are covered by offline tests only. Three runs on two records do not measure reliability.

The section below is the earlier Ollama test. Its `NOT READY` verdict applies to local Ollama on this computer, not to Gemini.

---

## Earlier test (2026-12-10): Phase 2.2, local Ollama

**Date:** 2026-12-10
**Scope:** live provider connectivity, four-agent integration, adversarial probes, retry/reflection, and asset integrity.
**Mode under test:** `LLM_PROVIDER=ollama` (the value in `.env`). `deterministic` mode stays the CI default.

**Read-only guarantee:** every investigation ran against a throwaway SQLite file under the system temp folder. No dataset, model bundle, operational database, or Neo4j store was written. Secret values were never printed.

**Final verdict: `NOT READY` for live LLM operation on this host as configured.**
`deterministic` mode remains `READY` and test-verified. See [Verdict](#9-final-verdict) for the exact scope.

---

## 1. Provider availability

| Check | Result |
|---|---|
| Ollama endpoint | `http://localhost:11434` |
| `GET /api/tags` | HTTP 200 (2,146 ms on the first, cold call) |
| `GET /api/version` | HTTP 200, version `0.40.21` |
| Installed models | `qwen2.5:3b` (only model) |
| Configured `OLLAMA_MODEL` | `qwen2.5:3b` — present |
| Model details | `qwen2`, 3.1B params, Q4_K_M, 1.93 GB, `context_length=4096` |
| `is_available()` | `True` |

OpenAI: `OPENAI_API_KEY` is empty and `OPENAI_MODEL` is empty in `.env`, so **no live OpenAI call was made**. Configuration-only validation confirms the adapter fails fast:

```
ProviderConfigError: OPENAI_API_KEY must be set in environment configuration when LLM_PROVIDER=openai.
```

## 2. Exact model used

- Provider: `ollama`
- Model: `qwen2.5:3b` (Ollama 0.40.21)
- Temperature: `0.0` (from `LLM_TEMPERATURE`)
- Structured output: JSON-schema constrained decoding (`format` = Pydantic JSON schema)
- Runtime: CPU only (`size_vram = 0`), default context `4096`

## 3. Tests actually executed

Three probe scripts were added under `scripts/` and run with `.venv/Scripts/python.exe`:

| Probe | Purpose |
|---|---|
| `scripts/phase22_live_validation.py` | endpoint, minimal completion, live graph run, verifier tamper suite, malformed transport, provider guards, deterministic retry |
| `scripts/phase22_live_sequential.py` | long-budget LangGraph attempt plus sequential four-node harness |
| `scripts/phase22_live_claims.py` | per-agent token telemetry and `verify_claims` on each live agent output |

Also re-run (3 tests, all pass):

```
pytest tests/unit/test_agents_deterministic.py -k "supervisor_bounded_single_retry_loop or reflection_routing_targets_the_responsible_stage or deterministic_retry_is_a_bounded_noop"
```

No backend source file was modified. No existing guardrail was removed or weakened.

## 4. Token usage and latency

### Minimal structured completion (connectivity)

| Field | Cold run | Warm run |
|---|---|---|
| model | `qwen2.5:3b` | `qwen2.5:3b` |
| latency_ms | 11,433.0 | 3,426.2 |
| prompt_tokens | 44 | 44 |
| completion_tokens | 14 | 14 |
| content | `{"status": "ok", "risk_bucket": "medium"}` | same |

Telemetry is populated from Ollama `prompt_eval_count` / `eval_count`.

### Live four-agent run — three agents completed, one did not

| Agent | Wall latency | `latency_ms` (provider) | prompt_tokens | completion_tokens | Schema (Pydantic) | Claims verified |
|---|---|---|---|---|---|---|
| `triage_agent` | 372,231.6 ms | 372,227.0 | 4,084 | 1,185 | PASS | 4 / 4 |
| `explainability_agent` | 568,454.6 ms | 568,438.3 | 3,446 | 2,350 | PASS | 9 / 9 |
| `compliance_agent` | 356,272.4 ms | 356,261.5 | 2,855 | 1,417 | PASS | 3 / 3 |
| `supervisor_narrator_agent` | timeout | timeout | — | — | **FAIL (no output)** | not reached |

Triage consumed 4,084 prompt tokens, which is at the model's 4096-token context limit (see limitation 2).

**No live LangGraph run completed.** The provider was reachable, but the graph could not finish:

| Budget | Outcome |
|---|---|
| configured 60 s (`LLM_TIMEOUT_SECONDS`) | `ProviderConfigError: Ollama request timed out after 60s` in `explainability_agent` |
| probe 300 s | `ProviderConfigError ... timed out after 300s` in `triage_agent` |
| probe 600 s, real LangGraph parallel fan-out | `ProviderConfigError ... timed out after 600s` |
| probe 600 s, sequential node harness | triage, explainability, compliance PASS; narrator timed out after 600 s |

The two parallel branches alone need about 372 s + 568 s of serialized CPU inference, and the single Ollama runner cannot serve both requests at once. The narrator prompt is larger than both, so it exceeded the 600 s budget.

## 5. Four-agent results

| Agent | Live result | Canonical statement check (`render_canonical_statement`) | Verifier diagnostics (claim level) |
|---|---|---|---|
| `triage_agent` | Completed, schema valid | PASS — 4 claims, all rendered exactly | none |
| `explainability_agent` | Completed, schema valid | PASS — 9 claims, all rendered exactly | none |
| `compliance_agent` | Completed, schema valid | PASS — 3 claims, all rendered exactly | none |
| `supervisor_narrator_agent` | **Did not complete** (timeout, no report) | **Not evaluated live** | **Not evaluated live** |

Per-agent claim verification used `agents.verifier.verify_claims` (allowlist, evidence-path binding, value equality, canonical text, contradictions). All 16 live claims passed.

The **closed-world report verifier** (`verify_investigation_report`) never ran on a live report: the narrator produced no output. Deterministic and adversarial verification results are in sections 4 and 7.

**Observation:** the live triage output contained 4 claims, while the deterministic payload carries about 10. The model kept a subset of the candidate claims but dropped the rest. This still verified, because the verifier checks claims that exist, not completeness of coverage.

## 6. Verifier pass/fail details

Deterministic baseline (same PaySim fixture, `risk_score=92.5`): `COMPLETED`, `grounding_verified=true`, `retry_count=0`, no diagnostics, typologies `PAYSIM_RAPID_PASSTHROUGH_LAYERING` and `PAYSIM_SMURFING_FAN_IN_OUT`, action `ESCALATE_STR_REVIEW`.

Seven tampered reports were re-checked with `verify_investigation_report`. All were rejected:

| Injected defect | `passed` | Diagnostic codes |
|---|---|---|
| Fabricated evidence path (predicate/path mismatch) | false | `PREDICATE_PATH_INCOMPATIBLE` |
| Unknown / wrong entity ID | false | `ENTITY_PATH_MISMATCH` |
| Fabricated evidence value | false | `EXPECTED_VALUE_MISMATCH` |
| Canonical wording drift (+ “offshore shell companies”) | false | `NARRATIVE_PROPOSITION_MISMATCH`, `UNSUPPORTED_QUALITATIVE_ASSERTION` ×2 |
| False `NO_TYPOLOGY_MATCH` | false | `FALSE_NO_TYPOLOGY_MATCH` |
| Unsupported typology ID | false | `PROPOSITION_MISMATCH`, `MISSING_TYPOLOGY_RULE_SUPPORT` |

Malformed provider responses (simulated HTTP transport, not live):

| Body | Result |
|---|---|
| `not-json{` | `ProviderConfigError: ollama returned invalid JSON` |
| `{}` | `ProviderConfigError: ollama JSON failed _Probe schema validation` (both required fields missing) |

## 7. Retry and reflection evidence

### Deterministic bounded no-op (executed)

A deterministic provider was wrapped to inject a **permanent** drift into the `tr_ps_tx_amount` rendered statement. This is a real end-to-end graph run with persistence:

- `retry_count = 1` (never > 1)
- 8 traces with iterations `[1, 1, 1, 1, 2, 2, 2, 2]`: triage + explainability were re-run together (fan-in join), then compliance and narrator
- verifier route: claim-id prefix `tr_` → `triage_agent`
- `reflection_trace` holds V1 and V2
- V1 and V2 executive summaries are **identical**
- final status `COMPLETED_WITH_WARNINGS`, `grounding_verified=false`

This proves the retry is bounded and that a deterministic retry cannot fix a payload that is produced by a pure function — it is a **bounded no-op**, not a correction.

### Mocked/test-level retry routing (re-run this session, 3 tests pass)

- `test_supervisor_bounded_single_retry_loop`: narrator prose fault → 5 traces, iterations `[1, 1, 1, 1, 2]`, narrator called twice.
- `test_reflection_routing_targets_the_responsible_stage`: 8 traces, iterations `[1, 1, 1, 1, 2, 2, 2, 2]`, one responsible stage per fault.
- `test_deterministic_retry_is_a_bounded_noop`.

### Genuine live LLM correction

**Not exercised.** No live narrator pass completed, so a V1 → V2 live correction could not be observed. The only live retry evidence would have to come from a narrator that first produces a report; that did not happen on this host. This is an open item, not a pass.

## 8. Limitations and failures

1. **Narrator timeout (blocking).** The largest prompt cannot finish within 600 s on CPU-only inference. With the configured `LLM_TIMEOUT_SECONDS=60`, even explainability fails.
2. **Context pressure.** `qwen2.5:3b` reports `context_length=4096`; the triage prompt already consumed 4,084 tokens. The narrator prompt (full candidate report + schema) is larger. The adapter does not set `num_ctx`, so prompts are at or beyond the default context and can be truncated.
3. **No live end-to-end run.** Three agents were exercised sequentially, not through the LangGraph parallel fan-out. The parallel path did not complete at 60 s, 300 s or 600 s.
4. **No live retry/reflection.** Reflection V1 → V2 was observed only with a deterministic provider and with mocked transports.
5. **OpenAI not tested live.** No credentials are configured; config-only guard was validated.
6. **Unverified drafts remain in the payload.** When verification fails, the run ends as `COMPLETED_WITH_WARNINGS`, `grounding_verified=false`, but `final_report` still holds the rejected draft. Downstream consumers must honor `grounding_verified`; the SAR exporter labels this state as `WARNINGS`. Do not treat the presence of `final_report` as acceptance.
7. **Provider failure mid-graph aborts.** A forced 1 ms timeout raised `ProviderConfigError`; no SQLite file was created (persistence happens after the graph). The API maps this to HTTP 503 (`api/main.py`, `ProviderConfigError` handler). No unverified report is returned in this path.
8. **Throughput, not correctness, is the failure.** Every live claim that was produced passed the verifier. The blocker is prompt size and CPU generation time, not a verifier bypass.

## 9. Final verdict

**`NOT READY`** for live LLM operation with the current configuration on this host:

- `qwen2.5:3b` on CPU needs 356–568 s per agent call.
- The narrator cannot complete within 600 s.
- The configured 60 s timeout guarantees failure.

**`READY`** for `deterministic` mode: four-agent graph, verifier, bounded retry, and persistence all pass. The guardrails work; the live model runtime does not meet the operational budget.

To move to `READY WITH LIMITATIONS`, the probe would need to show a complete live four-agent run plus one live V1 → V2 retry. Reasonable next steps (not done here): a GPU host or a smaller prompt budget, an explicit `num_ctx`/token-budget setting, a longer default timeout with per-agent budgets, and sequential fan-out for single-runner providers.

---

## Integrity verification

SHA-256 of every file under `data/raw/`, `data/processed/`, `data/artifacts/models/`, `data/db/` was taken before and after the probes.

| Check | Result |
|---|---|
| Files hashed | 120 (7 raw, 26 processed, 83 model artifacts, 3 DB files) |
| `diff before after` | exit 0, 0 lines |
| MD5 of both listings | `ce1bd03647e4b38524032faebe4ecac8` |
| Verdict | **identical — no protected asset changed** |

Probe databases and temp investigation files were created only under the system temp directory.
