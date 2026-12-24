# G11 — Gemini Narrative Plan

- **Date:** 2026-12-24
- **Status:** proposal. No code, configuration, or data has been changed. Each phase needs its own approval.
- **Goal:** Gemini writes the explanation a reader sees. The deterministic layer keeps every fact, score, typology, and action.

Paths under `agents/`, `storage/`, and `reporting/` are relative to `backend/src/`.

## 1. Why Gemini adds nothing today

On 2026-12-24 the same PaySim record was investigated twice. In `inv_paysim_c32cf1aef09a` all four agents used Gemini. In `inv_paysim_13e6189c29bf` three of the four fell back to deterministic output. The two final reports, and the output of every agent, are identical. The Gemini run used 4 requests, 42,633 tokens, and 37 seconds.

Two separate causes, and both must change:

1. **The prompt contains the answer.** Each agent sends its finished deterministic payload as `grounded_candidate` and asks for the same JSON back (`agents/nodes/*_agent.py`).
2. **The verifier accepts only the canonical text.** `verify_investigation_report` compares each bound sentence with `rendered_statement` word for word (`agents/verifier.py`). Any rewording fails with `UNGROUNDED_NARRATIVE_ASSERTION`. Changing only the prompt would therefore produce failed reports.

There is also a gap. Gemini currently returns `benign_alternatives` and `explanation_notes`, and the verifier checks them only against a list of forbidden phrases. The design below closes this gap, because Gemini no longer returns those fields.

## 2. Design

```
Deterministic layer  ->  verified claims, typologies, action, canonical report   (authoritative)
                              |
                              v  facts only, no finished sentences
Gemini layer         ->  NarrativeDraft: sentences with {{claim_id}} placeholders
                              |
                              v
Validation layer     ->  accept: code fills in the values   |   reject: use the canonical text
```

### 2.1 Deterministic layer

- The canonical `InvestigationReport` and its verifier stay exactly as they are. They remain the authoritative record.
- Triage, Explainability, and Compliance use their deterministic payloads and stop calling the LLM. Today those calls only copy the payload.
- `grounding_verified` describes the canonical report only. The narrative can never change it, and can never trigger the LangGraph retry loop.

### 2.2 Gemini layer

One call, made by the Supervisor after the canonical report has passed verification.

**Input:** for each verified claim, its ID, a plain description, and its value. Also the predefined benign alternatives, as context. No canonical sentences, no full record ID, no account IDs.

**Output (`NarrativeDraft`):** a list of sentences. Each has a section (`executive_summary`, `typology_mapping`, or `recommended_next_steps`), a text, and `supporting_claim_ids`.

Gemini never writes a value. It writes a placeholder, and code inserts the verified value:

> Draft: `The model places this transfer in the {{ex_risk_tier}} tier, with a score of {{ex_risk_score}}.`
> Shown: `The model places this transfer in the CRITICAL tier, with a score of 100.0 out of 100.`

The schema has no field for a risk score, action, typology, evidence, or verification result, so Gemini cannot change them.

### 2.3 Validation layer

A draft is accepted only if every sentence passes every rule. One failure rejects the whole draft.

| Code | Rule |
|---|---|
| N1 | Schema is valid, with limits on sentence count and length |
| N2 | Every sentence cites at least one claim, and every cited claim is verified |
| N3 | Placeholders are well formed and refer only to claims cited by that sentence |
| N4 | No digits, number words, percentages, or identifiers outside placeholders |
| N5 | Tiers, actions, typologies, transaction types, and feature names appear only through placeholders |
| N6 | Every other word is in an approved vocabulary. Unknown words are rejected |
| N7 | Topic words match the cited claims. For example, "amount" needs a `TRANSFER_HAS_AMOUNT` claim |
| N8 | "Increases" or "decreases" risk must match the sign of the SHAP value |
| N9 | No negation, cause, intent, guilt, or certainty. The existing forbidden patterns also apply |
| N10 | Risk score, tier, typology, and action are all covered |

Accepted sentences are stored as `SentenceClaimBinding` objects, the existing class, with the placeholders filled in. Mandatory disclaimers are always added by code.

**Known limit.** These rules guarantee that values are correct, that every sentence cites verified claims, and that no unapproved word appears. They cannot prove that the *relationship* a sentence states between correct facts is right. For this reason the canonical statements stay visible beside the narrative, and the analyst decides. N6 is deliberately strict: it will reject some harmless drafts in exchange for blocking invented content.

### 2.4 Fallback

| Situation | Result |
|---|---|
| Draft rejected | One correction attempt, sending only the rule codes and sentence numbers |
| Second draft rejected | Canonical text |
| 503 | Existing single retry, then canonical text |
| 429, 401, 403, timeout, other errors | Canonical text, as today |

Normal use is 1 Gemini request per investigation, instead of 4. The worst case is 4 (two drafts, each with one 503 retry).

### 2.5 Tracing

A new nullable column, `narrative_json`, on `investigations`:

| Field | Content |
|---|---|
| `source` | `gemini` or `deterministic` |
| `sentences` | Final text and claim IDs |
| `model`, `prompt_version` | What produced it |
| `attempts`, `rejection_codes` | What was refused, and why |
| `prompt_tokens`, `completion_tokens`, `latency_ms` | Cost |
| `fallback_reason` | Set when `source` is `deterministic` |

Rejected drafts are kept in the Supervisor trace for audit and are never displayed. The traces of the other three agents will say `deterministic`, which is accurate.

A separate column is preferred over a new field inside `final_report`. `InvestigationReport` forbids unknown fields, so a new field there would break SAR export in any older server that reads the same database.

## 3. Phases

| Phase | Content | Live calls | Database |
|---|---|---|---|
| **A** | New module: draft schema, placeholder renderer, validator, tests. Not connected to anything | None | None |
| **B** | Connect to the Supervisor behind `LLM_NARRATIVE_ENABLED` (default `false`). Column, API field, traces | None | One nullable column, added at the next server start |
| **C** | Show the narrative in the case page, labelled with its source, beside the canonical claims | None | None |
| **D** | Limited live test on 3 PaySim records, one investigation each | At most 12 requests | 3 new investigations |
| **E** | Fix `execution_mode` (section 5) | None | Old rows unchanged |
| **F** | Update `docs/` and `README.md` to describe what the LLM really does | None | None |

With the setting off, behaviour is the same as today. That is also the rollback for phases B to D.

## 4. Tests and acceptance

**Phase A, offline:**
- One accepted draft for PaySim and one for Elliptic.
- For each rule N1 to N10, at least one draft that breaks only that rule.
- Attacks: a wrong number written as a word, a claim cited under the wrong topic, a reversed SHAP direction, an invented KYC or offshore statement, a different action, text injected through a feature name.
- The three hallucinated sentences already used in `test_agents_deterministic.py` must be rejected.

**Phase B, offline:**
- For identical input, `final_report`, `recommended_action`, and `grounding_verified` are the same with Gemini accepted, rejected, and unavailable.
- Request counts match section 2.4.
- All existing tests pass with the setting off (463 today).

**Phase D, live. Success means:**
- No value or claim differs from the canonical report.
- At least 2 of 3 narratives are accepted. If fewer, review the vocabulary and prompt offline before any new live test.
- The text is not a copy of the canonical sentences.
- You read the three narratives and judge whether they are clearer than the canonical text. No automatic test can replace this step.

## 5. `execution_mode` (separate change)

Two problems in `agents/graph.py`:

- A run is recorded as `llm` even if three of four agents fell back.
- A run where deterministic mode was *chosen* is recorded as `deterministic_fallback`, as if something had failed.

Proposed values: `llm`, `mixed`, `deterministic`, `deterministic_fallback`. This touches the enum, the repository check, the API, the SAR export, and the UI. Existing rows are not rewritten.

## 6. Risks

| Risk | Handling |
|---|---|
| Strict vocabulary causes frequent fallback | Measured in Phase D through `rejection_codes` |
| A sentence links correct facts wrongly | Rules N7 to N9, canonical claims shown beside it, analyst review |
| Elliptic features are anonymised, so Gemini may invent a meaning | The description says "anonymised feature". N6 rejects other wording |
| Documentation describes four LLM agents | Corrected in Phase F |
| Older servers share the database | See section 7 |

## 7. Existing problem found while planning

The server on port 8000 returns HTTP 500 on `/api/v1/cases/...` for the two records tested, both of which have a saved investigation. Its older code rejects database columns it does not know. The code at Git `HEAD` fails the same way on the database copy taken before the 2026-12-24 migration, so the migration did not introduce the problem. The new server on port 8001 returns 200 for both records. The solution is to replace the old server with the current code, not to change the database.

## 8. Decisions needed

1. **Number of Gemini calls.** Recommended: one, in the Supervisor. The alternative is two, with Explainability writing its own SHAP explanation. That shows more LLM agents but doubles the requests.
2. **SAR export.** Recommended: keep only the canonical text in the SAR file for now, and show the Gemini narrative only in the case page. Reconsider after Phase D.
