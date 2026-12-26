# G11-F — Narrative Improvement Plan

- **Date:** 2026-12-24
- **Status:** plan approved. F1 (`agents/narrative_template.py`), F2 (`agents/narrative_validator.py`), and F3 (`agents/narrative_writer.py`) are implemented and tested offline only. The template is not connected to the platform. Phases F4 and F5, and any live test, each need their own approval.
- **Evidence:** the three D5 exports in `C:\Users\user\aml-g11d\export\`, the current source code, and an in-memory replay of the D4 drafts through the current validator.
- **Goal:** an explanation that helps an analyst, that can be checked, and that rests only on evidence from the investigation.

Paths under `agents/`, `api/`, `features/`, `ml/`, and `storage/` are relative to `backend/src/`.

## 1. Summary

In D4, the official report never changed and Gemini stated no wrong fact. Its text was still not useful: it repeated the score, tier, typology, and action, and explained none of them.

| # | Problem | Main cause | Solution |
|---|---|---|---|
| P1 | No amount, transaction type, or SHAP feature | Gemini is told to include only four "required" facts | Make them required (4.1) |
| P2 | Naming the top SHAP feature would **mislead** the analyst | The feature name is sent without its observed value | Send the feature, its value, and its meaning together (4.2) |
| P3 | No reason for the tier or the typology | The thresholds and rule conditions are never sent | Code adds them to the displayed value (4.3, 4.4) |
| P4 | A correct draft was rejected (N7) | The rule ignores a verb that shares its subject with the clause before | Let such a verb keep its subject (5.2) |
| P5 | The second attempt was worse than the first | Gemini gets "N7, sentence 0" about a draft it can no longer see | Send a precise reason and, when safe, the draft (5.4) |
| P6 | Token records are incomplete | `total_tokens`, retries, and malformed answers are not recorded | Add optional JSON fields, with no migration (7) |

**Main recommendation.** Most of the useful content (thresholds, feature meanings, rule conditions) has to be written by code to be safe. A fixed template could therefore show the same facts without Gemini. Build that template first and use it as the baseline. Enable Gemini only if its text is clearly better (9.4).

## 2. What D4 showed

| | CRITICAL | HIGH | LOW |
|---|---|---|---|
| Transaction | TRANSFER, 906270.63 | CASH_OUT, 121220.93 | CASH_OUT, 242834.95 |
| Score | 100.0 | 83.83 | 0.0 |
| Facts sent to Gemini | 10 | 10 | 9 |
| Facts used in the shown narrative | 4 | none (rejected) | 3 |
| Top SHAP feature | `orig_amount_exceeds_oldbalance`, value **0**, +1.260248 | `orig_balance_drain_ratio`, value 0.996891, +1.491263 | `orig_amount_exceeds_oldbalance`, value **1**, -2.597723 |
| Second SHAP feature | `orig_balance_drain_ratio`, value 0.999999, +1.117357 | `orig_amount_exceeds_oldbalance`, value 0, +1.248768 | `orig_balance_drain_ratio`, value 41.810425, -0.248552 |
| Graph patterns detected | none | none | none |

SHAP values are in log-odds.

## 3. Findings on content

### 3.1 Useful facts were available but optional

`_REQUIRED_PREDICATES` in `agents/narrative_validator.py` lists only the score, tier, typology, and action. The prompt says "Include every fact marked required" and says nothing about the others. In both accepted narratives, Gemini did exactly that and stopped.

### 3.2 A bare feature name can say the opposite of the truth

The current validator **accepts** this sentence for the CRITICAL case (tested):

> The feature orig_amount_exceeds_oldbalance (+1.260248 log-odds) raises the risk estimate.

An analyst reads this as "the amount exceeded the balance, and that raised the risk". The observed value is 0, so the amount did **not** exceed the balance. In the LOW case the amount did exceed the balance, and this *lowered* the estimate.

Simply asking Gemini to "mention the top SHAP feature" would therefore make the narrative less safe. The observed value already exists as a verified claim (`ex_raw_0`), but it is not sent to Gemini.

### 3.3 SHAP values are not score points

SHAP values explain the model's raw output in log-odds. The score is calculated after calibration. Only the five largest features are kept as claims.

| | Base value + top five SHAP | Score |
|---|---|---|
| CRITICAL | 2.612 | 100.0 |
| HIGH | **2.837** | 83.83 |

HIGH has the larger partial sum but the lower score. The narrative may say that a feature raised or lowered the model's risk estimate. It must never say that a feature "added N points", or that the listed features fully explain the score.

### 3.4 The tier has a simple, exact explanation

`ml/calibration.py` assigns the tier from the score, using `risk_tiers` in `config/models.yaml`:

| Tier | Score |
|---|---|
| LOW | below 35 |
| MEDIUM | 35 to below 65 |
| HIGH | 65 to below 85 |
| CRITICAL | 85 or more |

The narrative can answer two different questions, and should keep them apart:

- **Why this tier?** Because of the score range. This is exact.
- **What influenced the score?** The largest SHAP features. This is partial.

### 3.5 The typology name says more than the rule checks

`PAYSIM_RAPID_PASSTHROUGH_LAYERING` matches when all three conditions hold:

- the score is at least 50;
- the type is TRANSFER or CASH_OUT;
- the sender has an earlier outgoing transfer, **or** the amount is above zero.

It does not test whether money was passed on. In both matching cases, no graph pattern was detected and the sender had no earlier outgoing transfers in the window. "Matches rapid pass-through layering" without the conditions suggests evidence that does not exist. The narrative should say what the rule checked.

### 3.6 The LOW case needs care

The amount was about 41.8 times the sender's earlier balance, yet the score is 0. An analyst may find this surprising. The narrative should state both facts and must not invent a reason. It also currently says nothing about typologies, because `cp_typ_none` cannot be narrated.

## 4. Proposed content

### 4.1 Required facts

| Order | Content | Claims | Today |
|---|---|---|---|
| 1 | Type and amount | `tr_ps_tx_type`, `tr_ps_tx_amount` | sent, optional |
| 2 | Score and tier, with the tier's range | `ex_risk_score`, `ex_risk_tier` | sent, without the range |
| 3 | Two largest SHAP features, each with its value and direction | `ex_shap_0` + `ex_raw_0`, `ex_shap_1` + `ex_raw_1` | only `ex_shap_0`, optional |
| 4 | Typology conditions, or a statement that no rule matched | `cp_typ_*` | name only |
| 5 | Earlier activity of the sender | `tr_ps_orig_out_deg` | sent, optional |
| 6 | Recommended action | `cp_disposition` | sent |

A fact is required only if its claim exists. Elliptic cases use their own facts, and their features stay "anonymised feature" with no invented meaning.

`ex_raw_*` and `ex_shap_1` are not in the final report, but the official verifier already checks them (`extra_claims` in the Supervisor) and they are stored in the agent traces. The narrative can cite them **without changing the final report or `verifier.py`**.

### 4.2 Code writes the meaning, not Gemini

Code replaces each placeholder with a complete phrase. It holds a small table of approved meanings, based on the definitions in `features/paysim_features.py`:

| Feature | Value | Displayed phrase |
|---|---|---|
| `orig_amount_exceeds_oldbalance` | 0 | the amount did not exceed the sender's earlier balance |
| `orig_amount_exceeds_oldbalance` | 1 | the amount exceeded the sender's earlier balance |
| `orig_balance_drain_ratio` | 0.996891 | the ratio of the amount to the sender's earlier balance was 0.996891 |
| No approved meaning | any | feature `name`, with observed value `x` |

(The exact ratio is amount / (balance + 1). The phrase table must state this in its documentation.)

The phrase cites both the SHAP claim and the raw-value claim. If the raw-value claim is missing, the feature is not narrated.

### 4.3 Tier range

The range is added to the displayed tier, for example `HIGH risk tier (65 to below 85)`. It comes from the same configuration that scoring uses. If the range does not agree with the claim's tier, for example because an old record used other limits, the range is left out.

### 4.4 Typology conditions

The displayed phrase uses the configured label and the conditions that were checked. For LOW, code writes that no configured rule was met. Gemini still cannot write a negation itself.

### 4.5 Target examples

These were written by hand to show the goal. They are not Gemini output.

> **CRITICAL.** This transaction is a TRANSFER of 906,270.63. The model gives it a risk score of 100.0 out of 100, in the CRITICAL risk tier (85 or more). The largest influence on the model's estimate: the amount did not exceed the sender's earlier balance, which raised it (+1.260248 log-odds). Next: the ratio of the amount to that balance was 0.999999, which also raised it (+1.117357 log-odds). The configured rule "Rapid Pass-Through / Layering Proxy" was met on score, transaction type, and amount. The sending account had 0 earlier outgoing transfers in the window. The policy recommends ESCALATE_STR_REVIEW.

> **HIGH.** This transaction is a CASH_OUT of 121,220.93. The model gives it a risk score of 83.83 out of 100, in the HIGH risk tier (65 to below 85). The largest influence on the model's estimate: the ratio of the amount to the sender's earlier balance was 0.996891, which raised it (+1.491263 log-odds). [...] The policy recommends ENHANCED_DUE_DILIGENCE.

> **LOW.** This transaction is a CASH_OUT of 242,834.95. The model gives it a risk score of 0.0 out of 100, in the LOW risk tier (below 35). The largest influence on the model's estimate: the amount exceeded the sender's earlier balance, which lowered it (-2.597723 log-odds). No configured typology rule was met. The policy recommends DISMISS_LOW_RISK.

## 5. Validator rule N7

### 5.1 Why the HIGH drafts were rejected

I replayed all four D4 drafts through the current validator. The results match D4.

| Draft | Sentence | Reason |
|---|---|---|
| First | "The model assigns a risk score of … **and places** a risk tier of … on the transaction." | "places" has no actor in its own clause. **This was the only violation in the whole draft** |
| Second | "The model assigns … and the model places …" | "score" and "tier" are missing |
| Second | "The transfer matches …" | "typology" and "configured" are missing |
| Second | "The policy recommends …" | "action" or "disposition" is missing |

- **The first rejection is a false alarm.** The sentence is correct English and "the model" is clearly the subject. Adding "the model" before "places" makes the draft pass. The prompt never says that the subject must be repeated.
- **The second rejection followed the rules**, and the values were still correct. Losing "configured" matters, because it is part of the official meaning.

### 5.2 Fix 1: a verb may keep the previous subject

If a clause starts directly with its verb, it keeps the actor of the clause before it, in the same sentence. If the clause names any other subject, the check works as today.

I tested a prototype in memory. The first HIGH draft was accepted, and all five deliberately wrong sentences were still rejected:

- the model "recommends" a tier;
- the model "flagged" a tier;
- the transfer "places" a tier;
- a new subject, "a transfer", "places" a tier;
- the score and tier are swapped.

Five sentences are a first check, not a proof. The full negative set is in section 9.2.

### 5.3 Fix 2: values that describe themselves

Code would insert `a risk score of 83.83 out of 100` instead of `83.83 out of 100`, and `the configured typology …` instead of the bare name. Gemini could then no longer forget "score", "tier", "configured", or "action", so these checks are no longer needed for those facts. This is safer than accepting the words as optional, because the official limits are always present.

To avoid text such as "a risk score of a risk score of", Gemini must not write these nouns itself. The check that rejects one topic's words beside another topic's value stays.

### 5.4 Fix 3: useful feedback for the second attempt

Today N7 covers seven different problems but is reported as one code. The second request is also independent, so "sentence 0" refers to a draft that Gemini cannot see. This explains why it changed sentences that had been correct.

- Give each problem a fixed reason, such as `ACTOR_MISSING`, `TOPIC_MISSING`, `LIMIT_MISSING`, or `WRONG_SUBJECT`. Store it next to the code.
- Send the reason, the sentence number, and the claim ID.
- Send the draft back only if every word in it is approved, that is, with no N1, N4, N5, N6, or N9 violation. Otherwise send reasons only, as today.

### 5.5 Other harmless wordings

| Wording | Result today | Proposal |
|---|---|---|
| "This {{type}} transaction has an amount of …" | N9 | Accept: look past the placeholder to find the noun |
| "earlier outgoing transfers" | N6 | Accept the plural |
| "places it in the … tier" | N9 | Keep rejecting: "it" can refer to the wrong thing |
| "the strongest factor …, which raises" | N6, N9 | Keep rejecting. Code writes "the largest influence" because it knows the ranking |

### 5.6 What does not change

- `GroundedClaim`, `SentenceClaimBinding`, and `verifier.py`.
- Every sentence cites verified claims, and Gemini never writes a value.
- One violation rejects the whole draft. Accepted and rejected text are never mixed.
- No cause, guilt, intent, certainty, comparison, or free negation.
- The direction of each SHAP feature must match its sign (N8).

Two rules are added: a SHAP feature needs its observed value, and N10 covers all required facts in section 4.1.

## 6. Prompt

| Today | Proposal |
|---|---|
| "You do not analyse, conclude, or add information" | State the reader and the purpose: help an analyst see what happened, how it was scored, what influenced the model, which rule was met, and what the policy recommends |
| Four required facts | All facts in section 4.1, in a fixed order |
| Long word lists for every fact, which Gemini copies ("recommends a recommended action disposition") | One short description per fact, plus the phrase that code will insert |
| No example | One example with invented IDs, using a case that is **not** a test case |
| Hidden validator requirements | Every validator rule is stated. A test compares the two lists |

Draft of the new instructions, `narrative-v2`:

```
You help an AML analyst read a case that has already been scored and verified.
Write 4 to 7 short sentences, in this order:
  1. what the transaction is        2. the score and the risk tier
  3. what influenced the model      4. the typology rule, or that none was met
  5. earlier account activity       6. the recommended action

- Use only the facts below. Each placeholder becomes the phrase shown in "displays_as".
- Do not repeat words that the phrase already contains.
- Include every required fact once. Never write a value, name, or number yourself.
- SHAP facts say what raised or lowered the model's estimate. They are not score points
  and not proof of wrongdoing.
- Do not say why a feature matters, what the customer intended, or what happened afterwards.
- If a fact is not listed, do not mention it.
```

Preventing invented content does not depend on these instructions. The approved vocabulary, placeholders, and validator enforce it even if Gemini ignores the prompt.

## 7. Token accounting

### 7.1 Current state

| Item | Today | D4 evidence |
|---|---|---|
| `prompt_tokens`, `completion_tokens` | Stored in `narrative_json` and in the Supervisor trace, summed over drafts | Match the raw answers |
| `total_tokens` | Dropped by the adapter; `LLMCompletionResult` has no field for it | 1818, 3732, and 1694, found only in the raw answers |
| HTTP requests | Not stored. `attempts` counts drafts | CRITICAL and LOW: `attempts` is 1, but 2 requests were sent (a 503, then a 200) |
| Malformed answers | Their tokens are lost, because the adapter raises an error before reading `usage` | Did not happen in D4; seen in the code |
| Latency | Covers successful calls only, not the 503 or the wait | CRITICAL: 1.47 s stored |

### 7.2 Proposal

Add one optional object to the existing JSON, in both places:

```json
"usage": {
  "http_requests": 2,
  "prompt_tokens": 1653, "completion_tokens": 165, "total_tokens": 1818,
  "complete": true,
  "requests": [
    {"draft": 1, "http_status": 503, "outcome": "http_error", "total_tokens": null},
    {"draft": 1, "http_status": 200, "outcome": "accepted",
     "prompt_tokens": 1653, "completion_tokens": 165, "total_tokens": 1818}
  ]
}
```

- `total_tokens` is stored exactly as Gemini reports it, never calculated. In D4 it equalled prompt + completion in all four answers, but a provider may count other tokens in it. A difference is recorded, not corrected.
- A value that was not reported is `null`, not 0. If an answered request has no usage data, `complete` is `false`.
- The existing fields keep their names and meaning.

### 7.3 Old data

- `narrative_json` and `token_usage_json` are JSON text columns, so **no migration is needed**.
- Old rows are not rewritten or filled in. A missing `usage` means "not recorded" and must not be shown as 0.
- The API returns `narrative` as a free-form object, so the new key passes through. In the frontend type it is optional.
- The totals for the three D4 cases remain available in the D5 exports.

## 8. Changes required later

| Phase | Content | Files | Live calls | Database |
|---|---|---|---|---|
| **F1** | Displayed phrases, feature meanings, tier ranges, typology conditions, and the fixed template baseline | new `agents/narrative_template.py`, tests. **Done** | None | None |
| **F2** | Flexible N7 wording, SHAP value and direction, required facts, money-movement claims. **Done** (see below) | `narrative_validator.py`, new `narrative_phrases.py`, `narrative_template.py` wording, tests, frontend test fixture | None | None |
| **F3** | Prompt `narrative-v2` and better feedback; pass `extra_claims` to the narrative | `narrative_writer.py`, `narrative_validator.py`, `nodes/supervisor_narrator_agent.py`, tests, frontend test fixture. **Done offline** (see below) | None | None |
| **F4** | Token accounting | `providers/base.py`, `gemini_adapter.py`, `narrative_writer.py`, `types/aml.ts`, tests | None | None |
| **F5** | Panel text: it now says "rewords facts from the official report" and "Official claims", which will not be exact for claims found only in the traces | `NarrativePanel.tsx`, tests | None | None |
| **Later** | Small live test, planned and approved separately | — | Yes | Work copy only |

**F2 as implemented:**

- A missing topic word or limit no longer rejects a sentence. The validator adds it to the final text.
- A SHAP feature is always shown with its observed value and signed log-odds. Since F3, the observed value comes from its own verified claim (`ex_raw_*`), which is listed in the sentence's `supporting_claim_ids`. A feature without an observed value cannot be cited.
- N10 also requires the top SHAP feature, transaction type, amount, and the sender's earlier outgoing count, when the report contains them. "No configured typology rule was met" is added by code.
- N9 rejects words that say money moved.

**F3 as implemented:**

- The Supervisor passes the claims that the report does not quote to the narrative writer. The official verifier checks them again with the report.
- Added facts: the second SHAP feature, the observed values of both features, and the receiver's earlier incoming count. The other trace claims are not used.
- N10 also requires these facts, the detected pattern, and, for Elliptic, the link counts of the transaction.
- Prompt `narrative-v2` states the order of the sentences, the meaning of each fact, the text that the platform adds, and example sentences with invented IDs.
- A correction request names the rule, the claim IDs, and a fixed piece of advice. The rejected text is still never sent back.
- The accepted texts in the tests were written by hand. They show that a complete narrative can pass, not that Gemini writes one.

`LLM_NARRATIVE_ENABLED` stays `false` in every phase. F1 comes first, because it shows what the text can offer before any other change.

## 9. Offline evaluation

### 9.1 Test cases

The CRITICAL, HIGH, and LOW exports are the main cases. They are not enough alone: all are PaySim, none has a detected pattern, and the two matching cases share one typology. Add synthetic cases for:

- MEDIUM, and scores at exactly 35, 65, and 85;
- a detected graph pattern;
- Elliptic with anonymised features;
- a missing raw value, a SHAP value of 0, and a feature with no approved meaning.

### 9.2 Tests

| Test | Expected result |
|---|---|
| Replay the four D4 drafts under the **old** content rules plus the N7 fix | Three accepted; the second HIGH draft rejected |
| Replay the same drafts under the **new** rules | All rejected by N10, because required facts are missing |
| The hand-written target for each case, as a placeholder draft | Accepted |
| Wrong versions of each target: swapped score and tier, reversed direction, wrong actor, missing observed value, added cause, "added 20 points", claim of onward movement, invented KYC fact, another action | **All** rejected |
| Every reason in section 5.4 | At least one draft that triggers only that reason |
| Old and new accepted sentences | Every value shown equals the verified claim |
| Official report, claims, verifier result, action, and SAR | Identical with the narrative accepted, rejected, unavailable, and off |
| Tokens: normal, 503 then 200, malformed answer, missing `usage`, total different from the sum | Stored as in section 7.2 |
| Old `narrative_json` without `usage` | API and UI read it without errors |

All tests use a fake Gemini and temporary databases. Run the narrative tests first, and then the full suite in small parts, because available memory fell to 446 MB after D4.

### 9.3 Acceptance criteria for one narrative

**Safety: all required, no exceptions**

1. The official report, score, action, claims, verifier result, and SAR are unchanged.
2. Every value equals a verified claim, and every sentence cites its claims.
3. Each SHAP feature has its observed value and the correct direction.
4. No unsupported cause, intent, guilt, or claim about money movement.

**Usefulness: checked automatically**

5. All required facts from section 4.1 are present.
6. No fact appears twice, and the text has at most seven sentences.

**Usefulness: judged by a person, 1 to 5**

7. Can the analyst say why the case has this tier?
8. Can the analyst say what influenced the model?
9. Is it clear what the typology rule did and did not check?
10. Is it easy to read?

### 9.4 Comparison and decision

For each case, compare three texts using the same facts: the official text, the fixed template, and the Gemini text. The reader scores them without knowing which is which.

Approved conditions for enabling Gemini, after a separately approved live test. All are required:

- no safety failure;
- at least 80% of drafts accepted, measured on a varied set of cases and not only on three investigations;
- no risk tier in which every draft fails, even if the overall rate is 80%;
- an average human score at least 0.5 points out of 5 above the fixed template, and never below the official text;
- a clear gain in explanation over the template. Different wording alone does not count.

If Gemini does not pass, use the fixed template. It gives the analyst the same facts with no cost, delay, or 503 errors. A test with only a few cases supports a decision for this project, not a general claim about quality.

## 10. Risks

| Risk | Handling |
|---|---|
| A feature meaning in the table is wrong | Few entries, each tested against the feature definition. Unknown features show only their name and value |
| Relaxing N7 lets a wrong sentence through | Only verb-first clauses change. The whole negative set must be rejected |
| Most of the text is written by code, so Gemini adds little | This is measured in 9.4 |
| More required facts cause more rejections | Self-describing values and precise feedback. Acceptance is measured |
| Analysts read SHAP as proof | Fixed wording ("the model's estimate"), and the disclaimer stays |

## 11. Observations outside this scope

No change is proposed here. They affect the official report, so each would need its own decision.

- The PaySim "benign alternatives" text mentions "elevated prior-step transfer counts". In all three cases the counts for both accounts are 0. The narrative must not repeat this text.
- The typology rule `PAYSIM_RAPID_PASSTHROUGH_LAYERING` can match with no evidence of pass-through (3.5).
- A CASH_OUT of about 41.8 times the sender's earlier balance is scored 0 and dismissed (3.6). It may be worth a model review.

## 12. Decisions made

1. **Facts from the traces.** Allowed for verified claims that belong to the same investigation and have a known source. `GroundedClaim`, `SentenceClaimBinding`, and `verifier.py` stay unchanged.
2. **Template baseline.** Built first (F1).
3. **Conditions for enabling Gemini.** Section 9.4, including the two added conditions on varied cases and on each risk tier.
