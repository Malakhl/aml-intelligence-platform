"""Agent 4 (`supervisor_narrator_agent`): Closed-world narrative compilation & grounding gate."""

from __future__ import annotations

import time
from typing import Any

from pydantic import ValidationError

from agents.evidence_review import (
    ReferenceCase,
    build_reference_case,
    review_findings,
    review_report,
    with_review,
)
from agents.narrative_writer import write_narrative
from agents.nodes._common import build_trace_record, run_structured_step
from agents.providers.base import BaseLLMProvider
from agents.providers.deterministic import DeterministicLLMProvider
from agents.state import (
    GroundedClaim,
    InvestigationReport,
    InvestigationState,
    RecommendedStepItem,
    SentenceClaimBinding,
    TypologyMappingItem,
    VerificationDiagnostic,
    VerificationResult,
)
from agents.verifier import verify_investigation_report
from domain.enums import DatasetId

AGENT_RETRY_ORDER: tuple[str, ...] = (
    "triage_agent",
    "explainability_agent",
    "compliance_agent",
    "supervisor_narrator_agent",
)

_CLAIM_PREFIX_OWNERS: tuple[tuple[str, str], ...] = (
    ("tr_", "triage_agent"),
    ("ex_", "explainability_agent"),
    ("cp_", "compliance_agent"),
)

_NARRATOR_OWNED_CODES: frozenset[str] = frozenset(
    {
        "UNGROUNDED_NARRATIVE_ASSERTION",
        "NARRATIVE_PROPOSITION_MISMATCH",
        "UNSUPPORTED_QUALITATIVE_ASSERTION",
        "GROUND_TRUTH_LEAKAGE",
        "MISSING_DISCLAIMER",
        "SCHEMA_VALIDATION_ERROR",
        "MISSING_REQUIRED_EVIDENCE",
        "UNSUPPORTED_FREE_TEXT",
    }
)


def classify_verification_failure(verification: VerificationResult) -> tuple[str, str, dict[str, int]]:
    """Attribute verifier diagnostics to the responsible agent and build targeted feedback.

    Claims are owned by the stage that produced them (`tr_` triage, `ex_` explainability, `cp_`
    compliance). Diagnostics without a claim id are attributed to the narrator when they concern
    compiled prose/disclaimers and to compliance otherwise. Ties resolve to the earliest stage so an
    upstream defect is fixed at its source.
    """
    counts = {agent: 0 for agent in AGENT_RETRY_ORDER}
    messages: dict[str, list[str]] = {agent: [] for agent in AGENT_RETRY_ORDER}

    for diag in verification.diagnostics:
        claim_id = str(diag.claim_id or "")
        owner = next((agent for prefix, agent in _CLAIM_PREFIX_OWNERS if claim_id.startswith(prefix)), None)
        if owner is None:
            owner = "supervisor_narrator_agent" if diag.code in _NARRATOR_OWNED_CODES else "compliance_agent"
        counts[owner] += 1
        messages[owner].append(f"[{diag.code}] {diag.message}")

    responsible = max(AGENT_RETRY_ORDER, key=lambda agent: (counts[agent], -AGENT_RETRY_ORDER.index(agent)))
    if counts[responsible] == 0:
        responsible = "supervisor_narrator_agent"
        feedback = "; ".join(verification.warnings)
    else:
        feedback = "; ".join(messages[responsible])
    return responsible, feedback, counts


def _clone_claim_section(claim_dict: dict[str, Any], section: str) -> GroundedClaim:
    claim = GroundedClaim.model_validate(claim_dict)
    return claim.model_copy(update={"section": section})


def compile_closed_world_report(state: InvestigationState) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Compile the report from the findings of the agents."""
    return compile_report(state)


def compile_report(state: InvestigationState) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Compile InvestigationReport strictly from canonical propositions and record 1-to-1 bindings."""
    assessment = state["assessment"]
    pattern_report = state["pattern_report"]
    triage = state.get("triage_findings") or {}
    explain = state.get("explainability_report") or {}
    compliance = state.get("compliance_assessment") or {}

    triage_claims = [dict(c) for c in (triage.get("claims") or [])]
    explain_claims = [dict(c) for c in (explain.get("claims") or [])]
    compliance_claims = [dict(c) for c in (compliance.get("claims") or [])]

    by_id = {c["claim_id"]: c for c in [*triage_claims, *explain_claims, *compliance_claims] if c.get("claim_id")}

    summary_claims: list[GroundedClaim] = []
    chosen_summary_ids: set[str] = set()

    # Core calibrated score & risk tier propositions
    for core_id in ("ex_risk_score", "ex_cal_prob", "ex_risk_tier", "ex_graph_ratio", "ex_shap_0"):
        if core_id in by_id:
            summary_claims.append(_clone_claim_section(by_id[core_id], "executive_summary"))
            chosen_summary_ids.add(core_id)

    # Include key focal ontology triage evidence & first pattern detection if present
    preferred_triage_ids = (
        ("tr_ps_tx_type", "tr_ps_tx_amount", "tr_ps_orig_out_deg")
        if assessment.dataset_id == DatasetId.PAYSIM
        else ("tr_el_in_deg", "tr_el_out_deg", "tr_el_pagerank")
    )
    for tid in preferred_triage_ids:
        if tid in by_id and tid not in chosen_summary_ids:
            summary_claims.append(_clone_claim_section(by_id[tid], "executive_summary"))
            chosen_summary_ids.add(tid)

    first_pat = next((c for c in triage_claims if str(c.get("claim_id", "")).startswith("tr_pat_0_")), None)
    if first_pat is not None and first_pat["claim_id"] not in chosen_summary_ids:
        summary_claims.append(_clone_claim_section(first_pat, "executive_summary"))
        chosen_summary_ids.add(first_pat["claim_id"])

    typology_claims = [
        _clone_claim_section(c, "typology_mapping")
        for c in compliance_claims
        if c.get("section") == "typology_mapping"
    ]
    next_step_claims = [
        _clone_claim_section(c, "recommended_next_steps")
        for c in compliance_claims
        if c.get("section") == "recommended_next_steps"
    ]

    report_claim_map: dict[str, GroundedClaim] = {
        c.claim_id: c for c in [*summary_claims, *typology_claims, *next_step_claims]
    }

    bindings: list[SentenceClaimBinding] = []
    for idx, c in enumerate(summary_claims):
        bindings.append(
            SentenceClaimBinding(
                section="executive_summary",
                sentence_index=idx,
                text=c.rendered_statement,
                supporting_claim_ids=[c.claim_id],
            )
        )
    executive_summary = " ".join(c.rendered_statement for c in summary_claims)

    raw_typologies = [dict(t) for t in (compliance.get("matched_typologies") or [])]
    typology_items: list[TypologyMappingItem] = []
    for t_idx, raw_t in enumerate(raw_typologies):
        sup_ids = [cid for cid in (raw_t.get("supporting_claim_ids") or []) if cid in report_claim_map]
        if not sup_ids and typology_claims:
            sup_ids = [typology_claims[0].claim_id]
        canonical_rationale = " ".join(report_claim_map[cid].rendered_statement for cid in sup_ids)
        typology_items.append(
            TypologyMappingItem(
                typology_id=str(raw_t["typology_id"]),
                typology_label=str(raw_t["typology_label"]),
                rationale=canonical_rationale,
                supporting_claim_ids=sup_ids,
            )
        )
        bindings.append(
            SentenceClaimBinding(
                section="typology_mapping",
                sentence_index=t_idx,
                text=canonical_rationale,
                supporting_claim_ids=sup_ids,
            )
        )

    rec_action = str(compliance.get("recommended_action") or "MONITOR")
    step_sup_ids = [c.claim_id for c in next_step_claims]
    step_instruction = " ".join(c.rendered_statement for c in next_step_claims)
    recommended_steps = [
        RecommendedStepItem(
            action_code=rec_action,  # type: ignore[arg-type]
            instruction=step_instruction,
            supporting_claim_ids=step_sup_ids,
        )
    ]
    bindings.append(
        SentenceClaimBinding(
            section="recommended_next_steps",
            sentence_index=0,
            text=step_instruction,
            supporting_claim_ids=step_sup_ids,
        )
    )

    explain_notes = str(explain.get("explanation_notes") or "").strip()
    limitations = (
        f"{assessment.label_semantics_disclaimer} {pattern_report.disclaimer}"
        + (f" {explain_notes}" if explain_notes else "")
    ).strip()

    report = InvestigationReport(
        executive_summary=executive_summary,
        summary_claims=summary_claims,
        typology_mapping=typology_items,
        typology_claims=typology_claims,
        recommended_next_steps=recommended_steps,
        next_step_claims=next_step_claims,
        sentence_bindings=bindings,
        limitations_and_uncertainty=limitations,
        benign_alternatives=list(compliance.get("benign_alternatives") or []),
        pattern_summary=dict(pattern_report.pattern_counts),
    )
    used_ids = set(report_claim_map.keys())
    extra_claims = [c for c in [*triage_claims, *explain_claims] if c.get("claim_id") not in used_ids]
    return report.model_dump(mode="json"), extra_claims


def _replacement_report(
    reference: ReferenceCase, state: InvestigationState, warnings: list[str]
) -> tuple[VerificationResult, dict[str, Any]] | None:
    """Verify the report built by code, to be used when the retry did not fix the LLM's report.

    A wrong report must not become the official one, but the reviewer must see that it happened.
    """
    verification = verify_investigation_report(
        reference.report,
        state["assessment"],
        state["pattern_report"],
        state["typology_rules"],
        extra_claims=reference.extra_claims,
    )
    if not verification.passed:
        return None
    note = "[LLM_REPORT_REPLACED] The agent output failed verification after the retry. The report "
    note += "was rebuilt from verified evidence without an LLM."
    return verification.model_copy(update={"warnings": [note, *warnings]}), reference.report


def supervisor_narrator_agent_node(
    state: InvestigationState,
    *,
    provider: BaseLLMProvider,
    narrative_enabled: bool = False,
) -> dict[str, Any]:
    """LangGraph Agent 4 node compiling closed-world report and invoking deterministic verifier.

    With `narrative_enabled`, the canonical report is compiled without the LLM, and the LLM only
    writes a separate narrative after that report has been verified.
    """
    t0 = time.perf_counter()
    assessment = state["assessment"]
    pattern_report = state["pattern_report"]
    typology_rules = state["typology_rules"]
    retry_count = int(state.get("retry_count", 0))
    incoming_feedback = state.get("revision_feedback")
    incoming_feedback_target = state.get("revision_feedback_target")
    is_self_retry = incoming_feedback_target == "supervisor_narrator_agent"
    # The narrator consumes the single retry budget itself when it is the responsible stage.
    consumed_retry_count = retry_count + (1 if is_self_retry else 0)
    trace_iteration = consumed_retry_count + 1
    report_provider = DeterministicLLMProvider() if narrative_enabled else provider
    extra_claims: list[dict[str, Any]] = []
    reference = build_reference_case(assessment, pattern_report, typology_rules)

    try:
        det_report, extra_claims = compile_closed_world_report(state)
        sys_prompt = (
            "You are Agent 4 (supervisor_narrator_agent). Compile a closed-world InvestigationReport JSON "
            "strictly preserving verified claims, canonical sentence statements, sentence_bindings, "
            "and mandatory disclaimers without adding any external facts."
        )
        context_summary = {
            "record_id": assessment.record_id,
            "dataset_id": assessment.dataset_id.value,
            "retry_count": retry_count,
            "revision_feedback": incoming_feedback,
            "revision_feedback_target": incoming_feedback_target,
            "grounded_candidate": det_report,
        }
        model_out, token_usage = run_structured_step(
            report_provider,
            system_prompt=sys_prompt,
            user_prompt_context=context_summary,
            response_model=InvestigationReport,
            deterministic_payload=det_report,
        )
        report_dict = model_out.model_dump(mode="json")
        verification = verify_investigation_report(
            report_dict,
            assessment,
            pattern_report,
            typology_rules,
            extra_claims=extra_claims,
        )
        issues = review_findings(state, reference)  # type: ignore[arg-type]
        # A gap that comes from an earlier agent is reported once, for that agent.
        issues = issues or review_report(report_dict, reference)
        verification = with_review(verification, issues)
    except ValidationError as exc:
        report_dict = {
            "executive_summary": "",
            "summary_claims": [],
            "typology_mapping": [],
            "typology_claims": [],
            "recommended_next_steps": [],
            "next_step_claims": [],
            "sentence_bindings": [],
            "limitations_and_uncertainty": "",
            "benign_alternatives": [],
            "pattern_summary": dict(pattern_report.pattern_counts),
        }
        requested_provider = getattr(
            report_provider, "requested_provider_name", report_provider.provider_name
        )
        # The empty report above is written here, so no LLM is its source.
        token_usage = {
            "provider": "deterministic",
            "requested_provider": requested_provider,
            "actual_provider": "deterministic",
            "deterministic_fallback": requested_provider != "deterministic",
            "mode": "error_fallback",
        }
        verification = VerificationResult(
            passed=False,
            warnings=[f"[SCHEMA_VALIDATION_ERROR] Closed-world report compilation failed validation: {exc}"],
            diagnostics=[
                VerificationDiagnostic(
                    code="SCHEMA_VALIDATION_ERROR",
                    message=f"Closed-world report compilation failed validation: {exc}",
                )
            ],
            verified_claim_ids=[],
        )

    rec_steps = report_dict.get("recommended_next_steps") or []
    typ_items = report_dict.get("typology_mapping") or []
    retry_owner, retry_feedback, retry_owner_counts = classify_verification_failure(verification)
    will_retry = (not verification.passed) and consumed_retry_count < 1
    reflection_entry = {
        "version": f"V{trace_iteration}",
        "iteration": trace_iteration,
        "max_retries": 1,
        "generator": "supervisor_narrator_agent",
        "external_feedback_source": "verifier.py",
        "draft_executive_summary": str(report_dict.get("executive_summary") or ""),
        "draft_report_snapshot": report_dict,
        "verifier_passed": bool(verification.passed),
        "verifier_warnings": list(verification.warnings),
        "diagnostic_codes": [d.code for d in verification.diagnostics],
        "critique_feedback": None if verification.passed else "; ".join(verification.warnings),
        "revision_feedback_received": incoming_feedback,
        "revision_feedback_target": incoming_feedback_target,
        "responsible_agent": retry_owner,
        "responsible_agent_diagnostic_counts": retry_owner_counts,
        "will_retry": bool(will_retry),
        "verified_claim_count": len(verification.verified_claim_ids),
        "recommended_action": str(rec_steps[0].get("action_code")) if rec_steps else "MONITOR",
        "typology_ids": [str(t.get("typology_id")) for t in typ_items if t.get("typology_id")],
        "accepted_final_output": bool(verification.passed),
    }
    replaced = False
    if not verification.passed and not will_retry:
        replacement = _replacement_report(reference, state, list(verification.warnings))
        if replacement is not None:
            verification, report_dict = replacement
            extra_claims, replaced = reference.extra_claims, True
            if (token_usage or {}).get("mode") == "llm":
                token_usage = {
                    **(token_usage or {}),
                    "provider": "deterministic",
                    "actual_provider": "deterministic",
                    "deterministic_fallback": True,
                    "mode": "deterministic_fallback",
                    "fallback_reason": "agent output failed verification after the retry",
                }
    reflection_entry["replaced_by_verified_report"] = replaced

    narrative: dict[str, Any] | None = None
    if narrative_enabled and not will_retry:
        outcome = write_narrative(
            provider,
            report_dict,
            assessment,
            pattern_report,
            typology_rules,
            report_verified=bool(verification.passed),
            extra_claims=extra_claims,
        )
        narrative = outcome.payload
        # Kept apart, so the trace still says who produced the official report.
        token_usage = {**(token_usage or {}), "narrative": outcome.token_usage}

    latency_ms = (time.perf_counter() - t0) * 1000.0
    trace = build_trace_record(
        agent_name="supervisor_narrator_agent",
        iteration=trace_iteration,
        input_digest={
            "record_id": assessment.record_id,
            "retry_count": consumed_retry_count,
            "revision_feedback_target": incoming_feedback_target,
            "revision_feedback": incoming_feedback,
            "summary_claims": len(report_dict.get("summary_claims", [])),
            "typology_claims": len(report_dict.get("typology_claims", [])),
        },
        output_payload={
            "grounding_passed": verification.passed,
            "grounding_warnings": verification.warnings,
            "verified_claim_count": len(verification.verified_claim_ids),
            "report": report_dict,
            "reflection_entry": reflection_entry,
        },
        latency_ms=latency_ms,
        token_usage=token_usage,
    )

    update: dict[str, Any] = {
        "final_report": report_dict,
        "verification_result": verification.model_dump(mode="json"),
        "grounding_passed": verification.passed,
        "grounding_warnings": verification.warnings,
        "retry_count": consumed_retry_count,
        "revision_feedback": retry_feedback if will_retry else None,
        "revision_feedback_target": retry_owner if will_retry else None,
        "retry_target": retry_owner if will_retry else None,
        "retry_pending": bool(will_retry),
        "reflection_trace": [reflection_entry],
        "traces": [trace],
    }
    if replaced:
        update.update(reference.findings)
    if narrative_enabled:
        update["narrative"] = narrative
    return update
