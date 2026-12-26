"""Agent 3 (`compliance_agent`): Typology rule evaluation, benign hypotheses & proxy caveats."""

from __future__ import annotations

import time
from typing import Any

from agents.nodes._common import (
    build_trace_record,
    make_grounded_claim,
    make_ref,
    run_structured_step,
)
from agents.providers.base import BaseLLMProvider
from agents.state import (
    ComplianceAssessment,
    GroundedClaim,
    InvestigationState,
    TypologyMappingItem,
)
from agents.verifier import (
    NO_TYPOLOGY_MATCH_ID,
    NO_TYPOLOGY_MATCH_LABEL,
    evaluate_typology_prerequisites,
    expected_disposition_for_assessment,
)
from domain.contracts import CanonicalRiskAssessment
from domain.enums import DatasetId


def _benign_alternatives_for_dataset(dataset_id: DatasetId) -> list[str]:
    if dataset_id == DatasetId.PAYSIM:
        return [
            "Authorized high-value account balance sweep or legitimate merchant payout settlement.",
            "Scheduled intra-company liquidity consolidation matching elevated prior-step transfer counts.",
        ]
    return [
        "Routine exchange hot-wallet consolidation or batch payout aggregation across multiple UTXO outputs.",
        "Custodial wallet change-address peeling flow occurring in normal coin-management operations.",
    ]


def build_deterministic_compliance_payload(
    assessment: CanonicalRiskAssessment,
    pattern_report: Any,
    typology_rules: dict[str, Any],
    *,
    triage_findings: dict[str, Any] | None = None,
    explainability_report: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Evaluate typology rules and disposition policy strictly from verified evidence."""
    del triage_findings, explainability_report
    rid = assessment.record_id
    typologies_cfg = typology_rules.get("typologies", {})
    claims: list[GroundedClaim] = []
    matched_items: list[TypologyMappingItem] = []

    focal_ps_edge_idx = None
    if assessment.dataset_id == DatasetId.PAYSIM:
        focal_ps_edge_idx = next(
            (i for i, e in enumerate(assessment.subgraph.edges) if e.record_id == rid),
            None,
        )
    focal_el_node_idx = None
    if assessment.dataset_id == DatasetId.ELLIPTIC:
        focal_el_node_idx = next(
            (i for i, n in enumerate(assessment.subgraph.nodes) if n.tx_id == rid),
            None,
        )

    for tid, rule in typologies_cfg.items():
        if str(rule.get("dataset_id")) != assessment.dataset_id.value:
            continue
        ok, _reason = evaluate_typology_prerequisites(tid, assessment, pattern_report, typology_rules)
        if not ok:
            continue

        refs = [make_ref(rid, "risk_score", assessment.risk_score)]
        if focal_ps_edge_idx is not None:
            f_edge = assessment.subgraph.edges[focal_ps_edge_idx]
            refs.append(make_ref(rid, f"subgraph.edges[{focal_ps_edge_idx}].tx_type", f_edge.tx_type.value))
        elif focal_el_node_idx is not None:
            f_node = assessment.subgraph.nodes[focal_el_node_idx]
            refs.append(make_ref(rid, f"subgraph.nodes[{focal_el_node_idx}].local_pagerank", f_node.local_pagerank))

        claim = make_grounded_claim(
            claim_id=f"cp_typ_{tid.lower()}",
            section="typology_mapping",
            subject_id=rid,
            predicate="MATCHES_TYPOLOGY_RULE",
            operator="==",
            value=tid,
            attribute_key=tid,
            evidence_refs=refs,
        )
        claims.append(claim)
        matched_items.append(
            TypologyMappingItem(
                typology_id=tid,
                typology_label=str(rule["label"]),
                rationale=claim.rendered_statement,
                supporting_claim_ids=[claim.claim_id],
            )
        )

    if not matched_items:
        fallback_claim = make_grounded_claim(
            claim_id="cp_typ_none",
            section="typology_mapping",
            subject_id=rid,
            predicate="HAS_RISK_SCORE",
            operator="==",
            value=assessment.risk_score,
            unit="score_0_100",
            evidence_refs=[make_ref(rid, "risk_score", assessment.risk_score)],
        )
        claims.append(fallback_claim)
        matched_items.append(
            TypologyMappingItem(
                typology_id=NO_TYPOLOGY_MATCH_ID,
                typology_label=NO_TYPOLOGY_MATCH_LABEL,
                rationale=fallback_claim.rendered_statement,
                supporting_claim_ids=[fallback_claim.claim_id],
            )
        )

    recommended_action = expected_disposition_for_assessment(assessment, typology_rules)
    disp_claim = make_grounded_claim(
        claim_id="cp_disposition",
        section="recommended_next_steps",
        subject_id=rid,
        predicate="RECOMMENDS_DISPOSITION",
        operator="==",
        value=recommended_action,
        evidence_refs=[
            make_ref(rid, "risk_tier", assessment.risk_tier.value),
            make_ref(rid, "risk_score", assessment.risk_score),
        ],
    )
    claims.append(disp_claim)

    combined_disclaimer = f"{assessment.label_semantics_disclaimer} {pattern_report.disclaimer}".strip()
    assessment_out = ComplianceAssessment(
        dataset_id=assessment.dataset_id,
        focal_record_id=rid,
        matched_typologies=matched_items,
        recommended_action=recommended_action,  # type: ignore[arg-type]
        benign_alternatives=_benign_alternatives_for_dataset(assessment.dataset_id),
        proxy_label_disclaimer=combined_disclaimer,
        claims=claims,
    )
    return assessment_out.model_dump(mode="json")


def compliance_agent_node(
    state: InvestigationState,
    *,
    provider: BaseLLMProvider,
) -> dict[str, Any]:
    """LangGraph Agent 3 node checking AML typologies, benign explanations, and disclaimers."""
    t0 = time.perf_counter()
    assessment = state["assessment"]
    pattern_report = state["pattern_report"]
    typology_rules = state["typology_rules"]
    triage_findings = state.get("triage_findings") or {}
    explainability_report = state.get("explainability_report") or {}
    revision_feedback = state.get("revision_feedback")
    is_retry = state.get("revision_feedback_target") == "compliance_agent"
    active_feedback = revision_feedback if is_retry else None
    next_retry = int(state.get("retry_count", 0)) + (1 if is_retry else 0)
    # A stage re-run after an upstream retry is still a later iteration of this stage.
    trace_iteration = next_retry + 1

    det_payload = build_deterministic_compliance_payload(
        assessment,
        pattern_report,
        typology_rules,
        triage_findings=triage_findings,
        explainability_report=explainability_report,
    )

    sys_prompt = (
        "You are Agent 3 (compliance_agent) in a forensic AML pipeline. "
        "Map only verified observations to configured rules in config/typologies.yaml, evaluate "
        "benign explanations, and preserve proxy-label disclaimers without stating proof of crime."
    )
    context_summary = {
        "dataset_id": assessment.dataset_id.value,
        "focal_record_id": assessment.record_id,
        "risk_score": assessment.risk_score,
        "risk_tier": assessment.risk_tier.value,
        "triage_patterns": triage_findings.get("detected_pattern_types", []),
        "explainability_notes": explainability_report.get("explanation_notes", ""),
        "revision_feedback": active_feedback,
        "grounded_candidate": det_payload,
    }
    model_out, token_usage = run_structured_step(
        provider,
        system_prompt=sys_prompt,
        user_prompt_context=context_summary,
        response_model=ComplianceAssessment,
        deterministic_payload=det_payload,
    )
    payload_dict = model_out.model_dump(mode="json")
    latency_ms = (time.perf_counter() - t0) * 1000.0
    trace = build_trace_record(
        agent_name="compliance_agent",
        iteration=trace_iteration,
        input_digest={
            "record_id": assessment.record_id,
            "is_retry": is_retry,
            "revision_feedback": active_feedback,
            "triage_claim_count": len(triage_findings.get("claims", [])),
            "explain_claim_count": len(explainability_report.get("claims", [])),
        },
        output_payload=payload_dict,
        latency_ms=latency_ms,
        token_usage=token_usage,
    )
    return {
        "compliance_assessment": payload_dict,
        "retry_count": next_retry,
        "traces": [trace],
    }
