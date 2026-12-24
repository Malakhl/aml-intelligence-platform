"""Agent 2 (`explainability_agent`): Parallel TreeSHAP attribution & feature-group synthesis."""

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
from agents.state import ExplainabilityReport, GroundedClaim, InvestigationState
from domain.contracts import CanonicalRiskAssessment
from domain.enums import DatasetId
from xai.feature_translator import summarize_attribution_shares


def build_deterministic_explainability_payload(assessment: CanonicalRiskAssessment) -> dict[str, Any]:
    """Assemble verified risk-score, calibration, and TreeSHAP attribution claims."""
    rid = assessment.record_id
    claims: list[GroundedClaim] = [
        make_grounded_claim(
            claim_id="ex_risk_score",
            section="explainability",
            subject_id=rid,
            predicate="HAS_RISK_SCORE",
            operator="==",
            value=assessment.risk_score,
            unit="score_0_100",
            evidence_refs=[make_ref(rid, "risk_score", assessment.risk_score)],
        ),
        make_grounded_claim(
            claim_id="ex_cal_prob",
            section="explainability",
            subject_id=rid,
            predicate="HAS_CALIBRATED_PROBABILITY",
            operator="==",
            value=assessment.calibrated_probability,
            unit="probability",
            evidence_refs=[make_ref(rid, "calibrated_probability", assessment.calibrated_probability)],
        ),
        make_grounded_claim(
            claim_id="ex_risk_tier",
            section="explainability",
            subject_id=rid,
            predicate="HAS_RISK_TIER",
            operator="==",
            value=assessment.risk_tier.value,
            evidence_refs=[make_ref(rid, "risk_tier", assessment.risk_tier.value)],
        ),
        make_grounded_claim(
            claim_id="ex_graph_ratio",
            section="explainability",
            subject_id=rid,
            predicate="HAS_GRAPH_CONTRIBUTION_RATIO",
            operator="==",
            value=assessment.graph_contribution_ratio,
            unit="ratio",
            evidence_refs=[make_ref(rid, "graph_contribution_ratio", assessment.graph_contribution_ratio)],
        ),
        make_grounded_claim(
            claim_id="ex_shap_base",
            section="explainability",
            subject_id=rid,
            predicate="HAS_SHAP_BASE_VALUE",
            operator="==",
            value=assessment.shap_base_value,
            unit="log_odds",
            evidence_refs=[make_ref(rid, "shap_base_value", assessment.shap_base_value)],
        ),
    ]

    for idx, attr in enumerate(assessment.top_attributions[:5]):
        claims.append(
            make_grounded_claim(
                claim_id=f"ex_shap_{idx}",
                section="explainability",
                subject_id=rid,
                predicate="HAS_SHAP_ATTRIBUTION",
                operator="==",
                value=attr.shap_value,
                unit="log_odds",
                attribute_key=attr.feature_name,
                evidence_refs=[make_ref(rid, f"top_attributions[{idx}].shap_value", attr.shap_value)],
            )
        )
        if attr.raw_value is not None:
            claims.append(
                make_grounded_claim(
                    claim_id=f"ex_raw_{idx}",
                    section="explainability",
                    subject_id=rid,
                    predicate="HAS_FEATURE_RAW_VALUE",
                    operator="==",
                    value=attr.raw_value,
                    attribute_key=attr.feature_name,
                    evidence_refs=[make_ref(rid, f"top_attributions[{idx}].raw_value", attr.raw_value)],
                )
            )

    # Both shares use the same denominator: sum(|SHAP|) over the reported top-k attributions.
    shares = summarize_attribution_shares(assessment.top_attributions)
    anon_share = shares["anonymized_feature_share"]
    topk_topo_share = shares["topology_feature_share"]
    # The assessment ratio uses the different all-feature denominator; label it explicitly.
    all_feature_topo_share = round(float(assessment.graph_contribution_ratio), 6)
    anon_dominant = assessment.dataset_id == DatasetId.ELLIPTIC and anon_share >= 0.5

    if assessment.dataset_id == DatasetId.ELLIPTIC:
        notes = (
            f"Elliptic TreeSHAP share from anonymized proprietary features (feat_2..feat_166) is {anon_share:.4f} "
            f"and top-k causal topology share is {topk_topo_share:.4f}; both divide by the same top-k "
            f"sum(|SHAP|). The all-feature graph contribution ratio is {all_feature_topo_share:.4f} "
            "and is not directly comparable to the top-k shares. "
            "Anonymized feature indices cannot be assigned invented economic semantics."
        )
    else:
        notes = (
            f"PaySim TreeSHAP decomposition mixes pre-transaction tabular domain features with causal "
            f"prior-step graph topology features. The top-k causal topology share is {topk_topo_share:.4f} "
            f"and the all-feature graph contribution ratio is {all_feature_topo_share:.4f}."
        )

    report = ExplainabilityReport(
        dataset_id=assessment.dataset_id,
        focal_record_id=rid,
        anonymized_feature_dominant=anon_dominant,
        anonymized_feature_share=anon_share,
        topology_feature_share=topk_topo_share,
        attribution_share_scope="top_k_attributions",
        all_feature_graph_contribution_ratio=all_feature_topo_share,
        explanation_notes=notes,
        claims=claims,
    )
    return report.model_dump(mode="json")


def explainability_agent_node(
    state: InvestigationState,
    *,
    provider: BaseLLMProvider,
) -> dict[str, Any]:
    """LangGraph Agent 2 node executing parallel SHAP & feature-group explainability analysis."""
    t0 = time.perf_counter()
    assessment = state["assessment"]
    revision_feedback = state.get("revision_feedback")
    is_retry = state.get("revision_feedback_target") == "explainability_agent"
    active_feedback = revision_feedback if is_retry else None
    next_retry = int(state.get("retry_count", 0)) + (1 if is_retry else 0)
    peer_retry = bool(state.get("retry_pending")) and state.get("retry_target") in {
        "triage_agent",
        "explainability_agent",
    }
    trace_iteration = 2 if peer_retry else (next_retry + 1 if is_retry else 1)
    det_payload = build_deterministic_explainability_payload(assessment)

    sys_prompt = (
        "You are Agent 2 (explainability_agent) in a forensic AML pipeline. "
        "Synthesize TreeSHAP log-odds attributions strictly from the provided CanonicalRiskAssessment, "
        "never fabricating feature meanings for Elliptic anonymized columns feat_2..feat_166."
    )
    context_summary = {
        "dataset_id": assessment.dataset_id.value,
        "focal_record_id": assessment.record_id,
        "risk_score": assessment.risk_score,
        "risk_tier": assessment.risk_tier.value,
        "shap_base_value": assessment.shap_base_value,
        "graph_contribution_ratio": assessment.graph_contribution_ratio,
        "attribution_share_scope": "top_k_attributions",
        "top_attributions_count": len(assessment.top_attributions),
        "revision_feedback": active_feedback,
        "grounded_candidate": det_payload,
    }
    model_out, token_usage = run_structured_step(
        provider,
        system_prompt=sys_prompt,
        user_prompt_context=context_summary,
        response_model=ExplainabilityReport,
        deterministic_payload=det_payload,
    )
    payload_dict = model_out.model_dump(mode="json")
    latency_ms = (time.perf_counter() - t0) * 1000.0
    trace = build_trace_record(
        agent_name="explainability_agent",
        iteration=trace_iteration,
        input_digest={
            "record_id": assessment.record_id,
            "is_retry": is_retry,
            "revision_feedback": active_feedback,
            "risk_score": assessment.risk_score,
            "top_attributions_count": len(assessment.top_attributions),
        },
        output_payload=payload_dict,
        latency_ms=latency_ms,
        token_usage=token_usage,
    )
    result: dict[str, Any] = {"explainability_report": payload_dict, "traces": [trace]}
    if is_retry:
        # Only the retried stage writes the counter, so a parallel peer cannot reset it.
        result["retry_count"] = next_retry
    return result
