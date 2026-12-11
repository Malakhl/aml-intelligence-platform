"""Agent 1 (`triage_agent`): Ontology-aware graph topology & deterministic pattern synthesis."""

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
from agents.state import GroundedClaim, InvestigationState, TriageFindings
from domain.contracts import CanonicalRiskAssessment
from domain.enums import DatasetId
from graph.pattern_detector import PatternDetectionReport


def _build_paysim_claims(assessment: CanonicalRiskAssessment) -> tuple[list[GroundedClaim], str]:
    claims: list[GroundedClaim] = []
    nodes = assessment.subgraph.nodes
    edges = assessment.subgraph.edges

    focal_idx, focal_edge = next(
        ((idx, edge) for idx, edge in enumerate(edges) if edge.record_id == assessment.record_id),
        (0, edges[0]) if edges else (None, None),
    )
    if focal_edge is not None and focal_idx is not None:
        claims.append(
            make_grounded_claim(
                claim_id="tr_ps_tx_type",
                section="triage",
                subject_id=focal_edge.record_id,
                predicate="TRANSFER_HAS_TYPE",
                operator="==",
                value=focal_edge.tx_type.value,
                evidence_refs=[
                    make_ref(focal_edge.record_id, f"subgraph.edges[{focal_idx}].tx_type", focal_edge.tx_type.value)
                ],
            )
        )
        claims.append(
            make_grounded_claim(
                claim_id="tr_ps_tx_amount",
                section="triage",
                subject_id=focal_edge.record_id,
                predicate="TRANSFER_HAS_AMOUNT",
                operator="==",
                value=focal_edge.amount,
                unit="currency_units",
                evidence_refs=[
                    make_ref(focal_edge.record_id, f"subgraph.edges[{focal_idx}].amount", focal_edge.amount)
                ],
            )
        )
        claims.append(
            make_grounded_claim(
                claim_id="tr_ps_tx_step",
                section="triage",
                subject_id=focal_edge.record_id,
                predicate="TRANSFER_OCCURRED_AT_STEP",
                operator="==",
                value=focal_edge.step,
                unit="step",
                evidence_refs=[
                    make_ref(focal_edge.record_id, f"subgraph.edges[{focal_idx}].step", focal_edge.step)
                ],
            )
        )

        orig_pair = next(
            ((idx, node) for idx, node in enumerate(nodes) if node.account_id == focal_edge.source_account),
            None,
        )
        if orig_pair is not None:
            o_idx, o_node = orig_pair
            claims.append(
                make_grounded_claim(
                    claim_id="tr_ps_orig_prefix",
                    section="triage",
                    subject_id=o_node.account_id,
                    predicate="ACCOUNT_HAS_PREFIX",
                    operator="==",
                    value=o_node.account_prefix.value,
                    evidence_refs=[
                        make_ref(o_node.account_id, f"subgraph.nodes[{o_idx}].account_prefix", o_node.account_prefix.value)
                    ],
                )
            )
            claims.append(
                make_grounded_claim(
                    claim_id="tr_ps_orig_out_deg",
                    section="triage",
                    subject_id=o_node.account_id,
                    predicate="ACCOUNT_HAS_OUT_DEGREE",
                    operator="==",
                    value=o_node.out_degree_window,
                    unit="count",
                    evidence_refs=[
                        make_ref(o_node.account_id, f"subgraph.nodes[{o_idx}].out_degree_window", o_node.out_degree_window)
                    ],
                )
            )
            claims.append(
                make_grounded_claim(
                    claim_id="tr_ps_orig_in_deg",
                    section="triage",
                    subject_id=o_node.account_id,
                    predicate="ACCOUNT_HAS_IN_DEGREE",
                    operator="==",
                    value=o_node.in_degree_window,
                    unit="count",
                    evidence_refs=[
                        make_ref(o_node.account_id, f"subgraph.nodes[{o_idx}].in_degree_window", o_node.in_degree_window)
                    ],
                )
            )
            claims.append(
                make_grounded_claim(
                    claim_id="tr_ps_orig_sent",
                    section="triage",
                    subject_id=o_node.account_id,
                    predicate="ACCOUNT_HAS_TOTAL_SENT",
                    operator="==",
                    value=o_node.total_sent_window,
                    unit="currency_units",
                    evidence_refs=[
                        make_ref(o_node.account_id, f"subgraph.nodes[{o_idx}].total_sent_window", o_node.total_sent_window)
                    ],
                )
            )

        dest_pair = next(
            ((idx, node) for idx, node in enumerate(nodes) if node.account_id == focal_edge.target_account),
            None,
        )
        if dest_pair is not None:
            d_idx, d_node = dest_pair
            claims.append(
                make_grounded_claim(
                    claim_id="tr_ps_dest_in_deg",
                    section="triage",
                    subject_id=d_node.account_id,
                    predicate="ACCOUNT_HAS_IN_DEGREE",
                    operator="==",
                    value=d_node.in_degree_window,
                    unit="count",
                    evidence_refs=[
                        make_ref(d_node.account_id, f"subgraph.nodes[{d_idx}].in_degree_window", d_node.in_degree_window)
                    ],
                )
            )
            claims.append(
                make_grounded_claim(
                    claim_id="tr_ps_dest_recv",
                    section="triage",
                    subject_id=d_node.account_id,
                    predicate="ACCOUNT_HAS_TOTAL_RECEIVED",
                    operator="==",
                    value=d_node.total_received_window,
                    unit="currency_units",
                    evidence_refs=[
                        make_ref(
                            d_node.account_id,
                            f"subgraph.nodes[{d_idx}].total_received_window",
                            d_node.total_received_window,
                        )
                    ],
                )
            )

    summary = (
        f"PaySim account-transfer subgraph centered on {assessment.record_id} comprises "
        f"{len(nodes)} accounts and {len(edges)} prior-or-focal transfer edges."
    )
    return claims, summary


def _build_elliptic_claims(assessment: CanonicalRiskAssessment) -> tuple[list[GroundedClaim], str]:
    claims: list[GroundedClaim] = []
    nodes = assessment.subgraph.nodes
    edges = assessment.subgraph.edges

    focal_pair = next(
        ((idx, node) for idx, node in enumerate(nodes) if node.tx_id == assessment.record_id),
        (0, nodes[0]) if nodes else None,
    )
    if focal_pair is not None:
        f_idx, f_node = focal_pair
        claims.append(
            make_grounded_claim(
                claim_id="tr_el_in_deg",
                section="triage",
                subject_id=f_node.tx_id,
                predicate="TX_HAS_IN_DEGREE",
                operator="==",
                value=f_node.in_degree,
                unit="count",
                evidence_refs=[make_ref(f_node.tx_id, f"subgraph.nodes[{f_idx}].in_degree", f_node.in_degree)],
            )
        )
        claims.append(
            make_grounded_claim(
                claim_id="tr_el_out_deg",
                section="triage",
                subject_id=f_node.tx_id,
                predicate="TX_HAS_OUT_DEGREE",
                operator="==",
                value=f_node.out_degree,
                unit="count",
                evidence_refs=[make_ref(f_node.tx_id, f"subgraph.nodes[{f_idx}].out_degree", f_node.out_degree)],
            )
        )
        claims.append(
            make_grounded_claim(
                claim_id="tr_el_pagerank",
                section="triage",
                subject_id=f_node.tx_id,
                predicate="TX_HAS_LOCAL_PAGERANK",
                operator="==",
                value=f_node.local_pagerank,
                unit="pagerank",
                evidence_refs=[
                    make_ref(f_node.tx_id, f"subgraph.nodes[{f_idx}].local_pagerank", f_node.local_pagerank)
                ],
            )
        )
        claims.append(
            make_grounded_claim(
                claim_id="tr_el_timestep",
                section="triage",
                subject_id=f_node.tx_id,
                predicate="TX_AT_TIMESTEP",
                operator="==",
                value=f_node.time_step,
                unit="time_step",
                evidence_refs=[make_ref(f_node.tx_id, f"subgraph.nodes[{f_idx}].time_step", f_node.time_step)],
            )
        )

    edge_pair = next(
        (
            (idx, edge)
            for idx, edge in enumerate(edges)
            if edge.source_tx_id == assessment.record_id or edge.target_tx_id == assessment.record_id
        ),
        (0, edges[0]) if edges else None,
    )
    if edge_pair is not None:
        e_idx, f_edge = edge_pair
        claims.append(
            make_grounded_claim(
                claim_id="tr_el_edge_cross",
                section="triage",
                subject_id=f_edge.edge_id,
                predicate="EDGE_IS_CROSS_STEP",
                operator="==",
                value=f_edge.is_cross_step,
                evidence_refs=[make_ref(f_edge.edge_id, f"subgraph.edges[{e_idx}].is_cross_step", f_edge.is_cross_step)],
            )
        )

    summary = (
        f"Elliptic transaction-dependency causal subgraph centered on {assessment.record_id} comprises "
        f"{len(nodes)} transaction nodes (all masked_for_inference) and {len(edges)} directed UTXO flow edges."
    )
    return claims, summary


def build_deterministic_triage_payload(
    assessment: CanonicalRiskAssessment,
    pattern_report: PatternDetectionReport,
) -> dict[str, Any]:
    """Assemble verified ontology-specific triage & deterministic pattern claims."""
    unit = "step" if assessment.dataset_id == DatasetId.PAYSIM else "time_step"
    claims: list[GroundedClaim] = [
        make_grounded_claim(
            claim_id="tr_temporal_idx",
            section="triage",
            subject_id=assessment.record_id,
            predicate="HAS_TEMPORAL_INDEX",
            operator="==",
            value=assessment.temporal_index,
            unit=unit,
            evidence_refs=[make_ref(assessment.record_id, "temporal_index", assessment.temporal_index)],
        )
    ]

    if assessment.dataset_id == DatasetId.PAYSIM:
        onto_claims, structural_summary = _build_paysim_claims(assessment)
    else:
        onto_claims, structural_summary = _build_elliptic_claims(assessment)
    claims.extend(onto_claims)

    detected_types: list[str] = []
    for m_idx, finding in enumerate(pattern_report.patterns_detected[:3]):
        ptype = finding.pattern_type.value
        detected_types.append(ptype)
        claims.append(
            make_grounded_claim(
                claim_id=f"tr_pat_{m_idx}_{ptype.lower()}",
                section="triage",
                subject_id=pattern_report.case_id,
                predicate="DETECTED_GRAPH_PATTERN",
                operator="==",
                value=ptype,
                attribute_key=ptype,
                evidence_refs=[
                    make_ref(
                        pattern_report.case_id,
                        f"pattern_report.patterns_detected[{m_idx}].pattern_type",
                        ptype,
                    )
                ],
            )
        )
        claims.append(
            make_grounded_claim(
                claim_id=f"tr_pat_str_{m_idx}_{ptype.lower()}",
                section="triage",
                subject_id=pattern_report.case_id,
                predicate="PATTERN_HAS_RULE_STRENGTH",
                operator="==",
                value=finding.rule_strength,
                unit="strength_0_1",
                attribute_key=ptype,
                evidence_refs=[
                    make_ref(
                        pattern_report.case_id,
                        f"pattern_report.patterns_detected[{m_idx}].rule_strength",
                        finding.rule_strength,
                    )
                ],
            )
        )

    findings = TriageFindings(
        dataset_id=assessment.dataset_id,
        graph_ontology=assessment.graph_ontology,
        focal_record_id=assessment.record_id,
        structural_summary=structural_summary,
        detected_pattern_types=detected_types,
        pattern_disclaimer=pattern_report.disclaimer,
        claims=claims,
    )
    return findings.model_dump(mode="json")


def triage_agent_node(
    state: InvestigationState,
    *,
    provider: BaseLLMProvider,
) -> dict[str, Any]:
    """LangGraph Agent 1 node executing ontology-isolated graph & pattern triage."""
    t0 = time.perf_counter()
    assessment = state["assessment"]
    pattern_report = state["pattern_report"]
    revision_feedback = state.get("revision_feedback")
    is_retry = state.get("revision_feedback_target") == "triage_agent"
    active_feedback = revision_feedback if is_retry else None
    next_retry = int(state.get("retry_count", 0)) + (1 if is_retry else 0)
    peer_retry = bool(state.get("retry_pending")) and state.get("retry_target") in {
        "triage_agent",
        "explainability_agent",
    }
    trace_iteration = 2 if peer_retry else (next_retry + 1 if is_retry else 1)
    det_payload = build_deterministic_triage_payload(assessment, pattern_report)

    sys_prompt = (
        "You are Agent 1 (triage_agent) in a forensic AML investigation pipeline. "
        "Maintain strict ontology separation (PaySim account_transfer_network vs Elliptic "
        "transaction_dependency_graph) and return valid TriageFindings JSON matching only observed evidence."
    )
    context_summary = {
        "dataset_id": assessment.dataset_id.value,
        "graph_ontology": assessment.graph_ontology.value,
        "focal_record_id": assessment.record_id,
        "temporal_index": assessment.temporal_index,
        "node_count": len(assessment.subgraph.nodes),
        "edge_count": len(assessment.subgraph.edges),
        "pattern_counts": pattern_report.pattern_counts,
        "revision_feedback": active_feedback,
        "grounded_candidate": det_payload,
    }
    model_out, token_usage = run_structured_step(
        provider,
        system_prompt=sys_prompt,
        user_prompt_context=context_summary,
        response_model=TriageFindings,
        deterministic_payload=det_payload,
    )
    payload_dict = model_out.model_dump(mode="json")
    latency_ms = (time.perf_counter() - t0) * 1000.0
    trace = build_trace_record(
        agent_name="triage_agent",
        iteration=trace_iteration,
        input_digest={
            "record_id": assessment.record_id,
            "dataset_id": assessment.dataset_id.value,
            "is_retry": is_retry,
            "revision_feedback": active_feedback,
            "node_count": len(assessment.subgraph.nodes),
            "edge_count": len(assessment.subgraph.edges),
            "pattern_counts": pattern_report.pattern_counts,
        },
        output_payload=payload_dict,
        latency_ms=latency_ms,
        token_usage=token_usage,
    )
    result: dict[str, Any] = {"triage_findings": payload_dict, "traces": [trace]}
    if is_retry:
        # Only the retried stage writes the counter, so a parallel peer cannot reset it.
        result["retry_count"] = next_retry
    return result
