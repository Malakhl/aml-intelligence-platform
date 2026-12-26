"""Structured Suspicious Activity Report (SAR) builder and JSON/HTML/PDF exporter."""

from __future__ import annotations

import json
import textwrap
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

from fpdf import FPDF
from jinja2 import Environment, select_autoescape
from pydantic import Field

from agents.rubric_evaluator import SarQualityRubric, evaluate_sar_rubric
from agents.state import GroundedClaim, InvestigationReport, RecommendedStepItem, SentenceClaimBinding, TypologyMappingItem
from core.config import get_settings
from domain.contracts import (
    CanonicalRiskAssessment,
    EllipticTxGraphPayload,
    PaySimAccountGraphPayload,
    ShapFeatureAttribution,
    StrictBaseModel,
)
from domain.enums import DatasetId, DispositionStatus, GraphOntology, RiskTier
from graph.pattern_detector import PatternDetectionFinding, PatternDetectionReport
from reporting.sar_case_file import SarCaseFile, build_case_file

MANDATORY_LEGAL_NON_PROOF_CAVEAT: str = (
    "MANDATORY NON-PROOF DISCLAIMER: Heuristic risk scores, TreeSHAP feature attributions, deterministic graph "
    "patterns, and AI-compiled investigation summaries represent investigative prioritization aids ONLY and do NOT "
    "constitute proof of money laundering, beneficial ownership, criminal intent, or statutory SAR filing obligation."
)

_JINJA_ENV = Environment(autoescape=select_autoescape(enabled_extensions=("html", "xml"), default_for_string=True, default=True))


class SarReportHeader(StrictBaseModel):
    """Section 1 & 2: Report provenance, timestamps, dataset source, and graph ontology."""

    report_id: str = Field(min_length=1)
    investigation_id: str = Field(min_length=1)
    report_generated_at: str
    investigation_created_at: str
    investigation_updated_at: str
    dataset_id: DatasetId
    graph_ontology: GraphOntology
    temporal_index: int
    temporal_unit: Literal["step", "time_step"]
    model_run_id: str
    execution_mode: str
    investigation_status: str


class SarIdentifiersSummary(StrictBaseModel):
    """Section 3: Exact un-truncated account, transaction, and edge identifiers."""

    focal_record_id: str
    entity_focus_label: str
    account_ids: list[str]
    transaction_ids: list[str]
    transfer_record_ids: list[str]
    flow_edge_ids: list[str]


class SarEntityDetails(StrictBaseModel):
    """Section 4: Quantitative focal transaction or node details preserving ontology distinctions."""

    record_kind: Literal["transfer_edge", "transaction_node"]
    details: dict[str, Any]


class SarSubgraphSummary(StrictBaseModel):
    """Section 6: Bounded k-hop causal neighborhood metrics and key edges."""

    hop_depth: int
    truncated: bool
    node_count: int
    edge_count: int
    sample_nodes: list[dict[str, Any]]
    sample_edges: list[dict[str, Any]]


class SarRiskSummary(StrictBaseModel):
    """Section 7: Calibrated risk scoring metrics and policy recommendation."""

    raw_probability: float
    calibrated_probability: float
    risk_score: float
    risk_tier: RiskTier
    recommended_action: str


class SarExplainabilitySection(StrictBaseModel):
    """Section 8: TreeSHAP decomposition preserving honest Elliptic anonymized labels."""

    shap_base_value: float
    graph_contribution_ratio: float
    top_attributions: list[ShapFeatureAttribution]
    anonymized_caveat: str | None = None


class SarRawQuantitativeEvidence(StrictBaseModel):
    """Strict isolation wrapper grouping raw deterministic facts separately from AI narrative."""

    identifiers: SarIdentifiersSummary
    focal_entity_details: SarEntityDetails
    detected_graph_patterns: list[PatternDetectionFinding]
    pattern_counts: dict[str, int]
    subgraph_summary: SarSubgraphSummary
    risk_scoring: SarRiskSummary
    shap_explanation: SarExplainabilitySection


class SarGroundedVerificationSection(StrictBaseModel):
    """Section 9: Deterministic groundedness check outcomes and cited claims."""

    grounding_verified: bool
    grounding_warnings: list[str]
    summary_claims: list[GroundedClaim]
    typology_claims: list[GroundedClaim]
    next_step_claims: list[GroundedClaim]


class SarCompiledNarrativeSection(StrictBaseModel):
    """Section 10: AI-compiled closed-world prose clearly separated from raw evidence."""

    executive_summary: str
    typology_mapping: list[TypologyMappingItem]
    recommended_next_steps: list[RecommendedStepItem]
    sentence_bindings: list[SentenceClaimBinding]
    benign_alternatives: list[str]
    agent_trace_steps: list[dict[str, Any]]


class SarAnalystReviewSection(StrictBaseModel):
    """Section 11: Honest analyst sign-off state marking missing fields explicitly."""

    analyst_disposition: str
    analyst_notes: str
    review_complete: bool
    incomplete_fields: list[str]


class SarDisclaimersSection(StrictBaseModel):
    """Section 12: Dataset semantic caveats, heuristic disclaimers, and legal non-proof notice."""

    dataset_proxy_disclaimer: str
    pattern_heuristic_disclaimer: str
    investigation_limitations: str
    legal_non_proof_caveat: str


class StructuredSarReport(StrictBaseModel):
    """Complete 12-section Suspicious Activity Report DTO (zero ground-truth labels)."""

    header: SarReportHeader
    raw_quantitative_evidence: SarRawQuantitativeEvidence
    verified_grounded_claims: SarGroundedVerificationSection
    compiled_agent_narrative: SarCompiledNarrativeSection
    analyst_review: SarAnalystReviewSection
    disclaimers_and_limitations: SarDisclaimersSection
    quality_rubric: SarQualityRubric | None = None
    case_file: SarCaseFile | None = None


def build_structured_sar_report(
    *,
    investigation: dict[str, Any],
    assessment: CanonicalRiskAssessment,
    pattern_report: PatternDetectionReport,
    typology_rules: dict[str, Any] | None = None,
    risk_tiers: dict[str, Any] | None = None,
) -> StructuredSarReport:
    """Assemble a complete 12-section SAR packet separating raw evidence from compiled narrative.

    The stored report is checked again here. The packet says it is verified only when the stored
    result and this second check both pass.
    """
    if typology_rules is None:
        typology_rules = get_settings().load_yaml_config("typologies.yaml")
    if risk_tiers is None:
        risk_tiers = get_settings().load_yaml_config("models.yaml")["risk_tiers"]
    inv_id = str(investigation["investigation_id"])
    report_id = f"sar_{inv_id}"
    now_iso = datetime.now(timezone.utc).isoformat()
    created_at = str(investigation.get("created_at") or now_iso)
    updated_at = str(investigation.get("updated_at") or created_at)

    raw_report = investigation.get("final_report") or {}
    parsed_report = InvestigationReport.model_validate(raw_report)
    case_file = build_case_file(
        investigation=investigation,
        report=parsed_report,
        assessment=assessment,
        pattern_report=pattern_report,
        typology_rules=typology_rules,
        risk_tiers=risk_tiers,
    )
    export_check = case_file.export_check
    is_verified = export_check.stored_as_verified and export_check.passed
    grounding_warnings = [str(item) for item in investigation.get("grounding_warnings") or []]
    grounding_warnings += [
        f"Check at export: {issue}"
        for issue in export_check.issues
        if issue not in grounding_warnings
    ]

    temporal_unit: Literal["step", "time_step"] = (
        "step" if assessment.dataset_id == DatasetId.PAYSIM else "time_step"
    )
    header = SarReportHeader(
        report_id=report_id,
        investigation_id=inv_id,
        report_generated_at=now_iso,
        investigation_created_at=created_at,
        investigation_updated_at=updated_at,
        dataset_id=assessment.dataset_id,
        graph_ontology=assessment.graph_ontology,
        temporal_index=assessment.temporal_index,
        temporal_unit=temporal_unit,
        model_run_id=assessment.model_run_id,
        execution_mode=str(investigation.get("execution_mode") or "deterministic_fallback"),
        investigation_status=str(investigation.get("status") or "COMPLETED"),
    )

    account_ids: list[str] = []
    transaction_ids: list[str] = []
    transfer_record_ids: list[str] = []
    flow_edge_ids: list[str] = []
    sample_nodes: list[dict[str, Any]] = []
    sample_edges: list[dict[str, Any]] = []

    if isinstance(assessment.subgraph, PaySimAccountGraphPayload):
        account_ids = [n.account_id for n in assessment.subgraph.nodes]
        transfer_record_ids = [e.record_id for e in assessment.subgraph.edges]
        sample_nodes = [n.model_dump(mode="json") for n in assessment.subgraph.nodes[:25]]
        sample_edges = [e.model_dump(mode="json") for e in assessment.subgraph.edges[:25]]
        focal_edge = next(
            (e for e in assessment.subgraph.edges if e.record_id == assessment.record_id),
            assessment.subgraph.edges[0] if assessment.subgraph.edges else None,
        )
        entity_details = SarEntityDetails(
            record_kind="transfer_edge",
            details=(
                {
                    "record_id": focal_edge.record_id,
                    "source_row_index": focal_edge.source_row_index,
                    "source_account": focal_edge.source_account,
                    "target_account": focal_edge.target_account,
                    "tx_type": focal_edge.tx_type.value,
                    "amount": focal_edge.amount,
                    "step": focal_edge.step,
                }
                if focal_edge is not None
                else {"record_id": assessment.record_id, "details_status": "MISSING_FOCAL_EDGE"}
            ),
        )
        anon_caveat = None
    else:
        assert isinstance(assessment.subgraph, EllipticTxGraphPayload)
        transaction_ids = [n.tx_id for n in assessment.subgraph.nodes]
        flow_edge_ids = [e.edge_id for e in assessment.subgraph.edges]
        sample_nodes = [n.model_dump(mode="json") for n in assessment.subgraph.nodes[:25]]
        sample_edges = [e.model_dump(mode="json") for e in assessment.subgraph.edges[:25]]
        focal_node = next(
            (n for n in assessment.subgraph.nodes if n.tx_id == assessment.record_id),
            assessment.subgraph.nodes[0] if assessment.subgraph.nodes else None,
        )
        entity_details = SarEntityDetails(
            record_kind="transaction_node",
            details=(
                {
                    "tx_id": focal_node.tx_id,
                    "time_step": focal_node.time_step,
                    "in_degree": focal_node.in_degree,
                    "out_degree": focal_node.out_degree,
                    "local_pagerank": focal_node.local_pagerank,
                    "label_at_evaluation": focal_node.label_at_evaluation,
                }
                if focal_node is not None
                else {"tx_id": assessment.record_id, "details_status": "MISSING_FOCAL_NODE"}
            ),
        )
        anon_caveat = (
            "Elliptic features feat_2..feat_166 represent anonymized proprietary local and 1-hop aggregated metrics; "
            "domain descriptions beyond feature indices are omitted honestly."
        )

    identifiers = SarIdentifiersSummary(
        focal_record_id=assessment.record_id,
        entity_focus_label=assessment.entity_focus_label,
        account_ids=account_ids,
        transaction_ids=transaction_ids,
        transfer_record_ids=transfer_record_ids,
        flow_edge_ids=flow_edge_ids,
    )
    subgraph_summary = SarSubgraphSummary(
        hop_depth=assessment.subgraph.hop_depth,
        truncated=assessment.subgraph.truncated,
        node_count=len(assessment.subgraph.nodes),
        edge_count=len(assessment.subgraph.edges),
        sample_nodes=sample_nodes,
        sample_edges=sample_edges,
    )
    risk_scoring = SarRiskSummary(
        raw_probability=assessment.raw_probability,
        calibrated_probability=assessment.calibrated_probability,
        risk_score=assessment.risk_score,
        risk_tier=assessment.risk_tier,
        recommended_action=str(investigation.get("recommended_action") or parsed_report.recommended_next_steps[0].action_code),
    )
    shap_explanation = SarExplainabilitySection(
        shap_base_value=assessment.shap_base_value,
        graph_contribution_ratio=assessment.graph_contribution_ratio,
        top_attributions=list(assessment.top_attributions),
        anonymized_caveat=anon_caveat,
    )
    raw_evidence = SarRawQuantitativeEvidence(
        identifiers=identifiers,
        focal_entity_details=entity_details,
        detected_graph_patterns=list(pattern_report.patterns_detected),
        pattern_counts=dict(pattern_report.pattern_counts),
        subgraph_summary=subgraph_summary,
        risk_scoring=risk_scoring,
        shap_explanation=shap_explanation,
    )

    grounded_section = SarGroundedVerificationSection(
        grounding_verified=is_verified,
        grounding_warnings=grounding_warnings,
        summary_claims=list(parsed_report.summary_claims),
        typology_claims=list(parsed_report.typology_claims),
        next_step_claims=list(parsed_report.next_step_claims),
    )

    traces_brief = [
        {
            "step_order": int(tr.get("step_order", idx + 1)),
            "agent_name": str(tr.get("agent_name", "unknown")),
            "iteration": int(tr.get("iteration", 1)),
            "latency_ms": float(tr.get("latency_ms", 0.0)),
            "provider": str((tr.get("token_usage") or {}).get("actual_provider") or "not recorded"),
            "model": str((tr.get("token_usage") or {}).get("model") or "not recorded"),
            "mode": str((tr.get("token_usage") or {}).get("mode") or "not recorded"),
        }
        for idx, tr in enumerate(investigation.get("traces") or [])
    ]
    narrative_section = SarCompiledNarrativeSection(
        executive_summary=parsed_report.executive_summary,
        typology_mapping=list(parsed_report.typology_mapping),
        recommended_next_steps=list(parsed_report.recommended_next_steps),
        sentence_bindings=list(parsed_report.sentence_bindings),
        benign_alternatives=list(parsed_report.benign_alternatives),
        agent_trace_steps=traces_brief,
    )

    raw_disp = investigation.get("analyst_disposition")
    raw_notes = investigation.get("analyst_notes")
    clean_disp = str(raw_disp).strip() if raw_disp and str(raw_disp).strip() else DispositionStatus.PENDING.value
    incomplete_fields: list[str] = []
    if clean_disp == DispositionStatus.PENDING.value:
        incomplete_fields.append("analyst_disposition (still PENDING human review)")
    if raw_notes is None or not str(raw_notes).strip():
        clean_notes = "INCOMPLETE — Analyst review notes have not been recorded yet."
        incomplete_fields.append("analyst_notes (not yet recorded)")
    else:
        clean_notes = str(raw_notes).strip()

    analyst_review = SarAnalystReviewSection(
        analyst_disposition=clean_disp,
        analyst_notes=clean_notes,
        review_complete=len(incomplete_fields) == 0,
        incomplete_fields=incomplete_fields,
    )

    disclaimers = SarDisclaimersSection(
        dataset_proxy_disclaimer=assessment.label_semantics_disclaimer,
        pattern_heuristic_disclaimer=pattern_report.disclaimer,
        investigation_limitations=parsed_report.limitations_and_uncertainty,
        legal_non_proof_caveat=MANDATORY_LEGAL_NON_PROOF_CAVEAT,
    )

    sar = StructuredSarReport(
        header=header,
        raw_quantitative_evidence=raw_evidence,
        verified_grounded_claims=grounded_section,
        compiled_agent_narrative=narrative_section,
        analyst_review=analyst_review,
        disclaimers_and_limitations=disclaimers,
        case_file=case_file,
    )
    rubric = evaluate_sar_rubric(
        report=parsed_report,
        assessment=assessment,
        pattern_report=pattern_report,
        typology_rules=typology_rules,
        grounding_verified=is_verified,
        sar_packet=sar,
    )
    return sar.model_copy(update={"quality_rubric": rubric})


def render_sar_json(sar: StructuredSarReport) -> bytes:
    """Serialize StructuredSarReport cleanly to formatted UTF-8 JSON bytes."""
    return (sar.model_dump_json(indent=2) + "\n").encode("utf-8")


_HTML_TEMPLATE_STR = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <title>Structured SAR Report - {{ sar.header.report_id }}</title>
  <style>
    body { font-family: Arial, Helvetica, sans-serif; color: #1f2937; margin: 28px; line-height: 1.45; }
    h1 { font-size: 20px; border-bottom: 2px solid #0f172a; padding-bottom: 6px; margin-bottom: 12px; }
    h2 { font-size: 15px; background: #f1f5f9; padding: 6px 10px; border-left: 4px solid #1e3a8a; margin-top: 18px; }
    .badge-ok { display: inline-block; padding: 2px 8px; background: #dcfce7; color: #166534; font-weight: bold; border-radius: 4px; }
    .badge-warn { display: inline-block; padding: 2px 8px; background: #fee2e2; color: #991b1b; font-weight: bold; border-radius: 4px; }
    .callout { border: 1px solid #cbd5e1; background: #f8fafc; padding: 10px 12px; margin: 10px 0; }
    .disclaimer { border: 1px solid #f59e0b; background: #fffbeb; padding: 10px 12px; margin-top: 14px; font-size: 13px; }
    table { border-collapse: collapse; width: 100%; margin: 8px 0 14px 0; font-size: 12px; }
    th, td { border: 1px solid #cbd5e1; padding: 5px 8px; text-align: left; vertical-align: top; overflow-wrap: anywhere; }
    th { background: #e2e8f0; font-weight: bold; }
    code { font-family: Consolas, monospace; font-size: 11px; overflow-wrap: anywhere; }
    h3 { font-size: 13px; margin: 12px 0 4px 0; }
  </style>
</head>
<body>
  <h1>Suspicious Activity Investigation Report (SAR Export)</h1>
  <p><strong>Disclaimer Banner:</strong> {{ sar.disclaimers_and_limitations.legal_non_proof_caveat }}</p>
  {% if sar.case_file %}
  <h2>Case Explanation</h2>
  <p><em>{{ sar.case_file.explanation.source_note }}</em></p>
  {% for item in sar.case_file.explanation.paragraphs %}
  <h3>{{ item.title }}</h3>
  <p>{{ item.text }}</p>
  {% endfor %}
  {% endif %}

  <h2>1. Report ID &amp; Investigation Metadata</h2>
  <table>
    <tr><th>Report ID</th><td><code>{{ sar.header.report_id }}</code></td><th>Investigation ID</th><td><code>{{ sar.header.investigation_id }}</code></td></tr>
    <tr><th>Generated At (UTC)</th><td>{{ sar.header.report_generated_at }}</td><th>Created / Updated</th><td>{{ sar.header.investigation_created_at }} / {{ sar.header.investigation_updated_at }}</td></tr>
    <tr><th>Model Run ID</th><td><code>{{ sar.header.model_run_id }}</code></td><th>Execution Mode / Status</th><td>{{ sar.header.execution_mode }} / {{ sar.header.investigation_status }}</td></tr>
  </table>

  <h2>2. Dataset Source &amp; Graph Ontology</h2>
  <table>
    <tr><th>Dataset</th><td>{{ sar.header.dataset_id.value }}</td><th>Graph Ontology</th><td>{{ sar.header.graph_ontology.value }}</td></tr>
    <tr><th>Temporal Index ({{ sar.header.temporal_unit }})</th><td>{{ sar.header.temporal_index }}</td><th>Recommended Policy Action</th><td><strong>{{ sar.raw_quantitative_evidence.risk_scoring.recommended_action }}</strong></td></tr>
  </table>

  <h2>3. Involved Identifiers &amp; Entity Traceability</h2>
  <table>
    <tr><th>Focal Record ID</th><td><code>{{ sar.raw_quantitative_evidence.identifiers.focal_record_id }}</code></td></tr>
    <tr><th>Entity Focus Label</th><td>{{ sar.raw_quantitative_evidence.identifiers.entity_focus_label }}</td></tr>
    <tr><th>Accounts ({{ sar.raw_quantitative_evidence.identifiers.account_ids|length }})</th><td><code>{{ sar.raw_quantitative_evidence.identifiers.account_ids|join(', ') or 'N/A (Elliptic tx ontology)' }}</code></td></tr>
    <tr><th>Transactions ({{ sar.raw_quantitative_evidence.identifiers.transaction_ids|length }})</th><td><code>{{ sar.raw_quantitative_evidence.identifiers.transaction_ids|join(', ') or 'N/A (PaySim transfer ontology)' }}</code></td></tr>
    <tr><th>Edge IDs</th><td><code>{{ (sar.raw_quantitative_evidence.identifiers.transfer_record_ids or sar.raw_quantitative_evidence.identifiers.flow_edge_ids)|join(', ') or 'None' }}</code></td></tr>
  </table>

  <h2>4. Suspicious Transaction / Node Details (Raw Quantitative Truth)</h2>
  <table>
    {% for k, v in sar.raw_quantitative_evidence.focal_entity_details.details.items() %}
    <tr><th>{{ k }}</th><td><code>{{ v }}</code></td></tr>
    {% endfor %}
  </table>

  <h2>5. Detected Graph Patterns (Deterministic Heuristics)</h2>
  {% if sar.raw_quantitative_evidence.detected_graph_patterns %}
  <table>
    <tr><th>Pattern Type</th><th>Strength</th><th>Temporal Window</th><th>Detection Rule</th><th>Evidence Details</th></tr>
    {% for pat in sar.raw_quantitative_evidence.detected_graph_patterns %}
    <tr>
      <td><strong>{{ pat.pattern_type.value }}</strong></td>
      <td>{{ pat.rule_strength }}</td>
      <td>{{ pat.temporal_window }}</td>
      <td><code>{{ pat.detection_rule }}</code></td>
      <td>{{ pat.evidence_details }}</td>
    </tr>
    {% endfor %}
  </table>
  {% else %}
  <p>No deterministic structural graph patterns triggered thresholds inside this bounded subgraph.</p>
  {% endif %}

  <h2>6. Relevant Transaction Paths &amp; Bounded Subgraph Summary</h2>
  <p>Hop depth: <strong>{{ sar.raw_quantitative_evidence.subgraph_summary.hop_depth }}</strong> |
     Nodes: <strong>{{ sar.raw_quantitative_evidence.subgraph_summary.node_count }}</strong> |
     Edges: <strong>{{ sar.raw_quantitative_evidence.subgraph_summary.edge_count }}</strong> |
     Truncated: <strong>{{ sar.raw_quantitative_evidence.subgraph_summary.truncated }}</strong></p>
  {% for table in (sar.case_file.key_tables if sar.case_file else []) %}
  <h3>{{ table.title }} ({{ table.rows|length }} of {{ table.total_rows }})</h3>
  <table>
    <tr>{% for name in table.columns %}<th>{{ name }}</th>{% endfor %}</tr>
    {% for row in table.rows %}
    <tr>{% for cell in row %}<td>{{ cell }}</td>{% endfor %}</tr>
    {% endfor %}
  </table>
  {% endfor %}

  <h2>7. Calibrated Risk Score, Tier &amp; Probability</h2>
  <table>
    <tr><th>Risk Score (0-100)</th><td><strong>{{ sar.raw_quantitative_evidence.risk_scoring.risk_score }}</strong></td><th>Risk Tier</th><td><strong>{{ sar.raw_quantitative_evidence.risk_scoring.risk_tier.value }}</strong></td></tr>
    <tr><th>Calibrated Probability</th><td>{{ sar.raw_quantitative_evidence.risk_scoring.calibrated_probability }}</td><th>Raw Probability</th><td>{{ sar.raw_quantitative_evidence.risk_scoring.raw_probability }}</td></tr>
  </table>

  <h2>8. Risk Contributing Factors &amp; TreeSHAP Explanation</h2>
  <p>SHAP Base Value (log-odds): <strong>{{ sar.raw_quantitative_evidence.shap_explanation.shap_base_value }}</strong> |
     Graph Topology SHAP Ratio: <strong>{{ sar.raw_quantitative_evidence.shap_explanation.graph_contribution_ratio }}</strong></p>
  {% if sar.raw_quantitative_evidence.shap_explanation.anonymized_caveat %}
  <p><em>{{ sar.raw_quantitative_evidence.shap_explanation.anonymized_caveat }}</em></p>
  {% endif %}
  <table>
    <tr><th>Feature Label</th><th>Group</th><th>Observed Value</th><th>SHAP (log-odds)</th><th>Direction</th></tr>
    {% for attr in sar.raw_quantitative_evidence.shap_explanation.top_attributions %}
    <tr>
      <td>{{ attr.display_label }}</td>
      <td>{{ attr.feature_group.value }}</td>
      <td><code>{{ attr.raw_value }}</code></td>
      <td>{{ attr.shap_value }}</td>
      <td>{{ attr.direction.value }}</td>
    </tr>
    {% endfor %}
  </table>

  <h2>9. Verified Grounded Claims &amp; Evidence Citations</h2>
  <p>Grounding Status:
    {% if sar.verified_grounded_claims.grounding_verified %}
    <span class="badge-ok">VERIFIED GROUNDED</span>
    {% else %}
    <span class="badge-warn">GROUNDING WARNINGS</span>
    {% endif %}
  </p>
  {% if sar.case_file %}
  <p>Checked again at export: <strong>{{ 'passed' if sar.case_file.export_check.passed else 'NOT passed' }}</strong></p>
  {% endif %}
  {% if sar.verified_grounded_claims.grounding_warnings %}
  <ul>{% for warning in sar.verified_grounded_claims.grounding_warnings %}<li>{{ warning }}</li>{% endfor %}</ul>
  {% endif %}
  <table>
    <tr><th>Claim ID</th><th>Section</th><th>Statement</th><th>Citation (Entity | Source Path | Expected)</th></tr>
    {% for c in (sar.verified_grounded_claims.summary_claims + sar.verified_grounded_claims.typology_claims + sar.verified_grounded_claims.next_step_claims) %}
    <tr>
      <td><code>{{ c.claim_id }}</code></td>
      <td>{{ c.section }}</td>
      <td>{{ c.rendered_statement }}</td>
      <td>{% for r in c.evidence_refs %}<code>{{ r.record_id }}</code> | <code>{{ r.source_path }}</code> = <code>{{ r.expected_value }}</code><br/>{% endfor %}</td>
    </tr>
    {% endfor %}
  </table>

  <h2>10. Compiled Multi-Agent Narrative (Separated from Raw Quantitative Facts)</h2>
  <div class="callout">
    <p><strong>Executive Summary:</strong> {{ sar.compiled_agent_narrative.executive_summary }}</p>
    <p><strong>Typology Mapping:</strong></p>
    <ul>
      {% for t in sar.compiled_agent_narrative.typology_mapping %}
      <li><strong>{{ t.typology_id }}</strong> ({{ t.typology_label }}): {{ t.rationale }}</li>
      {% endfor %}
    </ul>
    <p><strong>Recommended Next Steps:</strong></p>
    <ul>
      {% for s in sar.compiled_agent_narrative.recommended_next_steps %}
      <li><strong>{{ s.action_code }}</strong>: {{ s.instruction }}</li>
      {% endfor %}
    </ul>
    <p><strong>Benign Alternative Hypotheses Considered:</strong> {{ sar.compiled_agent_narrative.benign_alternatives|join('; ') }}</p>
  </div>
  {% if sar.compiled_agent_narrative.agent_trace_steps %}
  <h3>Agent steps</h3>
  <table>
    <tr><th>Step</th><th>Agent</th><th>Attempt</th><th>Mode</th><th>Provider</th><th>Model</th></tr>
    {% for step in sar.compiled_agent_narrative.agent_trace_steps %}
    <tr><td>{{ step.step_order }}</td><td>{{ step.agent_name }}</td><td>{{ step.iteration }}</td><td>{{ step.mode }}</td><td>{{ step.provider }}</td><td>{{ step.model }}</td></tr>
    {% endfor %}
  </table>
  {% endif %}

  <h2>11. Analyst Review Status &amp; Incomplete Fields</h2>
  <table>
    <tr><th>Analyst Disposition</th><td><strong>{{ sar.analyst_review.analyst_disposition }}</strong></td><th>Review Complete</th><td>{{ sar.analyst_review.review_complete }}</td></tr>
    <tr><th>Analyst Notes</th><td colspan="3">{{ sar.analyst_review.analyst_notes }}</td></tr>
    <tr><th>Incomplete Fields</th><td colspan="3">{{ sar.analyst_review.incomplete_fields|join('; ') or 'None' }}</td></tr>
  </table>
  {% if sar.case_file %}
  <h3>Information that the dataset does not contain</h3>
  <ul>{% for item in sar.case_file.information_not_in_dataset %}<li>{{ item }}</li>{% endfor %}</ul>
  <h3>Analyst checklist</h3>
  <ul>{% for item in sar.case_file.review_checklist %}<li>[ ] {{ item }}</li>{% endfor %}</ul>
  {% endif %}
  {% if sar.quality_rubric %}
  <h3>Report quality ({{ sar.quality_rubric.rubric_score }} of {{ sar.quality_rubric.max_score }})</h3>
  <table>
    <tr><th>Criterion</th><th>Result</th></tr>
    {% for name, passed in quality_rows %}
    <tr><td>{{ name }}</td><td>{{ passed }}</td></tr>
    {% endfor %}
  </table>
  {% endif %}

  <h2>12. Investigation Limitations &amp; Mandatory Non-Proof Disclaimers</h2>
  <div class="disclaimer">
    <p><strong>Dataset Proxy Caveat:</strong> {{ sar.disclaimers_and_limitations.dataset_proxy_disclaimer }}</p>
    <p><strong>Graph Heuristic Caveat:</strong> {{ sar.disclaimers_and_limitations.pattern_heuristic_disclaimer }}</p>
    <p><strong>Limitations &amp; Uncertainty:</strong> {{ sar.disclaimers_and_limitations.investigation_limitations }}</p>
    <p><strong>Legal Caveat:</strong> {{ sar.disclaimers_and_limitations.legal_non_proof_caveat }}</p>
  </div>
</body>
</html>
"""


_QUALITY_CRITERIA = {
    "cites_focal_record_and_score": "Cites the focal record and its score",
    "separates_raw_evidence_from_narrative": "Separates raw evidence from narrative",
    "includes_benign_alternatives": "Includes benign alternatives",
    "includes_mandatory_non_proof_disclaimer": "Includes the non-proof disclaimer",
    "zero_ground_truth_leakage": "Contains no ground-truth label",
    "verifier_grounding_passed": "Passed verification",
}


def _quality_rows(sar: StructuredSarReport) -> list[tuple[str, str]]:
    if sar.quality_rubric is None:
        return []
    return [
        (name, "Yes" if getattr(sar.quality_rubric, field) else "No")
        for field, name in _QUALITY_CRITERIA.items()
    ]


def render_sar_html(sar: StructuredSarReport) -> str:
    """Render XSS-escaped, self-contained HTML SAR report via Jinja2 autoescape."""
    template = _JINJA_ENV.from_string(_HTML_TEMPLATE_STR)
    return template.render(sar=sar, quality_rows=_quality_rows(sar))


def _pdf_safe_text(value: Any, *, wrap_long_tokens: int = 60) -> str:
    """Normalize text safely to Latin-1 for core PDF fonts without breaking long IDs."""
    text = str(value)
    replacements = {
        "\u2192": "->",
        "\u2264": "<=",
        "\u2265": ">=",
        "\u2014": "--",
        "\u2013": "-",
        "\u2026": "...",
        "\u00a0": " ",
    }
    for src, dst in replacements.items():
        text = text.replace(src, dst)
    # Break ultra-long unbroken identifiers line-by-line so fpdf2 multi_cell never overflows page width
    wrapped_lines: list[str] = []
    for raw_line in text.splitlines() or [""]:
        words: list[str] = []
        for token in raw_line.split(" "):
            if len(token) > wrap_long_tokens:
                words.extend(
                    textwrap.wrap(
                        token,
                        width=wrap_long_tokens,
                        break_long_words=True,
                        break_on_hyphens=False,
                    )
                )
            else:
                words.append(token)
        wrapped_lines.append(" ".join(words))
    joined = "\n".join(wrapped_lines)
    return joined.encode("latin-1", errors="replace").decode("latin-1")


class _SarPdfDocument(FPDF):
    def header(self) -> None:
        self.set_x(self.l_margin)
        self.set_font("helvetica", "B", 9)
        self.cell(self.epw, 6, "AML Investigation Platform - Structured SAR Export", new_x="LMARGIN", new_y="NEXT")
        self.ln(1)

    def footer(self) -> None:
        self.set_y(-12)
        self.set_x(self.l_margin)
        self.set_font("helvetica", "I", 8)
        self.cell(self.epw, 8, f"Page {self.page_no()}/{{nb}}", align="C")


def render_sar_pdf(sar: StructuredSarReport) -> bytes:
    """Render pure-Python Windows-compatible PDF bytes using fpdf2 covering all 12 SAR sections."""
    pdf = _SarPdfDocument()
    pdf.set_auto_page_break(auto=True, margin=15)
    pdf.alias_nb_pages()
    pdf.add_page()

    def add_heading(title: str) -> None:
        pdf.ln(2)
        pdf.set_x(pdf.l_margin)
        pdf.set_font("helvetica", "B", 11)
        pdf.set_fill_color(241, 245, 249)
        pdf.cell(pdf.epw, 7, _pdf_safe_text(title), fill=True, new_x="LMARGIN", new_y="NEXT")
        pdf.ln(1)

    def add_line(label: str, value: Any) -> None:
        pdf.set_x(pdf.l_margin)
        pdf.set_font("helvetica", "", 9)
        line_text = f"{label}: {value}"
        pdf.multi_cell(pdf.epw, 5, _pdf_safe_text(line_text), align="L", new_x="LMARGIN", new_y="NEXT")

    def add_subheading(title: str) -> None:
        pdf.ln(1)
        pdf.set_x(pdf.l_margin)
        pdf.set_font("helvetica", "B", 9)
        pdf.cell(pdf.epw, 5, _pdf_safe_text(title), new_x="LMARGIN", new_y="NEXT")

    def add_text(text: str) -> None:
        pdf.set_x(pdf.l_margin)
        pdf.set_font("helvetica", "", 9)
        pdf.multi_cell(pdf.epw, 5, _pdf_safe_text(text), align="L", new_x="LMARGIN", new_y="NEXT")

    def add_table(columns: list[str], rows: list[list[Any]]) -> None:
        pdf.set_x(pdf.l_margin)
        pdf.set_font("helvetica", "", 8)
        with pdf.table(text_align="LEFT", line_height=4.5, padding=0.6) as table:
            for values in [columns, *rows]:
                row = table.row()
                for value in values:
                    row.cell(_pdf_safe_text(value))
        pdf.ln(1)

    case_file = sar.case_file
    pdf.set_x(pdf.l_margin)
    pdf.set_font("helvetica", "B", 14)
    pdf.multi_cell(
        pdf.epw,
        8,
        _pdf_safe_text(f"Suspicious Activity Investigation Report ({sar.header.report_id})"),
        new_x="LMARGIN",
        new_y="NEXT",
    )
    pdf.set_x(pdf.l_margin)
    pdf.set_font("helvetica", "I", 8)
    pdf.multi_cell(
        pdf.epw,
        4.5,
        _pdf_safe_text(sar.disclaimers_and_limitations.legal_non_proof_caveat),
        new_x="LMARGIN",
        new_y="NEXT",
    )

    if case_file is not None:
        add_heading("Case Explanation")
        add_text(case_file.explanation.source_note)
        for paragraph in case_file.explanation.paragraphs:
            add_subheading(paragraph.title)
            add_text(paragraph.text)

    add_heading("1. Report ID & Investigation Date")
    add_line("Report ID", sar.header.report_id)
    add_line("Investigation ID", sar.header.investigation_id)
    add_line("Generated At (UTC)", sar.header.report_generated_at)
    add_line("Created / Updated", f"{sar.header.investigation_created_at} / {sar.header.investigation_updated_at}")
    add_line("Model Run ID / Mode / Status", f"{sar.header.model_run_id} | {sar.header.execution_mode} | {sar.header.investigation_status}")

    add_heading("2. Dataset Source & Graph Ontology")
    add_line("Dataset ID", sar.header.dataset_id.value)
    add_line("Graph Ontology", sar.header.graph_ontology.value)
    add_line(f"Temporal Index ({sar.header.temporal_unit})", sar.header.temporal_index)

    add_heading("3. Involved Account / Transaction Identifiers")
    ids = sar.raw_quantitative_evidence.identifiers
    add_line("Focal Record ID", ids.focal_record_id)
    add_line("Entity Focus", ids.entity_focus_label)
    if ids.account_ids:
        add_line("Account IDs", ", ".join(ids.account_ids))
    if ids.transaction_ids:
        add_line("Transaction IDs", ", ".join(ids.transaction_ids))
    edge_list = ids.transfer_record_ids or ids.flow_edge_ids
    if edge_list:
        add_line("Edge IDs", ", ".join(edge_list[:20]))

    add_heading("4. Suspicious Transaction / Node Details (Raw Quantitative Truth)")
    for k, v in sar.raw_quantitative_evidence.focal_entity_details.details.items():
        add_line(f"  {k}", v)

    add_heading("5. Detected Graph Patterns")
    add_line("Pattern Counts", json.dumps(sar.raw_quantitative_evidence.pattern_counts))
    if sar.raw_quantitative_evidence.detected_graph_patterns:
        for pat in sar.raw_quantitative_evidence.detected_graph_patterns:
            add_line(
                f"  {pat.pattern_type.value} (strength={pat.rule_strength})",
                f"[{pat.temporal_window}] rule={pat.detection_rule} | {pat.evidence_details}",
            )
    else:
        add_line("Findings", "No deterministic structural patterns triggered inside bounded neighborhood.")

    add_heading("6. Relevant Transaction Paths / Bounded Subgraph Summary")
    sg = sar.raw_quantitative_evidence.subgraph_summary
    add_line("Subgraph Topology", f"hop_depth={sg.hop_depth}, nodes={sg.node_count}, edges={sg.edge_count}, truncated={sg.truncated}")
    for item in case_file.key_tables if case_file is not None else []:
        add_subheading(f"{item.title} ({len(item.rows)} of {item.total_rows})")
        add_table(item.columns, item.rows)

    add_heading("7. Calibrated Risk Score, Tier & Probability")
    rs = sar.raw_quantitative_evidence.risk_scoring
    add_line("Risk Score / Tier", f"{rs.risk_score} / 100 ({rs.risk_tier.value})")
    add_line("Calibrated / Raw Probability", f"{rs.calibrated_probability} (raw={rs.raw_probability})")
    add_line("Policy Recommended Action", rs.recommended_action)

    add_heading("8. Risk Contributing Factors & TreeSHAP Explanation")
    xp = sar.raw_quantitative_evidence.shap_explanation
    add_line("SHAP Base / Graph Ratio", f"{xp.shap_base_value} log-odds | graph_contribution_ratio={xp.graph_contribution_ratio}")
    if xp.anonymized_caveat:
        add_line("Feature Semantics Note", xp.anonymized_caveat)
    for attr in xp.top_attributions[:10]:
        add_line(
            f"  {attr.display_label} [{attr.feature_group.value}]",
            f"value={attr.raw_value}, shap={attr.shap_value} ({attr.direction.value})",
        )

    add_heading("9. Verified Grounded Claims & Supporting Citations")
    vg = sar.verified_grounded_claims
    add_line("Grounding Status", "VERIFIED GROUNDED" if vg.grounding_verified else "GROUNDING WARNINGS")
    if case_file is not None:
        add_line("Checked again at export", "passed" if case_file.export_check.passed else "NOT passed")
    for warning in vg.grounding_warnings:
        add_line("  Warning", warning)
    for claim in [*vg.summary_claims, *vg.typology_claims, *vg.next_step_claims]:
        refs_str = "; ".join(f"{r.record_id}@{r.source_path}={r.expected_value}" for r in claim.evidence_refs)
        add_line(f"  [{claim.claim_id}]", f"{claim.rendered_statement} (refs: {refs_str})")

    add_heading("10. Compiled AI Narrative (Separated from Raw Quantitative Evidence)")
    nar = sar.compiled_agent_narrative
    add_line("Executive Summary", nar.executive_summary)
    for t in nar.typology_mapping:
        add_line(f"Typology [{t.typology_id}]", f"{t.typology_label}: {t.rationale}")
    for s in nar.recommended_next_steps:
        add_line(f"Next Step [{s.action_code}]", s.instruction)
    add_line("Benign Alternatives", "; ".join(nar.benign_alternatives))
    if nar.agent_trace_steps:
        add_subheading("Agent steps")
        add_table(
            ["Step", "Agent", "Attempt", "Mode", "Provider", "Model"],
            [
                [step.get(key, "not recorded") for key in ("step_order", "agent_name", "iteration", "mode", "provider", "model")]
                for step in nar.agent_trace_steps
            ],
        )

    add_heading("11. Analyst Review Status & Notes")
    ar = sar.analyst_review
    add_line("Analyst Disposition", ar.analyst_disposition)
    add_line("Analyst Notes", ar.analyst_notes)
    add_line("Review Complete / Incomplete Fields", f"{ar.review_complete} ({', '.join(ar.incomplete_fields) or 'None'})")
    if case_file is not None:
        add_subheading("Information that the dataset does not contain")
        for item in case_file.information_not_in_dataset:
            add_text(f"- {item}")
        add_subheading("Analyst checklist")
        for item in case_file.review_checklist:
            add_text(f"[ ] {item}")
    if sar.quality_rubric is not None:
        add_subheading(f"Report quality ({sar.quality_rubric.rubric_score} of {sar.quality_rubric.max_score})")
        add_table(["Criterion", "Result"], [list(row) for row in _quality_rows(sar)])

    add_heading("12. Investigation Limitations & Mandatory Non-Proof Disclaimer")
    disc = sar.disclaimers_and_limitations
    add_line("Dataset Caveat", disc.dataset_proxy_disclaimer)
    add_line("Pattern Caveat", disc.pattern_heuristic_disclaimer)
    add_line("Investigation Limitations", disc.investigation_limitations)
    add_line("Legal Non-Proof Notice", disc.legal_non_proof_caveat)

    raw_bytes = pdf.output()
    return bytes(raw_bytes)


def export_sar_to_file(
    sar: StructuredSarReport,
    output_dir: Path,
    fmt: Literal["json", "html", "pdf"],
) -> Path:
    """Persist SAR report artifact safely in JSON, HTML, or PDF format."""
    if fmt not in {"json", "html", "pdf"}:
        raise ValueError(f"Unsupported SAR export format '{fmt}'. Expected json, html, or pdf.")
    output_dir.mkdir(parents=True, exist_ok=True)
    target = output_dir / f"{sar.header.report_id}.{fmt}"
    if fmt == "json":
        target.write_bytes(render_sar_json(sar))
    elif fmt == "html":
        target.write_text(render_sar_html(sar), encoding="utf-8")
    else:
        target.write_bytes(render_sar_pdf(sar))
    return target
