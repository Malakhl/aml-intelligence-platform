"""Typed shared contracts, allowlisted predicates, and LangGraph state for Phase 05 agents."""

from __future__ import annotations

import operator
from typing import Annotated, Any, Literal, NotRequired, TypedDict

from pydantic import Field, model_validator

from domain.contracts import CanonicalRiskAssessment, StrictBaseModel
from domain.enums import DatasetId, GraphOntology
from graph.pattern_detector import PatternDetectionReport

CANONICAL_AGENT_NAMES: tuple[str, ...] = (
    "triage_agent",
    "explainability_agent",
    "compliance_agent",
    "supervisor_narrator_agent",
)

AgentName = Literal[
    "triage_agent",
    "explainability_agent",
    "compliance_agent",
    "supervisor_narrator_agent",
]

PredicateName = Literal[
    "HAS_RISK_SCORE",
    "HAS_CALIBRATED_PROBABILITY",
    "HAS_RISK_TIER",
    "HAS_TEMPORAL_INDEX",
    "HAS_GRAPH_CONTRIBUTION_RATIO",
    "HAS_SHAP_BASE_VALUE",
    "HAS_SHAP_ATTRIBUTION",
    "HAS_FEATURE_RAW_VALUE",
    "ACCOUNT_HAS_PREFIX",
    "ACCOUNT_HAS_IN_DEGREE",
    "ACCOUNT_HAS_OUT_DEGREE",
    "ACCOUNT_HAS_TOTAL_SENT",
    "ACCOUNT_HAS_TOTAL_RECEIVED",
    "TRANSFER_HAS_TYPE",
    "TRANSFER_HAS_AMOUNT",
    "TRANSFER_OCCURRED_AT_STEP",
    "TX_HAS_IN_DEGREE",
    "TX_HAS_OUT_DEGREE",
    "TX_HAS_LOCAL_PAGERANK",
    "TX_AT_TIMESTEP",
    "EDGE_IS_CROSS_STEP",
    "DETECTED_GRAPH_PATTERN",
    "PATTERN_HAS_RULE_STRENGTH",
    "MATCHES_TYPOLOGY_RULE",
    "RECOMMENDS_DISPOSITION",
]

OperatorName = Literal["==", "!=", ">=", "<=", ">", "<", "in"]
ActionCode = Literal["DISMISS_LOW_RISK", "MONITOR", "ENHANCED_DUE_DILIGENCE", "ESCALATE_STR_REVIEW"]
ReportSection = Literal["executive_summary", "typology_mapping", "recommended_next_steps"]
ClaimSection = Literal["executive_summary", "typology_mapping", "recommended_next_steps", "triage", "explainability"]


class EvidenceReference(StrictBaseModel):
    """Entity-bound reference resolving to an exact field inside assessment or pattern_report."""

    record_id: str = Field(min_length=1)
    source_path: str = Field(min_length=1)
    expected_value: float | int | str | bool


class StructuredProposition(StrictBaseModel):
    """Typed, allowlisted quantitative or structural assertion backed by EvidenceReferences."""

    subject_id: str = Field(min_length=1)
    predicate: PredicateName
    operator: OperatorName
    value: float | int | str | bool | list[str]
    unit: str | None = None
    attribute_key: str | None = None


class GroundedClaim(StrictBaseModel):
    """Single traceable claim pairing a typed proposition with entity-bound evidence and template text."""

    claim_id: str = Field(min_length=1)
    section: ClaimSection
    proposition: StructuredProposition
    evidence_refs: list[EvidenceReference] = Field(min_length=1)
    rendered_statement: str = Field(min_length=5)


class SentenceClaimBinding(StrictBaseModel):
    """1-to-1 binding connecting each narrative sentence to verified GroundedClaim identifiers."""

    section: ReportSection
    sentence_index: int = Field(ge=0)
    text: str = Field(min_length=5)
    supporting_claim_ids: list[str] = Field(min_length=1)


class TypologyMappingItem(StrictBaseModel):
    """AML typology rule mapping item referencing configured rules and verified claims."""

    typology_id: str = Field(min_length=1)
    typology_label: str = Field(min_length=1)
    rationale: str = Field(min_length=5)
    supporting_claim_ids: list[str] = Field(min_length=1)


class RecommendedStepItem(StrictBaseModel):
    """Compliance disposition recommendation bound to verified claims."""

    action_code: ActionCode
    instruction: str = Field(min_length=5)
    supporting_claim_ids: list[str] = Field(min_length=1)


class TriageFindings(StrictBaseModel):
    """Structured output of Agent 1 (`triage_agent`)."""

    dataset_id: DatasetId
    graph_ontology: GraphOntology
    focal_record_id: str = Field(min_length=1)
    structural_summary: str = Field(min_length=5)
    detected_pattern_types: list[str]
    pattern_disclaimer: str = Field(min_length=10)
    claims: list[GroundedClaim] = Field(min_length=1)

    @model_validator(mode="after")
    def enforce_ontology_alignment(self) -> TriageFindings:
        if self.dataset_id == DatasetId.PAYSIM and self.graph_ontology != GraphOntology.ACCOUNT_TRANSFER_NETWORK:
            raise ValueError("PaySim TriageFindings must use account_transfer_network.")
        if self.dataset_id == DatasetId.ELLIPTIC and self.graph_ontology != GraphOntology.TRANSACTION_DEPENDENCY_GRAPH:
            raise ValueError("Elliptic TriageFindings must use transaction_dependency_graph.")
        return self


class ExplainabilityReport(StrictBaseModel):
    """Structured output of Agent 2 (`explainability_agent`)."""

    dataset_id: DatasetId
    focal_record_id: str = Field(min_length=1)
    anonymized_feature_dominant: bool
    anonymized_feature_share: float = Field(ge=0.0, le=1.0)
    topology_feature_share: float = Field(ge=0.0, le=1.0)
    attribution_share_scope: Literal["top_k_attributions"] = "top_k_attributions"
    all_feature_graph_contribution_ratio: float = Field(default=0.0, ge=0.0, le=1.0)
    explanation_notes: str = Field(min_length=5)
    claims: list[GroundedClaim] = Field(min_length=1)


class ComplianceAssessment(StrictBaseModel):
    """Structured output of Agent 3 (`compliance_agent`)."""

    dataset_id: DatasetId
    focal_record_id: str = Field(min_length=1)
    matched_typologies: list[TypologyMappingItem] = Field(min_length=1)
    recommended_action: ActionCode
    benign_alternatives: list[str] = Field(min_length=1)
    proxy_label_disclaimer: str = Field(min_length=10)
    claims: list[GroundedClaim] = Field(min_length=1)


class VerificationDiagnostic(StrictBaseModel):
    """Single deterministic check result emitted by `verifier.py`."""

    code: str = Field(min_length=1)
    message: str = Field(min_length=1)
    claim_id: str | None = None
    severity: Literal["ERROR", "WARNING"] = "ERROR"


class VerificationResult(StrictBaseModel):
    """Complete deterministic verification outcome for an InvestigationReport."""

    passed: bool
    warnings: list[str]
    diagnostics: list[VerificationDiagnostic]
    verified_claim_ids: list[str]


class InvestigationReport(StrictBaseModel):
    """Final closed-world grounded report synthesized by Agent 4 (`supervisor_narrator_agent`)."""

    executive_summary: str = Field(min_length=5)
    summary_claims: list[GroundedClaim] = Field(min_length=1)
    typology_mapping: list[TypologyMappingItem] = Field(min_length=1)
    typology_claims: list[GroundedClaim] = Field(min_length=1)
    recommended_next_steps: list[RecommendedStepItem] = Field(min_length=1)
    next_step_claims: list[GroundedClaim] = Field(min_length=1)
    sentence_bindings: list[SentenceClaimBinding] = Field(min_length=1)
    limitations_and_uncertainty: str = Field(min_length=10)
    benign_alternatives: list[str] = Field(min_length=1)
    pattern_summary: dict[str, int]


class InvestigationState(TypedDict):
    """Shared typed LangGraph state (zero ground-truth labels anywhere)."""

    investigation_id: str
    dataset_id: str
    record_id: str
    model_run_id: str
    execution_mode: str
    assessment: CanonicalRiskAssessment
    pattern_report: PatternDetectionReport
    typology_rules: dict[str, Any]
    triage_findings: dict[str, Any] | None
    explainability_report: dict[str, Any] | None
    compliance_assessment: dict[str, Any] | None
    final_report: dict[str, Any] | None
    verification_result: dict[str, Any] | None
    narrative: NotRequired[dict[str, Any] | None]
    grounding_passed: bool
    grounding_warnings: list[str]
    retry_count: int
    revision_feedback: str | None
    revision_feedback_target: str | None
    retry_target: str | None
    retry_pending: bool
    reflection_trace: Annotated[list[dict[str, Any]], operator.add]
    traces: Annotated[list[dict[str, Any]], operator.add]
