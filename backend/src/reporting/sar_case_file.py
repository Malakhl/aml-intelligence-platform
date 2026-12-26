"""Build the parts of a SAR that explain the case and check it again when it is exported.

Everything here comes from the assessment, the stored investigation, or fixed text. No LLM is
called and the stored investigation is never changed.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Literal

from pydantic import Field

from agents.evidence_review import ReferenceCase, build_reference_case, review_report, with_review
from agents.narrative_template import CaseExplanation, explain_case
from agents.state import InvestigationReport
from agents.verifier import verify_investigation_report
from domain.contracts import CanonicalRiskAssessment, PaySimAccountGraphPayload, StrictBaseModel
from domain.enums import DatasetId
from graph.pattern_detector import PatternDetectionReport

MAX_TABLE_ROWS = 12

_SOURCE_NOTES = {
    "stored_investigation": "Written from the verified claims stored with this investigation.",
    "recomputed": (
        "The stored claims were not sufficient or did not pass the check, so this explanation was "
        "written from evidence computed again for the same record."
    ),
    "unavailable": "No explanation is shown because the evidence did not pass verification.",
}

_COMMON_GAPS = (
    "Customer identity and due diligence (KYC) records",
    "Source of funds and stated purpose of the activity",
    "Earlier alerts, investigations, or reports on the same parties",
)
_DATASET_GAPS = {
    DatasetId.PAYSIM: (
        "Real account holders: PaySim accounts are simulated",
        "Currency, country, and channel of the transfer",
    ),
    DatasetId.ELLIPTIC: (
        "Bitcoin amounts and wallet addresses",
        "Meaning of the anonymized features",
        "The entity that controls the transaction",
    ),
}

_CHECKS = (
    "Compare the focal record and its amounts or links with the source system.",
    "Read each reason in the case explanation and decide whether it fits the customer.",
    "Consider every benign alternative and record why it was kept or rejected.",
    "Collect the missing information listed in this report.",
)
_ACTION_CHECKS = {
    "ESCALATE_STR_REVIEW": (
        "Have a compliance officer decide whether a report to the authority is required.",
    ),
    "ENHANCED_DUE_DILIGENCE": (
        "Complete enhanced due diligence before you decide on escalation.",
    ),
    "MONITOR": ("Set a review date and the events that would reopen the case.",),
    "DISMISS_LOW_RISK": ("Confirm that no other alert exists before you close the case.",),
}


class SarExplanationParagraph(StrictBaseModel):
    title: str
    text: str


class SarExplanationEvidence(StrictBaseModel):
    """One claim that the explanation cites, with the assessment fields that prove it."""

    claim_id: str
    origin: str
    source_paths: list[str]
    value: Any


class SarCaseExplanation(StrictBaseModel):
    source: Literal["stored_investigation", "recomputed", "unavailable"]
    source_note: str
    paragraphs: list[SarExplanationParagraph] = Field(default_factory=list)
    evidence: list[SarExplanationEvidence] = Field(default_factory=list)


class SarExportCheck(StrictBaseModel):
    """Result of checking the stored report again, against evidence computed at export time."""

    passed: bool
    stored_as_verified: bool
    issues: list[str] = Field(default_factory=list)


class SarKeyTable(StrictBaseModel):
    title: str
    columns: list[str]
    rows: list[list[str]]
    total_rows: int


class SarCaseFile(StrictBaseModel):
    """Explanation, export check, key network rows, and what the analyst still has to do."""

    explanation: SarCaseExplanation
    export_check: SarExportCheck
    key_tables: list[SarKeyTable]
    information_not_in_dataset: list[str]
    review_checklist: list[str]


def _check_again(
    report: InvestigationReport,
    investigation: Mapping[str, Any],
    assessment: CanonicalRiskAssessment,
    pattern_report: PatternDetectionReport,
    typology_rules: dict[str, Any],
    reference: ReferenceCase,
) -> SarExportCheck:
    verification = verify_investigation_report(report, assessment, pattern_report, typology_rules)
    verification = with_review(
        verification, review_report(report.model_dump(mode="json"), reference)
    )
    issues = list(verification.warnings)
    if not verification.passed and not issues:
        issues.append("The stored report did not pass verification.")
    expected = reference.report["recommended_next_steps"][0]["action_code"]
    stored = {
        str(investigation.get("recommended_action") or expected),
        *(step.action_code for step in report.recommended_next_steps),
    }
    for action in sorted(stored - {expected}):
        issues.append(f"[ACTION_MISMATCH] The report says {action}; the policy gives {expected}.")
    if str(investigation.get("record_id") or assessment.record_id) != assessment.record_id:
        issues.append("[RECORD_MISMATCH] The investigation belongs to another record.")
    return SarExportCheck(
        passed=not issues and verification.passed,
        stored_as_verified=bool(investigation.get("grounding_verified", False)),
        issues=issues,
    )


def _explain(
    report: InvestigationReport,
    investigation: Mapping[str, Any],
    reference: ReferenceCase,
    stored_is_usable: bool,
    **case: Any,
) -> SarCaseExplanation:
    investigation_id = str(investigation["investigation_id"])
    computed = [
        {
            "investigation_id": investigation_id,
            "agent_name": agent_name,
            "iteration": 1,
            "output_payload": reference.findings[key],
        }
        for agent_name, key in (
            ("triage_agent", "triage_findings"),
            ("explainability_agent", "explainability_report"),
        )
    ]

    def attempt(source_report: Any, traces: Any) -> CaseExplanation | None:
        try:
            return explain_case(
                investigation_id=investigation_id, report=source_report, traces=traces, **case
            )
        except (ValueError, KeyError, TypeError):
            return None

    source: Literal["stored_investigation", "recomputed"] = "recomputed"
    result = attempt(reference.report, computed)
    if stored_is_usable:
        # Investigations that have not been saved yet have traces without an investigation_id.
        traces = [
            {"investigation_id": investigation_id, **trace}
            for trace in investigation.get("traces") or []
        ]
        stored = attempt(report, traces)
        # Stored claims may be true and still leave something out. Then the complete one is used.
        if stored and (result is None or stored.paragraphs() == result.paragraphs()):
            source, result = "stored_investigation", stored
    if result is None:
        return SarCaseExplanation(source="unavailable", source_note=_SOURCE_NOTES["unavailable"])
    return SarCaseExplanation(
        source=source,
        source_note=_SOURCE_NOTES[source],
        paragraphs=[
            SarExplanationParagraph(title=title, text=text) for title, text in result.paragraphs()
        ],
        evidence=[
            SarExplanationEvidence(
                claim_id=item.claim_id,
                origin=item.origin if source == "stored_investigation" else "recomputed",
                source_paths=list(item.source_paths),
                value=item.value,
            )
            for item in result.evidence
        ],
    )


def _table(title: str, columns: list[str], rows: list[list[str]]) -> SarKeyTable:
    return SarKeyTable(
        title=title, columns=columns, rows=rows[:MAX_TABLE_ROWS], total_rows=len(rows)
    )


def _key_tables(assessment: CanonicalRiskAssessment) -> list[SarKeyTable]:
    """The focal record comes first, then what is linked to it, then the largest of the rest."""
    graph, focal_id = assessment.subgraph, assessment.record_id
    if isinstance(graph, PaySimAccountGraphPayload):
        focal = next((edge for edge in graph.edges if edge.record_id == focal_id), None)
        parties = {focal.source_account, focal.target_account} if focal else set()
        edges = sorted(
            graph.edges,
            key=lambda e: (
                e.record_id != focal_id,
                not parties & {e.source_account, e.target_account},
                -e.amount,
                e.record_id,
            ),
        )
        nodes = sorted(
            graph.nodes,
            key=lambda n: (
                n.account_id not in parties,
                -(n.total_sent_window + n.total_received_window),
                n.account_id,
            ),
        )
        return [
            _table(
                "Key transfers",
                ["Step", "From", "To", "Type", "Amount", "Role"],
                [
                    [
                        str(e.step),
                        e.source_account,
                        e.target_account,
                        e.tx_type.value,
                        f"{e.amount:,.2f}",
                        "Focal" if e.record_id == focal_id else "Context",
                    ]
                    for e in edges
                ],
            ),
            _table(
                "Key accounts",
                [
                    "Account",
                    "Earlier transfers in",
                    "Earlier transfers out",
                    "Earlier total received",
                    "Earlier total sent",
                ],
                [
                    [
                        n.account_id,
                        str(n.in_degree_window),
                        str(n.out_degree_window),
                        f"{n.total_received_window:,.2f}",
                        f"{n.total_sent_window:,.2f}",
                    ]
                    for n in nodes
                ],
            ),
        ]
    links = sorted(
        graph.edges,
        key=lambda e: (focal_id not in (e.source_tx_id, e.target_tx_id), e.edge_id),
    )
    transactions = sorted(
        graph.nodes, key=lambda n: (n.tx_id != focal_id, -n.local_pagerank, n.tx_id)
    )
    return [
        _table(
            "Key payment-flow links",
            ["From transaction", "To transaction", "From time step", "To time step"],
            [
                [e.source_tx_id, e.target_tx_id, str(e.source_time_step), str(e.target_time_step)]
                for e in links
            ],
        ),
        _table(
            "Key transactions",
            ["Transaction", "Time step", "Links in", "Links out", "Local PageRank", "Role"],
            [
                [
                    n.tx_id,
                    str(n.time_step),
                    str(n.in_degree),
                    str(n.out_degree),
                    f"{n.local_pagerank:.6f}",
                    "Focal" if n.tx_id == focal_id else "Context",
                ]
                for n in transactions
            ],
        ),
    ]


def build_case_file(
    *,
    investigation: Mapping[str, Any],
    report: InvestigationReport,
    assessment: CanonicalRiskAssessment,
    pattern_report: PatternDetectionReport,
    typology_rules: dict[str, Any],
    risk_tiers: Mapping[str, Any],
) -> SarCaseFile:
    reference = build_reference_case(assessment, pattern_report, typology_rules)
    check = _check_again(
        report, investigation, assessment, pattern_report, typology_rules, reference
    )
    action = reference.report["recommended_next_steps"][0]["action_code"]
    return SarCaseFile(
        explanation=_explain(
            report,
            investigation,
            reference,
            check.passed,
            assessment=assessment,
            pattern_report=pattern_report,
            typology_rules=typology_rules,
            risk_tiers=risk_tiers,
        ),
        export_check=check,
        key_tables=_key_tables(assessment),
        information_not_in_dataset=[*_COMMON_GAPS, *_DATASET_GAPS[assessment.dataset_id]],
        review_checklist=[*_CHECKS, *_ACTION_CHECKS[action]],
    )
