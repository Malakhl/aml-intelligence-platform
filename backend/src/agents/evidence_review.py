"""Find what `verifier.py` cannot see: evidence an LLM left out, and free text it made up.

`verifier.py` proves that every statement in a report is true. It does not prove that the report is
complete, and it does not check fields without claims, such as the benign alternatives. This module
compares the output of the agents with the evidence that the code computes for the same case. The
result has the same form as a verifier result, so it goes through the same retry loop.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from agents.state import VerificationDiagnostic, VerificationResult
from domain.contracts import CanonicalRiskAssessment
from graph.pattern_detector import PatternDetectionReport

MISSING_EVIDENCE = "MISSING_REQUIRED_EVIDENCE"
UNSUPPORTED_TEXT = "UNSUPPORTED_FREE_TEXT"

_CLAIM_LISTS = ("summary_claims", "typology_claims", "next_step_claims")
# State key and claim prefix of each evidence agent. The prefix sends a retry to the right agent.
_AGENTS = {
    "triage_findings": "tr_",
    "explainability_report": "ex_",
    "compliance_assessment": "cp_",
}


@dataclass(frozen=True)
class ReferenceCase:
    """What the agents should report for one case, computed without an LLM."""

    findings: dict[str, dict[str, Any]]
    report: dict[str, Any]
    extra_claims: list[dict[str, Any]]


def build_reference_case(
    assessment: CanonicalRiskAssessment,
    pattern_report: PatternDetectionReport,
    typology_rules: dict[str, Any],
) -> ReferenceCase:
    # Imported here because the Supervisor node uses this module.
    from agents.nodes.compliance_agent import build_deterministic_compliance_payload
    from agents.nodes.explainability_agent import build_deterministic_explainability_payload
    from agents.nodes.supervisor_narrator_agent import compile_report
    from agents.nodes.triage_agent import build_deterministic_triage_payload

    findings = {
        "triage_findings": build_deterministic_triage_payload(assessment, pattern_report),
        "explainability_report": build_deterministic_explainability_payload(assessment),
        "compliance_assessment": build_deterministic_compliance_payload(
            assessment, pattern_report, typology_rules
        ),
    }
    state: Any = {"assessment": assessment, "pattern_report": pattern_report, **findings}
    report, extra_claims = compile_report(state)
    return ReferenceCase(findings, report, extra_claims)


def _plain(value: Any) -> Any:
    """Ignore differences in spacing only."""
    return " ".join(value.split()) if isinstance(value, str) else value


def _fact(claim: Mapping[str, Any]) -> tuple[Any, ...]:
    prop = claim.get("proposition") or {}
    return prop.get("subject_id"), prop.get("predicate"), prop.get("attribute_key")


def _missing(
    found: list[Mapping[str, Any]], expected: list[Mapping[str, Any]], where: str
) -> list[VerificationDiagnostic]:
    known = {_fact(claim) for claim in found}
    return [
        VerificationDiagnostic(
            code=MISSING_EVIDENCE,
            message=f"{where} leaves out verified evidence '{claim['claim_id']}'.",
            claim_id=str(claim["claim_id"]),
        )
        for claim in expected
        if _fact(claim) not in known
    ]


def _is_supported(key: str, value: Any, expected: Any) -> bool:
    if key == "benign_alternatives":  # An agent may choose among the approved hypotheses.
        approved = {_plain(item) for item in expected}
        return bool(value) and {_plain(item) for item in value} <= approved
    if key == "matched_typologies":
        value, expected = (
            [(item["typology_id"], item["typology_label"]) for item in items]
            for items in (value, expected)
        )
        return sorted(value) == sorted(expected)
    return _plain(value) == _plain(expected)


def review_findings(
    findings: Mapping[str, Mapping[str, Any] | None], reference: ReferenceCase
) -> list[VerificationDiagnostic]:
    """Check the output of the three evidence agents."""
    issues: list[VerificationDiagnostic] = []
    for agent, prefix in _AGENTS.items():
        found, expected = findings.get(agent) or {}, reference.findings[agent]
        issues += _missing(list(found.get("claims") or []), expected["claims"], agent)
        for key, value in expected.items():
            if key != "claims" and not _is_supported(key, found.get(key), value):
                issues.append(
                    VerificationDiagnostic(
                        code=UNSUPPORTED_TEXT,
                        message=f"{agent}.{key} is not supported by the evidence of this case.",
                        claim_id=f"{prefix}{key}",
                    )
                )
    return issues


def review_report(
    report: Mapping[str, Any], reference: ReferenceCase
) -> list[VerificationDiagnostic]:
    """Check a complete report, whoever wrote it."""
    issues: list[VerificationDiagnostic] = []
    for key in _CLAIM_LISTS:
        issues += _missing(list(report.get(key) or []), reference.report[key], key)
    for key in ("limitations_and_uncertainty", "benign_alternatives", "pattern_summary"):
        if not _is_supported(key, report.get(key), reference.report[key]):
            issues.append(
                VerificationDiagnostic(
                    code=UNSUPPORTED_TEXT,
                    message=f"{key} is not supported by the evidence of this case.",
                )
            )
    return issues


def with_review(
    verification: VerificationResult, issues: list[VerificationDiagnostic]
) -> VerificationResult:
    """Add review issues to a verifier result. A failed verifier result can never pass."""
    if not issues:
        return verification
    return verification.model_copy(
        update={
            "passed": False,
            "warnings": [*verification.warnings, *(f"[{i.code}] {i.message}" for i in issues)],
            "diagnostics": [*verification.diagnostics, *issues],
        }
    )
