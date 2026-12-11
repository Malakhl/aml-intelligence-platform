"""Binary (0/1) SAR quality rubric evaluator eliminating central-tendency and position bias (Chapter 1)."""

from __future__ import annotations

import json
import math
from typing import Any, Literal

from pydantic import Field, model_validator

from agents.providers.base import BaseLLMProvider
from agents.state import InvestigationReport
from agents.verifier import (
    _FORBIDDEN_GROUND_TRUTH_PATTERNS,
    verify_investigation_report,
)
from domain.contracts import CanonicalRiskAssessment, StrictBaseModel
from graph.pattern_detector import PatternDetectionReport

BinaryCriterion = Literal[0, 1]

_FORBIDDEN_DICT_KEYS: frozenset[str] = frozenset(
    {"isFraud", "isFlaggedFraud", "proxy_ground_truth", "class", "raw_class"}
)


class SarQualityRubric(StrictBaseModel):
    """Pydantic v2 Binary 0/1 SAR evaluation rubric with deterministic Python score aggregation."""

    cites_focal_record_and_score: BinaryCriterion
    separates_raw_evidence_from_narrative: BinaryCriterion
    includes_benign_alternatives: BinaryCriterion
    includes_mandatory_non_proof_disclaimer: BinaryCriterion
    zero_ground_truth_leakage: BinaryCriterion
    verifier_grounding_passed: BinaryCriterion
    rubric_score: int = Field(default=0, ge=0, le=6)
    max_score: Literal[6] = 6
    evaluation_mode: Literal["deterministic_rubric", "llm_judge_rubric"] = "deterministic_rubric"
    criterion_notes: dict[str, str] = Field(default_factory=dict)

    @model_validator(mode="after")
    def compute_verified_sum(self) -> SarQualityRubric:
        """Guarantee `rubric_score` is always the exact integer sum computed in Python."""
        computed = (
            int(self.cites_focal_record_and_score)
            + int(self.separates_raw_evidence_from_narrative)
            + int(self.includes_benign_alternatives)
            + int(self.includes_mandatory_non_proof_disclaimer)
            + int(self.zero_ground_truth_leakage)
            + int(self.verifier_grounding_passed)
        )
        self.rubric_score = computed
        return self


class _LlmBinaryJudgement(StrictBaseModel):
    """Strict 0/1 structured schema for optional LLM-as-a-Judge rubric scoring."""

    cites_focal_record_and_score: BinaryCriterion
    separates_raw_evidence_from_narrative: BinaryCriterion
    includes_benign_alternatives: BinaryCriterion
    includes_mandatory_non_proof_disclaimer: BinaryCriterion
    zero_ground_truth_leakage: BinaryCriterion
    verifier_grounding_passed: BinaryCriterion
    criterion_notes: dict[str, str] = Field(default_factory=dict)


def _contains_forbidden_keys(payload: Any) -> bool:
    if isinstance(payload, dict):
        for k, v in payload.items():
            if str(k) in _FORBIDDEN_DICT_KEYS or _contains_forbidden_keys(v):
                return True
    elif isinstance(payload, list):
        for item in payload:
            if _contains_forbidden_keys(item):
                return True
    return False


def _collect_strings(payload: Any, out: list[str]) -> None:
    if isinstance(payload, str):
        out.append(payload)
    elif isinstance(payload, dict):
        for v in payload.values():
            _collect_strings(v, out)
    elif isinstance(payload, list):
        for item in payload:
            _collect_strings(item, out)


def evaluate_sar_rubric(
    *,
    report: InvestigationReport | dict[str, Any],
    assessment: CanonicalRiskAssessment,
    pattern_report: PatternDetectionReport,
    typology_rules: dict[str, Any],
    grounding_verified: bool | None = None,
    sar_packet: Any | None = None,
    extra_claims: list[Any] | None = None,
) -> SarQualityRubric:
    """Deterministically evaluate a compiled investigation / SAR packet on 6 binary (0/1) criteria."""
    raw_report = report.model_dump(mode="python") if isinstance(report, InvestigationReport) else dict(report)
    sar_dict = sar_packet.model_dump(mode="python") if hasattr(sar_packet, "model_dump") else (
        dict(sar_packet) if isinstance(sar_packet, dict) else None
    )

    rid = assessment.record_id
    score_val = float(assessment.risk_score)
    summary_text = str(raw_report.get("executive_summary") or "")
    summary_claims = list(raw_report.get("summary_claims") or [])
    typology_claims = list(raw_report.get("typology_claims") or [])
    next_step_claims = list(raw_report.get("next_step_claims") or [])
    bindings = list(raw_report.get("sentence_bindings") or [])

    # 1. Cites focal record & score accurately
    has_focal_id = rid in summary_text or any(
        str(c.get("proposition", {}).get("subject_id")) == rid for c in summary_claims
    )
    has_score_claim = any(
        c.get("proposition", {}).get("predicate") == "HAS_RISK_SCORE"
        and isinstance(c.get("proposition", {}).get("value"), (int, float))
        and math.isfinite(float(c["proposition"]["value"]))
        and abs(float(c["proposition"]["value"]) - score_val) <= 1e-2
        for c in summary_claims
    )
    c1: BinaryCriterion = 1 if (has_focal_id and has_score_claim) else 0

    # 2. Separates raw evidence / typed propositions from compiled narrative
    if sar_dict is not None:
        has_separated_sections = bool(
            isinstance(sar_dict.get("raw_quantitative_evidence"), dict)
            and isinstance(sar_dict.get("verified_grounded_claims"), dict)
            and isinstance(sar_dict.get("compiled_agent_narrative"), dict)
            and "identifiers" in sar_dict["raw_quantitative_evidence"]
            and "executive_summary" in sar_dict["compiled_agent_narrative"]
        )
    else:
        has_separated_sections = bool(
            summary_claims and (typology_claims or next_step_claims) and bindings and bool(summary_text.strip())
        )
    c2: BinaryCriterion = 1 if has_separated_sections else 0

    # 3. Includes >= 1 plausible non-empty benign alternative hypothesis
    benign = [str(b).strip() for b in (raw_report.get("benign_alternatives") or []) if str(b).strip()]
    c3: BinaryCriterion = 1 if any(len(b) >= 10 for b in benign) else 0

    # 4. Includes mandatory non-proof / proxy-label caveats
    limits_text = " ".join(str(raw_report.get("limitations_and_uncertainty") or "").lower().split())
    if sar_dict is not None:
        disclaimers = sar_dict.get("disclaimers_and_limitations") or {}
        limits_text = " ".join(
            [
                limits_text,
                str(disclaimers.get("dataset_proxy_disclaimer") or "").lower(),
                str(disclaimers.get("legal_non_proof_caveat") or "").lower(),
            ]
        )
    has_dataset_caveat = " ".join(assessment.label_semantics_disclaimer.lower().split()) in limits_text
    has_pattern_caveat = " ".join(pattern_report.disclaimer.lower().split()) in limits_text
    has_non_proof_phrase = any(
        phrase in limits_text
        for phrase in ("not constitute proof", "does not constitute proof", "not proof", "not confirmed money laundering")
    )
    c4: BinaryCriterion = 1 if (has_dataset_caveat and has_pattern_caveat and has_non_proof_phrase) else 0

    # 5. Zero ground-truth leakage across keys and narrative text (excluding mandatory static disclaimers)
    strings_to_scan: list[str] = [
        str(raw_report.get("executive_summary") or ""),
        *[str(item.get("rationale") or "") for item in (raw_report.get("typology_mapping") or [])],
        *[str(item.get("instruction") or "") for item in (raw_report.get("recommended_next_steps") or [])],
        *[str(b) for b in (raw_report.get("benign_alternatives") or [])],
        *[str(c.get("rendered_statement") or "") for c in [*summary_claims, *typology_claims, *next_step_claims]],
    ]
    limits_remainder = " ".join(str(raw_report.get("limitations_and_uncertainty") or "").split())
    limits_remainder = limits_remainder.replace(" ".join(assessment.label_semantics_disclaimer.split()), "").strip()
    limits_remainder = limits_remainder.replace(" ".join(pattern_report.disclaimer.split()), "").strip()
    if limits_remainder:
        strings_to_scan.append(limits_remainder)
    if sar_dict is not None:
        strings_to_scan.append(str((sar_dict.get("analyst_review") or {}).get("analyst_notes") or ""))
        sar_inv_lim = " ".join(
            str((sar_dict.get("disclaimers_and_limitations") or {}).get("investigation_limitations") or "").split()
        )
        sar_inv_lim = sar_inv_lim.replace(" ".join(assessment.label_semantics_disclaimer.split()), "").strip()
        sar_inv_lim = sar_inv_lim.replace(" ".join(pattern_report.disclaimer.split()), "").strip()
        if sar_inv_lim:
            strings_to_scan.append(sar_inv_lim)

    forbidden_key_hit = _contains_forbidden_keys(raw_report) or (
        sar_dict is not None and _contains_forbidden_keys(sar_dict)
    )
    forbidden_token_hit = any(
        pat.search(txt) for txt in strings_to_scan for pat in _FORBIDDEN_GROUND_TRUTH_PATTERNS
    )
    c5: BinaryCriterion = 0 if (forbidden_key_hit or forbidden_token_hit) else 1

    # 6. Verifier grounding passed (independently re-checked against verifier.py)
    ver_res = verify_investigation_report(
        raw_report,
        assessment,
        pattern_report,
        typology_rules,
        extra_claims=extra_claims,
    )
    passed_flag = ver_res.passed if grounding_verified is None else (bool(grounding_verified) and ver_res.passed)
    c6: BinaryCriterion = 1 if passed_flag else 0

    notes = {
        "cites_focal_record_and_score": "PASS" if c1 else "Missing focal record_id or matching HAS_RISK_SCORE claim.",
        "separates_raw_evidence_from_narrative": "PASS" if c2 else "Raw quantitative evidence and narrative sections are not cleanly separated.",
        "includes_benign_alternatives": "PASS" if c3 else "Missing >= 1 non-trivial benign alternative hypothesis.",
        "includes_mandatory_non_proof_disclaimer": "PASS" if c4 else "Missing mandatory proxy-label or non-proof disclaimer.",
        "zero_ground_truth_leakage": "PASS" if c5 else "Detected forbidden ground-truth key or token.",
        "verifier_grounding_passed": "PASS" if c6 else f"Verifier failed: {'; '.join(ver_res.warnings[:2])}",
    }

    return SarQualityRubric(
        cites_focal_record_and_score=c1,
        separates_raw_evidence_from_narrative=c2,
        includes_benign_alternatives=c3,
        includes_mandatory_non_proof_disclaimer=c4,
        zero_ground_truth_leakage=c5,
        verifier_grounding_passed=c6,
        evaluation_mode="deterministic_rubric",
        criterion_notes=notes,
    )


def evaluate_sar_rubric_with_llm_judge(
    *,
    provider: BaseLLMProvider,
    report: InvestigationReport | dict[str, Any],
    assessment: CanonicalRiskAssessment,
    pattern_report: PatternDetectionReport,
    typology_rules: dict[str, Any],
    sar_packet: Any | None = None,
) -> SarQualityRubric:
    """Optional binary 0/1 LLM-as-a-Judge scorer with hard deterministic safety overrides and Python summation."""
    det = evaluate_sar_rubric(
        report=report,
        assessment=assessment,
        pattern_report=pattern_report,
        typology_rules=typology_rules,
        sar_packet=sar_packet,
    )
    if provider.provider_name == "deterministic":
        return det

    sys_prompt = (
        "You are an AML Compliance QA Judge. Grade the provided SAR packet strictly on six binary (0 or 1) criteria. "
        "Return ONLY valid JSON conforming to the schema. Never compute sums; output 0 or 1 per criterion."
    )
    user_prompt = json.dumps(
        {
            "focal_record_id": assessment.record_id,
            "risk_score": assessment.risk_score,
            "report": report.model_dump(mode="json") if isinstance(report, InvestigationReport) else report,
        },
        default=str,
        ensure_ascii=True,
    )
    judge_out = provider.complete_structured(
        system_prompt=sys_prompt,
        user_prompt=user_prompt,
        response_model=_LlmBinaryJudgement,
        context_payload={
            "cites_focal_record_and_score": det.cites_focal_record_and_score,
            "separates_raw_evidence_from_narrative": det.separates_raw_evidence_from_narrative,
            "includes_benign_alternatives": det.includes_benign_alternatives,
            "includes_mandatory_non_proof_disclaimer": det.includes_mandatory_non_proof_disclaimer,
            "zero_ground_truth_leakage": det.zero_ground_truth_leakage,
            "verifier_grounding_passed": det.verifier_grounding_passed,
            "criterion_notes": det.criterion_notes,
        },
    )
    # Deterministic hard safety overrides on truth leakage & verifier verification cannot be waived by an LLM judge
    return SarQualityRubric(
        cites_focal_record_and_score=judge_out.cites_focal_record_and_score,
        separates_raw_evidence_from_narrative=judge_out.separates_raw_evidence_from_narrative,
        includes_benign_alternatives=judge_out.includes_benign_alternatives,
        includes_mandatory_non_proof_disclaimer=judge_out.includes_mandatory_non_proof_disclaimer,
        zero_ground_truth_leakage=min(int(judge_out.zero_ground_truth_leakage), int(det.zero_ground_truth_leakage)),  # type: ignore[arg-type]
        verifier_grounding_passed=min(int(judge_out.verifier_grounding_passed), int(det.verifier_grounding_passed)),  # type: ignore[arg-type]
        evaluation_mode="llm_judge_rubric",
        criterion_notes=judge_out.criterion_notes or det.criterion_notes,
    )
