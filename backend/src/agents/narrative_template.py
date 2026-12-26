"""Explain one verified investigation in plain sentences, without an LLM.

Only the SAR exporter calls this module (`reporting/sar_case_file.py`). It reads a report, its agent traces, and the
assessment they came from, and it changes none of them.

Every sentence is a `SentenceClaimBinding` that cites `GroundedClaim` IDs. A claim may come from
the final report or from an agent trace of the same investigation. `verifier.py` checks all of
them against the assessment first, and nothing is written if any check fails. Limits that are not
claims, such as tier ranges, come from the configuration and are listed in `config_refs`.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal, get_args

from agents.narrative_phrases import (
    NO_TYPOLOGY_TEXT,
    feature_meaning,
    format_number,
    format_signed,
    is_number,
    join_words,
    rule_conditions,
    rule_limit,
    tier_range,
)
from agents.state import GroundedClaim, InvestigationReport, ReportSection, SentenceClaimBinding
from agents.verifier import NO_TYPOLOGY_MATCH_ID, verify_investigation_report
from domain.contracts import CanonicalRiskAssessment, PaySimAccountGraphPayload
from domain.enums import DatasetId
from graph.pattern_detector import PatternDetectionReport
from ml.calibration import map_risk_tier

Part = Literal[
    "Transaction Overview",
    "Model Explanation",
    "Graph Context",
    "Typology Assessment",
    "Recommendation",
]

MAX_DRIVERS = 2
_DRIVER_RANKS = ("strongest", "second-strongest")
_EVIDENCE_AGENTS = ("triage_agent", "explainability_agent")
_SHAP_PATH = re.compile(r"top_attributions\[(\d+)\]\.(shap_value|raw_value)")

SIMULATOR_NOTE = "PaySim is a simulator, so the amounts are not real money."
SCORE_NOTE = (
    "A positive log-odds value raised the model's estimate, and a negative value lowered it. "
    "These values are not score points and do not fully explain the score. The score is the "
    "model's assessment, not a confirmed probability of money laundering."
)


@dataclass(frozen=True)
class ClaimEvidence:
    """Where one cited claim was recorded, and which assessment fields prove it."""

    claim_id: str
    origin: str
    source_paths: tuple[str, ...]
    value: Any


@dataclass(frozen=True)
class ExplainedSentence:
    part: Part
    binding: SentenceClaimBinding
    config_refs: tuple[str, ...] = ()


@dataclass(frozen=True)
class CaseExplanation:
    """`evidence` covers every cited claim. `notes` are fixed caveats by part, not findings."""

    investigation_id: str
    sentences: tuple[ExplainedSentence, ...]
    evidence: tuple[ClaimEvidence, ...]
    notes: tuple[tuple[Part, str], ...]

    def paragraphs(self) -> list[tuple[Part, str]]:
        """Return one short paragraph per part, with its caveats last."""
        result: list[tuple[Part, str]] = []
        for part in get_args(Part):
            texts = [item.binding.text for item in self.sentences if item.part == part]
            texts += [note for name, note in self.notes if name == part]
            if texts:
                result.append((part, " ".join(texts)))
        return result


def _count(value: Any, noun: str) -> str:
    return f"{format_number(value)} {noun}{'' if value == 1 else 's'}"


def _collect_trace_claims(
    traces: Sequence[Mapping[str, Any]], investigation_id: str
) -> dict[str, tuple[str, GroundedClaim]]:
    """Read evidence claims from the last run of each agent, for this investigation only."""
    latest: dict[str, Mapping[str, Any]] = {}
    for trace in traces:
        if trace.get("investigation_id") != investigation_id:
            raise ValueError("A trace does not belong to this investigation.")
        name = str(trace.get("agent_name"))
        if name in _EVIDENCE_AGENTS and (
            name not in latest or int(trace["iteration"]) >= int(latest[name]["iteration"])
        ):
            latest[name] = trace
    collected: dict[str, tuple[str, GroundedClaim]] = {}
    for name, trace in latest.items():
        for raw in trace["output_payload"].get("claims") or []:
            claim = GroundedClaim.model_validate(raw)
            if claim.claim_id in collected:
                raise ValueError(f"Claim '{claim.claim_id}' appears twice in the traces.")
            collected[claim.claim_id] = (f"trace:{name}", claim)
    return collected


class _Writer:
    """Hold verified claims and collect sentences that cite them."""

    def __init__(self, claims: dict[str, tuple[str, GroundedClaim]]) -> None:
        self.claims = claims
        self.sentences: list[ExplainedSentence] = []

    def find(self, predicate: str, subject_id: str | None = None) -> GroundedClaim | None:
        for _, claim in self.claims.values():
            prop = claim.proposition
            if (
                prop.predicate == predicate
                and prop.operator == "=="
                and subject_id in (None, prop.subject_id)
            ):
                return claim
        return None

    def need(self, predicate: str) -> GroundedClaim:
        claim = self.find(predicate)
        if claim is None:
            raise ValueError(f"No verified {predicate} claim to explain.")
        return claim

    def add(
        self,
        part: Part,
        text: str,
        claims: Sequence[GroundedClaim],
        config_refs: Sequence[str] = (),
    ) -> None:
        section: ReportSection = {
            "Typology Assessment": "typology_mapping",
            "Recommendation": "recommended_next_steps",
        }.get(part, "executive_summary")
        index = sum(sentence.binding.section == section for sentence in self.sentences)
        binding = SentenceClaimBinding(
            section=section,
            sentence_index=index,
            text=text,
            supporting_claim_ids=list(dict.fromkeys(claim.claim_id for claim in claims)),
        )
        self.sentences.append(ExplainedSentence(part, binding, tuple(config_refs)))


def _write_transaction(out: _Writer, assessment: CanonicalRiskAssessment) -> None:
    if assessment.dataset_id == DatasetId.PAYSIM:
        kind, amount = out.need("TRANSFER_HAS_TYPE"), out.need("TRANSFER_HAS_AMOUNT")
        text = (
            f"This is a {kind.proposition.value} transaction of "
            f"{format_number(amount.proposition.value)} simulator currency units."
        )
        out.add("Transaction Overview", text, [kind, amount])
        return
    step = out.need("HAS_TEMPORAL_INDEX")
    text = f"This is a Bitcoin transaction at time step {format_number(step.proposition.value)}."
    out.add("Transaction Overview", text, [step])


def _write_assessment(
    out: _Writer, assessment: CanonicalRiskAssessment, limits: Mapping[str, Any]
) -> None:
    score, tier = out.need("HAS_RISK_SCORE"), out.need("HAS_RISK_TIER")
    text = (
        f"The model gives it a risk score of {format_number(score.proposition.value)} out of 100, "
        f"in the {tier.proposition.value} risk tier"
    )
    refs: list[str] = []
    # An older case may have used other limits. Then the range would be wrong, so it is left out.
    if map_risk_tier(assessment.risk_score, dict(limits)) == assessment.risk_tier:
        text += f" ({tier_range(assessment.risk_tier, limits)})"
        refs.append("models.yaml:risk_tiers")
    out.add("Model Explanation", f"{text}.", [score, tier], refs)


def _write_drivers(out: _Writer, assessment: CanonicalRiskAssessment) -> None:
    sizes = [abs(item.shap_value) for item in assessment.top_attributions]
    if sizes != sorted(sizes, reverse=True):
        raise ValueError("SHAP attributions are not sorted, so they cannot be ranked.")
    by_path: dict[tuple[int, str], GroundedClaim] = {}
    for _, claim in out.claims.values():
        match = _SHAP_PATH.fullmatch(claim.evidence_refs[0].source_path)
        if match:
            by_path[int(match.group(1)), match.group(2)] = claim
    for index, rank in enumerate(_DRIVER_RANKS[:MAX_DRIVERS]):
        shap, raw = by_path.get((index, "shap_value")), by_path.get((index, "raw_value"))
        # Without its observed value, a feature name can mislead. It is then not mentioned.
        if shap is None or raw is None or not is_number(raw.proposition.value):
            continue
        effect = shap.proposition.value
        if not is_number(effect) or effect == 0:
            continue
        meaning = feature_meaning(
            assessment.dataset_id, str(shap.proposition.attribute_key), raw.proposition.value
        )
        text = (
            f"The {rank} factor {'raised' if effect > 0 else 'lowered'} the model's estimate "
            f"({format_signed(effect)} log-odds): {meaning}."
        )
        out.add("Model Explanation", text, [shap, raw])


def _write_activity(out: _Writer, assessment: CanonicalRiskAssessment) -> None:
    patterns = [
        claim
        for _, claim in out.claims.values()
        if claim.proposition.predicate == "DETECTED_GRAPH_PATTERN"
    ]
    if patterns:
        names = list(dict.fromkeys(str(claim.proposition.value) for claim in patterns))
        text = f"The graph detector's heuristics flagged {join_words(names, 'and')}."
        out.add("Graph Context", text, patterns)

    graph = assessment.subgraph
    if not isinstance(graph, PaySimAccountGraphPayload):
        incoming = out.find("TX_HAS_IN_DEGREE", assessment.record_id)
        outgoing = out.find("TX_HAS_OUT_DEGREE", assessment.record_id)
        if incoming and outgoing:
            text = (
                "In the case graph, the transaction had "
                f"{_count(incoming.proposition.value, 'incoming link')} and "
                f"{_count(outgoing.proposition.value, 'outgoing link')}."
            )
            out.add("Graph Context", text, [incoming, outgoing])
        return
    focal = next((edge for edge in graph.edges if edge.record_id == assessment.record_id), None)
    if focal is None or focal.source_account == focal.target_account:
        return
    sent = out.find("ACCOUNT_HAS_OUT_DEGREE", focal.source_account)
    received = out.find("ACCOUNT_HAS_IN_DEGREE", focal.target_account)
    if sent and received:
        text = (
            "In the earlier period covered by the case graph, the sender made "
            f"{_count(sent.proposition.value, 'transfer')} and the receiver received "
            f"{_count(received.proposition.value, 'transfer')}."
        )
        if graph.truncated:
            text += " The graph was cut to a size limit, so there may be more."
        out.add("Graph Context", text, [sent, received])


def _write_typology(
    out: _Writer,
    report: InvestigationReport,
    assessment: CanonicalRiskAssessment,
    typology_rules: Mapping[str, Any],
) -> None:
    part: Part = "Typology Assessment"
    rules = typology_rules.get("typologies") or {}
    score = out.need("HAS_RISK_SCORE")
    if any(item.typology_id == NO_TYPOLOGY_MATCH_ID for item in report.typology_mapping):
        text, refs = NO_TYPOLOGY_TEXT, ["typologies.yaml:typologies"]
        minimums = [
            float((rule.get("prerequisites") or {}).get("min_risk_score", 0.0))
            for rule in rules.values()
            if rule.get("dataset_id") == assessment.dataset_id.value
        ]
        if minimums and assessment.risk_score < min(minimums):
            lowest = format_number(min(minimums))
            text += f" Every rule for this dataset needs a score of at least {lowest}."
        out.add(part, text, [*report.typology_claims, score], refs)
        return
    for claim in report.typology_claims:
        if claim.proposition.predicate != "MATCHES_TYPOLOGY_RULE":
            continue
        typology_id = str(claim.proposition.value)
        prerequisites = rules[typology_id].get("prerequisites") or {}
        refs = [f"typologies.yaml:typologies.{typology_id}"]
        limit = rule_limit(typology_id, prerequisites)
        text = f'The configured rule "{rules[typology_id]["label"]}" was met. This is an {limit}.'
        out.add(part, text, [claim], refs)
        conditions = rule_conditions(typology_id, prerequisites)
        if conditions:
            cited = [claim, score]
            if "allowed_tx_types" in prerequisites:
                cited.append(out.need("TRANSFER_HAS_TYPE"))
            if "min_out_degree_or_amount" in prerequisites:
                cited.append(out.need("TRANSFER_HAS_AMOUNT"))
            out.add(part, f"The rule requires {join_words(conditions, 'and')}.", cited, refs)


def _write_action(
    out: _Writer, assessment: CanonicalRiskAssessment, typology_rules: Mapping[str, Any]
) -> None:
    action, tier = out.need("RECOMMENDS_DISPOSITION"), assessment.risk_tier.value
    text, cited, refs = f"The policy recommends {action.proposition.value}", [action], []
    policy = (typology_rules.get("disposition_policy") or {}).get(tier) or {}
    if policy.get("default_action") == action.proposition.value:
        text += f" for the {tier} risk tier"
        cited.append(out.need("HAS_RISK_TIER"))
        refs.append(f"typologies.yaml:disposition_policy.{tier}")
    out.add("Recommendation", f"{text}.", cited, refs)


def explain_case(
    *,
    investigation_id: str,
    report: InvestigationReport | dict[str, Any],
    traces: Sequence[Mapping[str, Any]],
    assessment: CanonicalRiskAssessment,
    pattern_report: PatternDetectionReport,
    typology_rules: dict[str, Any],
    risk_tiers: Mapping[str, Any],
) -> CaseExplanation:
    """Return the fixed explanation of one case.

    Raises ValueError when the evidence belongs to another investigation, fails verification, or
    lacks a fact the explanation needs. There is then nothing safe to say.
    """
    checked = InvestigationReport.model_validate(
        report.model_dump() if isinstance(report, InvestigationReport) else report
    )
    claims = _collect_trace_claims(traces, investigation_id)
    verification = verify_investigation_report(
        checked,
        assessment,
        pattern_report,
        typology_rules,
        extra_claims=[claim for _, claim in claims.values()],
    )
    if not verification.passed:
        raise ValueError("The report or its trace claims did not pass verification.")
    # A claim found in both places is quoted from the final report.
    for claim in (*checked.summary_claims, *checked.typology_claims, *checked.next_step_claims):
        claims[claim.claim_id] = ("final_report", claim)

    out = _Writer(claims)
    _write_transaction(out, assessment)
    _write_assessment(out, assessment, risk_tiers)
    _write_drivers(out, assessment)
    _write_activity(out, assessment)
    _write_typology(out, checked, assessment, typology_rules)
    _write_action(out, assessment, typology_rules)

    cited = dict.fromkeys(
        claim_id
        for sentence in out.sentences
        for claim_id in sentence.binding.supporting_claim_ids
    )
    evidence = tuple(
        ClaimEvidence(
            claim_id=claim_id,
            origin=claims[claim_id][0],
            source_paths=tuple(ref.source_path for ref in claims[claim_id][1].evidence_refs),
            value=claims[claim_id][1].proposition.value,
        )
        for claim_id in cited
    )
    notes: list[tuple[Part, str]] = [("Model Explanation", SCORE_NOTE)]
    if assessment.dataset_id == DatasetId.PAYSIM:
        notes.append(("Transaction Overview", SIMULATOR_NOTE))
    notes.append(("Recommendation", assessment.label_semantics_disclaimer))
    return CaseExplanation(
        investigation_id=investigation_id,
        sentences=tuple(out.sentences),
        evidence=evidence,
        notes=tuple(notes),
    )
