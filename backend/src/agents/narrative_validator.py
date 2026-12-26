"""Fail-closed validation of LLM-written narrative over already verified claims.

Only `narrative_writer.py` uses this module. It calls no provider and touches no storage.

An LLM writes sentences that contain `{{claim_id}}` placeholders instead of values. This
module accepts or rejects the whole draft, and inserts the verified values itself. The
canonical report and `verifier.py` stay authoritative and are never changed here.

Rules (any violation rejects the entire draft):

N1  shape: schema, size, plain characters, one sentence per item, sections in order
N2  claims: every cited claim is verified, narratable, and belongs to the sentence's section
N3  placeholders: well formed, equal to the cited claims, each used once in the draft
N4  numbers: no digits or number words
N5  protected values: tiers, actions, transaction types, and code names only via placeholders
N6  vocabulary: every word is approved
N7  relations: each value has its own clause and its own subject, and no other topic's words; no
    sentence that combines unrelated topics; no verb with its actor and object swapped
N8  direction: "raises" or "lowers" matches the sign of the SHAP value
N9  meaning: no negation, comparison, cause, certainty, accusation, vague reference, or claim
    that money moved
N10 coverage: every fact marked `required` in `_REQUIRED_PREDICATES` is present

The wording is flexible, the facts are not. When a correct sentence leaves out its topic word or
a limit of the canonical sentence, the module adds it instead of rejecting the draft. It also adds
what an LLM must not decide: the observed value and direction of a SHAP feature, the simulator
currency, the limits of a typology rule, and the statement that no typology rule was met.

These rules do not prove that a sentence is a fair reading of the case. Show the canonical
statements next to any accepted narrative.
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, Literal, get_args

from pydantic import Field, ValidationError

from agents.narrative_phrases import (
    NO_TYPOLOGY_TEXT,
    approved_meaning,
    format_number,
    format_signed,
    is_number,
    rule_limit,
)
from agents.state import (
    ActionCode,
    GroundedClaim,
    InvestigationReport,
    ReportSection,
    SentenceClaimBinding,
)
from agents.verifier import (
    NO_TYPOLOGY_MATCH_ID,
    _fmt_val,
    _scan_text_safety,
    verify_investigation_report,
)
from domain.contracts import (
    CanonicalRiskAssessment,
    PaySimAccountGraphPayload,
    StrictBaseModel,
)
from domain.enums import DatasetId, PaySimTxType, RiskTier
from graph.pattern_detector import PatternDetectionReport

RuleCode = Literal["N1", "N2", "N3", "N4", "N5", "N6", "N7", "N8", "N9", "N10"]
Subject = Literal["record", "sender", "receiver"]

MAX_DRAFT_CHARS = 20_000
MAX_SENTENCES = 12
MAX_SENTENCE_CHARS = 240

_SECTION_ORDER: tuple[str, ...] = get_args(ReportSection)


class NarrativeSentence(StrictBaseModel):
    """One drafted sentence; values appear only as `{{claim_id}}` placeholders."""

    section: ReportSection
    text: str = Field(min_length=5, max_length=MAX_SENTENCE_CHARS)
    supporting_claim_ids: list[str] = Field(min_length=1, max_length=4)


class NarrativeDraft(StrictBaseModel):
    """Everything the LLM may return. It has no field for a score, action, or evidence."""

    sentences: list[NarrativeSentence] = Field(min_length=1, max_length=MAX_SENTENCES)


@dataclass(frozen=True)
class _Topic:
    """`phrase` names the value when a sentence does not. `short` follows an adjective."""

    group: str
    required: frozenset[str]
    qualifiers: frozenset[str]
    words: frozenset[str]
    phrase: str
    short: str
    limit: str
    is_account: bool


def _topic(
    group: str,
    required: str,
    words: str = "",
    *,
    phrase: str,
    short: str,
    qualifiers: str = "",
    limit: str = "",
    is_account: bool = False,
) -> _Topic:
    needed, limits = frozenset(required.split()), frozenset(qualifiers.split())
    known = needed | limits | frozenset(words.split())
    return _Topic(group, needed, limits, known, phrase, short, limit, is_account)


_LINK_WORDS = "links connections count number degree"
_ACCOUNT_LIMIT: dict[str, Any] = {
    "qualifiers": "earlier prior-window",
    "limit": "earlier period only",
    "is_account": True,
}

# Predicates that may be narrated. A `required` word ties a value to its own topic, and a
# `qualifiers` word keeps a limit stated by the canonical sentence. If one is missing, `phrase` or
# `limit` is added. Only topics of the same group may share a sentence.
_TOPICS: dict[str, _Topic] = {
    "HAS_RISK_SCORE": _topic(
        "assessment",
        "score scores",
        "risk model calibrated",
        phrase="a risk score of #",
        short="score of #",
    ),
    "HAS_CALIBRATED_PROBABILITY": _topic(
        "assessment",
        "probability",
        "risk model calibrated",
        phrase="a calibrated probability of #",
        short="probability of #",
    ),
    "HAS_RISK_TIER": _topic(
        "assessment", "tier", "risk model", phrase="the # risk tier", short="tier #"
    ),
    "HAS_SHAP_ATTRIBUTION": _topic(
        "explanation",
        "feature factor",
        "contribution contributes contributed risk model estimate shap log-odds",
        phrase="the feature #",
        short="feature #",
    ),
    "HAS_GRAPH_CONTRIBUTION_RATIO": _topic(
        "explanation",
        "share",
        "features explanation model shap",
        phrase="a share of #",
        short="share of #",
        qualifiers="graph topology",
        limit="graph features",
    ),
    "TRANSFER_HAS_TYPE": _topic("transfer", "type", phrase="the type #", short="type #"),
    "TRANSFER_HAS_AMOUNT": _topic(
        "transfer", "amount", "worth", phrase="an amount of #", short="amount of #"
    ),
    "ACCOUNT_HAS_IN_DEGREE": _topic(
        "account",
        "incoming in-degree",
        f"{_LINK_WORDS} transfers",
        phrase="an incoming count of #",
        short="incoming count of #",
        **_ACCOUNT_LIMIT,
    ),
    "ACCOUNT_HAS_OUT_DEGREE": _topic(
        "account",
        "outgoing out-degree",
        f"{_LINK_WORDS} transfers",
        phrase="an outgoing count of #",
        short="outgoing count of #",
        **_ACCOUNT_LIMIT,
    ),
    "TX_HAS_IN_DEGREE": _topic(
        "node",
        "incoming in-degree",
        _LINK_WORDS,
        phrase="an incoming count of #",
        short="incoming count of #",
    ),
    "TX_HAS_OUT_DEGREE": _topic(
        "node",
        "outgoing out-degree",
        _LINK_WORDS,
        phrase="an outgoing count of #",
        short="outgoing count of #",
    ),
    "TX_HAS_LOCAL_PAGERANK": _topic(
        "node", "pagerank", "local graph", phrase="a local PageRank of #", short="PageRank of #"
    ),
    "DETECTED_GRAPH_PATTERN": _topic(
        "pattern",
        "pattern",
        "detector flags flagged graph",
        phrase="the pattern #",
        short="pattern #",
        qualifiers="heuristic",
        limit="heuristic",
    ),
    "MATCHES_TYPOLOGY_RULE": _topic(
        "typology",
        "typology rule",
        "matches matched meets met satisfies satisfied conditions",
        phrase="the typology #",
        short="typology #",
        qualifiers="configured",
        limit="configured rule",
    ),
    "RECOMMENDS_DISPOSITION": _topic(
        "action",
        "action disposition recommendation",
        "policy compliance next step",
        phrase="the action #",
        short="action #",
        qualifiers="recommends recommended recommendation",
        limit="policy recommendation",
    ),
}
_REQUIRED_PREDICATES = frozenset(
    {
        "HAS_RISK_SCORE",
        "HAS_RISK_TIER",
        "HAS_SHAP_ATTRIBUTION",
        "TRANSFER_HAS_TYPE",
        "TRANSFER_HAS_AMOUNT",
        "ACCOUNT_HAS_IN_DEGREE",
        "ACCOUNT_HAS_OUT_DEGREE",
        "TX_HAS_IN_DEGREE",
        "TX_HAS_OUT_DEGREE",
        "DETECTED_GRAPH_PATTERN",
        "MATCHES_TYPOLOGY_RULE",
        "RECOMMENDS_DISPOSITION",
    }
)

# What each value is, for the prompt. This is guidance, never text for the narrative.
_MEANINGS: dict[str, str] = {
    "HAS_RISK_SCORE": "The model's assessment of the case. It is not a probability of laundering.",
    "HAS_CALIBRATED_PROBABILITY": "The model output behind the score. Optional.",
    "HAS_RISK_TIER": "The tier that the score falls in.",
    "HAS_SHAP_ATTRIBUTION": "A main feature behind the model's estimate, with its observed value. "
    "It is not a full explanation of the score.",
    "HAS_GRAPH_CONTRIBUTION_RATIO": "The part of the model explanation that comes from graph "
    "features. Optional.",
    "TRANSFER_HAS_TYPE": "The type of the transaction under review.",
    "TRANSFER_HAS_AMOUNT": "The amount of the transaction under review.",
    "ACCOUNT_HAS_IN_DEGREE": "How many transfers this account received before the transaction.",
    "ACCOUNT_HAS_OUT_DEGREE": "How many transfers this account made before the transaction.",
    "TX_HAS_IN_DEGREE": "How many incoming links the transaction has in the case graph.",
    "TX_HAS_OUT_DEGREE": "How many outgoing links the transaction has in the case graph.",
    "TX_HAS_LOCAL_PAGERANK": "How central the transaction is in the case graph. Optional.",
    "DETECTED_GRAPH_PATTERN": "A pattern flagged by a heuristic detector. It is not a finding.",
    "MATCHES_TYPOLOGY_RULE": "A configured rule that was met. It is an approximate indicator, "
    "not proof of laundering or of any onward transfer.",
    "RECOMMENDS_DISPOSITION": "The official next step. It is already decided.",
}
MAX_SHAP_FACTS = 2

_NEUTRAL = frozenset(
    "a an the this of in to for by on at is are was were has have had "
    "and with also assigns assigned places placed gives gave given classifies classified "
    "shows showed carries reports lists".split()
)
_SUBJECT_WORDS: dict[str, Subject] = {
    "record": "record",
    "transfer": "record",
    "transaction": "record",
    "case": "record",
    "sending": "sender",
    "sender": "sender",
    "originating": "sender",
    "receiving": "receiver",
    "receiver": "receiver",
    "destination": "receiver",
}
_DIRECTIONS: dict[str, int] = {
    **dict.fromkeys(("raises", "raised", "increases", "increased", "upward"), 1),
    **dict.fromkeys(
        ("lowers", "lowered", "decreases", "decreased", "reduces", "reduced", "downward"), -1
    ),
}
# Each verb needs one of these words before it, so its actor and object cannot be swapped.
# "#" stands for the value itself.
_RECORD_WORDS = frozenset(word for word, subject in _SUBJECT_WORDS.items() if subject == "record")
_SHAP_VERBS = frozenset(_DIRECTIONS) | {"contributes", "contributed"}
_SHAP_TARGETS = frozenset({"risk", "estimate"})
_ACTORS: dict[str, frozenset[str]] = {
    **dict.fromkeys(
        ("assigns", "assigned", "gives", "gave", "given", "classifies", "classified"),
        frozenset({"model"}),
    ),
    **dict.fromkeys(("places", "placed"), frozenset({"model", "score"})),
    "scores": _RECORD_WORDS | {"model"},
    **dict.fromkeys(
        ("matches", "matched", "meets", "met", "satisfies", "satisfied"), _RECORD_WORDS
    ),
    **dict.fromkeys(_SHAP_VERBS, frozenset({"feature", "factor", "#"})),
    **dict.fromkeys(("recommends", "recommended"), frozenset({"policy"})),
    **dict.fromkeys(("flags", "flagged"), frozenset({"detector"})),
}
# In "X was assigned by Y", one of these words must come before the verb instead.
_PASSIVE_OBJECTS: dict[str, frozenset[str]] = {
    **dict.fromkeys(
        ("assigned", "given", "placed", "classified"), _RECORD_WORDS | {"score", "tier"}
    ),
    **dict.fromkeys(("matched", "met", "satisfied"), frozenset({"typology", "rule", "conditions"})),
    **dict.fromkeys(("raised", "increased", "lowered", "decreased", "reduced"), _SHAP_TARGETS),
    "recommended": frozenset({"action", "disposition", "step"}),
    "flagged": _RECORD_WORDS | {"pattern"},
}
_AUXILIARIES = frozenset({"is", "are", "was", "were"})
_LEADS = frozenset().union(*_ACTORS.values()) - _ACTORS["raises"]
_ARTICLES = frozenset({"a", "an", "the"})
# After one of these words, a missing topic word needs no article: "the configured typology X".
_ADJECTIVES = frozenset(
    "risk calibrated configured heuristic earlier prior-window local graph topology "
    "recommended incoming outgoing".split()
)
_TOPIC_WORDS = frozenset().union(*(topic.words for topic in _TOPICS.values()))
_VOCABULARY = _NEUTRAL | _TOPIC_WORDS | {"account"} | _SUBJECT_WORDS.keys() | _DIRECTIONS.keys()

_NUMBER_WORDS = frozenset(
    "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen "
    "fifteen sixteen seventeen eighteen nineteen twenty thirty forty fifty sixty seventy "
    "eighty ninety hundred thousand million billion dozen half quarter double triple twice "
    "once single first second third percent percentage several many few multiple".split()
)
_PROTECTED_WORDS = (
    frozenset(
        part
        for value in (*RiskTier, *PaySimTxType, *get_args(ActionCode))
        for part in str(value).lower().split("_")
    )
    | frozenset("layering smurfing structuring circular fan-in fan-out rapid peeling".split())
) - _VOCABULARY - {"due"}
# These words are outside the vocabulary anyway. Listing them reports the actual problem.
_MEANING_WORDS = frozenset(
    # negation
    "no not none never nor neither without cannot lacks absent fails false "
    # comparison
    "more less most least than higher lower highest lowest larger smaller largest smallest "
    "greater above below exceeds exceed same equal similar unlike like only just "
    "unusual unusually abnormal normal typical suspicious significant strong weak "
    # cause and inference
    "because since therefore thus hence so as due causes caused cause leads led results "
    "explains why means implies suggests indicates triggers drives if when while although but "
    "despite however "
    # certainty and modality
    "may might could would should must will shall can certainly clearly definitely surely "
    "proves proof proven confirms confirmed confirmation always every all "
    # accusation and intent
    "fraud fraudulent criminal crime illicit illegal laundering launderer guilty intent "
    "intended deliberately knowingly victim suspect mule "
    # movement of money, which no claim shows
    "move moves moved moving movement pass passes passed passing pass-through forward forwards "
    "forwarded forwarding disperse disperses dispersed dispersing route routes routed flow flows "
    "flowed flowing onward send sends sent withdraw withdrew withdrawn funnel funnels funneled "
    "transferred transferring cycled "
    # vague reference
    "it its that these those they their them which who such he she his her".split()
)

_PLACEHOLDER = re.compile(r"\{\{([A-Za-z0-9_]+)\}\}")
_PLACED = re.compile(r"(?:(?<=^)|(?<=[ ]))\{\{[A-Za-z0-9_]+\}\}(?=[ ,.]|$)")
_WORD = re.compile(r"[a-z]+(?:-[a-z]+)*|#")
_CONJUNCTION = re.compile(r"(?<![a-z-])(?:and|with)(?![a-z-])")
_FOR_THIS_RECORD = re.compile(r"for (?:this|the) (?:record|transfer|transaction|case)\b,?")
_SHAP_PATH = re.compile(r"top_attributions\[(\d+)\]\.shap_value")
_SAFE_NAME = re.compile(r"[A-Za-z0-9_]{1,80}")


@dataclass(frozen=True)
class NarrativeFact:
    """One verified claim, with the exact text that replaces its placeholder.

    `limit` is always added after the value, because no sentence may state the fact without it.
    `support` lists other verified claims that prove a part of `display_value`.
    """

    claim_id: str
    section: str
    predicate: str
    display_value: str
    subject: Subject
    direction: int = 0
    limit: str = ""
    support: tuple[str, ...] = ()


@dataclass(frozen=True)
class NarrativeFacts:
    """Narratable facts of one verified report, and the canonical text used as fallback.

    `fixed_sentences` are added to every accepted narrative. An LLM may not write them, because
    they are negative statements.
    """

    facts: Mapping[str, NarrativeFact]
    omitted_claim_ids: tuple[str, ...]
    canonical_sentences: tuple[SentenceClaimBinding, ...]
    fixed_sentences: tuple[SentenceClaimBinding, ...] = ()


@dataclass(frozen=True)
class NarrativeViolation:
    """`claim_ids` holds known claim IDs only, so it is safe to send back to an LLM."""

    code: RuleCode
    detail: str
    sentence: int | None = None
    claim_ids: tuple[str, ...] = ()


@dataclass(frozen=True)
class NarrativeResult:
    """`sentences` is always complete: the accepted narrative, or the canonical text."""

    accepted: bool
    sentences: tuple[SentenceClaimBinding, ...]
    violations: tuple[NarrativeViolation, ...]
    omitted_claim_ids: tuple[str, ...]

    @property
    def codes(self) -> frozenset[str]:
        return frozenset(violation.code for violation in self.violations)


def _account_role(claim: GroundedClaim, assessment: CanonicalRiskAssessment) -> Subject | None:
    graph = assessment.subgraph
    if not isinstance(graph, PaySimAccountGraphPayload):
        return None
    focal = next((e for e in graph.edges if e.record_id == assessment.record_id), None)
    if focal is None or focal.source_account == focal.target_account:
        return None
    account = claim.proposition.subject_id
    if account == focal.source_account:
        return "sender"
    return "receiver" if account == focal.target_account else None


def _shap_display(
    claim: GroundedClaim,
    assessment: CanonicalRiskAssessment,
    raw_claims: Mapping[str, GroundedClaim],
) -> tuple[str, str] | None:
    """Show a feature with its observed value and effect, or None if one of them is missing.

    Also returns the ID of the claim that proves the observed value.

    The name alone can mislead: `orig_amount_exceeds_oldbalance` may have the value 0.
    """
    prop, name = claim.proposition, claim.proposition.attribute_key or ""
    match = _SHAP_PATH.fullmatch(claim.evidence_refs[0].source_path)
    if match is None or int(match.group(1)) >= MAX_SHAP_FACTS or not _SAFE_NAME.fullmatch(name):
        return None
    raw = raw_claims.get(f"top_attributions[{match.group(1)}].raw_value")
    if raw is None or raw.proposition.attribute_key != name:
        return None
    effect, value = prop.value, raw.proposition.value
    if not is_number(effect) or effect == 0 or not is_number(value):
        return None
    observed = approved_meaning(assessment.dataset_id, name, value)
    observed = observed or f"observed value {format_number(value)}"
    return f"{name} ({observed}; {format_signed(effect)} log-odds)", raw.claim_id


def _to_fact(
    claim: GroundedClaim,
    section: str,
    assessment: CanonicalRiskAssessment,
    typologies: Mapping[str, Any],
    raw_claims: Mapping[str, GroundedClaim],
) -> NarrativeFact | None:
    """Convert a claim, or return None when it cannot be narrated safely."""
    prop = claim.proposition
    topic = _TOPICS.get(prop.predicate)
    if topic is None or prop.operator != "==" or isinstance(prop.value, bool | list):
        return None
    expected_section = {"typology": "typology_mapping", "action": "recommended_next_steps"}.get(
        topic.group, "executive_summary"
    )
    # The "no typology" report cites a risk score here; wording it as a match would mislead.
    if section != expected_section:
        return None
    subject: Subject | None = "record"
    if topic.is_account:
        subject = _account_role(claim, assessment)
    if subject is None:
        return None

    display, direction, limit = _fmt_val(prop.value), 0, ""
    support: tuple[str, ...] = ()
    if is_number(prop.value):
        display = format_number(prop.value)
    elif not _SAFE_NAME.fullmatch(display):
        return None
    if prop.predicate == "HAS_RISK_SCORE":
        display += " out of 100"
    elif prop.predicate == "HAS_CALIBRATED_PROBABILITY":
        limit = "model output, not a confirmed likelihood"
    elif prop.predicate == "TRANSFER_HAS_AMOUNT" and assessment.dataset_id == DatasetId.PAYSIM:
        display += " simulator currency units"
    elif prop.predicate == "MATCHES_TYPOLOGY_RULE":
        limit = rule_limit(display, (typologies.get(display) or {}).get("prerequisites") or {})
    elif prop.predicate == "HAS_SHAP_ATTRIBUTION":
        shown = _shap_display(claim, assessment, raw_claims)
        if shown is None:
            return None
        display, support = shown[0], (shown[1],)
        direction = 1 if prop.value > 0 else -1
    return NarrativeFact(
        claim.claim_id, section, prop.predicate, display, subject, direction, limit, support
    )


def _is_added_evidence(claim: GroundedClaim, assessment: CanonicalRiskAssessment) -> bool:
    """True for a trace claim that belongs in a narrative although the report leaves it out."""
    predicate = claim.proposition.predicate
    return predicate == "HAS_SHAP_ATTRIBUTION" or (
        predicate == "ACCOUNT_HAS_IN_DEGREE" and _account_role(claim, assessment) == "receiver"
    )


def build_narrative_facts(
    report: InvestigationReport | dict[str, Any],
    assessment: CanonicalRiskAssessment,
    pattern_report: PatternDetectionReport,
    typology_rules: dict[str, Any],
    extra_claims: Sequence[GroundedClaim | dict[str, Any]] = (),
) -> NarrativeFacts:
    """Collect narratable facts after the official verifier accepts the canonical report.

    `extra_claims` come from the agents of the same investigation. The official verifier checks
    them too. They add the second SHAP feature, the observed feature values, and the receiver's
    earlier activity. A SHAP feature without a claim for its observed value is not narratable.

    Raises ValueError when verification fails: there is then nothing safe to narrate.
    """
    verification = verify_investigation_report(
        report, assessment, pattern_report, typology_rules, extra_claims=list(extra_claims)
    )
    if not verification.passed:
        raise ValueError("The canonical report did not pass verification; it cannot be narrated.")
    checked = InvestigationReport.model_validate(
        report.model_dump() if isinstance(report, InvestigationReport) else report
    )
    added = [
        GroundedClaim.model_validate(c.model_dump() if isinstance(c, GroundedClaim) else c)
        for c in extra_claims
    ]
    raw_claims = {
        claim.evidence_refs[0].source_path: claim
        for claim in added
        if claim.proposition.predicate == "HAS_FEATURE_RAW_VALUE"
    }
    typologies = typology_rules.get("typologies") or {}
    facts: dict[str, NarrativeFact] = {}
    omitted: list[str] = []
    for section, claims in (
        ("executive_summary", checked.summary_claims),
        ("typology_mapping", checked.typology_claims),
        ("recommended_next_steps", checked.next_step_claims),
    ):
        for claim in claims:
            fact = _to_fact(claim, section, assessment, typologies, raw_claims)
            if fact is None or claim.claim_id in facts:
                omitted.append(claim.claim_id)
            else:
                facts[claim.claim_id] = fact
    for claim in added:
        if claim.claim_id not in facts and _is_added_evidence(claim, assessment):
            fact = _to_fact(claim, "executive_summary", assessment, typologies, raw_claims)
            if fact is not None:
                facts[claim.claim_id] = fact
    fixed: list[SentenceClaimBinding] = []
    if any(item.typology_id == NO_TYPOLOGY_MATCH_ID for item in checked.typology_mapping):
        support = [claim.claim_id for claim in checked.typology_claims]
        omitted = [claim_id for claim_id in omitted if claim_id not in support]
        fixed.append(
            SentenceClaimBinding(
                section="typology_mapping",
                sentence_index=0,
                text=NO_TYPOLOGY_TEXT,
                supporting_claim_ids=support,
            )
        )
    return NarrativeFacts(
        MappingProxyType(facts),
        tuple(omitted),
        tuple(checked.sentence_bindings),
        tuple(fixed),
    )


def narrative_prompt_words() -> list[str]:
    """Words allowed in any sentence. Topic words are listed with each fact."""
    return sorted(_NEUTRAL)


def narrative_prompt_facts(facts: NarrativeFacts) -> list[dict[str, Any]]:
    """Describe each fact and the wording the validator accepts for it."""
    subjects = {
        "record": sorted(_RECORD_WORDS),
        "sender": ["sending account"],
        "receiver": ["receiving account"],
    }
    described: list[dict[str, Any]] = []
    for fact in facts.facts.values():
        topic = _TOPICS[fact.predicate]
        item: dict[str, Any] = {
            "claim_id": fact.claim_id,
            "section": fact.section,
            "group": topic.group,
            "meaning": _MEANINGS[fact.predicate],
            "value": fact.display_value,
            "required": fact.predicate in _REQUIRED_PREDICATES,
            "subject": subjects[fact.subject],
            "topic_words": sorted(topic.required),
            "qualifier_words": sorted(topic.qualifiers),
            "other_words": sorted(topic.words - topic.required - topic.qualifiers),
        }
        if fact.predicate == "HAS_SHAP_ATTRIBUTION":
            item["direction_words"] = sorted(
                word for word, sign in _DIRECTIONS.items() if sign == fact.direction
            )
        if fact.limit:
            item["added_by_platform"] = fact.limit
        described.append(item)
    return described


def _parse(draft: object) -> NarrativeDraft | None:
    try:
        if isinstance(draft, NarrativeDraft):
            return NarrativeDraft.model_validate(draft.model_dump())
        if isinstance(draft, str):
            if len(draft) > MAX_DRAFT_CHARS:
                return None
            draft = json.loads(draft)
        return NarrativeDraft.model_validate(draft)
    except (ValidationError, ValueError, RecursionError):
        return None


def _is_clear_alone(predicate: str, previous: str) -> bool:
    """True when a value needs no topic word after `previous`: "a CASH_OUT of 12 units"."""
    return (
        (predicate == "TRANSFER_HAS_TYPE" and previous not in {"", "has", "had", "shows"})
        or (predicate == "TRANSFER_HAS_AMOUNT" and previous in {"of", "worth"})
        or (predicate == "HAS_RISK_TIER" and previous == "as")
    )


class _SentenceCheck:
    """Apply the sentence-level rules and collect violations."""

    def __init__(self, index: int, sentence: NarrativeSentence, facts: NarrativeFacts) -> None:
        self.index = index
        self.sentence = sentence
        self.facts = facts.facts
        self.violations: list[NarrativeViolation] = []
        self.clause_words: dict[str, frozenset[str]] = {}

    def fail(self, code: RuleCode, detail: str) -> None:
        known = tuple(cid for cid in self.sentence.supporting_claim_ids if cid in self.facts)
        self.violations.append(NarrativeViolation(code, detail, self.index, known))

    def run(self) -> list[NarrativeViolation]:
        text, cited = self.sentence.text, self.sentence.supporting_claim_ids
        for claim_id in cited:
            fact = self.facts.get(claim_id)
            if fact is None:
                self.fail("N2", "cites an unknown or non-narratable claim")
            elif fact.section != self.sentence.section:
                self.fail("N2", "cites a claim from another section")

        used = _PLACEHOLDER.findall(text)
        plain = _PLACEHOLDER.sub("", text)
        if "{" in plain or "}" in plain or len(_PLACED.findall(text)) != len(used):
            self.fail("N3", "malformed placeholder")
        if len(set(used)) != len(used) or len(set(cited)) != len(cited):
            self.fail("N3", "repeated placeholder or claim")
        if set(used) != set(cited):
            self.fail("N3", "placeholders and cited claims differ")

        self._check_characters(plain)
        marked = _PLACEHOLDER.sub("#", text)
        self._check_words(marked.lower())
        if not self.violations:
            self._check_relations(marked.lower(), [self.facts[claim_id] for claim_id in used])
        return self.violations

    def _check_characters(self, plain: str) -> None:
        if any(char.isnumeric() for char in plain) or "%" in plain:
            self.fail("N4", "contains a number")
        if "_" in plain:
            self.fail("N5", "contains a code name")
        rest = re.sub(r"[A-Za-z ,.{}_%-]", "", plain)
        if any(not char.isnumeric() for char in rest):
            self.fail("N1", "contains an unsupported character")
        if plain.count(".") != 1 or not self.sentence.text.endswith("."):
            self.fail("N1", "must be exactly one sentence ending with a period")

    def _check_words(self, marked: str) -> None:
        words = _WORD.findall(marked)
        for position, word in enumerate(words):
            parts = {word, *word.split("-")}
            if word == "#":
                continue
            following = words[position + 1 : position + 2]
            if word == "as" and words[max(position - 1, 0)] == "classified":
                continue
            if word == "this" and not self._is_clear_this(position, following, words):
                self.fail("N9", "vague reference: 'this'")
            elif word in _VOCABULARY:
                continue
            elif parts & _NUMBER_WORDS:
                self.fail("N4", f"number word: '{word[:40]}'")
            elif parts & _PROTECTED_WORDS:
                self.fail("N5", f"protected value: '{word[:40]}'")
            elif parts & _MEANING_WORDS:
                self.fail("N9", f"unsupported meaning: '{word[:40]}'")
            else:
                self.fail("N6", f"unapproved word: '{word[:40]}'")

    @staticmethod
    def _is_clear_this(position: int, following: list[str], words: list[str]) -> bool:
        if following == ["#"]:  # "This {{type}} transaction"
            following = words[position + 2 : position + 3]
        if position == 0 and following == ["is"]:  # "This is a {{type}} transaction"
            return bool(_RECORD_WORDS.intersection(words))
        return bool(following) and following[0] in {*_SUBJECT_WORDS, "account"}

    def _check_relations(self, marked: str, facts: list[NarrativeFact]) -> None:
        if len({_TOPICS[fact.predicate].group for fact in facts}) > 1:
            self.fail("N7", "combines unrelated topics")
        marked = _FOR_THIS_RECORD.sub("this record", marked) if marked[:4] == "for " else marked
        if marked.startswith(("with ", "and ", "for ", "by ")):
            self.fail("N9", "opening implies a relation between facts")
        clauses = self._split(marked, facts)
        if clauses is None:
            self.fail("N7", "each clause must contain exactly one value")
            return
        subject: Subject | None = None
        lead: str | None = None
        for clause, fact in zip(clauses, facts, strict=True):
            if clause[0] in {"for", "by"}:
                self.fail("N9", "clause implies a relation between facts")
            words = frozenset(clause)
            self.clause_words[fact.claim_id] = words
            subject = self._check_clause(words, fact, subject)
            lead = self._check_word_order(clause, lead)

    @staticmethod
    def _split(marked: str, facts: list[NarrativeFact]) -> list[list[str]] | None:
        """Give each value its own clause, or return None if that is not possible."""
        clauses: list[list[str]] = []
        for segment in _CONJUNCTION.split(marked):
            # A piece between commas without a value belongs to the next piece.
            words: list[str] = []
            pieces: list[list[str]] = []
            for piece in segment.split(","):
                words += _WORD.findall(piece)
                if "#" in words:
                    pieces.append(words)
                    words = []
            if words and not pieces:
                return None
            if pieces:
                pieces[-1] += words
            clauses += pieces
        result: list[list[str]] = []
        for clause in clauses:
            # "This {{type}} transaction of {{amount}}": the first value keeps its own noun.
            while clause.count("#") > 1:
                end = clause.index("#") + 1
                if len(result) >= len(facts):
                    return None
                topic = _TOPICS[facts[len(result)].predicate]
                while clause[end] in topic.required | _RECORD_WORDS:
                    end += 1
                result.append(clause[:end])
                clause = clause[end:]
            result.append(clause)
        return result if len(result) == len(facts) else None

    def _check_word_order(self, clause: list[str], inherited: str | None) -> str | None:
        """Check every verb. A clause that starts with its verb keeps the earlier actor."""
        start = [word for word in clause if word != "also"][0]
        continues = start in _AUXILIARIES or (start in _ACTORS and start not in _SHAP_VERBS)
        if continues and inherited:
            clause = [inherited, *clause]
        for position, word in enumerate(clause):
            if word not in _ACTORS:
                continue
            before, after = clause[:position], clause[position + 1 :]
            helper = [item for item in before if item != "also"][-1:]
            passive = bool(_AUXILIARIES.intersection(helper)) and word in _PASSIVE_OBJECTS
            if word == "recommended" and not passive and not _ARTICLES.intersection(after[:1]):
                continue  # An adjective, as in "the recommended action".
            if passive:
                objects = _PASSIVE_OBJECTS[word] | ({"#"} - _ACTORS[word])
                wrong = not objects.intersection(before)
                if word in _SHAP_VERBS and _ACTORS[word].intersection(before):
                    wrong = True
                if "by" in after and not _ACTORS[word].intersection(after[after.index("by") :]):
                    wrong = True
            else:
                wrong = not _ACTORS[word].intersection(before) or word == "given"
                if word in _SHAP_VERBS and _SHAP_TARGETS.intersection(before):
                    wrong = True
            if wrong:
                self.fail("N7", f"'{word}' has the wrong actor")
        return next((word for word in clause if word in _LEADS), None)

    def _check_clause(
        self, words: frozenset[str], fact: NarrativeFact, inherited: Subject | None
    ) -> Subject | None:
        topic = _TOPICS[fact.predicate]
        if (words & _TOPIC_WORDS) - topic.words:
            self.fail("N7", "value is described with another topic's words")

        named = {_SUBJECT_WORDS[word] for word in words & _SUBJECT_WORDS.keys()}
        subject = next(iter(named)) if len(named) == 1 else inherited
        if len(named) > 1 or (subject or "record") != fact.subject:
            self.fail("N7", "value is attached to the wrong subject")
        if "account" in words and not topic.is_account:
            self.fail("N7", "value is attached to the wrong subject")

        signs = {_DIRECTIONS[word] for word in words & _DIRECTIONS.keys()}
        if words & {"contributes", "contributed"} and not signs:
            signs = {1}  # Without a direction, "contributes to the risk" reads as an increase.
        if signs and (fact.predicate != "HAS_SHAP_ATTRIBUTION" or signs != {fact.direction}):
            self.fail("N8", "direction does not match the SHAP value")
        return subject

    def supporting_claim_ids(self) -> list[str]:
        """The cited claims, plus the claims that prove an inserted observed value."""
        cited = self.sentence.supporting_claim_ids
        return [*cited, *(extra for cid in cited for extra in self.facts[cid].support)]

    def render(self) -> str:
        """Insert the verified values, with any topic word or limit the sentence left out."""
        text, result = self.sentence.text, ""
        end = 0
        for match in _PLACEHOLDER.finditer(text):
            fact = self.facts[match.group(1)]
            topic, words = _TOPICS[fact.predicate], self.clause_words[fact.claim_id]
            result += text[end : match.start()]
            value = fact.display_value
            previous = (_WORD.findall(result.lower()) or [""])[-1]
            if not words & topic.required and not _is_clear_alone(fact.predicate, previous):
                if previous in _ADJECTIVES:
                    value = topic.short.replace("#", value)
                else:
                    if previous in _ARTICLES:
                        result = result[: result.rstrip().rfind(" ") + 1]
                    phrase = topic.phrase if result else topic.phrase[0].upper() + topic.phrase[1:]
                    value = phrase.replace("#", value)
            result, end = result + value, match.end()

            limits = [fact.limit] if fact.limit else []
            if topic.qualifiers and not words & topic.qualifiers:
                limits.insert(0, topic.limit)
            if fact.direction and not words & _SHAP_VERBS:
                effect = "raised" if fact.direction > 0 else "lowered"
                limits.append(f"this {effect} the model's estimate")
            if limits and value.endswith(")"):
                result, value = result[:-1], ""
                limits[0] = f"; {limits[0]}"
            elif limits:
                limits[0] = f" ({limits[0]}"
            if limits:
                # "{{count}} outgoing links": the limit goes after the words that name the value.
                while (following := re.match(r" ([A-Za-z-]+)", text[end:])) and (
                    following.group(1).lower() in topic.required | set(_LINK_WORDS.split())
                    or following.group(1).lower() == "transfers"
                ):
                    result, end = result + following.group(), end + following.end()
                result += f"{'; '.join(limits)})"
        return result + text[end:]


def validate_narrative(draft: object, facts: NarrativeFacts) -> NarrativeResult:
    """Accept the complete draft, or return the complete canonical text. Never a mixture."""
    violations: list[NarrativeViolation] = []
    sentences: list[SentenceClaimBinding] = []
    checks: list[_SentenceCheck] = []
    parsed = _parse(draft)
    if parsed is None:
        violations.append(NarrativeViolation("N1", "draft does not match the schema"))
    else:
        for index, sentence in enumerate(parsed.sentences):
            checks.append(_SentenceCheck(index, sentence, facts))
            violations += checks[-1].run()

        order = [_SECTION_ORDER.index(sentence.section) for sentence in parsed.sentences]
        if order != sorted(order):
            violations.append(NarrativeViolation("N1", "sections are out of order"))
        cited = [cid for sentence in parsed.sentences for cid in set(sentence.supporting_claim_ids)]
        if len(set(cited)) != len(cited):
            violations.append(NarrativeViolation("N3", "a claim is used in more than one sentence"))
        required = {f.claim_id for f in facts.facts.values() if f.predicate in _REQUIRED_PREDICATES}
        missing = sorted(required - set(cited))
        if missing:
            detail = f"required facts are missing: {', '.join(missing)}"
            violations.append(NarrativeViolation("N10", detail, None, tuple(missing)))

        if not violations:
            drafted = [
                (check.sentence.section, check.render(), check.supporting_claim_ids())
                for check in checks
            ]
            drafted += [
                (item.section, item.text, item.supporting_claim_ids)
                for item in facts.fixed_sentences
            ]
            for section in _SECTION_ORDER:
                texts = [item for item in drafted if item[0] == section]
                sentences += [
                    SentenceClaimBinding(
                        section=section,
                        sentence_index=position,
                        text=text,
                        supporting_claim_ids=list(claim_ids),
                    )
                    for position, (_, text, claim_ids) in enumerate(texts)
                ]
            if _scan_text_safety([binding.text for binding in sentences]):
                violations.append(NarrativeViolation("N9", "forbidden phrase in the final text"))

    accepted = not violations
    return NarrativeResult(
        accepted=accepted,
        sentences=tuple(sentences) if accepted else facts.canonical_sentences,
        violations=tuple(violations),
        omitted_claim_ids=facts.omitted_claim_ids,
    )
