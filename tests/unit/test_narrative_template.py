"""Fixed case explanation: offline tests on the three G11-D cases and synthetic samples.

`narrative_cases.json` holds the assessments of the D4 test cases. `test_fixture_matches_d5`
proves that they reproduce the exported final reports exactly.
"""

from __future__ import annotations

import copy
import hashlib
import json
import re
from pathlib import Path
from typing import Any

import pytest

import agents.narrative_template as nt
from agents.graph import run_investigation
from agents.narrative_phrases import feature_meaning, rule_conditions, rule_limit
from agents.narrative_template import CaseExplanation, explain_case
from agents.providers.deterministic import DeterministicLLMProvider
from agents.state import GroundedClaim, SentenceClaimBinding
from agents.verifier import _scan_text_safety
from core.config import Settings
from domain.contracts import CanonicalRiskAssessment
from domain.enums import DatasetId, RiskTier
from graph.pattern_detector import detect_graph_patterns
from tests.unit.test_agents_deterministic import (
    _sample_elliptic_assessment,
    _sample_paysim_assessment,
)

ROOT = Path(__file__).resolve().parents[2]
SETTINGS = Settings(_env_file=None, project_root=ROOT)
RULES = SETTINGS.load_yaml_config("typologies.yaml")
TIERS = SETTINGS.load_yaml_config("models.yaml")["risk_tiers"]
CASES = json.loads((ROOT / "tests/fixtures/narrative_cases.json").read_text(encoding="utf-8"))
SAMPLES = ("CRITICAL", "HIGH", "LOW", "paysim_patterns", "elliptic_high", "elliptic_low")
INV = "inv_test"

RULE_SENTENCES = [
    'The configured rule "Rapid Pass-Through / Layering Proxy" was met. This is an approximate '
    "indicator, not proof that money was moved on.",
    "The rule requires a score of at least 50, type TRANSFER or CASH_OUT, and either an amount "
    "above zero or an earlier transfer by the sender.",
]
ACTIVITY_SENTENCE = (
    "In the earlier period covered by the case graph, the sender made 0 transfers and the "
    "receiver received 0 transfers."
)
EXPECTED = {
    "CRITICAL": [
        "This is a TRANSFER transaction of 906,270.63 simulator currency units.",
        "The model gives it a risk score of 100 out of 100, in the CRITICAL risk tier "
        "(85 or more).",
        "The strongest factor raised the model's estimate (+1.260248 log-odds): the amount did "
        "not exceed the sender's earlier balance.",
        "The second-strongest factor raised the model's estimate (+1.117357 log-odds): the ratio "
        "of the amount to the sender's earlier balance plus 1 was 0.999999, so the transaction "
        "used nearly all of that balance.",
        ACTIVITY_SENTENCE,
        *RULE_SENTENCES,
        "The policy recommends ESCALATE_STR_REVIEW for the CRITICAL risk tier.",
    ],
    "HIGH": [
        "This is a CASH_OUT transaction of 121,220.93 simulator currency units.",
        "The model gives it a risk score of 83.83 out of 100, in the HIGH risk tier "
        "(65 to below 85).",
        "The strongest factor raised the model's estimate (+1.491263 log-odds): the ratio of the "
        "amount to the sender's earlier balance plus 1 was 0.996891, so the transaction used "
        "nearly all of that balance.",
        "The second-strongest factor raised the model's estimate (+1.248768 log-odds): the amount "
        "did not exceed the sender's earlier balance.",
        ACTIVITY_SENTENCE,
        *RULE_SENTENCES,
        "The policy recommends ENHANCED_DUE_DILIGENCE for the HIGH risk tier.",
    ],
    "LOW": [
        "This is a CASH_OUT transaction of 242,834.95 simulator currency units.",
        "The model gives it a risk score of 0 out of 100, in the LOW risk tier (below 35).",
        "The strongest factor lowered the model's estimate (-2.597723 log-odds): the amount "
        "exceeded the sender's earlier balance.",
        "The second-strongest factor lowered the model's estimate (-0.248552 log-odds): the ratio "
        "of the amount to the sender's earlier balance plus 1 was 41.810425.",
        ACTIVITY_SENTENCE,
        "No configured typology rule was met. Every rule for this dataset needs a score of at "
        "least 40.",
        "The policy recommends DISMISS_LOW_RISK for the LOW risk tier.",
    ],
}
PARTS = [
    "Transaction Overview",
    "Model Explanation",
    "Graph Context",
    "Typology Assessment",
    "Recommendation",
]


def _assessment(name: str) -> CanonicalRiskAssessment:
    if name in CASES:
        return CanonicalRiskAssessment.model_validate(CASES[name]["assessment"])
    return {
        "paysim_patterns": _sample_paysim_assessment,
        "elliptic_high": _sample_elliptic_assessment,
        "elliptic_low": lambda: _sample_elliptic_assessment(risk_score=10.0),
    }[name]()


def _inputs(assessment: CanonicalRiskAssessment) -> dict[str, Any]:
    """Run the existing deterministic workflow in memory and collect what it recorded."""
    result = run_investigation(
        assessment,
        investigation_id=INV,
        provider=DeterministicLLMProvider(),
        settings=SETTINGS,
        persist=False,
    )
    return {
        "investigation_id": INV,
        "report": json.loads(json.dumps(result["final_report"])),
        "traces": [
            {**json.loads(json.dumps(trace)), "investigation_id": INV}
            for trace in result["traces"]
        ],
        "assessment": assessment,
        "pattern_report": detect_graph_patterns(
            assessment.subgraph, settings=SETTINGS, typologies_cfg=RULES
        ),
        "typology_rules": RULES,
        "risk_tiers": TIERS,
    }


@pytest.fixture(scope="module")
def prepared() -> dict[str, dict[str, Any]]:
    return {name: _inputs(_assessment(name)) for name in SAMPLES}


def _edited(name: str, **changes: Any) -> CanonicalRiskAssessment:
    return CanonicalRiskAssessment.model_validate(_assessment(name).model_dump() | changes)


def _texts(explanation: CaseExplanation) -> list[str]:
    return [sentence.binding.text for sentence in explanation.sentences]


def _trace(inputs: dict[str, Any], agent: str) -> dict[str, Any]:
    return next(trace for trace in inputs["traces"] if trace["agent_name"] == agent)


# --- an independent check: is every value and direction in a text backed by its own evidence? ---

_NUMBER = re.compile(r"(?<![A-Za-z0-9_])[+-]?\d[\d,]*(?:\.\d+)?")
_CODE = re.compile(r"\b[A-Z]{2,}(?:_[A-Z]+)*\b")
_COMMON_CODES = {"SHAP", "UTXO"}
_UNSUPPORTED = re.compile(
    r"\b(?:fraud\w*|launder\w*|illicit|illegal|criminal|suspicious|unusual|abnormal|guilty|"
    r"intent\w*|because|caused?|therefore|proves?|proof|confirms?|points?|likely|probably|"
    r"customer|victim|mule)\b",
    re.IGNORECASE,
)


def _numbers(value: Any) -> set[float]:
    if isinstance(value, bool) or value is None:
        return set()
    if isinstance(value, int | float):
        return {float(value)}
    if isinstance(value, dict):
        return set().union(*(_numbers(item) for item in value.values()), set())
    if isinstance(value, list):
        return set().union(*(_numbers(item) for item in value), set())
    return set()


def _config(ref: str) -> Any:
    file_name, path = ref.split(":")
    node: Any = SETTINGS.load_yaml_config(file_name)
    for key in path.split("."):
        node = node[key]
    return node


def _claims(inputs: dict[str, Any]) -> dict[str, GroundedClaim]:
    raw = [
        claim
        for agent in ("triage_agent", "explainability_agent")
        for claim in _trace(inputs, agent)["output_payload"]["claims"]
    ]
    for key in ("summary_claims", "typology_claims", "next_step_claims"):
        raw += inputs["report"][key]
    return {claim["claim_id"]: GroundedClaim.model_validate(claim) for claim in raw}


def _problems(
    text: str, claim_ids: list[str], config_refs: tuple[str, ...], inputs: dict[str, Any]
) -> list[str]:
    known = _claims(inputs)
    found = [f"unknown claim {claim_id}" for claim_id in claim_ids if claim_id not in known]
    props = [known[claim_id].proposition for claim_id in claim_ids if claim_id in known]
    configured = [_config(ref) for ref in config_refs]

    unquoted = re.sub(r'"[^"]*"', "", text)
    allowed = _numbers([prop.value for prop in props]) | _numbers(configured)
    if "out of 100" in unquoted:
        allowed.add(100.0)
    if "balance plus 1" in unquoted:
        allowed.add(1.0)
    for token in _NUMBER.findall(unquoted):
        if float(token.replace(",", "")) not in allowed:
            found.append(f"number {token} has no evidence")

    codes = {str(prop.value) for prop in props} | {str(prop.attribute_key) for prop in props}
    codes |= set(_CODE.findall(json.dumps(configured) + " ".join(config_refs))) | _COMMON_CODES
    found += [f"code {code} has no evidence" for code in _CODE.findall(unquoted) if code not in codes]

    effects = [prop.value for prop in props if prop.predicate == "HAS_SHAP_ATTRIBUTION"]
    for word, wrong in (("raised", lambda v: v <= 0), ("lowered", lambda v: v >= 0)):
        if word in text and (not effects or any(wrong(value) for value in effects)):
            found.append(f"'{word}' does not match the SHAP value")
    raw = {p.attribute_key: p.value for p in props if p.predicate == "HAS_FEATURE_RAW_VALUE"}
    if effects and not raw:
        found.append("a SHAP feature is missing its observed value")
    exceeded = raw.get("orig_amount_exceeds_oldbalance")
    if "the amount exceeded" in text and exceeded != 1:
        found.append("the amount did not exceed the balance")
    if "the amount did not exceed" in text and exceeded != 0:
        found.append("the amount exceeded the balance")

    used = raw.get("orig_balance_drain_ratio")
    if "nearly all" in text and not (used is not None and 0.95 <= used <= 1):
        found.append("the transaction did not use nearly all of the balance")

    claimed = text.replace("approximate indicator, not proof", "")
    found += [f"unsupported word {word}" for word in _UNSUPPORTED.findall(claimed)]
    found += [item.code for item in _scan_text_safety([text])]
    return found


# --- the three D4 cases ------------------------------------------------------------------------


@pytest.mark.parametrize("name", ["CRITICAL", "HIGH", "LOW"])
def test_fixture_matches_d5(name: str, prepared: dict[str, Any]) -> None:
    encoded = json.dumps(prepared[name]["report"], sort_keys=True).encode()
    assert hashlib.sha256(encoded).hexdigest() == CASES[name]["d5_final_report_sha256"]


@pytest.mark.parametrize("name", ["CRITICAL", "HIGH", "LOW"])
def test_exact_text(name: str, prepared: dict[str, Any]) -> None:
    assert _texts(explain_case(**prepared[name])) == EXPECTED[name]


# --- grounding ---------------------------------------------------------------------------------


@pytest.mark.parametrize("name", SAMPLES)
def test_every_sentence_has_evidence(name: str, prepared: dict[str, Any]) -> None:
    inputs = prepared[name]
    explanation = explain_case(**inputs)
    known = _claims(inputs)
    evidence = {item.claim_id: item for item in explanation.evidence}
    reported = {
        claim["claim_id"]
        for key in ("summary_claims", "typology_claims", "next_step_claims")
        for claim in inputs["report"][key]
    }
    for sentence in explanation.sentences:
        binding = sentence.binding
        assert type(binding) is SentenceClaimBinding
        ids = binding.supporting_claim_ids
        assert _problems(binding.text, ids, sentence.config_refs, inputs) == [], binding.text
        for claim_id in ids:
            item = evidence[claim_id]
            assert item.value == known[claim_id].proposition.value
            assert item.source_paths
            assert (item.origin == "final_report") == (claim_id in reported)
            if claim_id not in reported:
                assert item.origin in {"trace:triage_agent", "trace:explainability_agent"}


@pytest.mark.parametrize("name", SAMPLES)
def test_sections_are_ordered_and_numbered(name: str, prepared: dict[str, Any]) -> None:
    bindings = [item.binding for item in explain_case(**prepared[name]).sentences]
    order = ["executive_summary", "typology_mapping", "recommended_next_steps"]
    sections = [binding.section for binding in bindings]
    assert sections == sorted(sections, key=order.index)
    assert set(sections) == set(order)
    for section in order:
        indexes = [b.sentence_index for b in bindings if b.section == section]
        assert indexes == list(range(len(indexes)))


@pytest.mark.parametrize(
    ("position", "old", "new"),
    [
        (0, "906,270.63", "906,270.64"),
        (0, "TRANSFER", "CASH_OUT"),
        (1, "100 out", "99 out"),
        (1, "85 or more", "80 or more"),
        (1, "CRITICAL", "HIGH"),
        (2, "raised", "lowered"),
        (2, "did not exceed", "exceeded"),
        (2, "+1.260248", "+12.6"),
        (2, "log-odds)", "log-odds), adding 20 points"),
        (2, " log-odds):", " log-odds) because of fraud:"),
        (3, "0.999999", "1.5"),
        (4, "made 0", "made 3"),
        (5, "indicator, not proof", "indicator and proof"),
        (6, "at least 50", "at least 60"),
        (7, "ESCALATE_STR_REVIEW", "DISMISS_LOW_RISK"),
        (7, "The policy", "After a KYC failure, the policy"),
    ],
)
def test_the_check_rejects_wrong_sentences(
    position: int, old: str, new: str, prepared: dict[str, Any]
) -> None:
    """The check above is only useful if it notices false text."""
    inputs = prepared["CRITICAL"]
    sentence = explain_case(**inputs).sentences[position]
    text = sentence.binding.text
    assert old in text
    changed = text.replace(old, new, 1)
    ids = sentence.binding.supporting_claim_ids
    assert _problems(changed, ids, sentence.config_refs, inputs)


# --- meaning of SHAP features ------------------------------------------------------------------


def test_text_follows_the_observed_value() -> None:
    attributions = _assessment("CRITICAL").model_dump()["top_attributions"]
    attributions[0]["raw_value"] = 1.0
    explanation = explain_case(**_inputs(_edited("CRITICAL", top_attributions=attributions)))
    assert _texts(explanation)[2].startswith("The strongest factor raised")
    assert _texts(explanation)[2].endswith(": the amount exceeded the sender's earlier balance.")


@pytest.mark.parametrize(
    ("name", "value", "expected"),
    [
        ("dest_zero_oldbalance", 1.0, "the receiver's earlier balance was zero"),
        ("dest_zero_oldbalance", 0.0, "the receiver's earlier balance was not zero"),
        ("tx_type_CASH_OUT", 0.0, "the transaction type was not CASH_OUT"),
        ("tx_type_CASH_OUT", 1.0, "the transaction type was CASH_OUT"),
        ("oldbalanceOrg", 121598.0, "the sender's earlier balance was 121,598"),
        ("oldbalanceDest", 0.0, "the receiver's earlier balance was 0"),
        (
            "hour_of_day",
            15.0,
            'the feature "Hour of Day (step % 24)" (hour_of_day) had the value 15',
        ),
        # An impossible value for a 0/1 feature is quoted, not interpreted.
        (
            "orig_amount_exceeds_oldbalance",
            0.5,
            'the feature "Amount Exceeds Origin Balance" (orig_amount_exceeds_oldbalance) had '
            "the value 0.5",
        ),
    ],
)
def test_paysim_feature_meanings(name: str, value: float, expected: str) -> None:
    assert feature_meaning(DatasetId.PAYSIM, name, value) == expected


def test_elliptic_feature_gets_no_invented_meaning(prepared: dict[str, Any]) -> None:
    text = _texts(explain_case(**prepared["elliptic_high"]))[2]
    assert "the anonymised feature feat_2 had the value 1.75" in text


def test_approved_meanings_match_the_feature_code() -> None:
    """The phrases describe these exact formulas. Review them if a formula changes."""
    source = (ROOT / "backend/src/features/paysim_features.py").read_text(encoding="utf-8")
    for formula in (
        '["orig_amount_exceeds_oldbalance"] = (amount > old_orig)',
        '["dest_zero_oldbalance"] = (old_dest == 0.0)',
        '["orig_balance_drain_ratio"] = amount / (np.maximum(0.0, old_orig) + 1.0)',
        '["oldbalanceOrg"] = old_orig',
        '["oldbalanceDest"] = old_dest',
    ):
        assert formula in source


def test_feature_without_observed_value_is_not_mentioned() -> None:
    attributions = _assessment("CRITICAL").model_dump()["top_attributions"]
    attributions[0]["raw_value"] = None
    texts = _texts(explain_case(**_inputs(_edited("CRITICAL", top_attributions=attributions))))
    drivers = [text for text in texts if "strongest factor" in text]
    assert len(drivers) == 1
    assert drivers[0].startswith("The second-strongest factor")  # The rank stays true.


def test_zero_shap_value_is_not_an_influence() -> None:
    attributions = _assessment("CRITICAL").model_dump()["top_attributions"]
    for item in attributions[1:]:
        item["shap_value"] = 0.0
    texts = _texts(explain_case(**_inputs(_edited("CRITICAL", top_attributions=attributions))))
    assert sum("strongest factor" in text for text in texts) == 1


def test_unsorted_shap_values_are_refused() -> None:
    attributions = _assessment("CRITICAL").model_dump()["top_attributions"]
    attributions.reverse()
    with pytest.raises(ValueError, match="not sorted"):
        explain_case(**_inputs(_edited("CRITICAL", top_attributions=attributions)))


# --- tiers and typologies ----------------------------------------------------------------------


@pytest.mark.parametrize(
    ("score", "tier", "expected"),
    [
        (34.99, "LOW", "(below 35)"),
        (35.0, "MEDIUM", "(35 to below 65)"),
        (64.99, "MEDIUM", "(35 to below 65)"),
        (65.0, "HIGH", "(65 to below 85)"),
        (84.99, "HIGH", "(65 to below 85)"),
        (85.0, "CRITICAL", "(85 or more)"),
    ],
)
def test_tier_range_at_the_limits(score: float, tier: str, expected: str) -> None:
    changed = _edited(
        "HIGH",
        risk_score=score,
        calibrated_probability=round(score / 100, 6),
        risk_tier=RiskTier(tier),
    )
    inputs = _inputs(changed)
    sentence = explain_case(**inputs).sentences[1]
    assert f"{tier} risk tier {expected}" in sentence.binding.text
    ids = sentence.binding.supporting_claim_ids
    assert _problems(sentence.binding.text, ids, sentence.config_refs, inputs) == []


def test_tier_range_is_left_out_when_the_limits_changed(prepared: dict[str, Any]) -> None:
    limits = {"low_max": 35.0, "medium_max": 65.0, "high_max": 80.0}
    sentence = explain_case(**prepared["HIGH"] | {"risk_tiers": limits}).sentences[1]
    assert sentence.binding.text.endswith("in the HIGH risk tier.")
    assert sentence.config_refs == ()


def test_rule_limit_is_left_out_when_the_rule_changed() -> None:
    rule = RULES["typologies"]["PAYSIM_RAPID_PASSTHROUGH_LAYERING"]["prerequisites"]
    typology_id = "PAYSIM_RAPID_PASSTHROUGH_LAYERING"
    assert rule_limit(typology_id, rule).endswith("not proof that money was moved on")
    changed = rule | {"new_condition": 1}
    assert rule_limit(typology_id, changed) == "approximate indicator, not proof"
    assert rule_conditions(typology_id, changed) is None


def test_every_configured_rule_can_be_described() -> None:
    for typology_id, rule in RULES["typologies"].items():
        assert rule_conditions(typology_id, rule["prerequisites"]), typology_id
        assert "not proof" in rule_limit(typology_id, rule["prerequisites"])


def test_detected_patterns_are_named_as_heuristics(prepared: dict[str, Any]) -> None:
    texts = _texts(explain_case(**prepared["paysim_patterns"]))
    assert "The graph detector's heuristics flagged LAYERING and RAPID_TRANSFERS." in texts
    assert not any("heuristics" in text for text in EXPECTED["CRITICAL"])


def test_shortened_graph_is_disclosed() -> None:
    graph = _assessment("HIGH").model_dump()["subgraph"] | {"truncated": True}
    texts = _texts(explain_case(**_inputs(_edited("HIGH", subgraph=graph))))
    assert texts[4].endswith(". The graph was cut to a size limit, so there may be more.")


# --- evidence that must be refused --------------------------------------------------------------


@pytest.mark.parametrize("other", ["inv_other", None])
def test_trace_of_another_investigation_is_refused(other: str | None, prepared: Any) -> None:
    inputs = copy.deepcopy(prepared["CRITICAL"])
    inputs["traces"][0]["investigation_id"] = other
    with pytest.raises(ValueError, match="does not belong"):
        explain_case(**inputs)


def test_evidence_of_another_case_is_refused(prepared: dict[str, Any]) -> None:
    """Relabelled traces still fail, because their claims do not match this assessment."""
    inputs = prepared["CRITICAL"] | {"traces": prepared["HIGH"]["traces"]}
    with pytest.raises(ValueError, match="did not pass verification"):
        explain_case(**inputs)


def test_changed_trace_claim_is_refused(prepared: dict[str, Any]) -> None:
    inputs = copy.deepcopy(prepared["CRITICAL"])
    claims = _trace(inputs, "explainability_agent")["output_payload"]["claims"]
    raw = next(claim for claim in claims if claim["claim_id"] == "ex_raw_0")
    raw["proposition"]["value"] = raw["evidence_refs"][0]["expected_value"] = 1.0
    raw["rendered_statement"] = raw["rendered_statement"].replace("0.0.", "1.0.")
    with pytest.raises(ValueError, match="did not pass verification"):
        explain_case(**inputs)


def test_changed_report_is_refused(prepared: dict[str, Any]) -> None:
    inputs = copy.deepcopy(prepared["CRITICAL"])
    inputs["report"]["executive_summary"] += " The customer is guilty."
    with pytest.raises(ValueError, match="did not pass verification"):
        explain_case(**inputs)


def test_missing_required_fact_is_refused(prepared: dict[str, Any]) -> None:
    writer = nt._Writer({})
    with pytest.raises(ValueError, match="TRANSFER_HAS_TYPE"):
        nt._write_transaction(writer, prepared["CRITICAL"]["assessment"])


def test_only_the_last_run_of_an_agent_counts(prepared: dict[str, Any]) -> None:
    inputs = copy.deepcopy(prepared["CRITICAL"])
    old = copy.deepcopy(_trace(inputs, "explainability_agent"))
    _trace(inputs, "explainability_agent")["iteration"] = 2
    old["output_payload"]["claims"] = [{"claim_id": "replaced by the retry"}]
    inputs["traces"].append(old)
    assert _texts(explain_case(**inputs)) == EXPECTED["CRITICAL"]


# --- no side effects ----------------------------------------------------------------------------


@pytest.mark.parametrize("name", SAMPLES)
def test_inputs_are_not_changed_and_output_is_stable(name: str, prepared: dict[str, Any]) -> None:
    inputs = prepared[name]
    before = copy.deepcopy(inputs)
    assert explain_case(**inputs) == explain_case(**inputs)
    assert inputs == before


def test_text_is_split_into_short_titled_paragraphs(prepared: dict[str, Any]) -> None:
    for name in SAMPLES:
        explanation = explain_case(**prepared[name])
        assert [part for part, _ in explanation.paragraphs()] == PARTS
        joined = " ".join(text for _, text in explanation.paragraphs())
        assert all(text in joined for text in _texts(explanation))
        for sentence in re.split(r"(?<=\.) (?=[A-Z])", " ".join(_texts(explanation))):
            assert len(sentence.split()) <= 40, sentence


def test_caveats_are_stated_and_kept_apart_from_findings(prepared: dict[str, Any]) -> None:
    explanation = explain_case(**prepared["LOW"])
    text = dict(explanation.paragraphs())
    assert text["Transaction Overview"].endswith("so the amounts are not real money.")
    assert "not a confirmed probability of money laundering" in text["Model Explanation"]
    assert "a positive log-odds value raised" in text["Model Explanation"].lower()
    disclaimer = prepared["LOW"]["assessment"].label_semantics_disclaimer
    assert text["Recommendation"].endswith(disclaimer)
    assert not {note for _, note in explanation.notes} & set(_texts(explanation))
    elliptic = dict(explain_case(**prepared["elliptic_low"]).paragraphs())
    assert "PaySim" not in elliptic["Transaction Overview"]


def test_only_the_sar_exporter_uses_the_template() -> None:
    for path in (ROOT / "backend/src").rglob("*.py"):
        if path.name not in {"narrative_template.py", "sar_case_file.py"}:
            assert "narrative_template" not in path.read_text(encoding="utf-8"), path
