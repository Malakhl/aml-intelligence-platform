"""Prompt `narrative-v2` on the three G11-D cases, through the real workflow with a mocked Gemini.

The drafts below were written by hand. They show that a complete narrative can pass, not that
Gemini writes one.
"""

from __future__ import annotations

import copy
import json
from typing import Any, get_args

import pytest

import agents.narrative_validator as nv
import agents.narrative_writer as writer
from agents.providers.deterministic import DeterministicLLMProvider
from agents.state import SentenceClaimBinding
from domain.contracts import CanonicalRiskAssessment
from graph.pattern_detector import detect_graph_patterns
from reporting.sar_exporter import build_structured_sar_report, render_sar_html
from tests.integration.test_gemini_primary_workflow import (
    ROOT,
    _connect,
    _gemini_env,  # noqa: F401 - autouse fixture: fake key, no Groq, no retry delay
)
from tests.integration.test_narrative_workflow import _Narrator, _official, _run
from tests.unit.test_narrative_template import RULES, _problems
from tests.unit.test_narrative_validator import STEPS, SUMMARY, TYPOLOGY, _sentence

CASES = json.loads((ROOT / "tests/fixtures/narrative_cases.json").read_text(encoding="utf-8"))
RULE = "{{cp_typ_paysim_rapid_passthrough_layering}}"
DRAFTS: dict[str, list[tuple[str, str]]] = {
    "CRITICAL": [
        (SUMMARY, "This is a {{tr_ps_tx_type}} transaction of {{tr_ps_tx_amount}}."),
        (
            SUMMARY,
            "The model assigns a risk score of {{ex_risk_score}} and places the transaction in the "
            "{{ex_risk_tier}} tier.",
        ),
        (SUMMARY, "The feature {{ex_shap_0}} raised the risk estimate."),
        (SUMMARY, "The feature {{ex_shap_1}} also raised the risk estimate."),
        (
            SUMMARY,
            "The sending account has {{tr_ps_orig_out_deg}} earlier outgoing transfers, and the "
            "receiving account has {{tr_ps_dest_in_deg}} earlier incoming transfers.",
        ),
        (TYPOLOGY, f"This transaction meets the configured typology rule {RULE}."),
        (STEPS, "The policy recommends the action {{cp_disposition}}."),
    ],
    "HIGH": [
        (SUMMARY, "This {{tr_ps_tx_type}} transaction has an amount of {{tr_ps_tx_amount}}."),
        (
            SUMMARY,
            "The risk score of {{ex_risk_score}} places the transaction in the {{ex_risk_tier}} "
            "risk tier.",
        ),
        (SUMMARY, "The risk estimate was raised by the feature {{ex_shap_0}}."),
        (SUMMARY, "The feature {{ex_shap_1}} also increased the risk estimate."),
        (SUMMARY, "The sending account had an earlier outgoing count of {{tr_ps_orig_out_deg}}."),
        (SUMMARY, "The receiving account had an earlier incoming count of {{tr_ps_dest_in_deg}}."),
        (TYPOLOGY, f"The configured typology rule {RULE} was met by this transaction."),
        (STEPS, "The recommended action is {{cp_disposition}}."),
    ],
    "LOW": [
        (SUMMARY, "The transaction is a {{tr_ps_tx_type}} of {{tr_ps_tx_amount}}."),
        (
            SUMMARY,
            "This transaction was assigned a risk score of {{ex_risk_score}} and is in the "
            "{{ex_risk_tier}} tier.",
        ),
        (SUMMARY, "The feature {{ex_shap_0}} lowered the risk estimate."),
        (SUMMARY, "The feature {{ex_shap_1}} also lowered the risk estimate."),
        (
            SUMMARY,
            "The sending account has {{tr_ps_orig_out_deg}} earlier outgoing transfers, and the "
            "receiving account has {{tr_ps_dest_in_deg}} earlier incoming transfers.",
        ),
        (STEPS, "The policy recommends the action {{cp_disposition}} for this transaction."),
    ],
}


def _case(name: str, **changes: Any) -> CanonicalRiskAssessment:
    return CanonicalRiskAssessment.model_validate(CASES[name]["assessment"] | changes)


def _draft(name: str) -> dict[str, Any]:
    return {"sentences": [_sentence(section, text) for section, text in DRAFTS[name]]}


def _replaced(name: str, old: str, new: str) -> dict[str, Any]:
    """The draft of a case with one change that keeps its claims."""
    draft = _draft(name)
    changed = [s for s in draft["sentences"] if old in s["text"]]
    assert changed
    changed[0]["text"] = changed[0]["text"].replace(old, new, 1)
    return draft


def _context(prompt: str) -> dict[str, Any]:
    return json.loads(prompt.split("NARRATIVE_CONTEXT_JSON:\n", 1)[1])


@pytest.fixture(scope="module")
def baseline() -> dict[str, dict[str, Any]]:
    """The official results with the narrative switched off."""
    return {
        name: _run(enabled=False, assessment=_case(name), provider=DeterministicLLMProvider())
        for name in CASES
    }


@pytest.mark.parametrize("name", list(CASES))
def test_complete_narrative_is_accepted_and_every_value_has_evidence(
    name: str, monkeypatch: pytest.MonkeyPatch, baseline: dict[str, Any]
) -> None:
    fake = _Narrator(_draft(name))
    _connect(monkeypatch, fake)
    result = _run(assessment=_case(name))
    narrative = result["narrative"]
    assert (narrative["source"], narrative["attempts"]) == ("gemini", 1), narrative
    assert _official(result) == _official(baseline[name])

    facts = _context(fake.prompts[0])["facts"]
    cited = {cid for s in narrative["sentences"] for cid in s["supporting_claim_ids"]}
    assert {fact["claim_id"] for fact in facts if fact["required"]} <= cited
    assert {"ex_shap_1", "ex_raw_0", "ex_raw_1", "tr_ps_dest_in_deg"} <= cited

    inputs = {"traces": result["traces"], "report": result["final_report"]}
    for sentence in narrative["sentences"]:
        binding = SentenceClaimBinding.model_validate(sentence)
        text = binding.text.replace(" that money was moved on", "")
        assert _problems(text, binding.supporting_claim_ids, (), inputs) == [], text
    joined = " ".join(sentence["text"] for sentence in narrative["sentences"])
    assert "simulator currency units" in joined
    if name == "LOW":
        assert "No configured typology rule was met." in joined
    else:
        assert "approximate indicator, not proof that money was moved on" in joined


@pytest.mark.parametrize(
    ("name", "old", "new", "code"),
    [
        ("CRITICAL", "raised", "lowered", "N8"),
        ("HIGH", "raised by", "lowered by", "N8"),
        ("LOW", "lowered", "raised", "N8"),
        ("CRITICAL", "transaction of", "transaction that moved", "N9"),
        ("HIGH", "has an amount of", "passed onward an amount of", "N9"),
        ("LOW", "is a", "forwarded a", "N9"),
        ("HIGH", "The recommended action is", "The recommended action is not", "N9"),
        ("CRITICAL", "The policy recommends", "The model recommends", "N7"),
        ("HIGH", "risk score of", "risk score of 12 or", "N4"),
        ("CRITICAL", "the action", "the action DISMISS_LOW_RISK or", "N5"),
    ],
)
def test_wrong_narrative_is_rejected_and_the_official_text_is_shown(
    name: str,
    old: str,
    new: str,
    code: str,
    monkeypatch: pytest.MonkeyPatch,
    baseline: dict[str, Any],
) -> None:
    wrong = _replaced(name, old, new)
    fake = _Narrator(wrong, wrong)
    _connect(monkeypatch, fake)
    result = _run(assessment=_case(name))
    narrative = result["narrative"]
    assert narrative["source"] == "deterministic"
    assert code in narrative["rejection_codes"][0]
    assert narrative["sentences"] == result["final_report"]["sentence_bindings"]
    assert _official(result) == _official(baseline[name])


def test_missing_evidence_is_neither_offered_nor_accepted(monkeypatch: pytest.MonkeyPatch) -> None:
    attributions = copy.deepcopy(CASES["CRITICAL"]["assessment"]["top_attributions"])
    attributions[0]["raw_value"] = None
    case = _case("CRITICAL", top_attributions=attributions)
    without = {"sentences": [s for s in _draft("CRITICAL")["sentences"] if "ex_shap_0" not in s["text"]]}
    fake = _Narrator(_draft("CRITICAL"), without)
    _connect(monkeypatch, fake)
    narrative = _run(assessment=case)["narrative"]
    assert "ex_shap_0" not in json.dumps(_context(fake.prompts[0])["facts"])
    assert narrative["rejection_codes"] == [["N2"]]  # The feature without a value was refused.
    assert narrative["source"] == "gemini"
    assert "orig_amount_exceeds_oldbalance" not in json.dumps(narrative["sentences"])


def test_missing_required_fact_is_named_in_the_correction(monkeypatch: pytest.MonkeyPatch) -> None:
    short = {"sentences": [s for s in _draft("HIGH")["sentences"] if "ex_shap_1" not in s["text"]]}
    fake = _Narrator(short, _draft("HIGH"))
    _connect(monkeypatch, fake)
    assert _run(assessment=_case("HIGH"))["narrative"]["source"] == "gemini"
    assert _context(fake.prompts[1])["previous_draft_rejected"] == [
        {
            "rule": "N10",
            "sentence_index": -1,
            "claim_ids": ["ex_shap_1"],
            "fix": writer._ADVICE["N10"],
        }
    ]


@pytest.mark.parametrize("name", list(CASES))
def test_sar_is_identical_with_and_without_the_narrative(
    name: str, monkeypatch: pytest.MonkeyPatch, baseline: dict[str, Any], tmp_path: Any
) -> None:
    _connect(monkeypatch, _Narrator(_draft(name)))
    case = _case(name)
    saved = _run(tmp_path / "ops.db", assessment=case)["persisted"]
    assert saved["narrative"]["source"] == "gemini"
    assert saved["final_report"] == baseline[name]["final_report"]
    packets, pages = [], []
    for investigation in (saved, {**saved, "narrative": None}):
        built = build_structured_sar_report(
            investigation=investigation,
            assessment=case,
            pattern_report=detect_graph_patterns(case.subgraph, typologies_cfg=RULES),
            typology_rules=RULES,
        )
        # The fixed explanation may use the same words, so the whole pages are compared.
        pages.append(render_sar_html(built).replace(built.header.report_generated_at, "now"))
        packet = built.model_dump(mode="json")
        packet["header"] = {k: v for k, v in packet["header"].items() if "generated" not in k}
        packets.append(packet)
    assert packets[0] == packets[1]
    assert pages[0] == pages[1]


# --- the prompt --------------------------------------------------------------------------------


def test_every_validator_rule_has_advice_and_every_topic_a_meaning() -> None:
    assert set(writer._ADVICE) == set(get_args(nv.RuleCode))
    assert set(nv._MEANINGS) == set(nv._TOPICS)


def test_example_sentences_follow_the_rules_and_use_invented_ids() -> None:
    predicates = {
        "demo_type": "TRANSFER_HAS_TYPE",
        "demo_amount": "TRANSFER_HAS_AMOUNT",
        "demo_score": "HAS_RISK_SCORE",
        "demo_tier": "HAS_RISK_TIER",
        "demo_feature": "HAS_SHAP_ATTRIBUTION",
        "demo_sent": "ACCOUNT_HAS_OUT_DEGREE",
        "demo_rule": "MATCHES_TYPOLOGY_RULE",
        "demo_action": "RECOMMENDS_DISPOSITION",
    }
    sections = {"demo_rule": TYPOLOGY, "demo_action": STEPS}
    facts = nv.NarrativeFacts(
        {
            claim_id: nv.NarrativeFact(
                claim_id,
                sections.get(claim_id, SUMMARY),
                predicate,
                "X",
                "sender" if claim_id == "demo_sent" else "record",
                1 if claim_id == "demo_feature" else 0,
            )
            for claim_id, predicate in predicates.items()
        },
        (),
        (),
    )
    draft = {
        "sentences": [
            _sentence(sections.get(nv._PLACEHOLDER.findall(text)[0], SUMMARY), text)
            for text in writer._EXAMPLE
        ]
    }
    assert nv.validate_narrative(draft, facts).accepted
