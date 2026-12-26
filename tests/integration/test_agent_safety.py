"""An agent's LLM may drop, change, or invent content. The official report must not."""

from __future__ import annotations

import copy
import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

import agents.sar_react_agent as sar_agent
from agents.graph import run_investigation
from agents.providers.deterministic import DeterministicLLMProvider
from agents.sar_react_agent import run_sar_react_agent
from agents.verifier import compute_report_hash, verify_investigation_report
from core.config import Settings
from domain.contracts import CanonicalRiskAssessment
from graph.pattern_detector import detect_graph_patterns
from tests.unit.test_sar_react_agent import _final_result, _ScriptedProvider, _tool_result

ROOT = Path(__file__).resolve().parents[2]
SETTINGS = Settings(_env_file=None, project_root=ROOT)
RULES = SETTINGS.load_yaml_config("typologies.yaml")
CASE = CanonicalRiskAssessment.model_validate(
    json.loads((ROOT / "tests/fixtures/narrative_cases.json").read_text(encoding="utf-8"))[
        "CRITICAL"
    ]["assessment"]
)
Edit = Callable[[str, dict[str, Any]], None]


class _Careless(DeterministicLLMProvider):
    """Return the correct answer after `edit` has damaged it."""

    provider_name = "fake"

    def __init__(self, edit: Edit, *, only_first: bool = False) -> None:
        super().__init__()
        self.edit, self.only_first = edit, only_first
        self.calls: list[str] = []

    def is_available(self) -> bool:
        return True

    def complete_structured_with_metadata(self, **kwargs: Any) -> Any:
        name = kwargs["response_model"].__name__
        payload = copy.deepcopy(kwargs["context_payload"])
        if not (self.only_first and name in self.calls):
            self.edit(name, payload)
        self.calls.append(name)
        return super().complete_structured_with_metadata(**{**kwargs, "context_payload": payload})


def _drop_shap(name: str, data: dict[str, Any]) -> None:
    if name == "ExplainabilityReport":
        data["claims"] = [c for c in data["claims"] if not c["claim_id"].startswith("ex_shap")]


def _invent_alternative(name: str, data: dict[str, Any]) -> None:
    if name == "ComplianceAssessment":
        data["benign_alternatives"] = ["INVENTED: the customer confirmed it by phone."]


def _invent_note(name: str, data: dict[str, Any]) -> None:
    if name == "ExplainabilityReport":
        data["explanation_notes"] = "INVENTED: three earlier alerts."


def _change_amount(name: str, data: dict[str, Any]) -> None:
    for claim in data.get("claims", []):
        if claim["claim_id"] == "tr_ps_tx_amount":
            claim["proposition"]["value"] = 1.0


def _dismiss(name: str, data: dict[str, Any]) -> None:
    if name == "InvestigationReport":
        data["recommended_next_steps"][0]["action_code"] = "DISMISS_LOW_RISK"


def _invent_in_report(name: str, data: dict[str, Any]) -> None:
    if name == "InvestigationReport":
        data["benign_alternatives"] = ["INVENTED: the customer confirmed it by phone."]


def _break_schema(name: str, data: dict[str, Any]) -> None:
    if name == "ComplianceAssessment":
        data["recommended_action"] = "ARREST"


def _run(provider: DeterministicLLMProvider) -> dict[str, Any]:
    return run_investigation(CASE, provider=provider, settings=SETTINGS, persist=False)


@pytest.fixture(scope="module")
def correct() -> dict[str, Any]:
    result = _run(DeterministicLLMProvider())
    assert result["grounding_verified"] is True
    return result


@pytest.mark.parametrize(
    "edit",
    [
        _drop_shap,
        _invent_alternative,
        _invent_note,
        _change_amount,
        _dismiss,
        _invent_in_report,
        _break_schema,
    ],
)
def test_wrong_agent_output_never_reaches_the_official_report(
    edit: Edit, correct: dict[str, Any]
) -> None:
    result = _run(_Careless(edit))
    assert result["final_report"] == correct["final_report"]
    assert result["recommended_action"] == correct["recommended_action"] == "ESCALATE_STR_REVIEW"
    assert result["grounding_verified"] is True
    assert "INVENTED" not in json.dumps(result["final_report"])


def test_replaced_report_is_declared_and_a_corrected_one_is_not() -> None:
    replaced = _run(_Careless(_dismiss))
    assert replaced["status"] == "COMPLETED_WITH_WARNINGS"
    assert any("LLM_REPORT_REPLACED" in w for w in replaced["grounding_warnings"])

    corrected = _run(_Careless(_dismiss, only_first=True))
    assert corrected["retry_count"] == 1
    assert corrected["status"] == "COMPLETED"
    assert not any("LLM_REPORT_REPLACED" in w for w in corrected["grounding_warnings"])


def test_only_the_responsible_agent_runs_again() -> None:
    provider = _Careless(_invent_alternative, only_first=True)
    assert _run(provider)["retry_count"] == 1
    assert provider.calls.count("ComplianceAssessment") == 2
    assert provider.calls.count("ExplainabilityReport") == 1
    assert provider.calls.count("TriageFindings") == 1


# --- the SAR ReAct agent -------------------------------------------------------------------------

IDS = {"dataset_id": CASE.dataset_id.value, "record_id": CASE.record_id}
RETRIEVE = _tool_result(
    [(name, IDS) for name in ("get_case_subgraph", "get_shap_explanation", "detect_aml_patterns")]
)


def _run_sar(script: list[Any], report: dict[str, Any]) -> Any:
    patterns = detect_graph_patterns(CASE.subgraph, settings=SETTINGS, typologies_cfg=RULES)

    def validate(dataset_id: str, record_id: str, report: Any) -> dict[str, Any]:
        outcome = verify_investigation_report(report, CASE, patterns, RULES)
        return {
            "dataset_id": dataset_id,
            "record_id": record_id,
            "report_hash": compute_report_hash(report),
            "passed": outcome.passed,
            "warnings": outcome.warnings,
            "diagnostics": [],
        }

    provider = _ScriptedProvider(script)
    result = run_sar_react_agent(
        **IDS,
        settings=SETTINGS,
        provider=provider,
        tool_executors={
            "get_case_subgraph": lambda **_: {"nodes": []},
            "get_shap_explanation": lambda **_: {"risk_score": CASE.risk_score},
            "detect_aml_patterns": lambda **_: {"patterns_detected": []},
            "compile_grounded_report": lambda **_: {"report": copy.deepcopy(report)},
            "validate_investigation_report": validate,
        },
    )
    return result, provider


def test_sar_agent_returns_the_report_compiled_from_evidence(correct: dict[str, Any]) -> None:
    report = correct["final_report"]
    name = {"report_hash": compute_report_hash(report)}
    result, provider = _run_sar(
        [
            RETRIEVE,
            _tool_result([("compile_grounded_report", IDS)]),
            _tool_result([("validate_investigation_report", {**IDS, "report": name})]),
            _final_result(json.dumps(name)),
        ],
        report,
    )
    assert result.final_status == "completed"
    assert result.validated is True
    assert result.deterministic_fallback_used is False
    assert result.final_report == report
    # The model sees the hash and the action. It does not have to copy the report.
    seen = "".join(str(message.content) for message in provider.calls[2])
    assert name["report_hash"] in seen and "ESCALATE_STR_REVIEW" in seen
    assert "sentence_bindings\\" not in seen


def test_sar_agent_cannot_compile_before_it_has_the_evidence(correct: dict[str, Any]) -> None:
    result, provider = _run_sar(
        [_tool_result([("compile_grounded_report", IDS)]), _final_result("{}")],
        correct["final_report"],
    )
    assert "Retrieve the evidence first" in str(provider.calls[1][-1].content)
    assert result.validated is False


def test_sar_agent_cannot_name_a_report_that_was_not_compiled(correct: dict[str, Any]) -> None:
    unknown = {"report_hash": "f" * 64}
    result, provider = _run_sar(
        [
            RETRIEVE,
            _tool_result([("validate_investigation_report", {**IDS, "report": unknown})]),
            _final_result(json.dumps(unknown)),
        ],
        correct["final_report"],
    )
    assert "Unknown report_hash" in str(provider.calls[2][-1].content)
    assert result.validated is False


def test_compile_tool_uses_the_deterministic_pipeline_and_saves_nothing(
    monkeypatch: pytest.MonkeyPatch, correct: dict[str, Any]
) -> None:
    seen: dict[str, Any] = {}

    def fake_run(dataset_id: str, record_id: str, **options: Any) -> dict[str, Any]:
        seen.update(options)
        return correct

    monkeypatch.setattr(sar_agent, "run_sar_investigation", fake_run)
    compile_report = sar_agent._resolve_executors(SETTINGS, None)["compile_grounded_report"]
    assert compile_report(**IDS)["report"] == correct["final_report"]
    assert seen == {"mode": "deterministic", "settings": SETTINGS, "persist": False}
