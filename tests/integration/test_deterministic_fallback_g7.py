"""Phase G7: integration-oriented tests for deterministic SAR and Pattern fallbacks.

These tests use mocked Gemini HTTP transports (`httpx.MockTransport`) and the
pure synthetic `_sample_paysim_assessment()` fixture. Only `_score_case_with_track`
is replaced; `run_sar_investigation(..., mode="deterministic", persist=False)`,
`detect_graph_patterns`, and `validate_investigation_report` run their real
production code paths in-memory with zero SQLite, Neo4j, or real AML dataset access.
"""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import httpx
import pytest

import agents.aml_tools as aml_tools
import agents.sar_react_agent as sar_module
from agents.pattern_react_agent import run_pattern_react_agent
from agents.providers.gemini_adapter import GeminiLLMProvider
from agents.sar_react_agent import run_sar_react_agent
from agents.verifier import compute_report_hash
from core.config import Settings
from core.exceptions import ProviderConfigError
from domain.enums import GraphOntology
from graph.pattern_detector import detect_graph_patterns
from storage.repositories import InvestigationRepository
from tests.unit.test_agents_deterministic import _sample_paysim_assessment

GEMINI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai"
GEMINI_SECRET = "gemini-g7-fallback-secret-never-leak"


def _settings(**overrides: Any) -> Settings:
    values: dict[str, Any] = {
        "sar_agent_max_iterations": 4,
        "pattern_agent_max_iterations": 4,
        "pattern_agent_deterministic_fallback": True,
    }
    values.update(overrides)
    return Settings(_env_file=None, project_root=Path(__file__).resolve().parents[2], **values)


def _failing_gemini(counter: dict[str, int], *, status_code: int = 500) -> GeminiLLMProvider:
    def handler(_: httpx.Request) -> httpx.Response:
        counter["calls"] += 1
        return httpx.Response(status_code, text="simulated gemini outage")

    return GeminiLLMProvider(
        base_url=GEMINI_BASE_URL,
        api_key=GEMINI_SECRET,
        model="gemini-test-model",
        transport=httpx.MockTransport(handler),
    )


def _forbid_persistence(monkeypatch: pytest.MonkeyPatch) -> None:
    def _blocked(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("Persistence must never be invoked during deterministic fallback tests")

    monkeypatch.setattr(InvestigationRepository, "save_investigation", _blocked)


def _unused_executor(**_: Any) -> dict[str, Any]:
    raise AssertionError("No ReAct tool executor should run after immediate Gemini failure")


def _sar_unused_executors() -> dict[str, Any]:
    return {
        "get_case_subgraph": _unused_executor,
        "get_shap_explanation": _unused_executor,
        "detect_aml_patterns": _unused_executor,
        "validate_investigation_report": _unused_executor,
    }


def _bind_synthetic_assessment(monkeypatch: pytest.MonkeyPatch) -> Any:
    assessment = _sample_paysim_assessment()

    def _fake_score(
        ds_id: Any,
        record_id: str,
        active: Settings,
        *,
        hops: int = 2,
        max_nodes: int = 120,
        top_k: int = 10,
    ) -> Any:
        del active, hops, max_nodes, top_k
        assert ds_id.value == assessment.dataset_id.value
        assert str(record_id) == str(assessment.record_id)
        return assessment

    monkeypatch.setattr(aml_tools, "_score_case_with_track", _fake_score)
    return assessment


# --------------------------------------------------------------------------- SAR


def test_sar_gemini_failure_runs_real_deterministic_fallback_and_validates(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _forbid_persistence(monkeypatch)
    assessment = _bind_synthetic_assessment(monkeypatch)
    settings = _settings()
    gemini_calls = {"calls": 0}
    run_calls: list[dict[str, Any]] = []
    validate_calls: list[tuple[str, str]] = []

    real_run = aml_tools.run_sar_investigation
    real_validate = aml_tools.validate_investigation_report

    def spy_run(
        dataset_id: str,
        record_id: str,
        mode: str = "auto",
        *,
        settings: Settings | None = None,
        persist: bool = True,
    ) -> dict[str, Any]:
        run_calls.append({"dataset_id": dataset_id, "record_id": record_id, "mode": mode, "persist": persist})
        return real_run(dataset_id, record_id, mode=mode, settings=settings, persist=persist)

    def spy_validate(
        dataset_id: str,
        record_id: str,
        report: Any,
        *,
        settings: Settings | None = None,
    ) -> dict[str, Any]:
        validate_calls.append((dataset_id, record_id))
        return real_validate(dataset_id, record_id, report, settings=settings)

    monkeypatch.setattr(sar_module, "run_sar_investigation", spy_run)
    monkeypatch.setattr(sar_module, "validate_investigation_report", spy_validate)

    result = run_sar_react_agent(
        "paysim",
        assessment.record_id,
        settings=settings,
        provider=_failing_gemini(gemini_calls),
        tool_executors=_sar_unused_executors(),
    )

    assert gemini_calls["calls"] == 1
    assert run_calls == [
        {
            "dataset_id": "paysim",
            "record_id": assessment.record_id,
            "mode": "deterministic",
            "persist": False,
        }
    ]
    assert validate_calls == [("paysim", assessment.record_id)]
    assert result.final_status == "deterministic_fallback"
    assert result.deterministic_fallback_used is True
    assert result.provider == "deterministic"
    assert result.requested_provider == "gemini"
    assert result.actual_provider == "deterministic"
    assert result.validated is True
    assert result.final_report is not None
    assert result.validation_result is not None
    assert result.validation_result["passed"] is True
    assert result.validation_result["validation_binding_verified"] is True
    assert result.validation_binding is not None
    assert result.validation_binding["source"] == "deterministic_fallback"
    assert result.validation_binding["dataset_id"] == "paysim"
    assert result.validation_binding["record_id"] == assessment.record_id
    assert result.validation_binding["report_hash"] == compute_report_hash(result.final_report)
    assert GEMINI_SECRET not in result.model_dump_json()


def test_sar_tampered_fallback_report_rejected_by_real_verifier(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _forbid_persistence(monkeypatch)
    assessment = _bind_synthetic_assessment(monkeypatch)
    settings = _settings()
    gemini_calls = {"calls": 0}
    real_run = aml_tools.run_sar_investigation

    def tampered_run(
        dataset_id: str,
        record_id: str,
        mode: str = "auto",
        *,
        settings: Settings | None = None,
        persist: bool = True,
    ) -> dict[str, Any]:
        payload = real_run(dataset_id, record_id, mode=mode, settings=settings, persist=persist)
        report = copy.deepcopy(payload["final_report"])
        # Tamper with a numeric claim value so the real closed-world verifier rejects it.
        for claim in report.get("summary_claims") or []:
            if claim.get("proposition", {}).get("predicate") == "HAS_RISK_SCORE":
                claim["proposition"]["value"] = 999.0
                break
        else:
            report["summary_claims"][0]["proposition"]["value"] = 999.0
        payload["final_report"] = report
        return payload

    monkeypatch.setattr(sar_module, "run_sar_investigation", tampered_run)
    monkeypatch.setattr(sar_module, "validate_investigation_report", aml_tools.validate_investigation_report)

    result = run_sar_react_agent(
        "paysim",
        assessment.record_id,
        settings=settings,
        provider=_failing_gemini(gemini_calls),
        tool_executors=_sar_unused_executors(),
    )

    assert gemini_calls["calls"] == 1
    assert result.final_status == "deterministic_fallback"
    assert result.validated is False
    assert result.final_report is None
    assert result.validation_result is not None
    assert result.validation_result["passed"] is False
    assert result.validation_binding is not None
    assert result.validation_binding["outcome"] == "failed"


@pytest.mark.parametrize("mismatch_field", ["dataset_id", "record_id", "report_hash"])
def test_sar_fallback_validation_binding_mismatch_rejected(
    monkeypatch: pytest.MonkeyPatch,
    mismatch_field: str,
) -> None:
    _forbid_persistence(monkeypatch)
    assessment = _bind_synthetic_assessment(monkeypatch)
    settings = _settings()
    gemini_calls = {"calls": 0}
    real_validate = aml_tools.validate_investigation_report

    def mismatched_validate(
        dataset_id: str,
        record_id: str,
        report: Any,
        *,
        settings: Settings | None = None,
    ) -> dict[str, Any]:
        validation = real_validate(dataset_id, record_id, report, settings=settings)
        if mismatch_field == "dataset_id":
            validation["dataset_id"] = "elliptic"
        elif mismatch_field == "record_id":
            validation["record_id"] = "wrong_record_id"
        else:
            validation["report_hash"] = "0" * 64
        return validation

    monkeypatch.setattr(sar_module, "run_sar_investigation", aml_tools.run_sar_investigation)
    monkeypatch.setattr(sar_module, "validate_investigation_report", mismatched_validate)

    result = run_sar_react_agent(
        "paysim",
        assessment.record_id,
        settings=settings,
        provider=_failing_gemini(gemini_calls),
        tool_executors=_sar_unused_executors(),
    )

    assert gemini_calls["calls"] == 1
    assert result.final_status == "deterministic_fallback"
    assert result.validated is False
    assert result.final_report is None
    assert result.validation_result is not None
    assert result.validation_result["passed"] is False
    assert result.validation_result["validation_binding_verified"] is False
    assert "mismatch" in " ".join(result.validation_result["warnings"]).lower()


def test_sar_fallback_validation_exception_never_exposes_report(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _forbid_persistence(monkeypatch)
    assessment = _bind_synthetic_assessment(monkeypatch)
    settings = _settings()
    gemini_calls = {"calls": 0}

    def exploding_validate(*args: Any, **kwargs: Any) -> dict[str, Any]:
        raise RuntimeError("simulated verifier outage")

    monkeypatch.setattr(sar_module, "run_sar_investigation", aml_tools.run_sar_investigation)
    monkeypatch.setattr(sar_module, "validate_investigation_report", exploding_validate)

    result = run_sar_react_agent(
        "paysim",
        assessment.record_id,
        settings=settings,
        provider=_failing_gemini(gemini_calls),
        tool_executors=_sar_unused_executors(),
    )

    assert gemini_calls["calls"] == 1
    assert result.final_status == "deterministic_fallback"
    assert result.validated is False
    assert result.final_report is None
    assert result.validation_result is not None
    assert result.validation_result["passed"] is False
    assert "simulated verifier outage" in " ".join(result.validation_result["warnings"])


# ----------------------------------------------------------------------- Pattern


def _pattern_executors(assessment: Any, settings: Settings, calls: list[str]) -> dict[str, Any]:
    rules = settings.load_yaml_config("typologies.yaml")

    def detect(dataset_id: str, record_id: str) -> dict[str, Any]:
        calls.append("detect_aml_patterns")
        report = detect_graph_patterns(
            assessment.subgraph,
            settings=settings,
            typologies_cfg=rules,
        )
        return report.model_dump(mode="json")

    def typologies(dataset_id: str | None = None) -> dict[str, Any]:
        calls.append("get_typology_rules")
        return rules

    return {
        "get_case_subgraph": _unused_executor,
        "detect_aml_patterns": detect,
        "get_typology_rules": typologies,
    }


def test_pattern_gemini_failure_runs_real_detector_without_llm_interpretation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _forbid_persistence(monkeypatch)
    assessment = _sample_paysim_assessment()
    settings = _settings()
    gemini_calls = {"calls": 0}
    tool_calls: list[str] = []

    expected = detect_graph_patterns(
        assessment.subgraph,
        settings=settings,
        typologies_cfg=settings.load_yaml_config("typologies.yaml"),
    )

    result = run_pattern_react_agent(
        "paysim",
        assessment.record_id,
        settings=settings,
        provider=_failing_gemini(gemini_calls),
        tool_executors=_pattern_executors(assessment, settings, tool_calls),
    )

    assert gemini_calls["calls"] == 1
    assert tool_calls == ["detect_aml_patterns", "get_typology_rules"]
    assert result.final_status == "deterministic_fallback"
    assert result.deterministic_fallback_used is True
    assert result.provider == "deterministic"
    assert result.requested_provider == "gemini"
    assert result.actual_provider == "deterministic"
    assert result.analyst_interpretation is None
    assert result.llm_declared_pattern_types == []
    assert result.execution_trace == []
    assert result.detected_patterns == expected.patterns_detected
    assert len(result.evidence_references) == len(expected.patterns_detected)
    for ref, finding in zip(result.evidence_references, expected.patterns_detected, strict=True):
        assert ref.source == "deterministic_pattern_detector"
        assert ref.pattern_type == finding.pattern_type.value
        assert ref.case_id == finding.case_id


@pytest.mark.parametrize("bad_field", ["dataset_id", "case_id", "graph_ontology"])
def test_pattern_fallback_rejects_mismatched_detector_report(
    monkeypatch: pytest.MonkeyPatch,
    bad_field: str,
) -> None:
    _forbid_persistence(monkeypatch)
    assessment = _sample_paysim_assessment()
    settings = _settings()
    gemini_calls = {"calls": 0}
    rules = settings.load_yaml_config("typologies.yaml")

    def bad_detect(dataset_id: str, record_id: str) -> dict[str, Any]:
        payload = detect_graph_patterns(
            assessment.subgraph,
            settings=settings,
            typologies_cfg=rules,
        ).model_dump(mode="json")
        if bad_field == "dataset_id":
            payload["dataset_id"] = "elliptic"
        elif bad_field == "case_id":
            payload["case_id"] = "wrong_case_id"
        else:
            payload["graph_ontology"] = GraphOntology.TRANSACTION_DEPENDENCY_GRAPH.value
        return payload

    with pytest.raises(ProviderConfigError, match="does not match"):
        run_pattern_react_agent(
            "paysim",
            assessment.record_id,
            settings=settings,
            provider=_failing_gemini(gemini_calls),
            tool_executors={
                "get_case_subgraph": _unused_executor,
                "detect_aml_patterns": bad_detect,
                "get_typology_rules": lambda **_: rules,
            },
        )
    assert gemini_calls["calls"] == 1


def test_pattern_fallback_detector_exception_propagates_safely(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _forbid_persistence(monkeypatch)
    assessment = _sample_paysim_assessment()
    settings = _settings()
    gemini_calls = {"calls": 0}

    def exploding_detect(dataset_id: str, record_id: str) -> dict[str, Any]:
        raise RuntimeError("simulated detector outage")

    with pytest.raises(RuntimeError, match="simulated detector outage"):
        run_pattern_react_agent(
            "paysim",
            assessment.record_id,
            settings=settings,
            provider=_failing_gemini(gemini_calls),
            tool_executors={
                "get_case_subgraph": _unused_executor,
                "detect_aml_patterns": exploding_detect,
                "get_typology_rules": lambda **_: settings.load_yaml_config("typologies.yaml"),
            },
        )
    assert gemini_calls["calls"] == 1
