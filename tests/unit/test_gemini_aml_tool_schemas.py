"""Read-only readiness checks for the 7 real AML tool schemas against Gemini.

These tests do not call any API. They record the exact structure that the Gemini
adapter sends today, including JSON Schema keywords Gemini may not accept.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

import httpx

from agents.aml_tools import CLOSED_COPILOT_TOOLS, build_tool_json_schemas
from agents.pattern_react_agent import (
    PATTERN_AGENT_TOOL_NAMES,
    _build_tool_definitions as _pattern_tool_definitions,
)
from agents.providers.base import (
    MAX_TOOL_PAYLOAD_CHARS,
    ConversationMessage,
    normalize_tool_definitions,
)
from agents.providers.gemini_adapter import GeminiLLMProvider
from agents.sar_react_agent import (
    SAR_AGENT_TOOL_NAMES,
    _SAR_TOOL_FUNCTIONS,
    _build_tool_definitions as _sar_tool_definitions,
)
from core.config import Settings

GEMINI_SECRET = "gemini-schema-secret-never-leak"
GEMINI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai"
MAX_TOOL_CALLS_PER_RESPONSE = 4

SAR_REQUIRED = {
    "get_case_subgraph": {"dataset_id", "record_id"},
    "get_shap_explanation": {"dataset_id", "record_id"},
    "detect_aml_patterns": {"dataset_id", "record_id"},
    "compile_grounded_report": {"dataset_id", "record_id"},
    "validate_investigation_report": {"dataset_id", "record_id", "report"},
}


def _settings() -> Settings:
    return Settings(_env_file=None, project_root=Path(__file__).resolve().parents[2])


def _by_name(definitions: list[Any]) -> dict[str, Any]:
    return {definition.name: definition for definition in definitions}


def _raw_schemas(registry: dict[str, Any]) -> dict[str, Any]:
    return {schema["name"]: schema for schema in build_tool_json_schemas(registry)}


def _gemini(handler: Any) -> GeminiLLMProvider:
    return GeminiLLMProvider(
        base_url=GEMINI_BASE_URL,
        api_key=GEMINI_SECRET,
        model="gemini-test-model",
        transport=httpx.MockTransport(handler),
    )


def _final_response() -> httpx.Response:
    return httpx.Response(
        200,
        json={
            "choices": [
                {
                    "message": {"role": "assistant", "content": "schema accepted"},
                    "finish_reason": "stop",
                }
            ],
            "usage": {"prompt_tokens": 1, "completion_tokens": 1},
        },
    )


def test_sar_tool_definitions_are_closed_and_complete() -> None:
    definitions = _by_name(_sar_tool_definitions())

    assert tuple(SAR_AGENT_TOOL_NAMES) == (
        "get_case_subgraph",
        "get_shap_explanation",
        "detect_aml_patterns",
        "compile_grounded_report",
        "validate_investigation_report",
    )
    assert set(definitions) == set(SAR_AGENT_TOOL_NAMES)
    for name, definition in definitions.items():
        params = definition.parameters
        assert params["type"] == "object"
        assert params["additionalProperties"] is False
        assert set(params["required"]) == SAR_REQUIRED[name]

    # The SAR wrapper replaces the opaque `Any` report with a compact object.
    report_property = definitions["validate_investigation_report"].parameters["properties"]["report"]
    assert report_property["type"] == "object"
    assert "InvestigationReport" in report_property["description"]


def test_pattern_tool_definitions_are_closed_and_complete() -> None:
    definitions = _by_name(_pattern_tool_definitions())

    assert tuple(PATTERN_AGENT_TOOL_NAMES) == (
        "get_case_subgraph",
        "detect_aml_patterns",
        "get_typology_rules",
    )
    assert set(definitions) == set(PATTERN_AGENT_TOOL_NAMES)
    for name in ("get_case_subgraph", "detect_aml_patterns"):
        params = definitions[name].parameters
        assert params["type"] == "object"
        assert params["additionalProperties"] is False
        assert set(params["required"]) == {"dataset_id", "record_id"}
    assert definitions["get_typology_rules"].parameters["required"] == []


def test_raw_schemas_contain_gemini_risk_keywords() -> None:
    sar = _raw_schemas({name: _SAR_TOOL_FUNCTIONS[name] for name in SAR_AGENT_TOOL_NAMES})
    pattern = _raw_schemas({name: CLOSED_COPILOT_TOOLS[name] for name in PATTERN_AGENT_TOOL_NAMES})

    # `default` is emitted for every optional argument today.
    for schema in (sar["get_case_subgraph"], pattern["get_case_subgraph"]):
        assert schema["parameters"]["properties"]["hops"]["default"] == 2
    typology = pattern["get_typology_rules"]["parameters"]["properties"]["dataset_id"]
    assert typology["default"] is None
    assert {"type": "string"} in typology["anyOf"]
    assert {"type": "null"} in typology["anyOf"]

    # The raw report parameter is an open `Any` schema before the SAR wrapper.
    assert sar["validate_investigation_report"]["parameters"]["properties"]["report"] == {}

    # No reference or composition keywords beyond the two recorded above.
    for schema in {**sar, **pattern}.values():
        text = json.dumps(schema["parameters"])
        for keyword in ("$ref", "$defs", "patternProperties", "oneOf", "allOf"):
            assert keyword not in text


def test_all_tools_normalize_and_fit_the_payload_budget() -> None:
    definitions = _sar_tool_definitions() + [
        definition
        for definition in _pattern_tool_definitions()
        if definition.name not in SAR_AGENT_TOOL_NAMES
    ]
    normalized = normalize_tool_definitions(definitions)

    assert [definition.name for definition in normalized] == [
        "get_case_subgraph",
        "get_shap_explanation",
        "detect_aml_patterns",
        "compile_grounded_report",
        "validate_investigation_report",
        "get_typology_rules",
    ]
    payload = [definition.to_openai_tool() for definition in normalized]
    assert len(json.dumps(payload, ensure_ascii=False)) < MAX_TOOL_PAYLOAD_CHARS


def test_gemini_request_preserves_schemas_without_sanitizing_keywords() -> None:
    requests: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(json.loads(request.content.decode("utf-8")))
        return _final_response()

    definitions = _sar_tool_definitions() + [
        definition
        for definition in _pattern_tool_definitions()
        if definition.name not in SAR_AGENT_TOOL_NAMES
    ]
    before = copy.deepcopy([definition.parameters for definition in definitions])
    _gemini(handler).complete_with_tools(
        messages=[ConversationMessage.user("List no tool calls.")],
        tools=definitions,
    )

    sent = requests[0]["tools"]
    assert len(sent) == 6
    assert sent == [definition.to_openai_tool() for definition in definitions]
    assert [definition.parameters for definition in definitions] == before
    assert "skip_thought_signature_validator" not in json.dumps(requests[0])
    assert GEMINI_SECRET not in json.dumps(requests[0])


def test_sar_report_schema_is_the_only_replaced_property() -> None:
    raw = _raw_schemas({name: _SAR_TOOL_FUNCTIONS[name] for name in SAR_AGENT_TOOL_NAMES})
    wrapped = _by_name(_sar_tool_definitions())

    for name in ("get_case_subgraph", "get_shap_explanation", "detect_aml_patterns"):
        assert wrapped[name].parameters == raw[name]["parameters"]
    validate_raw = copy.deepcopy(raw["validate_investigation_report"]["parameters"])
    validate_raw["properties"]["report"] = wrapped["validate_investigation_report"].parameters[
        "properties"
    ]["report"]
    assert wrapped["validate_investigation_report"].parameters == validate_raw
