"""Phase 2.2 live LLM integration validation probes.

Read-only with respect to protected assets: every investigation is persisted to a
throwaway SQLite file under the system temp directory. No secrets are printed.

Usage:
    .venv/Scripts/python.exe scripts/phase22_live_validation.py
"""

from __future__ import annotations

import copy
import importlib.util
import json
import tempfile
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, TypeVar

import httpx
from pydantic import BaseModel

ROOT = Path(__file__).resolve().parents[1]
import sys

for entry in (str(ROOT / "backend" / "src"), str(ROOT)):
    if entry not in sys.path:
        sys.path.insert(0, entry)

from agents.graph import run_investigation  # noqa: E402
from agents.providers.base import BaseLLMProvider, LLMCompletionResult  # noqa: E402
from agents.providers.deterministic import DeterministicLLMProvider  # noqa: E402
from agents.providers.ollama_adapter import OllamaLLMProvider  # noqa: E402
from agents.providers.openai_adapter import OpenAILLMProvider  # noqa: E402
from agents.state import InvestigationReport  # noqa: E402
from agents.verifier import verify_investigation_report  # noqa: E402
from core.config import Settings  # noqa: E402
from core.exceptions import ProviderConfigError  # noqa: E402
from domain.enums import LLMProviderKind  # noqa: E402
from graph.pattern_detector import detect_graph_patterns  # noqa: E402

TModel = TypeVar("TModel", bound=BaseModel)
OUT_PATH = Path(tempfile.gettempdir()) / "phase22_live_results.json"
# The configured 60 s budget was observed to time out on CPU inference; live probes use this budget.
PROBE_TIMEOUT_SECONDS = 300

RESULTS: dict[str, Any] = {"generated_at": datetime.now(timezone.utc).isoformat()}


def _load_fixtures() -> Any:
    spec = importlib.util.spec_from_file_location(
        "p22_fixtures", ROOT / "tests" / "unit" / "test_agents_deterministic.py"
    )
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def _trace_rows(payload: dict[str, Any]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for t in payload.get("traces") or []:
        tu = t.get("token_usage") or {}
        rows.append(
            {
                "agent": t.get("agent_name"),
                "iteration": t.get("iteration"),
                "provider": tu.get("provider"),
                "mode": tu.get("mode"),
                "model": tu.get("model"),
                "llm_latency_ms": tu.get("latency_ms"),
                "prompt_tokens": tu.get("prompt_tokens"),
                "completion_tokens": tu.get("completion_tokens"),
                "trace_latency_ms": t.get("latency_ms"),
                "output_payload_present": bool(t.get("output_payload")),
            }
        )
    return rows


def _diag_codes(payload: dict[str, Any]) -> dict[str, int]:
    codes: dict[str, int] = {}
    for d in (payload.get("verification_result") or {}).get("diagnostics") or []:
        codes[d.get("code", "UNKNOWN")] = codes.get(d.get("code", "UNKNOWN"), 0) + 1
    return codes


def _summarize_run(payload: dict[str, Any]) -> dict[str, Any]:
    return {
        "investigation_id": payload.get("investigation_id"),
        "execution_mode": payload.get("execution_mode"),
        "provider_name": payload.get("provider_name"),
        "status": payload.get("status"),
        "grounding_verified": payload.get("grounding_verified"),
        "retry_count": payload.get("retry_count"),
        "grounding_warnings": payload.get("grounding_warnings"),
        "diagnostic_codes": _diag_codes(payload),
        "recommended_action": payload.get("recommended_action"),
        "typology_ids": [t.get("typology_id") for t in (payload.get("final_report") or {}).get("typology_mapping") or []],
        "traces": _trace_rows(payload),
        "schema_validation_per_agent": {
            agent: ("PASS" if trace.get("output_payload") else "FAIL")
            for trace in (payload.get("traces") or [])
            for agent in [trace.get("agent_name")]
        },
        "reflection_trace": payload.get("reflection_trace"),
    }


class _TamperingProvider(BaseLLMProvider):
    """Delegates to a real provider and injects one controlled defect per targeted agent."""

    def __init__(self, inner: BaseLLMProvider, *, target: str, defect: str) -> None:
        self.inner = inner
        self.provider_name = f"{inner.provider_name}+injected_{defect}"
        self.model = getattr(inner, "model", None)
        self.target = target
        self.defect = defect
        self.calls = 0
        self.calls_by_model: dict[str, int] = {}

    def is_available(self) -> bool:
        return True

    def complete_structured(
        self,
        system_prompt: str,
        user_prompt: str,
        response_model: type[TModel],
        context_payload: dict[str, Any] | None = None,
    ) -> TModel:
        return response_model.model_validate(
            self.complete_structured_with_metadata(
                system_prompt, user_prompt, response_model, context_payload
            ).content
        )

    def complete_structured_with_metadata(
        self,
        system_prompt: str,
        user_prompt: str,
        response_model: type[TModel],
        context_payload: dict[str, Any] | None = None,
    ) -> LLMCompletionResult:
        envelope = self.inner.complete_structured_with_metadata(
            system_prompt, user_prompt, response_model, context_payload
        )
        content = copy.deepcopy(envelope.content)
        self.calls += 1
        model_name = response_model.__name__
        self.calls_by_model[model_name] = self.calls_by_model.get(model_name, 0) + 1
        first_call = self.calls_by_model[model_name] == 1
        if first_call and self.target == "narrator" and response_model is InvestigationReport:
            content["executive_summary"] = (
                f"{content.get('executive_summary', '')} The customer controls offshore shell companies."
            )
        if first_call and self.target == "triage" and response_model.__name__ == "TriageFindings":
            for claim in content.get("claims") or []:
                if claim.get("claim_id") == "tr_ps_tx_amount":
                    claim["rendered_statement"] = f"{claim['rendered_statement']} Injected drift."
        return envelope.model_copy(update={"content": content})


def main() -> None:
    fixtures = _load_fixtures()
    settings = Settings()
    RESULTS["settings"] = {
        "llm_provider": settings.llm_provider.value,
        "ollama_base_url": settings.ollama_base_url,
        "ollama_model": settings.ollama_model,
        "openai_base_url": settings.openai_base_url,
        "openai_model": settings.openai_model,
        "openai_key_configured": bool(settings.openai_api_key),
        "llm_timeout_seconds": settings.llm_timeout_seconds,
        "llm_temperature": settings.llm_temperature,
        "probe_timeout_seconds": PROBE_TIMEOUT_SECONDS,
    }
    probe_settings = settings.model_copy(update={"llm_timeout_seconds": PROBE_TIMEOUT_SECONDS})

    # --- Provider endpoint probes -------------------------------------------------
    with httpx.Client(base_url=settings.ollama_base_url, timeout=10.0) as client:
        t0 = time.perf_counter()
        tags = client.get("/api/tags")
        tags_latency = round((time.perf_counter() - t0) * 1000.0, 3)
        version = client.get("/api/version")
    tags_json = tags.json()
    model_names = [m.get("name") for m in tags_json.get("models", [])]
    RESULTS["ollama_endpoint"] = {
        "tags_status": tags.status_code,
        "tags_latency_ms": tags_latency,
        "version_status": version.status_code,
        "version": version.json().get("version") if version.status_code == 200 else None,
        "model_names": model_names,
        "configured_model": settings.ollama_model,
        "configured_model_present": settings.ollama_model in model_names,
    }

    # --- Minimal structured completion -------------------------------------------
    class _Probe(BaseModel):
        status: str
        risk_bucket: str

    probe_provider = OllamaLLMProvider(
        base_url=settings.ollama_base_url,
        model=settings.ollama_model or "",
        temperature=settings.llm_temperature,
        timeout_seconds=settings.llm_timeout_seconds,
    )
    t0 = time.perf_counter()
    envelope = probe_provider.complete_structured_with_metadata(
        "You are a JSON-only connectivity probe. Reply only with the requested JSON object.",
        'Return {"status": "ok", "risk_bucket": "medium"}.',
        _Probe,
    )
    RESULTS["minimal_completion"] = {
        "provider": envelope.provider,
        "model": envelope.model,
        "content": envelope.content,
        "latency_ms": envelope.latency_ms,
        "wall_latency_ms": round((time.perf_counter() - t0) * 1000.0, 3),
        "prompt_tokens": envelope.prompt_tokens,
        "completion_tokens": envelope.completion_tokens,
        "is_available": probe_provider.is_available(),
    }

    # --- OpenAI config-only validation -------------------------------------------
    openai_probe: dict[str, Any] = {
        "api_key_configured": bool(settings.openai_api_key),
        "model_configured": bool(settings.openai_model),
        "real_api_call_attempted": False,
        "note": "No credentials configured, so no live OpenAI call was made."
        if not settings.openai_api_key
        else "Credentials present; live call deferred to explicit approval.",
    }
    try:
        OpenAILLMProvider(
            base_url=settings.openai_base_url,
            api_key=None,
            model=None,
        )
    except ProviderConfigError as exc:
        openai_probe["missing_credentials_guard"] = str(exc)
    RESULTS["openai_config"] = openai_probe

    live_provider = OllamaLLMProvider(
        base_url=settings.ollama_base_url,
        model=settings.ollama_model or "",
        temperature=settings.llm_temperature,
        timeout_seconds=PROBE_TIMEOUT_SECONDS,
    )
    assessment = fixtures._sample_paysim_assessment(risk_score=92.5)

    # --- Four-agent live integration ---------------------------------------------
    try:
        t0 = time.perf_counter()
        live = run_investigation(
            assessment,
            provider=live_provider,
            settings=probe_settings,
            db_path=Path(tempfile.mkdtemp(prefix="p22_live_")) / "aml_ops.db",
            persist=True,
        )
        summary = _summarize_run(live)
        summary["wall_latency_ms"] = round((time.perf_counter() - t0) * 1000.0, 3)
        summary["persisted_status"] = (live.get("persisted") or {}).get("status")
        summary["persisted_trace_count"] = len((live.get("persisted") or {}).get("traces") or [])
        RESULTS["four_agent_live"] = summary
    except Exception as exc:  # noqa: BLE001 - recorded verbatim as an honest failure
        RESULTS["four_agent_live"] = {
            "error_type": type(exc).__name__,
            "error": str(exc)[:2000],
            "traceback_tail": traceback.format_exc()[-2000:],
        }

    # --- Deterministic baseline used by the verifier tamper probes -----------------
    det_provider = DeterministicLLMProvider()
    det = run_investigation(assessment, provider=det_provider, settings=settings, persist=False)
    rules = settings.load_yaml_config("typologies.yaml")
    pattern_report = detect_graph_patterns(assessment.subgraph, settings=settings, typologies_cfg=rules)
    report = det["final_report"]
    used = {
        c["claim_id"]
        for c in [
            *report["summary_claims"],
            *report["typology_claims"],
            *report["next_step_claims"],
        ]
    }
    extra_claims = [
        c
        for c in [*(det["triage_findings"]["claims"]), *(det["explainability_report"]["claims"])]
        if c["claim_id"] not in used
    ]
    RESULTS["deterministic_baseline"] = _summarize_run(det)

    def _verify(mutated: dict[str, Any]) -> dict[str, Any]:
        res = verify_investigation_report(
            mutated, assessment, pattern_report, rules, extra_claims=copy.deepcopy(extra_claims)
        )
        return {
            "passed": res.passed,
            "codes": [d.code for d in res.diagnostics],
            "warnings": res.warnings,
        }

    adversarial: list[dict[str, Any]] = []

    m = copy.deepcopy(report)
    m["summary_claims"][0]["evidence_refs"][0]["source_path"] = "subgraph.nodes[0].in_degree_window"
    adversarial.append({"name": "fabricated_evidence_path", **_verify(m)})

    m = copy.deepcopy(report)
    m["summary_claims"][0]["evidence_refs"][0]["record_id"] = "UNKNOWN_ACCOUNT_999"
    m["summary_claims"][0]["proposition"]["subject_id"] = "UNKNOWN_ACCOUNT_999"
    adversarial.append({"name": "wrong_entity_id", **_verify(m)})

    m = copy.deepcopy(report)
    m["summary_claims"][0]["evidence_refs"][0]["expected_value"] = 0.123456
    adversarial.append({"name": "fabricated_evidence_value", **_verify(m)})

    m = copy.deepcopy(report)
    original_text = m["summary_claims"][0]["rendered_statement"]
    drifted = f"{original_text} The customer controls offshore shell companies."
    m["summary_claims"][0]["rendered_statement"] = drifted
    for b in m["sentence_bindings"]:
        if b["section"] == "executive_summary" and b["supporting_claim_ids"] == [
            m["summary_claims"][0]["claim_id"]
        ]:
            b["text"] = drifted
    m["executive_summary"] = m["executive_summary"].replace(original_text, drifted)
    adversarial.append({"name": "canonical_wording_mismatch", **_verify(m)})

    m = copy.deepcopy(report)
    m["typology_mapping"][0]["typology_id"] = "NO_TYPOLOGY_MATCH"
    m["typology_mapping"][0]["typology_label"] = "No Configured Typology Threshold Met"
    adversarial.append({"name": "false_no_typology_match", **_verify(m)})

    m = copy.deepcopy(report)
    m["typology_mapping"][0]["typology_id"] = "FABRICATED_TYPOLOGY_X"
    adversarial.append({"name": "unsupported_typology_id", **_verify(m)})

    RESULTS["adversarial_verifier"] = adversarial

    # --- Transport-level malformed responses (simulated HTTP transport) -----------
    def _provider_with_body(body: str, *, content_key: str = "message") -> OllamaLLMProvider:
        def handler(request: httpx.Request) -> httpx.Response:
            if request.url.path == "/api/tags":
                return httpx.Response(200, json={"models": [{"name": "probe"}]})
            if content_key == "message":
                return httpx.Response(200, json={"message": {"content": body}})
            return httpx.Response(200, json={"choices": [{"message": {"content": body}}]})

        return OllamaLLMProvider(
            base_url="http://localhost:11434",
            model="probe",
            transport=httpx.MockTransport(handler),
        )

    transport_probes: list[dict[str, Any]] = []
    for name, body in (("invalid_json", "not-json{"), ("missing_required_fields", "{}")):
        try:
            _provider_with_body(body).complete_structured_with_metadata("s", "u", _Probe)
            transport_probes.append({"name": name, "raised": None})
        except ProviderConfigError as exc:
            transport_probes.append({"name": name, "raised": "ProviderConfigError", "message": str(exc)[:400]})
    RESULTS["transport_malformed"] = transport_probes

    # --- Provider unavailable before graph entry ----------------------------------
    unavailable_settings = settings.model_copy(
        update={
            "llm_provider": LLMProviderKind.OLLAMA,
            "ollama_base_url": "http://127.0.0.1:9",
        }
    )
    try:
        run_investigation(
            assessment,
            provider=OllamaLLMProvider(base_url="http://127.0.0.1:9", model="qwen2.5:3b", timeout_seconds=1),
            settings=unavailable_settings,
            db_path=Path(tempfile.mkdtemp(prefix="p22_unavail_")) / "aml_ops.db",
            persist=True,
        )
        RESULTS["provider_unavailable_guard"] = {"raised": None}
    except ProviderConfigError as exc:
        RESULTS["provider_unavailable_guard"] = {"raised": "ProviderConfigError", "message": str(exc)}

    # --- Provider failure during graph execution (real socket, 1 ms timeout) ------
    class _MidGraphFailure(OllamaLLMProvider):
        def is_available(self) -> bool:  # pretend the endpoint is healthy
            return True

    mid_db = Path(tempfile.mkdtemp(prefix="p22_midfail_")) / "aml_ops.db"
    try:
        run_investigation(
            assessment,
            provider=_MidGraphFailure(
                base_url=settings.ollama_base_url,
                model=settings.ollama_model or "",
                timeout_seconds=0.001,
            ),
            settings=settings,
            db_path=mid_db,
            persist=True,
        )
        RESULTS["mid_graph_failure"] = {"raised": None, "db_written": mid_db.exists()}
    except ProviderConfigError as exc:
        RESULTS["mid_graph_failure"] = {
            "raised": "ProviderConfigError",
            "message": str(exc)[:400],
            "db_written": mid_db.exists(),
        }
    except Exception as exc:  # noqa: BLE001
        RESULTS["mid_graph_failure"] = {
            "raised": type(exc).__name__,
            "message": str(exc)[:400],
            "db_written": mid_db.exists(),
        }

    # --- Live retry & reflection (narrator-owned defect) --------------------------
    try:
        narrator_tamper = _TamperingProvider(live_provider, target="narrator", defect="narrator_prose")
        narrator_run = run_investigation(
            assessment,
            provider=narrator_tamper,
            settings=probe_settings,
            db_path=Path(tempfile.mkdtemp(prefix="p22_nretry_")) / "aml_ops.db",
            persist=True,
        )
        RESULTS["retry_narrator"] = _summarize_run(narrator_run)
        RESULTS["retry_narrator"]["injected_defect"] = "offshore shell companies appended to pass 1 executive_summary"
    except Exception as exc:  # noqa: BLE001
        RESULTS["retry_narrator"] = {"error_type": type(exc).__name__, "error": str(exc)[:2000]}

    # --- Live retry & reflection (triage-owned defect) ---------------------------
    try:
        triage_tamper = _TamperingProvider(live_provider, target="triage", defect="triage_claim_text")
        triage_run = run_investigation(
            assessment,
            provider=triage_tamper,
            settings=probe_settings,
            db_path=Path(tempfile.mkdtemp(prefix="p22_tretry_")) / "aml_ops.db",
            persist=True,
        )
        RESULTS["retry_triage"] = _summarize_run(triage_run)
        RESULTS["retry_triage"]["injected_defect"] = "claim tr_ps_tx_amount rendered_statement drift on pass 1"
    except Exception as exc:  # noqa: BLE001
        RESULTS["retry_triage"] = {"error_type": type(exc).__name__, "error": str(exc)[:2000]}

    # --- Live retry & reflection (compliance-owned defect) -----------------------
    class _ComplianceTamperingProvider(_TamperingProvider):
        def complete_structured_with_metadata(self, system_prompt, user_prompt, response_model, context_payload=None):  # type: ignore[override]
            envelope = self.inner.complete_structured_with_metadata(
                system_prompt, user_prompt, response_model, context_payload
            )
            content = copy.deepcopy(envelope.content)
            self.calls += 1
            self.calls_by_model[response_model.__name__] = self.calls_by_model.get(response_model.__name__, 0) + 1
            if self.calls_by_model[response_model.__name__] == 1 and response_model.__name__ == "ComplianceAssessment":
                for claim in content.get("claims") or []:
                    if claim.get("claim_id") == "cp_disposition":
                        claim["rendered_statement"] = f"{claim['rendered_statement']} Injected drift."
            return envelope.model_copy(update={"content": content})

    try:
        compliance_tamper = _ComplianceTamperingProvider(
            live_provider, target="compliance", defect="compliance_claim_text"
        )
        compliance_run = run_investigation(
            assessment,
            provider=compliance_tamper,
            settings=probe_settings,
            db_path=Path(tempfile.mkdtemp(prefix="p22_cretry_")) / "aml_ops.db",
            persist=True,
        )
        RESULTS["retry_compliance"] = _summarize_run(compliance_run)
        RESULTS["retry_compliance"]["injected_defect"] = "claim cp_disposition rendered_statement drift on pass 1"
    except Exception as exc:  # noqa: BLE001
        RESULTS["retry_compliance"] = {"error_type": type(exc).__name__, "error": str(exc)[:2000]}

    # --- Deterministic bounded no-op retry ---------------------------------------
    class _PersistentDeterministicDrift(DeterministicLLMProvider):
        provider_name = "deterministic+injected_drift"

        def complete_structured(self, system_prompt, user_prompt, response_model, context_payload=None):  # type: ignore[override]
            payload = copy.deepcopy(context_payload or {})
            if response_model.__name__ == "TriageFindings":
                for claim in payload.get("claims") or []:
                    if claim.get("claim_id") == "tr_ps_tx_amount":
                        claim["rendered_statement"] = f"{claim['rendered_statement']} Persistent drift."
            return response_model.model_validate(payload)

    det_retry = run_investigation(
        assessment,
        provider=_PersistentDeterministicDrift(),
        settings=settings,
        db_path=Path(tempfile.mkdtemp(prefix="p22_detretry_")) / "aml_ops.db",
        persist=True,
    )
    RESULTS["retry_deterministic_noop"] = _summarize_run(det_retry)
    RESULTS["retry_deterministic_noop"]["injected_defect"] = "persistent triage claim drift (payload is pure)"
    RESULTS["retry_deterministic_noop"]["v1_v2_identical_summary"] = (
        len({(r.get("draft_executive_summary") or "") for r in (det_retry.get("reflection_trace") or [])}) <= 1
    )

    # --- Assertions that make the evidence machine-checkable ---------------------
    checks: list[dict[str, Any]] = []

    def check(name: str, ok: bool, detail: Any = None) -> None:
        checks.append({"check": name, "ok": bool(ok), "detail": detail})

    check("ollama_tags_200", RESULTS["ollama_endpoint"]["tags_status"] == 200)
    check("configured_model_present", RESULTS["ollama_endpoint"]["configured_model_present"])
    check(
        "minimal_completion_telemetry",
        all(
            RESULTS["minimal_completion"].get(k) is not None
            for k in ("model", "latency_ms", "prompt_tokens", "completion_tokens")
        ),
        RESULTS["minimal_completion"],
    )
    live_ok = "error_type" not in RESULTS["four_agent_live"]
    check("live_four_agent_completed", live_ok, RESULTS["four_agent_live"].get("status"))
    if live_ok:
        check(
            "live_four_agent_all_four_agents",
            {t["agent"] for t in RESULTS["four_agent_live"]["traces"]}
            == {
                "triage_agent",
                "explainability_agent",
                "compliance_agent",
                "supervisor_narrator_agent",
            },
        )
        check("live_retry_count_bounded", RESULTS["four_agent_live"]["retry_count"] <= 1)
    for item in adversarial:
        check(f"verifier_blocks_{item['name']}", item["passed"] is False, item["codes"])
    check("provider_guard_before_graph", RESULTS["provider_unavailable_guard"].get("raised") == "ProviderConfigError")
    check(
        "mid_graph_failure_never_persists",
        RESULTS["mid_graph_failure"].get("db_written") is False,
        RESULTS["mid_graph_failure"],
    )
    for key in ("retry_narrator", "retry_triage", "retry_compliance"):
        section = RESULTS[key]
        if "error_type" not in section:
            check(f"{key}_bounded", section["retry_count"] <= 1, section["retry_count"])
            check(f"{key}_reflection_v1_v2", len(section["reflection_trace"] or []) >= 1)
    RESULTS["checks"] = checks


if __name__ == "__main__":
    try:
        main()
    except Exception:  # noqa: BLE001 - always persist the partial evidence
        RESULTS["fatal_error"] = traceback.format_exc()
    finally:
        OUT_PATH.write_text(json.dumps(RESULTS, indent=2, default=str), encoding="utf-8")
        failed = [c for c in RESULTS.get("checks", []) if not c["ok"]]
        print(f"RESULT_FILE={OUT_PATH}")
        print(f"CHECKS_TOTAL={len(RESULTS.get('checks', []))} FAILED={len(failed)}")
        for item in failed:
            print(f"FAILED_CHECK={item['check']} detail={json.dumps(item.get('detail'), default=str)[:300]}")
        if RESULTS.get("fatal_error"):
            print(RESULTS["fatal_error"][-3000:])
