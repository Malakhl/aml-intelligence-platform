"""Phase 2.2 live four-agent probe with a long inference budget.

Try the real LangGraph run first. If the parallel fan-out cannot finish on CPU-only
inference, run the same four node functions sequentially on the same state so the live
per-agent behaviour, telemetry and verifier outcome can still be measured honestly.
"""

from __future__ import annotations

import importlib.util
import json
import sys
import tempfile
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
for entry in (str(ROOT / "backend" / "src"), str(ROOT)):
    if entry not in sys.path:
        sys.path.insert(0, entry)

from agents.graph import run_investigation  # noqa: E402
from agents.nodes.compliance_agent import compliance_agent_node  # noqa: E402
from agents.nodes.explainability_agent import explainability_agent_node  # noqa: E402
from agents.nodes.supervisor_narrator_agent import supervisor_narrator_agent_node  # noqa: E402
from agents.nodes.triage_agent import triage_agent_node  # noqa: E402
from agents.providers.ollama_adapter import OllamaLLMProvider  # noqa: E402
from core.config import Settings  # noqa: E402
from graph.pattern_detector import detect_graph_patterns  # noqa: E402

TIMEOUT = 600
OUT = Path(tempfile.gettempdir()) / "phase22_sequential.json"
RESULTS: dict[str, Any] = {"started_at": datetime.now(timezone.utc).isoformat(), "timeout_seconds": TIMEOUT}


def load_fixtures() -> Any:
    spec = importlib.util.spec_from_file_location(
        "p22_seq_fixtures", ROOT / "tests" / "unit" / "test_agents_deterministic.py"
    )
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def rows(payload: dict[str, Any]) -> list[dict[str, Any]]:
    out = []
    for t in payload.get("traces") or []:
        tu = t.get("token_usage") or {}
        out.append(
            {
                "agent": t.get("agent_name"),
                "iteration": t.get("iteration"),
                "provider": tu.get("provider"),
                "model": tu.get("model"),
                "llm_latency_ms": tu.get("latency_ms"),
                "prompt_tokens": tu.get("prompt_tokens"),
                "completion_tokens": tu.get("completion_tokens"),
                "output_present": bool(t.get("output_payload")),
            }
        )
    return out


def summarize(payload: dict[str, Any]) -> dict[str, Any]:
    return {
        "status": payload.get("status"),
        "grounding_verified": payload.get("grounding_verified"),
        "retry_count": payload.get("retry_count"),
        "grounding_warnings": payload.get("grounding_warnings"),
        "diagnostics": [
            {"code": d.get("code"), "claim_id": d.get("claim_id"), "message": str(d.get("message"))[:300]}
            for d in (payload.get("verification_result") or {}).get("diagnostics") or []
        ],
        "traces": rows(payload),
        "reflection_trace": payload.get("reflection_trace"),
        "final_report_executive_summary": (payload.get("final_report") or {}).get("executive_summary"),
    }


def main() -> None:
    fixtures = load_fixtures()
    settings = Settings()
    provider = OllamaLLMProvider(
        base_url=settings.ollama_base_url,
        model=settings.ollama_model or "",
        temperature=settings.llm_temperature,
        timeout_seconds=TIMEOUT,
    )
    assessment = fixtures._sample_paysim_assessment(risk_score=92.5)
    probe_settings = settings.model_copy(update={"llm_timeout_seconds": TIMEOUT})

    # 1) Real LangGraph run (parallel fan-out) with the long budget.
    try:
        t0 = time.perf_counter()
        live = run_investigation(
            assessment,
            provider=provider,
            settings=probe_settings,
            db_path=Path(tempfile.mkdtemp(prefix="p22_seq_graph_")) / "aml_ops.db",
            persist=True,
        )
        section = summarize(live)
        section["wall_latency_ms"] = round((time.perf_counter() - t0) * 1000.0, 3)
        RESULTS["graph_run"] = section
    except Exception as exc:  # noqa: BLE001
        RESULTS["graph_run"] = {"error_type": type(exc).__name__, "error": str(exc)[:500]}

    # 2) Sequential live node harness on the same state (fallback / cross-check).
    rules = settings.load_yaml_config("typologies.yaml")
    pattern_report = detect_graph_patterns(assessment.subgraph, settings=settings, typologies_cfg=rules)
    state: dict[str, Any] = {
        "investigation_id": "inv_paysim_phase22_sequential",
        "dataset_id": assessment.dataset_id.value,
        "record_id": assessment.record_id,
        "model_run_id": assessment.model_run_id,
        "execution_mode": "llm",
        "assessment": assessment,
        "pattern_report": pattern_report,
        "typology_rules": rules,
        "triage_findings": None,
        "explainability_report": None,
        "compliance_assessment": None,
        "final_report": None,
        "verification_result": None,
        "grounding_passed": False,
        "grounding_warnings": [],
        "retry_count": 0,
        "revision_feedback": None,
        "revision_feedback_target": None,
        "retry_target": None,
        "retry_pending": False,
        "reflection_trace": [],
        "traces": [],
    }
    for node in (triage_agent_node, explainability_agent_node, compliance_agent_node, supervisor_narrator_agent_node):
        try:
            t0 = time.perf_counter()
            update = node(state, provider=provider)  # type: ignore[arg-type]
            state.update(update)
            RESULTS.setdefault("sequential_steps", []).append(
                {
                    "node": node.__name__,
                    "wall_latency_ms": round((time.perf_counter() - t0) * 1000.0, 3),
                    "ok": True,
                }
            )
            # Persist progress after each node so a later timeout keeps earlier evidence.
            OUT.write_text(json.dumps(RESULTS, indent=2, default=str), encoding="utf-8")
        except Exception as exc:  # noqa: BLE001
            RESULTS.setdefault("sequential_steps", []).append(
                {"node": node.__name__, "ok": False, "error_type": type(exc).__name__, "error": str(exc)[:500]}
            )
            OUT.write_text(json.dumps(RESULTS, indent=2, default=str), encoding="utf-8")
            break

    RESULTS["sequential"] = {
        "grounding_verified": bool(state.get("grounding_passed")),
        "grounding_warnings": state.get("grounding_warnings"),
        "retry_count": state.get("retry_count"),
        "traces": rows({"traces": state.get("traces")}),
        "diagnostics": [
            {"code": d.get("code"), "claim_id": d.get("claim_id"), "message": str(d.get("message"))[:300]}
            for d in (state.get("verification_result") or {}).get("diagnostics") or []
        ],
        "reflection_trace": state.get("reflection_trace"),
        "final_report_executive_summary": (state.get("final_report") or {}).get("executive_summary"),
    }
    RESULTS["finished_at"] = datetime.now(timezone.utc).isoformat()


if __name__ == "__main__":
    try:
        main()
    except Exception:  # noqa: BLE001
        RESULTS["fatal_error"] = traceback.format_exc()
    finally:
        OUT.write_text(json.dumps(RESULTS, indent=2, default=str), encoding="utf-8")
        print(f"RESULT_FILE={OUT}")
        print(json.dumps({k: RESULTS.get(k) for k in ("graph_run", "sequential")}, indent=1, default=str)[:2500])
