"""Phase 2.2 live per-agent claim verification probe (triage, explainability, compliance).

Runs the three upstream agent nodes sequentially with a long budget, keeps every trace,
and verifies each agent's own claims with `agents.verifier.verify_claims`.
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

from agents.nodes.compliance_agent import compliance_agent_node  # noqa: E402
from agents.nodes.explainability_agent import explainability_agent_node  # noqa: E402
from agents.nodes.triage_agent import triage_agent_node  # noqa: E402
from agents.providers.ollama_adapter import OllamaLLMProvider  # noqa: E402
from agents.verifier import verify_claims  # noqa: E402
from core.config import Settings  # noqa: E402
from graph.pattern_detector import detect_graph_patterns  # noqa: E402

TIMEOUT = 600
OUT = Path(tempfile.gettempdir()) / "phase22_live_claims.json"
RESULTS: dict[str, Any] = {"started_at": datetime.now(timezone.utc).isoformat(), "timeout_seconds": TIMEOUT}


def main() -> None:
    spec = importlib.util.spec_from_file_location(
        "p22_claims_fixtures", ROOT / "tests" / "unit" / "test_agents_deterministic.py"
    )
    fixtures = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(fixtures)

    settings = Settings()
    provider = OllamaLLMProvider(
        base_url=settings.ollama_base_url,
        model=settings.ollama_model or "",
        temperature=settings.llm_temperature,
        timeout_seconds=TIMEOUT,
    )
    assessment = fixtures._sample_paysim_assessment(risk_score=92.5)
    rules = settings.load_yaml_config("typologies.yaml")
    pattern_report = detect_graph_patterns(assessment.subgraph, settings=settings, typologies_cfg=rules)

    state: dict[str, Any] = {
        "investigation_id": "inv_paysim_phase22_claims",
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

    payload_key = {
        "triage_agent_node": "triage_findings",
        "explainability_agent_node": "explainability_report",
        "compliance_agent_node": "compliance_assessment",
    }
    steps: list[dict[str, Any]] = []
    RESULTS["agents"] = steps

    for node in (triage_agent_node, explainability_agent_node, compliance_agent_node):
        entry: dict[str, Any] = {"agent": node.__name__}
        try:
            t0 = time.perf_counter()
            update = node(state, provider=provider)  # type: ignore[arg-type]
            entry["wall_latency_ms"] = round((time.perf_counter() - t0) * 1000.0, 3)
            state.update(update)
            trace = (update.get("traces") or [{}])[0]
            usage = trace.get("token_usage") or {}
            payload = state.get(payload_key[node.__name__]) or {}
            claims = payload.get("claims") or []
            verification = verify_claims(claims, assessment, pattern_report, rules)
            entry.update(
                {
                    "ok": True,
                    "provider": usage.get("provider"),
                    "model": usage.get("model"),
                    "llm_latency_ms": usage.get("latency_ms"),
                    "prompt_tokens": usage.get("prompt_tokens"),
                    "completion_tokens": usage.get("completion_tokens"),
                    "claim_count": len(claims),
                    "claims_verified": verification.passed,
                    "verified_claim_count": len(verification.verified_claim_ids),
                    "diagnostic_codes": [d.code for d in verification.diagnostics],
                    "diagnostic_messages": [f"[{d.code}] {d.message}"[:300] for d in verification.diagnostics[:5]],
                    "output_keys": sorted(payload.keys()),
                }
            )
        except Exception as exc:  # noqa: BLE001
            entry.update({"ok": False, "error_type": type(exc).__name__, "error": str(exc)[:400]})
        steps.append(entry)
        OUT.write_text(json.dumps(RESULTS, indent=2, default=str), encoding="utf-8")

    RESULTS["finished_at"] = datetime.now(timezone.utc).isoformat()


if __name__ == "__main__":
    try:
        main()
    except Exception:  # noqa: BLE001
        RESULTS["fatal_error"] = traceback.format_exc()
    finally:
        OUT.write_text(json.dumps(RESULTS, indent=2, default=str), encoding="utf-8")
        print(f"RESULT_FILE={OUT}")
        print(json.dumps(RESULTS.get("agents"), indent=1, default=str)[:3000])
