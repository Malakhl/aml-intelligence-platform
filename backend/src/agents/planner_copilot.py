"""Phase 09 Chapters 3 & 5: Dynamic Pydantic v2 Planner + Bounded Tool-Use Copilot."""

from __future__ import annotations

import inspect
import json
import time
from datetime import datetime, timezone
from typing import Any, Literal

from pydantic import Field

from agents.aml_tools import (
    CLOSED_COPILOT_TOOLS,
    assert_sanitized_output,
    build_tool_json_schemas,
)
from agents.providers.base import BaseLLMProvider
from agents.providers.deterministic import DeterministicLLMProvider
from agents.providers.factory import create_llm_provider
from core.config import Settings, get_settings
from core.exceptions import ProviderConfigError
from domain.contracts import StrictBaseModel
from domain.enums import DatasetId

ToolName = Literal[
    "get_case_subgraph",
    "detect_aml_patterns",
    "get_shap_explanation",
    "get_typology_rules",
    "run_sar_investigation",
]


class PlanStep(StrictBaseModel):
    """Single validated tool invocation inside a dynamic AML investigation plan."""

    step: int = Field(ge=1)
    description: str = Field(min_length=3)
    tool: ToolName
    args: dict[str, Any] = Field(default_factory=dict)


class InvestigationPlan(StrictBaseModel):
    """Phase 1 structured Pydantic v2 plan contract with closed Literal tool allowlist."""

    plan: list[PlanStep] = Field(min_length=1)
    planning_mode: Literal["llm", "deterministic_planner"] = "deterministic_planner"
    rationale: str = Field(default="")


class PlanExecutionTraceItem(StrictBaseModel):
    """Execution telemetry entry for one planned step inside the bounded tool loop."""

    step: int = Field(ge=1)
    timestamp: str
    tool: ToolName
    description: str
    args: dict[str, Any]
    injected_context_tools: list[str] = Field(default_factory=list)
    duration_ms: float = Field(ge=0.0)
    status: Literal["success", "failed", "skipped"]
    error: str | None = None


class _SynthesizedCopilotAnswer(StrictBaseModel):
    """Optional structured LLM synthesis envelope strictly bounded to observed tool outputs."""

    grounded_answer: str = Field(min_length=10)


def _smart_deterministic_plan(
    question: str,
    *,
    dataset_id: DatasetId,
    record_id: str,
    max_turns: int,
    investigation_mode: Literal["auto", "deterministic"] = "deterministic",
) -> InvestigationPlan:
    """Intent-routed deterministic planner tailoring ordered tool steps to the analyst question."""
    del max_turns
    q = question.lower()
    ds = dataset_id.value

    wants_shap = any(
        kw in q for kw in ("shap", "why", "feature", "driver", "score", "risk", "explain", "prob", "tier")
    )
    wants_graph = any(
        kw in q
        for kw in (
            "subgraph",
            "graph",
            "network",
            "centrality",
            "pagerank",
            "density",
            "hop",
            "component",
            "neighbor",
            "degree",
            "hub",
            "utxo",
            "account",
            "flow",
        )
    )
    wants_patterns = any(
        kw in q for kw in ("pattern", "layering", "smurf", "structur", "circular", "cycle", "fan", "rapid", "burst", "motif")
    )
    wants_typologies = any(
        kw in q for kw in ("typology", "typologies", "rule", "yaml", "policy", "threshold", "compliance", "prerequisite", "disposition")
    )
    wants_sar = any(
        kw in q for kw in ("sar", "investigat", "report", "full", "comprehensive", "narrative", "escalat", "agent", "rubric", "recommend")
    )

    # General fallback for broad/ambiguous analyst prompts runs balanced multi-step diagnostics
    if not any((wants_shap, wants_graph, wants_patterns, wants_typologies, wants_sar)):
        wants_shap = True
        wants_graph = True
        wants_patterns = True
        wants_typologies = True

    steps: list[PlanStep] = []
    idx = 1

    if wants_shap or wants_sar:
        steps.append(
            PlanStep(
                step=idx,
                description="Retrieve calibrated ML risk score and TreeSHAP feature drivers (tabular vs graph share).",
                tool="get_shap_explanation",
                args={"dataset_id": ds, "record_id": record_id},
            )
        )
        idx += 1

    if wants_graph or wants_sar:
        steps.append(
            PlanStep(
                step=idx,
                description="Extract causal bounded k-hop subgraph and compute NetworkX DiGraph centrality/density metrics.",
                tool="get_case_subgraph",
                args={"dataset_id": ds, "record_id": record_id, "hops": 2},
            )
        )
        idx += 1

    if wants_patterns or wants_sar:
        steps.append(
            PlanStep(
                step=idx,
                description="Detect deterministic AML structural graph motifs (layering, smurfing, cycles, fan-in/out, rapid velocity).",
                tool="detect_aml_patterns",
                args={"dataset_id": ds, "record_id": record_id},
            )
        )
        idx += 1

    if wants_typologies or wants_sar:
        steps.append(
            PlanStep(
                step=idx,
                description=f"Inspect configured AML typology prerequisites and disposition thresholds for {ds}.",
                tool="get_typology_rules",
                args={"dataset_id": ds},
            )
        )
        idx += 1

    if wants_sar:
        steps.append(
            PlanStep(
                step=idx,
                description="Execute verified 4-agent LangGraph SAR workflow with reflection trace and binary rubric scoring.",
                tool="run_sar_investigation",
                args={"dataset_id": ds, "record_id": record_id, "mode": investigation_mode},
            )
        )

    return InvestigationPlan(
        plan=steps,
        planning_mode="deterministic_planner",
        rationale=(
            f"Constructed {len(steps)}-step intent-routed read/investigation plan for {ds}:{record_id} "
            f"(bounded by max_turns guard)."
        ),
    )


def generate_investigation_plan(
    *,
    question: str,
    dataset_id: DatasetId,
    record_id: str,
    max_turns: int = 5,
    provider: BaseLLMProvider | None = None,
    settings: Settings | None = None,
    allow_deterministic_fallback: bool = True,
) -> InvestigationPlan:
    """Phase 1: Produce a Pydantic-validated InvestigationPlan using LLM or deterministic planner."""
    active_settings = settings or get_settings()
    active_provider = provider if provider is not None else create_llm_provider(active_settings)

    if active_provider.provider_name == "deterministic":
        return _smart_deterministic_plan(
            question,
            dataset_id=dataset_id,
            record_id=record_id,
            max_turns=max_turns,
            investigation_mode="deterministic",
        )

    if not active_provider.is_available() and allow_deterministic_fallback:
        return _smart_deterministic_plan(
            question,
            dataset_id=dataset_id,
            record_id=record_id,
            max_turns=max_turns,
            investigation_mode="deterministic",
        )

    tool_schemas = build_tool_json_schemas(CLOSED_COPILOT_TOOLS)
    sys_prompt = (
        "You are an AML Systems Architect creating a bounded JSON execution plan (InvestigationPlan) over strictly "
        "allowlisted read-only/investigation tools. You must ONLY select tool names from the Literal ToolName set: "
        f"{list(CLOSED_COPILOT_TOOLS.keys())}. Do NOT invent tool names or reference ground-truth labels (isFraud, class)."
    )
    user_prompt = json.dumps(
        {
            "question": question,
            "dataset_id": dataset_id.value,
            "record_id": record_id,
            "max_turns": max_turns,
            "available_tools": tool_schemas,
        },
        ensure_ascii=True,
    )
    try:
        llm_plan = active_provider.complete_structured(
            system_prompt=sys_prompt,
            user_prompt=user_prompt,
            response_model=InvestigationPlan,
        )
        return llm_plan.model_copy(update={"planning_mode": "llm"})
    except ProviderConfigError:
        if not allow_deterministic_fallback:
            raise
        return _smart_deterministic_plan(
            question,
            dataset_id=dataset_id,
            record_id=record_id,
            max_turns=max_turns,
            investigation_mode="deterministic",
        )


def _bind_step_args(
    tool_name: ToolName,
    raw_args: dict[str, Any],
    *,
    dataset_id: DatasetId,
    record_id: str,
    mode: Literal["auto", "deterministic"] = "auto",
) -> dict[str, Any]:
    """Bind tool arguments to the case and mode the analyst chose and drop unknown args.

    A plan may come from an LLM, so it can never point a tool at another case. It also cannot
    turn a deterministic request into an LLM run or select a mode the API does not offer.
    """
    fn = CLOSED_COPILOT_TOOLS[tool_name]
    sig = inspect.signature(fn)
    allowed_params = {
        pname
        for pname, p in sig.parameters.items()
        if p.kind != inspect.Parameter.KEYWORD_ONLY
    }
    clean_args = {k: v for k, v in raw_args.items() if k in allowed_params}
    if "dataset_id" in allowed_params:
        clean_args["dataset_id"] = dataset_id.value
    if "record_id" in allowed_params:
        clean_args["record_id"] = record_id
    if "mode" in allowed_params and (
        mode == "deterministic" or clean_args.get("mode") not in ("auto", "deterministic")
    ):
        clean_args["mode"] = mode
    return clean_args


def _synthesize_deterministic_answer(
    *,
    question: str,
    dataset_id: DatasetId,
    record_id: str,
    tool_outputs: dict[str, Any],
    halted_on_error: bool,
    halted_by_max_turns: bool,
    stop_reason: str,
) -> str:
    """Assemble a strictly grounded natural-language summary strictly from executed tool outputs."""
    parts: list[str] = [
        f"Grounded AML Copilot Analysis for {dataset_id.value} case `{record_id}` (question: {question!r}):"
    ]

    if "get_shap_explanation" in tool_outputs:
        shap = tool_outputs["get_shap_explanation"]
        top_feats = [
            f"{a['feature_name']} ({float(a['shap_value']):+.3f})"
            for a in (shap.get("top_attributions") or [])[:3]
        ]
        parts.append(
            f"- Risk & TreeSHAP: score={shap.get('risk_score'):.2f}/100 ({shap.get('risk_tier')}), "
            f"calibrated_p={shap.get('calibrated_probability'):.4f}, "
            f"graph_share={float(shap.get('graph_contribution_ratio', 0.0)) * 100:.1f}%, "
            f"top_drivers=[{', '.join(top_feats)}]."
        )

    if "get_case_subgraph" in tool_outputs:
        sub = tool_outputs["get_case_subgraph"]
        nx_m = sub.get("networkx_metrics") or {}
        parts.append(
            f"- Bounded Subgraph & NetworkX ({sub.get('graph_ontology')} via {sub.get('graph_source')}): "
            f"nodes={nx_m.get('node_count', len(sub.get('nodes') or []))}, "
            f"edges={nx_m.get('edge_count', len(sub.get('edges') or []))}, "
            f"density={nx_m.get('density')}, "
            f"weakly_connected_components={nx_m.get('weakly_connected_components')}."
        )

    if "detect_aml_patterns" in tool_outputs:
        pat = tool_outputs["detect_aml_patterns"]
        counts = pat.get("pattern_counts") or {}
        active = {k: v for k, v in counts.items() if int(v) > 0}
        parts.append(
            f"- Deterministic Pattern Detector: {active if active else 'No thresholded structural patterns triggered'}."
        )

    if "get_typology_rules" in tool_outputs:
        typ = tool_outputs["get_typology_rules"]
        parts.append(
            f"- Typology Policy Rules Evaluated: {list((typ.get('typologies') or {}).keys())}."
        )

    if "run_sar_investigation" in tool_outputs:
        inv = tool_outputs["run_sar_investigation"]
        rubric = inv.get("rubric") or {}
        refl = inv.get("reflection_trace") or []
        parts.append(
            f"- 4-Agent SAR Investigation (`{inv.get('investigation_id')}`): "
            f"grounding_verified={inv.get('grounding_verified')}, "
            f"recommended_action={inv.get('recommended_action')}, "
            f"reflection_passes={len(refl)}, "
            f"binary_rubric={rubric.get('rubric_score', 'N/A')}/6."
        )

    if halted_on_error:
        parts.append(f"- Guardrail Notice: execution halted cleanly on tool error ({stop_reason}).")
    elif halted_by_max_turns:
        parts.append(f"- Guardrail Notice: bounded execution stopped at max_turns limit ({stop_reason}).")

    parts.append(
        "Reminder: Scores, TreeSHAP attributions, and heuristic patterns are investigative prioritization aids ONLY "
        "and do NOT constitute proof of money laundering or reveal evaluation labels."
    )
    return "\n".join(parts)


def run_planned_copilot_query(
    *,
    question: str,
    dataset_id: DatasetId,
    record_id: str,
    max_turns: int = 5,
    mode: Literal["auto", "deterministic"] = "auto",
    provider: BaseLLMProvider | None = None,
    settings: Settings | None = None,
    override_plan: InvestigationPlan | None = None,
    allow_deterministic_fallback: bool = True,
) -> dict[str, Any]:
    """Execute 2-phase Dynamic Planning + Bounded Tool Execution with fail-safe error halting."""
    if not (1 <= max_turns <= 10):
        raise ValueError(f"max_turns must be between 1 and 10, got {max_turns}.")

    active_settings = settings or get_settings()
    active_provider = (
        provider
        if provider is not None
        else (
            DeterministicLLMProvider()
            if mode == "deterministic"
            else create_llm_provider(active_settings)
        )
    )

    plan = (
        override_plan
        if override_plan is not None
        else generate_investigation_plan(
            question=question,
            dataset_id=dataset_id,
            record_id=record_id,
            max_turns=max_turns,
            provider=active_provider,
            settings=active_settings,
            allow_deterministic_fallback=allow_deterministic_fallback,
        )
    )

    tool_schemas = build_tool_json_schemas(CLOSED_COPILOT_TOOLS)
    step_traces: list[PlanExecutionTraceItem] = []
    tool_outputs: dict[str, Any] = {}
    turns_executed = 0
    halted_by_max_turns = False
    halted_on_error = False
    stop_reason = "plan_completed"

    for plan_step in plan.plan:
        if halted_on_error:
            step_traces.append(
                PlanExecutionTraceItem(
                    step=plan_step.step,
                    timestamp=datetime.now(timezone.utc).isoformat(),
                    tool=plan_step.tool,
                    description=plan_step.description,
                    args=plan_step.args,
                    injected_context_tools=list(tool_outputs.keys()),
                    duration_ms=0.0,
                    status="skipped",
                    error="Skipped after prior step failure.",
                )
            )
            continue

        if turns_executed >= max_turns:
            halted_by_max_turns = True
            stop_reason = f"max_turns_reached ({max_turns})"
            step_traces.append(
                PlanExecutionTraceItem(
                    step=plan_step.step,
                    timestamp=datetime.now(timezone.utc).isoformat(),
                    tool=plan_step.tool,
                    description=plan_step.description,
                    args=plan_step.args,
                    injected_context_tools=list(tool_outputs.keys()),
                    duration_ms=0.0,
                    status="skipped",
                    error=f"Skipped by hard max_turns={max_turns} guardrail.",
                )
            )
            continue

        fn = CLOSED_COPILOT_TOOLS[plan_step.tool]
        bound_args = _bind_step_args(
            plan_step.tool,
            plan_step.args,
            dataset_id=dataset_id,
            record_id=record_id,
            mode=mode,
        )
        prior_keys = list(tool_outputs.keys())
        t0 = time.perf_counter()
        step_ts = datetime.now(timezone.utc).isoformat()
        turns_executed += 1

        try:
            output = fn(**bound_args, settings=active_settings)
            assert_sanitized_output(output, context=f"planner_copilot.{plan_step.tool}")
            tool_outputs[plan_step.tool] = output
            dur_ms = round((time.perf_counter() - t0) * 1000.0, 3)
            step_traces.append(
                PlanExecutionTraceItem(
                    step=plan_step.step,
                    timestamp=step_ts,
                    tool=plan_step.tool,
                    description=plan_step.description,
                    args=bound_args,
                    injected_context_tools=prior_keys,
                    duration_ms=dur_ms,
                    status="success",
                )
            )
        except Exception as exc:
            dur_ms = round((time.perf_counter() - t0) * 1000.0, 3)
            halted_on_error = True
            stop_reason = f"step_{plan_step.step}_{plan_step.tool}_failed"
            step_traces.append(
                PlanExecutionTraceItem(
                    step=plan_step.step,
                    timestamp=step_ts,
                    tool=plan_step.tool,
                    description=plan_step.description,
                    args=bound_args,
                    injected_context_tools=prior_keys,
                    duration_ms=dur_ms,
                    status="failed",
                    error=str(exc),
                )
            )

    det_answer = _synthesize_deterministic_answer(
        question=question,
        dataset_id=dataset_id,
        record_id=record_id,
        tool_outputs=tool_outputs,
        halted_on_error=halted_on_error,
        halted_by_max_turns=halted_by_max_turns,
        stop_reason=stop_reason,
    )

    grounded_answer = det_answer
    if (
        not halted_on_error
        and tool_outputs
        and active_provider.provider_name != "deterministic"
        and active_provider.is_available()
    ):
        try:
            synth = active_provider.complete_structured(
                system_prompt=(
                    "Synthesize an accurate, concise AML analyst response strictly from verified tool outputs. "
                    "Never add external IDs or ground-truth labels, and preserve proxy non-proof caveats."
                ),
                user_prompt=json.dumps(
                    {"question": question, "tool_outputs": tool_outputs},
                    default=str,
                    ensure_ascii=True,
                ),
                response_model=_SynthesizedCopilotAnswer,
                context_payload={"grounded_answer": det_answer},
            )
            grounded_answer = synth.grounded_answer
        except ProviderConfigError:
            grounded_answer = det_answer

    result = {
        "question": question,
        "dataset_id": dataset_id.value,
        "record_id": record_id,
        "max_turns": max_turns,
        "turns_executed": turns_executed,
        "halted_by_max_turns": halted_by_max_turns,
        "halted_on_error": halted_on_error,
        "stop_reason": stop_reason,
        "execution_mode": (
            "deterministic_planner"
            if plan.planning_mode == "deterministic_planner"
            else active_provider.provider_name
        ),
        "plan": plan.model_dump(mode="json"),
        "step_traces": [t.model_dump(mode="json") for t in step_traces],
        "tool_outputs": tool_outputs,
        "tool_schemas": tool_schemas,
        "grounded_answer": grounded_answer,
    }
    return assert_sanitized_output(result, context="run_planned_copilot_query")
