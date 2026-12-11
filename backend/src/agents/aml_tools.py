"""Closed read-only & bounded AML operational tool functions shared by MCP and Planner Copilot."""

from __future__ import annotations

import inspect
import json
from collections.abc import Callable, Mapping
from typing import Any, get_type_hints

from pydantic import TypeAdapter

from agents.graph import run_investigation
from agents.providers.deterministic import DeterministicLLMProvider
from agents.providers.factory import create_llm_provider
from agents.rubric_evaluator import evaluate_sar_rubric
from core.config import Settings
from core.exceptions import ConfigurationError, DataLeakageError
from datasets.elliptic_adapter import EllipticAdapter
from datasets.paysim_adapter import PaySimAdapter
from domain.adapters import AdapterRegistry
from domain.contracts import CanonicalRiskAssessment, GraphSubgraphPayload
from domain.enums import DatasetId
from graph.neo4j_client import Neo4jClient, Neo4jConnectionError
from graph.neo4j_schema import extract_bounded_neo4j_subgraph
from graph.networkx_builder import compute_subgraph_networkx_metrics
from graph.pattern_detector import detect_graph_patterns
from ml.scoring import score_single_record_to_assessment
from storage.repositories import ScoreRepository

_FORBIDDEN_TRUTH_KEYS: frozenset[str] = frozenset(
    {"isFraud", "isFlaggedFraud", "proxy_ground_truth", "class", "raw_class"}
)


def assert_sanitized_output(payload: Any, *, context: str) -> Any:
    """Recursively ensure no ground-truth label keys leak inside tool or resource responses."""
    if isinstance(payload, dict):
        for k, v in payload.items():
            if str(k) in _FORBIDDEN_TRUTH_KEYS:
                raise DataLeakageError(
                    f"Forbidden ground-truth key '{k}' detected in sanitized output ({context})."
                )
            assert_sanitized_output(v, context=f"{context}.{k}")
    elif isinstance(payload, list):
        for idx, item in enumerate(payload):
            assert_sanitized_output(item, context=f"{context}[{idx}]")
    return payload


def _resolve_settings(settings: Settings | None = None) -> Settings:
    """Resolve fresh environment Settings unless an explicit Settings object was injected."""
    return settings if settings is not None else Settings()


def _parse_dataset_id(dataset_id: str) -> DatasetId:
    try:
        return DatasetId(str(dataset_id).strip().lower())
    except ValueError as exc:
        raise ConfigurationError(
            f"Unsupported dataset_id '{dataset_id}'. Expected 'paysim' or 'elliptic'."
        ) from exc


def _default_feature_track(dataset_id: DatasetId) -> str:
    return "paysim_pre_tx_causal" if dataset_id == DatasetId.PAYSIM else "elliptic_full_causal"


def _build_registry(settings: Settings) -> AdapterRegistry:
    raw_base = settings.resolve_path(settings.data_raw_dir)
    proc_base = settings.resolve_path(settings.data_processed_dir)
    art_base = settings.resolve_path(settings.data_artifacts_dir)
    db_path = settings.resolve_path(settings.sqlite_db_path)

    datasets_cfg = settings.load_yaml_config("datasets.yaml")
    registry = AdapterRegistry()
    registry.register(
        PaySimAdapter(
            settings=settings,
            datasets_cfg=datasets_cfg,
            paysim_dir=raw_base / "paysim",
            processed_dir=proc_base / "paysim",
            db_path=db_path,
            artifacts_dir=art_base,
        )
    )
    registry.register(
        EllipticAdapter(
            settings=settings,
            datasets_cfg=datasets_cfg,
            elliptic_dir=raw_base / "elliptic",
            processed_dir=proc_base / "elliptic",
            db_path=db_path,
            artifacts_dir=art_base,
        )
    )
    return registry


def _extract_subgraph_neo4j_or_splits(
    ds_id: DatasetId,
    record_id: str,
    active: Settings,
    *,
    hops: int = 2,
    max_nodes: int = 120,
) -> tuple[GraphSubgraphPayload, str]:
    """Prefer bounded parameterized Neo4j lookup (<50ms indexed), falling back to causal Parquet splits."""
    if active.neo4j_user and active.neo4j_password:
        try:
            with Neo4jClient(
                active,
                connection_timeout=1.5,
                max_transaction_retry_time=1.5,
            ) as client:
                subgraph = extract_bounded_neo4j_subgraph(
                    client,
                    ds_id,
                    str(record_id),
                    hops=int(hops),
                    max_nodes=int(max_nodes),
                )
                if subgraph is not None:
                    return subgraph, "neo4j"
        except (Neo4jConnectionError, ConfigurationError):
            pass

    adapter = _build_registry(active).get(ds_id)
    return adapter.extract_subgraph(str(record_id), hops=int(hops), max_nodes=int(max_nodes)), "causal_parquet_splits"


def _score_case_with_track(
    ds_id: DatasetId,
    record_id: str,
    settings: Settings,
    *,
    hops: int = 2,
    max_nodes: int = 120,
    top_k: int = 10,
) -> CanonicalRiskAssessment:
    db_path = settings.resolve_path(settings.sqlite_db_path)
    feature_track = _default_feature_track(ds_id)
    run_id: str | None = None
    if db_path.is_file():
        scored_meta = ScoreRepository(db_path).get_scored_record(ds_id, record_id)
        if scored_meta is not None:
            feature_track = str(scored_meta.get("feature_track") or feature_track)
            run_id = str(scored_meta.get("model_run_id")) if scored_meta.get("model_run_id") else None

    proc_dir = settings.resolve_path(settings.data_processed_dir) / ds_id.value
    art_dir = settings.resolve_path(settings.data_artifacts_dir)

    def _fast_subgraph(rid: str, h: int, m: int) -> GraphSubgraphPayload:
        sub, _ = _extract_subgraph_neo4j_or_splits(ds_id, rid, settings, hops=h, max_nodes=m)
        return sub

    try:
        return score_single_record_to_assessment(
            ds_id,
            record_id,
            feature_track,
            processed_dataset_dir=proc_dir,
            extract_subgraph_fn=_fast_subgraph,
            artifacts_dir=art_dir,
            run_id=run_id,
            hops=hops,
            max_nodes=max_nodes,
            top_k=top_k,
            settings=settings,
        )
    except ConfigurationError:
        return score_single_record_to_assessment(
            ds_id,
            record_id,
            _default_feature_track(ds_id),
            processed_dataset_dir=proc_dir,
            extract_subgraph_fn=_fast_subgraph,
            artifacts_dir=art_dir,
            hops=hops,
            max_nodes=max_nodes,
            top_k=top_k,
            settings=settings,
        )


def get_case_subgraph(
    dataset_id: str,
    record_id: str,
    hops: int = 2,
    *,
    settings: Settings | None = None,
) -> dict[str, Any]:
    """Query bounded k-hop Neo4j/causal subgraph and live NetworkX DiGraph ego-network metrics.

    Strictly preserves ontology separation (`account_transfer_network` for PaySim,
    `transaction_dependency_graph` for Elliptic) with zero ground-truth labels (`isFraud`, `class`).

    Args:
        dataset_id: Target dataset identifier ("paysim" or "elliptic").
        record_id: Exact PaySim record_id (e.g. "ps_<64hex>_0000001_<16hex>") or Elliptic txId (e.g. "230425980").
        hops: Bounded k-hop traversal depth between 1 and 3 (default 2).

    Returns:
        Dictionary containing subgraph ontology, nodes, edges, `graph_source`, and live `networkx_metrics`
        (`density`, `pagerank`, `in_degree_centrality`, `out_degree_centrality`, `weakly_connected_components`).
    """
    active = _resolve_settings(settings)
    ds_id = _parse_dataset_id(dataset_id)
    if not (1 <= int(hops) <= 3):
        raise ConfigurationError(f"hops must be within [1, 3], got {hops}.")

    subgraph, graph_source = _extract_subgraph_neo4j_or_splits(
        ds_id,
        str(record_id),
        active,
        hops=int(hops),
        max_nodes=120,
    )

    nx_metrics = subgraph.networkx_metrics or compute_subgraph_networkx_metrics(subgraph)
    result = {
        **subgraph.model_dump(mode="json"),
        "graph_source": graph_source,
        "networkx_metrics": nx_metrics.model_dump(mode="json"),
    }
    return assert_sanitized_output(result, context="get_case_subgraph")


def detect_aml_patterns(
    dataset_id: str,
    record_id: str,
    *,
    settings: Settings | None = None,
) -> dict[str, Any]:
    """Run the deterministic 6-pattern AML graph detector on a bounded case neighborhood.

    Evaluates LAYERING, SMURFING_STRUCTURING, CIRCULAR_TRANSACTIONS, FAN_IN, FAN_OUT,
    and RAPID_TRANSFERS respecting configured complexity limits and non-proof caveats.

    Args:
        dataset_id: Target dataset identifier ("paysim" or "elliptic").
        record_id: Exact PaySim record_id (e.g. "ps_<64hex>_0000001_<16hex>") or Elliptic txId (e.g. "230425980").

    Returns:
        Serialized PatternDetectionReport with `patterns_detected`, `pattern_counts`, rule strengths, and disclaimers.
    """
    active = _resolve_settings(settings)
    ds_id = _parse_dataset_id(dataset_id)
    subgraph, _ = _extract_subgraph_neo4j_or_splits(ds_id, str(record_id), active, hops=2, max_nodes=150)
    rules = active.load_yaml_config("typologies.yaml")
    report = detect_graph_patterns(subgraph, settings=active, typologies_cfg=rules)
    return assert_sanitized_output(report.model_dump(mode="json"), context="detect_aml_patterns")


def get_shap_explanation(
    dataset_id: str,
    record_id: str,
    *,
    settings: Settings | None = None,
) -> dict[str, Any]:
    """Retrieve calibrated risk score and TreeSHAP feature attributions with graph vs tabular breakdown.

    Preserves strict honest labeling for Elliptic anonymized features `feat_2..feat_166`.

    Args:
        dataset_id: Target dataset identifier ("paysim" or "elliptic").
        record_id: Exact PaySim record_id (e.g. "ps_<64hex>_0000001_<16hex>") or Elliptic txId (e.g. "230425980").

    Returns:
        Dictionary containing calibrated risk_score (0..100), risk_tier, TreeSHAP base value,
        graph_contribution_ratio, tabular_contribution_ratio, top 10 attributions, and proxy-label disclaimer.
    """
    active = _resolve_settings(settings)
    ds_id = _parse_dataset_id(dataset_id)
    assessment = _score_case_with_track(ds_id, str(record_id), active, hops=2, max_nodes=120, top_k=10)
    graph_ratio = round(float(assessment.graph_contribution_ratio), 6)
    result = {
        "dataset_id": assessment.dataset_id.value,
        "record_id": assessment.record_id,
        "entity_focus_label": assessment.entity_focus_label,
        "graph_ontology": assessment.graph_ontology.value,
        "temporal_index": assessment.temporal_index,
        "model_run_id": assessment.model_run_id,
        "raw_probability": assessment.raw_probability,
        "calibrated_probability": assessment.calibrated_probability,
        "risk_score": assessment.risk_score,
        "risk_tier": assessment.risk_tier.value,
        "shap_base_value": assessment.shap_base_value,
        "graph_contribution_ratio": graph_ratio,
        "tabular_contribution_ratio": round(max(0.0, 1.0 - graph_ratio), 6),
        "top_attributions": [a.model_dump(mode="json") for a in assessment.top_attributions],
        "anonymized_feature_caveat": (
            "Elliptic features feat_2..feat_166 are proprietary anonymized metrics; meanings beyond indices are omitted."
            if ds_id == DatasetId.ELLIPTIC
            else None
        ),
        "label_semantics_disclaimer": assessment.label_semantics_disclaimer,
    }
    return assert_sanitized_output(result, context="get_shap_explanation")


def get_typology_rules(
    dataset_id: str | None = None,
    *,
    settings: Settings | None = None,
) -> dict[str, Any]:
    """Read configured AML typology prerequisites, disposition policy thresholds, and pattern rules.

    Args:
        dataset_id: Optional filter ("paysim" or "elliptic"). Pass None to return all configured typologies.

    Returns:
        Sanitized configuration dictionary from `config/typologies.yaml`.
    """
    active = _resolve_settings(settings)
    cfg = active.load_yaml_config("typologies.yaml")
    raw_typologies = dict(cfg.get("typologies") or {})
    if dataset_id is not None and str(dataset_id).strip():
        ds_id = _parse_dataset_id(dataset_id)
        filtered = {
            k: v for k, v in raw_typologies.items() if str(v.get("dataset_id")) == ds_id.value
        }
    else:
        filtered = raw_typologies

    result = {
        "dataset_filter": dataset_id,
        "typologies": filtered,
        "disposition_policy": dict(cfg.get("disposition_policy") or {}),
        "pattern_disclaimer": str((cfg.get("pattern_detection") or {}).get("disclaimer") or ""),
    }
    return assert_sanitized_output(result, context="get_typology_rules")


def run_sar_investigation(
    dataset_id: str,
    record_id: str,
    mode: str = "auto",
    *,
    settings: Settings | None = None,
) -> dict[str, Any]:
    """Execute the verified 4-agent LangGraph SAR workflow (Triage, XAI, Compliance, Supervisor/Verifier).

    Records explicit V1 -> Verifier Critique -> V2 `reflection_trace`, evaluates the Binary 0/1 SAR Quality
    Rubric, and persists the closed-world report and execution traces to operational SQLite.

    Args:
        dataset_id: Target dataset identifier ("paysim" or "elliptic").
        record_id: Exact PaySim record_id (e.g. "ps_<64hex>_0000001_<16hex>") or Elliptic txId (e.g. "230425980").
        mode: Execution mode ("auto" to use configured .env provider, or "deterministic" offline mode).

    Returns:
        Investigation summary including `investigation_id`, `grounding_verified`, `recommended_action`,
        `reflection_trace`, `rubric` (0..6 binary criteria), and closed-world `final_report`.
    """
    clean_mode = str(mode).strip().lower()
    if clean_mode not in {"auto", "deterministic"}:
        raise ConfigurationError(f"Unsupported investigation mode '{mode}'. Expected 'auto' or 'deterministic'.")

    active = _resolve_settings(settings)
    ds_id = _parse_dataset_id(dataset_id)
    rules = active.load_yaml_config("typologies.yaml")
    assessment = _score_case_with_track(ds_id, str(record_id), active, hops=2, max_nodes=120, top_k=10)
    pattern_report = detect_graph_patterns(assessment.subgraph, settings=active, typologies_cfg=rules)

    provider = DeterministicLLMProvider() if clean_mode == "deterministic" else create_llm_provider(active)
    db_path = active.resolve_path(active.sqlite_db_path)
    result = run_investigation(
        assessment,
        pattern_report=pattern_report,
        typology_rules=rules,
        provider=provider,
        settings=active,
        db_path=db_path,
        persist=True,
    )
    rubric = evaluate_sar_rubric(
        report=result.get("final_report") or {},
        assessment=assessment,
        pattern_report=pattern_report,
        typology_rules=rules,
        grounding_verified=bool(result.get("grounding_verified", False)),
    )
    payload = {
        "investigation_id": result["investigation_id"],
        "dataset_id": result["dataset_id"],
        "record_id": result["record_id"],
        "execution_mode": result["execution_mode"],
        "status": result["status"],
        "grounding_verified": result["grounding_verified"],
        "grounding_warnings": result["grounding_warnings"],
        "retry_count": result["retry_count"],
        "recommended_action": result["recommended_action"],
        "reflection_trace": result.get("reflection_trace") or [],
        "rubric": rubric.model_dump(mode="json"),
        "final_report": result["final_report"],
    }
    return assert_sanitized_output(payload, context="run_sar_investigation")


def get_sanitized_case_resource(
    dataset_id: str,
    record_id: str,
    *,
    settings: Settings | None = None,
) -> dict[str, Any]:
    """Assemble sanitized read-only operational case JSON for `aml://case/{dataset_id}/{record_id}`."""
    active = _resolve_settings(settings)
    ds_id = _parse_dataset_id(dataset_id)
    rules = active.load_yaml_config("typologies.yaml")
    db_path = active.resolve_path(active.sqlite_db_path)

    scored_row = ScoreRepository(db_path).get_scored_record(ds_id, str(record_id)) if db_path.is_file() else None
    if scored_row is not None:
        subgraph, _ = _extract_subgraph_neo4j_or_splits(ds_id, str(record_id), active, hops=2, max_nodes=120)
        pattern_report = detect_graph_patterns(subgraph, settings=active, typologies_cfg=rules)
        nx_metrics = subgraph.networkx_metrics or compute_subgraph_networkx_metrics(subgraph)
        datasets_cfg = active.load_yaml_config("datasets.yaml")
        disclaimer = str(datasets_cfg[ds_id.value]["label_semantics_disclaimer"]).strip()
        payload = {
            "resource_uri": f"aml://case/{ds_id.value}/{record_id}",
            "dataset_id": ds_id.value,
            "record_id": str(record_id),
            "graph_ontology": subgraph.graph_ontology,
            "entity_focus_label": scored_row["entity_focus_label"],
            "temporal_index": int(scored_row["temporal_index"]),
            "model_run_id": str(scored_row["model_run_id"]),
            "risk_score": float(scored_row["risk_score"]),
            "calibrated_probability": float(scored_row["calibrated_probability"]),
            "risk_tier": str(scored_row["risk_tier"]),
            "graph_contribution_ratio": float(scored_row["graph_contrib_ratio"]),
            "top_attributions": list(scored_row.get("top_attributions") or [])[:5],
            "pattern_counts": dict(pattern_report.pattern_counts),
            "subgraph_metrics": {
                "hop_depth": subgraph.hop_depth,
                "node_count": nx_metrics.node_count,
                "edge_count": nx_metrics.edge_count,
                "density": nx_metrics.density,
                "weakly_connected_components": nx_metrics.weakly_connected_components,
                "focal_metrics": nx_metrics.focal_metrics,
            },
            "label_semantics_disclaimer": disclaimer,
            "pattern_disclaimer": pattern_report.disclaimer,
            "ground_truth_policy": "masked_for_operational_inference",
        }
        return assert_sanitized_output(payload, context="aml://case")

    assessment = _score_case_with_track(ds_id, str(record_id), active, hops=2, max_nodes=120, top_k=5)
    pattern_report = detect_graph_patterns(assessment.subgraph, settings=active, typologies_cfg=rules)
    nx_metrics = assessment.subgraph.networkx_metrics or compute_subgraph_networkx_metrics(assessment.subgraph)

    payload = {
        "resource_uri": f"aml://case/{ds_id.value}/{record_id}",
        "dataset_id": ds_id.value,
        "record_id": str(record_id),
        "graph_ontology": assessment.graph_ontology.value,
        "entity_focus_label": assessment.entity_focus_label,
        "temporal_index": assessment.temporal_index,
        "model_run_id": assessment.model_run_id,
        "risk_score": assessment.risk_score,
        "calibrated_probability": assessment.calibrated_probability,
        "risk_tier": assessment.risk_tier.value,
        "graph_contribution_ratio": assessment.graph_contribution_ratio,
        "top_attributions": [a.model_dump(mode="json") for a in assessment.top_attributions[:5]],
        "pattern_counts": dict(pattern_report.pattern_counts),
        "subgraph_metrics": {
            "hop_depth": assessment.subgraph.hop_depth,
            "node_count": nx_metrics.node_count,
            "edge_count": nx_metrics.edge_count,
            "density": nx_metrics.density,
            "weakly_connected_components": nx_metrics.weakly_connected_components,
            "focal_metrics": nx_metrics.focal_metrics,
        },
        "label_semantics_disclaimer": assessment.label_semantics_disclaimer,
        "pattern_disclaimer": pattern_report.disclaimer,
        "ground_truth_policy": "masked_for_operational_inference",
    }
    return assert_sanitized_output(payload, context="aml://case")


CLOSED_COPILOT_TOOLS: dict[str, Callable[..., dict[str, Any]]] = {
    "get_case_subgraph": get_case_subgraph,
    "detect_aml_patterns": detect_aml_patterns,
    "get_shap_explanation": get_shap_explanation,
    "get_typology_rules": get_typology_rules,
    "run_sar_investigation": run_sar_investigation,
}


def build_tool_json_schemas(
    registry: Mapping[str, Callable[..., Any]] = CLOSED_COPILOT_TOOLS,
) -> list[dict[str, Any]]:
    """Generate strict JSON Schemas dynamically from typed signatures & docstrings (Chapter 3)."""
    schemas: list[dict[str, Any]] = []
    for name, fn in registry.items():
        sig = inspect.signature(fn)
        hints = get_type_hints(fn)
        properties: dict[str, Any] = {}
        required: list[str] = []
        for param_name, param in sig.parameters.items():
            # Omit keyword-only runtime DI overrides such as `settings`
            if param.kind == inspect.Parameter.KEYWORD_ONLY:
                continue
            ann = hints.get(param_name, Any)
            prop_schema = TypeAdapter(ann).json_schema()
            if param.default is inspect.Parameter.empty:
                required.append(param_name)
            else:
                prop_schema["default"] = param.default
            properties[param_name] = prop_schema

        doc = inspect.getdoc(fn) or ""
        schemas.append(
            {
                "name": name,
                "description": doc,
                "parameters": {
                    "type": "object",
                    "properties": properties,
                    "required": required,
                    "additionalProperties": False,
                },
            }
        )
    return schemas


def read_typologies_yaml_text(*, settings: Settings | None = None) -> str:
    """Return read-only raw YAML text of `config/typologies.yaml` for MCP `aml://typologies`."""
    active = _resolve_settings(settings)
    target = active.resolve_path(active.config_dir) / "typologies.yaml"
    return target.read_text(encoding="utf-8")


def render_sar_compliance_prompt(dataset_id: str, record_id: str) -> str:
    """Build reusable analyst SAR compliance review prompt referencing MCP resources & tools."""
    ds_id = _parse_dataset_id(dataset_id)
    ontology = (
        "account_transfer_network (financial accounts + money transfers)"
        if ds_id == DatasetId.PAYSIM
        else "transaction_dependency_graph (Bitcoin transactions + UTXO payment flows)"
    )
    return json.dumps(
        {
            "role": "AML Compliance Senior Reviewer",
            "dataset_id": ds_id.value,
            "record_id": str(record_id),
            "graph_ontology": ontology,
            "required_resources": [
                f"aml://case/{ds_id.value}/{record_id}",
                "aml://typologies",
            ],
            "recommended_tools": [
                "get_case_subgraph",
                "detect_aml_patterns",
                "get_shap_explanation",
                "run_sar_investigation",
            ],
            "compliance_instructions": (
                "Inspect the case subgraph topology metrics, TreeSHAP feature drivers, deterministic pattern counts, "
                "and configured typology rules strictly within the dataset's graph ontology. "
                "Enumerate plausible benign alternatives, preserve non-proof caveats (proxy labels != confirmed AML), "
                "and never reference evaluation ground-truth fields (isFraud, class)."
            ),
        },
        indent=2,
    )
