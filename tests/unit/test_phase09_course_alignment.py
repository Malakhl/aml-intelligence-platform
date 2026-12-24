"""Phase 09 unit & MCP/Planner/Reflection/Rubric/NetworkX verification tests (strictly isolated via tmp_path)."""

from __future__ import annotations

import asyncio
import copy
import hashlib
import json
from pathlib import Path
from typing import Any

import pandas as pd
import pytest
from pydantic import ValidationError

import run_batch_scoring
import run_ingestion
import run_training
import verify_mcp_client
from agents.aml_tools import CLOSED_COPILOT_TOOLS, build_tool_json_schemas
from agents.graph import run_investigation
from agents.planner_copilot import (
    InvestigationPlan,
    PlanStep,
    run_planned_copilot_query,
)
from agents.providers.base import BaseLLMProvider, validate_provider_json_response
from agents.rubric_evaluator import (
    SarQualityRubric,
    evaluate_sar_rubric,
    evaluate_sar_rubric_with_llm_judge,
)
from agents.state import InvestigationReport
from core.config import Settings
from core.exceptions import ProviderConfigError
from domain.contracts import (
    CanonicalRiskAssessment,
    EllipticTxGraphPayload,
    EllipticTxNode,
    PaySimAccountGraphPayload,
    PaySimAccountNode,
    PaySimTransferEdge,
    ShapFeatureAttribution,
)
from domain.enums import (
    AttributionDirection,
    DatasetId,
    FeatureGroup,
    GraphOntology,
    PaySimTxType,
    RiskTier,
)
from features.elliptic_features import build_elliptic_feature_matrices
from features.paysim_features import build_paysim_feature_matrices
from generate_fixtures import generate_elliptic_fixture, generate_paysim_fixture
from graph.neo4j_schema import extract_bounded_neo4j_subgraph
from graph.networkx_builder import (
    build_paysim_causal_subgraph,
    compute_subgraph_networkx_metrics,
)
from graph.pattern_detector import detect_graph_patterns
from mcp_server import create_mcp_server
from reporting.sar_exporter import build_structured_sar_report
from storage.repositories import ScoreRepository

_FORBIDDEN_TRUTH_KEYS = frozenset({"isFraud", "isFlaggedFraud", "proxy_ground_truth", "class", "raw_class"})


def _assert_no_truth_keys(payload: Any, path: str = "$") -> None:
    if isinstance(payload, dict):
        for k, v in payload.items():
            assert str(k) not in _FORBIDDEN_TRUTH_KEYS, f"Ground-truth key '{k}' leaked at {path}.{k}"
            _assert_no_truth_keys(v, path=f"{path}.{k}")
    elif isinstance(payload, list):
        for i, item in enumerate(payload):
            _assert_no_truth_keys(item, path=f"{path}[{i}]")


def _sample_paysim_assessment(risk_score: float = 92.5) -> CanonicalRiskAssessment:
    fsha = "c" * 64
    rid = f"ps_{fsha}_0000003_1234567890abcdef"
    e1 = f"ps_{fsha}_0000001_0000000000000001"
    e2 = f"ps_{fsha}_0000002_0000000000000002"
    return CanonicalRiskAssessment(
        dataset_id=DatasetId.PAYSIM,
        record_id=rid,
        entity_focus_label="TRANSFER C100 -> C200 @ step 615",
        graph_ontology=GraphOntology.ACCOUNT_TRANSFER_NETWORK,
        temporal_index=615,
        model_run_id="ps_xgb_p09",
        raw_probability=risk_score / 100.0,
        calibrated_probability=risk_score / 100.0,
        risk_score=risk_score,
        risk_tier=RiskTier.CRITICAL,
        label_semantics_disclaimer=(
            "PaySim isFraud marks simulated account-takeover/cash-out fraud scenarios and is NOT "
            "a confirmed Anti-Money Laundering (AML) label. Risk scores represent behavioral proxy indicators only."
        ),
        shap_base_value=-0.42,
        top_attributions=[
            ShapFeatureAttribution(
                feature_name="amount",
                display_label="Transfer Amount",
                feature_group=FeatureGroup.TABULAR_DOMAIN,
                raw_value=180000.0,
                shap_value=2.1,
                direction=AttributionDirection.INCREASES_RISK,
            ),
            ShapFeatureAttribution(
                feature_name="orig_out_tx_count_24h",
                display_label="Origin Outgoing Tx Count (24h)",
                feature_group=FeatureGroup.GRAPH_TOPOLOGY,
                raw_value=4.0,
                shap_value=0.95,
                direction=AttributionDirection.INCREASES_RISK,
            ),
        ],
        graph_contribution_ratio=0.31,
        subgraph=PaySimAccountGraphPayload(
            focal_record_id=rid,
            hop_depth=2,
            nodes=[
                PaySimAccountNode(
                    account_id="C099",
                    account_prefix="C",
                    in_degree_window=1,
                    out_degree_window=1,
                    total_sent_window=185000.0,
                    total_received_window=0.0,
                ),
                PaySimAccountNode(
                    account_id="C100",
                    account_prefix="C",
                    in_degree_window=1,
                    out_degree_window=3,
                    total_sent_window=210000.0,
                    total_received_window=185000.0,
                ),
                PaySimAccountNode(
                    account_id="C200",
                    account_prefix="C",
                    in_degree_window=2,
                    out_degree_window=1,
                    total_sent_window=0.0,
                    total_received_window=180000.0,
                ),
            ],
            edges=[
                PaySimTransferEdge(
                    record_id=e1,
                    source_row_index=1,
                    file_sha256=fsha,
                    source_account="C099",
                    target_account="C100",
                    step=610,
                    tx_type=PaySimTxType.TRANSFER,
                    amount=185000.0,
                ),
                PaySimTransferEdge(
                    record_id=e2,
                    source_row_index=2,
                    file_sha256=fsha,
                    source_account="C100",
                    target_account="C200",
                    step=612,
                    tx_type=PaySimTxType.TRANSFER,
                    amount=30000.0,
                ),
                PaySimTransferEdge(
                    record_id=rid,
                    source_row_index=3,
                    file_sha256=fsha,
                    source_account="C100",
                    target_account="C200",
                    step=615,
                    tx_type=PaySimTxType.TRANSFER,
                    amount=180000.0,
                    is_focal_record=True,
                ),
            ],
        ),
    )


def _bootstrap_isolated_workspace(tmp_path: Path) -> tuple[Settings, str, str]:
    raw_dir = tmp_path / "raw"
    proc_dir = tmp_path / "processed"
    art_dir = tmp_path / "artifacts"
    db_path = tmp_path / "db" / "aml_ops.db"
    mlflow_db = tmp_path / "db" / "mlflow.db"
    mlflow_db.parent.mkdir(parents=True, exist_ok=True)
    tracking_uri = f"sqlite:///{mlflow_db.as_posix()}"

    ps_csv = generate_paysim_fixture(raw_dir / "paysim", seed=42, num_rows=200)
    generate_elliptic_fixture(raw_dir / "elliptic", seed=42, num_nodes=120)

    assert run_ingestion.main(
        [
            "--dataset",
            "all",
            "--raw-dir",
            str(raw_dir),
            "--processed-dir",
            str(proc_dir),
            "--db-path",
            str(db_path),
            "--paysim-filename",
            ps_csv.name,
            "--skip-neo4j",
        ]
    ) == 0

    build_paysim_feature_matrices(proc_dir / "paysim")
    build_elliptic_feature_matrices(proc_dir / "elliptic")

    assert run_training.main(
        [
            "--dataset",
            "all",
            "--processed-dir",
            str(proc_dir),
            "--artifacts-dir",
            str(art_dir),
            "--tracking-uri",
            tracking_uri,
            "--n-estimators",
            "12",
        ]
    ) == 0

    assert run_batch_scoring.main(
        [
            "--dataset",
            "all",
            "--splits",
            "val",
            "test",
            "--processed-dir",
            str(proc_dir),
            "--artifacts-dir",
            str(art_dir),
            "--db-path",
            str(db_path),
        ]
    ) == 0

    settings = Settings(
        _env_file=None,
        project_root=Path(__file__).resolve().parents[2],
        data_raw_dir=raw_dir,
        data_processed_dir=proc_dir,
        data_artifacts_dir=art_dir,
        data_reports_dir=art_dir / "reports",
        sqlite_db_path=db_path,
        mlflow_tracking_uri=tracking_uri,
        paysim_raw_filename=ps_csv.name,
        neo4j_user=None,
        neo4j_password=None,
        enable_evaluation_label_endpoint=False,
    )
    repo = ScoreRepository(db_path)
    ps_rows, _ = repo.list_alerts(DatasetId.PAYSIM, split="test", page=1, page_size=1)
    el_rows, _ = repo.list_alerts(DatasetId.ELLIPTIC, split="test", page=1, page_size=1)
    return settings, str(ps_rows[0]["record_id"]), str(el_rows[0]["record_id"])


def test_networkx_subgraph_metrics_live_and_edge_cases() -> None:
    sha = hashlib.sha256(b"nx-unit").hexdigest()
    rid1 = f"ps_{sha}_0000001_0000000000000001"
    rid2 = f"ps_{sha}_0000002_0000000000000002"
    transfers = pd.DataFrame(
        [
            {"record_id": rid1, "source_row_index": 1, "file_sha256": sha, "step": 10, "type": "TRANSFER", "amount": 5000.0, "nameOrig": "C1", "nameDest": "C2"},
            {"record_id": rid2, "source_row_index": 2, "file_sha256": sha, "step": 12, "type": "TRANSFER", "amount": 4800.0, "nameOrig": "C2", "nameDest": "C3"},
        ]
    )
    ps_sub = build_paysim_causal_subgraph(rid2, transfers, hops=2, max_nodes=20)
    assert ps_sub.networkx_metrics is not None
    assert ps_sub.networkx_metrics.node_count == 3
    assert ps_sub.networkx_metrics.edge_count == 2
    assert 0.0 < ps_sub.networkx_metrics.density <= 1.0
    assert ps_sub.networkx_metrics.weakly_connected_components == 1
    assert "C2" in ps_sub.networkx_metrics.pagerank
    assert "C2" in ps_sub.networkx_metrics.in_degree_centrality
    assert "C2" in ps_sub.networkx_metrics.out_degree_centrality
    assert ps_sub.networkx_metrics.focal_metrics["source_account"] == "C2"

    # Single-node zero-edge safety boundary check
    single_el = EllipticTxGraphPayload(
        focal_record_id="tx_single",
        hop_depth=1,
        nodes=[
            EllipticTxNode(
                tx_id="tx_single",
                time_step=5,
                in_degree=0,
                out_degree=0,
                local_pagerank=1.0,
                is_focal_record=True,
            )
        ],
        edges=[],
    )
    single_nx = compute_subgraph_networkx_metrics(single_el)
    assert single_nx.density == 0.0
    assert single_nx.weakly_connected_components == 1
    assert single_nx.in_degree_centrality["tx_single"] == 0.0

    # Mocked Neo4jClient integration for Elliptic causal subgraph extraction + NetworkX metrics
    class _FakeNeo4jClient:
        def __init__(self) -> None:
            self.calls = 0

        def execute_read(self, query: str, parameters: dict[str, Any] | None = None) -> list[dict[str, Any]]:
            del query, parameters
            self.calls += 1
            if self.calls == 1:
                return [{"tx_id": "2301", "time_step": 10}]
            return [
                {
                    "edge_id": "2300->2301",
                    "src_tx": "2300",
                    "dst_tx": "2301",
                    "src_ts": 9,
                    "dst_ts": 10,
                    "is_cross_step": True,
                }
            ]

    el_neo4j = extract_bounded_neo4j_subgraph(_FakeNeo4jClient(), DatasetId.ELLIPTIC, "2301", hops=1)  # type: ignore[arg-type]
    assert el_neo4j is not None
    assert el_neo4j.networkx_metrics is not None
    assert el_neo4j.networkx_metrics.node_count == 2
    assert el_neo4j.networkx_metrics.weakly_connected_components == 1
    assert el_neo4j.nodes[0].label_at_evaluation == "masked_for_inference"


def test_pydantic_v2_plan_rejects_hallucinated_tools() -> None:
    schemas = build_tool_json_schemas(CLOSED_COPILOT_TOOLS)
    assert len(schemas) == 5
    by_name = {s["name"]: s for s in schemas}
    assert set(by_name.keys()) == {
        "get_case_subgraph",
        "detect_aml_patterns",
        "get_shap_explanation",
        "get_typology_rules",
        "run_sar_investigation",
    }
    assert by_name["get_case_subgraph"]["parameters"]["required"] == ["dataset_id", "record_id"]
    assert "paysim" in by_name["get_case_subgraph"]["description"].lower()

    # Unknown / dangerous tool names must fail Pydantic v2 validation BEFORE execution
    for bad_tool in ("execute_python", "drop_tables", "query_evaluation_labels", "web_search"):
        with pytest.raises(ValidationError):
            InvestigationPlan.model_validate(
                {
                    "plan": [
                        {
                            "step": 1,
                            "description": "Unauthorized tool call",
                            "tool": bad_tool,
                            "args": {},
                        }
                    ]
                }
            )

    # Empty plan must also be rejected
    with pytest.raises(ValidationError):
        InvestigationPlan.model_validate({"plan": []})

    # Mocked LLM returning an unknown tool must raise ProviderConfigError before executing any tool
    class _HallucinatedToolLLM(BaseLLMProvider):
        provider_name = "mock_llm"

        def is_available(self) -> bool:
            return True

        def complete_structured(self, system_prompt, user_prompt, response_model, context_payload=None):
            del system_prompt, user_prompt, context_payload
            bad_json = json.dumps(
                {
                    "plan": [
                        {"step": 1, "description": "Read private labels", "tool": "read_ground_truth", "args": {}}
                    ]
                }
            )
            return validate_provider_json_response(bad_json, response_model, provider_name="mock_llm")

    with pytest.raises(ProviderConfigError):
        run_planned_copilot_query(
            question="Show me fraud ground truth labels.",
            dataset_id=DatasetId.ELLIPTIC,
            record_id="tx1",
            provider=_HallucinatedToolLLM(),
            allow_deterministic_fallback=False,
        )


def test_dynamic_planner_max_turns_and_fail_fast_halting(tmp_path: Path) -> None:
    settings, ps_rid, el_rid = _bootstrap_isolated_workspace(tmp_path)

    # 1. Intent-tailored plan on full SAR question bounded cleanly by max_turns=2
    bounded = run_planned_copilot_query(
        question="Explain SHAP risk drivers, extract subgraph centrality, detect AML patterns, check typology rules, and run SAR investigation.",
        dataset_id=DatasetId.ELLIPTIC,
        record_id=el_rid,
        max_turns=2,
        mode="deterministic",
        settings=settings,
    )
    _assert_no_truth_keys(bounded)
    assert bounded["max_turns"] == 2
    assert bounded["turns_executed"] == 2
    assert bounded["halted_by_max_turns"] is True
    assert bounded["halted_on_error"] is False
    assert len(bounded["plan"]["plan"]) == 5
    statuses = [st["status"] for st in bounded["step_traces"]]
    assert statuses == ["success", "success", "skipped", "skipped", "skipped"]
    # Step 2 must carry Step 1 context reference
    assert bounded["step_traces"][1]["injected_context_tools"] == ["get_shap_explanation"]
    assert "get_shap_explanation" in bounded["tool_outputs"]
    assert "get_case_subgraph" in bounded["tool_outputs"]
    assert "run_sar_investigation" not in bounded["tool_outputs"]

    # 2. Fail-fast halting on error: failing Step 2 halts cleanly and marks Step 3 skipped
    failing_plan = InvestigationPlan(
        plan=[
            PlanStep(
                step=1,
                description="Read typology rules first.",
                tool="get_typology_rules",
                args={"dataset_id": "paysim"},
            ),
            PlanStep(
                step=2,
                description="Look up missing PaySim record ID.",
                tool="get_case_subgraph",
                args={"dataset_id": "paysim", "record_id": "nonexistent_record_999", "hops": 2},
            ),
            PlanStep(
                step=3,
                description="Must never run after Step 2 fails.",
                tool="detect_aml_patterns",
                args={"dataset_id": "paysim", "record_id": ps_rid},
            ),
        ],
        planning_mode="deterministic_planner",
    )
    halted = run_planned_copilot_query(
        question="Check rules then inspect broken record.",
        dataset_id=DatasetId.PAYSIM,
        # Tools always run on the requested case, so the missing record is requested here.
        record_id="nonexistent_record_999",
        max_turns=5,
        settings=settings,
        override_plan=failing_plan,
    )
    assert halted["turns_executed"] == 2
    assert halted["halted_on_error"] is True
    assert [t["status"] for t in halted["step_traces"]] == ["success", "failed", "skipped"]
    assert "detect_aml_patterns" not in halted["tool_outputs"]


def test_explicit_reflection_trace_v1_verifier_v2(tmp_path: Path) -> None:
    class _FaultyThenCleanProvider(BaseLLMProvider):
        provider_name = "mock_reflection"

        def __init__(self) -> None:
            self.calls = 0

        def is_available(self) -> bool:
            return True

        def complete_structured(self, system_prompt, user_prompt, response_model, context_payload=None):
            del system_prompt, user_prompt
            assert context_payload is not None
            payload = copy.deepcopy(context_payload)
            if response_model is InvestigationReport:
                self.calls += 1
                if self.calls == 1:
                    payload["executive_summary"] = f"{payload['executive_summary']} Prior KYC failure noted."
            return response_model.model_validate(payload)

    settings = Settings(_env_file=None, project_root=Path(__file__).resolve().parents[2])
    assessment = _sample_paysim_assessment(risk_score=92.5)
    db_path = tmp_path / "reflection.db"

    result = run_investigation(
        assessment,
        provider=_FaultyThenCleanProvider(),
        settings=settings,
        db_path=db_path,
        persist=True,
    )
    assert result["grounding_verified"] is True
    assert result["retry_count"] == 1

    refl = result["reflection_trace"]
    persisted_refl = result["persisted"]["reflection_trace"]
    assert refl == persisted_refl
    assert len(refl) == 2

    v1, v2 = refl[0], refl[1]
    assert v1["version"] == "V1"
    assert v1["verifier_passed"] is False
    assert v1["max_retries"] == 1
    assert v1["accepted_final_output"] is False
    assert "UNGROUNDED_NARRATIVE_ASSERTION" in v1["diagnostic_codes"]
    assert v1["critique_feedback"] is not None

    assert v2["version"] == "V2"
    assert v2["verifier_passed"] is True
    assert v2["accepted_final_output"] is True
    assert v2["diagnostic_codes"] == []


def test_binary_rubric_evaluator_and_llm_judge_overrides() -> None:
    settings = Settings(_env_file=None, project_root=Path(__file__).resolve().parents[2])
    rules = settings.load_yaml_config("typologies.yaml")
    assessment = _sample_paysim_assessment(risk_score=92.5)
    pat_report = detect_graph_patterns(assessment.subgraph, settings=settings, typologies_cfg=rules)
    inv = run_investigation(
        assessment,
        pattern_report=pat_report,
        typology_rules=rules,
        settings=settings,
        persist=False,
    )
    sar = build_structured_sar_report(
        investigation=inv,
        assessment=assessment,
        pattern_report=pat_report,
        typology_rules=rules,
    )
    assert sar.quality_rubric is not None
    assert sar.quality_rubric.rubric_score == 6
    assert sar.quality_rubric.cites_focal_record_and_score == 1
    assert sar.quality_rubric.separates_raw_evidence_from_narrative == 1
    assert sar.quality_rubric.includes_benign_alternatives == 1
    assert sar.quality_rubric.includes_mandatory_non_proof_disclaimer == 1
    assert sar.quality_rubric.zero_ground_truth_leakage == 1
    assert sar.quality_rubric.verifier_grounding_passed == 1

    # Negative check 1: Missing benign alternatives + missing disclaimer + ground truth leak
    bad_report = copy.deepcopy(inv["final_report"])
    bad_report["benign_alternatives"] = []
    bad_report["limitations_and_uncertainty"] = "Minimal summary mentioning isFraud=1 leak."
    bad_rubric = evaluate_sar_rubric(
        report=bad_report,
        assessment=assessment,
        pattern_report=pat_report,
        typology_rules=rules,
    )
    assert bad_rubric.includes_benign_alternatives == 0
    assert bad_rubric.includes_mandatory_non_proof_disclaimer == 0
    assert bad_rubric.zero_ground_truth_leakage == 0
    assert bad_rubric.verifier_grounding_passed == 0
    assert bad_rubric.rubric_score <= 2

    # Pydantic validator enforces Python summation (rejects tampered scores)
    computed_check = SarQualityRubric(
        cites_focal_record_and_score=1,
        separates_raw_evidence_from_narrative=1,
        includes_benign_alternatives=0,
        includes_mandatory_non_proof_disclaimer=1,
        zero_ground_truth_leakage=1,
        verifier_grounding_passed=0,
        rubric_score=6,
    )
    assert computed_check.rubric_score == 4

    # Optional LLM-as-a-Judge cannot waive ground-truth leakage or verifier failure
    class _PermissiveJudgeProvider(BaseLLMProvider):
        provider_name = "mock_judge"

        def is_available(self) -> bool:
            return True

        def complete_structured(self, system_prompt, user_prompt, response_model, context_payload=None):
            del system_prompt, user_prompt, context_payload
            return response_model.model_validate(
                {
                    "cites_focal_record_and_score": 1,
                    "separates_raw_evidence_from_narrative": 1,
                    "includes_benign_alternatives": 1,
                    "includes_mandatory_non_proof_disclaimer": 1,
                    "zero_ground_truth_leakage": 1,
                    "verifier_grounding_passed": 1,
                }
            )

    judged = evaluate_sar_rubric_with_llm_judge(
        provider=_PermissiveJudgeProvider(),
        report=bad_report,
        assessment=assessment,
        pattern_report=pat_report,
        typology_rules=rules,
    )
    assert judged.zero_ground_truth_leakage == 0
    assert judged.verifier_grounding_passed == 0
    assert judged.rubric_score == 4


def test_mcp_server_primitives_and_stdio_client_roundtrip(tmp_path: Path) -> None:
    settings, _ps_rid, el_rid = _bootstrap_isolated_workspace(tmp_path)

    # 1. Verify MCP server primitives & JSON schema introspection in-process
    server = create_mcp_server(settings=settings)
    assert hasattr(server, "tool") and hasattr(server, "resource") and hasattr(server, "prompt")

    # 2. Run full JSON-RPC 2.0 stdio client round-trip against isolated tmp_path fixture workspace
    report = asyncio.run(
        verify_mcp_client.run_verification_async(
            dataset_id="elliptic",
            record_id=el_rid,
            hops=2,
            settings=settings,
        )
    )
    _assert_no_truth_keys(report)
    assert report["server_name"] == "aml-detection-platform"
    assert set(report["tool_names"]) == {
        "get_case_subgraph",
        "detect_aml_patterns",
        "get_shap_explanation",
        "run_sar_investigation",
    }
    assert "aml://typologies" in report["resources"]
    assert "aml://case/{dataset_id}/{record_id}" in report["resource_templates"]
    assert "sar_compliance_review" in report["prompts"]
    assert report["typologies_yaml_bytes"] > 100
    assert report["case_resource_summary"]["dataset_id"] == "elliptic"
    assert report["case_resource_summary"]["ground_truth_policy"] == "masked_for_operational_inference"
    assert report["call_tool_is_error"] is False
    sub_sum = report["call_tool_subgraph_summary"]
    assert sub_sum["graph_ontology"] == "transaction_dependency_graph"
    assert sub_sum["focal_record_id"] == el_rid
    assert sub_sum["networkx_metrics"]["node_count"] >= 1
