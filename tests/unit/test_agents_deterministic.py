"""Phase 05 tests: 4-agent LangGraph investigation, deterministic verifier, and negative anti-hallucination guards."""

from __future__ import annotations

import ast
import copy
import json
from pathlib import Path
from typing import Any, TypeVar

import httpx
import pytest
from pydantic import BaseModel

from agents.graph import run_investigation
from agents.providers.base import BaseLLMProvider
from agents.providers.ollama_adapter import OllamaLLMProvider
from agents.providers.openai_adapter import OpenAILLMProvider
from agents.state import (
    CANONICAL_AGENT_NAMES,
    EvidenceReference,
    GroundedClaim,
    InvestigationReport,
    StructuredProposition,
    TriageFindings,
)
from agents.verifier import (
    NO_TYPOLOGY_MATCH_ID,
    NO_TYPOLOGY_MATCH_LABEL,
    _detect_contradictions,
    render_canonical_statement,
    verify_claims,
    verify_investigation_report,
)
from core.config import Settings
from core.exceptions import ProviderConfigError
from domain.contracts import (
    CanonicalRiskAssessment,
    EllipticFlowEdge,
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
    DispositionStatus,
    ExecutionMode,
    FeatureGroup,
    GraphOntology,
    PaySimTxType,
    RiskTier,
)
from graph.pattern_detector import detect_graph_patterns
from storage.repositories import InvestigationRepository
from storage.sqlite_db import connect_sqlite

TModel = TypeVar("TModel", bound=BaseModel)


def _sample_paysim_assessment(*, risk_score: float = 92.5, tx_type: PaySimTxType = PaySimTxType.TRANSFER) -> CanonicalRiskAssessment:
    file_sha = "a" * 64
    focal_rid = f"ps_{file_sha}_0000003_1234567890abcdef"
    e1 = f"ps_{file_sha}_0000001_0000000000000001"
    e2 = f"ps_{file_sha}_0000002_0000000000000002"
    tier = (
        RiskTier.CRITICAL
        if risk_score >= 85.0
        else (RiskTier.HIGH if risk_score >= 65.0 else (RiskTier.MEDIUM if risk_score >= 35.0 else RiskTier.LOW))
    )
    return CanonicalRiskAssessment(
        dataset_id=DatasetId.PAYSIM,
        record_id=focal_rid,
        entity_focus_label=f"{tx_type.value} C100 -> C200 @ step 610",
        graph_ontology=GraphOntology.ACCOUNT_TRANSFER_NETWORK,
        temporal_index=610,
        model_run_id="paysim_pre_tx_causal_xgboost_test",
        raw_probability=round(risk_score / 100.0, 4),
        calibrated_probability=round(risk_score / 100.0, 4),
        risk_score=risk_score,
        risk_tier=tier,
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
                raw_value=150000.0 if risk_score >= 50.0 else 120.0,
                shap_value=1.85 if risk_score >= 50.0 else -1.10,
                direction=(
                    AttributionDirection.INCREASES_RISK if risk_score >= 50.0 else AttributionDirection.DECREASES_RISK
                ),
            ),
            ShapFeatureAttribution(
                feature_name="orig_out_tx_count_24h",
                display_label="Origin Outgoing Tx Count (24h)",
                feature_group=FeatureGroup.GRAPH_TOPOLOGY,
                raw_value=4.0,
                shap_value=0.95 if risk_score >= 50.0 else -0.25,
                direction=(
                    AttributionDirection.INCREASES_RISK if risk_score >= 50.0 else AttributionDirection.DECREASES_RISK
                ),
            ),
        ],
        graph_contribution_ratio=0.3393,
        subgraph=PaySimAccountGraphPayload(
            focal_record_id=focal_rid,
            hop_depth=2,
            nodes=[
                PaySimAccountNode(
                    account_id="C099",
                    account_prefix="C",
                    in_degree_window=1,
                    out_degree_window=1,
                    total_sent_window=160000.0,
                    total_received_window=10000.0,
                ),
                PaySimAccountNode(
                    account_id="C100",
                    account_prefix="C",
                    in_degree_window=2,
                    out_degree_window=4,
                    total_sent_window=220000.0,
                    total_received_window=160000.0,
                ),
                PaySimAccountNode(
                    account_id="C200",
                    account_prefix="C",
                    in_degree_window=3,
                    out_degree_window=1,
                    total_sent_window=5000.0,
                    total_received_window=150000.0,
                ),
            ],
            edges=[
                PaySimTransferEdge(
                    record_id=e1,
                    source_row_index=1,
                    file_sha256=file_sha,
                    source_account="C099",
                    target_account="C100",
                    step=605,
                    tx_type=PaySimTxType.TRANSFER,
                    amount=160000.0,
                    is_focal_record=False,
                ),
                PaySimTransferEdge(
                    record_id=e2,
                    source_row_index=2,
                    file_sha256=file_sha,
                    source_account="C100",
                    target_account="C200",
                    step=608,
                    tx_type=PaySimTxType.TRANSFER,
                    amount=50000.0,
                    is_focal_record=False,
                ),
                PaySimTransferEdge(
                    record_id=focal_rid,
                    source_row_index=3,
                    file_sha256=file_sha,
                    source_account="C100",
                    target_account="C200",
                    step=610,
                    tx_type=tx_type,
                    amount=150000.0 if risk_score >= 50.0 else 120.0,
                    is_focal_record=True,
                ),
            ],
        ),
    )


def _sample_elliptic_assessment(*, risk_score: float = 80.0) -> CanonicalRiskAssessment:
    tier = RiskTier.CRITICAL if risk_score >= 85.0 else (RiskTier.HIGH if risk_score >= 65.0 else RiskTier.LOW)
    return CanonicalRiskAssessment(
        dataset_id=DatasetId.ELLIPTIC,
        record_id="tx_focal",
        entity_focus_label="Bitcoin Tx tx_focal @ time_step 42",
        graph_ontology=GraphOntology.TRANSACTION_DEPENDENCY_GRAPH,
        temporal_index=42,
        model_run_id="elliptic_full_causal_xgboost_test",
        raw_probability=round(risk_score / 100.0, 4),
        calibrated_probability=round(risk_score / 100.0, 4),
        risk_score=risk_score,
        risk_tier=tier,
        label_semantics_disclaimer=(
            "Elliptic illicit labels reflect entities attributed to diverse cybercrimes and are NOT "
            "proof of money laundering. Unknown nodes (~77%) are never converted to licit and remain "
            "active in causal graph topology. Evaluation represents batch end-of-timestep detection."
        ),
        shap_base_value=-0.31,
        top_attributions=[
            ShapFeatureAttribution(
                feature_name="feat_2",
                display_label="Anonymized Local Tx Feature #2 (feat_2)",
                feature_group=FeatureGroup.ANONYMIZED_LOCAL,
                raw_value=1.75,
                shap_value=0.82 if risk_score >= 50.0 else -0.90,
                direction=(
                    AttributionDirection.INCREASES_RISK if risk_score >= 50.0 else AttributionDirection.DECREASES_RISK
                ),
            ),
            ShapFeatureAttribution(
                feature_name="tx_pagerank_le_t",
                display_label="Causal Prefix Local PageRank",
                feature_group=FeatureGroup.GRAPH_TOPOLOGY,
                raw_value=0.045,
                shap_value=0.25,
                direction=AttributionDirection.INCREASES_RISK,
            ),
        ],
        graph_contribution_ratio=0.2336,
        subgraph=EllipticTxGraphPayload(
            focal_record_id="tx_focal",
            hop_depth=2,
            nodes=[
                EllipticTxNode(
                    tx_id="tx_prev",
                    time_step=40,
                    in_degree=1,
                    out_degree=1,
                    local_pagerank=0.012,
                    is_focal_record=False,
                ),
                EllipticTxNode(
                    tx_id="tx_focal",
                    time_step=42,
                    in_degree=2,
                    out_degree=2,
                    local_pagerank=0.045,
                    is_focal_record=True,
                ),
                EllipticTxNode(
                    tx_id="tx_next",
                    time_step=42,
                    in_degree=1,
                    out_degree=0,
                    local_pagerank=0.021,
                    is_focal_record=False,
                ),
            ],
            edges=[
                EllipticFlowEdge(
                    edge_id="tx_prev->tx_focal",
                    source_tx_id="tx_prev",
                    target_tx_id="tx_focal",
                    source_time_step=40,
                    target_time_step=42,
                    is_cross_step=True,
                ),
                EllipticFlowEdge(
                    edge_id="tx_focal->tx_next",
                    source_tx_id="tx_focal",
                    target_tx_id="tx_next",
                    source_time_step=42,
                    target_time_step=42,
                    is_cross_step=False,
                ),
            ],
        ),
    )


def test_deterministic_four_agent_e2e_paysim_and_elliptic_with_sqlite_persistence(tmp_path: Path) -> None:
    settings = Settings(_env_file=None, project_root=Path(__file__).resolve().parents[2])
    db_path = tmp_path / "db" / "aml_ops.db"

    ps_assessment = _sample_paysim_assessment(risk_score=92.5)
    ps_res = run_investigation(ps_assessment, settings=settings, db_path=db_path, persist=True)
    assert ps_res["grounding_verified"] is True
    assert ps_res["grounding_warnings"] == []
    assert ps_res["retry_count"] == 0
    assert ps_res["recommended_action"] == "ESCALATE_STR_REVIEW"
    assert [t["agent_name"] for t in ps_res["traces"]][2:] == ["compliance_agent", "supervisor_narrator_agent"]
    assert {t["agent_name"] for t in ps_res["traces"]} == set(CANONICAL_AGENT_NAMES)
    assert len(ps_res["traces"]) == 4

    el_assessment = _sample_elliptic_assessment(risk_score=80.0)
    el_res = run_investigation(el_assessment, settings=settings, db_path=db_path, persist=True)
    assert el_res["grounding_verified"] is True
    assert el_res["grounding_warnings"] == []
    assert el_res["recommended_action"] == "ENHANCED_DUE_DILIGENCE"
    assert el_res["explainability_report"]["anonymized_feature_dominant"] is True
    assert el_res["explainability_report"]["anonymized_feature_share"] > 0.5
    assert "feat_2..feat_166" in el_res["final_report"]["limitations_and_uncertainty"]

    # Low-risk assessment must NOT fabricate typology rules
    low_ps = _sample_paysim_assessment(risk_score=18.0, tx_type=PaySimTxType.PAYMENT)
    low_res = run_investigation(low_ps, settings=settings, db_path=db_path, persist=True)
    assert low_res["grounding_verified"] is True
    assert low_res["recommended_action"] == "DISMISS_LOW_RISK"
    assert low_res["final_report"]["typology_mapping"][0]["typology_id"] == "NO_TYPOLOGY_MATCH"

    # Verify SQLite persistence and zero ground-truth columns/tokens
    repo = InvestigationRepository(db_path)
    loaded = repo.get_investigation(ps_res["investigation_id"])
    assert loaded is not None
    assert loaded["grounding_verified"] is True
    assert loaded["execution_mode"] == ExecutionMode.DETERMINISTIC.value
    assert len(loaded["traces"]) == 4
    assert [t["step_order"] for t in loaded["traces"]] == [1, 2, 3, 4]
    assert "CONFIRMED_SUSPICIOUS" not in str(loaded["final_report"])
    for forbidden in ("isFraud", "isFlaggedFraud", "proxy_ground_truth"):
        assert forbidden not in loaded
        assert forbidden not in loaded["final_report"]

    # Verify analyst disposition update & audit_logs atomicity + enum enforcement
    updated = repo.update_analyst_disposition(
        ps_res["investigation_id"],
        disposition=DispositionStatus.CONFIRMED_SUSPICIOUS.value,
        notes="Verified velocity burst with pattern evidence",
        actor="analyst_test",
    )
    assert updated is not None
    assert updated["analyst_disposition"] == "CONFIRMED_SUSPICIOUS"
    with pytest.raises(ValueError, match="Invalid analyst disposition"):
        repo.update_analyst_disposition(ps_res["investigation_id"], disposition="NOT_A_DISPOSITION")

    conn = connect_sqlite(db_path)
    try:
        audit_cnt = conn.execute("SELECT COUNT(*) FROM audit_logs WHERE action = 'investigation_completed';").fetchone()[0]
        disp_cnt = conn.execute("SELECT COUNT(*) FROM audit_logs WHERE action = 'analyst_disposition_updated';").fetchone()[0]
        assert audit_cnt == 3
        assert disp_cnt == 1
    finally:
        conn.close()


class _FaultyThenCleanProvider(BaseLLMProvider):
    """Test provider injecting an ungrounded narrative claim on Pass 1, then clean output on Pass 2."""

    provider_name: str = "mock_retry"

    def __init__(self, *, fail_both_passes: bool = False) -> None:
        self.fail_both_passes = fail_both_passes
        self.report_calls = 0

    def is_available(self) -> bool:
        return True

    def complete_structured(
        self,
        system_prompt: str,
        user_prompt: str,
        response_model: type[TModel],
        context_payload: dict[str, Any] | None = None,
    ) -> TModel:
        del system_prompt, user_prompt
        assert context_payload is not None
        payload = copy.deepcopy(context_payload)
        if response_model is InvestigationReport:
            self.report_calls += 1
            if self.report_calls == 1 or self.fail_both_passes:
                payload["executive_summary"] = (
                    f"{payload['executive_summary']} Account failed prior KYC checks."
                )
        return response_model.model_validate(payload)


def test_supervisor_bounded_single_retry_loop(tmp_path: Path) -> None:
    settings = Settings(_env_file=None, project_root=Path(__file__).resolve().parents[2])
    assessment = _sample_paysim_assessment(risk_score=92.5)

    recovering_provider = _FaultyThenCleanProvider(fail_both_passes=False)
    recovered = run_investigation(
        assessment,
        provider=recovering_provider,
        settings=settings,
        db_path=tmp_path / "rec.db",
        persist=True,
    )
    assert recovered["grounding_verified"] is True
    assert recovered["retry_count"] == 1
    assert recovering_provider.report_calls == 2
    # Prose faults are attributed to the narrator, so only the narrator is re-run.
    assert len(recovered["traces"]) == 5  # triage + explain + compliance + supervisor x2
    assert [t["iteration"] for t in recovered["persisted"]["traces"]] == [1, 1, 1, 1, 2]
    assert [t["step_order"] for t in recovered["persisted"]["traces"]] == [1, 2, 3, 4, 5]
    assert recovered["reflection_trace"][0]["responsible_agent"] == "supervisor_narrator_agent"
    assert recovered["reflection_trace"][0]["will_retry"] is True

    failing_provider = _FaultyThenCleanProvider(fail_both_passes=True)
    stopped = run_investigation(
        assessment,
        provider=failing_provider,
        settings=settings,
        db_path=tmp_path / "fail.db",
        persist=True,
    )
    # The wrong text never becomes the official report: verified evidence replaces it.
    assert stopped["grounding_verified"] is True
    assert "KYC" not in json.dumps(stopped["final_report"])
    assert stopped["reflection_trace"][-1]["verifier_passed"] is False
    assert stopped["reflection_trace"][-1]["replaced_by_verified_report"] is True
    assert stopped["status"] == "COMPLETED_WITH_WARNINGS"
    assert stopped["execution_mode"] == ExecutionMode.MIXED.value
    assert stopped["retry_count"] == 1
    assert failing_provider.report_calls == 2  # Never infinite-loops (> 1 retry forbidden)
    assert len(stopped["grounding_warnings"]) >= 1
    assert [t["iteration"] for t in stopped["persisted"]["traces"]] == [1, 1, 1, 1, 2]
    assert [t["step_order"] for t in stopped["persisted"]["traces"]] == [1, 2, 3, 4, 5]
    assert stopped["reflection_trace"][-1]["will_retry"] is False


def _clean_report_and_context(assessment: CanonicalRiskAssessment) -> tuple[dict[str, Any], Any, dict[str, Any]]:
    settings = Settings(_env_file=None, project_root=Path(__file__).resolve().parents[2])
    rules = settings.load_yaml_config("typologies.yaml")
    pat_report = detect_graph_patterns(assessment.subgraph, settings=settings, typologies_cfg=rules)
    res = run_investigation(assessment, pattern_report=pat_report, typology_rules=rules, settings=settings, persist=False)
    return res["final_report"], pat_report, rules


def test_negative_predicate_allowlist_and_citation_validation() -> None:
    assessment = _sample_paysim_assessment(risk_score=92.5)
    report, pat_report, rules = _clean_report_and_context(assessment)

    # (a.1) Non-allowlisted predicate
    bad_pred = copy.deepcopy(report)
    bad_pred["summary_claims"][0]["proposition"]["predicate"] = "HAS_SECRET_CLEARANCE"
    res = verify_investigation_report(bad_pred, assessment, pat_report, rules)
    assert not res.passed
    assert any(d.code == "DISALLOWED_PREDICATE" for d in res.diagnostics)

    # (a.2) Empty evidence_refs
    no_refs = copy.deepcopy(report)
    no_refs["summary_claims"][0]["evidence_refs"] = []
    res = verify_investigation_report(no_refs, assessment, pat_report, rules)
    assert not res.passed
    assert any(d.code == "MISSING_EVIDENCE_REF" for d in res.diagnostics)

    # (a.3) Invalid / out-of-bounds source_path
    bad_path = copy.deepcopy(report)
    bad_path["summary_claims"][0]["evidence_refs"][0]["source_path"] = "top_attributions[999].shap_value"
    res = verify_investigation_report(bad_path, assessment, pat_report, rules)
    assert not res.passed
    assert any(d.code in {"INVALID_SOURCE_PATH", "PREDICATE_PATH_INCOMPATIBLE"} for d in res.diagnostics)

    # (a.4) Predicate-incompatible source_path (HAS_RISK_SCORE pointing to subgraph node attribute)
    incompat = copy.deepcopy(report)
    incompat["summary_claims"][0]["evidence_refs"][0]["source_path"] = "subgraph.nodes[0].in_degree_window"
    res = verify_investigation_report(incompat, assessment, pat_report, rules)
    assert not res.passed
    assert any(d.code == "PREDICATE_PATH_INCOMPATIBLE" for d in res.diagnostics)

    # (a.5) Mismatched expected_value
    bad_exp = copy.deepcopy(report)
    bad_exp["summary_claims"][0]["evidence_refs"][0]["expected_value"] = 12.34
    res = verify_investigation_report(bad_exp, assessment, pat_report, rules)
    assert not res.passed
    assert any(d.code == "EXPECTED_VALUE_MISMATCH" for d in res.diagnostics)

    # (a.6) Unknown record_id
    unknown_rid = copy.deepcopy(report)
    unknown_rid["summary_claims"][0]["proposition"]["subject_id"] = "UNKNOWN_RECORD_999"
    unknown_rid["summary_claims"][0]["evidence_refs"][0]["record_id"] = "UNKNOWN_RECORD_999"
    res_unk = verify_investigation_report(unknown_rid, assessment, pat_report, rules)
    assert not res_unk.passed
    assert any(d.code == "ENTITY_PATH_MISMATCH" for d in res_unk.diagnostics)


def test_negative_entity_path_binding_mismatches() -> None:
    ps_assessment = _sample_paysim_assessment(risk_score=92.5)
    settings = Settings(_env_file=None, project_root=Path(__file__).resolve().parents[2])
    rules = settings.load_yaml_config("typologies.yaml")
    ps_pat = detect_graph_patterns(ps_assessment.subgraph, settings=settings, typologies_cfg=rules)

    # Cross-account misattribution on PaySim: C100 claiming C200's node[2] field
    cross_node_claim = GroundedClaim(
        claim_id="bad_entity_node",
        section="triage",
        proposition=StructuredProposition(
            subject_id="C100",
            predicate="ACCOUNT_HAS_IN_DEGREE",
            operator="==",
            value=3,
            unit="count",
        ),
        evidence_refs=[EvidenceReference(record_id="C100", source_path="subgraph.nodes[2].in_degree_window", expected_value=3)],
        rendered_statement="Account C100 has prior-window in-degree equal to 3.",
    )
    res_node = verify_claims([cross_node_claim], ps_assessment, ps_pat, rules)
    assert not res_node.passed
    assert any(d.code == "ENTITY_PATH_MISMATCH" for d in res_node.diagnostics)

    # Cross-entity misattribution on Elliptic: focal tx citing neighbor node's PageRank as focal record
    el_assessment = _sample_elliptic_assessment(risk_score=80.0)
    el_pat = detect_graph_patterns(el_assessment.subgraph, settings=settings, typologies_cfg=rules)
    cross_el_claim = GroundedClaim(
        claim_id="bad_entity_el",
        section="triage",
        proposition=StructuredProposition(
            subject_id="tx_focal",
            predicate="TX_HAS_LOCAL_PAGERANK",
            operator="==",
            value=0.012,
            unit="pagerank",
        ),
        evidence_refs=[
            EvidenceReference(record_id="tx_focal", source_path="subgraph.nodes[0].local_pagerank", expected_value=0.012)
        ],
        rendered_statement="Transaction tx_focal has causal-prefix PageRank equal to 0.012.",
    )
    res_el = verify_claims([cross_el_claim], el_assessment, el_pat, rules)
    assert not res_el.passed
    assert any(d.code == "ENTITY_PATH_MISMATCH" for d in res_el.diagnostics)

    # Cross-edge misattribution on PaySim: focal transfer citing prior edge[0] amount as focal record
    cross_edge_claim = GroundedClaim(
        claim_id="bad_entity_edge",
        section="triage",
        proposition=StructuredProposition(
            subject_id=ps_assessment.record_id,
            predicate="TRANSFER_HAS_AMOUNT",
            operator="==",
            value=160000.0,
            unit="currency_units",
        ),
        evidence_refs=[
            EvidenceReference(
                record_id=ps_assessment.record_id,
                source_path="subgraph.edges[0].amount",
                expected_value=160000.0,
            )
        ],
        rendered_statement=f"Transfer {ps_assessment.record_id} has amount equal to 160000.0.",
    )
    res_edge = verify_claims([cross_edge_claim], ps_assessment, ps_pat, rules)
    assert not res_edge.passed
    assert any(d.code == "ENTITY_PATH_MISMATCH" for d in res_edge.diagnostics)


def test_negative_proposition_vs_data_and_typology_prerequisites() -> None:
    assessment = _sample_paysim_assessment(risk_score=92.5)
    settings = Settings(_env_file=None, project_root=Path(__file__).resolve().parents[2])
    rules = settings.load_yaml_config("typologies.yaml")
    pat_report = detect_graph_patterns(assessment.subgraph, settings=settings, typologies_cfg=rules)

    # Distorted inequality threshold: focal edge amount is 150000, claim asserts >= 500000
    prop = StructuredProposition(
        subject_id=assessment.record_id,
        predicate="TRANSFER_HAS_AMOUNT",
        operator=">=",
        value=500000.0,
        unit="currency_units",
    )
    bad_thresh = GroundedClaim(
        claim_id="bad_thresh",
        section="triage",
        proposition=prop,
        evidence_refs=[EvidenceReference(record_id=assessment.record_id, source_path="subgraph.edges[2].amount", expected_value=150000.0)],
        rendered_statement=render_canonical_statement(prop),
    )
    res_thr = verify_claims([bad_thresh], assessment, pat_report, rules)
    assert not res_thr.passed
    assert any(d.code == "PROPOSITION_MISMATCH" for d in res_thr.diagnostics)

    # Unmet typology prerequisites: low-risk PAYMENT claiming PAYSIM_RAPID_PASSTHROUGH_LAYERING
    low_ps = _sample_paysim_assessment(risk_score=18.0, tx_type=PaySimTxType.PAYMENT)
    low_pat = detect_graph_patterns(low_ps.subgraph, settings=settings, typologies_cfg=rules)
    typ_prop = StructuredProposition(
        subject_id=low_ps.record_id,
        predicate="MATCHES_TYPOLOGY_RULE",
        operator="==",
        value="PAYSIM_RAPID_PASSTHROUGH_LAYERING",
        attribute_key="PAYSIM_RAPID_PASSTHROUGH_LAYERING",
    )
    bad_typ = GroundedClaim(
        claim_id="bad_typ",
        section="typology_mapping",
        proposition=typ_prop,
        evidence_refs=[EvidenceReference(record_id=low_ps.record_id, source_path="risk_score", expected_value=18.0)],
        rendered_statement=render_canonical_statement(typ_prop),
    )
    res_typ = verify_claims([bad_typ], low_ps, low_pat, rules)
    assert not res_typ.passed
    assert any(d.code == "PROPOSITION_MISMATCH" for d in res_typ.diagnostics)

    # Wrong disposition recommendation for CRITICAL assessment
    disp_prop = StructuredProposition(
        subject_id=assessment.record_id,
        predicate="RECOMMENDS_DISPOSITION",
        operator="==",
        value="DISMISS_LOW_RISK",
    )
    bad_disp = GroundedClaim(
        claim_id="bad_disp",
        section="recommended_next_steps",
        proposition=disp_prop,
        evidence_refs=[EvidenceReference(record_id=assessment.record_id, source_path="risk_tier", expected_value="CRITICAL")],
        rendered_statement=render_canonical_statement(disp_prop),
    )
    res_disp = verify_claims([bad_disp], assessment, pat_report, rules)
    assert not res_disp.passed
    assert any(d.code == "PROPOSITION_MISMATCH" for d in res_disp.diagnostics)


class _CorruptingStageProvider(BaseLLMProvider):
    """Corrupts one stage's payload on its first call to exercise responsible-agent routing."""

    provider_name: str = "mock_stage"

    def __init__(self, *, stage: str) -> None:
        self.stage = stage
        self.calls = 0
        self.report_prompts: list[str] = []

    def is_available(self) -> bool:
        return True

    def complete_structured(
        self,
        system_prompt: str,
        user_prompt: str,
        response_model: type[TModel],
        context_payload: dict[str, Any] | None = None,
    ) -> TModel:
        del system_prompt
        assert context_payload is not None
        payload = copy.deepcopy(context_payload)
        if response_model is InvestigationReport:
            self.report_prompts.append(user_prompt)
        if response_model is TriageFindings and self.stage == "triage_agent":
            self.calls += 1
            if self.calls == 1:
                for claim in payload["claims"]:
                    if claim["claim_id"] == "tr_temporal_idx":
                        claim["proposition"]["value"] = 999_999
                        claim["evidence_refs"][0]["expected_value"] = 999_999
        return response_model.model_validate(payload)


def _raw_claim(claim_id: str, predicate: str, value: Any, attr: str | None) -> dict[str, Any]:
    return {
        "claim_id": claim_id,
        "section": "triage",
        "proposition": {
            "subject_id": "X1",
            "predicate": predicate,
            "operator": "==",
            "value": value,
            "attribute_key": attr,
        },
        "evidence_refs": [{"record_id": "X1", "source_path": "risk_score", "expected_value": value}],
        "rendered_statement": "placeholder",
    }


def test_attribute_key_cannot_split_conflicting_values() -> None:
    """attribute_key must not hide a conflict on a predicate that is not attribute-scoped."""
    split = _detect_contradictions(
        [
            _raw_claim("c_a", "HAS_RISK_SCORE", 92.5, "scope_a"),
            _raw_claim("c_b", "HAS_RISK_SCORE", 12.0, "scope_b"),
        ]
    )
    assert any(d.code == "CONTRADICTORY_CLAIMS" for d in split)

    unscoped = _detect_contradictions(
        [
            _raw_claim("c_u1", "HAS_RISK_SCORE", 92.5, None),
            _raw_claim("c_u2", "HAS_RISK_SCORE", 12.0, "scope_b"),
        ]
    )
    assert any(d.code == "CONTRADICTORY_CLAIMS" for d in unscoped)

    # Positive control: genuinely attribute-scoped predicates may legitimately repeat with distinct values.
    legitimate = _detect_contradictions(
        [
            _raw_claim("c_t1", "MATCHES_TYPOLOGY_RULE", "PAYSIM_RAPID_PASSTHROUGH_LAYERING", "PAYSIM_RAPID_PASSTHROUGH_LAYERING"),
            _raw_claim("c_t2", "MATCHES_TYPOLOGY_RULE", "PAYSIM_SMURFING_FAN_IN_OUT", "PAYSIM_SMURFING_FAN_IN_OUT"),
        ]
    )
    assert not any(d.code == "CONTRADICTORY_CLAIMS" for d in legitimate)


def test_agent_traces_carry_model_and_latency_telemetry() -> None:
    settings = Settings(_env_file=None, project_root=Path(__file__).resolve().parents[2])
    assessment = _sample_paysim_assessment(risk_score=92.5)
    res = run_investigation(assessment, settings=settings, persist=False)

    assert res["traces"]
    for trace in res["traces"]:
        usage = trace["token_usage"]
        assert set(usage) >= {"provider", "mode", "model", "latency_ms", "prompt_tokens", "completion_tokens"}
        assert usage["provider"] == "deterministic"
        assert usage["model"] == "deterministic"
        assert usage["latency_ms"] is not None


def test_reflection_routing_targets_the_responsible_stage(tmp_path: Path) -> None:
    """A triage claim defect must re-run triage (not compliance) and stay bounded to one retry."""
    settings = Settings(_env_file=None, project_root=Path(__file__).resolve().parents[2])
    assessment = _sample_paysim_assessment(risk_score=92.5)
    provider = _CorruptingStageProvider(stage="triage_agent")

    res = run_investigation(
        assessment,
        provider=provider,
        settings=settings,
        db_path=tmp_path / "stage_retry.db",
        persist=True,
    )
    assert provider.calls == 2  # triage re-executed exactly once
    assert res["grounding_verified"] is True
    assert res["retry_count"] == 1
    assert res["reflection_trace"][0]["responsible_agent"] == "triage_agent"
    assert res["reflection_trace"][0]["responsible_agent_diagnostic_counts"]["triage_agent"] >= 1

    traces = res["persisted"]["traces"]
    # The parallel evidence branches may finish in either order; compare the (stage, pass) multiset.
    assert sorted((t["agent_name"], t["iteration"]) for t in traces) == sorted(
        [
            ("triage_agent", 1),
            ("explainability_agent", 1),
            ("compliance_agent", 1),
            ("supervisor_narrator_agent", 1),
            ("triage_agent", 2),
            ("explainability_agent", 2),
            ("compliance_agent", 2),
            ("supervisor_narrator_agent", 2),
        ]
    )


def test_narrator_receives_actionable_revision_feedback() -> None:
    """Pass 2 of the narrator must carry the verifier diagnostics that caused the retry."""
    settings = Settings(_env_file=None, project_root=Path(__file__).resolve().parents[2])
    assessment = _sample_paysim_assessment(risk_score=92.5)

    class _RecordingProvider(_FaultyThenCleanProvider):
        provider_name = "mock_recording"

        def __init__(self) -> None:
            super().__init__(fail_both_passes=True)
            self.prompts: list[str] = []

        def complete_structured(self, system_prompt, user_prompt, response_model, context_payload=None):
            if response_model is InvestigationReport:
                self.prompts.append(user_prompt)
            return super().complete_structured(system_prompt, user_prompt, response_model, context_payload)

    recorder = _RecordingProvider()
    run_investigation(assessment, provider=recorder, settings=settings, persist=False)

    assert len(recorder.prompts) == 2
    assert "revision_feedback\": null" in recorder.prompts[0]
    assert "revision_feedback\": null" not in recorder.prompts[1]
    assert "UNGROUNDED_NARRATIVE_ASSERTION" in recorder.prompts[1]
    assert recorder.prompts[0] != recorder.prompts[1]


def test_deterministic_retry_is_a_bounded_noop() -> None:
    """With no input change, a deterministic retry reproduces byte-identical output and stops."""
    settings = Settings(_env_file=None, project_root=Path(__file__).resolve().parents[2])
    assessment = _sample_paysim_assessment(risk_score=92.5)
    provider = _FaultyThenCleanProvider(fail_both_passes=True)

    res = run_investigation(assessment, provider=provider, settings=settings, persist=False)
    assert provider.report_calls == 2
    assert res["retry_count"] == 1
    assert res["status"] == "COMPLETED_WITH_WARNINGS"
    v1 = res["reflection_trace"][0]["draft_report_snapshot"]
    v2 = res["reflection_trace"][1]["draft_report_snapshot"]
    assert json.dumps(v1, sort_keys=True) == json.dumps(v2, sort_keys=True)
    assert res["reflection_trace"][1]["will_retry"] is False


def test_run_investigation_fails_fast_when_provider_unavailable() -> None:
    """An unreachable non-deterministic provider must fail clearly before entering the graph."""

    class _UnavailableProvider(BaseLLMProvider):
        provider_name = "mock_down"

        def is_available(self) -> bool:
            return False

        def complete_structured(self, system_prompt, user_prompt, response_model, context_payload=None):
            raise AssertionError("must not be called")  # pragma: no cover - guard asserts

    settings = Settings(_env_file=None, project_root=Path(__file__).resolve().parents[2])
    assessment = _sample_paysim_assessment(risk_score=92.5)
    with pytest.raises(ProviderConfigError, match="is not available"):
        run_investigation(assessment, provider=_UnavailableProvider(), settings=settings, persist=False)


def _all_report_claims(report: dict[str, Any]) -> list[dict[str, Any]]:
    return [
        *(report.get("summary_claims") or []),
        *(report.get("typology_claims") or []),
        *(report.get("next_step_claims") or []),
    ]


def test_negative_false_no_typology_match_rejected() -> None:
    """Under-claiming a rule-matched case as NO_TYPOLOGY_MATCH must be rejected."""
    assessment = _sample_paysim_assessment(risk_score=92.5)
    report, pat_report, rules = _clean_report_and_context(assessment)
    matched_ids = {item["typology_id"] for item in report["typology_mapping"]}
    assert matched_ids, "expected deterministic typology matches for a CRITICAL transfer"

    nulled = copy.deepcopy(report)
    source_item = report["typology_mapping"][0]
    nulled["typology_mapping"] = [
        {
            "typology_id": NO_TYPOLOGY_MATCH_ID,
            "typology_label": NO_TYPOLOGY_MATCH_LABEL,
            "rationale": source_item["rationale"],
            "supporting_claim_ids": list(source_item["supporting_claim_ids"]),
        }
    ]

    res = verify_investigation_report(nulled, assessment, pat_report, rules)
    assert not res.passed
    assert any(d.code == "FALSE_NO_TYPOLOGY_MATCH" for d in res.diagnostics)


def test_negative_tampered_no_typology_label() -> None:
    """A NO_TYPOLOGY_MATCH item must carry the fixed null-typology label, not arbitrary prose."""
    assessment = _sample_paysim_assessment(risk_score=18.0, tx_type=PaySimTxType.PAYMENT)
    report, pat_report, rules = _clean_report_and_context(assessment)
    assert report["typology_mapping"][0]["typology_id"] == NO_TYPOLOGY_MATCH_ID
    assert verify_investigation_report(report, assessment, pat_report, rules).passed

    tampered = copy.deepcopy(report)
    tampered["typology_mapping"][0]["typology_label"] = "No typology applies to this case."

    res = verify_investigation_report(tampered, assessment, pat_report, rules)
    assert not res.passed
    assert any(
        d.code == "PROPOSITION_MISMATCH" and "configured null-typology label" in d.message for d in res.diagnostics
    )


def test_negative_typology_requires_matches_rule_support() -> None:
    """A generic risk-score claim alone must not support a typology mapping."""
    assessment = _sample_paysim_assessment(risk_score=92.5)
    report, pat_report, rules = _clean_report_and_context(assessment)
    assert report["typology_mapping"][0]["typology_id"] != NO_TYPOLOGY_MATCH_ID

    risk_claim_id = next(
        c["claim_id"] for c in _all_report_claims(report) if c["proposition"]["predicate"] == "HAS_RISK_SCORE"
    )
    assert risk_claim_id

    tampered = copy.deepcopy(report)
    tampered["typology_mapping"][0]["supporting_claim_ids"] = [risk_claim_id]

    res = verify_investigation_report(tampered, assessment, pat_report, rules)
    assert not res.passed
    assert any(d.code == "MISSING_TYPOLOGY_RULE_SUPPORT" for d in res.diagnostics)


def test_negative_contradictory_claims() -> None:
    assessment = _sample_paysim_assessment(risk_score=92.5)
    report, pat_report, rules = _clean_report_and_context(assessment)

    # Inject disjoint numeric interval on HAS_RISK_SCORE (`> 80` vs `< 40`) plus conflicting tier equality
    p_gt = StructuredProposition(
        subject_id=assessment.record_id,
        predicate="HAS_RISK_SCORE",
        operator=">",
        value=80.0,
        unit="score_0_100",
    )
    p_lt = StructuredProposition(
        subject_id=assessment.record_id,
        predicate="HAS_RISK_SCORE",
        operator="<",
        value=40.0,
        unit="score_0_100",
    )
    bad_report = copy.deepcopy(report)
    bad_report["summary_claims"].append(
        {
            "claim_id": "contra_gt",
            "section": "executive_summary",
            "proposition": p_gt.model_dump(mode="python"),
            "evidence_refs": [{"record_id": assessment.record_id, "source_path": "risk_score", "expected_value": 92.5}],
            "rendered_statement": render_canonical_statement(p_gt),
        }
    )
    bad_report["summary_claims"].append(
        {
            "claim_id": "contra_lt",
            "section": "executive_summary",
            "proposition": p_lt.model_dump(mode="python"),
            "evidence_refs": [{"record_id": assessment.record_id, "source_path": "risk_score", "expected_value": 92.5}],
            "rendered_statement": render_canonical_statement(p_lt),
        }
    )
    p_low_tier = StructuredProposition(
        subject_id=assessment.record_id,
        predicate="HAS_RISK_TIER",
        operator="==",
        value="LOW",
    )
    bad_report["summary_claims"].append(
        {
            "claim_id": "contra_tier",
            "section": "executive_summary",
            "proposition": p_low_tier.model_dump(mode="python"),
            "evidence_refs": [{"record_id": assessment.record_id, "source_path": "risk_tier", "expected_value": "CRITICAL"}],
            "rendered_statement": render_canonical_statement(p_low_tier),
        }
    )
    res = verify_investigation_report(bad_report, assessment, pat_report, rules)
    assert not res.passed
    assert any(d.code == "CONTRADICTORY_CLAIMS" for d in res.diagnostics)


@pytest.mark.parametrize(
    "hallucinated_sentence",
    [
        "Account failed prior KYC checks.",
        "Customer controls offshore shell companies.",
        "Elevated risk aligns with manual escalation priority.",
    ],
)
def test_negative_unsupported_qualitative_narrative_zero_numbers_zero_ids(hallucinated_sentence: str) -> None:
    assessment = _sample_paysim_assessment(risk_score=92.5)
    report, pat_report, rules = _clean_report_and_context(assessment)

    # 1. Inject unsupported qualitative text into executive_summary directly
    bad_summary = copy.deepcopy(report)
    bad_summary["executive_summary"] = f"{bad_summary['executive_summary']} {hallucinated_sentence}"
    res1 = verify_investigation_report(bad_summary, assessment, pat_report, rules)
    assert not res1.passed
    assert any(
        d.code in {"UNGROUNDED_NARRATIVE_ASSERTION", "UNSUPPORTED_QUALITATIVE_ASSERTION"} for d in res1.diagnostics
    )

    # 2. Inject matching fake SentenceClaimBinding pointing to existing claim_id (closed-world template check!)
    bad_bound = copy.deepcopy(report)
    next_idx = len([b for b in bad_bound["sentence_bindings"] if b["section"] == "executive_summary"])
    bad_bound["executive_summary"] = f"{bad_bound['executive_summary']} {hallucinated_sentence}"
    bad_bound["sentence_bindings"].append(
        {
            "section": "executive_summary",
            "sentence_index": next_idx,
            "text": hallucinated_sentence,
            "supporting_claim_ids": [bad_bound["summary_claims"][0]["claim_id"]],
        }
    )
    res2 = verify_investigation_report(bad_bound, assessment, pat_report, rules)
    assert not res2.passed
    assert any(
        d.code in {"UNGROUNDED_NARRATIVE_ASSERTION", "UNSUPPORTED_QUALITATIVE_ASSERTION"} for d in res2.diagnostics
    )

    # 3. Inject unsupported qualitative text into typology rationale and recommended instruction
    bad_typ_text = copy.deepcopy(report)
    bad_typ_text["typology_mapping"][0]["rationale"] = f"{bad_typ_text['typology_mapping'][0]['rationale']} {hallucinated_sentence}"
    res_t = verify_investigation_report(bad_typ_text, assessment, pat_report, rules)
    assert not res_t.passed
    assert any(
        d.code in {"UNGROUNDED_NARRATIVE_ASSERTION", "UNSUPPORTED_QUALITATIVE_ASSERTION"} for d in res_t.diagnostics
    )

    bad_step_text = copy.deepcopy(report)
    bad_step_text["recommended_next_steps"][0]["instruction"] = f"{bad_step_text['recommended_next_steps'][0]['instruction']} {hallucinated_sentence}"
    res_s = verify_investigation_report(bad_step_text, assessment, pat_report, rules)
    assert not res_s.passed
    assert any(
        d.code in {"UNGROUNDED_NARRATIVE_ASSERTION", "UNSUPPORTED_QUALITATIVE_ASSERTION"} for d in res_s.diagnostics
    )

    # 4. Missing disclaimer fails gate cleanly
    bad_disc = copy.deepcopy(report)
    bad_disc["limitations_and_uncertainty"] = "Standard automated risk report limitations apply."
    res3 = verify_investigation_report(bad_disc, assessment, pat_report, rules)
    assert not res3.passed
    assert any(d.code == "MISSING_DISCLAIMER" for d in res3.diagnostics)


def test_static_ast_guard_forbids_evaluation_labels_in_agents_layer() -> None:
    backend_src = Path(__file__).resolve().parents[2] / "backend" / "src"
    agent_files = list((backend_src / "agents").rglob("*.py"))
    assert len(agent_files) >= 10

    for py_file in agent_files:
        source = py_file.read_text(encoding="utf-8")
        assert "EvaluationLabelRepository" not in source, f"Forbidden import in {py_file}"
        # Only verifier.py's anti-leakage blocklist regex is permitted to name the table pattern
        if py_file.name != "verifier.py":
            assert "evaluation_labels" not in source, f"Forbidden table reference in {py_file}"
        tree = ast.parse(source, filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module and "repositories" in node.module:
                imported = {alias.name for alias in node.names}
                assert "EvaluationLabelRepository" not in imported
                assert imported <= {"InvestigationRepository", "ScoreRepository", "DatasetRegistryRepository", "AuditLogRepository"}

    repo_src = (backend_src / "storage" / "repositories.py").read_text(encoding="utf-8")
    inv_repo_src = repo_src.split("class InvestigationRepository:", 1)[1]
    assert "EvaluationLabelRepository" not in inv_repo_src
    assert "evaluation_labels" not in inv_repo_src


def test_negative_pattern_predicate_grounding() -> None:
    assessment = _sample_paysim_assessment(risk_score=92.5)
    settings = Settings(_env_file=None, project_root=Path(__file__).resolve().parents[2])
    rules = settings.load_yaml_config("typologies.yaml")
    pat_report = detect_graph_patterns(assessment.subgraph, settings=settings, typologies_cfg=rules)
    assert len(pat_report.patterns_detected) >= 1
    real_pat = pat_report.patterns_detected[0]

    # 1. Fabricated pattern type
    bad_pat_prop = StructuredProposition(
        subject_id=assessment.record_id,
        predicate="DETECTED_GRAPH_PATTERN",
        operator="==",
        value="MONEY_MULE_RING",
        attribute_key="MONEY_MULE_RING",
    )
    bad_pat_claim = GroundedClaim(
        claim_id="bad_pat_name",
        section="triage",
        proposition=bad_pat_prop,
        evidence_refs=[
            EvidenceReference(
                record_id=assessment.record_id,
                source_path="pattern_report.patterns_detected[0].pattern_type",
                expected_value="MONEY_MULE_RING",
            )
        ],
        rendered_statement=render_canonical_statement(bad_pat_prop),
    )
    r_name = verify_claims([bad_pat_claim], assessment, pat_report, rules)
    assert not r_name.passed
    assert any(d.code in {"PROPOSITION_MISMATCH", "EXPECTED_VALUE_MISMATCH"} for d in r_name.diagnostics)

    # 2. Fabricated rule strength on PATTERN_HAS_RULE_STRENGTH
    bad_str_prop = StructuredProposition(
        subject_id=assessment.record_id,
        predicate="PATTERN_HAS_RULE_STRENGTH",
        operator="==",
        value=0.9999,
        unit="strength_0_1",
        attribute_key=real_pat.pattern_type.value,
    )
    bad_str_claim = GroundedClaim(
        claim_id="bad_pat_strength",
        section="triage",
        proposition=bad_str_prop,
        evidence_refs=[
            EvidenceReference(
                record_id=assessment.record_id,
                source_path="pattern_report.patterns_detected[0].rule_strength",
                expected_value=0.9999,
            )
        ],
        rendered_statement=render_canonical_statement(bad_str_prop),
    )
    r_str = verify_claims([bad_str_claim], assessment, pat_report, rules)
    assert not r_str.passed
    assert any(d.code == "EXPECTED_VALUE_MISMATCH" for d in r_str.diagnostics)

    # 3. Cross-entity pattern binding
    cross_pat_prop = StructuredProposition(
        subject_id="WRONG_ACCOUNT_99",
        predicate="DETECTED_GRAPH_PATTERN",
        operator="==",
        value=real_pat.pattern_type.value,
        attribute_key=real_pat.pattern_type.value,
    )
    cross_pat_claim = GroundedClaim(
        claim_id="bad_pat_entity",
        section="triage",
        proposition=cross_pat_prop,
        evidence_refs=[
            EvidenceReference(
                record_id="WRONG_ACCOUNT_99",
                source_path="pattern_report.patterns_detected[0].pattern_type",
                expected_value=real_pat.pattern_type.value,
            )
        ],
        rendered_statement=render_canonical_statement(cross_pat_prop),
    )
    r_ent = verify_claims([cross_pat_claim], assessment, pat_report, rules)
    assert not r_ent.passed
    assert any(d.code == "ENTITY_PATH_MISMATCH" for d in r_ent.diagnostics)


def test_mocked_ollama_and_openai_http_end_to_end_and_hallucination_block(tmp_path: Path) -> None:
    settings = Settings(_env_file=None, project_root=Path(__file__).resolve().parents[2])
    assessment = _sample_elliptic_assessment(risk_score=80.0)

    def _extract_candidate(user_prompt: str) -> dict[str, Any]:
        ctx = json.loads(user_prompt.split("VERIFIED_CONTEXT_JSON:\n", 1)[1])
        return ctx["grounded_candidate"]

    # Mocked Ollama returning grounded candidate JSON cleanly
    def _ollama_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/tags":
            return httpx.Response(200, json={"models": [{"name": "test-ollama"}]})
        req = json.loads(request.content.decode("utf-8"))
        candidate = _extract_candidate(req["messages"][1]["content"])
        return httpx.Response(200, json={"message": {"content": json.dumps(candidate)}})

    ollama = OllamaLLMProvider(
        base_url="http://localhost:11434",
        model="test-ollama",
        transport=httpx.MockTransport(_ollama_handler),
    )
    ollama_res = run_investigation(assessment, provider=ollama, settings=settings, db_path=tmp_path / "ol.db")
    assert ollama_res["grounding_verified"] is True
    assert ollama_res["execution_mode"] == ExecutionMode.LLM.value

    # Mocked OpenAI attempting qualitative hallucination on supervisor pass -> caught by verifier + bounded retry
    supervisor_calls = 0

    def _openai_hallucinating_handler(request: httpx.Request) -> httpx.Response:
        nonlocal supervisor_calls
        req = json.loads(request.content.decode("utf-8"))
        candidate = _extract_candidate(req["messages"][1]["content"])
        if "sentence_bindings" in candidate:
            supervisor_calls += 1
            candidate["executive_summary"] = f"{candidate['executive_summary']} Customer controls offshore shell companies."
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": json.dumps(candidate)}}]},
        )

    openai_p = OpenAILLMProvider(
        base_url="https://api.openai.com/v1",
        api_key="sk-mock-audit",
        model="test-openai",
        transport=httpx.MockTransport(_openai_hallucinating_handler),
    )
    openai_res = run_investigation(assessment, provider=openai_p, settings=settings, db_path=tmp_path / "oa.db")
    assert openai_res["grounding_verified"] is True
    assert openai_res["status"] == "COMPLETED_WITH_WARNINGS"
    assert "shell companies" not in json.dumps(openai_res["final_report"])
    assert openai_res["retry_count"] == 1
    assert supervisor_calls == 2
    assert any("UNGROUNDED_NARRATIVE_ASSERTION" in w or "UNSUPPORTED_QUALITATIVE_ASSERTION" in w for w in openai_res["grounding_warnings"])
    assert openai_res["persisted"]["execution_mode"] == ExecutionMode.MIXED.value
