"""Phase 06 unit tests for Structured SAR Export (JSON, XSS-escaped HTML, and pure-Python PDF)."""

from __future__ import annotations

import json
from pathlib import Path

import pymupdf
import pytest

from agents.graph import run_investigation
from core.config import Settings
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
    FeatureGroup,
    GraphOntology,
    PaySimTxType,
    RiskTier,
)
from graph.pattern_detector import detect_graph_patterns
from reporting.sar_exporter import (
    MANDATORY_LEGAL_NON_PROOF_CAVEAT,
    build_structured_sar_report,
    export_sar_to_file,
    render_sar_html,
    render_sar_json,
    render_sar_pdf,
)


def _paysim_case() -> CanonicalRiskAssessment:
    file_sha = "b" * 64
    rid = f"ps_{file_sha}_0000003_abcdef1234567890"
    e1 = f"ps_{file_sha}_0000001_0000000000000001"
    e2 = f"ps_{file_sha}_0000002_0000000000000002"
    return CanonicalRiskAssessment(
        dataset_id=DatasetId.PAYSIM,
        record_id=rid,
        entity_focus_label="TRANSFER C100 -> C200 @ step 615",
        graph_ontology=GraphOntology.ACCOUNT_TRANSFER_NETWORK,
        temporal_index=615,
        model_run_id="ps_xgb_unit",
        raw_probability=0.93,
        calibrated_probability=0.94,
        risk_score=94.0,
        risk_tier=RiskTier.CRITICAL,
        label_semantics_disclaimer=(
            "PaySim isFraud marks simulated account-takeover/cash-out fraud scenarios and is NOT "
            "a confirmed Anti-Money Laundering (AML) label. Risk scores represent behavioral proxy indicators only."
        ),
        shap_base_value=-0.45,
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
                shap_value=0.9,
                direction=AttributionDirection.INCREASES_RISK,
            ),
        ],
        graph_contribution_ratio=0.3,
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
                    file_sha256=file_sha,
                    source_account="C099",
                    target_account="C100",
                    step=610,
                    tx_type=PaySimTxType.TRANSFER,
                    amount=185000.0,
                ),
                PaySimTransferEdge(
                    record_id=e2,
                    source_row_index=2,
                    file_sha256=file_sha,
                    source_account="C100",
                    target_account="C200",
                    step=612,
                    tx_type=PaySimTxType.TRANSFER,
                    amount=30000.0,
                ),
                PaySimTransferEdge(
                    record_id=rid,
                    source_row_index=3,
                    file_sha256=file_sha,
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


def _elliptic_case() -> CanonicalRiskAssessment:
    return CanonicalRiskAssessment(
        dataset_id=DatasetId.ELLIPTIC,
        record_id="tx_sar_1001",
        entity_focus_label="Bitcoin Tx tx_sar_1001 @ time_step 45",
        graph_ontology=GraphOntology.TRANSACTION_DEPENDENCY_GRAPH,
        temporal_index=45,
        model_run_id="el_xgb_unit",
        raw_probability=0.81,
        calibrated_probability=0.82,
        risk_score=82.0,
        risk_tier=RiskTier.HIGH,
        label_semantics_disclaimer=(
            "Elliptic illicit labels reflect entities attributed to diverse cybercrimes and are NOT "
            "proof of money laundering. Unknown nodes (~77%) are never converted to licit and remain "
            "active in causal graph topology. Evaluation represents batch end-of-timestep detection."
        ),
        shap_base_value=-0.30,
        top_attributions=[
            ShapFeatureAttribution(
                feature_name="feat_2",
                display_label="Anonymized Local Tx Feature #2 (feat_2)",
                feature_group=FeatureGroup.ANONYMIZED_LOCAL,
                raw_value=1.9,
                shap_value=0.75,
                direction=AttributionDirection.INCREASES_RISK,
            ),
            ShapFeatureAttribution(
                feature_name="tx_pagerank_le_t",
                display_label="Causal Prefix Local PageRank",
                feature_group=FeatureGroup.GRAPH_TOPOLOGY,
                raw_value=0.055,
                shap_value=0.31,
                direction=AttributionDirection.INCREASES_RISK,
            ),
        ],
        graph_contribution_ratio=0.2925,
        subgraph=EllipticTxGraphPayload(
            focal_record_id="tx_sar_1001",
            hop_depth=2,
            nodes=[
                EllipticTxNode(tx_id="tx_prev", time_step=43, in_degree=1, out_degree=1, local_pagerank=0.015),
                EllipticTxNode(
                    tx_id="tx_sar_1001",
                    time_step=45,
                    in_degree=2,
                    out_degree=2,
                    local_pagerank=0.055,
                    is_focal_record=True,
                ),
                EllipticTxNode(tx_id="tx_next", time_step=45, in_degree=1, out_degree=0, local_pagerank=0.022),
            ],
            edges=[
                EllipticFlowEdge(
                    edge_id="tx_prev->tx_sar_1001",
                    source_tx_id="tx_prev",
                    target_tx_id="tx_sar_1001",
                    source_time_step=43,
                    target_time_step=45,
                    is_cross_step=True,
                ),
                EllipticFlowEdge(
                    edge_id="tx_sar_1001->tx_next",
                    source_tx_id="tx_sar_1001",
                    target_tx_id="tx_next",
                    source_time_step=45,
                    target_time_step=45,
                    is_cross_step=False,
                ),
            ],
        ),
    )


def test_sar_exporter_json_html_xss_and_pdf_for_paysim_and_elliptic(tmp_path: Path) -> None:
    settings = Settings(_env_file=None, project_root=Path(__file__).resolve().parents[2])
    rules = settings.load_yaml_config("typologies.yaml")

    for assessment in (_paysim_case(), _elliptic_case()):
        pat_report = detect_graph_patterns(assessment.subgraph, settings=settings, typologies_cfg=rules)
        inv = run_investigation(assessment, pattern_report=pat_report, typology_rules=rules, settings=settings, persist=False)
        inv["analyst_notes"] = "<script>alert('xss')</script> Pending secondary check"

        sar = build_structured_sar_report(investigation=inv, assessment=assessment, pattern_report=pat_report)

        # Separation of raw evidence vs AI narrative + explicit pending review
        assert sar.raw_quantitative_evidence.identifiers.focal_record_id == assessment.record_id
        assert sar.verified_grounded_claims.grounding_verified is True
        assert sar.compiled_agent_narrative.executive_summary
        assert sar.analyst_review.analyst_disposition == "PENDING"
        assert sar.analyst_review.review_complete is False
        assert sar.disclaimers_and_limitations.legal_non_proof_caveat == MANDATORY_LEGAL_NON_PROOF_CAVEAT

        # 1. JSON export round-trip
        json_path = export_sar_to_file(sar, tmp_path / assessment.dataset_id.value, "json")
        parsed = json.loads(json_path.read_text(encoding="utf-8"))
        assert parsed["header"]["dataset_id"] == assessment.dataset_id.value
        assert parsed["header"]["graph_ontology"] == assessment.graph_ontology.value
        assert parsed["raw_quantitative_evidence"]["identifiers"]["focal_record_id"] == assessment.record_id

        # 2. HTML export (XSS escaped & self-contained)
        html_str = render_sar_html(sar)
        assert "<script>alert('xss')</script>" not in html_str
        assert "&lt;script&gt;alert(&#39;xss&#39;)&lt;/script&gt;" in html_str
        assert assessment.record_id in html_str
        assert MANDATORY_LEGAL_NON_PROOF_CAVEAT in html_str
        if assessment.dataset_id == DatasetId.ELLIPTIC:
            assert "Anonymized Local Tx Feature #2 (feat_2)" in html_str
            assert sar.raw_quantitative_evidence.shap_explanation.anonymized_caveat is not None

        # 3. PDF export (pure Python fpdf2 + readable text via PyMuPDF)
        pdf_path = export_sar_to_file(sar, tmp_path / assessment.dataset_id.value, "pdf")
        pdf_bytes = pdf_path.read_bytes()
        assert pdf_bytes.startswith(b"%PDF-")
        assert len(pdf_bytes) > 1500

        with pymupdf.open(stream=pdf_bytes, filetype="pdf") as doc:
            assert doc.page_count >= 1
            extracted_text = "\n".join(page.get_text() for page in doc)
        compact_text = extracted_text.replace("\n", "")
        assert assessment.graph_ontology.value in compact_text
        assert "INCOMPLETE" in extracted_text or "PENDING" in extracted_text
        assert "do NOT constitute proof of money laundering" in " ".join(extracted_text.split())

    # Unsupported format raises cleanly
    with pytest.raises(ValueError, match="Unsupported SAR export format"):
        export_sar_to_file(
            build_structured_sar_report(
                investigation=run_investigation(_elliptic_case(), settings=settings, persist=False),
                assessment=_elliptic_case(),
                pattern_report=detect_graph_patterns(_elliptic_case().subgraph, settings=settings),
            ),
            tmp_path,
            "xml",  # type: ignore[arg-type]
        )

    # Confirm default empty/null analyst notes mark INCOMPLETE cleanly
    inv_default = run_investigation(_elliptic_case(), settings=settings, persist=False)
    sar_default = build_structured_sar_report(
        investigation=inv_default,
        assessment=_elliptic_case(),
        pattern_report=detect_graph_patterns(_elliptic_case().subgraph, settings=settings),
    )
    assert "INCOMPLETE" in sar_default.analyst_review.analyst_notes
    assert len(sar_default.analyst_review.incomplete_fields) == 2
    assert render_sar_json(sar_default)
    assert render_sar_pdf(sar_default).startswith(b"%PDF-")


def test_sar_html_xss_script_and_pdf_unicode_long_token_wrapping() -> None:
    settings = Settings(_env_file=None, project_root=Path(__file__).resolve().parents[2])
    rules = settings.load_yaml_config("typologies.yaml")

    base_case = _paysim_case()
    wide_token = "W" * 95
    assert len(base_case.record_id) >= 90
    extreme_case = base_case.model_copy(
        update={
            "entity_focus_label": f"TRANSFER {wide_token} -> C_EDGE @ step 615",
        }
    )
    pat_report = detect_graph_patterns(extreme_case.subgraph, settings=settings, typologies_cfg=rules)
    inv = run_investigation(extreme_case, pattern_report=pat_report, typology_rules=rules, settings=settings, persist=False)
    inv["analyst_notes"] = (
        "<script>alert(1)</script> Escalation path A \u2192 B \u2264 10000 \u2265 500 \u2014 verified\u2026\n"
        f"ID={wide_token} note=Pr\u00fcfung \u6d4b\u8bd5 \u20ac"
    )

    sar = build_structured_sar_report(investigation=inv, assessment=extreme_case, pattern_report=pat_report)

    html_str = render_sar_html(sar)
    assert "<script>alert(1)</script>" not in html_str
    assert "&lt;script&gt;alert(1)&lt;/script&gt;" in html_str
    assert wide_token in html_str

    pdf_bytes = render_sar_pdf(sar)
    assert pdf_bytes.startswith(b"%PDF-")
    with pymupdf.open(stream=pdf_bytes, filetype="pdf") as doc:
        assert doc.page_count >= 1
        extracted = "\n".join(page.get_text() for page in doc)
    assert "A -> B <= 10000 >= 500 -- verified..." in extracted
    assert "note=Pr\u00fcfung" in extracted
    assert "WWWWWWWWWW" in extracted
    assert extreme_case.record_id[:40] in extracted

