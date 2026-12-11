"""Phase 01 unit tests for ontology isolation, record/edge identity, and SQLite schema."""

from __future__ import annotations

import hashlib
import json
import math
import sqlite3
from pathlib import Path

import pytest
from pydantic import TypeAdapter, ValidationError

from core.exceptions import OntologyIsolationError
from domain.adapters import AdapterRegistry, BaseDatasetAdapter
from domain.contracts import (
    CanonicalRiskAssessment,
    EllipticFlowEdge,
    EllipticTxGraphPayload,
    EllipticTxNode,
    GraphSubgraphPayload,
    PaySimAccountGraphPayload,
    PaySimAccountNode,
    PaySimTransferEdge,
    ShapFeatureAttribution,
    compute_paysim_record_id,
    format_elliptic_edge_id,
)
from domain.enums import (
    AccountPrefix,
    AttributionDirection,
    DatasetId,
    FeatureGroup,
    GraphOntology,
    PaySimTxType,
    RiskTier,
)
from storage.sqlite_db import connect_sqlite, initialize_database

SAMPLE_FILE_SHA256 = hashlib.sha256(b"paysim-v1-raw-file").hexdigest()
OTHER_FILE_SHA256 = hashlib.sha256(b"paysim-v2-raw-file").hexdigest()


def _sample_paysim_row() -> dict[str, object]:
    return {
        "step": 10,
        "type": "TRANSFER",
        "amount": 1500.25,
        "nameOrig": "C1001",
        "oldbalanceOrg": 2000.00,
        "newbalanceOrig": 499.75,
        "nameDest": "C2002",
        "oldbalanceDest": 100.00,
        "newbalanceDest": 1600.25,
        "isFraud": 0,
        "isFlaggedFraud": 0,
    }


def _sample_paysim_subgraph(record_id: str) -> PaySimAccountGraphPayload:
    return PaySimAccountGraphPayload(
        focal_record_id=record_id,
        hop_depth=1,
        nodes=[
            PaySimAccountNode(
                account_id="C1001",
                account_prefix=AccountPrefix.CUSTOMER,
                in_degree_window=0,
                out_degree_window=1,
                total_sent_window=1500.25,
                total_received_window=0.0,
            ),
            PaySimAccountNode(
                account_id="C2002",
                account_prefix=AccountPrefix.CUSTOMER,
                in_degree_window=1,
                out_degree_window=0,
                total_sent_window=0.0,
                total_received_window=1500.25,
            ),
        ],
        edges=[
            PaySimTransferEdge(
                record_id=record_id,
                source_row_index=0,
                file_sha256=SAMPLE_FILE_SHA256,
                source_account="C1001",
                target_account="C2002",
                step=10,
                tx_type=PaySimTxType.TRANSFER,
                amount=1500.25,
                is_focal_record=True,
            )
        ],
    )


def _sample_elliptic_subgraph(tx_id: str = "230425980") -> EllipticTxGraphPayload:
    return EllipticTxGraphPayload(
        focal_record_id=tx_id,
        hop_depth=1,
        nodes=[
            EllipticTxNode(
                tx_id=tx_id,
                time_step=12,
                in_degree=1,
                out_degree=2,
                local_pagerank=0.0042,
                is_focal_record=True,
            ),
            EllipticTxNode(
                tx_id="230425981",
                time_step=12,
                in_degree=1,
                out_degree=0,
                local_pagerank=0.0019,
                is_focal_record=False,
            ),
        ],
        edges=[
            EllipticFlowEdge(
                edge_id=format_elliptic_edge_id(tx_id, "230425981"),
                source_tx_id=tx_id,
                target_tx_id="230425981",
                source_time_step=12,
                target_time_step=12,
                is_cross_step=False,
            )
        ],
    )


def test_paysim_record_id_cryptographic_properties() -> None:
    row = _sample_paysim_row()
    rid_0 = compute_paysim_record_id(SAMPLE_FILE_SHA256, source_row_index=0, raw_row=row)
    rid_0_repeat = compute_paysim_record_id(SAMPLE_FILE_SHA256, source_row_index=0, raw_row=row)
    assert rid_0 == rid_0_repeat
    assert rid_0.startswith(f"ps_{SAMPLE_FILE_SHA256}_0000000_")
    assert len(rid_0.rsplit("_", 1)[1]) == 16

    # Changing source CSV file SHA-256 produces a distinct prefix
    rid_other_file = compute_paysim_record_id(OTHER_FILE_SHA256, source_row_index=0, raw_row=row)
    assert rid_other_file != rid_0

    # Changing row index changes record_id
    rid_row_1 = compute_paysim_record_id(SAMPLE_FILE_SHA256, source_row_index=1, raw_row=row)
    assert rid_row_1 != rid_0

    # Changing any single raw column changes the 16-hex row digest
    for key, mutated_val in (
        ("step", 11),
        ("type", "CASH_OUT"),
        ("amount", 1500.26),
        ("nameOrig", "C9999"),
        ("oldbalanceOrg", 2000.01),
        ("newbalanceOrig", 499.74),
        ("nameDest", "C8888"),
        ("oldbalanceDest", 100.01),
        ("newbalanceDest", 1600.26),
        ("isFraud", 1),
        ("isFlaggedFraud", 1),
    ):
        mutated = dict(row)
        mutated[key] = mutated_val
        assert compute_paysim_record_id(SAMPLE_FILE_SHA256, 0, mutated) != rid_0


def test_paysim_edge_validates_file_sha256_and_row_index_binding() -> None:
    rid = compute_paysim_record_id(SAMPLE_FILE_SHA256, 0, _sample_paysim_row())
    with pytest.raises(ValidationError):
        PaySimTransferEdge(
            record_id=rid,
            source_row_index=1,  # mismatch with 0000000 inside rid
            file_sha256=SAMPLE_FILE_SHA256,
            source_account="C1001",
            target_account="C2002",
            step=10,
            tx_type=PaySimTxType.TRANSFER,
            amount=1500.25,
        )


def test_elliptic_edge_identity_and_label_masking() -> None:
    with pytest.raises(ValidationError):
        EllipticTxNode(
            tx_id="123",
            time_step=5,
            label_at_evaluation="illicit",  # type: ignore[arg-type]
            in_degree=1,
            out_degree=1,
            local_pagerank=0.01,
        )

    with pytest.raises(ValidationError):
        EllipticTxNode(
            tx_id="123",
            time_step=5,
            label_at_evaluation="unknown",  # type: ignore[arg-type]
            in_degree=1,
            out_degree=1,
            local_pagerank=0.01,
        )

    with pytest.raises(ValidationError):
        EllipticFlowEdge(
            edge_id="999->888",
            source_tx_id="111",
            target_tx_id="222",
            source_time_step=5,
            target_time_step=5,
            is_cross_step=False,
        )

    with pytest.raises(ValidationError):
        EllipticFlowEdge(
            edge_id="111->222",
            source_tx_id="111",
            target_tx_id="222",
            source_time_step=5,
            target_time_step=8,
            is_cross_step=False,
        )


def test_ontology_isolation_and_ground_truth_forbiddance() -> None:
    ps_rid = compute_paysim_record_id(SAMPLE_FILE_SHA256, 0, _sample_paysim_row())
    ps_graph = _sample_paysim_subgraph(ps_rid)
    el_graph = _sample_elliptic_subgraph("230425980")

    common_kwargs = {
        "temporal_index": 10,
        "model_run_id": "run_001",
        "raw_probability": 0.4,
        "calibrated_probability": 0.35,
        "risk_score": 35.0,
        "risk_tier": RiskTier.MEDIUM,
        "label_semantics_disclaimer": "Proxy behavioral label only; not confirmed AML.",
        "shap_base_value": -2.1,
        "top_attributions": [
            ShapFeatureAttribution(
                feature_name="amount",
                display_label="Transaction amount",
                feature_group=FeatureGroup.TABULAR_DOMAIN,
                raw_value=1500.25,
                shap_value=0.45,
                direction=AttributionDirection.INCREASES_RISK,
            )
        ],
        "graph_contribution_ratio": 0.2,
    }

    # Valid PaySim assessment succeeds
    valid_ps = CanonicalRiskAssessment(
        dataset_id=DatasetId.PAYSIM,
        record_id=ps_rid,
        entity_focus_label="Transfer C1001 -> C2002 @ step 10",
        graph_ontology=GraphOntology.ACCOUNT_TRANSFER_NETWORK,
        subgraph=ps_graph,
        **common_kwargs,
    )
    assert valid_ps.graph_ontology == GraphOntology.ACCOUNT_TRANSFER_NETWORK

    # Cross-ontology PaySim + Elliptic graph must fail
    with pytest.raises(OntologyIsolationError):
        CanonicalRiskAssessment(
            dataset_id=DatasetId.PAYSIM,
            record_id="230425980",
            entity_focus_label="Invalid mix",
            graph_ontology=GraphOntology.ACCOUNT_TRANSFER_NETWORK,
            subgraph=el_graph,
            **common_kwargs,
        )

    # Cross-ontology Elliptic + PaySim graph must fail
    with pytest.raises(OntologyIsolationError):
        CanonicalRiskAssessment(
            dataset_id=DatasetId.ELLIPTIC,
            record_id=ps_rid,
            entity_focus_label="Invalid mix",
            graph_ontology=GraphOntology.TRANSACTION_DEPENDENCY_GRAPH,
            subgraph=ps_graph,
            **common_kwargs,
        )

    # Ground-truth extra fields must be rejected by strict schema
    with pytest.raises(ValidationError):
        CanonicalRiskAssessment(
            dataset_id=DatasetId.ELLIPTIC,
            record_id="230425980",
            entity_focus_label="Bitcoin Tx 230425980",
            graph_ontology=GraphOntology.TRANSACTION_DEPENDENCY_GRAPH,
            subgraph=el_graph,
            proxy_ground_truth="illicit",  # type: ignore[call-arg]
            **common_kwargs,
        )


def test_adapter_registry_rejects_mismatched_ontology() -> None:
    class BadAdapter(BaseDatasetAdapter):
        dataset_id = DatasetId.PAYSIM
        graph_ontology = GraphOntology.TRANSACTION_DEPENDENCY_GRAPH

        def validate_raw_files(self) -> dict[str, int | bool | str]:
            return {}

        def build_temporal_splits(self) -> dict[str, str]:
            return {}

        def extract_subgraph(self, record_id: str, hops: int = 2, max_nodes: int = 120):
            raise NotImplementedError

        def score_and_explain(self, record_id: str, feature_track: str = "full_graph"):
            raise NotImplementedError

    registry = AdapterRegistry()
    with pytest.raises(OntologyIsolationError):
        registry.register(BadAdapter())


def test_paysim_record_id_rejects_nan_bool_and_non_integer_values() -> None:
    base = _sample_paysim_row()

    for bad_row in (
        {**base, "amount": math.nan},
        {**base, "amount": math.inf},
        {**base, "step": True},
        {**base, "isFraud": False},
        {**base, "step": 10.5},
        {**base, "nameOrig": "   "},
    ):
        with pytest.raises(ValueError):
            compute_paysim_record_id(SAMPLE_FILE_SHA256, 0, bad_row)


def test_json_cross_deserialization_and_unmasked_label_rejection() -> None:
    ps_rid = compute_paysim_record_id(SAMPLE_FILE_SHA256, 0, _sample_paysim_row())
    ps_graph = _sample_paysim_subgraph(ps_rid)
    el_graph = _sample_elliptic_subgraph("230425980")

    ps_json = ps_graph.model_dump_json()
    el_json = el_graph.model_dump_json()

    # Cross-model JSON deserialization must fail
    with pytest.raises(ValidationError):
        PaySimAccountGraphPayload.model_validate_json(el_json)
    with pytest.raises(ValidationError):
        EllipticTxGraphPayload.model_validate_json(ps_json)

    # Discriminated union preserves ontology boundaries over JSON
    union_adapter = TypeAdapter(GraphSubgraphPayload)
    assert isinstance(union_adapter.validate_json(ps_json), PaySimAccountGraphPayload)
    assert isinstance(union_adapter.validate_json(el_json), EllipticTxGraphPayload)

    # CanonicalRiskAssessment rejects JSON mixing PaySim dataset with Elliptic subgraph
    mixed_assessment = {
        "dataset_id": "paysim",
        "record_id": ps_rid,
        "entity_focus_label": "Invalid JSON mix",
        "temporal_index": 10,
        "model_run_id": "run_001",
        "raw_probability": 0.4,
        "calibrated_probability": 0.35,
        "risk_score": 35.0,
        "risk_tier": "medium",
        "label_semantics_disclaimer": "Proxy behavioral label only; not confirmed AML.",
        "shap_base_value": -2.1,
        "top_attributions": [
            {
                "feature_name": "amount",
                "display_label": "Transaction amount",
                "feature_group": "tabular_domain",
                "raw_value": 1500.25,
                "shap_value": 0.45,
                "direction": "increases_risk",
            }
        ],
        "graph_contribution_ratio": 0.2,
        "graph_ontology": "account_transfer_network",
        "subgraph": el_graph.model_dump(mode="json"),
    }
    with pytest.raises((OntologyIsolationError, ValidationError)):
        CanonicalRiskAssessment.model_validate_json(json.dumps(mixed_assessment))

    # Elliptic JSON node carrying an unmasked evaluation label must fail validation
    unmasked_el = el_graph.model_dump(mode="json")
    unmasked_el["nodes"][0]["label_at_evaluation"] = "illicit"
    with pytest.raises(ValidationError):
        EllipticTxGraphPayload.model_validate_json(json.dumps(unmasked_el))


def test_sqlite_schema_isolates_evaluation_labels(tmp_path: Path) -> None:
    db_path = tmp_path / "aml_ops.db"
    initialize_database(db_path)

    conn = connect_sqlite(db_path)
    try:
        journal_mode = conn.execute("PRAGMA journal_mode;").fetchone()[0]
        assert str(journal_mode).lower() == "wal"

        foreign_keys = conn.execute("PRAGMA foreign_keys;").fetchone()[0]
        assert foreign_keys == 1

        tables = {
            row["name"]
            for row in conn.execute("SELECT name FROM sqlite_master WHERE type='table';").fetchall()
        }
        assert {
            "datasets_registry",
            "scored_records",
            "evaluation_labels",
            "investigations",
            "agent_execution_traces",
            "audit_logs",
        }.issubset(tables)

        scored_cols = {
            row["name"] for row in conn.execute("PRAGMA table_info(scored_records);").fetchall()
        }
        assert "proxy_ground_truth" not in scored_cols
        assert "isFraud" not in scored_cols

        registry_cols = {
            row["name"] for row in conn.execute("PRAGMA table_info(datasets_registry);").fetchall()
        }
        assert {"file_sha256", "file_checksums_json"}.issubset(registry_cols)

        eval_cols = {
            row["name"] for row in conn.execute("PRAGMA table_info(evaluation_labels);").fetchall()
        }
        assert {"dataset_id", "record_id", "split", "proxy_ground_truth", "label_source"}.issubset(
            eval_cols
        )

        # Foreign-key enforcement rejects orphan trace rows
        with pytest.raises(sqlite3.IntegrityError):
            conn.execute(
                """
                INSERT INTO agent_execution_traces (
                    trace_id, investigation_id, step_order, agent_name,
                    iteration, input_digest_json, output_payload_json, latency_ms, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?);
                """,
                ("tr_orphan", "missing_inv", 1, "triage", 1, "{}", "{}", 1.0, "2026-01-01T00:00:00Z"),
            )

        # ON DELETE CASCADE removes child traces when parent investigation is deleted
        conn.execute(
            """
            INSERT INTO investigations (
                investigation_id, dataset_id, record_id, model_run_id, execution_mode,
                status, grounding_verified, grounding_warnings_json, recommended_action,
                final_report_json, created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
            """,
            (
                "inv_1",
                "paysim",
                "ps_rec_1",
                "run_001",
                "deterministic",
                "completed",
                1,
                "[]",
                "monitor",
                "{}",
                "2026-01-01T00:00:00Z",
                "2026-01-01T00:00:00Z",
            ),
        )
        conn.execute(
            """
            INSERT INTO agent_execution_traces (
                trace_id, investigation_id, step_order, agent_name,
                iteration, input_digest_json, output_payload_json, latency_ms, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?);
            """,
            ("tr_1", "inv_1", 1, "triage", 1, "{}", "{}", 2.5, "2026-01-01T00:00:00Z"),
        )
        conn.commit()
        assert conn.execute("SELECT COUNT(*) FROM agent_execution_traces;").fetchone()[0] == 1

        conn.execute("DELETE FROM investigations WHERE investigation_id = 'inv_1';")
        conn.commit()
        assert conn.execute("SELECT COUNT(*) FROM agent_execution_traces;").fetchone()[0] == 0
    finally:
        conn.close()
