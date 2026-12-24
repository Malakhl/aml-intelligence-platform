"""Phase 02 unit tests for isolated Neo4j schemas, batched UNWIND loaders, and profiles."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd
import pytest

from core.config import Settings
from core.exceptions import ConfigurationError, DataLeakageError
from datasets.elliptic_adapter import EllipticAdapter
from datasets.paysim_adapter import PaySimAdapter
from domain.enums import DatasetId
from generate_fixtures import generate_elliptic_fixture, generate_paysim_fixture
from neo4j.exceptions import ServiceUnavailable

from graph.neo4j_client import Neo4jClient, Neo4jConnectionError
from graph.neo4j_schema import (
    ensure_isolated_neo4j_schema,
    load_elliptic_graph,
    load_paysim_graph,
    query_ontology_counts,
)


class _RecordingNeo4jClient:
    """Offline mock recording DDL and batched Cypher UNWIND write payloads."""

    def __init__(self) -> None:
        self.ddl_statements: list[str] = []
        self.writes: list[tuple[str, dict[str, Any]]] = []
        self.paysim_accounts: dict[str, dict[str, Any]] = {}
        self.paysim_transfers: dict[str, dict[str, Any]] = {}
        self.elliptic_txs: dict[str, dict[str, Any]] = {}
        self.elliptic_flows: dict[str, dict[str, Any]] = {}

    def execute_ddl(self, statements: Any) -> None:
        for stmt in statements:
            cleaned = " ".join(stmt.split())
            if cleaned:
                self.ddl_statements.append(cleaned)

    def execute_write(self, query: str, parameters: dict[str, Any] | None = None) -> list[dict[str, Any]]:
        params = parameters or {}
        self.writes.append((query, params))
        rows = params.get("rows", [])
        if "MERGE (a:PaySimAccount" in query:
            for row in rows:
                self.paysim_accounts[row["account_id"]] = row
            return [{"touched": len(rows)}]
        if "MERGE (src)-[r:PAYSIM_TRANSFER" in query:
            for row in rows:
                self.paysim_transfers[row["record_id"]] = row
            return [{"touched": len(rows)}]
        if "MERGE (t:EllipticTx" in query:
            for row in rows:
                self.elliptic_txs[row["tx_id"]] = row
            return [{"touched": len(rows)}]
        if "MERGE (src)-[r:ELLIPTIC_FLOW" in query:
            for row in rows:
                self.elliptic_flows[row["edge_id"]] = row
            return [{"touched": len(rows)}]
        if "DETACH DELETE" in query:
            return [{"deleted": 0}]
        raise AssertionError(f"Unexpected write query: {query}")

    def execute_read(self, query: str, parameters: dict[str, Any] | None = None) -> list[dict[str, Any]]:
        if "MATCH (a:PaySimAccount) RETURN" in query:
            return [{"c": len(self.paysim_accounts)}]
        if "PAYSIM_TRANSFER" in query:
            return [{"c": len(self.paysim_transfers)}]
        if "MATCH (t:EllipticTx) RETURN" in query:
            return [{"c": len(self.elliptic_txs)}]
        if "ELLIPTIC_FLOW" in query:
            return [{"c": len(self.elliptic_flows)}]
        if "PaySimAccount)-[]-(t:EllipticTx" in query:
            return [{"c": 0}]
        raise AssertionError(f"Unexpected read query: {query}")


def test_neo4j_client_requires_env_credentials() -> None:
    settings = Settings(neo4j_user=None, neo4j_password=None, _env_file=None)
    with pytest.raises(ConfigurationError, match="NEO4J_USER"):
        Neo4jClient(settings=settings)


def test_neo4j_client_wraps_driver_service_unavailable() -> None:
    class _FailingDriver:
        def verify_connectivity(self) -> None:
            raise ServiceUnavailable("Connection refused")

    settings = Settings(neo4j_user="neo4j", neo4j_password="secret", _env_file=None)
    client = Neo4jClient(settings=settings, driver=_FailingDriver())  # type: ignore[arg-type]
    with pytest.raises(Neo4jConnectionError, match="Neo4j connectivity check failed"):
        client.verify_connectivity()


def test_isolated_neo4j_schema_ddl_has_disjoint_labels_and_constraints() -> None:
    recorder = _RecordingNeo4jClient()
    ensure_isolated_neo4j_schema(recorder)  # type: ignore[arg-type]

    joined = "\n".join(recorder.ddl_statements)
    assert "paysim_account_unique" in joined
    assert "paysim_transfer_record_unique" in joined
    assert "elliptic_tx_unique" in joined
    assert "elliptic_flow_edge_unique" in joined
    assert len(recorder.ddl_statements) == 7


def test_paysim_batched_loader_profiles_and_leakage_guard(tmp_path: Path) -> None:
    raw_ps = tmp_path / "raw" / "paysim"
    proc_ps = tmp_path / "processed" / "paysim"
    csv_path = generate_paysim_fixture(raw_ps, seed=42, num_rows=120)

    settings = Settings(_env_file=None, project_root=Path(__file__).resolve().parents[2])
    adapter = PaySimAdapter(
        settings=settings,
        paysim_dir=raw_ps,
        processed_dir=proc_ps,
        filename=csv_path.name,
    )
    adapter.build_temporal_splits()

    counts_by_profile: dict[str, int] = {}
    for profile in ("dev_window", "test_plus_alerts", "full"):
        recorder = _RecordingNeo4jClient()
        res = load_paysim_graph(
            recorder,  # type: ignore[arg-type]
            proc_ps,
            profile=profile,
            batch_size=15,
        )
        counts_by_profile[profile] = res["transfers_loaded"]
        assert res["transfers_loaded"] > 0
        # Zero ground-truth keys anywhere inside Neo4j Cypher row payloads
        for payload in recorder.paysim_transfers.values():
            assert "isFraud" not in payload
            assert "isFlaggedFraud" not in payload
            assert "proxy_ground_truth" not in payload
            assert "newbalance_orig" not in payload

    assert counts_by_profile["full"] == 120
    assert (
        counts_by_profile["dev_window"]
        <= counts_by_profile["test_plus_alerts"]
        <= counts_by_profile["full"]
    )

    with pytest.raises(ConfigurationError, match="Unsupported PaySim Neo4j ingestion profile"):
        load_paysim_graph(_RecordingNeo4jClient(), proc_ps, profile="invalid_mode")  # type: ignore[arg-type]

    # Tampered split Parquet carrying `isFraud` must fail fast prior to Neo4j load
    train_pq = proc_ps / "splits" / "train.parquet"
    tampered = pd.read_parquet(train_pq)
    tampered["isFraud"] = 0
    tampered.to_parquet(train_pq, index=False)
    with pytest.raises(DataLeakageError, match="forbidden ground-truth columns"):
        load_paysim_graph(_RecordingNeo4jClient(), proc_ps, profile="full")  # type: ignore[arg-type]


def test_elliptic_batched_loader_preserves_unknown_without_exposing_labels(tmp_path: Path) -> None:
    raw_el = tmp_path / "raw" / "elliptic"
    proc_el = tmp_path / "processed" / "elliptic"
    generate_elliptic_fixture(raw_el, seed=42, num_nodes=90)

    settings = Settings(_env_file=None, project_root=Path(__file__).resolve().parents[2])
    adapter = EllipticAdapter(
        settings=settings,
        elliptic_dir=raw_el,
        processed_dir=proc_el,
    )
    adapter.build_temporal_splits()

    recorder = _RecordingNeo4jClient()
    res = load_elliptic_graph(recorder, proc_el, batch_size=25)  # type: ignore[arg-type]
    assert res["tx_nodes_loaded"] == 90
    assert res["flow_edges_loaded"] > 0

    for node_props in recorder.elliptic_txs.values():
        assert set(node_props.keys()) == {"tx_id", "time_step", "split"}
    for edge_props in recorder.elliptic_flows.values():
        assert set(edge_props.keys()) == {
            "edge_id",
            "source_tx_id",
            "target_tx_id",
            "source_time_step",
            "target_time_step",
            "is_cross_step",
        }

    counts = query_ontology_counts(recorder)  # type: ignore[arg-type]
    assert counts["elliptic_txs"] == 90
    assert counts["elliptic_flows"] == res["flow_edges_loaded"]
    assert counts["cross_ontology_bridges"] == 0


def test_neo4j_loaders_idempotency_and_exact_profile_filtering(tmp_path: Path) -> None:
    raw_ps = tmp_path / "raw" / "paysim"
    proc_ps = tmp_path / "processed" / "paysim"
    csv_path = generate_paysim_fixture(raw_ps, seed=42, num_rows=120)

    settings = Settings(_env_file=None, project_root=Path(__file__).resolve().parents[2])
    PaySimAdapter(
        settings=settings,
        paysim_dir=raw_ps,
        processed_dir=proc_ps,
        filename=csv_path.name,
    ).build_temporal_splits()

    raw_el = tmp_path / "raw" / "elliptic"
    proc_el = tmp_path / "processed" / "elliptic"
    generate_elliptic_fixture(raw_el, seed=42, num_nodes=90)
    EllipticAdapter(
        settings=settings,
        elliptic_dir=raw_el,
        processed_dir=proc_el,
    ).build_temporal_splits()

    # Re-running both loaders twice without clean_first leaves unique counts identical
    recorder = _RecordingNeo4jClient()
    load_paysim_graph(recorder, proc_ps, profile="full", batch_size=30, clean_first=False)  # type: ignore[arg-type]
    load_paysim_graph(recorder, proc_ps, profile="full", batch_size=30, clean_first=False)  # type: ignore[arg-type]
    load_elliptic_graph(recorder, proc_el, batch_size=30, clean_first=False)  # type: ignore[arg-type]
    load_elliptic_graph(recorder, proc_el, batch_size=30, clean_first=False)  # type: ignore[arg-type]

    counts = query_ontology_counts(recorder)  # type: ignore[arg-type]
    assert counts["paysim_transfers"] == 120
    assert counts["elliptic_txs"] == 90
    assert counts["cross_ontology_bridges"] == 0

    # Verify dev_window enforces step boundary slicing [402..639]
    dev_rec = _RecordingNeo4jClient()
    load_paysim_graph(dev_rec, proc_ps, profile="dev_window", batch_size=30)  # type: ignore[arg-type]
    dev_steps = [row["step"] for row in dev_rec.paysim_transfers.values()]
    assert len(dev_steps) > 0
    assert all(402 <= s <= 639 for s in dev_steps)

    # Verify test_plus_alerts keeps all val/test rows + only lookback [379..450] train context
    tpa_rec = _RecordingNeo4jClient()
    load_paysim_graph(tpa_rec, proc_ps, profile="test_plus_alerts", batch_size=30)  # type: ignore[arg-type]
    tpa_train_steps = [row["step"] for row in tpa_rec.paysim_transfers.values() if row["split"] == "train"]
    assert all(379 <= s <= 450 for s in tpa_train_steps)
    assert len(dev_rec.paysim_transfers) < len(tpa_rec.paysim_transfers) < 120
