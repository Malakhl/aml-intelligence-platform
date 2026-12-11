"""Strictly isolated Neo4j schemas and batched UNWIND loaders for PaySim and Elliptic."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pandas as pd
import pyarrow.parquet as pq

from core.exceptions import ConfigurationError, DataLeakageError
from core.logging import get_logger
from datasets._split_utils import assert_columns_absent
from domain.contracts import (
    EllipticFlowEdge,
    EllipticTxGraphPayload,
    EllipticTxNode,
    PaySimAccountGraphPayload,
    PaySimAccountNode,
    PaySimTransferEdge,
    format_elliptic_edge_id,
)
from domain.enums import AccountPrefix, DatasetId, PaySimTxType
from graph.neo4j_client import Neo4jClient
from graph.networkx_builder import compute_subgraph_networkx_metrics

logger = get_logger(__name__)

VALID_PAYSIM_PROFILES: frozenset[str] = frozenset({"dev_window", "test_plus_alerts", "full"})

PAYSIM_SCHEMA_STATEMENTS: tuple[str, ...] = (
    """
    CREATE CONSTRAINT paysim_account_unique IF NOT EXISTS
    FOR (a:PaySimAccount) REQUIRE a.account_id IS UNIQUE
    """,
    """
    CREATE INDEX paysim_account_prefix_idx IF NOT EXISTS
    FOR (a:PaySimAccount) ON (a.account_prefix)
    """,
    """
    CREATE CONSTRAINT paysim_transfer_record_unique IF NOT EXISTS
    FOR ()-[r:PAYSIM_TRANSFER]-() REQUIRE r.record_id IS UNIQUE
    """,
    """
    CREATE INDEX paysim_transfer_step_idx IF NOT EXISTS
    FOR ()-[r:PAYSIM_TRANSFER]-() ON (r.step)
    """,
)

ELLIPTIC_SCHEMA_STATEMENTS: tuple[str, ...] = (
    """
    CREATE CONSTRAINT elliptic_tx_unique IF NOT EXISTS
    FOR (t:EllipticTx) REQUIRE t.tx_id IS UNIQUE
    """,
    """
    CREATE INDEX elliptic_tx_timestep_idx IF NOT EXISTS
    FOR (t:EllipticTx) ON (t.time_step)
    """,
    """
    CREATE CONSTRAINT elliptic_flow_edge_unique IF NOT EXISTS
    FOR ()-[r:ELLIPTIC_FLOW]-() REQUIRE r.edge_id IS UNIQUE
    """,
)

_UPSERT_PAYSIM_ACCOUNTS_CYPHER = """
UNWIND $rows AS row
MERGE (a:PaySimAccount {account_id: row.account_id})
SET a.account_prefix = row.account_prefix
RETURN count(a) AS touched
"""

_UPSERT_PAYSIM_TRANSFERS_CYPHER = """
UNWIND $rows AS row
MATCH (src:PaySimAccount {account_id: row.source_account})
MATCH (dst:PaySimAccount {account_id: row.target_account})
MERGE (src)-[r:PAYSIM_TRANSFER {record_id: row.record_id}]->(dst)
SET r.source_row_index = row.source_row_index,
    r.file_sha256 = row.file_sha256,
    r.step = row.step,
    r.tx_type = row.tx_type,
    r.amount = row.amount,
    r.oldbalance_orig = row.oldbalance_orig,
    r.oldbalance_dest = row.oldbalance_dest,
    r.split = row.split
RETURN count(r) AS touched
"""

_UPSERT_ELLIPTIC_TX_NODES_CYPHER = """
UNWIND $rows AS row
MERGE (t:EllipticTx {tx_id: row.tx_id})
SET t.time_step = row.time_step,
    t.split = row.split
RETURN count(t) AS touched
"""

_UPSERT_ELLIPTIC_FLOW_EDGES_CYPHER = """
UNWIND $rows AS row
MATCH (src:EllipticTx {tx_id: row.source_tx_id})
MATCH (dst:EllipticTx {tx_id: row.target_tx_id})
MERGE (src)-[r:ELLIPTIC_FLOW {edge_id: row.edge_id}]->(dst)
SET r.source_time_step = row.source_time_step,
    r.target_time_step = row.target_time_step,
    r.is_cross_step = row.is_cross_step
RETURN count(r) AS touched
"""


def _derive_account_prefix(account_id: str) -> str:
    if account_id.startswith("C"):
        return AccountPrefix.CUSTOMER.value
    if account_id.startswith("M"):
        return AccountPrefix.MERCHANT.value
    return AccountPrefix.UNKNOWN.value


def ensure_isolated_neo4j_schema(
    client: Neo4jClient,
    dataset_id: DatasetId | None = None,
) -> None:
    """Create non-overlapping Neo4j uniqueness constraints and indexes."""
    statements: list[str] = []
    if dataset_id in (None, DatasetId.PAYSIM):
        statements.extend(PAYSIM_SCHEMA_STATEMENTS)
    if dataset_id in (None, DatasetId.ELLIPTIC):
        statements.extend(ELLIPTIC_SCHEMA_STATEMENTS)
    client.execute_ddl(statements)


def clear_ontology_subgraph(
    client: Neo4jClient,
    dataset_id: DatasetId,
    delete_batch_size: int = 10_000,
) -> int:
    """Delete all nodes and edges belonging strictly to one dataset ontology."""
    label = "PaySimAccount" if dataset_id == DatasetId.PAYSIM else "EllipticTx"
    total_deleted = 0
    query = (
        f"MATCH (n:{label}) WITH n LIMIT $limit "
        "DETACH DELETE n RETURN count(*) AS deleted;"
    )
    while True:
        rows = client.execute_write(query, {"limit": delete_batch_size})
        deleted = int(rows[0]["deleted"]) if rows else 0
        total_deleted += deleted
        if deleted < delete_batch_size:
            break
    return total_deleted


def _iter_paysim_batches_for_profile(
    splits_dir: Path,
    profile: str,
    batch_size: int,
    train_end_step: int,
    val_end_step: int,
) -> Iterator[tuple[str, pd.DataFrame]]:
    """Select chronological PaySim rows per ingestion profile without loading all splits blindly."""
    if profile not in VALID_PAYSIM_PROFILES:
        raise ConfigurationError(
            f"Unsupported PaySim Neo4j ingestion profile '{profile}'; "
            f"expected one of {sorted(VALID_PAYSIM_PROFILES)}."
        )

    columns = [
        "record_id",
        "source_row_index",
        "file_sha256",
        "step",
        "type",
        "amount",
        "nameOrig",
        "oldbalanceOrg",
        "nameDest",
        "oldbalanceDest",
    ]
    split_files = {
        split_name: splits_dir / f"{split_name}.parquet"
        for split_name in ("train", "val", "test")
    }

    active_val_test_accounts: set[str] = set()
    if profile == "test_plus_alerts":
        for split_name in ("val", "test"):
            path = split_files[split_name]
            if not path.is_file():
                continue
            pq_file = pq.ParquetFile(str(path))
            for batch in pq_file.iter_batches(
                batch_size=50_000,
                columns=["nameOrig", "nameDest"],
            ):
                data = batch.to_pydict()
                active_val_test_accounts.update(data["nameOrig"])
                active_val_test_accounts.update(data["nameDest"])

    dev_train_min_step = max(1, train_end_step - 48)
    dev_test_max_step = val_end_step + 1 + 48
    context_min_step = max(1, train_end_step - 71)

    for split_name in ("train", "val", "test"):
        path = split_files[split_name]
        if not path.is_file():
            continue
        pq_file = pq.ParquetFile(str(path))
        assert_columns_absent(
            pq_file.schema_arrow.names,
            ("isFraud", "isFlaggedFraud", "proxy_ground_truth"),
            context=f"PaySim split Parquet ({path.name}) prior to Neo4j load",
        )
        dev_emitted = 0
        dev_cap_per_split = 15_000

        for arrow_batch in pq_file.iter_batches(batch_size=batch_size, columns=columns):
            df = arrow_batch.to_pandas()
            if df.empty:
                continue

            if profile == "test_plus_alerts" and split_name == "train":
                in_window = df["step"] >= context_min_step
                touches_active = (
                    df["nameOrig"].isin(active_val_test_accounts)
                    | df["nameDest"].isin(active_val_test_accounts)
                )
                df = df.loc[in_window & touches_active]
            elif profile == "dev_window":
                if split_name == "train":
                    df = df.loc[df["step"] >= dev_train_min_step]
                elif split_name == "test":
                    df = df.loc[df["step"] <= dev_test_max_step]
                if not df.empty and dev_emitted < dev_cap_per_split:
                    remaining = dev_cap_per_split - dev_emitted
                    df = df.iloc[:remaining]
                    dev_emitted += len(df)
                elif dev_emitted >= dev_cap_per_split:
                    df = df.iloc[0:0]

            if not df.empty:
                yield split_name, df


def _chunk_list(items: list[dict[str, Any]], chunk_size: int) -> Iterator[list[dict[str, Any]]]:
    for idx in range(0, len(items), chunk_size):
        yield items[idx : idx + chunk_size]


def load_paysim_graph(
    client: Neo4jClient,
    processed_paysim_dir: Path,
    *,
    profile: str = "test_plus_alerts",
    batch_size: int = 5000,
    train_end_step: int = 450,
    val_end_step: int = 590,
    clean_first: bool = False,
) -> dict[str, int]:
    """Load PaySim `:PaySimAccount` and `:PAYSIM_TRANSFER` using batched `UNWIND` Cypher."""
    ensure_isolated_neo4j_schema(client, DatasetId.PAYSIM)
    if clean_first:
        clear_ontology_subgraph(client, DatasetId.PAYSIM)

    splits_dir = processed_paysim_dir / "splits"
    seen_accounts: set[str] = set()
    max_seen_accounts_cache = 250_000
    accounts_touched = 0
    transfers_loaded = 0

    for split_name, df in _iter_paysim_batches_for_profile(
        splits_dir=splits_dir,
        profile=profile,
        batch_size=batch_size,
        train_end_step=train_end_step,
        val_end_step=val_end_step,
    ):
        for col in ("isFraud", "isFlaggedFraud", "proxy_ground_truth"):
            if col in df.columns:
                raise DataLeakageError(f"Ground-truth column '{col}' cannot be loaded into Neo4j.")

        if len(seen_accounts) >= max_seen_accounts_cache:
            seen_accounts.clear()

        account_rows: list[dict[str, Any]] = []
        for acct_id in pd.unique(pd.concat([df["nameOrig"], df["nameDest"]], ignore_index=True)):
            acct_str = str(acct_id)
            if acct_str not in seen_accounts:
                seen_accounts.add(acct_str)
                account_rows.append(
                    {"account_id": acct_str, "account_prefix": _derive_account_prefix(acct_str)}
                )

        for acct_batch in _chunk_list(account_rows, batch_size):
            res = client.execute_write(_UPSERT_PAYSIM_ACCOUNTS_CYPHER, {"rows": acct_batch})
            accounts_touched += int(res[0]["touched"]) if res else len(acct_batch)

        transfer_rows = [
            {
                "record_id": str(rid),
                "source_row_index": int(row_idx),
                "file_sha256": str(file_hash),
                "source_account": str(orig),
                "target_account": str(dest),
                "step": int(step),
                "tx_type": str(tx_type),
                "amount": float(amount),
                "oldbalance_orig": float(old_orig),
                "oldbalance_dest": float(old_dest),
                "split": split_name,
            }
            for rid, row_idx, file_hash, orig, dest, step, tx_type, amount, old_orig, old_dest in zip(
                df["record_id"].tolist(),
                df["source_row_index"].tolist(),
                df["file_sha256"].tolist(),
                df["nameOrig"].tolist(),
                df["nameDest"].tolist(),
                df["step"].tolist(),
                df["type"].tolist(),
                df["amount"].tolist(),
                df["oldbalanceOrg"].tolist(),
                df["oldbalanceDest"].tolist(),
            )
        ]
        for tx_batch in _chunk_list(transfer_rows, batch_size):
            res = client.execute_write(_UPSERT_PAYSIM_TRANSFERS_CYPHER, {"rows": tx_batch})
            transfers_loaded += int(res[0]["touched"]) if res else len(tx_batch)

    return {
        "accounts_upserted": accounts_touched,
        "transfers_loaded": transfers_loaded,
    }


def load_elliptic_graph(
    client: Neo4jClient,
    processed_elliptic_dir: Path,
    *,
    batch_size: int = 5000,
    clean_first: bool = False,
) -> dict[str, int]:
    """Load Elliptic `:EllipticTx` nodes (including unknown topology) and `:ELLIPTIC_FLOW` edges."""
    ensure_isolated_neo4j_schema(client, DatasetId.ELLIPTIC)
    if clean_first:
        clear_ontology_subgraph(client, DatasetId.ELLIPTIC)

    splits_dir = processed_elliptic_dir / "splits"
    nodes_loaded = 0
    edges_loaded = 0

    for split_name in ("train", "val", "test"):
        split_path = splits_dir / f"{split_name}.parquet"
        if not split_path.is_file():
            continue
        pq_file = pq.ParquetFile(str(split_path))
        assert_columns_absent(
            pq_file.schema_arrow.names,
            ("class", "raw_class", "proxy_ground_truth"),
            context=f"Elliptic split Parquet ({split_path.name}) prior to Neo4j load",
        )
        for arrow_batch in pq_file.iter_batches(batch_size=batch_size, columns=["txId", "time_step"]):
            df = arrow_batch.to_pandas()
            if df.empty:
                continue
            node_rows = [
                {
                    "tx_id": str(tx_id),
                    "time_step": int(ts),
                    "split": split_name,
                }
                for tx_id, ts in zip(df["txId"].tolist(), df["time_step"].tolist())
            ]
            for batch in _chunk_list(node_rows, batch_size):
                res = client.execute_write(_UPSERT_ELLIPTIC_TX_NODES_CYPHER, {"rows": batch})
                nodes_loaded += int(res[0]["touched"]) if res else len(batch)

    edges_path = processed_elliptic_dir / "edges.parquet"
    if edges_path.is_file():
        pq_edges = pq.ParquetFile(str(edges_path))
        for arrow_batch in pq_edges.iter_batches(batch_size=batch_size):
            df = arrow_batch.to_pandas()
            if df.empty:
                continue
            edge_rows = [
                {
                    "edge_id": str(eid),
                    "source_tx_id": str(src),
                    "target_tx_id": str(dst),
                    "source_time_step": int(src_ts),
                    "target_time_step": int(dst_ts),
                    "is_cross_step": bool(is_cross),
                }
                for eid, src, dst, src_ts, dst_ts, is_cross in zip(
                    df["edge_id"].tolist(),
                    df["source_tx_id"].tolist(),
                    df["target_tx_id"].tolist(),
                    df["source_time_step"].tolist(),
                    df["target_time_step"].tolist(),
                    df["is_cross_step"].tolist(),
                )
            ]
            for batch in _chunk_list(edge_rows, batch_size):
                res = client.execute_write(_UPSERT_ELLIPTIC_FLOW_EDGES_CYPHER, {"rows": batch})
                edges_loaded += int(res[0]["touched"]) if res else len(batch)

    return {
        "tx_nodes_loaded": nodes_loaded,
        "flow_edges_loaded": edges_loaded,
    }


def query_ontology_counts(client: Neo4jClient) -> dict[str, int]:
    """Query actual Neo4j counts per isolated ontology plus zero cross-ontology bridging check."""
    queries = {
        "paysim_accounts": "MATCH (a:PaySimAccount) RETURN count(a) AS c;",
        "paysim_transfers": "MATCH (:PaySimAccount)-[r:PAYSIM_TRANSFER]->(:PaySimAccount) RETURN count(r) AS c;",
        "elliptic_txs": "MATCH (t:EllipticTx) RETURN count(t) AS c;",
        "elliptic_flows": "MATCH (:EllipticTx)-[r:ELLIPTIC_FLOW]->(:EllipticTx) RETURN count(r) AS c;",
        "cross_ontology_bridges": "MATCH (a:PaySimAccount)-[]-(t:EllipticTx) RETURN count(*) AS c;",
    }
    counts: dict[str, int] = {}
    for key, query in queries.items():
        rows = client.execute_read(query)
        counts[key] = int(rows[0]["c"]) if rows else 0
    return counts


def extract_bounded_neo4j_subgraph(
    client: Neo4jClient,
    dataset_id: DatasetId,
    record_id: str,
    *,
    hops: int = 2,
    max_nodes: int = 120,
    lookback_hours: int = 72,
    max_edges: int = 400,
) -> PaySimAccountGraphPayload | EllipticTxGraphPayload | None:
    """Query a strictly causal, ontology-isolated bounded k-hop ego subgraph directly from Neo4j."""
    if not (1 <= hops <= 3):
        raise ConfigurationError(f"hops must be within [1, 3], got {hops}.")
    if max_nodes < 2:
        raise ConfigurationError(f"max_nodes must be >= 2, got {max_nodes}.")

    if dataset_id == DatasetId.PAYSIM:
        focal_rows = client.execute_read(
            """
            MATCH (orig:PaySimAccount)-[r:PAYSIM_TRANSFER {record_id: $record_id}]->(dest:PaySimAccount)
            RETURN orig.account_id AS orig_id,
                   dest.account_id AS dest_id,
                   r.record_id AS record_id,
                   r.source_row_index AS source_row_index,
                   r.file_sha256 AS file_sha256,
                   r.step AS step,
                   r.tx_type AS tx_type,
                   r.amount AS amount
            LIMIT 1
            """,
            {"record_id": str(record_id)},
        )
        if not focal_rows:
            return None
        focal = focal_rows[0]
        focal_step = int(focal["step"])
        min_prior_step = max(1, focal_step - lookback_hours)
        orig_id = str(focal["orig_id"])
        dest_id = str(focal["dest_id"])

        visited: set[str] = {orig_id, dest_id}
        frontier: list[str] = sorted(visited)
        truncated = False
        collected_edges: dict[str, dict[str, Any]] = {}

        for _hop in range(hops):
            if not frontier or len(visited) >= max_nodes or len(collected_edges) >= max_edges - 1:
                break
            rows = client.execute_read(
                """
                MATCH (a:PaySimAccount)-[r:PAYSIM_TRANSFER]-(b:PaySimAccount)
                WHERE a.account_id IN $frontier
                  AND r.step >= $min_step
                  AND r.step < $focal_step
                WITH r, startNode(r) AS src, endNode(r) AS dst
                RETURN r.record_id AS record_id,
                       r.source_row_index AS source_row_index,
                       r.file_sha256 AS file_sha256,
                       src.account_id AS src_id,
                       dst.account_id AS dst_id,
                       r.step AS step,
                       r.tx_type AS tx_type,
                       r.amount AS amount
                ORDER BY r.step ASC, r.source_row_index ASC
                LIMIT $edge_limit
                """,
                {
                    "frontier": frontier,
                    "min_step": min_prior_step,
                    "focal_step": focal_step,
                    "edge_limit": max_edges,
                },
            )
            next_frontier: list[str] = []
            for row in rows:
                src_id = str(row["src_id"])
                dst_id = str(row["dst_id"])
                for cand in (src_id, dst_id):
                    if cand not in visited:
                        if len(visited) >= max_nodes:
                            truncated = True
                            continue
                        visited.add(cand)
                        next_frontier.append(cand)
                if src_id in visited and dst_id in visited and len(collected_edges) < max_edges - 1:
                    collected_edges[str(row["record_id"])] = row
                elif len(collected_edges) >= max_edges - 1:
                    truncated = True
            frontier = sorted(next_frontier)

        node_stats: dict[str, dict[str, float | int]] = {
            acct: {"in_deg": 0, "out_deg": 0, "sent": 0.0, "recv": 0.0}
            for acct in visited
        }
        prior_rows = sorted(
            collected_edges.values(),
            key=lambda r: (int(r["step"]), int(r["source_row_index"])),
        )
        edges: list[PaySimTransferEdge] = []
        for row in prior_rows:
            src_id = str(row["src_id"])
            dst_id = str(row["dst_id"])
            amt = float(row["amount"])
            node_stats[src_id]["out_deg"] = int(node_stats[src_id]["out_deg"]) + 1
            node_stats[src_id]["sent"] = float(node_stats[src_id]["sent"]) + amt
            node_stats[dst_id]["in_deg"] = int(node_stats[dst_id]["in_deg"]) + 1
            node_stats[dst_id]["recv"] = float(node_stats[dst_id]["recv"]) + amt
            edges.append(
                PaySimTransferEdge(
                    record_id=str(row["record_id"]),
                    source_row_index=int(row["source_row_index"]),
                    file_sha256=str(row["file_sha256"]),
                    source_account=src_id,
                    target_account=dst_id,
                    step=int(row["step"]),
                    tx_type=PaySimTxType(str(row["tx_type"])),
                    amount=amt,
                    is_focal_record=False,
                )
            )

        edges.append(
            PaySimTransferEdge(
                record_id=str(focal["record_id"]),
                source_row_index=int(focal["source_row_index"]),
                file_sha256=str(focal["file_sha256"]),
                source_account=orig_id,
                target_account=dest_id,
                step=focal_step,
                tx_type=PaySimTxType(str(focal["tx_type"])),
                amount=float(focal["amount"]),
                is_focal_record=True,
            )
        )
        nodes = [
            PaySimAccountNode(
                account_id=acct,
                account_prefix=_derive_account_prefix(acct),  # type: ignore[arg-type]
                in_degree_window=int(node_stats[acct]["in_deg"]),
                out_degree_window=int(node_stats[acct]["out_deg"]),
                total_sent_window=round(float(node_stats[acct]["sent"]), 6),
                total_received_window=round(float(node_stats[acct]["recv"]), 6),
            )
            for acct in sorted(visited)
        ]
        payload = PaySimAccountGraphPayload(
            focal_record_id=str(record_id),
            hop_depth=hops,
            truncated=truncated,
            nodes=nodes,
            edges=edges,
        )
        return payload.model_copy(update={"networkx_metrics": compute_subgraph_networkx_metrics(payload)})

    # Elliptic causal prefix lookup <= focal_time_step
    el_focal_rows = client.execute_read(
        """
        MATCH (f:EllipticTx {tx_id: $tx_id})
        RETURN f.tx_id AS tx_id, f.time_step AS time_step
        LIMIT 1
        """,
        {"tx_id": str(record_id)},
    )
    if not el_focal_rows:
        return None
    focal_tx_id = str(el_focal_rows[0]["tx_id"])
    focal_ts = int(el_focal_rows[0]["time_step"])

    visited_txs: dict[str, int] = {focal_tx_id: focal_ts}
    tx_frontier: list[str] = [focal_tx_id]
    el_edges_map: dict[str, dict[str, Any]] = {}
    truncated = False

    for _hop in range(hops):
        if not tx_frontier or len(visited_txs) >= max_nodes or len(el_edges_map) >= max_edges:
            break
        rows = client.execute_read(
            """
            MATCH (a:EllipticTx)-[r:ELLIPTIC_FLOW]-(b:EllipticTx)
            WHERE a.tx_id IN $frontier
              AND b.time_step <= $focal_ts
            WITH r, startNode(r) AS src, endNode(r) AS dst
            WHERE src.time_step <= $focal_ts AND dst.time_step <= $focal_ts
            RETURN r.edge_id AS edge_id,
                   src.tx_id AS src_tx,
                   dst.tx_id AS dst_tx,
                   src.time_step AS src_ts,
                   dst.time_step AS dst_ts,
                   r.is_cross_step AS is_cross_step
            ORDER BY src.time_step ASC, dst.time_step ASC, r.edge_id ASC
            LIMIT $edge_limit
            """,
            {
                "frontier": tx_frontier,
                "focal_ts": focal_ts,
                "edge_limit": max_edges,
            },
        )
        next_tx_frontier: list[str] = []
        for row in rows:
            src_tx = str(row["src_tx"])
            dst_tx = str(row["dst_tx"])
            for cand_id, cand_ts in ((src_tx, int(row["src_ts"])), (dst_tx, int(row["dst_ts"]))):
                if cand_id not in visited_txs:
                    if len(visited_txs) >= max_nodes:
                        truncated = True
                        continue
                    visited_txs[cand_id] = cand_ts
                    next_tx_frontier.append(cand_id)
            if src_tx in visited_txs and dst_tx in visited_txs and len(el_edges_map) < max_edges:
                eid = str(row.get("edge_id") or format_elliptic_edge_id(src_tx, dst_tx))
                el_edges_map[eid] = {**row, "edge_id": eid}
            elif len(el_edges_map) >= max_edges:
                truncated = True
        tx_frontier = sorted(next_tx_frontier)

    sorted_edges = sorted(
        el_edges_map.values(),
        key=lambda r: (int(r["src_ts"]), int(r["dst_ts"]), str(r["edge_id"])),
    )
    in_deg: dict[str, int] = {tx: 0 for tx in visited_txs}
    out_deg: dict[str, int] = {tx: 0 for tx in visited_txs}
    el_edges: list[EllipticFlowEdge] = []
    for row in sorted_edges:
        s_tx = str(row["src_tx"])
        d_tx = str(row["dst_tx"])
        s_ts = int(row["src_ts"])
        d_ts = int(row["dst_ts"])
        out_deg[s_tx] = out_deg.get(s_tx, 0) + 1
        in_deg[d_tx] = in_deg.get(d_tx, 0) + 1
        el_edges.append(
            EllipticFlowEdge(
                edge_id=format_elliptic_edge_id(s_tx, d_tx),
                source_tx_id=s_tx,
                target_tx_id=d_tx,
                source_time_step=s_ts,
                target_time_step=d_ts,
                is_cross_step=(s_ts != d_ts),
            )
        )

    el_nodes = [
        EllipticTxNode(
            tx_id=tx_id,
            time_step=ts,
            label_at_evaluation="masked_for_inference",
            in_degree=in_deg.get(tx_id, 0),
            out_degree=out_deg.get(tx_id, 0),
            local_pagerank=0.0,
            is_focal_record=(tx_id == focal_tx_id),
        )
        for tx_id, ts in sorted(visited_txs.items())
    ]
    raw_payload = EllipticTxGraphPayload(
        focal_record_id=focal_tx_id,
        hop_depth=hops,
        truncated=truncated,
        nodes=el_nodes,
        edges=el_edges,
    )
    nx_metrics = compute_subgraph_networkx_metrics(raw_payload)
    updated_nodes = [
        n.model_copy(update={"local_pagerank": float(nx_metrics.pagerank.get(n.tx_id, 0.0))})
        for n in raw_payload.nodes
    ]
    return raw_payload.model_copy(update={"nodes": updated_nodes, "networkx_metrics": nx_metrics})
