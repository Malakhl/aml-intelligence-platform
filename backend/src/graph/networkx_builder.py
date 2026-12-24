"""Bounded causal k-hop NetworkX subgraph extractors preserving ontology separation."""

from __future__ import annotations

from collections import deque
from pathlib import Path
from typing import Any

import networkx as nx
import pandas as pd
import pyarrow.parquet as pq

from core.exceptions import ConfigurationError, DataLeakageError, ProvenanceMismatchError
from domain.enums import DatasetId
from ml.provenance import verify_elliptic_identity, verify_paysim_provenance
from ml.split_resolution import (
    resolve_record_across_splits,
    resolve_record_split,
    resolve_split_record,
)
from datasets._split_utils import assert_columns_absent
from domain.contracts import (
    EllipticFlowEdge,
    EllipticTxGraphPayload,
    EllipticTxNode,
    NetworkXSubgraphMetrics,
    PaySimAccountGraphPayload,
    PaySimAccountNode,
    PaySimTransferEdge,
    format_elliptic_edge_id,
)
from domain.enums import AccountPrefix, PaySimTxType

_PAYSIM_FORBIDDEN_COLS: tuple[str, ...] = ("isFraud", "isFlaggedFraud", "proxy_ground_truth")
_ELLIPTIC_FORBIDDEN_COLS: tuple[str, ...] = ("class", "raw_class", "proxy_ground_truth")


def _account_prefix(account_id: str) -> AccountPrefix:
    if account_id.startswith("C"):
        return AccountPrefix.CUSTOMER
    if account_id.startswith("M"):
        return AccountPrefix.MERCHANT
    return AccountPrefix.UNKNOWN


def _validate_hops_and_cap(hops: int, max_nodes: int) -> None:
    if not (1 <= hops <= 3):
        raise ConfigurationError(f"hops must be within [1, 3], got {hops}.")
    if max_nodes < 2:
        raise ConfigurationError(f"max_nodes must be >= 2, got {max_nodes}.")


def compute_subgraph_networkx_metrics(
    subgraph: PaySimAccountGraphPayload | EllipticTxGraphPayload,
    *,
    top_n: int = 200,
) -> NetworkXSubgraphMetrics:
    """Compute live ego-network structural and centrality metrics via `networkx.DiGraph`."""
    digraph = nx.DiGraph()

    if isinstance(subgraph, PaySimAccountGraphPayload):
        for n in subgraph.nodes:
            digraph.add_node(n.account_id)
        for e in subgraph.edges:
            if digraph.has_edge(e.source_account, e.target_account):
                digraph[e.source_account][e.target_account]["weight"] += 1.0
                digraph[e.source_account][e.target_account]["amount"] += float(e.amount)
            else:
                digraph.add_edge(e.source_account, e.target_account, weight=1.0, amount=float(e.amount))
    else:
        for n in subgraph.nodes:
            digraph.add_node(n.tx_id)
        for e in subgraph.edges:
            digraph.add_edge(e.source_tx_id, e.target_tx_id, weight=1.0)

    n_nodes = digraph.number_of_nodes()
    n_edges = digraph.number_of_edges()
    density = round(min(1.0, max(0.0, float(nx.density(digraph)))), 8) if n_nodes >= 2 else 0.0
    wcc = int(nx.number_weakly_connected_components(digraph)) if n_nodes > 0 else 0

    if n_nodes == 0:
        pr_map: dict[str, float] = {}
        in_cent: dict[str, float] = {}
        out_cent: dict[str, float] = {}
    else:
        if n_edges > 0:
            try:
                raw_pr = nx.pagerank(digraph, max_iter=150, tol=1e-6)
                pr_map = {str(k): round(float(v), 8) for k, v in raw_pr.items()}
            except nx.PowerIterationFailedConvergence:
                pr_map = {str(k): round(1.0 / n_nodes, 8) for k in digraph.nodes()}
        else:
            pr_map = {str(k): round(1.0 / n_nodes, 8) for k in digraph.nodes()}

        if n_nodes <= 1:
            in_cent = {str(k): 0.0 for k in digraph.nodes()}
            out_cent = {str(k): 0.0 for k in digraph.nodes()}
        else:
            in_cent = {str(k): round(float(v), 8) for k, v in nx.in_degree_centrality(digraph).items()}
            out_cent = {str(k): round(float(v), 8) for k, v in nx.out_degree_centrality(digraph).items()}

    # Guarantee focal nodes always appear in bounded centrality maps plus top-N highest PageRank nodes
    priority_nodes: list[str] = []
    focal_metrics: dict[str, Any] = {}
    if isinstance(subgraph, PaySimAccountGraphPayload):
        focal_edge = next((e for e in subgraph.edges if e.is_focal_record), None)
        if focal_edge is not None:
            priority_nodes.extend([focal_edge.source_account, focal_edge.target_account])
            focal_metrics = {
                "record_id": focal_edge.record_id,
                "source_account": focal_edge.source_account,
                "source_pagerank": pr_map.get(focal_edge.source_account, 0.0),
                "source_in_degree_centrality": in_cent.get(focal_edge.source_account, 0.0),
                "source_out_degree_centrality": out_cent.get(focal_edge.source_account, 0.0),
                "target_account": focal_edge.target_account,
                "target_pagerank": pr_map.get(focal_edge.target_account, 0.0),
                "target_in_degree_centrality": in_cent.get(focal_edge.target_account, 0.0),
                "target_out_degree_centrality": out_cent.get(focal_edge.target_account, 0.0),
            }
    else:
        priority_nodes.append(subgraph.focal_record_id)
        focal_metrics = {
            "tx_id": subgraph.focal_record_id,
            "pagerank": pr_map.get(subgraph.focal_record_id, 0.0),
            "in_degree_centrality": in_cent.get(subgraph.focal_record_id, 0.0),
            "out_degree_centrality": out_cent.get(subgraph.focal_record_id, 0.0),
        }

    top_sorted = [k for k, _ in sorted(pr_map.items(), key=lambda kv: (-kv[1], kv[0]))[:top_n]]
    keep_keys = list(dict.fromkeys([*priority_nodes, *top_sorted]))

    return NetworkXSubgraphMetrics(
        node_count=n_nodes,
        edge_count=n_edges,
        density=density,
        weakly_connected_components=wcc,
        pagerank={k: pr_map[k] for k in keep_keys if k in pr_map},
        in_degree_centrality={k: in_cent[k] for k in keep_keys if k in in_cent},
        out_degree_centrality={k: out_cent[k] for k in keep_keys if k in out_cent},
        focal_metrics=focal_metrics,
    )


def build_paysim_causal_subgraph(
    focal_record_id: str,
    transfers_df: pd.DataFrame,
    *,
    hops: int = 2,
    max_nodes: int = 120,
    lookback_hours: int = 72,
    max_edges: int = 400,
) -> PaySimAccountGraphPayload:
    """Extract bounded prior-step `[t - W, t - 1]` PaySim ego subgraph plus focal edge.

    Peer transfers in the focal step (`step == t`) and future steps (`step > t`) are
    strictly excluded so node statistics and context neighborhoods remain pre-tx causal.
    """
    _validate_hops_and_cap(hops, max_nodes)
    assert_columns_absent(
        transfers_df.columns,
        _PAYSIM_FORBIDDEN_COLS,
        context="PaySim subgraph builder inputs",
    )

    focal_matches = transfers_df.loc[transfers_df["record_id"].astype(str) == focal_record_id]
    if focal_matches.empty:
        raise KeyError(f"Focal PaySim record_id '{focal_record_id}' not found in transfers input.")
    focal_row = focal_matches.iloc[0]

    t = int(focal_row["step"])
    focal_orig = str(focal_row["nameOrig"])
    focal_dest = str(focal_row["nameDest"])
    min_prior_step = max(1, t - lookback_hours)

    # Strictly prior-step context edges (step_prior < t and within lookback window)
    prior_mask = (transfers_df["step"] >= min_prior_step) & (transfers_df["step"] < t)
    context_df = transfers_df.loc[prior_mask].sort_values(["step", "source_row_index"])

    # Build deterministic undirected adjacency for bounded k-hop BFS around focal endpoints
    adj: dict[str, set[str]] = {}
    for orig, dest in zip(
        context_df["nameOrig"].astype(str).tolist(),
        context_df["nameDest"].astype(str).tolist(),
    ):
        adj.setdefault(orig, set()).add(dest)
        adj.setdefault(dest, set()).add(orig)

    visited: set[str] = {focal_orig, focal_dest}
    queue: deque[tuple[str, int]] = deque([(focal_orig, 0)])
    if focal_dest != focal_orig:
        queue.append((focal_dest, 0))

    truncated = False
    while queue:
        node, depth = queue.popleft()
        if depth >= hops:
            continue
        for nbr in sorted(adj.get(node, ())):
            if nbr not in visited:
                if len(visited) >= max_nodes:
                    truncated = True
                    break
                visited.add(nbr)
                queue.append((nbr, depth + 1))
        if truncated:
            break

    # Induced prior-step edges strictly inside visited account set
    in_visited = (
        context_df["nameOrig"].astype(str).isin(visited)
        & context_df["nameDest"].astype(str).isin(visited)
    )
    induced_prior = context_df.loc[in_visited]
    if len(induced_prior) > max_edges - 1:
        truncated = True
        induced_prior = induced_prior.iloc[-(max_edges - 1) :]

    # Aggregate strictly prior-step node stats (`step_prior < t`) from extracted prior edges
    node_stats: dict[str, dict[str, float | int]] = {
        acct: {"in_deg": 0, "out_deg": 0, "sent": 0.0, "recv": 0.0}
        for acct in visited
    }
    edges: list[PaySimTransferEdge] = []
    for row in induced_prior.itertuples(index=False):
        src = str(row.nameOrig)
        dst = str(row.nameDest)
        amt = float(row.amount)
        node_stats[src]["out_deg"] = int(node_stats[src]["out_deg"]) + 1
        node_stats[src]["sent"] = float(node_stats[src]["sent"]) + amt
        node_stats[dst]["in_deg"] = int(node_stats[dst]["in_deg"]) + 1
        node_stats[dst]["recv"] = float(node_stats[dst]["recv"]) + amt
        edges.append(
            PaySimTransferEdge(
                record_id=str(row.record_id),
                source_row_index=int(row.source_row_index),
                file_sha256=str(row.file_sha256),
                source_account=src,
                target_account=dst,
                step=int(row.step),
                tx_type=PaySimTxType(str(row.type)),
                amount=amt,
                is_focal_record=False,
            )
        )

    # Append focal transfer edge last (does NOT mutate prior-step node_stats)
    edges.append(
        PaySimTransferEdge(
            record_id=str(focal_row["record_id"]),
            source_row_index=int(focal_row["source_row_index"]),
            file_sha256=str(focal_row["file_sha256"]),
            source_account=focal_orig,
            target_account=focal_dest,
            step=t,
            tx_type=PaySimTxType(str(focal_row["type"])),
            amount=float(focal_row["amount"]),
            is_focal_record=True,
        )
    )

    nodes = [
        PaySimAccountNode(
            account_id=acct,
            account_prefix=_account_prefix(acct),
            in_degree_window=int(node_stats[acct]["in_deg"]),
            out_degree_window=int(node_stats[acct]["out_deg"]),
            total_sent_window=round(float(node_stats[acct]["sent"]), 6),
            total_received_window=round(float(node_stats[acct]["recv"]), 6),
        )
        for acct in sorted(visited)
    ]

    payload = PaySimAccountGraphPayload(
        focal_record_id=focal_record_id,
        hop_depth=hops,
        truncated=truncated,
        nodes=nodes,
        edges=edges,
    )
    return payload.model_copy(update={"networkx_metrics": compute_subgraph_networkx_metrics(payload)})


def build_elliptic_causal_subgraph(
    focal_tx_id: str,
    nodes_df: pd.DataFrame,
    edges_df: pd.DataFrame,
    *,
    hops: int = 2,
    max_nodes: int = 120,
    max_edges: int = 500,
) -> EllipticTxGraphPayload:
    """Extract bounded causal `<= t` Elliptic k-hop neighborhood preserving `"unknown"` topology."""
    _validate_hops_and_cap(hops, max_nodes)
    assert_columns_absent(
        nodes_df.columns,
        _ELLIPTIC_FORBIDDEN_COLS,
        context="Elliptic subgraph builder inputs",
    )

    clean_nodes = nodes_df[["txId", "time_step"]].copy()
    clean_nodes["txId"] = clean_nodes["txId"].astype(str)
    clean_nodes["time_step"] = clean_nodes["time_step"].astype(int)

    focal_matches = clean_nodes.loc[clean_nodes["txId"] == focal_tx_id]
    if focal_matches.empty:
        raise KeyError(f"Focal Elliptic txId '{focal_tx_id}' not found in nodes input.")
    t = int(focal_matches.iloc[0]["time_step"])

    # Filter strictly to causal prefix <= t (never leaking future t' > t nodes/edges)
    causal_nodes = clean_nodes.loc[clean_nodes["time_step"] <= t]
    tx_step_map = dict(zip(causal_nodes["txId"].tolist(), causal_nodes["time_step"].tolist()))

    if edges_df.empty:
        causal_edges = pd.DataFrame(
            columns=["edge_id", "source_tx_id", "target_tx_id", "source_time_step", "target_time_step", "is_cross_step"]
        )
    else:
        src_col = edges_df["source_tx_id"].astype(str)
        dst_col = edges_df["target_tx_id"].astype(str)
        src_steps = src_col.map(tx_step_map)
        dst_steps = dst_col.map(tx_step_map)
        causal_mask = src_steps.notna() & dst_steps.notna()
        causal_edges = edges_df.loc[causal_mask].copy()
        causal_edges["source_tx_id"] = src_col.loc[causal_mask]
        causal_edges["target_tx_id"] = dst_col.loc[causal_mask]
        causal_edges["source_time_step"] = src_steps.loc[causal_mask].astype(int)
        causal_edges["target_time_step"] = dst_steps.loc[causal_mask].astype(int)
        causal_edges["is_cross_step"] = (
            causal_edges["source_time_step"] != causal_edges["target_time_step"]
        )
        if "edge_id" not in causal_edges.columns:
            causal_edges["edge_id"] = [
                format_elliptic_edge_id(s, d)
                for s, d in zip(causal_edges["source_tx_id"], causal_edges["target_tx_id"])
            ]

    # Exact causal in/out degrees across G_{<=t}
    in_deg_counts = causal_edges["target_tx_id"].value_counts().to_dict() if not causal_edges.empty else {}
    out_deg_counts = causal_edges["source_tx_id"].value_counts().to_dict() if not causal_edges.empty else {}

    # Undirected adjacency for deterministic BFS bounded at max_nodes
    adj: dict[str, set[str]] = {}
    if not causal_edges.empty:
        for s, d in zip(causal_edges["source_tx_id"].tolist(), causal_edges["target_tx_id"].tolist()):
            adj.setdefault(s, set()).add(d)
            adj.setdefault(d, set()).add(s)

    visited: set[str] = {focal_tx_id}
    queue: deque[tuple[str, int]] = deque([(focal_tx_id, 0)])
    truncated = False

    while queue:
        node, depth = queue.popleft()
        if depth >= hops:
            continue
        for nbr in sorted(adj.get(node, ())):
            if nbr not in visited:
                if len(visited) >= max_nodes:
                    truncated = True
                    break
                visited.add(nbr)
                queue.append((nbr, depth + 1))
        if truncated:
            break

    induced_edges_df = (
        causal_edges.loc[
            causal_edges["source_tx_id"].isin(visited) & causal_edges["target_tx_id"].isin(visited)
        ].sort_values(["source_time_step", "target_time_step", "edge_id"])
        if not causal_edges.empty
        else causal_edges
    )
    if len(induced_edges_df) > max_edges:
        truncated = True
        induced_edges_df = induced_edges_df.iloc[:max_edges]

    # Build local directed subgraph to compute bounded local_pagerank
    local_digraph = nx.DiGraph()
    for tx_id in sorted(visited):
        local_digraph.add_node(tx_id)
    for row in induced_edges_df.itertuples(index=False):
        local_digraph.add_edge(str(row.source_tx_id), str(row.target_tx_id))

    if local_digraph.number_of_edges() > 0:
        try:
            pr_map = nx.pagerank(local_digraph, max_iter=150, tol=1e-6)
        except nx.PowerIterationFailedConvergence:
            n_v = max(1, local_digraph.number_of_nodes())
            pr_map = {u: 1.0 / n_v for u in local_digraph.nodes()}
    else:
        n_v = max(1, local_digraph.number_of_nodes())
        pr_map = {u: 1.0 / n_v for u in local_digraph.nodes()}

    nodes = [
        EllipticTxNode(
            tx_id=tx_id,
            time_step=int(tx_step_map[tx_id]),
            label_at_evaluation="masked_for_inference",
            in_degree=int(in_deg_counts.get(tx_id, 0)),
            out_degree=int(out_deg_counts.get(tx_id, 0)),
            local_pagerank=round(float(pr_map.get(tx_id, 0.0)), 8),
            is_focal_record=(tx_id == focal_tx_id),
        )
        for tx_id in sorted(visited)
    ]

    edges = [
        EllipticFlowEdge(
            edge_id=str(row.edge_id),
            source_tx_id=str(row.source_tx_id),
            target_tx_id=str(row.target_tx_id),
            source_time_step=int(row.source_time_step),
            target_time_step=int(row.target_time_step),
            is_cross_step=bool(row.is_cross_step),
        )
        for row in induced_edges_df.itertuples(index=False)
    ]

    payload = EllipticTxGraphPayload(
        focal_record_id=focal_tx_id,
        hop_depth=hops,
        truncated=truncated,
        nodes=nodes,
        edges=edges,
    )
    return payload.model_copy(update={"networkx_metrics": compute_subgraph_networkx_metrics(payload)})


def extract_paysim_subgraph_from_splits(
    processed_paysim_dir: Path,
    record_id: str,
    *,
    hops: int = 2,
    max_nodes: int = 120,
    lookback_hours: int = 72,
) -> PaySimAccountGraphPayload:
    """Locate `record_id` via Parquet filter pushdown and extract prior-step context `[t-W, t-1]`."""
    splits_dir = processed_paysim_dir / "splits"
    split_files = [splits_dir / f"{s}.parquet" for s in ("train", "val", "test")]
    existing = [p for p in split_files if p.is_file()]
    if not existing:
        raise ConfigurationError(f"PaySim split Parquets not found under {splits_dir}.")

    cols = [
        "record_id",
        "source_row_index",
        "file_sha256",
        "step",
        "type",
        "amount",
        "nameOrig",
        "nameDest",
    ]
    for path in existing:
        pf = pq.ParquetFile(str(path))
        assert_columns_absent(
            pf.schema_arrow.names,
            _PAYSIM_FORBIDDEN_COLS,
            context=f"PaySim split ({path.name})",
        )

    resolved = resolve_record_split(
        DatasetId.PAYSIM,
        record_id,
        processed_paysim_dir,
        file_kind="splits",
        columns=cols,
    )
    focal_df = resolved.frame[cols].copy()
    if focal_df.empty:
        raise KeyError(f"PaySim record_id '{record_id}' not found in processed splits.")
    verify_paysim_provenance(
        record_id=record_id,
        split_row=focal_df.iloc[0].to_dict(),
        processed_dir=processed_paysim_dir,
    )

    focal_step = int(focal_df.iloc[0]["step"])
    min_prior = max(1, focal_step - lookback_hours)

    window_frames: list[pd.DataFrame] = [focal_df]
    if focal_step > 1:
        step_filter = [("step", ">=", min_prior), ("step", "<", focal_step)]
        for path in existing:
            win_df = pq.read_table(str(path), columns=cols, filters=step_filter).to_pandas()
            if not win_df.empty:
                window_frames.append(win_df)

    combined = pd.concat(window_frames, ignore_index=True)
    return build_paysim_causal_subgraph(
        focal_record_id=record_id,
        transfers_df=combined,
        hops=hops,
        max_nodes=max_nodes,
        lookback_hours=lookback_hours,
    )


def extract_elliptic_subgraph_from_splits(
    processed_elliptic_dir: Path,
    tx_id: str,
    *,
    hops: int = 2,
    max_nodes: int = 120,
) -> EllipticTxGraphPayload:
    """Locate Elliptic `tx_id` via Parquet filter pushdown and extract causal prefix subgraph."""
    splits_dir = processed_elliptic_dir / "splits"
    split_files = [splits_dir / f"{s}.parquet" for s in ("train", "val", "test")]
    existing = [p for p in split_files if p.is_file()]
    if not existing:
        raise ConfigurationError(f"Elliptic split Parquets not found under {splits_dir}.")

    for path in existing:
        pf = pq.ParquetFile(str(path))
        assert_columns_absent(
            pf.schema_arrow.names,
            _ELLIPTIC_FORBIDDEN_COLS,
            context=f"Elliptic split ({path.name})",
        )

    resolved = resolve_record_split(
        DatasetId.ELLIPTIC,
        str(tx_id),
        processed_elliptic_dir,
        file_kind="splits",
        columns=["txId", "time_step"],
        id_column="txId",
    )
    focal_step = int(resolved.row["time_step"])
    verify_elliptic_identity(str(tx_id), focal_step, split_row=resolved.row)

    node_frames: list[pd.DataFrame] = []
    for path in existing:
        sub = pq.read_table(
            str(path),
            columns=["txId", "time_step"],
            filters=[("time_step", "<=", focal_step)],
        ).to_pandas()
        if not sub.empty:
            node_frames.append(sub)
    nodes_df = pd.concat(node_frames, ignore_index=True) if node_frames else pd.DataFrame(columns=["txId", "time_step"])

    edges_path = processed_elliptic_dir / "edges.parquet"
    if edges_path.is_file():
        edges_df = pq.read_table(
            str(edges_path),
            filters=[("source_time_step", "<=", focal_step), ("target_time_step", "<=", focal_step)],
        ).to_pandas()
    else:
        edges_df = pd.DataFrame(
            columns=["edge_id", "source_tx_id", "target_tx_id", "source_time_step", "target_time_step", "is_cross_step"]
        )

    return build_elliptic_causal_subgraph(
        focal_tx_id=str(tx_id),
        nodes_df=nodes_df,
        edges_df=edges_df,
        hops=hops,
        max_nodes=max_nodes,
    )
