"""Causal prefix graph G_{<=t} topology and label-free feature engineering for Elliptic."""

from __future__ import annotations

from collections import deque
from collections.abc import Sequence
import math
from pathlib import Path
from typing import Any

import networkx as nx
import numpy as np
import pandas as pd

from core.config import Settings, get_settings
from core.exceptions import ConfigurationError, DataLeakageError
from core.logging import get_logger
from datasets._split_utils import assert_columns_absent

logger = get_logger(__name__)

VALID_ELLIPTIC_TRACKS: tuple[str, ...] = (
    "elliptic_local_only",
    "elliptic_tabular_paper",
    "elliptic_full_causal",
)

ELLIPTIC_TOPOLOGY_COLUMNS: tuple[str, ...] = (
    "tx_in_degree_le_t",
    "tx_out_degree_le_t",
    "tx_total_degree_le_t",
    "tx_degree_ratio_le_t",
    "tx_pagerank_le_t",
    "tx_hub_score_le_t",
    "tx_authority_score_le_t",
    "tx_undirected_clustering_le_t",
    "tx_core_number_le_t",
    "tx_ego_2hop_size_le_t",
    "tx_ego_2hop_density_le_t",
    "tx_nbr_count_le_t",
    "tx_nbr_mean_total_degree_le_t",
    "tx_nbr_max_pagerank_le_t",
    "tx_cross_step_in_ratio_le_t",
)

_ELLIPTIC_FORBIDDEN_COLS: tuple[str, ...] = (
    "class",
    "raw_class",
    "proxy_ground_truth",
)


def get_elliptic_feature_columns(track: str, observed_anon_cols: Sequence[str]) -> tuple[str, ...]:
    """Return ordered model feature column names `X` for the requested Elliptic track."""
    if track not in VALID_ELLIPTIC_TRACKS:
        raise ConfigurationError(
            f"Unsupported Elliptic feature track '{track}'; expected one of {VALID_ELLIPTIC_TRACKS}."
        )
    ordered_anon = sorted(observed_anon_cols, key=lambda name: int(name.split("_")[1]))
    if track == "elliptic_local_only":
        local_cols = tuple(c for c in ordered_anon if int(c.split("_")[1]) <= 94)
        return ("feat_1", *local_cols)
    if track == "elliptic_tabular_paper":
        return ("feat_1", *ordered_anon)
    return ("feat_1", *ordered_anon, *ELLIPTIC_TOPOLOGY_COLUMNS)


def _safe_pagerank(graph: nx.DiGraph) -> dict[str, float]:
    n_nodes = graph.number_of_nodes()
    if n_nodes == 0:
        return {}
    if graph.number_of_edges() == 0:
        uniform = 1.0 / n_nodes
        return {str(node): uniform for node in graph.nodes()}
    try:
        pr = {str(k): float(v) for k, v in nx.pagerank(graph, max_iter=150, tol=1e-6).items()}
        if all(math.isfinite(val) for val in pr.values()):
            return pr
    except nx.PowerIterationFailedConvergence:
        pass
    total_edges = max(1, graph.number_of_edges())
    return {str(u): float(graph.in_degree(u) + 1) / (total_edges + n_nodes) for u in graph.nodes()}


def _safe_hits(graph: nx.DiGraph) -> tuple[dict[str, float], dict[str, float]]:
    if graph.number_of_nodes() == 0 or graph.number_of_edges() == 0:
        zeros = {str(u): 0.0 for u in graph.nodes()}
        return zeros, dict(zeros)
    try:
        hubs, auths = nx.hits(graph, max_iter=200, tol=1e-6, normalized=True)
        h_out = {str(k): float(v) for k, v in hubs.items()}
        a_out = {str(k): float(v) for k, v in auths.items()}
        if all(math.isfinite(val) for val in h_out.values()) and all(math.isfinite(val) for val in a_out.values()):
            return h_out, a_out
    except nx.PowerIterationFailedConvergence:
        pass
    max_out = max(1, max((graph.out_degree(u) for u in graph.nodes()), default=1))
    max_in = max(1, max((graph.in_degree(u) for u in graph.nodes()), default=1))
    hubs = {str(u): float(graph.out_degree(u)) / max_out for u in graph.nodes()}
    auths = {str(u): float(graph.in_degree(u)) / max_in for u in graph.nodes()}
    return hubs, auths


def _bounded_2hop_ego_stats(
    undirected: nx.Graph,
    root: str,
    max_ego_nodes: int = 200,
) -> tuple[float, float]:
    """Compute capped BFS 2-hop ego node count and density without O(d^2) hub blow-up."""
    if root not in undirected:
        return 1.0, 0.0

    visited: set[str] = {root}
    queue: deque[tuple[str, int]] = deque([(root, 0)])
    while queue and len(visited) < max_ego_nodes:
        node, depth = queue.popleft()
        if depth >= 2:
            continue
        for nbr in undirected.neighbors(node):
            if nbr not in visited:
                visited.add(nbr)
                queue.append((nbr, depth + 1))
                if len(visited) >= max_ego_nodes:
                    break

    n_sub = len(visited)
    if n_sub <= 1:
        return float(n_sub), 0.0
    sub = undirected.subgraph(visited)
    e_sub = sub.number_of_edges()
    density = (2.0 * e_sub) / (n_sub * (n_sub - 1))
    return float(n_sub), float(density)


def compute_causal_prefix_topology_features(
    nodes_df: pd.DataFrame,
    edges_df: pd.DataFrame,
    *,
    max_ego_nodes: int = 200,
) -> pd.DataFrame:
    """Iterate chronologically t = 1..49 building cumulative causal G_{<=t} in `nx.DiGraph`.

    Retains ALL nodes up to time_step t (including `"unknown"` nodes) while guaranteeing zero
    nodes, edges, or signals from future timesteps t' > t are visible.
    """
    assert_columns_absent(
        nodes_df.columns,
        _ELLIPTIC_FORBIDDEN_COLS,
        context="Elliptic node inputs for causal prefix graph",
    )
    if nodes_df.empty:
        return pd.DataFrame(columns=["txId", "time_step", *ELLIPTIC_TOPOLOGY_COLUMNS])

    node_steps = dict(zip(nodes_df["txId"].astype(str).tolist(), nodes_df["time_step"].astype(int).tolist()))

    # Pre-validate edges do not reference missing nodes; assign insertion step = max(src_ts, dst_ts)
    edges_by_activation_step: dict[int, list[tuple[str, str, int, int]]] = {}
    if not edges_df.empty:
        for src, dst in zip(
            edges_df["source_tx_id"].astype(str).tolist(),
            edges_df["target_tx_id"].astype(str).tolist(),
        ):
            if src not in node_steps or dst not in node_steps:
                raise DataLeakageError(
                    f"Elliptic edge '{src}->{dst}' references a transaction missing from causal node set."
                )
            s_ts = node_steps[src]
            d_ts = node_steps[dst]
            act_ts = max(s_ts, d_ts)
            edges_by_activation_step.setdefault(act_ts, []).append((src, dst, s_ts, d_ts))

    nodes_by_step: dict[int, list[str]] = {}
    for tx_id, ts in node_steps.items():
        nodes_by_step.setdefault(ts, []).append(tx_id)

    directed_prefix = nx.DiGraph()
    undirected_prefix = nx.Graph()

    records: list[dict[str, Any]] = []
    all_steps = sorted(set(nodes_by_step.keys()) | set(edges_by_activation_step.keys()))

    for step in all_steps:
        step_nodes = nodes_by_step.get(step, [])
        for tx_id in step_nodes:
            directed_prefix.add_node(tx_id, time_step=step)
            undirected_prefix.add_node(tx_id, time_step=step)

        for src, dst, src_ts, dst_ts in edges_by_activation_step.get(step, []):
            directed_prefix.add_edge(src, dst, source_time_step=src_ts, target_time_step=dst_ts)
            if src != dst:
                undirected_prefix.add_edge(src, dst)

        if not step_nodes:
            continue

        pagerank_map = _safe_pagerank(directed_prefix)
        hub_map, auth_map = _safe_hits(directed_prefix)
        clustering_map = nx.clustering(undirected_prefix, nodes=step_nodes)
        core_map = nx.core_number(undirected_prefix)

        for tx_id in step_nodes:
            in_deg = int(directed_prefix.in_degree(tx_id))
            out_deg = int(directed_prefix.out_degree(tx_id))
            tot_deg = in_deg + out_deg
            deg_ratio = float(out_deg + 1.0) / float(in_deg + 1.0)

            preds = list(directed_prefix.predecessors(tx_id))
            if in_deg > 0:
                cross_in = sum(1 for p in preds if node_steps[p] < step)
                cross_in_ratio = float(cross_in) / float(in_deg)
            else:
                cross_in_ratio = 0.0

            nbrs = set(preds) | set(directed_prefix.successors(tx_id))
            nbr_count = len(nbrs)
            if nbr_count > 0:
                nbr_degrees = [
                    directed_prefix.in_degree(nb) + directed_prefix.out_degree(nb) for nb in nbrs
                ]
                mean_nbr_deg = float(sum(nbr_degrees)) / float(nbr_count)
                max_nbr_pr = float(max(pagerank_map.get(nb, 0.0) for nb in nbrs))
            else:
                mean_nbr_deg = 0.0
                max_nbr_pr = 0.0

            ego_size, ego_density = _bounded_2hop_ego_stats(
                undirected_prefix, tx_id, max_ego_nodes=max_ego_nodes
            )

            records.append(
                {
                    "txId": tx_id,
                    "time_step": int(step),
                    "tx_in_degree_le_t": float(in_deg),
                    "tx_out_degree_le_t": float(out_deg),
                    "tx_total_degree_le_t": float(tot_deg),
                    "tx_degree_ratio_le_t": deg_ratio,
                    "tx_pagerank_le_t": float(pagerank_map.get(tx_id, 0.0)),
                    "tx_hub_score_le_t": float(hub_map.get(tx_id, 0.0)),
                    "tx_authority_score_le_t": float(auth_map.get(tx_id, 0.0)),
                    "tx_undirected_clustering_le_t": float(clustering_map.get(tx_id, 0.0)),
                    "tx_core_number_le_t": float(core_map.get(tx_id, 0.0)),
                    "tx_ego_2hop_size_le_t": ego_size,
                    "tx_ego_2hop_density_le_t": ego_density,
                    "tx_nbr_count_le_t": float(nbr_count),
                    "tx_nbr_mean_total_degree_le_t": mean_nbr_deg,
                    "tx_nbr_max_pagerank_le_t": max_nbr_pr,
                    "tx_cross_step_in_ratio_le_t": cross_in_ratio,
                }
            )

    return pd.DataFrame(records, columns=["txId", "time_step", *ELLIPTIC_TOPOLOGY_COLUMNS])


def engineer_elliptic_features_df(
    nodes_df: pd.DataFrame,
    edges_df: pd.DataFrame,
    track: str = "elliptic_full_causal",
    *,
    max_ego_nodes: int = 200,
) -> pd.DataFrame:
    """Compute strictly label-free Elliptic feature matrix `X` on in-memory DataFrames."""
    if track not in VALID_ELLIPTIC_TRACKS:
        raise ConfigurationError(f"Unsupported Elliptic feature track '{track}'.")
    assert_columns_absent(
        nodes_df.columns,
        _ELLIPTIC_FORBIDDEN_COLS,
        context=f"Elliptic inputs for track '{track}'",
    )

    observed_anon = [c for c in nodes_df.columns if c.startswith("feat_") and c != "feat_1"]
    feature_cols = list(get_elliptic_feature_columns(track, observed_anon))

    base = nodes_df.copy()
    base["txId"] = base["txId"].astype(str)
    base["time_step"] = base["time_step"].astype("int64")
    base["feat_1"] = base["time_step"].astype("float64")

    if track == "elliptic_full_causal":
        topo_df = compute_causal_prefix_topology_features(
            base[["txId", "time_step"]],
            edges_df,
            max_ego_nodes=max_ego_nodes,
        )
        merged = base.merge(topo_df.drop(columns=["time_step"]), on="txId", how="left")
    else:
        merged = base

    out_cols = ["txId", "time_step", *feature_cols]
    out_df = merged[out_cols].copy()
    for fcol in feature_cols:
        out_df[fcol] = out_df[fcol].astype("float64")
    assert_columns_absent(
        out_df.columns,
        _ELLIPTIC_FORBIDDEN_COLS,
        context=f"Elliptic output matrix ({track})",
    )
    return out_df


def build_elliptic_feature_matrices(
    processed_elliptic_dir: Path | None = None,
    *,
    tracks: Sequence[str] = VALID_ELLIPTIC_TRACKS,
    max_ego_nodes: int = 200,
    settings: Settings | None = None,
) -> dict[str, dict[str, str]]:
    """Compute cumulative causal G_{<=t} topology once and persist all Elliptic track Parquets."""
    active_settings = settings or get_settings()
    base_dir = processed_elliptic_dir or (
        active_settings.resolve_path(active_settings.data_processed_dir) / "elliptic"
    )
    splits_dir = base_dir / "splits"
    features_dir = base_dir / "features"
    features_dir.mkdir(parents=True, exist_ok=True)
    edges_path = base_dir / "edges.parquet"

    edges_df = (
        pd.read_parquet(edges_path)
        if edges_path.is_file()
        else pd.DataFrame(columns=["edge_id", "source_tx_id", "target_tx_id"])
    )

    split_frames: dict[str, pd.DataFrame] = {}
    all_nodes_meta: list[pd.DataFrame] = []
    observed_anon: list[str] | None = None

    for split_name in ("train", "val", "test"):
        split_path = splits_dir / f"{split_name}.parquet"
        if not split_path.is_file():
            continue
        df = pd.read_parquet(split_path)
        assert_columns_absent(
            df.columns,
            _ELLIPTIC_FORBIDDEN_COLS,
            context=f"Elliptic split Parquet ({split_path.name})",
        )
        df["txId"] = df["txId"].astype(str)
        df["time_step"] = df["time_step"].astype("int64")
        split_frames[split_name] = df
        all_nodes_meta.append(df[["txId", "time_step"]])
        if observed_anon is None:
            observed_anon = [c for c in df.columns if c.startswith("feat_") and c != "feat_1"]

    if not split_frames or observed_anon is None:
        raise ConfigurationError(f"No Elliptic split Parquets found under {splits_dir}.")

    need_topology = any(track == "elliptic_full_causal" for track in tracks)
    topo_df = (
        compute_causal_prefix_topology_features(
            pd.concat(all_nodes_meta, ignore_index=True),
            edges_df,
            max_ego_nodes=max_ego_nodes,
        )
        if need_topology
        else None
    )

    output_map: dict[str, dict[str, str]] = {}
    for track in tracks:
        feature_cols = list(get_elliptic_feature_columns(track, observed_anon))
        track_paths: dict[str, str] = {}

        for split_name, raw_split_df in split_frames.items():
            work = raw_split_df.copy()
            work["feat_1"] = work["time_step"].astype("float64")
            if track == "elliptic_full_causal" and topo_df is not None:
                work = work.merge(topo_df.drop(columns=["time_step"]), on="txId", how="left")

            out_df = work[["txId", "time_step", *feature_cols]].copy()
            for fcol in feature_cols:
                out_df[fcol] = out_df[fcol].astype("float64")
            assert_columns_absent(
                out_df.columns,
                _ELLIPTIC_FORBIDDEN_COLS,
                context=f"Elliptic output Parquet ({track}_{split_name})",
            )

            out_path = features_dir / f"{track}_{split_name}.parquet"
            out_df.to_parquet(out_path, index=False)
            track_paths[split_name] = str(out_path)

        output_map[track] = track_paths
        logger.info(
            "Elliptic feature matrices persisted",
            extra={"extra_fields": {"track": track, "paths": track_paths}},
        )

    return output_map
