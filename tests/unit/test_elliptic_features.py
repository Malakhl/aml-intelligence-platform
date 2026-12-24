"""Phase 03 unit tests for Elliptic G_{<=t} topology features, honest registry, and tracks."""

from __future__ import annotations

from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd
import pytest

from core.config import Settings
from datasets.elliptic_adapter import EllipticAdapter
from domain.enums import DatasetId, FeatureGroup
from features.elliptic_features import (
    build_elliptic_feature_matrices,
    engineer_elliptic_features_df,
    get_elliptic_feature_columns,
)
from features.feature_registry import (
    get_elliptic_feature_metadata,
    get_feature_catalog,
)
from generate_fixtures import generate_elliptic_fixture


def test_elliptic_feature_registry_honest_labeling() -> None:
    m1 = get_elliptic_feature_metadata("feat_1")
    assert m1.display_label == "Transaction Time Step (feat_1)"
    assert m1.feature_group == FeatureGroup.TABULAR_DOMAIN
    assert m1.is_anonymized is False

    m2 = get_elliptic_feature_metadata("feat_2")
    assert m2.display_label == "Anonymized Local Tx Feature #2 (feat_2)"
    assert m2.feature_group == FeatureGroup.ANONYMIZED_LOCAL
    assert m2.is_anonymized is True

    m95 = get_elliptic_feature_metadata("feat_95")
    assert m95.display_label == "Anonymized 1-Hop Aggregated Feature #95 (feat_95)"
    assert m95.feature_group == FeatureGroup.ANONYMIZED_NEIGHBOR_AGG
    assert m95.is_anonymized is True

    mt = get_elliptic_feature_metadata("tx_pagerank_le_t")
    assert mt.feature_group == FeatureGroup.GRAPH_TOPOLOGY
    assert mt.is_anonymized is False


def test_elliptic_causal_prefix_features_tracks_and_cross_step_ratio() -> None:
    anon = {f"feat_{i}": float(i) for i in range(2, 167)}
    nodes_df = pd.DataFrame(
        [
            {"txId": "n1", "time_step": 1, **anon},
            {"txId": "n2", "time_step": 2, **anon},
            {"txId": "n3", "time_step": 2, **anon},
            {"txId": "n4", "time_step": 3, **anon},
            {"txId": "isolated", "time_step": 3, **anon},
        ]
    )
    edges_df = pd.DataFrame(
        [
            {"edge_id": "n1->n2", "source_tx_id": "n1", "target_tx_id": "n2"},
            {"edge_id": "n3->n2", "source_tx_id": "n3", "target_tx_id": "n2"},
            {"edge_id": "n2->n4", "source_tx_id": "n2", "target_tx_id": "n4"},
            {"edge_id": "n1->n1", "source_tx_id": "n1", "target_tx_id": "n1"},  # self-loop resilience check
        ]
    )

    local_df = engineer_elliptic_features_df(nodes_df, edges_df, track="elliptic_local_only")
    paper_df = engineer_elliptic_features_df(nodes_df, edges_df, track="elliptic_tabular_paper")
    full_df = engineer_elliptic_features_df(nodes_df, edges_df, track="elliptic_full_causal")

    assert len(local_df.columns) == 2 + 94  # txId, time_step + feat_1..feat_94
    assert len(paper_df.columns) == 2 + 166  # txId, time_step + feat_1..feat_166
    assert len(full_df.columns) == 2 + 166 + 15

    # n2 at step 2 received 1 cross-step input (n1 at step 1) and 1 intra-step input (n3 at step 2)
    row_n2 = full_df.loc[full_df["txId"] == "n2"].iloc[0]
    assert row_n2["tx_in_degree_le_t"] == 2.0
    # n2->n4 is at time_step 3, so at time_step 2 n2 out_degree in G_{<=2} MUST be 0!
    assert row_n2["tx_out_degree_le_t"] == 0.0
    assert row_n2["tx_cross_step_in_ratio_le_t"] == pytest.approx(0.5)

    # n4 at step 3 sees n2->n4 (from step 2 -> ratio = 1.0)
    row_n4 = full_df.loc[full_df["txId"] == "n4"].iloc[0]
    assert row_n4["tx_cross_step_in_ratio_le_t"] == pytest.approx(1.0)
    assert row_n4["tx_ego_2hop_size_le_t"] >= 3.0


def test_elliptic_feature_parquet_pipeline_end_to_end(tmp_path: Path) -> None:
    raw_el = tmp_path / "raw" / "elliptic"
    proc_el = tmp_path / "processed" / "elliptic"
    generate_elliptic_fixture(raw_el, seed=42, num_nodes=90)

    adapter = EllipticAdapter(
        settings=Settings(_env_file=None, project_root=Path(__file__).resolve().parents[2]),
        elliptic_dir=raw_el,
        processed_dir=proc_el,
    )
    adapter.build_temporal_splits()
    out = build_elliptic_feature_matrices(proc_el)

    anon_cols = [f"feat_{i}" for i in range(2, 167)]
    for track, expected_len in (
        ("elliptic_local_only", 94),
        ("elliptic_tabular_paper", 166),
        ("elliptic_full_causal", 181),
    ):
        cols = get_elliptic_feature_columns(track, anon_cols)
        assert len(cols) == expected_len
        assert len(get_feature_catalog(DatasetId.ELLIPTIC, cols)) == expected_len
        for split in ("train", "val", "test"):
            df_out = pd.read_parquet(out[track][split])
            assert list(df_out.columns) == ["txId", "time_step", *cols]
            assert "class" not in df_out.columns
            assert "proxy_ground_truth" not in df_out.columns


def test_elliptic_numerical_stability_convergence_fallback_and_zero_edges(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    anon = {f"feat_{i}": float(i) * 0.25 for i in range(2, 12)}
    nodes_df = pd.DataFrame(
        [
            {"txId": "solo", "time_step": 1, **anon},
            {"txId": "u1", "time_step": 2, **anon},
            {"txId": "u2", "time_step": 2, **anon},
        ]
    )
    empty_edges = pd.DataFrame(columns=["edge_id", "source_tx_id", "target_tx_id"])
    zero_edge_out = engineer_elliptic_features_df(nodes_df, empty_edges, track="elliptic_full_causal")
    arr0 = zero_edge_out.drop(columns=["txId"]).to_numpy(dtype=np.float64)
    assert np.isfinite(arr0).all()

    edges_df = pd.DataFrame([{"edge_id": "u1->u2", "source_tx_id": "u1", "target_tx_id": "u2"}])

    def _raise_conv(*args: object, **kwargs: object) -> None:
        raise nx.PowerIterationFailedConvergence(10)

    monkeypatch.setattr(nx, "pagerank", _raise_conv)
    monkeypatch.setattr(nx, "hits", _raise_conv)

    fallback_out = engineer_elliptic_features_df(nodes_df, edges_df, track="elliptic_full_causal")
    arr_fb = fallback_out.drop(columns=["txId"]).to_numpy(dtype=np.float64)
    assert np.isfinite(arr_fb).all()
    assert fallback_out.loc[fallback_out["txId"] == "u1", "tx_hub_score_le_t"].iloc[0] == 1.0
    assert fallback_out.loc[fallback_out["txId"] == "u2", "tx_authority_score_le_t"].iloc[0] == 1.0
