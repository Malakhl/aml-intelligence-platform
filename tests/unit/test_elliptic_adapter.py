"""Phase 02 unit tests for EllipticAdapter schema, duplicate-edge rejection, splits, and unknown preservation."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from core.config import Settings
from core.exceptions import ConfigurationError, DatasetIntegrityError, ModelBundleNotFoundError
from datasets.acquisition import compute_file_sha256
from datasets.elliptic_adapter import (
    ELLIPTIC_FORBIDDEN_SPLIT_COLUMNS,
    EllipticAdapter,
    compute_elliptic_manifest_sha256,
)
from domain.enums import DatasetId, GraphOntology
from generate_fixtures import generate_elliptic_fixture
from storage.repositories import DatasetRegistryRepository, EvaluationLabelRepository


def test_elliptic_adapter_splits_edge_identity_and_unknown_preservation(tmp_path: Path) -> None:
    raw_el_dir = tmp_path / "raw" / "elliptic"
    processed_el_dir = tmp_path / "processed" / "elliptic"
    db_path = tmp_path / "db" / "aml_ops.db"

    paths_raw = generate_elliptic_fixture(raw_el_dir, seed=42, num_nodes=90)
    expected_hashes = {k: compute_file_sha256(p) for k, p in paths_raw.items()}
    expected_manifest_sha = compute_elliptic_manifest_sha256(expected_hashes)

    settings = Settings(_env_file=None, project_root=Path(__file__).resolve().parents[2])
    adapter = EllipticAdapter(
        settings=settings,
        elliptic_dir=raw_el_dir,
        processed_dir=processed_el_dir,
        db_path=db_path,
    )

    assert adapter.dataset_id == DatasetId.ELLIPTIC
    assert adapter.graph_ontology == GraphOntology.TRANSACTION_DEPENDENCY_GRAPH

    out_paths = adapter.build_temporal_splits()
    train_df = pd.read_parquet(out_paths["train"])
    val_df = pd.read_parquet(out_paths["val"])
    test_df = pd.read_parquet(out_paths["test"])
    edges_df = pd.read_parquet(out_paths["edges"])
    labels_df = pd.read_parquet(out_paths["labels_metadata"])

    assert len(train_df) > 0 and len(val_df) > 0 and len(test_df) > 0
    assert len(train_df) + len(val_df) + len(test_df) == 90
    assert (train_df["time_step"] <= 29).all()
    assert ((val_df["time_step"] >= 30) & (val_df["time_step"] <= 34)).all()
    assert (test_df["time_step"] >= 35).all()

    # Dynamic 167-column feature schema produces txId + time_step + feat_2..feat_166
    expected_cols = ["txId", "time_step", *(f"feat_{i}" for i in range(2, 167))]
    for split_df in (train_df, val_df, test_df):
        assert list(split_df.columns) == expected_cols
        for forbidden in ELLIPTIC_FORBIDDEN_SPLIT_COLUMNS:
            assert forbidden not in split_df.columns

    # Canonical unique edge_id & intra/cross-step integrity
    assert edges_df["edge_id"].is_unique
    assert (
        edges_df["edge_id"] == edges_df["source_tx_id"] + "->" + edges_df["target_tx_id"]
    ).all()
    assert edges_df["is_cross_step"].any()
    assert (~edges_df["is_cross_step"]).any()

    # Unknown nodes preserved in topology AND never converted to licit in labels_metadata or SQLite
    raw_unknown_ids = set(
        labels_df.loc[labels_df["raw_class"] == "unknown", "txId"].astype(str)
    )
    assert len(raw_unknown_ids) > 0
    all_split_ids = set(pd.concat([train_df, val_df, test_df])["txId"].astype(str))
    assert raw_unknown_ids.issubset(all_split_ids)
    assert (
        labels_df.loc[labels_df["raw_class"] == "unknown", "proxy_ground_truth"] == "unknown"
    ).all()

    sync_res = adapter.sync_sqlite(db_path=db_path)
    assert sync_res["inserted_labels"] == 90
    assert sync_res["file_sha256"] == expected_manifest_sha

    eval_repo = EvaluationLabelRepository(db_path)
    sample_unknown_id = next(iter(raw_unknown_ids))
    audit_dto = eval_repo.get_label(DatasetId.ELLIPTIC, sample_unknown_id)
    assert audit_dto is not None
    assert audit_dto.proxy_ground_truth == "unknown"

    reg = DatasetRegistryRepository(db_path).get_dataset(DatasetId.ELLIPTIC)
    assert reg is not None
    assert reg["file_sha256"] == expected_manifest_sha
    assert reg["file_checksums"] == expected_hashes


def test_elliptic_adapter_rejects_duplicate_edges_and_noncanonical_width(tmp_path: Path) -> None:
    raw_el_dir = tmp_path / "raw" / "elliptic_dup"
    paths_raw = generate_elliptic_fixture(raw_el_dir, seed=13, num_nodes=30)

    edges_df = pd.read_csv(paths_raw["edgelist"], dtype=str)
    dup_df = pd.concat([edges_df, edges_df.iloc[[0]]], ignore_index=True)
    dup_df.to_csv(paths_raw["edgelist"], index=False)

    settings = Settings(_env_file=None, project_root=Path(__file__).resolve().parents[2])
    adapter = EllipticAdapter(
        settings=settings,
        elliptic_dir=raw_el_dir,
        processed_dir=tmp_path / "processed" / "elliptic_dup",
        db_path=tmp_path / "db" / "aml.db",
        artifacts_dir=tmp_path / "artifacts",
    )

    with pytest.raises(DatasetIntegrityError, match="Duplicate directed Elliptic edge"):
        adapter.build_temporal_splits()

    # Restore valid edgelist and test dynamic feature width check
    edges_df.to_csv(paths_raw["edgelist"], index=False)
    feat_df = pd.read_csv(paths_raw["features"], header=None)
    feat_df.iloc[:, :12].to_csv(paths_raw["features"], header=False, index=False)

    with pytest.raises(DatasetIntegrityError, match="expected canonical 167 columns"):
        adapter.build_temporal_splits(require_canonical_167_cols=True)

    out_dyn = adapter.build_temporal_splits(require_canonical_167_cols=False)
    train_dyn = pd.read_parquet(out_dyn["train"])
    assert list(train_dyn.columns) == ["txId", "time_step", *(f"feat_{i}" for i in range(2, 12))]

    sub_el = adapter.extract_subgraph(str(train_dyn["txId"].iloc[0]), hops=1, max_nodes=40)
    assert sub_el.focal_record_id == str(train_dyn["txId"].iloc[0])
    with pytest.raises(ModelBundleNotFoundError, match="No trained model bundle"):
        adapter.score_and_explain(str(train_dyn["txId"].iloc[0]), "elliptic_full_causal")


def test_elliptic_adapter_rejects_orphan_edge_referencing_unknown_txid(tmp_path: Path) -> None:
    raw_el_dir = tmp_path / "raw" / "elliptic_orphan"
    paths_raw = generate_elliptic_fixture(raw_el_dir, seed=21, num_nodes=25)

    edges_df = pd.read_csv(paths_raw["edgelist"], dtype=str)
    orphan_row = pd.DataFrame([{"txId1": edges_df.iloc[0]["txId1"], "txId2": "99999999"}])
    pd.concat([edges_df, orphan_row], ignore_index=True).to_csv(paths_raw["edgelist"], index=False)

    adapter = EllipticAdapter(
        settings=Settings(_env_file=None, project_root=Path(__file__).resolve().parents[2]),
        elliptic_dir=raw_el_dir,
        processed_dir=tmp_path / "processed" / "elliptic_orphan",
        db_path=tmp_path / "db" / "aml.db",
    )
    with pytest.raises(DatasetIntegrityError, match="references unknown txId"):
        adapter.build_temporal_splits()
