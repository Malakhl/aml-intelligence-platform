"""Phase 02 unit tests for PaySimAdapter chunked ingestion, record_id identity, and label isolation."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq
import pytest

from core.config import Settings
from core.exceptions import ConfigurationError, DatasetIntegrityError, ModelBundleNotFoundError
from datasets.acquisition import compute_file_sha256
from datasets.paysim_adapter import (
    PAYSIM_FORBIDDEN_SPLIT_COLUMNS,
    PaySimAdapter,
    batch_compute_paysim_record_ids,
)
from domain.contracts import compute_paysim_record_id
from domain.enums import DataSplit, DatasetId, GraphOntology
from generate_fixtures import generate_paysim_fixture
from storage.repositories import DatasetRegistryRepository, EvaluationLabelRepository


def test_paysim_adapter_chunked_splits_record_id_and_label_isolation(tmp_path: Path) -> None:
    raw_ps_dir = tmp_path / "raw" / "paysim"
    processed_ps_dir = tmp_path / "processed" / "paysim"
    db_path = tmp_path / "db" / "aml_ops.db"

    csv_path = generate_paysim_fixture(raw_ps_dir, seed=42, num_rows=120)
    expected_sha256 = compute_file_sha256(csv_path)

    settings = Settings(_env_file=None, project_root=Path(__file__).resolve().parents[2])
    adapter = PaySimAdapter(
        settings=settings,
        paysim_dir=raw_ps_dir,
        processed_dir=processed_ps_dir,
        db_path=db_path,
        filename=csv_path.name,
    )

    assert adapter.dataset_id == DatasetId.PAYSIM
    assert adapter.graph_ontology == GraphOntology.ACCOUNT_TRANSFER_NETWORK

    # Use tiny chunk size (17 rows) to exercise chunked streaming ParquetWriter
    paths = adapter.build_temporal_splits(chunk_size=17)

    train_df = pd.read_parquet(paths["train"])
    val_df = pd.read_parquet(paths["val"])
    test_df = pd.read_parquet(paths["test"])
    labels_df = pd.read_parquet(paths["labels_metadata"])

    assert len(train_df) > 0 and len(val_df) > 0 and len(test_df) > 0
    assert len(train_df) + len(val_df) + len(test_df) == 120
    assert (train_df["step"] <= 450).all()
    assert ((val_df["step"] >= 451) & (val_df["step"] <= 590)).all()
    assert (test_df["step"] >= 591).all()

    # Strict label isolation: split Parquets must NEVER carry isFraud, isFlaggedFraud, or proxy_ground_truth
    for split_df in (train_df, val_df, test_df):
        for forbidden in PAYSIM_FORBIDDEN_SPLIT_COLUMNS:
            assert forbidden not in split_df.columns

    # Bit-for-bit record_id parity against contracts.compute_paysim_record_id on every raw row
    raw_df = pd.read_csv(csv_path)
    expected_ids = [
        compute_paysim_record_id(expected_sha256, idx, row.to_dict())
        for idx, (_, row) in enumerate(raw_df.iterrows())
    ]
    assert batch_compute_paysim_record_ids(raw_df, expected_sha256, 0) == expected_ids

    combined_splits = pd.concat([train_df, val_df, test_df], ignore_index=True).sort_values(
        "source_row_index"
    )
    assert combined_splits["source_row_index"].tolist() == list(range(120))
    assert combined_splits["record_id"].tolist() == expected_ids
    assert (combined_splits["file_sha256"] == expected_sha256).all()

    # Isolated labels_metadata stores all labels and rule flags cleanly
    assert len(labels_df) == 120
    assert labels_df.sort_values("source_row_index")["isFraud"].tolist() == raw_df["isFraud"].tolist()
    assert (
        labels_df.sort_values("source_row_index")["isFlaggedFraud"].tolist()
        == raw_df["isFlaggedFraud"].tolist()
    )
    assert set(labels_df["proxy_ground_truth"].unique()).issubset({"0", "1"})


def test_paysim_adapter_sync_sqlite_and_registry(tmp_path: Path) -> None:
    raw_ps_dir = tmp_path / "raw" / "paysim"
    processed_ps_dir = tmp_path / "processed" / "paysim"
    db_path = tmp_path / "db" / "aml_ops.db"

    csv_path = generate_paysim_fixture(raw_ps_dir, seed=99, num_rows=60)
    file_sha256 = compute_file_sha256(csv_path)

    settings = Settings(_env_file=None, project_root=Path(__file__).resolve().parents[2])
    adapter = PaySimAdapter(
        settings=settings,
        paysim_dir=raw_ps_dir,
        processed_dir=processed_ps_dir,
        db_path=db_path,
        filename=csv_path.name,
    )
    adapter.build_temporal_splits(chunk_size=25)
    sync_res = adapter.sync_sqlite(db_path=db_path, batch_size=20)
    assert sync_res["inserted_labels"] == 60
    assert sync_res["file_sha256"] == file_sha256

    reg = DatasetRegistryRepository(db_path).get_dataset(DatasetId.PAYSIM)
    assert reg is not None
    assert reg["file_sha256"] == file_sha256
    assert reg["file_checksums"] == {"paysim_csv": file_sha256}
    assert reg["raw_record_count"] == 60
    assert reg["train_cutoff"] == 450
    assert reg["val_cutoff"] == 590

    counts_by_split = EvaluationLabelRepository(db_path).count_by_split_and_label(DatasetId.PAYSIM)
    total_eval = sum(sum(lbl_map.values()) for lbl_map in counts_by_split.values())
    assert total_eval == 60

    train_labels = EvaluationLabelRepository(db_path).get_labels_by_split(
        DatasetId.PAYSIM, DataSplit.TRAIN
    )
    train_parquet = pq.read_table(str(processed_ps_dir / "splits" / "train.parquet")).to_pandas()
    assert set(train_labels.keys()) == set(train_parquet["record_id"])


def test_paysim_adapter_validation_errors_and_deferred_methods(tmp_path: Path) -> None:
    raw_ps_dir = tmp_path / "raw" / "paysim"
    csv_path = generate_paysim_fixture(raw_ps_dir, seed=7, num_rows=20)
    settings = Settings(
        _env_file=None,
        project_root=Path(__file__).resolve().parents[2],
        paysim_expected_sha256="f" * 64,
    )
    adapter = PaySimAdapter(
        settings=settings,
        paysim_dir=raw_ps_dir,
        processed_dir=tmp_path / "processed" / "paysim",
        db_path=tmp_path / "db" / "aml.db",
        filename=csv_path.name,
    )
    with pytest.raises(DatasetIntegrityError, match="SHA-256 mismatch"):
        adapter.build_temporal_splits()

    bad_cfg = {
        "paysim": {
            **adapter.paysim_cfg,
            "splits": {"train_end_step": 450, "val_end_step": 590, "test_start_step": 595},
        }
    }
    with pytest.raises(ConfigurationError, match="test_start_step"):
        PaySimAdapter(
            settings=Settings(_env_file=None, project_root=Path(__file__).resolve().parents[2]),
            datasets_cfg=bad_cfg,
            paysim_dir=raw_ps_dir,
        )

    valid_adapter = PaySimAdapter(
        settings=Settings(_env_file=None, project_root=Path(__file__).resolve().parents[2]),
        paysim_dir=raw_ps_dir,
        processed_dir=tmp_path / "processed" / "ps_deferred",
        filename=csv_path.name,
        artifacts_dir=tmp_path / "artifacts",
    )
    split_map = valid_adapter.build_temporal_splits()
    sample_rid = pd.read_parquet(split_map["test"])["record_id"].iloc[0]
    subgraph = valid_adapter.extract_subgraph(sample_rid, hops=2, max_nodes=60)
    assert subgraph.focal_record_id == sample_rid
    with pytest.raises(ModelBundleNotFoundError, match="No trained model bundle"):
        valid_adapter.score_and_explain(sample_rid, "paysim_pre_tx_causal")


def test_paysim_adapter_preserves_unsorted_csv_row_index_zero_before_splitting(tmp_path: Path) -> None:
    raw_ps_dir = tmp_path / "raw" / "paysim_unsorted"
    proc_ps_dir = tmp_path / "processed" / "paysim_unsorted"
    raw_ps_dir.mkdir(parents=True)

    unsorted_csv = raw_ps_dir / "unsorted.csv"
    df_raw = pd.DataFrame(
        [
            {
                "step": 700,
                "type": "TRANSFER",
                "amount": 500.0,
                "nameOrig": "C100",
                "oldbalanceOrg": 1000.0,
                "newbalanceOrig": 500.0,
                "nameDest": "C200",
                "oldbalanceDest": 0.0,
                "newbalanceDest": 500.0,
                "isFraud": 1,
                "isFlaggedFraud": 0,
            },
            {
                "step": 500,
                "type": "CASH_OUT",
                "amount": 250.0,
                "nameOrig": "C101",
                "oldbalanceOrg": 500.0,
                "newbalanceOrig": 250.0,
                "nameDest": "C201",
                "oldbalanceDest": 0.0,
                "newbalanceDest": 250.0,
                "isFraud": 0,
                "isFlaggedFraud": 0,
            },
            {
                "step": 5,
                "type": "PAYMENT",
                "amount": 100.0,
                "nameOrig": "C102",
                "oldbalanceOrg": 200.0,
                "newbalanceOrig": 100.0,
                "nameDest": "M300",
                "oldbalanceDest": 0.0,
                "newbalanceDest": 0.0,
                "isFraud": 0,
                "isFlaggedFraud": 0,
            },
        ]
    )
    df_raw.to_csv(unsorted_csv, index=False)
    file_sha256 = compute_file_sha256(unsorted_csv)

    adapter = PaySimAdapter(
        settings=Settings(_env_file=None, project_root=Path(__file__).resolve().parents[2]),
        paysim_dir=raw_ps_dir,
        processed_dir=proc_ps_dir,
        filename="unsorted.csv",
    )
    paths = adapter.build_temporal_splits(chunk_size=2)

    test_df = pd.read_parquet(paths["test"])
    val_df = pd.read_parquet(paths["val"])
    train_df = pd.read_parquet(paths["train"])

    # Row 0 after CSV header (step=700) must keep source_row_index=0 even after split routing
    assert test_df["source_row_index"].tolist() == [0]
    assert test_df["record_id"].iloc[0] == compute_paysim_record_id(file_sha256, 0, df_raw.iloc[0].to_dict())
    assert val_df["source_row_index"].tolist() == [1]
    assert train_df["source_row_index"].tolist() == [2]
