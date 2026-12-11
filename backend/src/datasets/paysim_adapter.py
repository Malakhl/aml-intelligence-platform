"""PaySim dataset ingestion adapter: chunked streaming, record_id generation, and chronological splits."""

from __future__ import annotations

import csv
import hashlib
import math
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq
import pandas as pd

from core.config import Settings, get_settings
from core.exceptions import DatasetIntegrityError
from core.logging import get_logger
from datasets._split_utils import (
    assert_columns_absent,
    assign_split_labels,
    validate_split_cutoffs,
    write_manifest_json,
)
from datasets.acquisition import (
    resolve_paysim_csv,
    validate_paysim_chunk,
    verify_optional_checksum,
    verify_paysim_dataset,
)
from domain.adapters import BaseDatasetAdapter
from domain.contracts import (
    PAYSIM_RAW_COLUMNS,
    CanonicalRiskAssessment,
    GraphSubgraphPayload,
    compute_paysim_record_id,
)
from domain.enums import DatasetId, GraphOntology
from graph.networkx_builder import extract_paysim_subgraph_from_splits
from storage.repositories import (
    AuditLogRepository,
    DatasetRegistryRecord,
    DatasetRegistryRepository,
    EvaluationLabelRepository,
)
from storage.sqlite_db import initialize_database

logger = get_logger(__name__)

PAYSIM_SPLIT_COLUMNS: tuple[str, ...] = (
    "record_id",
    "source_row_index",
    "file_sha256",
    "step",
    "type",
    "amount",
    "nameOrig",
    "oldbalanceOrg",
    "newbalanceOrig",
    "nameDest",
    "oldbalanceDest",
    "newbalanceDest",
)

PAYSIM_FORBIDDEN_SPLIT_COLUMNS: tuple[str, ...] = (
    "isFraud",
    "isFlaggedFraud",
    "proxy_ground_truth",
)

_PAYSIM_SPLIT_PA_SCHEMA = pa.schema(
    [
        pa.field("record_id", pa.string()),
        pa.field("source_row_index", pa.int64()),
        pa.field("file_sha256", pa.string()),
        pa.field("step", pa.int64()),
        pa.field("type", pa.string()),
        pa.field("amount", pa.float64()),
        pa.field("nameOrig", pa.string()),
        pa.field("oldbalanceOrg", pa.float64()),
        pa.field("newbalanceOrig", pa.float64()),
        pa.field("nameDest", pa.string()),
        pa.field("oldbalanceDest", pa.float64()),
        pa.field("newbalanceDest", pa.float64()),
    ]
)

_PAYSIM_LABELS_PA_SCHEMA = pa.schema(
    [
        pa.field("record_id", pa.string()),
        pa.field("source_row_index", pa.int64()),
        pa.field("file_sha256", pa.string()),
        pa.field("step", pa.int64()),
        pa.field("split", pa.string()),
        pa.field("isFraud", pa.int64()),
        pa.field("isFlaggedFraud", pa.int64()),
        pa.field("proxy_ground_truth", pa.string()),
    ]
)


def batch_compute_paysim_record_ids(
    chunk: pd.DataFrame,
    file_sha256: str,
    start_row_index: int,
) -> list[str]:
    """Compute cryptographically collision-resistant `record_id` values matching `compute_paysim_record_id`."""
    if start_row_index < 0:
        raise DatasetIntegrityError(f"start_row_index must be >= 0, got {start_row_index}.")
    prefix = f"ps_{file_sha256}_"

    steps = chunk["step"].tolist()
    tx_types = chunk["type"].tolist()
    amounts = chunk["amount"].tolist()
    origs = chunk["nameOrig"].tolist()
    old_origs = chunk["oldbalanceOrg"].tolist()
    new_origs = chunk["newbalanceOrig"].tolist()
    dests = chunk["nameDest"].tolist()
    old_dests = chunk["oldbalanceDest"].tolist()
    new_dests = chunk["newbalanceDest"].tolist()
    frauds = chunk["isFraud"].tolist()
    flaggeds = chunk["isFlaggedFraud"].tolist()

    record_ids: list[str] = []
    for offset, (
        step,
        tx_type,
        amount,
        orig,
        old_o,
        new_o,
        dest,
        old_d,
        new_d,
        is_f,
        is_fl,
    ) in enumerate(
        zip(
            steps,
            tx_types,
            amounts,
            origs,
            old_origs,
            new_origs,
            dests,
            old_dests,
            new_dests,
            frauds,
            flaggeds,
        )
    ):
        row_idx = start_row_index + offset
        f_amt = float(amount)
        f_oo = float(old_o)
        f_no = float(new_o)
        f_od = float(old_d)
        f_nd = float(new_d)
        if not (
            math.isfinite(f_amt)
            and math.isfinite(f_oo)
            and math.isfinite(f_no)
            and math.isfinite(f_od)
            and math.isfinite(f_nd)
        ):
            raise DatasetIntegrityError(f"Non-finite numeric value at raw PaySim row {row_idx}.")
        canonical = (
            f"{int(step)}|{str(tx_type).strip()}|{f_amt:.6f}|"
            f"{str(orig).strip()}|{f_oo:.6f}|{f_no:.6f}|"
            f"{str(dest).strip()}|{f_od:.6f}|{f_nd:.6f}|"
            f"{int(is_f)}|{int(is_fl)}"
        )
        row_digest16 = hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]
        record_ids.append(f"{prefix}{row_idx:07d}_{row_digest16}")

    return record_ids


class PaySimAdapter(BaseDatasetAdapter):
    """PaySim adapter enforcing chunked ingestion, full provenance, and strict label isolation."""

    dataset_id = DatasetId.PAYSIM
    graph_ontology = GraphOntology.ACCOUNT_TRANSFER_NETWORK

    def __init__(
        self,
        settings: Settings | None = None,
        datasets_cfg: dict[str, Any] | None = None,
        paysim_dir: Path | None = None,
        processed_dir: Path | None = None,
        db_path: Path | None = None,
        filename: str | None = None,
        artifacts_dir: Path | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.datasets_cfg = datasets_cfg or self.settings.load_yaml_config("datasets.yaml")
        self.paysim_cfg: dict[str, Any] = self.datasets_cfg["paysim"]
        self.paysim_dir = paysim_dir or (self.settings.resolve_path(self.settings.data_raw_dir) / "paysim")
        self.processed_dir = processed_dir or (
            self.settings.resolve_path(self.settings.data_processed_dir) / "paysim"
        )
        self.db_path = db_path or self.settings.resolve_path(self.settings.sqlite_db_path)
        self.artifacts_dir = artifacts_dir or self.settings.resolve_path(self.settings.data_artifacts_dir)
        self.filename = filename if filename is not None else self.settings.paysim_raw_filename

        splits_cfg = self.paysim_cfg["splits"]
        self.train_end_step = int(splits_cfg["train_end_step"])
        self.val_end_step = int(splits_cfg["val_end_step"])
        self.test_start_step = int(splits_cfg["test_start_step"])
        validate_split_cutoffs(
            "paysim",
            train_end_step=self.train_end_step,
            val_end_step=self.val_end_step,
            test_start_step=self.test_start_step,
        )

    def _expected_sha256(self) -> str | None:
        return self.settings.paysim_expected_sha256 or self.paysim_cfg.get("expected_sha256")

    def validate_raw_files(self) -> dict[str, int | bool | str]:
        """Verify raw PaySim CSV existence, header schema, value bounds, and optional SHA-256."""
        report = verify_paysim_dataset(
            paysim_dir=self.paysim_dir,
            filename=self.filename,
            expected_sha256=self._expected_sha256(),
        )
        return report.model_dump()

    def build_temporal_splits(self, chunk_size: int = 250_000) -> dict[str, str]:
        """Stream PaySim raw CSV into isolated Parquet chronological splits and label metadata."""
        csv_path = resolve_paysim_csv(self.paysim_dir, filename=self.filename)
        if csv_path.stat().st_size == 0:
            raise DatasetIntegrityError(f"PaySim CSV file is empty: {csv_path}")

        with csv_path.open("r", encoding="utf-8", newline="") as handle:
            reader = csv.reader(handle)
            try:
                header = next(reader)
            except StopIteration as exc:
                raise DatasetIntegrityError(f"PaySim CSV has no header: {csv_path}") from exc
        if tuple(header) != PAYSIM_RAW_COLUMNS:
            raise DatasetIntegrityError(
                f"PaySim header mismatch. Expected {list(PAYSIM_RAW_COLUMNS)}, got {header}."
            )

        file_sha256, checksum_verified = verify_optional_checksum(csv_path, self._expected_sha256())

        splits_dir = self.processed_dir / "splits"
        splits_dir.mkdir(parents=True, exist_ok=True)
        train_path = splits_dir / "train.parquet"
        val_path = splits_dir / "val.parquet"
        test_path = splits_dir / "test.parquet"
        labels_path = self.processed_dir / "labels_metadata.parquet"
        manifest_path = self.processed_dir / "ingest_manifest.json"

        split_paths = {"train": train_path, "val": val_path, "test": test_path}
        split_writers: dict[str, pq.ParquetWriter] = {}
        labels_writer: pq.ParquetWriter | None = None

        row_offset = 0
        split_counts = {"train": 0, "val": 0, "test": 0}
        fraud_counts = {"train": 0, "val": 0, "test": 0}
        flagged_counts = {"train": 0, "val": 0, "test": 0}
        min_step: int | None = None
        max_step: int | None = None
        first_record_id: str | None = None
        expected_row_offset = 0

        try:
            for split_name, path in split_paths.items():
                split_writers[split_name] = pq.ParquetWriter(
                    str(path), _PAYSIM_SPLIT_PA_SCHEMA, compression="snappy"
                )
            labels_writer = pq.ParquetWriter(
                str(labels_path), _PAYSIM_LABELS_PA_SCHEMA, compression="snappy"
            )

            for chunk in pd.read_csv(csv_path, chunksize=chunk_size):
                if chunk.empty:
                    continue
                validate_paysim_chunk(chunk)

                if row_offset != expected_row_offset:
                    raise DatasetIntegrityError(
                        f"Non-contiguous source_row_index offset: expected {expected_row_offset}, got {row_offset}."
                    )

                chunk_len = len(chunk)
                row_indices = list(range(row_offset, row_offset + chunk_len))
                record_ids = batch_compute_paysim_record_ids(chunk, file_sha256, row_offset)

                if len(set(record_ids)) != chunk_len:
                    raise DatasetIntegrityError(
                        "Duplicate PaySim record_id detected within chunk during ingestion."
                    )

                if first_record_id is None:
                    expected_first = compute_paysim_record_id(
                        file_sha256=file_sha256,
                        source_row_index=0,
                        raw_row=chunk.iloc[0].to_dict(),
                    )
                    if record_ids[0] != expected_first:
                        raise DatasetIntegrityError(
                            "Internal PaySim record_id mismatch against canonical serializer."
                        )
                    first_record_id = expected_first

                expected_row_offset += chunk_len

                split_series = assign_split_labels(
                    chunk["step"],
                    train_end_step=self.train_end_step,
                    val_end_step=self.val_end_step,
                )

                enriched_chunk = chunk.copy()
                enriched_chunk["record_id"] = record_ids
                enriched_chunk["source_row_index"] = row_indices
                enriched_chunk["file_sha256"] = file_sha256
                enriched_chunk["step"] = enriched_chunk["step"].astype("int64")
                enriched_chunk["isFraud"] = enriched_chunk["isFraud"].astype("int64")
                enriched_chunk["isFlaggedFraud"] = enriched_chunk["isFlaggedFraud"].astype("int64")

                # Enforce absolute ground-truth isolation before writing split Parquets
                split_frame_all = enriched_chunk[list(PAYSIM_SPLIT_COLUMNS)]
                assert_columns_absent(
                    split_frame_all.columns,
                    PAYSIM_FORBIDDEN_SPLIT_COLUMNS,
                    context="PaySim split Parquet output",
                )

                for split_name in ("train", "val", "test"):
                    mask = split_series == split_name
                    if not mask.any():
                        continue
                    sub_split = split_frame_all.loc[mask]
                    split_table = pa.Table.from_pandas(
                        sub_split, schema=_PAYSIM_SPLIT_PA_SCHEMA, preserve_index=False
                    )
                    split_writers[split_name].write_table(split_table)

                    cnt = int(mask.sum())
                    split_counts[split_name] += cnt
                    fraud_counts[split_name] += int((enriched_chunk.loc[mask, "isFraud"] == 1).sum())
                    flagged_counts[split_name] += int(
                        (enriched_chunk.loc[mask, "isFlaggedFraud"] == 1).sum()
                    )

                labels_df = pd.DataFrame(
                    {
                        "record_id": enriched_chunk["record_id"],
                        "source_row_index": enriched_chunk["source_row_index"],
                        "file_sha256": enriched_chunk["file_sha256"],
                        "step": enriched_chunk["step"],
                        "split": split_series.astype(str),
                        "isFraud": enriched_chunk["isFraud"],
                        "isFlaggedFraud": enriched_chunk["isFlaggedFraud"],
                        "proxy_ground_truth": enriched_chunk["isFraud"].map({0: "0", 1: "1"}),
                    }
                )
                labels_table = pa.Table.from_pandas(
                    labels_df, schema=_PAYSIM_LABELS_PA_SCHEMA, preserve_index=False
                )
                labels_writer.write_table(labels_table)

                c_min = int(enriched_chunk["step"].min())
                c_max = int(enriched_chunk["step"].max())
                min_step = c_min if min_step is None else min(min_step, c_min)
                max_step = c_max if max_step is None else max(max_step, c_max)
                row_offset += chunk_len
        finally:
            for writer in split_writers.values():
                writer.close()
            if labels_writer is not None:
                labels_writer.close()

        if row_offset == 0 or first_record_id is None:
            raise DatasetIntegrityError(f"PaySim CSV contains zero data rows: {csv_path}")

        manifest = {
            "dataset_id": DatasetId.PAYSIM.value,
            "graph_ontology": GraphOntology.ACCOUNT_TRANSFER_NETWORK.value,
            "file_path": str(csv_path),
            "file_sha256": file_sha256,
            "file_checksums": {"paysim_csv": file_sha256},
            "checksum_verified": checksum_verified,
            "raw_record_count": row_offset,
            "first_record_id": first_record_id,
            "min_step": min_step,
            "max_step": max_step,
            "train_end_step": self.train_end_step,
            "val_end_step": self.val_end_step,
            "test_start_step": self.test_start_step,
            "split_counts": split_counts,
            "fraud_counts": fraud_counts,
            "flagged_fraud_counts": flagged_counts,
            "proxy_caveat": str(self.paysim_cfg["label_semantics_disclaimer"]).strip(),
        }
        write_manifest_json(manifest_path, manifest)

        logger.info(
            "PaySim splits and isolated label metadata persisted",
            extra={
                "extra_fields": {
                    "raw_record_count": row_offset,
                    "split_counts": split_counts,
                    "file_sha256": file_sha256,
                }
            },
        )
        return {
            "train": str(train_path),
            "val": str(val_path),
            "test": str(test_path),
            "labels_metadata": str(labels_path),
            "manifest": str(manifest_path),
        }

    def sync_sqlite(
        self,
        db_path: Path | None = None,
        batch_size: int = 50_000,
    ) -> dict[str, Any]:
        """Stream isolated labels from Parquet into SQLite `evaluation_labels` & register provenance."""
        target_db = db_path or self.db_path
        manifest_path = self.processed_dir / "ingest_manifest.json"
        labels_path = self.processed_dir / "labels_metadata.parquet"
        if not manifest_path.is_file() or not labels_path.is_file():
            raise DatasetIntegrityError(
                "PaySim splits/labels_metadata.parquet not found; call `build_temporal_splits()` first."
            )

        import json

        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        initialize_database(target_db)

        def _iter_label_rows() -> Iterator[tuple[str, str, str, str]]:
            pq_file = pq.ParquetFile(str(labels_path))
            for batch in pq_file.iter_batches(
                batch_size=batch_size,
                columns=["record_id", "split", "proxy_ground_truth"],
            ):
                cols = batch.to_pydict()
                for rid, split_val, truth in zip(
                    cols["record_id"],
                    cols["split"],
                    cols["proxy_ground_truth"],
                ):
                    yield (rid, split_val, truth, "paysim_isFraud")

        eval_repo = EvaluationLabelRepository(target_db)
        inserted_labels = eval_repo.replace_dataset_labels(
            DatasetId.PAYSIM,
            _iter_label_rows(),
            batch_size=batch_size,
        )

        registry_repo = DatasetRegistryRepository(target_db)
        registry_repo.upsert_dataset(
            DatasetRegistryRecord(
                dataset_id=DatasetId.PAYSIM,
                graph_ontology=GraphOntology.ACCOUNT_TRANSFER_NETWORK,
                file_sha256=manifest["file_sha256"],
                file_checksums=manifest["file_checksums"],
                raw_record_count=int(manifest["raw_record_count"]),
                train_cutoff=int(manifest["train_end_step"]),
                val_cutoff=int(manifest["val_end_step"]),
                proxy_caveat=manifest["proxy_caveat"],
            )
        )

        AuditLogRepository(target_db).log_event(
            actor="system",
            action="dataset_ingested",
            dataset_id=DatasetId.PAYSIM,
            details={
                "raw_record_count": manifest["raw_record_count"],
                "inserted_labels": inserted_labels,
                "split_counts": manifest["split_counts"],
                "file_sha256": manifest["file_sha256"],
            },
        )
        return {
            "dataset_id": DatasetId.PAYSIM.value,
            "inserted_labels": inserted_labels,
            "file_sha256": manifest["file_sha256"],
        }

    def extract_subgraph(
        self,
        record_id: str,
        hops: int = 2,
        max_nodes: int = 120,
    ) -> GraphSubgraphPayload:
        """Extract bounded prior-step `[t - W, t - 1]` PaySim ego subgraph plus focal edge."""
        windows = self.paysim_cfg.get("causal_windows_hours", [72])
        lookback = int(max(windows)) if windows else 72
        return extract_paysim_subgraph_from_splits(
            processed_paysim_dir=self.processed_dir,
            record_id=record_id,
            hops=hops,
            max_nodes=max_nodes,
            lookback_hours=lookback,
        )

    def score_and_explain(
        self,
        record_id: str,
        feature_track: str = "paysim_pre_tx_causal",
        *,
        run_id: str | None = None,
        hops: int = 2,
        max_nodes: int = 120,
        top_k: int = 10,
    ) -> CanonicalRiskAssessment:
        """Compute calibrated risk score, local SHAP attributions, and bounded causal subgraph."""
        from ml.scoring import score_single_record_to_assessment

        return score_single_record_to_assessment(
            DatasetId.PAYSIM,
            record_id,
            feature_track,
            processed_dataset_dir=self.processed_dir,
            extract_subgraph_fn=lambda rid, h, m: self.extract_subgraph(rid, hops=h, max_nodes=m),  # type: ignore[arg-type]
            artifacts_dir=self.artifacts_dir,
            run_id=run_id,
            hops=hops,
            max_nodes=max_nodes,
            top_k=top_k,
            settings=self.settings,
        )
