"""Elliptic Bitcoin dataset ingestion adapter: dynamic schema, duplicate-edge fail-fast, and label isolation."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pandas as pd

from core.config import Settings, get_settings
from core.exceptions import DataLeakageError, DatasetIntegrityError
from core.logging import get_logger
from datasets._split_utils import (
    assert_columns_absent,
    assign_split_labels,
    validate_split_cutoffs,
    write_manifest_json,
)
from datasets.acquisition import ELLIPTIC_REQUIRED_FILES, verify_elliptic_dataset
from domain.adapters import BaseDatasetAdapter
from domain.contracts import CanonicalRiskAssessment, GraphSubgraphPayload, format_elliptic_edge_id
from domain.enums import DatasetId, GraphOntology
from graph.networkx_builder import extract_elliptic_subgraph_from_splits
from storage.repositories import (
    AuditLogRepository,
    DatasetRegistryRecord,
    DatasetRegistryRepository,
    EvaluationLabelRepository,
)
from storage.sqlite_db import initialize_database

logger = get_logger(__name__)

ELLIPTIC_CLASS_MAP: dict[str, str] = {
    "1": "illicit",
    "2": "licit",
    "unknown": "unknown",
}

ELLIPTIC_FORBIDDEN_SPLIT_COLUMNS: tuple[str, ...] = (
    "class",
    "raw_class",
    "proxy_ground_truth",
)


def compute_elliptic_manifest_sha256(file_sha256s: dict[str, str]) -> str:
    """Compute a deterministic 64-hex manifest SHA-256 over Elliptic's 3 raw CSV checksums."""
    payload = json.dumps(file_sha256s, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


class EllipticAdapter(BaseDatasetAdapter):
    """Elliptic adapter preserving `unknown` topology and isolating evaluation labels."""

    dataset_id = DatasetId.ELLIPTIC
    graph_ontology = GraphOntology.TRANSACTION_DEPENDENCY_GRAPH

    def __init__(
        self,
        settings: Settings | None = None,
        datasets_cfg: dict[str, Any] | None = None,
        elliptic_dir: Path | None = None,
        processed_dir: Path | None = None,
        db_path: Path | None = None,
        artifacts_dir: Path | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.datasets_cfg = datasets_cfg or self.settings.load_yaml_config("datasets.yaml")
        self.elliptic_cfg: dict[str, Any] = self.datasets_cfg["elliptic"]
        self.elliptic_dir = elliptic_dir or (
            self.settings.resolve_path(self.settings.data_raw_dir) / "elliptic"
        )
        self.processed_dir = processed_dir or (
            self.settings.resolve_path(self.settings.data_processed_dir) / "elliptic"
        )
        self.db_path = db_path or self.settings.resolve_path(self.settings.sqlite_db_path)
        self.artifacts_dir = artifacts_dir or self.settings.resolve_path(self.settings.data_artifacts_dir)

        splits_cfg = self.elliptic_cfg["splits"]
        self.train_end_step = int(splits_cfg["train_end_step"])
        self.val_end_step = int(splits_cfg["val_end_step"])
        self.test_start_step = int(splits_cfg["test_start_step"])
        validate_split_cutoffs(
            "elliptic",
            train_end_step=self.train_end_step,
            val_end_step=self.val_end_step,
            test_start_step=self.test_start_step,
        )

    def _expected_checksums(self) -> dict[str, str | None]:
        cfg_hashes = self.elliptic_cfg.get("expected_sha256", {}) or {}
        return {
            "features": self.settings.elliptic_features_expected_sha256 or cfg_hashes.get("features"),
            "classes": self.settings.elliptic_classes_expected_sha256 or cfg_hashes.get("classes"),
            "edgelist": self.settings.elliptic_edgelist_expected_sha256 or cfg_hashes.get("edgelist"),
        }

    def validate_raw_files(self, require_canonical_167_cols: bool = True) -> dict[str, Any]:
        """Dynamically inspect and validate raw Elliptic CSVs, cross-file alignment, and edges."""
        report = verify_elliptic_dataset(
            elliptic_dir=self.elliptic_dir,
            expected_checksums=self._expected_checksums(),
            require_canonical_167_cols=require_canonical_167_cols,
        )
        return report.model_dump()

    def build_temporal_splits(self, require_canonical_167_cols: bool = True) -> dict[str, str]:
        """Validate raw Elliptic files and persist chronological splits, edges, and isolated labels."""
        report = verify_elliptic_dataset(
            elliptic_dir=self.elliptic_dir,
            expected_checksums=self._expected_checksums(),
            require_canonical_167_cols=require_canonical_167_cols,
        )

        features_path = self.elliptic_dir / ELLIPTIC_REQUIRED_FILES["features"]
        classes_path = self.elliptic_dir / ELLIPTIC_REQUIRED_FILES["classes"]
        edgelist_path = self.elliptic_dir / ELLIPTIC_REQUIRED_FILES["edgelist"]

        features_df = pd.read_csv(features_path, header=None)
        col_names = ["txId", "time_step", *(f"feat_{idx}" for idx in range(2, report.observed_column_count))]
        features_df.columns = col_names
        features_df["txId"] = features_df["txId"].astype(str).str.strip()
        features_df["time_step"] = features_df["time_step"].astype("int64")
        for feat_col in col_names[2:]:
            features_df[feat_col] = features_df[feat_col].astype("float64")

        classes_df = pd.read_csv(classes_path, dtype=str)
        classes_df["txId"] = classes_df["txId"].str.strip()
        classes_df["class"] = classes_df["class"].str.strip()

        edges_df = pd.read_csv(edgelist_path, dtype=str)
        edges_df["source_tx_id"] = edges_df["txId1"].str.strip()
        edges_df["target_tx_id"] = edges_df["txId2"].str.strip()

        # Assign unique edge_id and enforce fail-fast uniqueness on directed edges
        edges_df["edge_id"] = [
            format_elliptic_edge_id(src, dst)
            for src, dst in zip(edges_df["source_tx_id"].tolist(), edges_df["target_tx_id"].tolist())
        ]
        if not edges_df["edge_id"].is_unique:
            raise DatasetIntegrityError(
                "Duplicate directed Elliptic edge detected in edgelist; rejected under fail-fast policy."
            )

        tx_step_map = dict(
            zip(features_df["txId"].tolist(), features_df["time_step"].astype(int).tolist())
        )
        edges_df["source_time_step"] = edges_df["source_tx_id"].map(tx_step_map).astype("int64")
        edges_df["target_time_step"] = edges_df["target_tx_id"].map(tx_step_map).astype("int64")
        edges_df["is_cross_step"] = edges_df["source_time_step"] != edges_df["target_time_step"]
        edges_out = edges_df[
            [
                "edge_id",
                "source_tx_id",
                "target_tx_id",
                "source_time_step",
                "target_time_step",
                "is_cross_step",
            ]
        ]

        split_series = assign_split_labels(
            features_df["time_step"],
            train_end_step=self.train_end_step,
            val_end_step=self.val_end_step,
        )

        # Enforce zero ground-truth columns inside node split Parquets while retaining all `unknown` nodes
        assert_columns_absent(
            features_df.columns,
            ELLIPTIC_FORBIDDEN_SPLIT_COLUMNS,
            context="Elliptic split Parquet output",
        )

        splits_dir = self.processed_dir / "splits"
        splits_dir.mkdir(parents=True, exist_ok=True)
        train_path = splits_dir / "train.parquet"
        val_path = splits_dir / "val.parquet"
        test_path = splits_dir / "test.parquet"
        edges_path = self.processed_dir / "edges.parquet"
        labels_path = self.processed_dir / "labels_metadata.parquet"
        manifest_path = self.processed_dir / "ingest_manifest.json"

        split_counts: dict[str, int] = {}
        for split_name, target_path in (("train", train_path), ("val", val_path), ("test", test_path)):
            sub_df = features_df.loc[split_series == split_name].reset_index(drop=True)
            sub_df.to_parquet(target_path, index=False)
            split_counts[split_name] = int(len(sub_df))

        edges_out.to_parquet(edges_path, index=False)

        tx_split_map = dict(zip(features_df["txId"].tolist(), split_series.tolist()))
        labels_df = classes_df.rename(columns={"class": "raw_class"}).copy()
        labels_df["record_id"] = labels_df["txId"]
        labels_df["time_step"] = labels_df["txId"].map(tx_step_map).astype("int64")
        labels_df["split"] = labels_df["txId"].map(tx_split_map)
        labels_df["proxy_ground_truth"] = labels_df["raw_class"].map(ELLIPTIC_CLASS_MAP)

        if labels_df["proxy_ground_truth"].isna().any():
            raise DatasetIntegrityError("Unexpected class encountered while mapping Elliptic labels.")

        # Explicit anti-leakage check: 'unknown' rows must remain 'unknown', never 'licit'
        unknown_raw_mask = labels_df["raw_class"] == "unknown"
        if not (labels_df.loc[unknown_raw_mask, "proxy_ground_truth"] == "unknown").all():
            raise DataLeakageError("Elliptic 'unknown' nodes must never be converted to 'licit'.")

        labels_out = labels_df[
            ["record_id", "txId", "time_step", "split", "raw_class", "proxy_ground_truth"]
        ]
        labels_out.to_parquet(labels_path, index=False)

        manifest_sha256 = compute_elliptic_manifest_sha256(report.file_sha256s)
        manifest = {
            "dataset_id": DatasetId.ELLIPTIC.value,
            "graph_ontology": GraphOntology.TRANSACTION_DEPENDENCY_GRAPH.value,
            "file_sha256": manifest_sha256,
            "file_checksums": report.file_sha256s,
            "checksums_verified": report.checksums_verified,
            "raw_record_count": report.node_count,
            "edge_count": int(len(edges_out)),
            "observed_column_count": report.observed_column_count,
            "observed_feature_count": report.observed_feature_count,
            "matches_canonical_167_cols": report.matches_canonical_167_cols,
            "intra_step_edge_count": report.intra_step_edge_count,
            "cross_step_edge_count": report.cross_step_edge_count,
            "class_counts": report.class_counts,
            "min_time_step": report.min_time_step,
            "max_time_step": report.max_time_step,
            "train_end_step": self.train_end_step,
            "val_end_step": self.val_end_step,
            "test_start_step": self.test_start_step,
            "split_counts": split_counts,
            "proxy_caveat": str(self.elliptic_cfg["label_semantics_disclaimer"]).strip(),
        }
        write_manifest_json(manifest_path, manifest)

        logger.info(
            "Elliptic splits, edges, and isolated label metadata persisted",
            extra={
                "extra_fields": {
                    "node_count": report.node_count,
                    "edge_count": int(len(edges_out)),
                    "split_counts": split_counts,
                    "class_counts": report.class_counts,
                }
            },
        )
        return {
            "train": str(train_path),
            "val": str(val_path),
            "test": str(test_path),
            "edges": str(edges_path),
            "labels_metadata": str(labels_path),
            "manifest": str(manifest_path),
        }

    def sync_sqlite(
        self,
        db_path: Path | None = None,
        batch_size: int = 50_000,
    ) -> dict[str, Any]:
        """Populate SQLite `evaluation_labels` and `datasets_registry` from persisted Elliptic metadata."""
        target_db = db_path or self.db_path
        manifest_path = self.processed_dir / "ingest_manifest.json"
        labels_path = self.processed_dir / "labels_metadata.parquet"
        if not manifest_path.is_file() or not labels_path.is_file():
            raise DatasetIntegrityError(
                "Elliptic splits/labels_metadata.parquet not found; call `build_temporal_splits()` first."
            )

        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        labels_df = pd.read_parquet(labels_path)
        initialize_database(target_db)

        def _iter_rows() -> Iterator[tuple[str, str, str, str]]:
            for rid, split_val, truth in zip(
                labels_df["record_id"].tolist(),
                labels_df["split"].tolist(),
                labels_df["proxy_ground_truth"].tolist(),
            ):
                yield (rid, split_val, truth, "elliptic_txs_classes")

        eval_repo = EvaluationLabelRepository(target_db)
        inserted_labels = eval_repo.replace_dataset_labels(
            DatasetId.ELLIPTIC,
            _iter_rows(),
            batch_size=batch_size,
        )

        registry_repo = DatasetRegistryRepository(target_db)
        registry_repo.upsert_dataset(
            DatasetRegistryRecord(
                dataset_id=DatasetId.ELLIPTIC,
                graph_ontology=GraphOntology.TRANSACTION_DEPENDENCY_GRAPH,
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
            dataset_id=DatasetId.ELLIPTIC,
            details={
                "node_count": manifest["raw_record_count"],
                "edge_count": manifest["edge_count"],
                "inserted_labels": inserted_labels,
                "class_counts": manifest["class_counts"],
                "manifest_sha256": manifest["file_sha256"],
            },
        )
        return {
            "dataset_id": DatasetId.ELLIPTIC.value,
            "inserted_labels": inserted_labels,
            "file_sha256": manifest["file_sha256"],
        }

    def extract_subgraph(
        self,
        record_id: str,
        hops: int = 2,
        max_nodes: int = 120,
    ) -> GraphSubgraphPayload:
        """Extract bounded causal `<= t` Elliptic k-hop neighborhood preserving `unknown` topology."""
        return extract_elliptic_subgraph_from_splits(
            processed_elliptic_dir=self.processed_dir,
            tx_id=record_id,
            hops=hops,
            max_nodes=max_nodes,
        )

    def score_and_explain(
        self,
        record_id: str,
        feature_track: str = "elliptic_full_causal",
        *,
        run_id: str | None = None,
        hops: int = 2,
        max_nodes: int = 120,
        top_k: int = 10,
    ) -> CanonicalRiskAssessment:
        """Compute calibrated risk score, honest SHAP attributions, and causal prefix subgraph."""
        from ml.scoring import score_single_record_to_assessment

        return score_single_record_to_assessment(
            DatasetId.ELLIPTIC,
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
