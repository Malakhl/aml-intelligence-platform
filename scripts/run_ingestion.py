"""CLI for Phase 02 dataset validation, chronological Parquet splits, SQLite isolation, and Neo4j loading."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
BACKEND_SRC = PROJECT_ROOT / "backend" / "src"
if str(BACKEND_SRC) not in sys.path:
    sys.path.insert(0, str(BACKEND_SRC))

from core.config import get_settings
from core.exceptions import AMLPlatformError
from core.logging import configure_logging
from datasets.elliptic_adapter import EllipticAdapter
from datasets.paysim_adapter import PaySimAdapter
from domain.enums import DatasetId
from graph.neo4j_client import Neo4jClient
from graph.neo4j_schema import (
    load_elliptic_graph,
    load_paysim_graph,
    query_ontology_counts,
)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Validate raw datasets, build chronological splits + isolated evaluation labels, and load Neo4j."
    )
    parser.add_argument(
        "--dataset",
        choices=["all", "paysim", "elliptic"],
        default="all",
        help="Target dataset to ingest.",
    )
    parser.add_argument(
        "--profile",
        choices=["dev_window", "test_plus_alerts", "full"],
        default=None,
        help="PaySim Neo4j ingestion profile (defaults to INGEST_PAYSIM_PROFILE from config/env).",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=None,
        help="Neo4j batched UNWIND size (defaults to NEO4J_BATCH_SIZE).",
    )
    parser.add_argument(
        "--paysim-filename",
        default=None,
        help="Optional PaySim CSV filename inside <raw-dir>/paysim/.",
    )
    parser.add_argument(
        "--raw-dir",
        type=Path,
        default=None,
        help="Optional override for raw data directory (defaults to DATA_RAW_DIR).",
    )
    parser.add_argument(
        "--processed-dir",
        type=Path,
        default=None,
        help="Optional override for processed Parquet output directory (defaults to DATA_PROCESSED_DIR).",
    )
    parser.add_argument(
        "--db-path",
        type=Path,
        default=None,
        help="Optional override for SQLite database path (defaults to SQLITE_DB_PATH).",
    )
    parser.add_argument(
        "--skip-neo4j",
        action="store_true",
        help="Persist Parquet splits and SQLite tables only, skipping Neo4j loading.",
    )
    parser.add_argument(
        "--clean-neo4j",
        action="store_true",
        help="Clear existing Neo4j nodes/edges for the selected dataset ontology before loading.",
    )
    parser.add_argument(
        "--chunk-size",
        type=int,
        default=250_000,
        help="CSV streaming chunk size for PaySim ingestion.",
    )
    parser.add_argument(
        "--no-canonical-167-check",
        action="store_true",
        help="Allow non-167 numeric feature width on custom Elliptic subsets.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    settings = get_settings()
    configure_logging(settings.log_level)

    datasets_cfg = settings.load_yaml_config("datasets.yaml")
    raw_base = (
        args.raw_dir if args.raw_dir is not None else settings.resolve_path(settings.data_raw_dir)
    )
    processed_base = (
        args.processed_dir
        if args.processed_dir is not None
        else settings.resolve_path(settings.data_processed_dir)
    )
    db_path = args.db_path if args.db_path is not None else settings.resolve_path(settings.sqlite_db_path)
    profile = args.profile or settings.ingest_paysim_profile
    batch_size = args.batch_size or settings.neo4j_batch_size

    summary: dict[str, Any] = {"datasets": {}, "neo4j": None}

    try:
        ps_adapter: PaySimAdapter | None = None
        el_adapter: EllipticAdapter | None = None

        if args.dataset in ("all", "paysim"):
            ps_adapter = PaySimAdapter(
                settings=settings,
                datasets_cfg=datasets_cfg,
                paysim_dir=raw_base / "paysim",
                processed_dir=processed_base / "paysim",
                db_path=db_path,
                filename=args.paysim_filename,
            )
            split_paths = ps_adapter.build_temporal_splits(chunk_size=args.chunk_size)
            sqlite_res = ps_adapter.sync_sqlite(db_path=db_path)
            manifest = json.loads(Path(split_paths["manifest"]).read_text(encoding="utf-8"))
            summary["datasets"]["paysim"] = {
                "splits": split_paths,
                "sqlite": sqlite_res,
                "split_counts": manifest["split_counts"],
                "raw_record_count": manifest["raw_record_count"],
                "file_sha256": manifest["file_sha256"],
            }

        if args.dataset in ("all", "elliptic"):
            el_adapter = EllipticAdapter(
                settings=settings,
                datasets_cfg=datasets_cfg,
                elliptic_dir=raw_base / "elliptic",
                processed_dir=processed_base / "elliptic",
                db_path=db_path,
            )
            split_paths = el_adapter.build_temporal_splits(
                require_canonical_167_cols=not args.no_canonical_167_check
            )
            sqlite_res = el_adapter.sync_sqlite(db_path=db_path)
            manifest = json.loads(Path(split_paths["manifest"]).read_text(encoding="utf-8"))
            summary["datasets"]["elliptic"] = {
                "splits": split_paths,
                "sqlite": sqlite_res,
                "split_counts": manifest["split_counts"],
                "class_counts": manifest["class_counts"],
                "node_count": manifest["raw_record_count"],
                "edge_count": manifest["edge_count"],
                "intra_step_edge_count": manifest["intra_step_edge_count"],
                "cross_step_edge_count": manifest["cross_step_edge_count"],
                "manifest_sha256": manifest["file_sha256"],
            }

        if not args.skip_neo4j:
            neo4j_loaded: dict[str, Any] = {}
            with Neo4jClient(settings=settings) as client:
                health = client.verify_connectivity()
                if ps_adapter is not None:
                    neo4j_loaded["paysim"] = load_paysim_graph(
                        client=client,
                        processed_paysim_dir=ps_adapter.processed_dir,
                        profile=profile,
                        batch_size=batch_size,
                        train_end_step=ps_adapter.train_end_step,
                        val_end_step=ps_adapter.val_end_step,
                        clean_first=args.clean_neo4j,
                    )
                if el_adapter is not None:
                    neo4j_loaded["elliptic"] = load_elliptic_graph(
                        client=client,
                        processed_elliptic_dir=el_adapter.processed_dir,
                        batch_size=batch_size,
                        clean_first=args.clean_neo4j,
                    )
                ontology_counts = query_ontology_counts(client)
                if ontology_counts["cross_ontology_bridges"] != 0:
                    raise AMLPlatformError(
                        "Cross-ontology bridge detected between :PaySimAccount and :EllipticTx in Neo4j."
                    )
            summary["neo4j"] = {
                "connectivity": health,
                "profile": profile,
                "loaded": neo4j_loaded,
                "ontology_counts": ontology_counts,
            }
    except AMLPlatformError as exc:
        print(f"Ingestion failed: {exc}", file=sys.stderr)
        return 1

    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
