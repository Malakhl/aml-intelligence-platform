"""CLI for Phase 04 batch scoring + top-k TreeSHAP precomputation into SQLite `scored_records`."""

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
from domain.enums import DatasetId
from ml.scoring import iter_scored_records_for_split
from storage.repositories import AuditLogRepository, ScoreRepository
from storage.sqlite_db import initialize_database


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Batch score splits with calibrated XGBoost + TreeSHAP and populate scored_records."
    )
    parser.add_argument(
        "--dataset",
        choices=["all", "paysim", "elliptic"],
        default="all",
        help="Target dataset to score.",
    )
    parser.add_argument(
        "--paysim-track",
        default="paysim_pre_tx_causal",
        help="PaySim feature track for operational queue scoring.",
    )
    parser.add_argument(
        "--elliptic-track",
        default="elliptic_full_causal",
        help="Elliptic feature track for operational queue scoring.",
    )
    parser.add_argument(
        "--splits",
        nargs="+",
        default=["val", "test"],
        choices=["train", "val", "test"],
        help="Splits to populate into scored_records.",
    )
    parser.add_argument("--top-k", type=int, default=10, help="Top-k SHAP attributions stored per record.")
    parser.add_argument("--batch-size", type=int, default=10_000, help="Streaming batch size.")
    parser.add_argument("--processed-dir", type=Path, default=None)
    parser.add_argument("--artifacts-dir", type=Path, default=None)
    parser.add_argument("--db-path", type=Path, default=None)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    settings = get_settings()
    configure_logging(settings.log_level)

    processed_base = (
        args.processed_dir
        if args.processed_dir is not None
        else settings.resolve_path(settings.data_processed_dir)
    )
    artifacts_dir = (
        args.artifacts_dir
        if args.artifacts_dir is not None
        else settings.resolve_path(settings.data_artifacts_dir)
    )
    db_path = args.db_path if args.db_path is not None else settings.resolve_path(settings.sqlite_db_path)
    initialize_database(db_path)

    score_repo = ScoreRepository(db_path)
    audit_repo = AuditLogRepository(db_path)

    targets: list[tuple[DatasetId, str]] = []
    if args.dataset in ("all", "paysim"):
        targets.append((DatasetId.PAYSIM, args.paysim_track))
    if args.dataset in ("all", "elliptic"):
        targets.append((DatasetId.ELLIPTIC, args.elliptic_track))

    summary: dict[str, Any] = {}
    try:
        for ds_id, track in targets:
            total_upserted = 0
            per_split_counts: dict[str, int] = {}
            for split_name in args.splits:
                rows_iter = iter_scored_records_for_split(
                    ds_id,
                    track,
                    split_name,
                    processed_dataset_dir=processed_base / ds_id.value,
                    artifacts_dir=artifacts_dir,
                    top_k=args.top_k,
                    batch_size=args.batch_size,
                    settings=settings,
                )
                cnt = score_repo.upsert_scored_records(rows_iter, batch_size=args.batch_size)
                per_split_counts[split_name] = cnt
                total_upserted += cnt

            tier_counts = score_repo.count_by_risk_tier(ds_id)
            audit_repo.log_event(
                actor="system",
                action="batch_scoring_completed",
                dataset_id=ds_id,
                details={
                    "feature_track": track,
                    "splits": args.splits,
                    "total_upserted": total_upserted,
                    "per_split_counts": per_split_counts,
                    "tier_counts": tier_counts,
                },
            )
            summary[ds_id.value] = {
                "feature_track": track,
                "total_upserted": total_upserted,
                "per_split_counts": per_split_counts,
                "risk_tier_counts": tier_counts,
            }
    except (AMLPlatformError, ValueError) as exc:
        print(f"Batch scoring failed: {exc}", file=sys.stderr)
        return 1

    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
