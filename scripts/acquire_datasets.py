"""CLI for dataset acquisition instructions, verification, and explicit opt-in Kaggle download."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
BACKEND_SRC = PROJECT_ROOT / "backend" / "src"
if str(BACKEND_SRC) not in sys.path:
    sys.path.insert(0, str(BACKEND_SRC))

from core.config import get_settings
from core.exceptions import AMLPlatformError
from core.logging import configure_logging
from datasets.acquisition import (
    download_dataset_via_kaggle,
    get_acquisition_instructions,
    verify_elliptic_dataset,
    verify_paysim_dataset,
)
from domain.enums import DatasetId


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Acquire and verify raw PaySim and Elliptic datasets safely."
    )
    parser.add_argument(
        "--dataset",
        choices=["all", "paysim", "elliptic"],
        default="all",
        help="Target dataset to verify or download.",
    )
    parser.add_argument(
        "--instructions",
        action="store_true",
        help="Print manual placement and optional Kaggle CLI instructions.",
    )
    parser.add_argument(
        "--verify",
        action="store_true",
        help="Verify placed raw files, schemas, data integrity, and optional checksums.",
    )
    parser.add_argument(
        "--download",
        action="store_true",
        help="Optional Kaggle CLI download (requires explicit --confirm and --dataset paysim|elliptic).",
    )
    parser.add_argument(
        "--confirm",
        action="store_true",
        help="Explicitly confirm downloading large datasets via Kaggle CLI.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    settings = get_settings()
    configure_logging(settings.log_level)
    raw_dir = settings.resolve_path(settings.data_raw_dir)
    datasets_cfg = settings.load_yaml_config("datasets.yaml")

    if args.instructions or (not args.verify and not args.download):
        print(get_acquisition_instructions(raw_dir))
        if not args.verify and not args.download:
            return 0

    if args.download:
        if args.dataset == "all":
            print("Error: Specify `--dataset paysim` or `--dataset elliptic` when using --download.", file=sys.stderr)
            return 2
        try:
            ds_id = DatasetId(args.dataset)
            slug = datasets_cfg[ds_id.value]["kaggle_dataset_slug"]
            downloaded = download_dataset_via_kaggle(
                dataset_id=ds_id,
                target_dir=raw_dir / ds_id.value,
                kaggle_slug=slug,
                confirm=args.confirm,
            )
            print(f"Downloaded CSV files into {raw_dir / ds_id.value}: {downloaded}")
        except AMLPlatformError as exc:
            print(f"Download refused/failed: {exc}", file=sys.stderr)
            return 2

    if args.verify or args.download:
        results: dict[str, object] = {}
        try:
            if args.dataset in ("all", "paysim"):
                ps_expected = settings.paysim_expected_sha256 or datasets_cfg["paysim"].get("expected_sha256")
                ps_report = verify_paysim_dataset(
                    paysim_dir=raw_dir / "paysim",
                    filename=settings.paysim_raw_filename,
                    expected_sha256=ps_expected,
                )
                results["paysim"] = ps_report.model_dump()

            if args.dataset in ("all", "elliptic"):
                el_cfg_hashes = datasets_cfg["elliptic"].get("expected_sha256", {}) or {}
                el_expected = {
                    "features": settings.elliptic_features_expected_sha256 or el_cfg_hashes.get("features"),
                    "classes": settings.elliptic_classes_expected_sha256 or el_cfg_hashes.get("classes"),
                    "edgelist": settings.elliptic_edgelist_expected_sha256 or el_cfg_hashes.get("edgelist"),
                }
                el_report = verify_elliptic_dataset(
                    elliptic_dir=raw_dir / "elliptic",
                    expected_checksums=el_expected,
                )
                results["elliptic"] = el_report.model_dump()
        except AMLPlatformError as exc:
            print(f"Verification failed: {exc}", file=sys.stderr)
            return 1

        print(json.dumps(results, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
