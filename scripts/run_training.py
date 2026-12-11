"""CLI for Phase 04 model training, ablation runs, validation calibration, SHAP, and MLflow logging."""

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
from ml.trainer import run_elliptic_training_suite, run_paysim_training_suite


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train baselines, Isolation Forest, and calibrated XGBoost models with MLflow tracking."
    )
    parser.add_argument(
        "--dataset",
        choices=["all", "paysim", "elliptic"],
        default="all",
        help="Target dataset training suite.",
    )
    parser.add_argument(
        "--processed-dir",
        type=Path,
        default=None,
        help="Optional override for processed dataset directory (defaults to DATA_PROCESSED_DIR).",
    )
    parser.add_argument(
        "--artifacts-dir",
        type=Path,
        default=None,
        help="Optional override for artifact storage directory (defaults to DATA_ARTIFACTS_DIR).",
    )
    parser.add_argument(
        "--tracking-uri",
        default=None,
        help="Optional MLflow tracking URI override (defaults to MLFLOW_TRACKING_URI).",
    )
    parser.add_argument(
        "--n-estimators",
        type=int,
        default=None,
        help="Optional override for XGBoost n_estimators.",
    )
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

    output: dict[str, Any] = {"datasets": {}}
    try:
        if args.dataset in ("all", "paysim"):
            output["datasets"]["paysim"] = run_paysim_training_suite(
                processed_paysim_dir=processed_base / "paysim",
                artifacts_dir=artifacts_dir,
                settings=settings,
                tracking_uri=args.tracking_uri,
                n_estimators_override=args.n_estimators,
            )
        if args.dataset in ("all", "elliptic"):
            output["datasets"]["elliptic"] = run_elliptic_training_suite(
                processed_elliptic_dir=processed_base / "elliptic",
                artifacts_dir=artifacts_dir,
                settings=settings,
                tracking_uri=args.tracking_uri,
                n_estimators_override=args.n_estimators,
            )
    except (AMLPlatformError, ValueError) as exc:
        print(f"Training failed: {exc}", file=sys.stderr)
        return 1

    print(json.dumps(output, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
