"""Dataset acquisition guidance, dynamic CSV validation, checksum checks, and opt-in Kaggle CLI."""

from __future__ import annotations

import csv
import hashlib
import shutil
import subprocess
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field

from core.exceptions import ConfigurationError, DatasetIntegrityError
from core.logging import get_logger
from domain.contracts import (
    PAYSIM_RAW_COLUMNS,
    compute_paysim_record_id,
    format_elliptic_edge_id,
    validate_sha256_hex,
)
from domain.enums import DatasetId

logger = get_logger(__name__)

VALID_PAYSIM_TYPES: frozenset[str] = frozenset(
    {"CASH_IN", "CASH_OUT", "DEBIT", "PAYMENT", "TRANSFER"}
)
VALID_ELLIPTIC_CLASSES: frozenset[str] = frozenset({"1", "2", "unknown"})
ELLIPTIC_REQUIRED_FILES: dict[str, str] = {
    "features": "elliptic_txs_features.csv",
    "classes": "elliptic_txs_classes.csv",
    "edgelist": "elliptic_txs_edgelist.csv",
}


class PaySimVerificationReport(BaseModel):
    """Structured integrity report for verified raw PaySim CSV."""

    dataset_id: DatasetId = DatasetId.PAYSIM
    file_path: str
    file_sha256: str
    checksum_verified: bool
    row_count: int = Field(ge=1)
    first_record_id: str
    fraud_positive_count: int = Field(ge=0)
    flagged_fraud_count: int = Field(ge=0)
    min_step: int = Field(ge=1)
    max_step: int = Field(ge=1)


class EllipticVerificationReport(BaseModel):
    """Structured integrity report for verified raw Elliptic CSV files."""

    dataset_id: DatasetId = DatasetId.ELLIPTIC
    file_paths: dict[str, str]
    file_sha256s: dict[str, str]
    checksums_verified: dict[str, bool]
    node_count: int = Field(ge=1)
    edge_count: int = Field(ge=0)
    observed_column_count: int = Field(ge=3)
    observed_feature_count: int = Field(ge=2)
    matches_canonical_167_cols: bool
    intra_step_edge_count: int = Field(ge=0)
    cross_step_edge_count: int = Field(ge=0)
    class_counts: dict[str, int]
    min_time_step: int = Field(ge=1, le=49)
    max_time_step: int = Field(ge=1, le=49)


def get_acquisition_instructions(raw_dir: Path | str = Path("data/raw")) -> str:
    """Return clear manual placement and optional Kaggle CLI download instructions."""
    base = Path(raw_dir)
    return (
        "Dataset Acquisition & Placement Instructions (Manual Default)\n"
        "===========================================================\n\n"
        "Raw datasets are NOT included in Git and are NEVER downloaded automatically.\n\n"
        "1. PaySim Mobile Money Dataset\n"
        "   - Source: Kaggle (`ealaxi/paysim1`)\n"
        f"   - Place CSV at: `{base / 'paysim' / 'PS_20174392719_1491204439457_log.csv'}`\n"
        "     (or set `PAYSIM_RAW_FILENAME` in `.env` if the extracted filename differs).\n\n"
        "2. Elliptic Bitcoin Transaction Graph Dataset\n"
        "   - Source: Kaggle (`ellipticco/elliptic-data-set`)\n"
        f"   - Place all three CSV files inside `{base / 'elliptic'}`:\n"
        "     * `elliptic_txs_features.csv`\n"
        "     * `elliptic_txs_classes.csv`\n"
        "     * `elliptic_txs_edgelist.csv`\n\n"
        "3. Verify Manual Placement:\n"
        "   `python scripts/acquire_datasets.py --verify`\n\n"
        "4. Optional Kaggle CLI Download (Explicit Opt-In Only):\n"
        "   Requires optional dependency (`pip install '.[download]'`) and configured `~/.kaggle/kaggle.json`.\n"
        "   `python scripts/acquire_datasets.py --dataset paysim --download --confirm`\n"
        "   `python scripts/acquire_datasets.py --dataset elliptic --download --confirm`\n"
    )


def compute_file_sha256(file_path: Path, chunk_size: int = 1024 * 1024) -> str:
    """Compute the full 64-character lowercase SHA-256 digest of a file."""
    if not file_path.is_file():
        raise DatasetIntegrityError(f"Expected dataset file does not exist: {file_path}")
    hasher = hashlib.sha256()
    with file_path.open("rb") as handle:
        while chunk := handle.read(chunk_size):
            hasher.update(chunk)
    return hasher.hexdigest()


def verify_optional_checksum(file_path: Path, expected_sha256: str | None) -> tuple[str, bool]:
    """Compute SHA-256 and validate against `expected_sha256` when provided."""
    actual = compute_file_sha256(file_path)
    if expected_sha256 is None or not expected_sha256.strip():
        return actual, False
    expected = validate_sha256_hex(expected_sha256)
    if actual != expected:
        raise DatasetIntegrityError(
            f"SHA-256 mismatch for {file_path.name}: expected {expected}, got {actual}."
        )
    return actual, True


def resolve_paysim_csv(paysim_dir: Path, filename: str | None = None) -> Path:
    """Resolve the raw PaySim CSV path with explicit filename fail-fast semantics."""
    if not paysim_dir.exists():
        raise DatasetIntegrityError(f"PaySim directory does not exist: {paysim_dir}")
    if filename:
        candidate = paysim_dir / filename
        if not candidate.is_file():
            raise DatasetIntegrityError(
                f"Specified PaySim CSV file does not exist: {candidate}"
            )
        return candidate
    csv_files = sorted(paysim_dir.glob("*.csv"))
    if len(csv_files) == 1:
        return csv_files[0]
    if not csv_files:
        raise DatasetIntegrityError(
            f"No PaySim CSV file found in {paysim_dir}. "
            "Run `python scripts/acquire_datasets.py --instructions`."
        )
    raise DatasetIntegrityError(
        f"Multiple CSV files found in {paysim_dir}; specify PAYSIM_RAW_FILENAME explicitly."
    )


_resolve_paysim_csv = resolve_paysim_csv


PAYSIM_NUMERIC_COLUMNS: tuple[str, ...] = (
    "amount",
    "oldbalanceOrg",
    "newbalanceOrig",
    "oldbalanceDest",
    "newbalanceDest",
)


def validate_paysim_chunk(chunk: pd.DataFrame) -> None:
    """Validate values, dtypes, and non-null constraints for a raw PaySim CSV chunk."""
    if chunk.isna().any().any():
        raise DatasetIntegrityError("PaySim CSV contains null/NaN values.")

    if not chunk["type"].isin(VALID_PAYSIM_TYPES).all():
        bad_types = sorted(set(chunk["type"].astype(str)) - VALID_PAYSIM_TYPES)
        raise DatasetIntegrityError(f"PaySim CSV contains invalid tx types: {bad_types}")

    if (chunk["step"] < 1).any() or not np.issubdtype(chunk["step"].dtype, np.integer):
        raise DatasetIntegrityError("PaySim 'step' column must contain integers >= 1.")

    if (chunk["amount"] < 0).any():
        raise DatasetIntegrityError("PaySim 'amount' column cannot be negative.")

    if not np.isfinite(chunk[list(PAYSIM_NUMERIC_COLUMNS)].to_numpy(dtype=float)).all():
        raise DatasetIntegrityError("PaySim balance/amount columns contain non-finite values.")

    if not chunk["isFraud"].isin([0, 1]).all() or not chunk["isFlaggedFraud"].isin([0, 1]).all():
        raise DatasetIntegrityError("PaySim 'isFraud' and 'isFlaggedFraud' must be binary {0, 1}.")

    if (
        chunk["nameOrig"].astype(str).str.strip().eq("").any()
        or chunk["nameDest"].astype(str).str.strip().eq("").any()
    ):
        raise DatasetIntegrityError("PaySim account IDs cannot be empty.")


def verify_paysim_dataset(
    paysim_dir: Path,
    filename: str | None = None,
    expected_sha256: str | None = None,
    chunk_size: int = 250_000,
) -> PaySimVerificationReport:
    """Validate PaySim CSV existence, header schema, data integrity, and optional checksum."""
    csv_path = _resolve_paysim_csv(paysim_dir, filename=filename)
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

    file_sha256, checksum_verified = verify_optional_checksum(csv_path, expected_sha256)

    row_count = 0
    fraud_positive_count = 0
    flagged_fraud_count = 0
    min_step: int | None = None
    max_step: int | None = None
    first_record_id: str | None = None

    for chunk in pd.read_csv(csv_path, chunksize=chunk_size):
        if chunk.empty:
            continue
        validate_paysim_chunk(chunk)

        if first_record_id is None:
            first_row = chunk.iloc[0].to_dict()
            first_record_id = compute_paysim_record_id(
                file_sha256=file_sha256,
                source_row_index=0,
                raw_row=first_row,
            )

        row_count += len(chunk)
        fraud_positive_count += int((chunk["isFraud"] == 1).sum())
        flagged_fraud_count += int((chunk["isFlaggedFraud"] == 1).sum())
        c_min = int(chunk["step"].min())
        c_max = int(chunk["step"].max())
        min_step = c_min if min_step is None else min(min_step, c_min)
        max_step = c_max if max_step is None else max(max_step, c_max)

    if row_count == 0 or first_record_id is None or min_step is None or max_step is None:
        raise DatasetIntegrityError(f"PaySim CSV contains zero data rows: {csv_path}")

    logger.info(
        "PaySim raw dataset verified",
        extra={
            "extra_fields": {
                "row_count": row_count,
                "file_sha256": file_sha256,
                "checksum_verified": checksum_verified,
            }
        },
    )
    return PaySimVerificationReport(
        file_path=str(csv_path),
        file_sha256=file_sha256,
        checksum_verified=checksum_verified,
        row_count=row_count,
        first_record_id=first_record_id,
        fraud_positive_count=fraud_positive_count,
        flagged_fraud_count=flagged_fraud_count,
        min_step=min_step,
        max_step=max_step,
    )


def verify_elliptic_dataset(
    elliptic_dir: Path,
    expected_checksums: dict[str, str | None] | None = None,
    require_canonical_167_cols: bool = True,
) -> EllipticVerificationReport:
    """Dynamically inspect and validate Elliptic features, classes, and edgelist CSVs."""
    expected_checksums = expected_checksums or {}
    resolved_paths: dict[str, Path] = {}
    file_sha256s: dict[str, str] = {}
    checksums_verified: dict[str, bool] = {}

    for key, filename in ELLIPTIC_REQUIRED_FILES.items():
        fpath = elliptic_dir / filename
        if not fpath.is_file():
            raise DatasetIntegrityError(
                f"Missing Elliptic '{key}' file: {fpath}. "
                "Run `python scripts/acquire_datasets.py --instructions`."
            )
        if fpath.stat().st_size == 0:
            raise DatasetIntegrityError(f"Elliptic '{key}' file is empty: {fpath}")
        resolved_paths[key] = fpath
        digest, verified = verify_optional_checksum(fpath, expected_checksums.get(key))
        file_sha256s[key] = digest
        checksums_verified[key] = verified

    # 1. Dynamic schema inspection of headerless elliptic_txs_features.csv
    features_path = resolved_paths["features"]
    with features_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.reader(handle)
        observed_col_count: int | None = None
        for idx, row in enumerate(reader):
            if observed_col_count is None:
                observed_col_count = len(row)
                if observed_col_count < 3:
                    raise DatasetIntegrityError(
                        f"Elliptic features CSV must have >= 3 columns (txId, time_step, features), got {observed_col_count}."
                    )
            elif len(row) != observed_col_count:
                raise DatasetIntegrityError(
                    f"Elliptic features CSV ragged row at index {idx}: expected {observed_col_count} columns, got {len(row)}."
                )

    if observed_col_count is None:
        raise DatasetIntegrityError(f"Elliptic features CSV has zero rows: {features_path}")

    matches_canonical = observed_col_count == 167
    if require_canonical_167_cols and not matches_canonical:
        raise DatasetIntegrityError(
            f"Elliptic features CSV expected canonical 167 columns (txId + 166 features), observed {observed_col_count}."
        )

    features_df = pd.read_csv(features_path, header=None)
    if features_df.empty:
        raise DatasetIntegrityError("Elliptic features CSV contains zero rows.")
    if features_df.isna().any().any():
        raise DatasetIntegrityError("Elliptic features CSV contains null/NaN values.")

    tx_ids = features_df.iloc[:, 0]
    if not np.issubdtype(tx_ids.dtype, np.integer):
        raise DatasetIntegrityError("Elliptic column 0 (txId) must contain integers.")
    tx_id_strs = tx_ids.astype(str)
    if tx_id_strs.duplicated().any():
        raise DatasetIntegrityError("Elliptic features CSV contains duplicate txId entries.")

    time_steps = features_df.iloc[:, 1]
    if not np.issubdtype(time_steps.dtype, np.integer):
        raise DatasetIntegrityError("Elliptic column 1 (feat_1 / time_step) must be integers.")
    if (time_steps < 1).any() or (time_steps > 49).any():
        raise DatasetIntegrityError("Elliptic time_step values must fall within [1, 49].")

    numeric_matrix = features_df.iloc[:, 2:].to_numpy(dtype=float)
    if not np.isfinite(numeric_matrix).all():
        raise DatasetIntegrityError("Elliptic numeric feature columns contain non-finite values.")

    tx_step_map: dict[str, int] = dict(zip(tx_id_strs.tolist(), time_steps.astype(int).tolist()))
    known_tx_ids = set(tx_step_map.keys())

    # 2. Validate elliptic_txs_classes.csv (never convert 'unknown' to 'licit')
    classes_df = pd.read_csv(resolved_paths["classes"], dtype=str)
    if list(classes_df.columns) != ["txId", "class"]:
        raise DatasetIntegrityError(
            f"Elliptic classes CSV columns must be ['txId', 'class'], got {list(classes_df.columns)}."
        )
    if classes_df.isna().any().any():
        raise DatasetIntegrityError("Elliptic classes CSV contains null values.")
    classes_df["txId"] = classes_df["txId"].str.strip()
    classes_df["class"] = classes_df["class"].str.strip()
    if classes_df["txId"].duplicated().any():
        raise DatasetIntegrityError("Elliptic classes CSV contains duplicate txId rows.")
    bad_classes = set(classes_df["class"]) - VALID_ELLIPTIC_CLASSES
    if bad_classes:
        raise DatasetIntegrityError(
            f"Elliptic classes CSV contains invalid class values: {sorted(bad_classes)}."
        )
    missing_class_ids = set(classes_df["txId"]) - known_tx_ids
    if missing_class_ids:
        raise DatasetIntegrityError(
            f"Elliptic classes CSV references {len(missing_class_ids)} txIds absent from features CSV."
        )
    missing_feature_labels = known_tx_ids - set(classes_df["txId"])
    if missing_feature_labels:
        raise DatasetIntegrityError(
            f"Elliptic features CSV has {len(missing_feature_labels)} txIds missing from classes CSV."
        )
    class_counts_raw = classes_df["class"].value_counts().to_dict()
    class_counts = {
        "illicit": int(class_counts_raw.get("1", 0)),
        "licit": int(class_counts_raw.get("2", 0)),
        "unknown": int(class_counts_raw.get("unknown", 0)),
    }

    # 3. Validate elliptic_txs_edgelist.csv (strict duplicate-edge fail-fast policy)
    edges_df = pd.read_csv(resolved_paths["edgelist"], dtype=str)
    if list(edges_df.columns) != ["txId1", "txId2"]:
        raise DatasetIntegrityError(
            f"Elliptic edgelist CSV columns must be ['txId1', 'txId2'], got {list(edges_df.columns)}."
        )
    if edges_df.isna().any().any():
        raise DatasetIntegrityError("Elliptic edgelist CSV contains null values.")

    src_list = edges_df["txId1"].str.strip().tolist()
    dst_list = edges_df["txId2"].str.strip().tolist()
    seen_edges: set[str] = set()
    intra_step_edges = 0
    cross_step_edges = 0

    for src_id, dst_id in zip(src_list, dst_list):
        if src_id not in known_tx_ids or dst_id not in known_tx_ids:
            raise DatasetIntegrityError(
                f"Elliptic edge '{src_id}->{dst_id}' references unknown txId not present in features CSV."
            )
        edge_id = format_elliptic_edge_id(src_id, dst_id)
        if edge_id in seen_edges:
            raise DatasetIntegrityError(
                f"Duplicate directed Elliptic edge detected ({edge_id}); rejected under fail-fast policy."
            )
        seen_edges.add(edge_id)
        if tx_step_map[src_id] == tx_step_map[dst_id]:
            intra_step_edges += 1
        else:
            cross_step_edges += 1

    logger.info(
        "Elliptic raw dataset verified",
        extra={
            "extra_fields": {
                "node_count": len(tx_step_map),
                "edge_count": len(seen_edges),
                "observed_column_count": observed_col_count,
                "intra_step_edges": intra_step_edges,
                "cross_step_edges": cross_step_edges,
            }
        },
    )
    return EllipticVerificationReport(
        file_paths={k: str(v) for k, v in resolved_paths.items()},
        file_sha256s=file_sha256s,
        checksums_verified=checksums_verified,
        node_count=len(tx_step_map),
        edge_count=len(seen_edges),
        observed_column_count=observed_col_count,
        observed_feature_count=observed_col_count - 1,
        matches_canonical_167_cols=matches_canonical,
        intra_step_edge_count=intra_step_edges,
        cross_step_edge_count=cross_step_edges,
        class_counts=class_counts,
        min_time_step=int(time_steps.min()),
        max_time_step=int(time_steps.max()),
    )


def download_dataset_via_kaggle(
    dataset_id: DatasetId,
    target_dir: Path,
    kaggle_slug: str,
    confirm: bool = False,
) -> list[str]:
    """Optionally download a dataset using the Kaggle CLI ONLY when confirm=True."""
    if not confirm:
        raise ConfigurationError(
            "Refusing automatic download of large raw datasets. Pass confirm=True / `--confirm` "
            "explicitly after user approval, or place raw files manually."
        )
    kaggle_exe = shutil.which("kaggle")
    if kaggle_exe is None:
        raise ConfigurationError(
            "Kaggle CLI executable not found. Install optional dependency (`pip install '.[download]'`) "
            "and configure `~/.kaggle/kaggle.json`."
        )
    target_dir.mkdir(parents=True, exist_ok=True)
    cmd = [
        kaggle_exe,
        "datasets",
        "download",
        "-d",
        kaggle_slug,
        "-p",
        str(target_dir),
        "--unzip",
    ]
    subprocess.run(cmd, check=True)
    return sorted(p.name for p in target_dir.glob("*.csv"))
