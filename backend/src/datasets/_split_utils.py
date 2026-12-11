"""Shared chronological split validation, vector assignment, and column-isolation helpers."""

from __future__ import annotations

import json
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from core.exceptions import ConfigurationError, DataLeakageError


def validate_split_cutoffs(
    dataset_name: str,
    train_end_step: int,
    val_end_step: int,
    test_start_step: int,
) -> None:
    """Validate strictly contiguous chronological split boundaries without gaps or overlaps."""
    if train_end_step < 1:
        raise ConfigurationError(f"{dataset_name}: train_end_step must be >= 1, got {train_end_step}.")
    if val_end_step <= train_end_step:
        raise ConfigurationError(
            f"{dataset_name}: val_end_step ({val_end_step}) must exceed train_end_step ({train_end_step})."
        )
    if test_start_step != val_end_step + 1:
        raise ConfigurationError(
            f"{dataset_name}: test_start_step ({test_start_step}) must equal val_end_step + 1 ({val_end_step + 1})."
        )


def assign_split_labels(
    steps: pd.Series,
    train_end_step: int,
    val_end_step: int,
) -> pd.Series:
    """Deterministically map discrete integer time steps to `'train' | 'val' | 'test'`."""
    arr = steps.to_numpy(dtype=np.int64)
    labels = np.where(
        arr <= train_end_step,
        "train",
        np.where(arr <= val_end_step, "val", "test"),
    )
    return pd.Series(labels, index=steps.index, dtype="object")


def assert_columns_absent(columns: Iterable[str], forbidden: Sequence[str], context: str) -> None:
    """Fail fast with DataLeakageError if any isolated target/label column appears."""
    leaked = sorted(set(columns).intersection(forbidden))
    if leaked:
        raise DataLeakageError(
            f"Leakage detected in {context}: forbidden ground-truth columns present: {leaked}."
        )


def write_manifest_json(manifest_path: Path, payload: dict[str, Any]) -> Path:
    """Persist structured JSON ingestion manifest with deterministic key ordering."""
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    return manifest_path
