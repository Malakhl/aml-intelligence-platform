"""Phase 01 unit tests for dataset acquisition, schema/integrity validation, and fixtures."""

from __future__ import annotations

from pathlib import Path
import shutil
import subprocess

import pandas as pd
import pytest

from core.exceptions import ConfigurationError, DatasetIntegrityError
from datasets.acquisition import (
    compute_file_sha256,
    download_dataset_via_kaggle,
    get_acquisition_instructions,
    verify_elliptic_dataset,
    verify_paysim_dataset,
)
from domain.enums import DatasetId
import acquire_datasets
from generate_fixtures import generate_elliptic_fixture, generate_paysim_fixture


def test_acquisition_instructions_cover_manual_and_opt_in_download(tmp_path: Path) -> None:
    text = get_acquisition_instructions(tmp_path)
    assert "PS_20174392719_1491204439457_log.csv" in text
    assert "elliptic_txs_features.csv" in text
    assert "elliptic_txs_classes.csv" in text
    assert "elliptic_txs_edgelist.csv" in text
    assert "--download --confirm" in text


def test_kaggle_download_refuses_without_explicit_confirm(tmp_path: Path) -> None:
    with pytest.raises(ConfigurationError):
        download_dataset_via_kaggle(
            dataset_id=DatasetId.PAYSIM,
            target_dir=tmp_path,
            kaggle_slug="ealaxi/paysim1",
            confirm=False,
        )


def test_paysim_verification_passes_and_validates_checksum(tmp_path: Path) -> None:
    ps_dir = tmp_path / "paysim"
    csv_path = generate_paysim_fixture(ps_dir, seed=42, num_rows=40)
    expected_hash = compute_file_sha256(csv_path)

    report = verify_paysim_dataset(
        paysim_dir=ps_dir,
        filename=csv_path.name,
        expected_sha256=expected_hash,
    )
    assert report.row_count == 40
    assert report.file_sha256 == expected_hash
    assert report.checksum_verified is True
    assert report.first_record_id.startswith(f"ps_{expected_hash}_0000000_")

    # Without pinned checksum, verification still succeeds with checksum_verified=False
    report_no_pin = verify_paysim_dataset(paysim_dir=ps_dir, filename=csv_path.name)
    assert report_no_pin.checksum_verified is False

    # Mismatched checksum fails fast
    wrong_hash = "0" * 64
    with pytest.raises(DatasetIntegrityError):
        verify_paysim_dataset(ps_dir, filename=csv_path.name, expected_sha256=wrong_hash)


def test_paysim_verification_rejects_bad_schema_and_values(tmp_path: Path) -> None:
    ps_dir = tmp_path / "paysim"
    csv_path = generate_paysim_fixture(ps_dir, seed=7, num_rows=10)
    df = pd.read_csv(csv_path)

    # Missing required column
    bad_schema_dir = tmp_path / "bad_schema"
    bad_schema_dir.mkdir()
    df.drop(columns=["isFlaggedFraud"]).to_csv(bad_schema_dir / "bad.csv", index=False)
    with pytest.raises(DatasetIntegrityError):
        verify_paysim_dataset(bad_schema_dir, filename="bad.csv")

    # Negative amount
    bad_val_dir = tmp_path / "bad_val"
    bad_val_dir.mkdir()
    bad_df = df.copy()
    bad_df.loc[0, "amount"] = -10.0
    bad_df.to_csv(bad_val_dir / "bad_amount.csv", index=False)
    with pytest.raises(DatasetIntegrityError):
        verify_paysim_dataset(bad_val_dir, filename="bad_amount.csv")


def test_elliptic_verification_preserves_unknown_cross_step_and_rejects_duplicates(
    tmp_path: Path,
) -> None:
    el_dir = tmp_path / "elliptic"
    paths = generate_elliptic_fixture(el_dir, seed=42, num_nodes=50)
    expected_hashes = {k: compute_file_sha256(p) for k, p in paths.items()}

    report = verify_elliptic_dataset(el_dir, expected_checksums=expected_hashes)
    assert report.node_count == 50
    assert report.observed_column_count == 167
    assert report.observed_feature_count == 166
    assert report.matches_canonical_167_cols is True
    assert report.class_counts["unknown"] > 0
    assert report.cross_step_edge_count > 0
    assert all(report.checksums_verified.values())

    # Duplicate directed edge must fail fast with DatasetIntegrityError
    edges_df = pd.read_csv(paths["edgelist"], dtype=str)
    dup_df = pd.concat([edges_df, edges_df.iloc[[0]]], ignore_index=True)
    dup_df.to_csv(paths["edgelist"], index=False)
    with pytest.raises(DatasetIntegrityError, match="Duplicate directed Elliptic edge"):
        verify_elliptic_dataset(el_dir)


def test_elliptic_dynamic_schema_and_integrity_failures(tmp_path: Path) -> None:
    el_dir = tmp_path / "elliptic_dyn"
    paths = generate_elliptic_fixture(el_dir, seed=99, num_nodes=25)

    # Dynamic inspection allows non-167 numeric width only when require_canonical_167_cols=False
    feat_df = pd.read_csv(paths["features"], header=None)
    narrow_df = feat_df.iloc[:, :10]
    narrow_df.to_csv(paths["features"], header=False, index=False)

    with pytest.raises(DatasetIntegrityError):
        verify_elliptic_dataset(el_dir, require_canonical_167_cols=True)

    dyn_report = verify_elliptic_dataset(el_dir, require_canonical_167_cols=False)
    assert dyn_report.observed_column_count == 10
    assert dyn_report.observed_feature_count == 9
    assert dyn_report.matches_canonical_167_cols is False

    # Invalid class label fails
    classes_df = pd.read_csv(paths["classes"], dtype=str)
    classes_df.loc[0, "class"] = "fraudulent"
    classes_df.to_csv(paths["classes"], index=False)
    with pytest.raises(DatasetIntegrityError):
        verify_elliptic_dataset(el_dir, require_canonical_167_cols=False)


def test_paysim_explicit_filename_fails_fast_even_if_other_csv_exists(tmp_path: Path) -> None:
    ps_dir = tmp_path / "paysim"
    generate_paysim_fixture(ps_dir, seed=11, num_rows=10)
    with pytest.raises(DatasetIntegrityError, match="Specified PaySim CSV file does not exist"):
        verify_paysim_dataset(paysim_dir=ps_dir, filename="missing.csv")


def test_elliptic_verification_strips_whitespace_in_classes_csv(tmp_path: Path) -> None:
    el_dir = tmp_path / "elliptic_ws"
    paths = generate_elliptic_fixture(el_dir, seed=17, num_nodes=25)
    classes_df = pd.read_csv(paths["classes"], dtype=str)
    classes_df["txId"] = " " + classes_df["txId"].astype(str) + " "
    classes_df["class"] = " " + classes_df["class"].astype(str) + " "
    classes_df.to_csv(paths["classes"], index=False)

    report = verify_elliptic_dataset(el_dir)
    assert report.node_count == 25
    assert sum(report.class_counts.values()) == 25


def test_gitignore_blocks_env_and_raw_processed_artifact_db_paths(tmp_path: Path) -> None:
    gitignore_src = Path(__file__).resolve().parents[2] / ".gitignore"
    repo_dir = tmp_path / "repo"
    repo_dir.mkdir()
    shutil.copy2(gitignore_src, repo_dir / ".gitignore")
    subprocess.run(["git", "init", "-q"], cwd=repo_dir, check=True)

    ignored_paths = [
        ".env",
        "data/raw/a.csv",
        "data/raw/paysim/x.csv",
        "data/raw/elliptic/y.csv",
        "data/processed/p.parquet",
        "data/artifacts/m.pkl",
        "data/db/aml_ops.db",
    ]
    kept_paths = [
        "data/raw/paysim/.gitkeep",
        "data/raw/elliptic/.gitkeep",
    ]

    for rel in [*ignored_paths, *kept_paths]:
        target = repo_dir / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text("", encoding="utf-8")

    for rel in ignored_paths:
        res = subprocess.run(["git", "check-ignore", "-q", rel], cwd=repo_dir, check=False)
        assert res.returncode == 0, f"Expected .gitignore to block {rel}"

    for rel in kept_paths:
        res = subprocess.run(["git", "check-ignore", "-q", rel], cwd=repo_dir, check=False)
        assert res.returncode == 1, f"Expected .gitignore to keep {rel}"


def test_acquire_datasets_cli_instructions(capsys: pytest.CaptureFixture[str]) -> None:
    exit_code = acquire_datasets.main(["--instructions"])
    captured = capsys.readouterr()
    assert exit_code == 0
    assert "Dataset Acquisition & Placement Instructions" in captured.out
