"""Mandatory Phase 03 anti-leakage, causal boundary, label-mutation, and static import-guard tests."""

from __future__ import annotations

import ast
import hashlib
from pathlib import Path

import pandas as pd
import pytest

from core.config import Settings
from datasets.elliptic_adapter import EllipticAdapter
from datasets.paysim_adapter import PaySimAdapter
from features.elliptic_features import engineer_elliptic_features_df
from features.paysim_features import engineer_paysim_features_df, get_paysim_feature_columns
from generate_fixtures import generate_elliptic_fixture, generate_paysim_fixture
from graph.networkx_builder import build_elliptic_causal_subgraph, build_paysim_causal_subgraph

_FILE_SHA = hashlib.sha256(b"leakage-test-file").hexdigest()


def _ps_row(
    idx: int,
    step: int,
    tx_type: str,
    amount: float,
    orig: str,
    dest: str,
    *,
    is_fraud: int = 0,
    is_flagged: int = 0,
) -> dict[str, object]:
    return {
        "record_id": f"ps_{_FILE_SHA}_{idx:07d}_{idx:016x}",
        "source_row_index": idx,
        "file_sha256": _FILE_SHA,
        "step": step,
        "type": tx_type,
        "amount": amount,
        "nameOrig": orig,
        "oldbalanceOrg": 50000.0,
        "newbalanceOrig": 50000.0 - amount if tx_type != "CASH_IN" else 50000.0 + amount,
        "nameDest": dest,
        "oldbalanceDest": 1000.0,
        "newbalanceDest": 1000.0 + amount,
        "isFraud": is_fraud,
        "isFlaggedFraud": is_flagged,
    }


def test_paysim_same_step_and_future_mutations_keep_features_and_subgraph_identical() -> None:
    focal_id = f"ps_{_FILE_SHA}_{3:07d}_{3:016x}"
    base_rows = [
        _ps_row(0, step=10, tx_type="TRANSFER", amount=4000.0, orig="C900", dest="C1001"),
        _ps_row(1, step=15, tx_type="TRANSFER", amount=1200.0, orig="C1001", dest="C3001"),
        _ps_row(2, step=19, tx_type="DEBIT", amount=300.0, orig="C3001", dest="C2002"),
        _ps_row(3, step=20, tx_type="CASH_OUT", amount=3500.0, orig="C1001", dest="C2002"),
    ]
    base_df = pd.DataFrame(base_rows)

    mutated_rows = [
        *base_rows,
        # Peer same-step (step == 20) transfers touching the exact focal accounts!
        _ps_row(4, step=20, tx_type="TRANSFER", amount=99000.0, orig="C1001", dest="C2002"),
        _ps_row(5, step=20, tx_type="TRANSFER", amount=75000.0, orig="C8888", dest="C1001"),
        # Future (step > 20) transfers touching focal accounts!
        _ps_row(6, step=21, tx_type="CASH_OUT", amount=80000.0, orig="C1001", dest="C9999"),
        _ps_row(7, step=45, tx_type="TRANSFER", amount=60000.0, orig="C2002", dest="C1001"),
    ]
    mutated_df = pd.DataFrame(mutated_rows)

    for track in ("paysim_pre_tx_causal", "paysim_full_record"):
        base_feat = engineer_paysim_features_df(base_df, track=track)
        mut_feat = engineer_paysim_features_df(mutated_df, track=track)
        base_focal = base_feat.loc[base_feat["record_id"] == focal_id].reset_index(drop=True)
        mut_focal = mut_feat.loc[mut_feat["record_id"] == focal_id].reset_index(drop=True)
        pd.testing.assert_frame_equal(base_focal, mut_focal, check_exact=True)

    # Bounded causal subgraph at step 20 must also remain identical
    base_sub = build_paysim_causal_subgraph(
        focal_id, base_df.drop(columns=["isFraud", "isFlaggedFraud"]), hops=2, max_nodes=120
    )
    mut_sub = build_paysim_causal_subgraph(
        focal_id, mutated_df.drop(columns=["isFraud", "isFlaggedFraud"]), hops=2, max_nodes=120
    )
    assert base_sub.model_dump() == mut_sub.model_dump()


def test_paysim_mutating_isFraud_and_isFlaggedFraud_keeps_feature_matrices_identical(
    tmp_path: Path,
) -> None:
    base_df = pd.DataFrame(
        [
            _ps_row(0, step=10, tx_type="TRANSFER", amount=2000.0, orig="C1", dest="C2", is_fraud=0, is_flagged=0),
            _ps_row(1, step=12, tx_type="CASH_OUT", amount=1500.0, orig="C2", dest="C3", is_fraud=0, is_flagged=0),
            _ps_row(2, step=18, tx_type="PAYMENT", amount=150.0, orig="C2", dest="M9", is_fraud=0, is_flagged=0),
        ]
    )
    flipped_df = base_df.copy()
    flipped_df["isFraud"] = 1 - flipped_df["isFraud"]
    flipped_df["isFlaggedFraud"] = 1 - flipped_df["isFlaggedFraud"]

    for track in ("paysim_pre_tx_causal", "paysim_full_record"):
        x_base = engineer_paysim_features_df(base_df, track=track)
        x_flip = engineer_paysim_features_df(flipped_df, track=track)
        pd.testing.assert_frame_equal(x_base, x_flip, check_exact=True)
        assert "isFraud" not in x_base.columns
        assert "isFlaggedFraud" not in x_base.columns
        if track == "paysim_pre_tx_causal":
            assert "newbalanceOrig" not in x_base.columns
            assert "newbalanceDest" not in x_base.columns
        else:
            assert "newbalanceOrig" in x_base.columns
            assert "newbalanceDest" in x_base.columns

    # End-to-end via PaySimAdapter raw CSV -> Parquet splits -> features
    for name, df_ver in (("a", base_df), ("b", flipped_df)):
        raw_dir = tmp_path / name / "raw" / "paysim"
        raw_dir.mkdir(parents=True)
        df_ver.drop(columns=["record_id", "source_row_index", "file_sha256"]).to_csv(
            raw_dir / "ps.csv", index=False
        )
        proc_dir = tmp_path / name / "proc" / "paysim"
        adapter = PaySimAdapter(
            settings=Settings(_env_file=None, project_root=Path(__file__).resolve().parents[2]),
            paysim_dir=raw_dir,
            processed_dir=proc_dir,
            filename="ps.csv",
        )
        splits = adapter.build_temporal_splits()
        assert splits["train"]

    from features.paysim_features import build_paysim_feature_matrices

    out_a = build_paysim_feature_matrices(tmp_path / "a" / "proc" / "paysim")
    out_b = build_paysim_feature_matrices(tmp_path / "b" / "proc" / "paysim")
    for track in ("paysim_pre_tx_causal", "paysim_full_record"):
        fa = pd.read_parquet(out_a[track]["train"])[list(get_paysim_feature_columns(track))]
        fb = pd.read_parquet(out_b[track]["train"])[list(get_paysim_feature_columns(track))]
        pd.testing.assert_frame_equal(fa, fb, check_exact=True)


def test_elliptic_future_timestep_mutations_keep_prefix_features_and_subgraph_identical() -> None:
    anon_cols = {f"feat_{i}": float(i) * 0.1 for i in range(2, 12)}
    nodes_base = pd.DataFrame(
        [
            {"txId": "10", "time_step": 5, **anon_cols},
            {"txId": "20", "time_step": 8, **anon_cols},
            {"txId": "30", "time_step": 10, **anon_cols},
            {"txId": "40", "time_step": 10, **anon_cols},
            {"txId": "50", "time_step": 15, **anon_cols},
        ]
    )
    edges_base = pd.DataFrame(
        [
            {"edge_id": "10->20", "source_tx_id": "10", "target_tx_id": "20", "source_time_step": 5, "target_time_step": 8, "is_cross_step": True},
            {"edge_id": "20->30", "source_tx_id": "20", "target_tx_id": "30", "source_time_step": 8, "target_time_step": 10, "is_cross_step": True},
            {"edge_id": "30->40", "source_tx_id": "30", "target_tx_id": "40", "source_time_step": 10, "target_time_step": 10, "is_cross_step": False},
            {"edge_id": "40->50", "source_tx_id": "40", "target_tx_id": "50", "source_time_step": 10, "target_time_step": 15, "is_cross_step": True},
        ]
    )

    # Mutate future step 15 AND inject brand-new nodes/edges at t' = 12, 15, 25 connecting back into node 30!
    nodes_future_mut = pd.concat(
        [
            nodes_base,
            pd.DataFrame(
                [
                    {"txId": "60", "time_step": 12, **anon_cols},
                    {"txId": "70", "time_step": 25, **anon_cols},
                ]
            ),
        ],
        ignore_index=True,
    )
    nodes_future_mut.loc[nodes_future_mut["txId"] == "50", "feat_2"] = -999.0
    edges_future_mut = pd.concat(
        [
            edges_base,
            pd.DataFrame(
                [
                    {"edge_id": "30->60", "source_tx_id": "30", "target_tx_id": "60", "source_time_step": 10, "target_time_step": 12, "is_cross_step": True},
                    {"edge_id": "60->70", "source_tx_id": "60", "target_tx_id": "70", "source_time_step": 12, "target_time_step": 25, "is_cross_step": True},
                    {"edge_id": "70->30", "source_tx_id": "70", "target_tx_id": "30", "source_time_step": 25, "target_time_step": 10, "is_cross_step": True},
                ]
            ),
        ],
        ignore_index=True,
    )

    for track in ("elliptic_local_only", "elliptic_tabular_paper", "elliptic_full_causal"):
        f_base = engineer_elliptic_features_df(nodes_base, edges_base, track=track)
        f_mut = engineer_elliptic_features_df(nodes_future_mut, edges_future_mut, track=track)
        sub_base = f_base.loc[f_base["time_step"] <= 10].sort_values("txId").reset_index(drop=True)
        sub_mut = f_mut.loc[f_mut["time_step"] <= 10].sort_values("txId").reset_index(drop=True)
        pd.testing.assert_frame_equal(sub_base, sub_mut, check_exact=True)
        assert "class" not in f_base.columns
        assert "proxy_ground_truth" not in f_base.columns

    # Causal subgraph for tx 30 (at time_step 10) ignores future nodes/edges and masks all evaluation labels
    sg_base = build_elliptic_causal_subgraph("30", nodes_base, edges_base, hops=2, max_nodes=100)
    sg_mut = build_elliptic_causal_subgraph("30", nodes_future_mut, edges_future_mut, hops=2, max_nodes=100)
    assert sg_base.model_dump() == sg_mut.model_dump()
    assert all(n.time_step <= 10 for n in sg_base.nodes)
    assert all(n.label_at_evaluation == "masked_for_inference" for n in sg_base.nodes)


def test_elliptic_retains_unknown_nodes_in_prefix_topology(tmp_path: Path) -> None:
    raw_el = tmp_path / "raw" / "elliptic"
    proc_el = tmp_path / "proc" / "elliptic"
    generate_elliptic_fixture(raw_el, seed=42, num_nodes=90)

    adapter = EllipticAdapter(
        settings=Settings(_env_file=None, project_root=Path(__file__).resolve().parents[2]),
        elliptic_dir=raw_el,
        processed_dir=proc_el,
    )
    out = adapter.build_temporal_splits()
    labels_df = pd.read_parquet(out["labels_metadata"])
    unknown_ids = set(labels_df.loc[labels_df["proxy_ground_truth"] == "unknown", "txId"].astype(str))
    assert len(unknown_ids) > 0

    from features.elliptic_features import build_elliptic_feature_matrices

    feat_paths = build_elliptic_feature_matrices(proc_el)
    feat_all = pd.concat(
        [pd.read_parquet(feat_paths["elliptic_full_causal"][s]) for s in ("train", "val", "test")],
        ignore_index=True,
    )
    assert unknown_ids.issubset(set(feat_all["txId"].astype(str)))
    assert "class" not in feat_all.columns
    assert "proxy_ground_truth" not in feat_all.columns


def test_static_ast_guard_forbids_evaluation_label_repo_in_features_and_graph() -> None:
    backend_src = Path(__file__).resolve().parents[2] / "backend" / "src"
    protected_dirs = [backend_src / "features", backend_src / "graph"]
    checked = 0

    for folder in protected_dirs:
        for py_file in folder.rglob("*.py"):
            checked += 1
            source = py_file.read_text(encoding="utf-8")
            assert "EvaluationLabelRepository" not in source, f"Found EvaluationLabelRepository in {py_file}"
            assert "evaluation_labels" not in source, f"Found evaluation_labels table reference in {py_file}"

            tree = ast.parse(source, filename=str(py_file))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        assert "repositories" not in alias.name, f"Unexpected repository import in {py_file}"
                elif isinstance(node, ast.ImportFrom) and node.module:
                    assert "repositories" not in node.module, f"Unexpected repository import in {py_file}"

    assert checked >= 6
