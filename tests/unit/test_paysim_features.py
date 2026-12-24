"""Phase 03 unit tests for PaySim rolling causal features, ablation tracks, and feature registry."""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from core.config import Settings
from core.exceptions import ConfigurationError
from datasets.paysim_adapter import PaySimAdapter
from domain.enums import DatasetId, FeatureGroup
from features.feature_registry import (
    get_feature_catalog,
    get_feature_group_map,
    get_paysim_feature_metadata,
)
from features.paysim_features import (
    build_paysim_feature_matrices,
    engineer_paysim_features_df,
    get_paysim_feature_columns,
)
from generate_fixtures import generate_paysim_fixture

_SHA = hashlib.sha256(b"paysim-feature-unit").hexdigest()


def _tx(
    idx: int,
    step: int,
    tx_type: str,
    amount: float,
    orig: str,
    dest: str,
    old_o: float = 10000.0,
    new_o: float = 9000.0,
    old_d: float = 500.0,
    new_d: float = 1500.0,
) -> dict[str, object]:
    return {
        "record_id": f"ps_{_SHA}_{idx:07d}_{idx:016x}",
        "source_row_index": idx,
        "file_sha256": _SHA,
        "step": step,
        "type": tx_type,
        "amount": amount,
        "nameOrig": orig,
        "oldbalanceOrg": old_o,
        "newbalanceOrig": new_o,
        "nameDest": dest,
        "oldbalanceDest": old_d,
        "newbalanceDest": new_d,
    }


def test_paysim_rolling_windows_6_24_72_and_passthrough_accuracy() -> None:
    df = pd.DataFrame(
        [
            # Outside 72h for step=80 (80 - 72 = 8 -> step=7 excluded)
            _tx(0, step=7, tx_type="TRANSFER", amount=100.0, orig="A", dest="X1"),
            # Inside 72h only (step=20: in [8, 79])
            _tx(1, step=20, tx_type="TRANSFER", amount=200.0, orig="A", dest="X2"),
            # Inside 24h & 72h (step=60: in [56, 79])
            _tx(2, step=60, tx_type="TRANSFER", amount=300.0, orig="B", dest="A"),
            # Inside 6h & 24h & 72h (step=75: in [74, 79]) + reverse pair C<-A before A->C
            _tx(3, step=75, tx_type="TRANSFER", amount=400.0, orig="C", dest="A"),
            # Inside 6h exact lower boundary (step=74 = 80 - 6)
            _tx(4, step=74, tx_type="DEBIT", amount=50.0, orig="A", dest="C"),
            # Focal transfer at step=80 (CASH_OUT A -> C)
            _tx(5, step=80, tx_type="CASH_OUT", amount=500.0, orig="A", dest="C"),
            # Same-step transfer at step=80 (MUST be excluded from step=80 history)
            _tx(6, step=80, tx_type="TRANSFER", amount=9999.0, orig="A", dest="X3"),
        ]
    )

    feat_df = engineer_paysim_features_df(df, track="paysim_pre_tx_causal")
    focal = feat_df.loc[feat_df["source_row_index"] == 5].iloc[0]

    # 6h window [74, 79]: A sent step=74 (1 tx, amt 50.0, 1 distinct dest C);
    # A received step=75 from C (TRANSFER 400.0) -> prior transfer before CASH_OUT = 1.0
    assert focal["orig_out_tx_count_6h"] == 1.0
    assert focal["orig_out_amount_sum_6h"] == pytest.approx(50.0)
    assert focal["orig_out_distinct_dest_6h"] == 1.0
    assert focal["orig_in_tx_count_6h"] == 1.0
    assert focal["orig_in_amount_sum_6h"] == pytest.approx(400.0)
    assert focal["orig_net_flow_imbalance_6h"] == pytest.approx(350.0)
    assert focal["orig_prior_transfer_in_before_cashout_6h"] == 1.0

    # 24h window [56, 79]: A received step=60 (300) + step=75 (400) = 700
    assert focal["orig_in_tx_count_24h"] == 2.0
    assert focal["orig_in_amount_sum_24h"] == pytest.approx(700.0)

    # 72h window [8, 79]: A sent step=20 (X2, 200) + step=74 (C, 50); step=7 excluded!
    assert focal["orig_out_tx_count_72h"] == 2.0
    assert focal["orig_out_amount_sum_72h"] == pytest.approx(250.0)
    assert focal["orig_out_distinct_dest_72h"] == 2.0

    # Pair counts (A -> C sent step=74; C -> A reverse sent step=75)
    assert focal["pair_tx_count_72h"] == 1.0
    assert focal["reverse_pair_tx_count_72h"] == 1.0


def test_paysim_feature_registry_and_parquet_pipeline(tmp_path: Path) -> None:
    for track in ("paysim_pre_tx_causal", "paysim_full_record"):
        cols = get_paysim_feature_columns(track)
        catalog = get_feature_catalog(DatasetId.PAYSIM, cols)
        assert len(catalog) == len(cols)
        assert all(not meta.is_anonymized for meta in catalog)
        groups = get_feature_group_map(DatasetId.PAYSIM, cols)
        assert FeatureGroup.GRAPH_TOPOLOGY in set(groups.values())
        assert FeatureGroup.TABULAR_DOMAIN in set(groups.values())

    assert get_paysim_feature_metadata("orig_out_distinct_dest_24h").feature_group == FeatureGroup.GRAPH_TOPOLOGY

    raw_ps = tmp_path / "raw" / "paysim"
    proc_ps = tmp_path / "processed" / "paysim"
    csv_path = generate_paysim_fixture(raw_ps, seed=42, num_rows=90)
    adapter = PaySimAdapter(
        settings=Settings(_env_file=None, project_root=Path(__file__).resolve().parents[2]),
        paysim_dir=raw_ps,
        processed_dir=proc_ps,
        filename=csv_path.name,
    )
    adapter.build_temporal_splits()

    out = build_paysim_feature_matrices(proc_ps, chunk_size=30)
    for track in ("paysim_pre_tx_causal", "paysim_full_record"):
        for split in ("train", "val", "test"):
            p = Path(out[track][split])
            assert p.is_file()
            df_out = pd.read_parquet(p)
            expected_cols = ["record_id", "source_row_index", "step", *get_paysim_feature_columns(track)]
            assert list(df_out.columns) == expected_cols


def test_paysim_step_one_finiteness_and_step_bounds_guard() -> None:
    df_step1 = pd.DataFrame(
        [
            _tx(0, step=1, tx_type="PAYMENT", amount=0.0, orig="C1", dest="M1", old_o=0.0, new_o=0.0, old_d=0.0, new_d=0.0),
            _tx(1, step=1, tx_type="TRANSFER", amount=120.5, orig="C2", dest="C3", old_o=50.0, new_o=0.0, old_d=0.0, new_d=120.5),
        ]
    )
    for track in ("paysim_pre_tx_causal", "paysim_full_record"):
        feat_cols = list(get_paysim_feature_columns(track))
        assert "record_id" not in feat_cols
        assert "nameOrig" not in feat_cols
        assert "nameDest" not in feat_cols
        out = engineer_paysim_features_df(df_step1, track=track)
        arr = out[feat_cols].to_numpy(dtype=np.float64)
        assert np.isfinite(arr).all()
        assert (out["orig_out_tx_count_6h"] == 0.0).all()

    bad_df = pd.DataFrame([_tx(0, step=(1 << 20), tx_type="TRANSFER", amount=10.0, orig="C1", dest="C2")])
    with pytest.raises(ConfigurationError, match="exceeds supported range"):
        engineer_paysim_features_df(bad_df, track="paysim_pre_tx_causal")
