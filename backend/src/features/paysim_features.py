"""Memory-safe vectorized strict-prior-step PaySim causal feature engineering."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from core.config import Settings, get_settings
from core.exceptions import ConfigurationError, DataLeakageError
from core.logging import get_logger
from datasets._split_utils import assert_columns_absent

logger = get_logger(__name__)

CAUSAL_WINDOWS_HOURS: tuple[int, ...] = (6, 24, 72)
VALID_PAYSIM_TRACKS: tuple[str, ...] = ("paysim_pre_tx_causal", "paysim_full_record")
_STEP_SHIFT_BITS: int = 20
_MAX_SUPPORTED_STEP: int = (1 << _STEP_SHIFT_BITS) - 2
_MAX_SUPPORTED_ACCTS: int = (1 << 31) - 1
_PAIR_EVENT_DTYPE = np.dtype([("src", np.int32), ("dst", np.int32), ("step", np.int32)])

_PAYSIM_TX_TYPES: tuple[str, ...] = (
    "CASH_IN",
    "CASH_OUT",
    "DEBIT",
    "PAYMENT",
    "TRANSFER",
)

_BASE_TABULAR_COLS: tuple[str, ...] = (
    "tx_type_CASH_IN",
    "tx_type_CASH_OUT",
    "tx_type_DEBIT",
    "tx_type_PAYMENT",
    "tx_type_TRANSFER",
    "amount",
    "log1p_amount",
    "oldbalanceOrg",
    "oldbalanceDest",
    "orig_is_customer",
    "dest_is_customer",
    "dest_is_merchant",
    "orig_balance_drain_ratio",
    "orig_amount_exceeds_oldbalance",
    "dest_zero_oldbalance",
    "hour_of_day",
)

_FULL_RECORD_ONLY_COLS: tuple[str, ...] = (
    "newbalanceOrig",
    "newbalanceDest",
    "orig_balance_error",
    "dest_balance_error",
)

_WINDOW_GRAPH_COLS: tuple[str, ...] = tuple(
    col
    for w in CAUSAL_WINDOWS_HOURS
    for col in (
        f"orig_out_tx_count_{w}h",
        f"orig_out_amount_sum_{w}h",
        f"orig_out_distinct_dest_{w}h",
        f"orig_in_tx_count_{w}h",
        f"orig_in_amount_sum_{w}h",
        f"orig_net_flow_imbalance_{w}h",
        f"orig_prior_transfer_in_before_cashout_{w}h",
        f"dest_in_tx_count_{w}h",
        f"dest_in_amount_sum_{w}h",
        f"dest_in_distinct_orig_{w}h",
        f"dest_out_tx_count_{w}h",
    )
) + ("pair_tx_count_72h", "reverse_pair_tx_count_72h")

_PAYSIM_FORBIDDEN_IN_FEATURES: tuple[str, ...] = (
    "isFraud",
    "isFlaggedFraud",
    "proxy_ground_truth",
)


def get_paysim_feature_columns(track: str) -> tuple[str, ...]:
    """Return ordered model feature column names `X` for the requested PaySim ablation track."""
    if track not in VALID_PAYSIM_TRACKS:
        raise ConfigurationError(
            f"Unsupported PaySim feature track '{track}'; expected one of {VALID_PAYSIM_TRACKS}."
        )
    if track == "paysim_pre_tx_causal":
        return (*_BASE_TABULAR_COLS, *_WINDOW_GRAPH_COLS)
    return (*_BASE_TABULAR_COLS, *_FULL_RECORD_ONLY_COLS, *_WINDOW_GRAPH_COLS)


def _encode_accounts(origs: Sequence[str], dests: Sequence[str]) -> tuple[dict[str, int], np.ndarray, np.ndarray]:
    """Map account IDs deterministically to dense int32 indices."""
    all_accts = pd.unique(pd.Series([*origs, *dests], dtype="object")).tolist()
    acct_to_id = {str(acct): idx for idx, acct in enumerate(all_accts)}
    orig_ids = np.fromiter((acct_to_id[str(a)] for a in origs), dtype=np.int64, count=len(origs))
    dest_ids = np.fromiter((acct_to_id[str(a)] for a in dests), dtype=np.int64, count=len(dests))
    return acct_to_id, orig_ids, dest_ids


class _SortedCausalCSR:
    """Sorted CSR event store enabling exact O(log deg) vectorized `[t - W, t - 1]` range queries."""

    def __init__(
        self,
        acct_ids: np.ndarray,
        steps: np.ndarray,
        counterparties: np.ndarray,
        amounts: np.ndarray,
        transfer_flags: np.ndarray | None = None,
    ) -> None:
        keys = (acct_ids << _STEP_SHIFT_BITS) | steps
        order = np.argsort(keys, kind="mergesort")
        self.keys = keys[order]
        self.steps = steps[order]
        self.counterparties = counterparties[order]

        sorted_amt = amounts[order]
        self.cum_amt = np.empty(len(sorted_amt) + 1, dtype=np.float64)
        self.cum_amt[0] = 0.0
        np.cumsum(sorted_amt, out=self.cum_amt[1:])

        if transfer_flags is not None:
            sorted_tf = transfer_flags[order].astype(np.int64)
            self.cum_transfer = np.empty(len(sorted_tf) + 1, dtype=np.int64)
            self.cum_transfer[0] = 0
            np.cumsum(sorted_tf, out=self.cum_transfer[1:])
        else:
            self.cum_transfer = None

    def query_bounds(self, acct_ids: np.ndarray, steps: np.ndarray, window: int) -> tuple[np.ndarray, np.ndarray]:
        """Return `(idx_lo, idx_hi)` spanning strictly prior steps `s in [t - window, t - 1]`."""
        unknown_mask = acct_ids < 0
        safe_accts = np.where(unknown_mask, 0, acct_ids)
        q_hi = (safe_accts << _STEP_SHIFT_BITS) | steps
        q_lo = (safe_accts << _STEP_SHIFT_BITS) | np.maximum(0, steps - window)
        idx_hi = np.searchsorted(self.keys, q_hi, side="left")
        idx_lo = np.searchsorted(self.keys, q_lo, side="left")
        idx_hi = np.where(unknown_mask, 0, idx_hi)
        idx_lo = np.where(unknown_mask, 0, idx_lo)
        return idx_lo, idx_hi

    def query_scalar_window(
        self,
        acct_ids: np.ndarray,
        steps: np.ndarray,
        window: int,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Compute counts, amount sums, prior TRANSFER flags, and exact range bounds."""
        idx_lo, idx_hi = self.query_bounds(acct_ids, steps, window)
        counts = (idx_hi - idx_lo).astype(np.float64)
        amt_sums = self.cum_amt[idx_hi] - self.cum_amt[idx_lo]
        if self.cum_transfer is not None:
            tf_counts = (self.cum_transfer[idx_hi] - self.cum_transfer[idx_lo]).astype(np.float64)
        else:
            tf_counts = np.zeros_like(counts)
        return counts, amt_sums, tf_counts, idx_lo, idx_hi

    def query_distinct_counterparties(
        self,
        acct_ids: np.ndarray,
        steps: np.ndarray,
        idx_lo: np.ndarray,
        idx_hi: np.ndarray,
    ) -> np.ndarray:
        """Count distinct counterparties inside `[idx_lo, idx_hi)` with fast O(1) paths for deg <= 1."""
        counts = idx_hi - idx_lo
        result = np.zeros(len(counts), dtype=np.float64)
        one_mask = counts == 1
        result[one_mask] = 1.0

        multi_indices = np.flatnonzero(counts >= 2)
        if len(multi_indices) > 0:
            cache: dict[tuple[int, int, int, int], int] = {}
            cp_arr = self.counterparties
            for pos in multi_indices.tolist():
                aid = int(acct_ids[pos])
                lo = int(idx_lo[pos])
                hi = int(idx_hi[pos])
                key = (aid, int(steps[pos]), lo, hi)
                val = cache.get(key)
                if val is None:
                    val = int(len(np.unique(cp_arr[lo:hi])))
                    cache[key] = val
                result[pos] = float(val)
        return result


class PaySimPriorHistoryIndex:
    """Strictly causal (`step_prior < t`) historical transaction index across PaySim splits."""

    def __init__(
        self,
        steps: np.ndarray,
        orig_strs: Sequence[str],
        dest_strs: Sequence[str],
        amounts: np.ndarray,
        is_transfer: np.ndarray,
    ) -> None:
        if len(steps) > 0:
            max_step = int(np.max(steps))
            min_step = int(np.min(steps))
            if min_step < 1:
                raise DataLeakageError(f"PaySim step must be >= 1, got {min_step}.")
            if max_step > _MAX_SUPPORTED_STEP:
                raise ConfigurationError(f"PaySim step {max_step} exceeds supported range.")

        self.acct_to_id, orig_ids, dest_ids = _encode_accounts(orig_strs, dest_strs)
        if len(self.acct_to_id) > _MAX_SUPPORTED_ACCTS:
            raise ConfigurationError(
                f"Account cardinality ({len(self.acct_to_id)}) exceeds supported int32 CSR capacity."
            )

        self.out_csr = _SortedCausalCSR(
            acct_ids=orig_ids,
            steps=steps,
            counterparties=dest_ids,
            amounts=amounts,
        )
        self.in_csr = _SortedCausalCSR(
            acct_ids=dest_ids,
            steps=steps,
            counterparties=orig_ids,
            amounts=amounts,
            transfer_flags=is_transfer,
        )

        # Compact structured NumPy array `(src, dst, step)` (12 bytes/event; zero Python tuple dicts)
        if len(steps) > 0:
            pair_events = np.empty(len(steps), dtype=_PAIR_EVENT_DTYPE)
            pair_events["src"] = orig_ids.astype(np.int32, copy=False)
            pair_events["dst"] = dest_ids.astype(np.int32, copy=False)
            pair_events["step"] = steps.astype(np.int32, copy=False)
            self.sorted_pair_events = np.sort(pair_events)
        else:
            self.sorted_pair_events = np.empty(0, dtype=_PAIR_EVENT_DTYPE)

    @classmethod
    def from_dataframe(cls, df: pd.DataFrame) -> PaySimPriorHistoryIndex:
        """Build causal history index strictly from non-label transaction columns."""
        if df.empty:
            return cls(
                steps=np.empty(0, dtype=np.int64),
                orig_strs=[],
                dest_strs=[],
                amounts=np.empty(0, dtype=np.float64),
                is_transfer=np.empty(0, dtype=bool),
            )
        steps = df["step"].to_numpy(dtype=np.int64)
        amounts = df["amount"].to_numpy(dtype=np.float64)
        origs = df["nameOrig"].astype(str).tolist()
        dests = df["nameDest"].astype(str).tolist()
        is_transfer = (df["type"].astype(str) == "TRANSFER").to_numpy(dtype=bool)
        return cls(steps=steps, orig_strs=origs, dest_strs=dests, amounts=amounts, is_transfer=is_transfer)

    @classmethod
    def from_split_parquets(cls, split_paths: Sequence[Path]) -> PaySimPriorHistoryIndex:
        """Load ONLY the 5 minimal causal graph columns across split Parquets (zero labels)."""
        cols = ["step", "type", "amount", "nameOrig", "nameDest"]
        frames: list[pd.DataFrame] = []
        for path in split_paths:
            if not path.is_file():
                continue
            pf = pq.ParquetFile(str(path))
            assert_columns_absent(
                pf.schema_arrow.names,
                _PAYSIM_FORBIDDEN_IN_FEATURES,
                context=f"PaySim split Parquet ({path.name}) during feature index build",
            )
            if pf.metadata.num_rows > 0:
                frames.append(pq.read_table(str(path), columns=cols).to_pandas())
        combined = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=cols)
        return cls.from_dataframe(combined)

    def _query_pair_counts(self, src_ids: np.ndarray, dst_ids: np.ndarray, steps: np.ndarray, window: int) -> np.ndarray:
        counts = np.zeros(len(src_ids), dtype=np.float64)
        if len(self.sorted_pair_events) == 0:
            return counts
        valid_mask = (src_ids >= 0) & (dst_ids >= 0)
        if valid_mask.any():
            n_valid = int(valid_mask.sum())
            q_hi = np.empty(n_valid, dtype=_PAIR_EVENT_DTYPE)
            q_lo = np.empty(n_valid, dtype=_PAIR_EVENT_DTYPE)
            v_src = src_ids[valid_mask].astype(np.int32, copy=False)
            v_dst = dst_ids[valid_mask].astype(np.int32, copy=False)
            v_steps = steps[valid_mask].astype(np.int32, copy=False)
            q_hi["src"], q_hi["dst"], q_hi["step"] = v_src, v_dst, v_steps
            q_lo["src"], q_lo["dst"], q_lo["step"] = v_src, v_dst, np.maximum(0, v_steps - window)
            idx_hi = np.searchsorted(self.sorted_pair_events, q_hi, side="left")
            idx_lo = np.searchsorted(self.sorted_pair_events, q_lo, side="left")
            counts[valid_mask] = (idx_hi - idx_lo).astype(np.float64)
        return counts

    def transform_chunk(self, chunk: pd.DataFrame, track: str) -> pd.DataFrame:
        """Compute strictly prior-step (`step_prior < t`) and track-safe features for a chunk."""
        if track not in VALID_PAYSIM_TRACKS:
            raise ConfigurationError(f"Unsupported PaySim feature track '{track}'.")

        feature_cols = list(get_paysim_feature_columns(track))
        if chunk.empty:
            empty_out = pd.DataFrame(columns=["record_id", "source_row_index", "step", *feature_cols])
            return empty_out

        # Metadata columns (never used as features unless transformed cleanly)
        out: dict[str, Any] = {}
        if "record_id" in chunk.columns:
            out["record_id"] = chunk["record_id"].astype(str).to_numpy()
        if "source_row_index" in chunk.columns:
            out["source_row_index"] = chunk["source_row_index"].to_numpy(dtype=np.int64)
        steps = chunk["step"].to_numpy(dtype=np.int64)
        if (steps < 1).any() or (steps > _MAX_SUPPORTED_STEP).any():
            raise ConfigurationError(
                f"Query PaySim steps must fall within [1, {_MAX_SUPPORTED_STEP}]."
            )
        out["step"] = steps

        tx_type_s = chunk["type"].astype(str)
        for tx_type in _PAYSIM_TX_TYPES:
            out[f"tx_type_{tx_type}"] = (tx_type_s == tx_type).to_numpy(dtype=np.float64)

        amount = chunk["amount"].to_numpy(dtype=np.float64)
        old_orig = chunk["oldbalanceOrg"].to_numpy(dtype=np.float64)
        old_dest = chunk["oldbalanceDest"].to_numpy(dtype=np.float64)
        orig_str = chunk["nameOrig"].astype(str)
        dest_str = chunk["nameDest"].astype(str)

        orig_is_cust = orig_str.str.startswith("C").to_numpy(dtype=np.float64)
        dest_is_cust = dest_str.str.startswith("C").to_numpy(dtype=np.float64)
        dest_is_merch = dest_str.str.startswith("M").to_numpy(dtype=np.float64)

        out["amount"] = amount
        out["log1p_amount"] = np.log1p(np.maximum(0.0, amount))
        out["oldbalanceOrg"] = old_orig
        out["oldbalanceDest"] = old_dest
        out["orig_is_customer"] = orig_is_cust
        out["dest_is_customer"] = dest_is_cust
        out["dest_is_merchant"] = dest_is_merch
        out["orig_balance_drain_ratio"] = amount / (np.maximum(0.0, old_orig) + 1.0)
        out["orig_amount_exceeds_oldbalance"] = (amount > old_orig).astype(np.float64)
        out["dest_zero_oldbalance"] = (old_dest == 0.0).astype(np.float64)
        out["hour_of_day"] = (steps % 24).astype(np.float64)

        if track == "paysim_full_record":
            new_orig = chunk["newbalanceOrig"].to_numpy(dtype=np.float64)
            new_dest = chunk["newbalanceDest"].to_numpy(dtype=np.float64)
            is_cash_in = (tx_type_s == "CASH_IN").to_numpy(dtype=bool)
            expected_orig = np.where(is_cash_in, old_orig + amount, old_orig - amount)
            orig_err = np.abs(expected_orig - new_orig)
            dest_err = np.where(dest_is_cust > 0.5, np.abs((old_dest + amount) - new_dest), 0.0)
            out["newbalanceOrig"] = new_orig
            out["newbalanceDest"] = new_dest
            out["orig_balance_error"] = orig_err
            out["dest_balance_error"] = dest_err

        # Strictly prior-step (`step_prior < t`) account & pair graph velocity features
        orig_ids = np.fromiter(
            (self.acct_to_id.get(a, -1) for a in orig_str.tolist()),
            dtype=np.int64,
            count=len(steps),
        )
        dest_ids = np.fromiter(
            (self.acct_to_id.get(a, -1) for a in dest_str.tolist()),
            dtype=np.int64,
            count=len(steps),
        )
        is_cash_out = (tx_type_s == "CASH_OUT").to_numpy(dtype=bool)

        for window in CAUSAL_WINDOWS_HOURS:
            o_out_cnt, o_out_amt, _, o_lo, o_hi = self.out_csr.query_scalar_window(orig_ids, steps, window)
            o_out_dist = self.out_csr.query_distinct_counterparties(orig_ids, steps, o_lo, o_hi)
            o_in_cnt, o_in_amt, o_tf_in_cnt, _, _ = self.in_csr.query_scalar_window(orig_ids, steps, window)

            d_in_cnt, d_in_amt, _, d_lo, d_hi = self.in_csr.query_scalar_window(dest_ids, steps, window)
            d_in_dist = self.in_csr.query_distinct_counterparties(dest_ids, steps, d_lo, d_hi)
            d_out_cnt, _, _, _, _ = self.out_csr.query_scalar_window(dest_ids, steps, window)

            out[f"orig_out_tx_count_{window}h"] = o_out_cnt
            out[f"orig_out_amount_sum_{window}h"] = o_out_amt
            out[f"orig_out_distinct_dest_{window}h"] = o_out_dist
            out[f"orig_in_tx_count_{window}h"] = o_in_cnt
            out[f"orig_in_amount_sum_{window}h"] = o_in_amt
            out[f"orig_net_flow_imbalance_{window}h"] = o_in_amt - o_out_amt
            out[f"orig_prior_transfer_in_before_cashout_{window}h"] = (
                is_cash_out & (o_tf_in_cnt > 0.0)
            ).astype(np.float64)
            out[f"dest_in_tx_count_{window}h"] = d_in_cnt
            out[f"dest_in_amount_sum_{window}h"] = d_in_amt
            out[f"dest_in_distinct_orig_{window}h"] = d_in_dist
            out[f"dest_out_tx_count_{window}h"] = d_out_cnt

        out["pair_tx_count_72h"] = self._query_pair_counts(orig_ids, dest_ids, steps, window=72)
        out["reverse_pair_tx_count_72h"] = self._query_pair_counts(dest_ids, orig_ids, steps, window=72)

        result_df = pd.DataFrame(out)
        assert_columns_absent(
            result_df.columns,
            _PAYSIM_FORBIDDEN_IN_FEATURES,
            context=f"PaySim output matrix ({track})",
        )
        if track == "paysim_pre_tx_causal":
            assert_columns_absent(
                result_df.columns,
                _FULL_RECORD_ONLY_COLS,
                context="paysim_pre_tx_causal output matrix",
            )
        return result_df


def engineer_paysim_features_df(
    df: pd.DataFrame,
    track: str = "paysim_pre_tx_causal",
    history_df: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Compute PaySim feature matrix on an in-memory DataFrame (used by tests & inference).

    Any `isFraud` or `isFlaggedFraud` columns on input are completely ignored and absent from output.
    """
    hist = PaySimPriorHistoryIndex.from_dataframe(df if history_df is None else history_df)
    return hist.transform_chunk(df, track=track)


def build_paysim_feature_matrices(
    processed_paysim_dir: Path | None = None,
    *,
    tracks: Sequence[str] = VALID_PAYSIM_TRACKS,
    chunk_size: int = 250_000,
    settings: Settings | None = None,
) -> dict[str, dict[str, str]]:
    """Stream split Parquets and persist strictly label-free feature matrices to `features/`."""
    active_settings = settings or get_settings()
    base_dir = processed_paysim_dir or (
        active_settings.resolve_path(active_settings.data_processed_dir) / "paysim"
    )
    splits_dir = base_dir / "splits"
    features_dir = base_dir / "features"
    features_dir.mkdir(parents=True, exist_ok=True)

    split_names = ("train", "val", "test")
    split_paths = [splits_dir / f"{s}.parquet" for s in split_names]
    history = PaySimPriorHistoryIndex.from_split_parquets(split_paths)

    output_map: dict[str, dict[str, str]] = {}
    for track in tracks:
        feature_cols = get_paysim_feature_columns(track)
        out_schema = pa.schema(
            [
                pa.field("record_id", pa.string()),
                pa.field("source_row_index", pa.int64()),
                pa.field("step", pa.int64()),
                *[pa.field(col, pa.float64()) for col in feature_cols],
            ]
        )
        track_paths: dict[str, str] = {}

        for split_name in split_names:
            src_path = splits_dir / f"{split_name}.parquet"
            dst_path = features_dir / f"{track}_{split_name}.parquet"
            track_paths[split_name] = str(dst_path)

            writer = pq.ParquetWriter(str(dst_path), out_schema, compression="snappy")
            try:
                if src_path.is_file():
                    pf = pq.ParquetFile(str(src_path))
                    assert_columns_absent(
                        pf.schema_arrow.names,
                        _PAYSIM_FORBIDDEN_IN_FEATURES,
                        context=f"PaySim split ({src_path.name})",
                    )
                    for batch in pf.iter_batches(batch_size=chunk_size):
                        df_chunk = batch.to_pandas()
                        if df_chunk.empty:
                            continue
                        feat_df = history.transform_chunk(df_chunk, track=track)
                        table = pa.Table.from_pandas(feat_df, schema=out_schema, preserve_index=False)
                        writer.write_table(table)
            finally:
                writer.close()

        output_map[track] = track_paths
        logger.info(
            "PaySim feature matrices persisted",
            extra={"extra_fields": {"track": track, "paths": track_paths}},
        )

    return output_map
