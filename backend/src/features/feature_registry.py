"""Honest semantic feature dictionary and group tagging for PaySim and Elliptic."""

from __future__ import annotations

import re
from collections.abc import Sequence

from domain.contracts import StrictBaseModel
from domain.enums import DatasetId, FeatureGroup

_PAYSIM_BASE_TABULAR_SPECS: dict[str, tuple[str, str]] = {
    "tx_type_CASH_IN": ("Transaction Type = CASH_IN", "One-hot indicator for CASH_IN transfer."),
    "tx_type_CASH_OUT": ("Transaction Type = CASH_OUT", "One-hot indicator for CASH_OUT transfer."),
    "tx_type_DEBIT": ("Transaction Type = DEBIT", "One-hot indicator for DEBIT transfer."),
    "tx_type_PAYMENT": ("Transaction Type = PAYMENT", "One-hot indicator for PAYMENT transfer."),
    "tx_type_TRANSFER": ("Transaction Type = TRANSFER", "One-hot indicator for TRANSFER."),
    "amount": ("Transfer Amount", "Transaction value in simulator currency units."),
    "log1p_amount": ("Log(1 + Amount)", "Log-transformed transaction amount stabilizing heavy tails."),
    "oldbalanceOrg": (
        "Origin Pre-Tx Balance",
        "Origin account balance immediately prior to focal transfer.",
    ),
    "oldbalanceDest": (
        "Destination Pre-Tx Balance",
        "Destination account balance immediately prior to focal transfer.",
    ),
    "orig_is_customer": ("Origin Is Customer (C*)", "Indicator that source account begins with prefix 'C'."),
    "dest_is_customer": (
        "Destination Is Customer (C*)",
        "Indicator that target account begins with prefix 'C'.",
    ),
    "dest_is_merchant": (
        "Destination Is Merchant (M*)",
        "Indicator that target account begins with prefix 'M'.",
    ),
    "orig_balance_drain_ratio": (
        "Origin Pre-Tx Balance Drain Ratio",
        "Ratio of transfer amount to origin pre-transaction balance + 1.0.",
    ),
    "orig_amount_exceeds_oldbalance": (
        "Amount Exceeds Origin Balance",
        "Indicator whether focal transfer exceeds origin pre-transaction balance.",
    ),
    "dest_zero_oldbalance": (
        "Destination Pre-Tx Zero Balance",
        "Indicator whether destination pre-transaction balance equals zero.",
    ),
    "hour_of_day": ("Hour of Day (step % 24)", "Cyclical hour within day derived from discrete step."),
}

_PAYSIM_POST_TX_ABLATION_SPECS: dict[str, tuple[str, str]] = {
    "newbalanceOrig": (
        "Origin Post-Tx Balance [Simulator Ablation]",
        "Origin balance recorded after focal transaction (ablation track only).",
    ),
    "newbalanceDest": (
        "Destination Post-Tx Balance [Simulator Ablation]",
        "Destination balance recorded after focal transaction (ablation track only).",
    ),
    "orig_balance_error": (
        "Origin Balance Error [Simulator Ablation]",
        "Discrepancy between expected origin post-balance and recorded newbalanceOrig.",
    ),
    "dest_balance_error": (
        "Destination Balance Error [Simulator Ablation]",
        "Discrepancy between expected destination post-balance and recorded newbalanceDest.",
    ),
}

_ELLIPTIC_TOPOLOGY_SPECS: dict[str, tuple[str, str]] = {
    "tx_in_degree_le_t": (
        "Tx In-Degree in Causal Prefix G<=t",
        "Number of incoming UTXO dependency edges observed up to discrete time_step t.",
    ),
    "tx_out_degree_le_t": (
        "Tx Out-Degree in Causal Prefix G<=t",
        "Number of outgoing UTXO dependency edges observed up to discrete time_step t.",
    ),
    "tx_total_degree_le_t": (
        "Tx Total Degree in Causal Prefix G<=t",
        "Sum of incoming and outgoing edges up to discrete time_step t.",
    ),
    "tx_degree_ratio_le_t": (
        "Tx Out/In Degree Ratio in G<=t",
        "Smoothed ratio (out_degree + 1) / (in_degree + 1) up to time_step t.",
    ),
    "tx_pagerank_le_t": (
        "Tx PageRank in Causal Prefix G<=t",
        "Directed PageRank centrality computed strictly on causal prefix graph G<=t.",
    ),
    "tx_hub_score_le_t": (
        "Tx HITS Hub Score in G<=t",
        "HITS hub centrality score evaluated on causal prefix graph G<=t.",
    ),
    "tx_authority_score_le_t": (
        "Tx HITS Authority Score in G<=t",
        "HITS authority centrality score evaluated on causal prefix graph G<=t.",
    ),
    "tx_undirected_clustering_le_t": (
        "Tx Local Clustering Coefficient in G<=t",
        "Undirected triangle clustering coefficient in causal prefix G<=t.",
    ),
    "tx_core_number_le_t": (
        "Tx K-Core Number in G<=t",
        "Maximal k-core index on simple undirected causal prefix G<=t.",
    ),
    "tx_ego_2hop_size_le_t": (
        "Tx Bounded 2-Hop Ego Size in G<=t",
        "Count of nodes inside bounded 2-hop neighborhood in causal prefix G<=t.",
    ),
    "tx_ego_2hop_density_le_t": (
        "Tx Bounded 2-Hop Ego Density in G<=t",
        "Edge density inside bounded 2-hop undirected neighborhood in G<=t.",
    ),
    "tx_nbr_count_le_t": (
        "Tx 1-Hop Neighbor Count in G<=t",
        "Distinct 1-hop structural neighbors (including unknown nodes) in G<=t.",
    ),
    "tx_nbr_mean_total_degree_le_t": (
        "1-Hop Neighbor Mean Degree in G<=t",
        "Mean total degree across 1-hop neighbors in causal prefix G<=t (label-free).",
    ),
    "tx_nbr_max_pagerank_le_t": (
        "1-Hop Neighbor Max PageRank in G<=t",
        "Maximum causal PageRank among 1-hop neighbors in G<=t (label-free).",
    ),
    "tx_cross_step_in_ratio_le_t": (
        "Cross-Step Historical Input Ratio in G<=t",
        "Fraction of incoming dependencies originating from strictly earlier time_steps (< t).",
    ),
}

_ELLIPTIC_FEAT_RE = re.compile(r"^feat_([0-9]+)$")
_PAYSIM_GRAPH_RE = re.compile(
    r"^(orig|dest)_(out_tx_count|out_amount_sum|out_distinct_dest|in_tx_count|in_amount_sum|"
    r"net_flow_imbalance|prior_transfer_in_before_cashout|in_distinct_orig)_([0-9]+)h$"
)
_PAYSIM_PAIR_RE = re.compile(r"^(pair|reverse_pair)_tx_count_([0-9]+)h$")


class FeatureMetadata(StrictBaseModel):
    """Structured honest metadata describing a single engineered model feature."""

    feature_name: str
    display_label: str
    feature_group: FeatureGroup
    dataset_id: DatasetId
    description: str
    is_anonymized: bool
    causal_rule: str


def get_paysim_feature_metadata(feature_name: str) -> FeatureMetadata:
    """Return honest semantic metadata and group tag for a PaySim feature."""
    if feature_name in _PAYSIM_BASE_TABULAR_SPECS:
        label, desc = _PAYSIM_BASE_TABULAR_SPECS[feature_name]
        return FeatureMetadata(
            feature_name=feature_name,
            display_label=label,
            feature_group=FeatureGroup.TABULAR_DOMAIN,
            dataset_id=DatasetId.PAYSIM,
            description=desc,
            is_anonymized=False,
            causal_rule="focal_pre_transaction_only",
        )
    if feature_name in _PAYSIM_POST_TX_ABLATION_SPECS:
        label, desc = _PAYSIM_POST_TX_ABLATION_SPECS[feature_name]
        return FeatureMetadata(
            feature_name=feature_name,
            display_label=label,
            feature_group=FeatureGroup.TABULAR_DOMAIN,
            dataset_id=DatasetId.PAYSIM,
            description=desc,
            is_anonymized=False,
            causal_rule="post_tx_simulator_ablation_only",
        )

    m = _PAYSIM_GRAPH_RE.match(feature_name)
    if m:
        entity, metric, window = m.group(1), m.group(2), int(m.group(3))
        entity_label = "Origin account" if entity == "orig" else "Destination account"
        metric_labels = {
            "out_tx_count": f"{entity_label} outbound transfers (prior {window}h)",
            "out_amount_sum": f"{entity_label} outbound amount sum (prior {window}h)",
            "out_distinct_dest": f"{entity_label} distinct recipients (prior {window}h)",
            "in_tx_count": f"{entity_label} inbound transfers (prior {window}h)",
            "in_amount_sum": f"{entity_label} inbound amount sum (prior {window}h)",
            "net_flow_imbalance": f"{entity_label} net inbound-minus-outbound flow (prior {window}h)",
            "prior_transfer_in_before_cashout": f"CASH_OUT preceded by TRANSFER receipt (prior {window}h)",
            "in_distinct_orig": f"{entity_label} distinct senders (prior {window}h)",
        }
        label = metric_labels[metric]
        return FeatureMetadata(
            feature_name=feature_name,
            display_label=label,
            feature_group=FeatureGroup.GRAPH_TOPOLOGY,
            dataset_id=DatasetId.PAYSIM,
            description=f"{label} aggregated strictly over prior steps [t-{window}, t-1].",
            is_anonymized=False,
            causal_rule=f"strict_prior_step_lt_t_window_{window}h",
        )

    pm = _PAYSIM_PAIR_RE.match(feature_name)
    if pm:
        kind, window = pm.group(1), int(pm.group(2))
        label = (
            f"Same-direction pair transfers (prior {window}h)"
            if kind == "pair"
            else f"Reverse-direction pair transfers (prior {window}h)"
        )
        return FeatureMetadata(
            feature_name=feature_name,
            display_label=label,
            feature_group=FeatureGroup.GRAPH_TOPOLOGY,
            dataset_id=DatasetId.PAYSIM,
            description=f"{label} aggregated strictly over prior steps [t-{window}, t-1].",
            is_anonymized=False,
            causal_rule=f"strict_prior_step_lt_t_window_{window}h",
        )

    raise KeyError(f"Unknown PaySim feature '{feature_name}'.")


def get_elliptic_feature_metadata(feature_name: str) -> FeatureMetadata:
    """Return honest semantic metadata for Elliptic without fabricating anonymized meanings."""
    if feature_name in ("feat_1", "time_step"):
        return FeatureMetadata(
            feature_name=feature_name,
            display_label="Transaction Time Step (feat_1)",
            feature_group=FeatureGroup.TABULAR_DOMAIN,
            dataset_id=DatasetId.ELLIPTIC,
            description="Discrete ~2-week Bitcoin transaction snapshot step (1..49).",
            is_anonymized=False,
            causal_rule="focal_batch_time_step_t",
        )

    fm = _ELLIPTIC_FEAT_RE.match(feature_name)
    if fm:
        idx = int(fm.group(1))
        if 2 <= idx <= 94:
            return FeatureMetadata(
                feature_name=feature_name,
                display_label=f"Anonymized Local Tx Feature #{idx} (feat_{idx})",
                feature_group=FeatureGroup.ANONYMIZED_LOCAL,
                dataset_id=DatasetId.ELLIPTIC,
                description="Proprietary local Bitcoin transaction feature; semantic identity not published.",
                is_anonymized=True,
                causal_rule="focal_snapshot_local_feature",
            )
        if 95 <= idx <= 166:
            return FeatureMetadata(
                feature_name=feature_name,
                display_label=f"Anonymized 1-Hop Aggregated Feature #{idx} (feat_{idx})",
                feature_group=FeatureGroup.ANONYMIZED_NEIGHBOR_AGG,
                dataset_id=DatasetId.ELLIPTIC,
                description="Proprietary 1-hop transaction neighborhood aggregate; semantic identity not published.",
                is_anonymized=True,
                causal_rule="end_of_timestep_batch_snapshot",
            )

    if feature_name in _ELLIPTIC_TOPOLOGY_SPECS:
        label, desc = _ELLIPTIC_TOPOLOGY_SPECS[feature_name]
        return FeatureMetadata(
            feature_name=feature_name,
            display_label=label,
            feature_group=FeatureGroup.GRAPH_TOPOLOGY,
            dataset_id=DatasetId.ELLIPTIC,
            description=desc,
            is_anonymized=False,
            causal_rule="cumulative_causal_prefix_le_t_label_free",
        )

    raise KeyError(f"Unknown Elliptic feature '{feature_name}'.")


def get_feature_metadata(dataset_id: DatasetId, feature_name: str) -> FeatureMetadata:
    """Dispatch ontology-safe feature metadata lookup by dataset."""
    if dataset_id == DatasetId.PAYSIM:
        return get_paysim_feature_metadata(feature_name)
    return get_elliptic_feature_metadata(feature_name)


def get_feature_catalog(
    dataset_id: DatasetId,
    feature_names: Sequence[str],
) -> list[FeatureMetadata]:
    """Return ordered honest FeatureMetadata entries for a feature column list."""
    return [get_feature_metadata(dataset_id, name) for name in feature_names]


def get_feature_group_map(
    dataset_id: DatasetId,
    feature_names: Sequence[str],
) -> dict[str, FeatureGroup]:
    """Map feature names to FeatureGroup enums for SHAP attribution breakdown."""
    return {name: get_feature_metadata(dataset_id, name).feature_group for name in feature_names}
