"""Canonical Transaction-Analysis Interface contracts and isolated dual-ontology graph schemas."""

from __future__ import annotations

import hashlib
import math
import re
from collections.abc import Mapping
from typing import Annotated, Any, Literal, Union

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from core.exceptions import OntologyIsolationError
from domain.enums import (
    AccountPrefix,
    AttributionDirection,
    DatasetId,
    FeatureGroup,
    GraphOntology,
    PaySimTxType,
    RiskTier,
)

PAYSIM_RAW_COLUMNS: tuple[str, ...] = (
    "step",
    "type",
    "amount",
    "nameOrig",
    "oldbalanceOrg",
    "newbalanceOrig",
    "nameDest",
    "oldbalanceDest",
    "newbalanceDest",
    "isFraud",
    "isFlaggedFraud",
)

_SHA256_HEX_RE = re.compile(r"^[0-9a-f]{64}$")
_PAYSIM_RECORD_ID_RE = re.compile(r"^ps_[0-9a-f]{64}_[0-9]{7,}_[0-9a-f]{16}$")


def validate_sha256_hex(value: str) -> str:
    """Validate that a string is a lowercase 64-character SHA-256 hex digest."""
    normalized = value.strip().lower()
    if not _SHA256_HEX_RE.match(normalized):
        raise ValueError("Expected a 64-character lowercase hexadecimal SHA-256 digest.")
    return normalized


def canonicalize_paysim_raw_row(raw_row: Mapping[str, Any]) -> str:
    """Serialize all 11 PaySim columns in fixed canonical schema order."""
    missing = [col for col in PAYSIM_RAW_COLUMNS if col not in raw_row]
    if missing:
        raise ValueError(f"Missing PaySim raw columns for record_id digest: {missing}")

    parts: list[str] = []
    for col in PAYSIM_RAW_COLUMNS:
        val = raw_row[col]
        if val is None or isinstance(val, bool):
            raise ValueError(f"PaySim column '{col}' has invalid value '{val}' for record_id digest.")
        if col in {"amount", "oldbalanceOrg", "newbalanceOrig", "oldbalanceDest", "newbalanceDest"}:
            fval = float(val)
            if not math.isfinite(fval):
                raise ValueError(f"PaySim column '{col}' must be finite, got '{val}'.")
            parts.append(f"{fval:.6f}")
        elif col in {"step", "isFraud", "isFlaggedFraud"}:
            if isinstance(val, float):
                if not math.isfinite(val) or not val.is_integer():
                    raise ValueError(f"PaySim integer column '{col}' received non-integer float '{val}'.")
                ival = int(val)
            else:
                sval = str(val).strip()
                if not re.fullmatch(r"-?[0-9]+", sval):
                    raise ValueError(f"PaySim integer column '{col}' received non-integer value '{val}'.")
                ival = int(sval)
            parts.append(str(ival))
        else:
            sval = str(val).strip()
            if not sval:
                raise ValueError(f"PaySim string column '{col}' cannot be empty.")
            parts.append(sval)
    return "|".join(parts)


def compute_paysim_record_id(
    file_sha256: str,
    source_row_index: int,
    raw_row: Mapping[str, Any],
) -> str:
    """Construct a cryptographically collision-resistant PaySim record_id.

    Args:
        file_sha256: Complete 64-hex SHA-256 digest of the immutable raw PaySim CSV file.
        source_row_index: 0-based index of the data row (0 = first row after header).
        raw_row: Mapping containing all 11 raw PaySim columns.
    """
    if source_row_index < 0:
        raise ValueError("source_row_index must be >= 0.")
    clean_file_hash = validate_sha256_hex(file_sha256)
    canonical_row = canonicalize_paysim_raw_row(raw_row)
    row_sha256_16 = hashlib.sha256(canonical_row.encode("utf-8")).hexdigest()[:16]
    return f"ps_{clean_file_hash}_{source_row_index:07d}_{row_sha256_16}"


def format_elliptic_edge_id(source_tx_id: str | int, target_tx_id: str | int) -> str:
    """Construct canonical Elliptic directed dependency edge identifier."""
    src = str(source_tx_id).strip()
    dst = str(target_tx_id).strip()
    if not src or not dst:
        raise ValueError("Elliptic edge endpoints cannot be empty.")
    return f"{src}->{dst}"


class StrictBaseModel(BaseModel):
    """Base Pydantic model forbidding unexpected/leaky extra fields."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)


class PaySimAccountNode(StrictBaseModel):
    """Node in PaySim's account-transfer network representing a financial account."""

    node_kind: Literal["account"] = "account"
    account_id: str = Field(min_length=1)
    account_prefix: AccountPrefix
    in_degree_window: int = Field(ge=0)
    out_degree_window: int = Field(ge=0)
    total_sent_window: float = Field(ge=0.0)
    total_received_window: float = Field(ge=0.0)


class PaySimTransferEdge(StrictBaseModel):
    """Directed edge in PaySim's account-transfer network representing a money transfer."""

    edge_kind: Literal["money_transfer"] = "money_transfer"
    record_id: str
    source_row_index: int = Field(ge=0)
    file_sha256: str
    source_account: str = Field(min_length=1)
    target_account: str = Field(min_length=1)
    step: int = Field(ge=1)
    tx_type: PaySimTxType
    amount: float = Field(ge=0.0)
    is_focal_record: bool = False

    @field_validator("file_sha256")
    @classmethod
    def check_file_sha256(cls, value: str) -> str:
        return validate_sha256_hex(value)

    @field_validator("record_id")
    @classmethod
    def check_record_id_format(cls, value: str) -> str:
        if not _PAYSIM_RECORD_ID_RE.match(value):
            raise ValueError(
                "PaySim record_id must follow ps_{file_sha256}_{source_row_index:07d}_{row_sha256_16}."
            )
        return value

    @model_validator(mode="after")
    def check_file_hash_matches_record_id(self) -> PaySimTransferEdge:
        expected_prefix = f"ps_{self.file_sha256}_{self.source_row_index:07d}_"
        if not self.record_id.startswith(expected_prefix):
            raise ValueError(
                "PaySimTransferEdge record_id prefix must match file_sha256 and source_row_index."
            )
        return self


class NetworkXSubgraphMetrics(StrictBaseModel):
    """Live ego-network centrality and connectivity metrics computed via `networkx.DiGraph`."""

    node_count: int = Field(ge=0)
    edge_count: int = Field(ge=0)
    density: float = Field(ge=0.0, le=1.0)
    weakly_connected_components: int = Field(ge=0)
    pagerank: dict[str, float] = Field(default_factory=dict)
    in_degree_centrality: dict[str, float] = Field(default_factory=dict)
    out_degree_centrality: dict[str, float] = Field(default_factory=dict)
    focal_metrics: dict[str, Any] = Field(default_factory=dict)


class PaySimAccountGraphPayload(StrictBaseModel):
    """Isolated graph subgraph payload for PaySim (financial accounts + money transfers)."""

    graph_ontology: Literal["account_transfer_network"] = "account_transfer_network"
    focal_record_id: str = Field(min_length=1)
    hop_depth: int = Field(ge=1, le=3)
    truncated: bool = False
    nodes: list[PaySimAccountNode]
    edges: list[PaySimTransferEdge]
    networkx_metrics: NetworkXSubgraphMetrics | None = None


class EllipticTxNode(StrictBaseModel):
    """Node in Elliptic's transaction-dependency graph representing a Bitcoin transaction."""

    node_kind: Literal["bitcoin_transaction"] = "bitcoin_transaction"
    tx_id: str = Field(min_length=1)
    time_step: int = Field(ge=1, le=49)
    label_at_evaluation: Literal["masked_for_inference"] = "masked_for_inference"
    in_degree: int = Field(ge=0)
    out_degree: int = Field(ge=0)
    local_pagerank: float = Field(ge=0.0)
    is_focal_record: bool = False


class EllipticFlowEdge(StrictBaseModel):
    """Directed edge in Elliptic representing a UTXO payment-flow relationship between transactions."""

    edge_kind: Literal["transaction_dependency"] = "transaction_dependency"
    edge_id: str = Field(min_length=3)
    source_tx_id: str = Field(min_length=1)
    target_tx_id: str = Field(min_length=1)
    source_time_step: int = Field(ge=1, le=49)
    target_time_step: int = Field(ge=1, le=49)
    is_cross_step: bool = False

    @model_validator(mode="after")
    def validate_edge_consistency(self) -> EllipticFlowEdge:
        expected_id = format_elliptic_edge_id(self.source_tx_id, self.target_tx_id)
        if self.edge_id != expected_id:
            raise ValueError(f"edge_id '{self.edge_id}' must equal '{expected_id}'.")
        if self.is_cross_step != (self.source_time_step != self.target_time_step):
            raise ValueError("is_cross_step must match whether source_time_step != target_time_step.")
        return self


class EllipticTxGraphPayload(StrictBaseModel):
    """Isolated graph subgraph payload for Elliptic (Bitcoin transactions + UTXO flow edges)."""

    graph_ontology: Literal["transaction_dependency_graph"] = "transaction_dependency_graph"
    focal_record_id: str = Field(min_length=1)
    hop_depth: int = Field(ge=1, le=3)
    truncated: bool = False
    nodes: list[EllipticTxNode]
    edges: list[EllipticFlowEdge]
    networkx_metrics: NetworkXSubgraphMetrics | None = None


GraphSubgraphPayload = Annotated[
    Union[PaySimAccountGraphPayload, EllipticTxGraphPayload],
    Field(discriminator="graph_ontology"),
]


class ShapFeatureAttribution(StrictBaseModel):
    """Single SHAP local attribution entry for a risk assessment."""

    feature_name: str = Field(min_length=1)
    display_label: str = Field(min_length=1)
    feature_group: FeatureGroup
    raw_value: float | str | None
    shap_value: float
    direction: AttributionDirection


class CanonicalRiskAssessment(StrictBaseModel):
    """Unified transaction/node risk-analysis envelope enforcing strict ontology isolation.

    Contains ZERO ground-truth labels (`isFraud`, `class`, `proxy_ground_truth`).
    """

    dataset_id: DatasetId
    record_id: str = Field(min_length=1)
    entity_focus_label: str = Field(min_length=1)
    graph_ontology: GraphOntology
    temporal_index: int = Field(ge=1)
    split: str | None = None
    model_run_id: str = Field(min_length=1)
    raw_probability: float = Field(ge=0.0, le=1.0)
    calibrated_probability: float = Field(ge=0.0, le=1.0)
    risk_score: float = Field(ge=0.0, le=100.0)
    risk_tier: RiskTier
    label_semantics_disclaimer: str = Field(min_length=10)
    shap_base_value: float
    top_attributions: list[ShapFeatureAttribution]
    graph_contribution_ratio: float = Field(ge=0.0, le=1.0)
    subgraph: GraphSubgraphPayload

    @model_validator(mode="after")
    def enforce_ontology_and_focal_consistency(self) -> CanonicalRiskAssessment:
        if self.dataset_id == DatasetId.PAYSIM:
            if (
                self.graph_ontology != GraphOntology.ACCOUNT_TRANSFER_NETWORK
                or not isinstance(self.subgraph, PaySimAccountGraphPayload)
            ):
                raise OntologyIsolationError(
                    "PaySim assessment must use account_transfer_network and PaySimAccountGraphPayload."
                )
        elif self.dataset_id == DatasetId.ELLIPTIC:
            if (
                self.graph_ontology != GraphOntology.TRANSACTION_DEPENDENCY_GRAPH
                or not isinstance(self.subgraph, EllipticTxGraphPayload)
            ):
                raise OntologyIsolationError(
                    "Elliptic assessment must use transaction_dependency_graph and EllipticTxGraphPayload."
                )

        if self.subgraph.focal_record_id != self.record_id:
            raise ValueError(
                f"Subgraph focal_record_id '{self.subgraph.focal_record_id}' "
                f"does not match assessment record_id '{self.record_id}'."
            )
        return self


class EvaluationLabelAuditDTO(StrictBaseModel):
    """Isolated research-audit DTO served strictly via EvaluationLabelRepository."""

    dataset_id: DatasetId
    record_id: str
    split: str
    proxy_ground_truth: str
    label_source: str
