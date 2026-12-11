"""Abstract BaseDatasetAdapter and ontology-safe registry."""

from __future__ import annotations

from abc import ABC, abstractmethod

from core.exceptions import OntologyIsolationError
from domain.contracts import CanonicalRiskAssessment, GraphSubgraphPayload
from domain.enums import DatasetId, GraphOntology


class BaseDatasetAdapter(ABC):
    """Common transaction-analysis interface preserving strict graph ontology separation."""

    dataset_id: DatasetId
    graph_ontology: GraphOntology

    @abstractmethod
    def validate_raw_files(self) -> dict[str, int | bool | str]:
        """Verify raw dataset files, schema integrity, and optional checksums."""

    @abstractmethod
    def build_temporal_splits(self) -> dict[str, str]:
        """Create strict chronological train/val/test partitions without temporal leakage."""

    @abstractmethod
    def extract_subgraph(
        self,
        record_id: str,
        hops: int = 2,
        max_nodes: int = 120,
    ) -> GraphSubgraphPayload:
        """Extract bounded causal k-hop neighborhood matching the dataset's graph ontology."""

    @abstractmethod
    def score_and_explain(
        self,
        record_id: str,
        feature_track: str,
    ) -> CanonicalRiskAssessment:
        """Compute calibrated risk score, local SHAP attributions, and subgraph payload."""


class AdapterRegistry:
    """Registry ensuring each dataset maps to one strictly typed ontology adapter."""

    def __init__(self) -> None:
        self._adapters: dict[DatasetId, BaseDatasetAdapter] = {}

    def register(self, adapter: BaseDatasetAdapter) -> None:
        expected_ontology = (
            GraphOntology.ACCOUNT_TRANSFER_NETWORK
            if adapter.dataset_id == DatasetId.PAYSIM
            else GraphOntology.TRANSACTION_DEPENDENCY_GRAPH
        )
        if adapter.graph_ontology != expected_ontology:
            raise OntologyIsolationError(
                f"Adapter for '{adapter.dataset_id}' declared invalid ontology '{adapter.graph_ontology}'."
            )
        self._adapters[adapter.dataset_id] = adapter

    def get(self, dataset_id: DatasetId) -> BaseDatasetAdapter:
        if dataset_id not in self._adapters:
            raise KeyError(f"No adapter registered for dataset '{dataset_id}'.")
        return self._adapters[dataset_id]

    def registered_datasets(self) -> list[DatasetId]:
        return list(self._adapters.keys())
