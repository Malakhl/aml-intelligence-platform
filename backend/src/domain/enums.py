"""Canonical enumerations shared across the AML detection platform."""

from enum import StrEnum


class DatasetId(StrEnum):
    PAYSIM = "paysim"
    ELLIPTIC = "elliptic"


class GraphOntology(StrEnum):
    ACCOUNT_TRANSFER_NETWORK = "account_transfer_network"
    TRANSACTION_DEPENDENCY_GRAPH = "transaction_dependency_graph"


class RiskTier(StrEnum):
    LOW = "LOW"
    MEDIUM = "MEDIUM"
    HIGH = "HIGH"
    CRITICAL = "CRITICAL"


class DataSplit(StrEnum):
    TRAIN = "train"
    VAL = "val"
    TEST = "test"


class PaySimTxType(StrEnum):
    CASH_IN = "CASH_IN"
    CASH_OUT = "CASH_OUT"
    DEBIT = "DEBIT"
    PAYMENT = "PAYMENT"
    TRANSFER = "TRANSFER"


class AccountPrefix(StrEnum):
    CUSTOMER = "C"
    MERCHANT = "M"
    UNKNOWN = "UNKNOWN"


class FeatureGroup(StrEnum):
    TABULAR_DOMAIN = "tabular_domain"
    ANONYMIZED_LOCAL = "anonymized_local"
    ANONYMIZED_NEIGHBOR_AGG = "anonymized_neighbor_agg"
    GRAPH_TOPOLOGY = "graph_topology"


class AttributionDirection(StrEnum):
    INCREASES_RISK = "increases_risk"
    DECREASES_RISK = "decreases_risk"
    NEUTRAL = "neutral"


class DispositionStatus(StrEnum):
    PENDING = "PENDING"
    CONFIRMED_SUSPICIOUS = "CONFIRMED_SUSPICIOUS"
    FALSE_POSITIVE = "FALSE_POSITIVE"
    ESCALATED = "ESCALATED"


class LLMProviderKind(StrEnum):
    DETERMINISTIC = "deterministic"
    OLLAMA = "ollama"
    OPENAI = "openai"
    GEMINI = "gemini"


class ExecutionMode(StrEnum):
    """Source of the official report. A separate LLM narrative does not count.

    Rows saved before DETERMINISTIC and MIXED existed use DETERMINISTIC_FALLBACK for every
    deterministic run and LLM for every partial one.
    """

    DETERMINISTIC = "deterministic"
    LLM = "llm"
    MIXED = "mixed"
    DETERMINISTIC_FALLBACK = "deterministic_fallback"
