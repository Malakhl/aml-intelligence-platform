"""Approved wording for verified values, shared by the narrative validator and the fixed template.

These functions only describe a value they are given. They do not read claims or decide anything.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from typing import Any

from domain.enums import DatasetId, FeatureGroup, RiskTier
from features.feature_registry import get_feature_metadata

_TX_TYPE_FEATURE = re.compile(r"tx_type_([A-Z_]+)")
_BALANCE_RATIO = "orig_balance_drain_ratio"
_NEARLY_ALL = 0.95

# Approved meanings for 0/1 features, as computed in `features/paysim_features.py`.
_INDICATOR_MEANINGS: dict[str, tuple[str, str]] = {
    "orig_amount_exceeds_oldbalance": (
        "the amount did not exceed the sender's earlier balance",
        "the amount exceeded the sender's earlier balance",
    ),
    "dest_zero_oldbalance": (
        "the receiver's earlier balance was not zero",
        "the receiver's earlier balance was zero",
    ),
}
_VALUE_MEANINGS: dict[str, str] = {
    "amount": "the amount was {}",
    "oldbalanceOrg": "the sender's earlier balance was {}",
    "oldbalanceDest": "the receiver's earlier balance was {}",
    _BALANCE_RATIO: "the ratio of the amount to the sender's earlier balance plus 1 was {}",
}

NO_TYPOLOGY_TEXT = "No configured typology rule was met."
INDICATOR_LIMIT = "approximate indicator, not proof"
# Shown only while the rule has exactly these conditions, so a changed rule cannot be misdescribed.
_RULE_LIMITS: dict[str, tuple[frozenset[str], str]] = {
    "PAYSIM_RAPID_PASSTHROUGH_LAYERING": (
        frozenset({"min_risk_score", "allowed_tx_types", "min_out_degree_or_amount"}),
        "approximate indicator, not proof that money was moved on",
    ),
}


def format_number(value: float) -> str:
    """Format without exponent or padding: 906270.63 -> 906,270.63 and 100.0 -> 100."""
    if value != 0 and abs(value) < 1e-6:
        return str(value)
    text = f"{value:,.6f}".rstrip("0").rstrip(".")
    return "0" if text == "-0" else text


def format_signed(value: float) -> str:
    return f"{'+' if value > 0 else ''}{format_number(value)}"


def is_number(value: object) -> bool:
    return isinstance(value, int | float) and not isinstance(value, bool)


def join_words(items: Sequence[str], word: str) -> str:
    if len(items) < 3:
        return f" {word} ".join(items)
    return f"{', '.join(items[:-1])}, {word} {items[-1]}"


def approved_meaning(dataset_id: DatasetId, name: str, value: float) -> str | None:
    """Return the approved plain meaning of an observed value, if there is one."""
    if dataset_id == DatasetId.PAYSIM:
        tx_type = _TX_TYPE_FEATURE.fullmatch(name)
        if value in (0, 1):
            if name in _INDICATOR_MEANINGS:
                return _INDICATOR_MEANINGS[name][int(value)]
            if tx_type:
                return f"the transaction type was {'' if value else 'not '}{tx_type.group(1)}"
        if name in _VALUE_MEANINGS:
            text = _VALUE_MEANINGS[name].format(format_number(value))
            if name == _BALANCE_RATIO and _NEARLY_ALL <= value <= 1:
                text += ", so the transaction used nearly all of that balance"
            return text
    return None


def feature_meaning(dataset_id: DatasetId, name: str, value: float) -> str:
    """Say what was observed. The feature name alone can suggest the opposite of its value."""
    meaning = approved_meaning(dataset_id, name, value)
    if meaning is not None:
        return meaning
    metadata = get_feature_metadata(dataset_id, name)
    if metadata.feature_group in {
        FeatureGroup.ANONYMIZED_LOCAL,
        FeatureGroup.ANONYMIZED_NEIGHBOR_AGG,
    }:
        return f"the anonymised feature {name} had the value {format_number(value)}"
    return f'the feature "{metadata.display_label}" ({name}) had the value {format_number(value)}'


def tier_range(tier: RiskTier, limits: Mapping[str, Any]) -> str:
    """Describe the score range that `ml/calibration.py` maps to this tier."""
    low, medium, high = (format_number(limits[k]) for k in ("low_max", "medium_max", "high_max"))
    return {
        RiskTier.LOW: f"below {low}",
        RiskTier.MEDIUM: f"{low} to below {medium}",
        RiskTier.HIGH: f"{medium} to below {high}",
        RiskTier.CRITICAL: f"{high} or more",
    }[tier]


def rule_conditions(typology_id: str, prerequisites: Mapping[str, Any]) -> list[str] | None:
    """Describe the conditions checked by `verifier.py`, or None if one of them is unknown."""
    described: list[str] = []
    for key, limit in prerequisites.items():
        if key == "min_risk_score":
            described.append(f"a score of at least {format_number(limit)}")
        elif key == "allowed_tx_types":
            described.append(f"type {join_words([str(item) for item in limit], 'or')}")
        elif key == "min_out_degree_or_amount" and limit is True:
            described.append("either an amount above zero or an earlier transfer by the sender")
        elif key == "min_degree_threshold":
            described.append(
                f"an account with an in-degree or out-degree of at least {format_number(limit)}"
            )
        elif key == "min_tx_out_degree":
            described.append(f"an out-degree of at least {format_number(limit)}")
        elif key == "min_local_pagerank":
            described.append(f"a PageRank of at least {format_number(limit)}")
        else:
            return None
    if typology_id == "PAYSIM_CYCLIC_ROUND_TRIP":
        described.append("a detected circular pattern")
    return described or None


def rule_limit(typology_id: str, prerequisites: Mapping[str, Any]) -> str:
    """Say what a met rule does not show."""
    expected, limit = _RULE_LIMITS.get(typology_id, (frozenset(), ""))
    return limit if limit and expected == prerequisites.keys() else INDICATOR_LIMIT
