"""Honest SHAP attribution translation and group-contribution calculation."""

from __future__ import annotations

from collections.abc import Sequence

from domain.contracts import ShapFeatureAttribution
from domain.enums import AttributionDirection, DatasetId, FeatureGroup
from features.feature_registry import get_feature_group_map, get_feature_metadata


def compute_graph_contribution_ratio(
    dataset_id: DatasetId,
    feature_names: Sequence[str],
    shap_values: Sequence[float],
) -> float:
    """Compute share of `sum(|SHAP|)` attributed to `GRAPH_TOPOLOGY` features in `[0.0, 1.0]`."""
    if len(feature_names) != len(shap_values):
        raise ValueError("feature_names and shap_values lengths must match.")
    group_map = get_feature_group_map(dataset_id, feature_names)
    total_abs = 0.0
    graph_abs = 0.0
    for name, val in zip(feature_names, shap_values):
        abs_val = abs(float(val))
        total_abs += abs_val
        if group_map[name] == FeatureGroup.GRAPH_TOPOLOGY:
            graph_abs += abs_val
    if total_abs <= 1e-12:
        return 0.0
    return round(min(1.0, max(0.0, graph_abs / total_abs)), 6)


def compute_group_shap_breakdown(
    dataset_id: DatasetId,
    feature_names: Sequence[str],
    mean_abs_shap: Sequence[float],
) -> dict[str, float]:
    """Compute normalized global SHAP importance share across FeatureGroup categories."""
    if len(feature_names) != len(mean_abs_shap):
        raise ValueError("feature_names and mean_abs_shap lengths must match.")
    group_map = get_feature_group_map(dataset_id, feature_names)
    totals: dict[str, float] = {fg.value: 0.0 for fg in FeatureGroup}
    grand_total = 0.0
    for name, val in zip(feature_names, mean_abs_shap):
        v = max(0.0, float(val))
        totals[group_map[name].value] += v
        grand_total += v
    if grand_total <= 1e-12:
        return {k: 0.0 for k in totals}
    return {k: round(v / grand_total, 6) for k, v in totals.items()}


def summarize_attribution_shares(
    attributions: Sequence[ShapFeatureAttribution],
) -> dict[str, float]:
    """Compute anonymized and graph-topology `|SHAP|` shares over one shared denominator.

    The denominator is `sum(|SHAP|)` of the SAME supplied attribution set, so both
    shares are directly comparable. Top-k sets and all-feature sets are different
    scopes; `share_scope` names the scope of the returned numbers.
    """
    total_abs = 0.0
    anon_abs = 0.0
    topo_abs = 0.0
    for attr in attributions:
        aval = abs(float(attr.shap_value))
        total_abs += aval
        if attr.feature_group in {FeatureGroup.ANONYMIZED_LOCAL, FeatureGroup.ANONYMIZED_NEIGHBOR_AGG}:
            anon_abs += aval
        elif attr.feature_group == FeatureGroup.GRAPH_TOPOLOGY:
            topo_abs += aval
    if total_abs <= 1e-12:
        return {
            "anonymized_feature_share": 0.0,
            "topology_feature_share": 0.0,
            "total_abs_shap": 0.0,
        }
    return {
        "anonymized_feature_share": round(min(1.0, max(0.0, anon_abs / total_abs)), 6),
        "topology_feature_share": round(min(1.0, max(0.0, topo_abs / total_abs)), 6),
        "total_abs_shap": round(total_abs, 6),
    }


def translate_top_attributions(
    dataset_id: DatasetId,
    feature_names: Sequence[str],
    raw_values: Sequence[float | str | None],
    shap_values: Sequence[float],
    *,
    top_k: int = 10,
) -> list[ShapFeatureAttribution]:
    """Build deterministic top-k ShapFeatureAttribution records sorted by `|shap_value|`."""
    if not (len(feature_names) == len(raw_values) == len(shap_values)):
        raise ValueError("feature_names, raw_values, and shap_values must match in length.")

    group_map = get_feature_group_map(dataset_id, feature_names)
    indexed = sorted(
        enumerate(feature_names),
        key=lambda item: (-abs(float(shap_values[item[0]])), item[1]),
    )[: max(1, top_k)]

    attributions: list[ShapFeatureAttribution] = []
    for idx, fname in indexed:
        meta = get_feature_metadata(dataset_id, fname)
        s_val = float(shap_values[idx])
        if s_val > 1e-9:
            direction = AttributionDirection.INCREASES_RISK
        elif s_val < -1e-9:
            direction = AttributionDirection.DECREASES_RISK
        else:
            direction = AttributionDirection.NEUTRAL

        raw_v = raw_values[idx]
        clean_raw: float | str | None = (
            None
            if raw_v is None
            else (round(float(raw_v), 6) if isinstance(raw_v, (int, float)) else str(raw_v))
        )
        attributions.append(
            ShapFeatureAttribution(
                feature_name=fname,
                display_label=meta.display_label,
                feature_group=group_map[fname],
                raw_value=clean_raw,
                shap_value=round(s_val, 6),
                direction=direction,
            )
        )
    return attributions


def format_shap_explanation_summary(attributions: Sequence[ShapFeatureAttribution]) -> str:
    """Format concise human-readable explanation lines respecting anonymized Elliptic caveats."""
    if not attributions:
        return "No SHAP feature attributions available."
    parts: list[str] = []
    for attr in attributions:
        sign = "+" if attr.shap_value >= 0 else ""
        parts.append(
            f"{attr.display_label} [{attr.feature_group.value}] = {attr.raw_value} "
            f"(SHAP {sign}{attr.shap_value:.4f}, {attr.direction.value})"
        )
    return "; ".join(parts)
