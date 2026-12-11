"""Deterministic graph pattern detection across isolated PaySim and Elliptic ontologies.

Detects six structural AML investigation heuristics without conflating ontologies:
1. LAYERING (chronological multi-hop transfer chains / UTXO peeling chains)
2. SMURFING_STRUCTURING (bounded-window structured splitting or aggregation)
3. CIRCULAR_TRANSACTIONS (bounded simple directed cycles up to max_cycle_length)
4. FAN_IN (concentrated multi-source convergence onto a hub)
5. FAN_OUT (concentrated dispersion from a hub to multiple targets)
6. RAPID_TRANSFERS (short-interval bursts or rapid inbound->outbound pass-throughs)

Computational Complexity & Guardrails:
- Evaluated subgraph size is capped at `max_nodes_evaluated` (default 150) prior to
  combinatorial walks.
- Simple cycle enumeration restricts canonical start-node ordering (`nbr >= start`) and
  maximum path depth `max_cycle_length` (default 4) with early exit at `max_cycles_returned`
  (default 20), bounding worst-case walk cost to O(V_cap * d_max^(L-1)).
- Layering chain search enforces monotonic step ordering and bounds DFS depth to
  `max_chain_hops` (default 5) with early exit at `max_chains_returned` (default 25).
- Limitations: Detected graph patterns are deterministic investigative heuristics, NEVER proof
  of money laundering, beneficial ownership, or criminal intent.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from enum import StrEnum
from typing import Any

from core.config import Settings, get_settings
from core.exceptions import ConfigurationError
from domain.contracts import (
    EllipticTxGraphPayload,
    GraphSubgraphPayload,
    PaySimAccountGraphPayload,
    StrictBaseModel,
)
from domain.enums import DatasetId, GraphOntology
from pydantic import Field


class PatternType(StrEnum):
    LAYERING = "LAYERING"
    SMURFING_STRUCTURING = "SMURFING_STRUCTURING"
    CIRCULAR_TRANSACTIONS = "CIRCULAR_TRANSACTIONS"
    FAN_IN = "FAN_IN"
    FAN_OUT = "FAN_OUT"
    RAPID_TRANSFERS = "RAPID_TRANSFERS"


@dataclass(frozen=True)
class _NormEdge:
    edge_id: str
    src: str
    dst: str
    step: int
    src_step: int
    amount: float | None = None


class PatternDetectionFinding(StrictBaseModel):
    """Structured deterministic evidence record for one detected graph pattern."""

    case_id: str
    dataset_id: DatasetId
    graph_ontology: GraphOntology
    pattern_type: PatternType
    involved_nodes: list[str] = Field(min_length=1)
    relevant_edges: list[str] = Field(min_length=1)
    amounts: dict[str, float]
    metrics: dict[str, float | int | bool | str]
    temporal_window: str
    detection_rule: str
    evidence_details: str
    rule_strength: float = Field(ge=0.0, le=1.0)
    disclaimer: str


class PatternDetectionReport(StrictBaseModel):
    """Complete deterministic pattern-detection summary for a bounded causal subgraph."""

    case_id: str
    dataset_id: DatasetId
    graph_ontology: GraphOntology
    node_count_evaluated: int = Field(ge=0)
    edge_count_evaluated: int = Field(ge=0)
    patterns_detected: list[PatternDetectionFinding]
    pattern_counts: dict[str, int]
    truncated_by_complexity_guard: bool = False
    disclaimer: str
    complexity_notes: str
    limitations: list[str]


_DEFAULT_LIMITATIONS: list[str] = [
    "Deterministic graph heuristics are investigative signals only and NOT proof of money laundering.",
    "Evaluations are strictly bounded to the extracted causal k-hop subgraph (max_nodes_evaluated guard).",
    "Cycle and layering DFS depth are capped (max_cycle_length / max_chain_hops) to prevent exponential runtime.",
    "Benign domain behaviors (merchant settlements, exchange batch payouts) can match structural motifs.",
]


def _load_pattern_config(
    settings: Settings | None = None,
    typologies_cfg: dict[str, Any] | None = None,
) -> dict[str, Any]:
    cfg = typologies_cfg
    if cfg is None:
        active_settings = settings or get_settings()
        cfg = active_settings.load_yaml_config("typologies.yaml")
    section = cfg.get("pattern_detection")
    if not isinstance(section, dict):
        raise ConfigurationError("Missing `pattern_detection` section in config/typologies.yaml.")
    return section


def _rule_strength(observed: float, threshold: float) -> float:
    denom = max(1.0, float(threshold))
    ratio = max(0.0, float(observed) - float(threshold)) / denom
    return round(min(1.0, 0.55 + 0.45 * min(1.0, ratio)), 4)


def _bound_edges_by_nodes(
    node_ids: list[str],
    edges: list[_NormEdge],
    max_nodes: int,
    priority_nodes: Sequence[str] = (),
) -> tuple[list[str], list[_NormEdge], bool]:
    truncated = len(node_ids) > max_nodes
    ordered: list[str] = []
    seen: set[str] = set()
    node_set_all = set(node_ids)
    for nid in [*priority_nodes, *node_ids]:
        if nid in node_set_all and nid not in seen:
            seen.add(nid)
            ordered.append(nid)
    capped = ordered[:max_nodes]
    kept_nodes = set(capped)
    filtered = [e for e in edges if e.src in kept_nodes and e.dst in kept_nodes]
    return capped, filtered, truncated


def _find_chronological_chains(
    edges: list[_NormEdge],
    *,
    min_chain_edges: int,
    max_chain_hops: int,
    max_chains: int,
    min_amount: float = 0.0,
    max_step_gap: int | None = None,
) -> tuple[list[list[_NormEdge]], bool]:
    """Bounded DFS finding simple chronological paths e1 -> e2 -> ... -> ek."""
    adj: dict[str, list[_NormEdge]] = {}
    for edge in sorted(edges, key=lambda e: (e.step, e.edge_id)):
        if edge.src == edge.dst:
            continue
        if edge.amount is not None and edge.amount < min_amount:
            continue
        adj.setdefault(edge.src, []).append(edge)

    results: list[list[_NormEdge]] = []
    truncated = False

    def _dfs(current_node: str, visited_nodes: set[str], path: list[_NormEdge]) -> None:
        nonlocal truncated
        if truncated:
            return
        if len(path) >= min_chain_edges:
            results.append(list(path))
            if len(results) >= max_chains:
                truncated = True
                return
        if len(path) >= max_chain_hops:
            return
        last_step = path[-1].step if path else None
        for nxt in adj.get(current_node, ()):
            if nxt.dst in visited_nodes:
                continue
            if last_step is not None:
                if nxt.step < last_step:
                    continue
                if max_step_gap is not None and (nxt.step - last_step) > max_step_gap:
                    continue
            visited_nodes.add(nxt.dst)
            path.append(nxt)
            _dfs(nxt.dst, visited_nodes, path)
            path.pop()
            visited_nodes.remove(nxt.dst)
            if truncated:
                return

    for start_node in sorted(adj.keys()):
        _dfs(start_node, {start_node}, [])
        if truncated:
            break

    return results, truncated


def _find_bounded_cycles(
    edges: list[_NormEdge],
    *,
    min_cycle_edges: int,
    max_cycle_length: int,
    max_cycles: int,
) -> tuple[list[list[_NormEdge]], bool]:
    """Bounded simple directed cycle search using canonical start-node symmetry breaking."""
    adj: dict[str, list[_NormEdge]] = {}
    for edge in sorted(edges, key=lambda e: (e.step, e.edge_id)):
        if edge.src == edge.dst:
            continue
        adj.setdefault(edge.src, []).append(edge)

    cycles: list[list[_NormEdge]] = []
    truncated = False

    def _dfs(
        start: str,
        current: str,
        visited: set[str],
        path: list[_NormEdge],
    ) -> None:
        nonlocal truncated
        if truncated:
            return
        for edge in adj.get(current, ()):
            nxt = edge.dst
            if nxt == start:
                cand = [*path, edge]
                if len(cand) >= min_cycle_edges:
                    cycles.append(cand)
                    if len(cycles) >= max_cycles:
                        truncated = True
                        return
            elif nxt > start and nxt not in visited and len(path) + 1 < max_cycle_length:
                visited.add(nxt)
                path.append(edge)
                _dfs(start, nxt, visited, path)
                path.pop()
                visited.remove(nxt)
                if truncated:
                    return

    for start_node in sorted(adj.keys()):
        _dfs(start_node, start_node, {start_node}, [])
        if truncated:
            break

    return cycles, truncated


def _sliding_window_max(
    edges: list[_NormEdge],
    window_span: int,
) -> list[_NormEdge]:
    """Return the largest sliding-window subset of sorted edges within `window_span` steps."""
    if not edges:
        return []
    ordered = sorted(edges, key=lambda e: (e.step, e.edge_id))
    best: list[_NormEdge] = []
    left = 0
    for right in range(len(ordered)):
        while ordered[right].step - ordered[left].step > window_span:
            left += 1
        window_slice = ordered[left : right + 1]
        if len(window_slice) > len(best):
            best = window_slice
    return best


def _ordered_unique_nodes(edges: list[_NormEdge], seed_nodes: list[str] | None = None) -> list[str]:
    seen: list[str] = []
    for n in (seed_nodes or []):
        if n not in seen:
            seen.append(n)
    for e in edges:
        for n in (e.src, e.dst):
            if n not in seen:
                seen.append(n)
    return seen


def _build_amounts_dict(edges: list[_NormEdge], dataset_id: DatasetId) -> dict[str, float]:
    if dataset_id != DatasetId.PAYSIM:
        return {}
    vals = [float(e.amount) for e in edges if e.amount is not None]
    if not vals:
        return {}
    return {
        "total_amount": round(sum(vals), 2),
        "mean_amount": round(sum(vals) / len(vals), 2),
        "max_amount": round(max(vals), 2),
        "min_amount": round(min(vals), 2),
    }


def _step_span_text(edges: list[_NormEdge], unit: str) -> str:
    steps = [e.step for e in edges] + [e.src_step for e in edges]
    lo, hi = min(steps), max(steps)
    return f"{unit} {lo}..{hi} (span={hi - lo})"


def detect_paysim_patterns(
    subgraph: PaySimAccountGraphPayload,
    pattern_cfg: dict[str, Any],
) -> PatternDetectionReport:
    """Run all 6 deterministic AML pattern checks on a PaySim account-transfer subgraph."""
    limits = pattern_cfg["complexity_limits"]
    ps_cfg = pattern_cfg["paysim"]
    disclaimer = str(pattern_cfg["disclaimer"]).strip()

    raw_nodes = [n.account_id for n in subgraph.nodes]
    raw_edges = [
        _NormEdge(
            edge_id=e.record_id,
            src=e.source_account,
            dst=e.target_account,
            step=e.step,
            src_step=e.step,
            amount=float(e.amount),
        )
        for e in subgraph.edges
    ]

    focal_edges = [e for e in subgraph.edges if e.is_focal_record]
    priority = [n for e in focal_edges for n in (e.source_account, e.target_account)]
    nodes, edges, guard_truncated = _bound_edges_by_nodes(
        raw_nodes, raw_edges, int(limits["max_nodes_evaluated"]), priority_nodes=priority
    )

    findings: list[PatternDetectionFinding] = []
    dataset_id = DatasetId.PAYSIM
    ontology = GraphOntology.ACCOUNT_TRANSFER_NETWORK
    case_id = subgraph.focal_record_id

    # 1. LAYERING (multi-hop chronological chain)
    lay_cfg = ps_cfg["layering"]
    chains, ch_trunc = _find_chronological_chains(
        edges,
        min_chain_edges=int(lay_cfg["min_chain_edges"]),
        max_chain_hops=int(limits["max_chain_hops"]),
        max_chains=int(limits["max_chains_returned"]),
        min_amount=float(lay_cfg["min_chain_amount"]),
        max_step_gap=int(lay_cfg["max_step_gap_per_hop"]),
    )
    guard_truncated = guard_truncated or ch_trunc
    if chains:
        best_chain = max(
            chains,
            key=lambda ch: (len(ch), sum(float(e.amount or 0.0) for e in ch)),
        )
        amts = _build_amounts_dict(best_chain, dataset_id)
        findings.append(
            PatternDetectionFinding(
                case_id=case_id,
                dataset_id=dataset_id,
                graph_ontology=ontology,
                pattern_type=PatternType.LAYERING,
                involved_nodes=_ordered_unique_nodes(best_chain),
                relevant_edges=[e.edge_id for e in best_chain],
                amounts=amts,
                metrics={
                    "chain_edge_count": len(best_chain),
                    "min_hop_amount": amts.get("min_amount", 0.0),
                    "step_span": max(e.step for e in best_chain) - min(e.step for e in best_chain),
                },
                temporal_window=_step_span_text(best_chain, "steps"),
                detection_rule=(
                    f"chain_edges >= {lay_cfg['min_chain_edges']}, "
                    f"hop_amount >= {lay_cfg['min_chain_amount']}, "
                    f"step_gap <= {lay_cfg['max_step_gap_per_hop']}h"
                ),
                evidence_details=(
                    f"Sequential {len(best_chain)}-hop transfer chain across accounts "
                    f"{' -> '.join(_ordered_unique_nodes(best_chain))} totaling {amts.get('total_amount', 0.0):.2f}."
                ),
                rule_strength=_rule_strength(len(best_chain), float(lay_cfg["min_chain_edges"])),
                disclaimer=disclaimer,
            )
        )

    # Index inbound/outbound edges per account for Smurfing, Fan-in, Fan-out, and Rapid Transfers
    in_by_node: dict[str, list[_NormEdge]] = {}
    out_by_node: dict[str, list[_NormEdge]] = {}
    all_by_node: dict[str, list[_NormEdge]] = {}
    for edge in edges:
        out_by_node.setdefault(edge.src, []).append(edge)
        in_by_node.setdefault(edge.dst, []).append(edge)
        all_by_node.setdefault(edge.src, []).append(edge)
        all_by_node.setdefault(edge.dst, []).append(edge)

    # 2. SMURFING_STRUCTURING (multiple bounded small-ticket legs aggregating/splitting)
    sm_cfg = ps_cfg["smurfing"]
    max_leg_amt = float(sm_cfg["max_single_tx_amount"])
    min_split_cnt = int(sm_cfg["min_split_count"])
    min_tot_struct = float(sm_cfg["min_total_structured_amount"])
    sm_win = int(sm_cfg["window_hours"])

    best_smurf: tuple[str, str, list[_NormEdge], float] | None = None
    for role, mapping in (("inbound", in_by_node), ("outbound", out_by_node)):
        for acct, acct_edges in sorted(mapping.items()):
            small_legs = [e for e in acct_edges if (e.amount or 0.0) <= max_leg_amt]
            win_edges = _sliding_window_max(small_legs, sm_win)
            tot_amt = sum(float(e.amount or 0.0) for e in win_edges)
            if len(win_edges) >= min_split_cnt and tot_amt >= min_tot_struct:
                if best_smurf is None or (len(win_edges), tot_amt) > (len(best_smurf[2]), best_smurf[3]):
                    best_smurf = (acct, role, win_edges, tot_amt)

    if best_smurf is not None:
        hub_acct, role, win_edges, tot_amt = best_smurf
        amts = _build_amounts_dict(win_edges, dataset_id)
        findings.append(
            PatternDetectionFinding(
                case_id=case_id,
                dataset_id=dataset_id,
                graph_ontology=ontology,
                pattern_type=PatternType.SMURFING_STRUCTURING,
                involved_nodes=_ordered_unique_nodes(win_edges, [hub_acct]),
                relevant_edges=[e.edge_id for e in win_edges],
                amounts=amts,
                metrics={
                    "hub_account": hub_acct,
                    "direction": role,
                    "structured_tx_count": len(win_edges),
                    "window_hours": sm_win,
                },
                temporal_window=_step_span_text(win_edges, "steps"),
                detection_rule=(
                    f"count(amount <= {max_leg_amt}) >= {min_split_cnt} & "
                    f"total >= {min_tot_struct} within {sm_win}h"
                ),
                evidence_details=(
                    f"Account {hub_acct} had {len(win_edges)} structured {role} legs "
                    f"(each <= {max_leg_amt:.2f}) totaling {tot_amt:.2f} within {sm_win}h."
                ),
                rule_strength=_rule_strength(len(win_edges), float(min_split_cnt)),
                disclaimer=disclaimer,
            )
        )

    # 3. CIRCULAR_TRANSACTIONS (bounded cycles)
    cyc_cfg = ps_cfg["circular"]
    cycles, cy_trunc = _find_bounded_cycles(
        edges,
        min_cycle_edges=int(cyc_cfg["min_cycle_edges"]),
        max_cycle_length=int(limits["max_cycle_length"]),
        max_cycles=int(limits["max_cycles_returned"]),
    )
    guard_truncated = guard_truncated or cy_trunc
    qualifying_cycles = [
        c
        for c in cycles
        if sum(float(e.amount or 0.0) for e in c) >= float(cyc_cfg["min_cycle_total_amount"])
    ]
    if qualifying_cycles:
        best_cyc = max(
            qualifying_cycles,
            key=lambda c: (sum(float(e.amount or 0.0) for e in c), -len(c)),
        )
        amts = _build_amounts_dict(best_cyc, dataset_id)
        cyc_nodes = [e.src for e in best_cyc]
        findings.append(
            PatternDetectionFinding(
                case_id=case_id,
                dataset_id=dataset_id,
                graph_ontology=ontology,
                pattern_type=PatternType.CIRCULAR_TRANSACTIONS,
                involved_nodes=cyc_nodes,
                relevant_edges=[e.edge_id for e in best_cyc],
                amounts=amts,
                metrics={
                    "cycle_length": len(best_cyc),
                    "unique_accounts_in_cycle": len(set(cyc_nodes)),
                },
                temporal_window=_step_span_text(best_cyc, "steps"),
                detection_rule=(
                    f"{cyc_cfg['min_cycle_edges']} <= cycle_length <= {limits['max_cycle_length']} & "
                    f"cycle_total >= {cyc_cfg['min_cycle_total_amount']}"
                ),
                evidence_details=(
                    f"Directed cycle of length {len(best_cyc)} across {' -> '.join([*cyc_nodes, cyc_nodes[0]])} "
                    f"with total cycled value {amts.get('total_amount', 0.0):.2f}."
                ),
                rule_strength=_rule_strength(
                    amts.get("total_amount", 0.0), float(cyc_cfg["min_cycle_total_amount"])
                ),
                disclaimer=disclaimer,
            )
        )

    # 4. FAN_IN
    fi_cfg = ps_cfg["fan_in"]
    best_fan_in: tuple[str, list[_NormEdge], int, float] | None = None
    for acct, acct_edges in sorted(in_by_node.items()):
        uniq_src = len({e.src for e in acct_edges})
        tot_in = sum(float(e.amount or 0.0) for e in acct_edges)
        if (
            len(acct_edges) >= int(fi_cfg["min_in_degree"])
            and uniq_src >= int(fi_cfg["min_unique_sources"])
            and tot_in >= float(fi_cfg["min_total_inbound_amount"])
        ):
            if best_fan_in is None or (uniq_src, tot_in) > (best_fan_in[2], best_fan_in[3]):
                best_fan_in = (acct, acct_edges, uniq_src, tot_in)

    if best_fan_in is not None:
        hub_acct, acct_edges, uniq_src, tot_in = best_fan_in
        amts = _build_amounts_dict(acct_edges, dataset_id)
        findings.append(
            PatternDetectionFinding(
                case_id=case_id,
                dataset_id=dataset_id,
                graph_ontology=ontology,
                pattern_type=PatternType.FAN_IN,
                involved_nodes=_ordered_unique_nodes(acct_edges, [hub_acct]),
                relevant_edges=[e.edge_id for e in acct_edges],
                amounts=amts,
                metrics={
                    "hub_account": hub_acct,
                    "inbound_edge_count": len(acct_edges),
                    "unique_source_accounts": uniq_src,
                },
                temporal_window=_step_span_text(acct_edges, "steps"),
                detection_rule=(
                    f"in_degree >= {fi_cfg['min_in_degree']}, "
                    f"unique_sources >= {fi_cfg['min_unique_sources']}, "
                    f"inbound_amount >= {fi_cfg['min_total_inbound_amount']}"
                ),
                evidence_details=(
                    f"Fan-in hub {hub_acct} received {len(acct_edges)} transfers from "
                    f"{uniq_src} distinct senders totaling {tot_in:.2f}."
                ),
                rule_strength=_rule_strength(uniq_src, float(fi_cfg["min_unique_sources"])),
                disclaimer=disclaimer,
            )
        )

    # 5. FAN_OUT
    fo_cfg = ps_cfg["fan_out"]
    best_fan_out: tuple[str, list[_NormEdge], int, float] | None = None
    for acct, acct_edges in sorted(out_by_node.items()):
        uniq_dst = len({e.dst for e in acct_edges})
        tot_out = sum(float(e.amount or 0.0) for e in acct_edges)
        if (
            len(acct_edges) >= int(fo_cfg["min_out_degree"])
            and uniq_dst >= int(fo_cfg["min_unique_targets"])
            and tot_out >= float(fo_cfg["min_total_outbound_amount"])
        ):
            if best_fan_out is None or (uniq_dst, tot_out) > (best_fan_out[2], best_fan_out[3]):
                best_fan_out = (acct, acct_edges, uniq_dst, tot_out)

    if best_fan_out is not None:
        hub_acct, acct_edges, uniq_dst, tot_out = best_fan_out
        amts = _build_amounts_dict(acct_edges, dataset_id)
        findings.append(
            PatternDetectionFinding(
                case_id=case_id,
                dataset_id=dataset_id,
                graph_ontology=ontology,
                pattern_type=PatternType.FAN_OUT,
                involved_nodes=_ordered_unique_nodes(acct_edges, [hub_acct]),
                relevant_edges=[e.edge_id for e in acct_edges],
                amounts=amts,
                metrics={
                    "hub_account": hub_acct,
                    "outbound_edge_count": len(acct_edges),
                    "unique_target_accounts": uniq_dst,
                },
                temporal_window=_step_span_text(acct_edges, "steps"),
                detection_rule=(
                    f"out_degree >= {fo_cfg['min_out_degree']}, "
                    f"unique_targets >= {fo_cfg['min_unique_targets']}, "
                    f"outbound_amount >= {fo_cfg['min_total_outbound_amount']}"
                ),
                evidence_details=(
                    f"Fan-out hub {hub_acct} dispersed {len(acct_edges)} transfers across "
                    f"{uniq_dst} distinct recipients totaling {tot_out:.2f}."
                ),
                rule_strength=_rule_strength(uniq_dst, float(fo_cfg["min_unique_targets"])),
                disclaimer=disclaimer,
            )
        )

    # 6. RAPID_TRANSFERS (short-window burst OR rapid inbound->outbound pass-through)
    rt_cfg = ps_cfg["rapid_transfers"]
    min_burst = int(rt_cfg["min_burst_count"])
    burst_win = int(rt_cfg["burst_window_hours"])
    passthrough_max = int(rt_cfg["rapid_passthrough_max_hours"])

    best_rapid: tuple[str, str, list[_NormEdge], int] | None = None
    for acct, acct_edges in sorted(all_by_node.items()):
        win_edges = _sliding_window_max(acct_edges, burst_win)
        if len(win_edges) >= min_burst:
            span = max(e.step for e in win_edges) - min(e.step for e in win_edges)
            if best_rapid is None or (len(win_edges), -span) > (len(best_rapid[2]), -best_rapid[3]):
                best_rapid = (acct, "burst", win_edges, span)

        in_edges = sorted(in_by_node.get(acct, ()), key=lambda e: e.step)
        out_edges = sorted(out_by_node.get(acct, ()), key=lambda e: e.step)
        for ie in in_edges:
            for oe in out_edges:
                if ie.edge_id != oe.edge_id and 0 <= (oe.step - ie.step) <= passthrough_max:
                    span = oe.step - ie.step
                    pair = [ie, oe]
                    if best_rapid is None or (best_rapid[1] == "passthrough" and span < best_rapid[3]):
                        best_rapid = (acct, "passthrough", pair, span)

    if best_rapid is not None:
        hub_acct, mode, r_edges, span = best_rapid
        amts = _build_amounts_dict(r_edges, dataset_id)
        rule_desc = (
            f"burst_count >= {min_burst} within {burst_win}h"
            if mode == "burst"
            else f"inbound->outbound turnaround <= {passthrough_max}h"
        )
        obs = len(r_edges) if mode == "burst" else 2
        thresh = float(min_burst) if mode == "burst" else 2.0
        findings.append(
            PatternDetectionFinding(
                case_id=case_id,
                dataset_id=dataset_id,
                graph_ontology=ontology,
                pattern_type=PatternType.RAPID_TRANSFERS,
                involved_nodes=_ordered_unique_nodes(r_edges, [hub_acct]),
                relevant_edges=[e.edge_id for e in r_edges],
                amounts=amts,
                metrics={
                    "hub_account": hub_acct,
                    "trigger_mode": mode,
                    "rapid_edge_count": len(r_edges),
                    "step_span_hours": span,
                },
                temporal_window=_step_span_text(r_edges, "steps"),
                detection_rule=rule_desc,
                evidence_details=(
                    f"Account {hub_acct} exhibited {mode} rapid activity across {len(r_edges)} "
                    f"transfers within {span}h."
                ),
                rule_strength=_rule_strength(obs, thresh),
                disclaimer=disclaimer,
            )
        )

    findings.sort(key=lambda f: (-f.rule_strength, f.pattern_type.value))
    counts = {pt.value: sum(1 for f in findings if f.pattern_type == pt) for pt in PatternType}
    return PatternDetectionReport(
        case_id=case_id,
        dataset_id=dataset_id,
        graph_ontology=ontology,
        node_count_evaluated=len(nodes),
        edge_count_evaluated=len(edges),
        patterns_detected=findings,
        pattern_counts=counts,
        truncated_by_complexity_guard=guard_truncated,
        disclaimer=disclaimer,
        complexity_notes=(
            f"Evaluated {len(nodes)} accounts and {len(edges)} transfers with "
            f"max_nodes_evaluated={limits['max_nodes_evaluated']}, "
            f"max_cycle_length={limits['max_cycle_length']}, "
            f"max_chain_hops={limits['max_chain_hops']}."
        ),
        limitations=_DEFAULT_LIMITATIONS,
    )


def detect_elliptic_patterns(
    subgraph: EllipticTxGraphPayload,
    pattern_cfg: dict[str, Any],
) -> PatternDetectionReport:
    """Run all 6 deterministic UTXO graph pattern checks on an Elliptic causal subgraph."""
    limits = pattern_cfg["complexity_limits"]
    el_cfg = pattern_cfg["elliptic"]
    disclaimer = str(pattern_cfg["disclaimer"]).strip()

    raw_nodes = [n.tx_id for n in subgraph.nodes]
    raw_edges = [
        _NormEdge(
            edge_id=e.edge_id,
            src=e.source_tx_id,
            dst=e.target_tx_id,
            step=e.target_time_step,
            src_step=e.source_time_step,
            amount=None,
        )
        for e in subgraph.edges
    ]

    priority = [n.tx_id for n in subgraph.nodes if n.is_focal_record]
    nodes, edges, guard_truncated = _bound_edges_by_nodes(
        raw_nodes, raw_edges, int(limits["max_nodes_evaluated"]), priority_nodes=priority
    )

    findings: list[PatternDetectionFinding] = []
    dataset_id = DatasetId.ELLIPTIC
    ontology = GraphOntology.TRANSACTION_DEPENDENCY_GRAPH
    case_id = subgraph.focal_record_id

    # 1. LAYERING (chronological UTXO peeling chain)
    lay_cfg = el_cfg["layering"]
    chains, ch_trunc = _find_chronological_chains(
        edges,
        min_chain_edges=int(lay_cfg["min_chain_edges"]),
        max_chain_hops=int(limits["max_chain_hops"]),
        max_chains=int(limits["max_chains_returned"]),
    )
    guard_truncated = guard_truncated or ch_trunc
    min_span = int(lay_cfg.get("min_chain_span_steps", 0))
    qualifying_chains = [
        c
        for c in chains
        if (max(e.step for e in c) - min(e.src_step for e in c)) >= min_span
    ]
    if qualifying_chains:
        best_chain = max(
            qualifying_chains,
            key=lambda ch: (len(ch), sum(1 for e in ch if e.src_step != e.step)),
        )
        cross_cnt = sum(1 for e in best_chain if e.src_step != e.step)
        findings.append(
            PatternDetectionFinding(
                case_id=case_id,
                dataset_id=dataset_id,
                graph_ontology=ontology,
                pattern_type=PatternType.LAYERING,
                involved_nodes=_ordered_unique_nodes(best_chain),
                relevant_edges=[e.edge_id for e in best_chain],
                amounts={},
                metrics={
                    "chain_edge_count": len(best_chain),
                    "cross_step_edge_count": cross_cnt,
                    "step_span": max(e.step for e in best_chain) - min(e.src_step for e in best_chain),
                },
                temporal_window=_step_span_text(best_chain, "time_steps"),
                detection_rule=f"utxo_chain_edges >= {lay_cfg['min_chain_edges']}",
                evidence_details=(
                    f"Sequential {len(best_chain)}-hop Bitcoin transaction dependency chain "
                    f"({' -> '.join(_ordered_unique_nodes(best_chain))}; {cross_cnt} cross-step edges)."
                ),
                rule_strength=_rule_strength(len(best_chain), float(lay_cfg["min_chain_edges"])),
                disclaimer=disclaimer,
            )
        )

    in_by_node: dict[str, list[_NormEdge]] = {}
    out_by_node: dict[str, list[_NormEdge]] = {}
    intra_by_node: dict[str, list[_NormEdge]] = {}
    for edge in edges:
        out_by_node.setdefault(edge.src, []).append(edge)
        in_by_node.setdefault(edge.dst, []).append(edge)
        if edge.src_step == edge.step:
            intra_by_node.setdefault(edge.src, []).append(edge)
            intra_by_node.setdefault(edge.dst, []).append(edge)

    # 2. SMURFING_STRUCTURING (multi-leg UTXO split/consolidation within compact discrete window)
    sm_cfg = el_cfg["smurfing"]
    sm_min = int(sm_cfg["min_split_count"])
    sm_win = int(sm_cfg["window_steps"])
    best_smurf: tuple[str, str, list[_NormEdge]] | None = None
    for role, mapping in (("consolidation", in_by_node), ("splitting", out_by_node)):
        for tx_id, tx_edges in sorted(mapping.items()):
            win_edges = _sliding_window_max(tx_edges, sm_win)
            if len(win_edges) >= sm_min:
                if best_smurf is None or len(win_edges) > len(best_smurf[2]):
                    best_smurf = (tx_id, role, win_edges)

    if best_smurf is not None:
        hub_tx, role, win_edges = best_smurf
        findings.append(
            PatternDetectionFinding(
                case_id=case_id,
                dataset_id=dataset_id,
                graph_ontology=ontology,
                pattern_type=PatternType.SMURFING_STRUCTURING,
                involved_nodes=_ordered_unique_nodes(win_edges, [hub_tx]),
                relevant_edges=[e.edge_id for e in win_edges],
                amounts={},
                metrics={
                    "hub_tx_id": hub_tx,
                    "utxo_mode": role,
                    "dependent_leg_count": len(win_edges),
                    "window_steps": sm_win,
                },
                temporal_window=_step_span_text(win_edges, "time_steps"),
                detection_rule=f"utxo_legs >= {sm_min} within {sm_win} discrete time_steps",
                evidence_details=(
                    f"Transaction {hub_tx} participated in {len(win_edges)} structured {role} UTXO "
                    f"dependencies within <= {sm_win} discrete time_steps."
                ),
                rule_strength=_rule_strength(len(win_edges), float(sm_min)),
                disclaimer=disclaimer,
            )
        )

    # 3. CIRCULAR_TRANSACTIONS (bounded cycles in causal dependency subgraph)
    cyc_cfg = el_cfg["circular"]
    cycles, cy_trunc = _find_bounded_cycles(
        edges,
        min_cycle_edges=int(cyc_cfg["min_cycle_edges"]),
        max_cycle_length=int(limits["max_cycle_length"]),
        max_cycles=int(limits["max_cycles_returned"]),
    )
    guard_truncated = guard_truncated or cy_trunc
    if cycles:
        best_cyc = max(cycles, key=len)
        cyc_nodes = [e.src for e in best_cyc]
        findings.append(
            PatternDetectionFinding(
                case_id=case_id,
                dataset_id=dataset_id,
                graph_ontology=ontology,
                pattern_type=PatternType.CIRCULAR_TRANSACTIONS,
                involved_nodes=cyc_nodes,
                relevant_edges=[e.edge_id for e in best_cyc],
                amounts={},
                metrics={"cycle_length": len(best_cyc)},
                temporal_window=_step_span_text(best_cyc, "time_steps"),
                detection_rule=(
                    f"{cyc_cfg['min_cycle_edges']} <= cycle_length <= {limits['max_cycle_length']}"
                ),
                evidence_details=(
                    f"Bounded directed dependency cycle of length {len(best_cyc)} across transactions "
                    f"{' -> '.join([*cyc_nodes, cyc_nodes[0]])}."
                ),
                rule_strength=_rule_strength(len(best_cyc), float(cyc_cfg["min_cycle_edges"])),
                disclaimer=disclaimer,
            )
        )

    # 4. FAN_IN
    fi_min = int(el_cfg["fan_in"]["min_in_degree"])
    best_fi = max(
        ((tx, el) for tx, el in in_by_node.items() if len(el) >= fi_min),
        key=lambda item: (len(item[1]), item[0]),
        default=None,
    )
    if best_fi is not None:
        hub_tx, tx_edges = best_fi
        findings.append(
            PatternDetectionFinding(
                case_id=case_id,
                dataset_id=dataset_id,
                graph_ontology=ontology,
                pattern_type=PatternType.FAN_IN,
                involved_nodes=_ordered_unique_nodes(tx_edges, [hub_tx]),
                relevant_edges=[e.edge_id for e in tx_edges],
                amounts={},
                metrics={
                    "hub_tx_id": hub_tx,
                    "inbound_dependency_count": len(tx_edges),
                },
                temporal_window=_step_span_text(tx_edges, "time_steps"),
                detection_rule=f"tx_in_degree >= {fi_min}",
                evidence_details=(
                    f"UTXO fan-in transaction {hub_tx} consolidated {len(tx_edges)} incoming dependencies."
                ),
                rule_strength=_rule_strength(len(tx_edges), float(fi_min)),
                disclaimer=disclaimer,
            )
        )

    # 5. FAN_OUT
    fo_min = int(el_cfg["fan_out"]["min_out_degree"])
    best_fo = max(
        ((tx, el) for tx, el in out_by_node.items() if len(el) >= fo_min),
        key=lambda item: (len(item[1]), item[0]),
        default=None,
    )
    if best_fo is not None:
        hub_tx, tx_edges = best_fo
        findings.append(
            PatternDetectionFinding(
                case_id=case_id,
                dataset_id=dataset_id,
                graph_ontology=ontology,
                pattern_type=PatternType.FAN_OUT,
                involved_nodes=_ordered_unique_nodes(tx_edges, [hub_tx]),
                relevant_edges=[e.edge_id for e in tx_edges],
                amounts={},
                metrics={
                    "hub_tx_id": hub_tx,
                    "outbound_dependency_count": len(tx_edges),
                },
                temporal_window=_step_span_text(tx_edges, "time_steps"),
                detection_rule=f"tx_out_degree >= {fo_min}",
                evidence_details=(
                    f"UTXO fan-out transaction {hub_tx} dispersed to {len(tx_edges)} downstream transactions."
                ),
                rule_strength=_rule_strength(len(tx_edges), float(fo_min)),
                disclaimer=disclaimer,
            )
        )

    # 6. RAPID_TRANSFERS (same-snapshot intra-timestep edge burst)
    rt_min = int(el_cfg["rapid_transfers"]["min_burst_edges"])
    best_rt = max(
        ((tx, el) for tx, el in intra_by_node.items() if len(el) >= rt_min),
        key=lambda item: (len(item[1]), item[0]),
        default=None,
    )
    if best_rt is not None:
        hub_tx, tx_edges = best_rt
        findings.append(
            PatternDetectionFinding(
                case_id=case_id,
                dataset_id=dataset_id,
                graph_ontology=ontology,
                pattern_type=PatternType.RAPID_TRANSFERS,
                involved_nodes=_ordered_unique_nodes(tx_edges, [hub_tx]),
                relevant_edges=[e.edge_id for e in tx_edges],
                amounts={},
                metrics={
                    "hub_tx_id": hub_tx,
                    "intra_step_burst_edges": len(tx_edges),
                },
                temporal_window=_step_span_text(tx_edges, "time_steps"),
                detection_rule=f"intra_timestep_edges >= {rt_min} (step_span == 0)",
                evidence_details=(
                    f"Transaction {hub_tx} engaged in {len(tx_edges)} same-timestep (intra-snapshot) UTXO dependencies."
                ),
                rule_strength=_rule_strength(len(tx_edges), float(rt_min)),
                disclaimer=disclaimer,
            )
        )

    findings.sort(key=lambda f: (-f.rule_strength, f.pattern_type.value))
    counts = {pt.value: sum(1 for f in findings if f.pattern_type == pt) for pt in PatternType}
    return PatternDetectionReport(
        case_id=case_id,
        dataset_id=dataset_id,
        graph_ontology=ontology,
        node_count_evaluated=len(nodes),
        edge_count_evaluated=len(edges),
        patterns_detected=findings,
        pattern_counts=counts,
        truncated_by_complexity_guard=guard_truncated,
        disclaimer=disclaimer,
        complexity_notes=(
            f"Evaluated {len(nodes)} transaction nodes and {len(edges)} directed edges with "
            f"max_nodes_evaluated={limits['max_nodes_evaluated']}, "
            f"max_cycle_length={limits['max_cycle_length']}, "
            f"max_chain_hops={limits['max_chain_hops']}."
        ),
        limitations=_DEFAULT_LIMITATIONS,
    )


def detect_graph_patterns(
    subgraph: GraphSubgraphPayload,
    *,
    settings: Settings | None = None,
    typologies_cfg: dict[str, Any] | None = None,
) -> PatternDetectionReport:
    """Ontology-safe deterministic pattern detector dispatching on subgraph type."""
    pattern_cfg = _load_pattern_config(settings=settings, typologies_cfg=typologies_cfg)
    if isinstance(subgraph, PaySimAccountGraphPayload):
        return detect_paysim_patterns(subgraph, pattern_cfg)
    if isinstance(subgraph, EllipticTxGraphPayload):
        return detect_elliptic_patterns(subgraph, pattern_cfg)
    raise TypeError(f"Unsupported subgraph payload type: {type(subgraph)!r}")
