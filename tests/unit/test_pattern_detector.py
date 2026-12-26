"""Phase 03 unit tests for deterministic graph pattern detection (all 6 patterns, both ontologies)."""

from __future__ import annotations

import hashlib
from pathlib import Path

from core.config import Settings
from domain.contracts import (
    EllipticFlowEdge,
    EllipticTxGraphPayload,
    EllipticTxNode,
    PaySimAccountGraphPayload,
    PaySimAccountNode,
    PaySimTransferEdge,
)
from domain.enums import AccountPrefix, PaySimTxType
from graph.pattern_detector import PatternType, detect_graph_patterns

_SHA = hashlib.sha256(b"pattern-detector-unit").hexdigest()
_SETTINGS = Settings(_env_file=None, project_root=Path(__file__).resolve().parents[2])


def _ps_edge(idx: int, src: str, dst: str, step: int, amount: float, is_focal: bool = False) -> PaySimTransferEdge:
    return PaySimTransferEdge(
        record_id=f"ps_{_SHA}_{idx:07d}_{idx:016x}",
        source_row_index=idx,
        file_sha256=_SHA,
        source_account=src,
        target_account=dst,
        step=step,
        tx_type=PaySimTxType.TRANSFER,
        amount=amount,
        is_focal_record=is_focal,
    )


def _ps_payload(edges: list[PaySimTransferEdge]) -> PaySimAccountGraphPayload:
    accounts = sorted({e.source_account for e in edges} | {e.target_account for e in edges})
    nodes = [
        PaySimAccountNode(
            account_id=acct,
            account_prefix=AccountPrefix.CUSTOMER if acct.startswith("C") else AccountPrefix.MERCHANT,
            in_degree_window=sum(1 for e in edges if e.target_account == acct),
            out_degree_window=sum(1 for e in edges if e.source_account == acct),
            total_sent_window=sum(e.amount for e in edges if e.source_account == acct),
            total_received_window=sum(e.amount for e in edges if e.target_account == acct),
        )
        for acct in accounts
    ]
    focal = next((e for e in edges if e.is_focal_record), edges[-1])
    return PaySimAccountGraphPayload(
        focal_record_id=focal.record_id,
        hop_depth=2,
        nodes=nodes,
        edges=edges,
    )


def _el_edge(src: str, dst: str, src_ts: int, dst_ts: int) -> EllipticFlowEdge:
    return EllipticFlowEdge(
        edge_id=f"{src}->{dst}",
        source_tx_id=src,
        target_tx_id=dst,
        source_time_step=src_ts,
        target_time_step=dst_ts,
        is_cross_step=(src_ts != dst_ts),
    )


def _el_payload(edges: list[EllipticFlowEdge], node_steps: dict[str, int], focal_tx: str) -> EllipticTxGraphPayload:
    nodes = [
        EllipticTxNode(
            tx_id=tx_id,
            time_step=ts,
            in_degree=sum(1 for e in edges if e.target_tx_id == tx_id),
            out_degree=sum(1 for e in edges if e.source_tx_id == tx_id),
            local_pagerank=0.05,
            is_focal_record=(tx_id == focal_tx),
        )
        for tx_id, ts in sorted(node_steps.items())
    ]
    return EllipticTxGraphPayload(
        focal_record_id=focal_tx,
        hop_depth=2,
        nodes=nodes,
        edges=edges,
    )


def test_paysim_pattern_detector_positive_all_six_types() -> None:
    # 1. Layering + Rapid Pass-Through (C1 -> C2 @ step 10, C2 -> C3 @ step 12)
    r_lay = detect_graph_patterns(
        _ps_payload([_ps_edge(0, "C1", "C2", 10, 5000.0), _ps_edge(1, "C2", "C3", 12, 4800.0, is_focal=True)]),
        settings=_SETTINGS,
    )
    types_lay = {f.pattern_type for f in r_lay.patterns_detected}
    assert {PatternType.LAYERING, PatternType.RAPID_TRANSFERS}.issubset(types_lay)
    assert all("NOT constitute proof" in f.disclaimer for f in r_lay.patterns_detected)

    # 2. Smurfing + Fan-in (3 structured deposits <= 10k into C_HUB within 24h)
    r_smurf = detect_graph_patterns(
        _ps_payload(
            [
                _ps_edge(0, "C1", "C_HUB", 20, 3000.0),
                _ps_edge(1, "C2", "C_HUB", 22, 4000.0),
                _ps_edge(2, "C3", "C_HUB", 25, 2500.0, is_focal=True),
            ]
        ),
        settings=_SETTINGS,
    )
    types_sm = {f.pattern_type for f in r_smurf.patterns_detected}
    assert {PatternType.SMURFING_STRUCTURING, PatternType.FAN_IN, PatternType.RAPID_TRANSFERS}.issubset(types_sm)

    # 3. Circular transactions (C1 -> C2 -> C3 -> C1)
    r_cyc = detect_graph_patterns(
        _ps_payload(
            [
                _ps_edge(0, "C1", "C2", 10, 400.0),
                _ps_edge(1, "C2", "C3", 30, 400.0),
                _ps_edge(2, "C3", "C1", 60, 400.0, is_focal=True),
            ]
        ),
        settings=_SETTINGS,
    )
    assert PatternType.CIRCULAR_TRANSACTIONS in {f.pattern_type for f in r_cyc.patterns_detected}

    # 4. Fan-out (C_HUB -> C10, C11, C12 spaced 30h apart so rapid burst isn't triggered, high amounts > 10k so smurfing isn't triggered)
    r_fo = detect_graph_patterns(
        _ps_payload(
            [
                _ps_edge(0, "C_HUB", "C10", 10, 15000.0),
                _ps_edge(1, "C_HUB", "C11", 40, 16000.0),
                _ps_edge(2, "C_HUB", "C12", 70, 17000.0, is_focal=True),
            ]
        ),
        settings=_SETTINGS,
    )
    assert {f.pattern_type for f in r_fo.patterns_detected} == {PatternType.FAN_OUT}


def test_paysim_pattern_detector_negative_benign_graph() -> None:
    # Single small merchant payment -> zero patterns triggered
    r_neg = detect_graph_patterns(
        _ps_payload([_ps_edge(0, "C100", "M200", 15, 75.0, is_focal=True)]),
        settings=_SETTINGS,
    )
    assert r_neg.patterns_detected == []
    assert all(cnt == 0 for cnt in r_neg.pattern_counts.values())


def test_elliptic_pattern_detector_positive_all_six_types_and_negative() -> None:
    # 1. Layering chain (1 -> 2 -> 3 across steps 5, 6, 7)
    r_lay = detect_graph_patterns(
        _el_payload(
            [_el_edge("1", "2", 5, 6), _el_edge("2", "3", 6, 7)],
            {"1": 5, "2": 6, "3": 7},
            focal_tx="3",
        ),
        settings=_SETTINGS,
    )
    assert PatternType.LAYERING in {f.pattern_type for f in r_lay.patterns_detected}
    # Elliptic must never fabricate currency amounts
    assert all(f.amounts == {} for f in r_lay.patterns_detected)

    # 2. Fan-in + Smurfing + Rapid intra-step burst (3 incoming edges to hub at same time_step=12)
    r_fi = detect_graph_patterns(
        _el_payload(
            [
                _el_edge("10", "99", 12, 12),
                _el_edge("11", "99", 12, 12),
                _el_edge("12", "99", 12, 12),
            ],
            {"10": 12, "11": 12, "12": 12, "99": 12},
            focal_tx="99",
        ),
        settings=_SETTINGS,
    )
    types_fi = {f.pattern_type for f in r_fi.patterns_detected}
    assert {PatternType.FAN_IN, PatternType.SMURFING_STRUCTURING, PatternType.RAPID_TRANSFERS}.issubset(types_fi)

    # 3. Fan-out across distinct steps (no same-step burst)
    r_fo = detect_graph_patterns(
        _el_payload(
            [
                _el_edge("50", "51", 5, 6),
                _el_edge("50", "52", 5, 9),
                _el_edge("50", "53", 5, 13),
            ],
            {"50": 5, "51": 6, "52": 9, "53": 13},
            focal_tx="50",
        ),
        settings=_SETTINGS,
    )
    assert {f.pattern_type for f in r_fo.patterns_detected} == {PatternType.FAN_OUT}

    # 4. Circular directed return path in causal subgraph
    r_cyc = detect_graph_patterns(
        _el_payload(
            [
                _el_edge("201", "202", 8, 9),
                _el_edge("202", "203", 9, 10),
                _el_edge("203", "201", 10, 10),
            ],
            {"201": 8, "202": 9, "203": 10},
            focal_tx="203",
        ),
        settings=_SETTINGS,
    )
    assert PatternType.CIRCULAR_TRANSACTIONS in {f.pattern_type for f in r_cyc.patterns_detected}

    # Negative single-edge Elliptic case -> zero findings
    r_neg = detect_graph_patterns(
        _el_payload([_el_edge("1", "2", 4, 8)], {"1": 4, "2": 8}, focal_tx="2"),
        settings=_SETTINGS,
    )
    assert r_neg.patterns_detected == []


def test_pattern_detector_complexity_guard_never_hangs_on_dense_graph() -> None:
    # Build a dense complete 14-node directed graph (would explode naive unbounded DFS)
    nodes = [f"tx_{i:02d}" for i in range(14)]
    edges = [
        _el_edge(u, v, 10, 10)
        for u in nodes
        for v in nodes
        if u != v
    ]
    sg = _el_payload(edges, {n: 10 for n in nodes}, focal_tx="tx_00")
    report = detect_graph_patterns(sg, settings=_SETTINGS)
    assert report.truncated_by_complexity_guard is True
    assert PatternType.CIRCULAR_TRANSACTIONS in {f.pattern_type for f in report.patterns_detected}

    # Test >150 node cap guard preserves focal entity and verbatim entity/edge bindings
    many_nodes = [f"tx_{i:03d}" for i in range(165)]
    star_edges = [_el_edge("tx_000", n, 10, 10) for n in many_nodes[1:]]
    sg_large = _el_payload(star_edges, {n: 10 for n in many_nodes}, focal_tx="tx_000")
    large_report = detect_graph_patterns(sg_large, settings=_SETTINGS)
    assert large_report.truncated_by_complexity_guard is True
    assert large_report.node_count_evaluated == 150
    sg_node_ids = {n.tx_id for n in sg_large.nodes}
    sg_edge_ids = {e.edge_id for e in sg_large.edges}
    for finding in large_report.patterns_detected:
        assert set(finding.involved_nodes).issubset(sg_node_ids)
        assert set(finding.relevant_edges).issubset(sg_edge_ids)
        assert "tx_000" in finding.involved_nodes
