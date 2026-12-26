"""Strict deterministic proposition, entity-path binding, and closed-world narrative verifier."""

from __future__ import annotations

import hashlib
import json
import math
import operator as py_op
import re
from dataclasses import dataclass
from enum import Enum
from typing import Any

from pydantic import ValidationError

from agents.state import (
    GroundedClaim,
    InvestigationReport,
    PredicateName,
    StructuredProposition,
    VerificationDiagnostic,
    VerificationResult,
)
from domain.contracts import (
    CanonicalRiskAssessment,
    EllipticFlowEdge,
    EllipticTxNode,
    PaySimAccountNode,
    PaySimTransferEdge,
)
from domain.enums import DatasetId
from graph.pattern_detector import PatternDetectionReport

_ALLOWED_PREDICATES: frozenset[str] = frozenset(
    {
        "HAS_RISK_SCORE",
        "HAS_CALIBRATED_PROBABILITY",
        "HAS_RISK_TIER",
        "HAS_TEMPORAL_INDEX",
        "HAS_GRAPH_CONTRIBUTION_RATIO",
        "HAS_SHAP_BASE_VALUE",
        "HAS_SHAP_ATTRIBUTION",
        "HAS_FEATURE_RAW_VALUE",
        "ACCOUNT_HAS_PREFIX",
        "ACCOUNT_HAS_IN_DEGREE",
        "ACCOUNT_HAS_OUT_DEGREE",
        "ACCOUNT_HAS_TOTAL_SENT",
        "ACCOUNT_HAS_TOTAL_RECEIVED",
        "TRANSFER_HAS_TYPE",
        "TRANSFER_HAS_AMOUNT",
        "TRANSFER_OCCURRED_AT_STEP",
        "TX_HAS_IN_DEGREE",
        "TX_HAS_OUT_DEGREE",
        "TX_HAS_LOCAL_PAGERANK",
        "TX_AT_TIMESTEP",
        "EDGE_IS_CROSS_STEP",
        "DETECTED_GRAPH_PATTERN",
        "PATTERN_HAS_RULE_STRENGTH",
        "MATCHES_TYPOLOGY_RULE",
        "RECOMMENDS_DISPOSITION",
    }
)

_OPERATORS: dict[str, Any] = {
    "==": lambda a, b: _values_equal(a, b),
    "!=": lambda a, b: not _values_equal(a, b),
    ">=": lambda a, b: float(a) >= float(b),
    "<=": lambda a, b: float(a) <= float(b),
    ">": lambda a, b: float(a) > float(b),
    "<": lambda a, b: float(a) < float(b),
    "in": lambda a, b: isinstance(b, (list, tuple, set, frozenset)) and _unwrap(a) in [_unwrap(x) for x in b],
}


@dataclass(frozen=True)
class PredicateSpec:
    """Path compatibility & unit contract for an allowlisted predicate."""

    path_patterns: tuple[re.Pattern[str], ...]
    requires_attribute_key: bool = False
    allowed_units: frozenset[str] | None = None


PREDICATE_REGISTRY: dict[str, PredicateSpec] = {
    "HAS_RISK_SCORE": PredicateSpec((re.compile(r"^risk_score$"),), allowed_units=frozenset({"score_0_100"})),
    "HAS_CALIBRATED_PROBABILITY": PredicateSpec((re.compile(r"^calibrated_probability$"),), allowed_units=frozenset({"probability"})),
    "HAS_RISK_TIER": PredicateSpec((re.compile(r"^risk_tier$"),)),
    "HAS_TEMPORAL_INDEX": PredicateSpec((re.compile(r"^temporal_index$"),), allowed_units=frozenset({"step", "time_step"})),
    "HAS_GRAPH_CONTRIBUTION_RATIO": PredicateSpec((re.compile(r"^graph_contribution_ratio$"),), allowed_units=frozenset({"ratio"})),
    "HAS_SHAP_BASE_VALUE": PredicateSpec((re.compile(r"^shap_base_value$"),), allowed_units=frozenset({"log_odds"})),
    "HAS_SHAP_ATTRIBUTION": PredicateSpec((re.compile(r"^top_attributions\[\d+\]\.shap_value$"),), requires_attribute_key=True, allowed_units=frozenset({"log_odds"})),
    "HAS_FEATURE_RAW_VALUE": PredicateSpec((re.compile(r"^top_attributions\[\d+\]\.raw_value$"),), requires_attribute_key=True),
    "ACCOUNT_HAS_PREFIX": PredicateSpec((re.compile(r"^subgraph\.nodes\[\d+\]\.account_prefix$"),)),
    "ACCOUNT_HAS_IN_DEGREE": PredicateSpec((re.compile(r"^subgraph\.nodes\[\d+\]\.in_degree_window$"),), allowed_units=frozenset({"count"})),
    "ACCOUNT_HAS_OUT_DEGREE": PredicateSpec((re.compile(r"^subgraph\.nodes\[\d+\]\.out_degree_window$"),), allowed_units=frozenset({"count"})),
    "ACCOUNT_HAS_TOTAL_SENT": PredicateSpec((re.compile(r"^subgraph\.nodes\[\d+\]\.total_sent_window$"),), allowed_units=frozenset({"currency_units"})),
    "ACCOUNT_HAS_TOTAL_RECEIVED": PredicateSpec((re.compile(r"^subgraph\.nodes\[\d+\]\.total_received_window$"),), allowed_units=frozenset({"currency_units"})),
    "TRANSFER_HAS_TYPE": PredicateSpec((re.compile(r"^subgraph\.edges\[\d+\]\.tx_type$"),)),
    "TRANSFER_HAS_AMOUNT": PredicateSpec((re.compile(r"^subgraph\.edges\[\d+\]\.amount$"),), allowed_units=frozenset({"currency_units"})),
    "TRANSFER_OCCURRED_AT_STEP": PredicateSpec((re.compile(r"^subgraph\.edges\[\d+\]\.step$"),), allowed_units=frozenset({"step"})),
    "TX_HAS_IN_DEGREE": PredicateSpec((re.compile(r"^subgraph\.nodes\[\d+\]\.in_degree$"),), allowed_units=frozenset({"count"})),
    "TX_HAS_OUT_DEGREE": PredicateSpec((re.compile(r"^subgraph\.nodes\[\d+\]\.out_degree$"),), allowed_units=frozenset({"count"})),
    "TX_HAS_LOCAL_PAGERANK": PredicateSpec((re.compile(r"^subgraph\.nodes\[\d+\]\.local_pagerank$"),), allowed_units=frozenset({"pagerank"})),
    "TX_AT_TIMESTEP": PredicateSpec((re.compile(r"^subgraph\.nodes\[\d+\]\.time_step$"),), allowed_units=frozenset({"time_step"})),
    "EDGE_IS_CROSS_STEP": PredicateSpec((re.compile(r"^subgraph\.edges\[\d+\]\.is_cross_step$"),)),
    "DETECTED_GRAPH_PATTERN": PredicateSpec((re.compile(r"^pattern_report\.patterns_detected\[\d+\]\.pattern_type$"),), requires_attribute_key=True),
    "PATTERN_HAS_RULE_STRENGTH": PredicateSpec((re.compile(r"^pattern_report\.patterns_detected\[\d+\]\.rule_strength$"),), requires_attribute_key=True, allowed_units=frozenset({"strength_0_1"})),
    "MATCHES_TYPOLOGY_RULE": PredicateSpec(
        (
            re.compile(r"^risk_score$"),
            re.compile(r"^subgraph\.edges\[\d+\]\.(tx_type|amount)$"),
            re.compile(r"^subgraph\.nodes\[\d+\]\.(out_degree|local_pagerank)$"),
            re.compile(r"^pattern_report\.patterns_detected\[\d+\]\.pattern_type$"),
        ),
        requires_attribute_key=True,
    ),
    "RECOMMENDS_DISPOSITION": PredicateSpec((re.compile(r"^(risk_score|risk_tier)$"),)),
}

NO_TYPOLOGY_MATCH_ID = "NO_TYPOLOGY_MATCH"
NO_TYPOLOGY_MATCH_LABEL = "No Configured Typology Threshold Met"

_SEGMENT_RE = re.compile(r"^([A-Za-z_][A-Za-z0-9_]*)(?:\[(\d+)\])?$")

_FORBIDDEN_GROUND_TRUTH_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\bisFraud\b", re.IGNORECASE),
    re.compile(r"\bisFlaggedFraud\b", re.IGNORECASE),
    re.compile(r"\bproxy_ground_truth\b", re.IGNORECASE),
    re.compile(r"\bevaluation_labels\b", re.IGNORECASE),
    re.compile(r"\blabel_at_evaluation\b", re.IGNORECASE),
    re.compile(r"\bconfirmed illicit\b", re.IGNORECASE),
    re.compile(r"\bground truth\b", re.IGNORECASE),
)

_FORBIDDEN_QUALITATIVE_ASSERTION_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\bkyc\b", re.IGNORECASE),
    re.compile(r"\bshell compan(?:y|ies)\b", re.IGNORECASE),
    re.compile(r"\boffshore\b", re.IGNORECASE),
    re.compile(r"\bsanction(?:s|ed)?\b", re.IGNORECASE),
    re.compile(r"\barrest(?:ed)?\b", re.IGNORECASE),
    re.compile(r"\bconvict(?:ed|ion)?\b", re.IGNORECASE),
    re.compile(r"\bbeneficial owner(?:ship)?\b", re.IGNORECASE),
    re.compile(r"\bprior criminal\b", re.IGNORECASE),
    re.compile(r"\bproves? money laundering\b", re.IGNORECASE),
)


def compute_report_hash(report: InvestigationReport | dict[str, Any] | None) -> str | None:
    """Return a deterministic SHA-256 hash of the canonical SAR report representation.

    Valid reports are normalized through `InvestigationReport` so that key order,
    defaults, and JSON-mode serialization cannot change the hash. Invalid dicts are
    hashed with sorted keys so that binding still fails closed on mismatch.
    """
    if report is None:
        return None
    if isinstance(report, InvestigationReport):
        normalized: Any = report.model_dump(mode="json")
    elif isinstance(report, dict):
        try:
            normalized = InvestigationReport.model_validate(report).model_dump(mode="json")
        except (ValidationError, ValueError, TypeError):
            normalized = dict(report)
    else:
        return None
    try:
        canonical = json.dumps(
            normalized,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
            default=str,
        )
    except (TypeError, ValueError):
        return None
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _unwrap(val: Any) -> Any:
    if isinstance(val, Enum):
        return val.value
    return val


def _is_number(val: Any) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool)


def _values_equal(a: Any, b: Any, *, tol: float = 1e-4) -> bool:
    ua = _unwrap(a)
    ub = _unwrap(b)
    if isinstance(ua, bool) or isinstance(ub, bool):
        return type(ua) is type(ub) and ua == ub
    if _is_number(ua) and _is_number(ub):
        return math.isfinite(float(ua)) and math.isfinite(float(ub)) and abs(float(ua) - float(ub)) <= tol
    return str(ua) == str(ub) if (isinstance(ua, str) or isinstance(ub, str)) else ua == ub


def _normalize_ws(text: str) -> str:
    return " ".join(text.strip().split())


def _fmt_val(value: Any) -> str:
    raw = _unwrap(value)
    if isinstance(raw, list):
        return "[" + ", ".join(_fmt_val(x) for x in raw) + "]"
    if isinstance(raw, bool):
        return "true" if raw else "false"
    if isinstance(raw, int):
        return str(raw)
    if isinstance(raw, float):
        return str(round(raw, 6))
    return str(raw)


def _op_phrase(operator: str) -> str:
    return {
        "==": "equal to",
        "!=": "not equal to",
        ">=": "at least",
        "<=": "at most",
        ">": "greater than",
        "<": "less than",
        "in": "in",
    }[operator]


def render_canonical_statement(prop: StructuredProposition | dict[str, Any]) -> str:
    """Deterministically compile a single typed proposition into its closed-world canonical sentence."""
    p = prop if isinstance(prop, StructuredProposition) else StructuredProposition.model_validate(prop)
    s = p.subject_id
    op_txt = _op_phrase(p.operator)
    v_txt = _fmt_val(p.value)
    attr = p.attribute_key or "unknown_attribute"
    pred = p.predicate

    templates: dict[str, str] = {
        "HAS_RISK_SCORE": f"Record {s} has calibrated risk score {op_txt} {v_txt} out of 100.",
        "HAS_CALIBRATED_PROBABILITY": f"Record {s} has calibrated probability {op_txt} {v_txt}.",
        "HAS_RISK_TIER": f"Record {s} is classified in risk tier {op_txt} {v_txt}.",
        "HAS_TEMPORAL_INDEX": f"Record {s} occurred at temporal index {op_txt} {v_txt}.",
        "HAS_GRAPH_CONTRIBUTION_RATIO": f"Record {s} exhibits graph topology SHAP share {op_txt} {v_txt}.",
        "HAS_SHAP_BASE_VALUE": f"Model TreeSHAP log-odds base value for record {s} is {op_txt} {v_txt}.",
        "HAS_SHAP_ATTRIBUTION": f"Feature {attr} on record {s} contributed SHAP log-odds {op_txt} {v_txt}.",
        "HAS_FEATURE_RAW_VALUE": f"Feature {attr} on record {s} has observed value {op_txt} {v_txt}.",
        "ACCOUNT_HAS_PREFIX": f"Account {s} has prefix {op_txt} {v_txt}.",
        "ACCOUNT_HAS_IN_DEGREE": f"Account {s} has prior-window in-degree {op_txt} {v_txt}.",
        "ACCOUNT_HAS_OUT_DEGREE": f"Account {s} has prior-window out-degree {op_txt} {v_txt}.",
        "ACCOUNT_HAS_TOTAL_SENT": f"Account {s} sent prior-window volume {op_txt} {v_txt}.",
        "ACCOUNT_HAS_TOTAL_RECEIVED": f"Account {s} received prior-window volume {op_txt} {v_txt}.",
        "TRANSFER_HAS_TYPE": f"Transfer {s} has transaction type {op_txt} {v_txt}.",
        "TRANSFER_HAS_AMOUNT": f"Transfer {s} has amount {op_txt} {v_txt}.",
        "TRANSFER_OCCURRED_AT_STEP": f"Transfer {s} occurred at step {op_txt} {v_txt}.",
        "TX_HAS_IN_DEGREE": f"Transaction {s} has causal-prefix in-degree {op_txt} {v_txt}.",
        "TX_HAS_OUT_DEGREE": f"Transaction {s} has causal-prefix out-degree {op_txt} {v_txt}.",
        "TX_HAS_LOCAL_PAGERANK": f"Transaction {s} has causal-prefix PageRank {op_txt} {v_txt}.",
        "TX_AT_TIMESTEP": f"Transaction {s} belongs to snapshot time_step {op_txt} {v_txt}.",
        "EDGE_IS_CROSS_STEP": f"Flow edge {s} has cross-timestep status {op_txt} {v_txt}.",
        "DETECTED_GRAPH_PATTERN": f"Deterministic pattern detector flagged heuristic {attr} on case {s} ({v_txt}).",
        "PATTERN_HAS_RULE_STRENGTH": f"Detected pattern {attr} on case {s} has heuristic rule strength {op_txt} {v_txt}.",
        "MATCHES_TYPOLOGY_RULE": f"Record {s} satisfies configured typology prerequisites for {v_txt}.",
        "RECOMMENDS_DISPOSITION": f"Compliance disposition policy recommends action {v_txt} for record {s}.",
    }
    if pred not in templates:
        raise ValueError(f"Unsupported predicate '{pred}' for canonical rendering.")
    return templates[pred]


@dataclass(frozen=True)
class ResolvedEvidence:
    value: Any
    owning_entity_id: str
    attribute_name: str | None = None


def resolve_evidence_path(
    assessment: CanonicalRiskAssessment,
    pattern_report: PatternDetectionReport,
    source_path: str,
) -> ResolvedEvidence:
    """Safely traverse a dotted/indexed path (zero eval) and identify its exact owning entity ID."""
    if not source_path or ".." in source_path or source_path.startswith("."):
        raise ValueError(f"Invalid source_path '{source_path}'.")

    segments = source_path.split(".")
    if segments[0] == "pattern_report":
        cur: Any = pattern_report
        owning_entity_id = pattern_report.case_id
        attr_name: str | None = None
        segments = segments[1:]
    else:
        cur = assessment
        owning_entity_id = assessment.record_id
        attr_name = None

    if not segments:
        raise ValueError(f"Incomplete source_path '{source_path}'.")

    for seg in segments:
        match = _SEGMENT_RE.match(seg)
        if not match:
            raise ValueError(f"Malformed source_path segment '{seg}' in '{source_path}'.")
        field_name, idx_str = match.group(1), match.group(2)
        if field_name.startswith("_"):
            raise ValueError(f"Private attribute access forbidden in source_path '{source_path}'.")

        allowed_fields = getattr(type(cur), "model_fields", None)
        if isinstance(cur, dict):
            if field_name not in cur:
                raise KeyError(f"Key '{field_name}' not found in '{source_path}'.")
            cur = cur[field_name]
        elif allowed_fields is not None and field_name in allowed_fields:
            cur = getattr(cur, field_name)
        else:
            raise AttributeError(f"Attribute '{field_name}' is not an allowed model field on '{source_path}'.")

        if idx_str is not None:
            idx = int(idx_str)
            if not isinstance(cur, (list, tuple)) or idx < 0 or idx >= len(cur):
                raise IndexError(f"Index [{idx}] out of bounds on '{source_path}'.")
            cur = cur[idx]

        # Update strict owning entity & attribute identity whenever traversing entity containers
        if isinstance(cur, PaySimAccountNode):
            owning_entity_id = cur.account_id
        elif isinstance(cur, PaySimTransferEdge):
            owning_entity_id = cur.record_id
        elif isinstance(cur, EllipticTxNode):
            owning_entity_id = cur.tx_id
        elif isinstance(cur, EllipticFlowEdge):
            owning_entity_id = cur.edge_id
        elif hasattr(cur, "feature_name"):
            owning_entity_id = assessment.record_id
            attr_name = str(getattr(cur, "feature_name"))
        elif hasattr(cur, "pattern_type") and hasattr(cur, "case_id"):
            owning_entity_id = str(getattr(cur, "case_id"))
            attr_name = str(_unwrap(getattr(cur, "pattern_type")))

    return ResolvedEvidence(value=_unwrap(cur), owning_entity_id=owning_entity_id, attribute_name=attr_name)


def expected_disposition_for_assessment(
    assessment: CanonicalRiskAssessment,
    typology_rules: dict[str, Any],
) -> str:
    """Resolve deterministic default disposition action from `config/typologies.yaml`."""
    policy = typology_rules.get("disposition_policy", {})
    tier = assessment.risk_tier.value
    if tier in policy and "default_action" in policy[tier]:
        return str(policy[tier]["default_action"])
    fallback = {
        "CRITICAL": "ESCALATE_STR_REVIEW",
        "HIGH": "ENHANCED_DUE_DILIGENCE",
        "MEDIUM": "MONITOR",
        "LOW": "DISMISS_LOW_RISK",
    }
    return fallback[tier]


def evaluate_typology_prerequisites(
    typology_id: str,
    assessment: CanonicalRiskAssessment,
    pattern_report: PatternDetectionReport,
    typology_rules: dict[str, Any],
) -> tuple[bool, str]:
    """Deterministically evaluate whether `typology_id` prerequisites in `typologies.yaml` hold."""
    typologies = typology_rules.get("typologies", {})
    if typology_id not in typologies:
        return False, f"Unknown typology_id '{typology_id}' not present in config/typologies.yaml."
    rule = typologies[typology_id]
    if str(rule.get("dataset_id")) != assessment.dataset_id.value:
        return False, f"Typology '{typology_id}' dataset mismatch ({rule.get('dataset_id')} != {assessment.dataset_id.value})."
    if str(rule.get("graph_ontology")) != assessment.graph_ontology.value:
        return False, f"Typology '{typology_id}' ontology mismatch."

    prereqs = rule.get("prerequisites", {}) or {}
    min_risk = float(prereqs.get("min_risk_score", 0.0))
    if assessment.risk_score < min_risk:
        return False, f"risk_score={assessment.risk_score} < required min_risk_score={min_risk} for {typology_id}."

    if assessment.dataset_id == DatasetId.PAYSIM:
        edges = assessment.subgraph.edges
        nodes = assessment.subgraph.nodes
        focal_edge = next((e for e in edges if e.record_id == assessment.record_id), None)
        if "allowed_tx_types" in prereqs:
            if focal_edge is None or focal_edge.tx_type.value not in set(prereqs["allowed_tx_types"]):
                return False, f"Focal edge tx_type not in allowed_tx_types={prereqs['allowed_tx_types']}."
        if prereqs.get("min_out_degree_or_amount"):
            orig_node = (
                next((n for n in nodes if n.account_id == focal_edge.source_account), None)
                if focal_edge is not None
                else None
            )
            has_deg = orig_node is not None and orig_node.out_degree_window >= 1
            has_amt = focal_edge is not None and focal_edge.amount > 0.0
            if not (has_deg or has_amt):
                return False, "Neither prior out-degree nor positive transfer amount satisfied."
        if "min_degree_threshold" in prereqs:
            deg_thr = int(prereqs["min_degree_threshold"])
            max_deg = max((max(n.in_degree_window, n.out_degree_window) for n in nodes), default=0)
            if max_deg < deg_thr:
                return False, f"Max subgraph degree {max_deg} < min_degree_threshold={deg_thr}."
        if typology_id == "PAYSIM_CYCLIC_ROUND_TRIP":
            if pattern_report.pattern_counts.get("CIRCULAR_TRANSACTIONS", 0) < 1:
                return False, "PAYSIM_CYCLIC_ROUND_TRIP requires >= 1 detected CIRCULAR_TRANSACTIONS pattern."
    else:
        nodes = assessment.subgraph.nodes
        focal_node = next((n for n in nodes if n.tx_id == assessment.record_id), None)
        if "min_tx_out_degree" in prereqs:
            req_out = int(prereqs["min_tx_out_degree"])
            if focal_node is None or focal_node.out_degree < req_out:
                obs = focal_node.out_degree if focal_node else None
                return False, f"Focal tx out_degree={obs} < min_tx_out_degree={req_out}."
        if "min_local_pagerank" in prereqs:
            req_pr = float(prereqs["min_local_pagerank"])
            if focal_node is None or focal_node.local_pagerank < req_pr:
                obs_pr = focal_node.local_pagerank if focal_node else None
                return False, f"Focal tx local_pagerank={obs_pr} < min_local_pagerank={req_pr}."

    return True, "ok"


def evaluate_all_typologies(
    assessment: CanonicalRiskAssessment,
    pattern_report: PatternDetectionReport,
    typology_rules: dict[str, Any],
) -> list[str]:
    """Return every configured typology whose prerequisites currently hold for this assessment."""
    typologies = typology_rules.get("typologies", {}) or {}
    applicable: list[str] = []
    for typology_id, rule in typologies.items():
        if str(rule.get("dataset_id") or "") != assessment.dataset_id.value:
            continue
        if str(rule.get("graph_ontology") or "") != assessment.graph_ontology.value:
            continue
        satisfied, _reason = evaluate_typology_prerequisites(
            str(typology_id), assessment, pattern_report, typology_rules
        )
        if satisfied:
            applicable.append(str(typology_id))
    return applicable


def _extract_claim_fields(raw_claim: GroundedClaim | dict[str, Any]) -> tuple[str | None, dict[str, Any], list[dict[str, Any]], str]:
    if isinstance(raw_claim, GroundedClaim):
        return (
            raw_claim.claim_id,
            raw_claim.proposition.model_dump(mode="python"),
            [r.model_dump(mode="python") for r in raw_claim.evidence_refs],
            raw_claim.rendered_statement,
        )
    if isinstance(raw_claim, dict):
        return (
            raw_claim.get("claim_id"),
            dict(raw_claim.get("proposition") or {}),
            list(raw_claim.get("evidence_refs") or []),
            str(raw_claim.get("rendered_statement") or ""),
        )
    raise TypeError(f"Unsupported claim payload type: {type(raw_claim)!r}")


def _verify_single_claim(
    raw_claim: GroundedClaim | dict[str, Any],
    assessment: CanonicalRiskAssessment,
    pattern_report: PatternDetectionReport,
    typology_rules: dict[str, Any],
) -> list[VerificationDiagnostic]:
    diags: list[VerificationDiagnostic] = []
    claim_id, prop_dict, refs, rendered = _extract_claim_fields(raw_claim)

    pred = prop_dict.get("predicate")
    if pred not in _ALLOWED_PREDICATES:
        diags.append(
            VerificationDiagnostic(
                code="DISALLOWED_PREDICATE",
                message=f"Predicate '{pred}' is not in the allowlisted PREDICATE_REGISTRY.",
                claim_id=claim_id,
            )
        )
        return diags

    spec = PREDICATE_REGISTRY[pred]
    if not refs:
        diags.append(
            VerificationDiagnostic(
                code="MISSING_EVIDENCE_REF",
                message=f"Claim '{claim_id}' has zero evidence_refs.",
                claim_id=claim_id,
            )
        )
        return diags

    unit = prop_dict.get("unit")
    if spec.allowed_units is not None and unit is not None and unit not in spec.allowed_units:
        diags.append(
            VerificationDiagnostic(
                code="PROPOSITION_MISMATCH",
                message=f"Claim '{claim_id}' unit '{unit}' not in allowed {sorted(spec.allowed_units)}.",
                claim_id=claim_id,
            )
        )

    attr_key = prop_dict.get("attribute_key")
    if spec.requires_attribute_key and (not attr_key or not str(attr_key).strip()):
        diags.append(
            VerificationDiagnostic(
                code="PROPOSITION_MISMATCH",
                message=f"Predicate '{pred}' requires non-empty attribute_key.",
                claim_id=claim_id,
            )
        )

    subject_id = str(prop_dict.get("subject_id") or "")
    op_str = str(prop_dict.get("operator") or "")
    if op_str not in _OPERATORS:
        diags.append(
            VerificationDiagnostic(
                code="PROPOSITION_MISMATCH",
                message=f"Unsupported operator '{op_str}'.",
                claim_id=claim_id,
            )
        )
        return diags

    resolved_primary_val: Any = None
    for ref_idx, ref_raw in enumerate(refs):
        ref_rid = str(ref_raw.get("record_id") or "")
        src_path = str(ref_raw.get("source_path") or "")
        exp_val = ref_raw.get("expected_value")

        if not any(pat.match(src_path) for pat in spec.path_patterns):
            diags.append(
                VerificationDiagnostic(
                    code="PREDICATE_PATH_INCOMPATIBLE",
                    message=f"source_path '{src_path}' is incompatible with predicate '{pred}'.",
                    claim_id=claim_id,
                )
            )
            continue

        try:
            resolved = resolve_evidence_path(assessment, pattern_report, src_path)
        except (ValueError, KeyError, AttributeError, IndexError) as exc:
            diags.append(
                VerificationDiagnostic(
                    code="INVALID_SOURCE_PATH",
                    message=f"Failed to resolve source_path '{src_path}': {exc}",
                    claim_id=claim_id,
                )
            )
            continue

        if ref_rid != resolved.owning_entity_id or subject_id != ref_rid:
            diags.append(
                VerificationDiagnostic(
                    code="ENTITY_PATH_MISMATCH",
                    message=(
                        f"Entity-path binding violated on '{src_path}': owner='{resolved.owning_entity_id}', "
                        f"ref.record_id='{ref_rid}', proposition.subject_id='{subject_id}'."
                    ),
                    claim_id=claim_id,
                )
            )
            continue

        if spec.requires_attribute_key and resolved.attribute_name is not None:
            if attr_key != resolved.attribute_name:
                diags.append(
                    VerificationDiagnostic(
                        code="PROPOSITION_MISMATCH",
                        message=f"attribute_key '{attr_key}' != resolved attribute '{resolved.attribute_name}'.",
                        claim_id=claim_id,
                    )
                )
                continue

        if not _values_equal(resolved.value, exp_val):
            diags.append(
                VerificationDiagnostic(
                    code="EXPECTED_VALUE_MISMATCH",
                    message=f"expected_value={exp_val!r} != resolved value={resolved.value!r} at '{src_path}'.",
                    claim_id=claim_id,
                )
            )
            continue

        if ref_idx == 0:
            resolved_primary_val = resolved.value

    if diags:
        return diags

    target_val = prop_dict.get("value")
    if pred == "MATCHES_TYPOLOGY_RULE":
        if subject_id != assessment.record_id or attr_key != str(target_val) or op_str != "==":
            diags.append(
                VerificationDiagnostic(
                    code="PROPOSITION_MISMATCH",
                    message=f"MATCHES_TYPOLOGY_RULE must bind focal record_id with operator '==' and attribute_key == value.",
                    claim_id=claim_id,
                )
            )
        else:
            ok_rule, reason = evaluate_typology_prerequisites(str(target_val), assessment, pattern_report, typology_rules)
            if not ok_rule:
                diags.append(VerificationDiagnostic(code="PROPOSITION_MISMATCH", message=reason, claim_id=claim_id))
    elif pred == "RECOMMENDS_DISPOSITION":
        expected_action = expected_disposition_for_assessment(assessment, typology_rules)
        if subject_id != assessment.record_id or op_str != "==" or str(target_val) != expected_action:
            diags.append(
                VerificationDiagnostic(
                    code="PROPOSITION_MISMATCH",
                    message=f"Disposition '{target_val}' violates policy default '{expected_action}' for tier {assessment.risk_tier.value}.",
                    claim_id=claim_id,
                )
            )
    else:
        try:
            passed_op = bool(_OPERATORS[op_str](resolved_primary_val, target_val))
        except (TypeError, ValueError):
            passed_op = False
        if not passed_op:
            diags.append(
                VerificationDiagnostic(
                    code="PROPOSITION_MISMATCH",
                    message=(
                        f"Proposition {pred} ({resolved_primary_val!r} {op_str} {target_val!r}) evaluated False."
                    ),
                    claim_id=claim_id,
                )
            )

    try:
        prop_model = StructuredProposition.model_validate(prop_dict)
        expected_stmt = render_canonical_statement(prop_model)
        if _normalize_ws(rendered) != _normalize_ws(expected_stmt):
            diags.append(
                VerificationDiagnostic(
                    code="NARRATIVE_PROPOSITION_MISMATCH",
                    message=f"Claim rendered_statement diverges from canonical template: {rendered!r} != {expected_stmt!r}",
                    claim_id=claim_id,
                )
            )
    except ValidationError as exc:
        diags.append(
            VerificationDiagnostic(
                code="PROPOSITION_MISMATCH",
                message=f"Invalid proposition structure: {exc}",
                claim_id=claim_id,
            )
        )

    return diags


def _analyze_contradiction_group(
    subj: str,
    pred: str,
    attr: str,
    items: list[tuple[str | None, dict[str, Any]]],
) -> list[VerificationDiagnostic]:
    """Detect conflicting equality values, infeasible intervals, and conflicting sets in one bucket."""
    diags: list[VerificationDiagnostic] = []
    if len(items) < 2:
        return diags
    eq_vals: list[tuple[str | None, Any]] = []
    neq_vals: list[tuple[str | None, Any]] = []
    in_sets: list[tuple[str | None, set[Any]]] = []
    lo: float = -math.inf
    lo_inc = True
    hi: float = math.inf
    hi_inc = True
    has_num_bounds = False

    for cid, p in items:
        op = p.get("operator")
        val = _unwrap(p.get("value"))
        if op == "==":
            eq_vals.append((cid, val))
            if _is_number(val):
                fval = float(val)
                has_num_bounds = True
                if fval > lo:
                    lo, lo_inc = fval, True
                if fval < hi:
                    hi, hi_inc = fval, True
        elif op == "!=":
            neq_vals.append((cid, val))
        elif op == "in" and isinstance(val, list):
            in_sets.append((cid, {_unwrap(x) for x in val}))
        elif op in (">=", ">", "<=", "<") and _is_number(val):
            has_num_bounds = True
            fval = float(val)
            if op == ">=":
                if fval > lo:
                    lo, lo_inc = fval, True
            elif op == ">":
                if fval > lo or (math.isclose(fval, lo, abs_tol=1e-9) and lo_inc):
                    lo, lo_inc = fval, False
            elif op == "<=":
                if fval < hi:
                    hi, hi_inc = fval, True
            elif op == "<":
                if fval < hi or (math.isclose(fval, hi, abs_tol=1e-9) and hi_inc):
                    hi, hi_inc = fval, False

    # Multiple conflicting == values (unless pred allows distinct matches via different attribute_key)
    if len(eq_vals) >= 2:
        base_cid, base_v = eq_vals[0]
        for cid, v in eq_vals[1:]:
            if not _values_equal(base_v, v):
                diags.append(
                    VerificationDiagnostic(
                        code="CONTRADICTORY_CLAIMS",
                        message=f"Conflicting equality assertions on ({subj}, {pred}, {attr}): {base_v!r} vs {v!r}.",
                        claim_id=cid or base_cid,
                    )
                )

    for eq_cid, eq_v in eq_vals:
        for neq_cid, neq_v in neq_vals:
            if _values_equal(eq_v, neq_v):
                diags.append(
                    VerificationDiagnostic(
                        code="CONTRADICTORY_CLAIMS",
                        message=f"Contradictory == and != on ({subj}, {pred}, {attr}): {eq_v!r}.",
                        claim_id=neq_cid or eq_cid,
                    )
                )
        for in_cid, allowed in in_sets:
            if not any(_values_equal(eq_v, x) for x in allowed):
                diags.append(
                    VerificationDiagnostic(
                        code="CONTRADICTORY_CLAIMS",
                        message=f"Equality {eq_v!r} outside set {sorted(map(str, allowed))} on ({subj}, {pred}).",
                        claim_id=in_cid or eq_cid,
                    )
                )

    if has_num_bounds:
        infeasible = (lo > hi + 1e-9) or (math.isclose(lo, hi, abs_tol=1e-9) and (not lo_inc or not hi_inc))
        if infeasible:
            diags.append(
                VerificationDiagnostic(
                    code="CONTRADICTORY_CLAIMS",
                    message=f"Infeasible numeric interval ({lo}, {hi}) on ({subj}, {pred}, {attr}).",
                    claim_id=items[-1][0],
                )
            )

    return diags


def _contradiction_buckets(
    pred: str,
    entries: list[tuple[str | None, dict[str, Any]]],
) -> list[tuple[str, list[tuple[str | None, dict[str, Any]]]]]:
    """Split one (subject, predicate) group into buckets that must be mutually consistent.

    `attribute_key` only discriminates claims whose predicate is explicitly attribute-scoped
    (`MATCHES_TYPOLOGY_RULE`, `DETECTED_GRAPH_PATTERN`, SHAP/feature paths). For every other predicate
    an attribute_key cannot be used to hide a conflicting value, so the group is never split.
    """
    spec = PREDICATE_REGISTRY.get(pred)
    if spec is None or not spec.requires_attribute_key:
        return [("", entries)]

    buckets: dict[str, list[tuple[str | None, dict[str, Any]]]] = {}
    for cid, prop_dict in entries:
        buckets.setdefault(str(prop_dict.get("attribute_key") or ""), []).append((cid, prop_dict))

    partitions: list[tuple[str, list[tuple[str | None, dict[str, Any]]]]] = [
        (attr, items) for attr, items in buckets.items() if attr
    ]
    unscoped = buckets.get("", [])
    if unscoped:
        partitions.append(("", unscoped))
        # An unscoped claim of an attribute-scoped predicate is cross-checked against every scope.
        for attr, items in buckets.items():
            if attr:
                partitions.append((attr, [*unscoped, *items]))
    return partitions


def _detect_contradictions(claims: list[dict[str, Any]]) -> list[VerificationDiagnostic]:
    """Detect cross-claim conflicts on (subject_id, predicate), keyed by scope only when legitimate."""
    grouped: dict[tuple[str, str], list[tuple[str | None, dict[str, Any]]]] = {}
    for raw in claims:
        cid, prop_dict, _, _ = _extract_claim_fields(raw)
        key = (
            str(prop_dict.get("subject_id") or ""),
            str(prop_dict.get("predicate") or ""),
        )
        grouped.setdefault(key, []).append((cid, prop_dict))

    diags: list[VerificationDiagnostic] = []
    for (subj, pred), entries in grouped.items():
        for attr, items in _contradiction_buckets(pred, entries):
            diags.extend(_analyze_contradiction_group(subj, pred, attr, items))
    return diags


def _scan_text_safety(texts: list[str]) -> list[VerificationDiagnostic]:
    diags: list[VerificationDiagnostic] = []
    combined = "\n".join(texts)
    for pat in _FORBIDDEN_GROUND_TRUTH_PATTERNS:
        if pat.search(combined):
            diags.append(
                VerificationDiagnostic(
                    code="GROUND_TRUTH_LEAKAGE",
                    message=f"Forbidden ground-truth label reference matched pattern '{pat.pattern}'.",
                )
            )
    for pat in _FORBIDDEN_QUALITATIVE_ASSERTION_PATTERNS:
        if pat.search(combined):
            diags.append(
                VerificationDiagnostic(
                    code="UNSUPPORTED_QUALITATIVE_ASSERTION",
                    message=f"Unsupported qualitative/hallucinated assertion matched pattern '{pat.pattern}'.",
                )
            )
    return diags


def verify_investigation_report(
    report: InvestigationReport | dict[str, Any],
    assessment: CanonicalRiskAssessment,
    pattern_report: PatternDetectionReport,
    typology_rules: dict[str, Any],
    *,
    extra_claims: list[GroundedClaim | dict[str, Any]] | None = None,
) -> VerificationResult:
    """Enforce full allowlist, entity-path binding, consistency, contradiction, and closed-world prose rules."""
    diags: list[VerificationDiagnostic] = []

    if isinstance(report, InvestigationReport):
        raw_report = report.model_dump(mode="python")
        validated_report: InvestigationReport | None = report
    elif isinstance(report, dict):
        raw_report = report
        try:
            validated_report = InvestigationReport.model_validate(report)
        except ValidationError as exc:
            validated_report = None
            diags.append(
                VerificationDiagnostic(
                    code="SCHEMA_VALIDATION_ERROR",
                    message=f"InvestigationReport schema validation failed: {exc}",
                )
            )
    else:
        raise TypeError(f"Expected InvestigationReport or dict, got {type(report)!r}")

    summary_claims = list(raw_report.get("summary_claims") or [])
    typology_claims = list(raw_report.get("typology_claims") or [])
    next_step_claims = list(raw_report.get("next_step_claims") or [])
    report_claims = [*summary_claims, *typology_claims, *next_step_claims]
    all_claims = [*report_claims, *(extra_claims or [])]

    claim_by_id: dict[str, tuple[dict[str, Any], str]] = {}
    verified_ids: list[str] = []

    for raw_c in all_claims:
        c_diags = _verify_single_claim(raw_c, assessment, pattern_report, typology_rules)
        diags.extend(c_diags)
        cid, prop_dict, _, rendered = _extract_claim_fields(raw_c)
        if cid:
            if cid in claim_by_id and not c_diags:
                # Duplicate claim IDs must never carry distinct content silently
                if _normalize_ws(claim_by_id[cid][1]) != _normalize_ws(rendered):
                    diags.append(
                        VerificationDiagnostic(
                            code="CONTRADICTORY_CLAIMS",
                            message=f"Duplicate claim_id '{cid}' with differing statements.",
                            claim_id=cid,
                        )
                    )
            else:
                claim_by_id[cid] = (prop_dict, rendered)
                if not c_diags:
                    verified_ids.append(cid)

    # Cross-claim contradiction scan across all claims
    diags.extend(_detect_contradictions(all_claims))

    # Closed-world narrative compilation verification across all 3 sections
    bindings_raw = list(raw_report.get("sentence_bindings") or [])
    for section_name, expected_section_text in (
        ("executive_summary", str(raw_report.get("executive_summary") or "")),
        (
            "typology_mapping",
            " ".join(str(item.get("rationale") or "") for item in (raw_report.get("typology_mapping") or [])),
        ),
        (
            "recommended_next_steps",
            " ".join(str(item.get("instruction") or "") for item in (raw_report.get("recommended_next_steps") or [])),
        ),
    ):
        sec_bindings = [b for b in bindings_raw if b.get("section") == section_name]
        sec_bindings.sort(key=lambda b: int(b.get("sentence_index", -1)))
        if not sec_bindings:
            diags.append(
                VerificationDiagnostic(
                    code="UNGROUNDED_NARRATIVE_ASSERTION",
                    message=f"Missing SentenceClaimBindings for section '{section_name}'.",
                )
            )
            continue

        expected_indices = list(range(len(sec_bindings)))
        actual_indices = [int(b.get("sentence_index", -1)) for b in sec_bindings]
        if actual_indices != expected_indices:
            diags.append(
                VerificationDiagnostic(
                    code="UNGROUNDED_NARRATIVE_ASSERTION",
                    message=f"Non-contiguous sentence_index sequence in '{section_name}': {actual_indices}.",
                )
            )

        reconstructed_parts: list[str] = []
        for b in sec_bindings:
            b_text = str(b.get("text") or "")
            sup_ids = list(b.get("supporting_claim_ids") or [])
            if not sup_ids:
                diags.append(
                    VerificationDiagnostic(
                        code="UNGROUNDED_NARRATIVE_ASSERTION",
                        message=f"Sentence binding in '{section_name}' lacks supporting_claim_ids.",
                    )
                )
                continue
            missing = [cid for cid in sup_ids if cid not in claim_by_id]
            if missing:
                diags.append(
                    VerificationDiagnostic(
                        code="UNGROUNDED_NARRATIVE_ASSERTION",
                        message=f"Sentence binding references unknown/unverified claim_ids {missing}.",
                    )
                )
                continue

            canonical_join = " ".join(claim_by_id[cid][1].strip() for cid in sup_ids)
            if _normalize_ws(b_text) != _normalize_ws(canonical_join):
                diags.append(
                    VerificationDiagnostic(
                        code="UNGROUNDED_NARRATIVE_ASSERTION",
                        message=(
                            f"Closed-world violation in '{section_name}': narrative text {b_text!r} "
                            f"diverges from verified canonical proposition rendering {canonical_join!r}."
                        ),
                    )
                )
            reconstructed_parts.append(b_text.strip())

        if _normalize_ws(" ".join(reconstructed_parts)) != _normalize_ws(expected_section_text):
            diags.append(
                VerificationDiagnostic(
                    code="UNGROUNDED_NARRATIVE_ASSERTION",
                    message=(
                        f"Closed-world violation in '{section_name}': section prose contains text "
                        "not covered 1-to-1 by verified sentence_bindings."
                    ),
                )
            )

    # Verify typology_mapping items reference valid typology labels and verified claim IDs
    typologies_cfg = typology_rules.get("typologies", {})
    for t_item in raw_report.get("typology_mapping") or []:
        tid = str(t_item.get("typology_id") or "")
        tlabel = str(t_item.get("typology_label") or "")
        t_sup = list(t_item.get("supporting_claim_ids") or [])
        if tid == NO_TYPOLOGY_MATCH_ID:
            # An under-claiming report must not pass: verify that no configured typology applies.
            applicable = evaluate_all_typologies(assessment, pattern_report, typology_rules)
            if applicable:
                diags.append(
                    VerificationDiagnostic(
                        code="FALSE_NO_TYPOLOGY_MATCH",
                        message=(
                            f"'{NO_TYPOLOGY_MATCH_ID}' asserted but configured typology prerequisites "
                            f"hold for {applicable}."
                        ),
                    )
                )
            if tlabel != NO_TYPOLOGY_MATCH_LABEL:
                diags.append(
                    VerificationDiagnostic(
                        code="PROPOSITION_MISMATCH",
                        message=(
                            f"typology_label '{tlabel}' must equal the configured null-typology label "
                            f"'{NO_TYPOLOGY_MATCH_LABEL}' for '{NO_TYPOLOGY_MATCH_ID}'."
                        ),
                    )
                )
        else:
            if tid not in typologies_cfg:
                diags.append(
                    VerificationDiagnostic(
                        code="PROPOSITION_MISMATCH",
                        message=f"typology_id '{tid}' is not configured in config/typologies.yaml.",
                    )
                )
            elif str(typologies_cfg[tid].get("label")) != tlabel:
                diags.append(
                    VerificationDiagnostic(
                        code="PROPOSITION_MISMATCH",
                        message=f"typology_label '{tlabel}' does not match config label for '{tid}'.",
                    )
                )
            has_rule_support = any(
                cid in claim_by_id
                and str(claim_by_id[cid][0].get("predicate")) == "MATCHES_TYPOLOGY_RULE"
                and str(_unwrap(claim_by_id[cid][0].get("value"))) == tid
                and str(claim_by_id[cid][0].get("attribute_key") or "") == tid
                for cid in t_sup
            )
            if not has_rule_support:
                diags.append(
                    VerificationDiagnostic(
                        code="MISSING_TYPOLOGY_RULE_SUPPORT",
                        message=(
                            f"Typology item '{tid}' requires at least one supporting MATCHES_TYPOLOGY_RULE "
                            "claim whose value and attribute_key equal its typology_id."
                        ),
                    )
                )
        if not t_sup or any(cid not in claim_by_id for cid in t_sup):
            diags.append(
                VerificationDiagnostic(
                    code="UNGROUNDED_NARRATIVE_ASSERTION",
                    message=f"Typology item '{tid}' has missing or unknown supporting_claim_ids.",
                )
            )

    # Verify recommended_next_steps match disposition policy
    expected_action = expected_disposition_for_assessment(assessment, typology_rules)
    for s_item in raw_report.get("recommended_next_steps") or []:
        acode = str(s_item.get("action_code") or "")
        s_sup = list(s_item.get("supporting_claim_ids") or [])
        if acode != expected_action:
            diags.append(
                VerificationDiagnostic(
                    code="PROPOSITION_MISMATCH",
                    message=f"Recommended action '{acode}' mismatches policy '{expected_action}'.",
                )
            )
        if not s_sup or any(cid not in claim_by_id for cid in s_sup):
            diags.append(
                VerificationDiagnostic(
                    code="UNGROUNDED_NARRATIVE_ASSERTION",
                    message=f"Recommended step '{acode}' has missing or unknown supporting_claim_ids.",
                )
            )

    # Disclaimer & Ground-Truth Isolation Gate
    limits_text = str(raw_report.get("limitations_and_uncertainty") or "")
    if _normalize_ws(assessment.label_semantics_disclaimer) not in _normalize_ws(limits_text):
        diags.append(
            VerificationDiagnostic(
                code="MISSING_DISCLAIMER",
                message="Mandatory dataset proxy-label disclaimer missing from limitations_and_uncertainty.",
            )
        )
    if _normalize_ws(pattern_report.disclaimer) not in _normalize_ws(limits_text):
        diags.append(
            VerificationDiagnostic(
                code="MISSING_DISCLAIMER",
                message="Mandatory graph-pattern heuristic disclaimer missing from limitations_and_uncertainty.",
            )
        )

    limits_remainder = _normalize_ws(limits_text)
    limits_remainder = limits_remainder.replace(_normalize_ws(assessment.label_semantics_disclaimer), "").strip()
    limits_remainder = limits_remainder.replace(_normalize_ws(pattern_report.disclaimer), "").strip()

    prose_corpus = [
        str(raw_report.get("executive_summary") or ""),
        *[str(item.get("rationale") or "") for item in (raw_report.get("typology_mapping") or [])],
        *[str(item.get("instruction") or "") for item in (raw_report.get("recommended_next_steps") or [])],
        *[str(x) for x in (raw_report.get("benign_alternatives") or [])],
        limits_remainder,
        *[str(c.get("rendered_statement") if isinstance(c, dict) else c.rendered_statement) for c in all_claims],
    ]
    diags.extend(_scan_text_safety(prose_corpus))

    del validated_report
    warnings = [f"[{d.code}] {d.message}" for d in diags]
    return VerificationResult(
        passed=len(diags) == 0,
        warnings=warnings,
        diagnostics=diags,
        verified_claim_ids=verified_ids if len(diags) == 0 else [],
    )


def verify_claims(
    claims: list[GroundedClaim | dict[str, Any]],
    assessment: CanonicalRiskAssessment,
    pattern_report: PatternDetectionReport,
    typology_rules: dict[str, Any],
) -> VerificationResult:
    """Verify individual claims for allowlist, entity-path binding, data consistency, and contradictions."""
    diags: list[VerificationDiagnostic] = []
    verified_ids: list[str] = []
    for raw_c in claims:
        c_diags = _verify_single_claim(raw_c, assessment, pattern_report, typology_rules)
        diags.extend(c_diags)
        cid, _, _, rendered = _extract_claim_fields(raw_c)
        diags.extend(_scan_text_safety([rendered]))
        if cid and not c_diags:
            verified_ids.append(cid)
    diags.extend(_detect_contradictions(claims))
    warnings = [f"[{d.code}] {d.message}" for d in diags]
    return VerificationResult(
        passed=len(diags) == 0,
        warnings=warnings,
        diagnostics=diags,
        verified_claim_ids=verified_ids if len(diags) == 0 else [],
    )
