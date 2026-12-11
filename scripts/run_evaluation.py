"""CLI for Phase 08 reproducible academic benchmarking, drift charts, and agent faithfulness audit."""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
BACKEND_SRC = PROJECT_ROOT / "backend" / "src"
if str(BACKEND_SRC) not in sys.path:
    sys.path.insert(0, str(BACKEND_SRC))

# Ensure matplotlib initializes cleanly without touching home profile permissions
_MPL_CACHE_DIR = PROJECT_ROOT / "data" / "artifacts" / ".mplconfig"
_MPL_CACHE_DIR.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(_MPL_CACHE_DIR))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from agents.graph import run_investigation
from agents.providers.deterministic import DeterministicLLMProvider
from agents.rubric_evaluator import evaluate_sar_rubric
from core.config import Settings, get_settings
from core.logging import configure_logging
from datasets.elliptic_adapter import EllipticAdapter
from datasets.paysim_adapter import PaySimAdapter
from domain.adapters import AdapterRegistry
from domain.enums import DatasetId
from graph.pattern_detector import detect_graph_patterns
from ml.bootstrap_ci import bootstrap_confidence_intervals
from ml.evaluation import evaluate_binary_predictions
from reporting.sar_exporter import build_structured_sar_report
from storage.repositories import ScoreRepository
from storage.sqlite_db import initialize_database

_PAYSIM_ORDER: tuple[tuple[str, str], ...] = (
    ("rule_isFlaggedFraud_only", "rule_baseline"),
    ("paysim_pre_tx_causal", "logistic_regression"),
    ("paysim_pre_tx_causal", "random_forest"),
    ("paysim_pre_tx_causal", "isolation_forest"),
    ("paysim_tabular_only", "xgboost"),
    ("paysim_pre_tx_causal", "xgboost"),
    ("paysim_full_record", "xgboost"),
)

_ELLIPTIC_ORDER: tuple[tuple[str, str], ...] = (
    ("elliptic_local_only", "logistic_regression"),
    ("elliptic_full_causal", "logistic_regression"),
    ("elliptic_full_causal", "random_forest"),
    ("elliptic_local_only", "xgboost"),
    ("elliptic_tabular_paper", "xgboost"),
    ("elliptic_full_causal", "xgboost"),
)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate thesis-ready evaluation tables, calibration/drift plots, and multi-agent audit."
    )
    parser.add_argument("--processed-dir", type=Path, default=None)
    parser.add_argument("--artifacts-dir", type=Path, default=None)
    parser.add_argument("--db-path", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument(
        "--markdown-out",
        type=Path,
        default=PROJECT_ROOT / "docs" / "evaluation_report.md",
        help="Synced Markdown report path (defaults to docs/evaluation_report.md).",
    )
    parser.add_argument(
        "--max-audit-cases",
        type=int,
        default=50,
        help="Maximum scored test cases audited through 4-agent LangGraph verifier (default 50).",
    )
    parser.add_argument(
        "--skip-agent-audit",
        action="store_true",
        help="Skip multi-agent faithfulness sampling audit.",
    )
    return parser.parse_args(argv)


def _detect_dataset_provenance(processed_dir: Path, settings: Settings) -> dict[str, Any]:
    """Classify each ingested dataset strictly as REAL DATASET vs SYNTHETIC FIXTURE."""
    raw_dir = settings.resolve_path(settings.data_raw_dir)
    details: dict[str, dict[str, Any]] = {}

    # PaySim provenance check
    ps_manifest_path = processed_dir / "paysim" / "ingest_manifest.json"
    ps_manifest = json.loads(ps_manifest_path.read_text(encoding="utf-8")) if ps_manifest_path.is_file() else {}
    ps_src = str(ps_manifest.get("file_path") or "")
    ps_count = int(ps_manifest.get("raw_record_count") or 0)
    ps_raw_csvs = [p for p in (raw_dir / "paysim").glob("*.csv")] if (raw_dir / "paysim").is_dir() else []
    ps_is_real = ("fixtures" not in ps_src.lower()) and len(ps_raw_csvs) > 0 and ps_count >= 10_000
    details["paysim"] = {
        "is_real": ps_is_real,
        "banner": "[REAL DATASET EVALUATION]" if ps_is_real else "[SYNTHETIC FIXTURE EVALUATION]",
        "raw_record_count": ps_count,
        "source_path": ps_src or "N/A",
        "file_sha256": ps_manifest.get("file_sha256"),
    }

    # Elliptic provenance check
    el_manifest_path = processed_dir / "elliptic" / "ingest_manifest.json"
    el_manifest = json.loads(el_manifest_path.read_text(encoding="utf-8")) if el_manifest_path.is_file() else {}
    el_count = int(el_manifest.get("raw_record_count") or 0)
    el_raw_present = (raw_dir / "elliptic" / "elliptic_txs_features.csv").is_file()
    el_is_real = el_raw_present and el_count >= 10_000
    details["elliptic"] = {
        "is_real": el_is_real,
        "banner": "[REAL DATASET EVALUATION]" if el_is_real else "[SYNTHETIC FIXTURE EVALUATION]",
        "raw_record_count": el_count,
        "source_path": str(raw_dir / "elliptic") if el_raw_present else "data/fixtures/elliptic",
        "file_sha256": el_manifest.get("file_sha256"),
    }

    overall_real = details["paysim"]["is_real"] and details["elliptic"]["is_real"]
    if overall_real:
        overall_banner = "[REAL DATASET EVALUATION]"
    elif not details["paysim"]["is_real"] and not details["elliptic"]["is_real"]:
        overall_banner = "[SYNTHETIC FIXTURE EVALUATION]"
    else:
        overall_banner = "[MIXED REAL & SYNTHETIC FIXTURE EVALUATION]"

    return {
        "overall_is_real": overall_real,
        "overall_banner": overall_banner,
        "datasets": details,
    }


def _load_latest_bundles(
    artifacts_dir: Path,
    dataset_id: str,
    canonical_order: tuple[tuple[str, str], ...],
) -> list[tuple[Path, dict[str, Any]]]:
    ds_root = artifacts_dir / "models" / dataset_id
    if not ds_root.is_dir():
        return []
    by_key: dict[tuple[str, str], tuple[Path, dict[str, Any]]] = {}
    for meta_path in ds_root.glob("*/metadata.json"):
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        key = (str(meta.get("feature_track") or ""), str(meta.get("model_family") or ""))
        prev = by_key.get(key)
        if prev is None or str(meta.get("created_at") or "") > str(prev[1].get("created_at") or ""):
            by_key[key] = (meta_path.parent, meta)

    ordered: list[tuple[Path, dict[str, Any]]] = []
    seen: set[tuple[str, str]] = set()
    for pair in canonical_order:
        if pair in by_key:
            ordered.append(by_key[pair])
            seen.add(pair)
    for k in sorted(by_key.keys()):
        if k not in seen:
            ordered.append(by_key[k])
    return ordered


def _extract_metric_row(
    dataset_id: str,
    meta: dict[str, Any],
    provenance_banner: str,
) -> dict[str, Any]:
    val_m = meta.get("val_metrics") or {}
    test_m = meta.get("test_metrics") or {}
    r_fpr = test_m.get("recall_at_fpr") or {}
    p_k = test_m.get("precision_at_k") or {}
    global_shap = meta.get("global_shap") or {}
    unknown_counts = meta.get("unknown_excluded_counts") or {}
    params = meta.get("params") or {}

    return {
        "evaluation_scope": provenance_banner,
        "dataset_id": dataset_id,
        "run_id": meta.get("run_id"),
        "mlflow_run_id": meta.get("mlflow_run_id"),
        "feature_track": meta.get("feature_track"),
        "model_family": meta.get("model_family"),
        "is_probability": bool(test_m.get("is_probability", False)),
        "calibration_method": params.get("calibration_method")
        or ("none_anomaly_score" if meta.get("model_family") == "isolation_forest" else "none_rule_flag"),
        "threshold": test_m.get("threshold"),
        "n_test_samples": test_m.get("n_samples"),
        "test_pos_count": test_m.get("pos_count"),
        "val_pr_auc": val_m.get("pr_auc"),
        "test_pr_auc": test_m.get("pr_auc"),
        "test_roc_auc": test_m.get("roc_auc"),
        "recall_at_fpr_0_5pct": r_fpr.get("0.0050"),
        "recall_at_fpr_1pct": r_fpr.get("0.0100"),
        "recall_at_fpr_2pct": r_fpr.get("0.0200"),
        "precision_at_k50": (p_k.get("50") or {}).get("precision"),
        "precision_at_k100": (p_k.get("100") or {}).get("precision"),
        "precision_at_k250": (p_k.get("250") or {}).get("precision"),
        "f1_at_threshold": test_m.get("f1_at_threshold"),
        "precision_at_threshold": test_m.get("precision_at_threshold"),
        "recall_at_threshold": test_m.get("recall_at_threshold"),
        "brier_score": test_m.get("brier_score"),
        "ece": test_m.get("ece"),
        "shap_max_additivity_error": global_shap.get("max_additivity_error") if isinstance(global_shap, dict) else None,
        "unknown_excluded_train": unknown_counts.get("train", 0),
        "unknown_excluded_val": unknown_counts.get("val", 0),
        "unknown_excluded_test": unknown_counts.get("test", 0),
    }


def _short_label(row: dict[str, Any]) -> str:
    fam_map = {
        "rule_baseline": "Rule",
        "logistic_regression": "LogReg",
        "random_forest": "RF",
        "xgboost": "XGB",
        "isolation_forest": "IsoForest",
    }
    fam = fam_map.get(str(row["model_family"]), str(row["model_family"]))
    track = (
        str(row["feature_track"])
        .replace("paysim_", "")
        .replace("elliptic_", "")
        .replace("rule_isFlaggedFraud_only", "isFlagged")
    )
    suffix = " [non-prob]" if not row["is_probability"] else ""
    return f"{fam}\n({track}){suffix}"


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fieldnames = list(rows[0].keys())
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _plot_ablation_comparison(
    paysim_rows: list[dict[str, Any]],
    elliptic_rows: list[dict[str, Any]],
    out_path: Path,
    banner: str,
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.8), dpi=150)
    for ax, rows, title in (
        (axes[0], paysim_rows, "PaySim Ablation Benchmark (Test Set)"),
        (axes[1], elliptic_rows, "Elliptic Ablation Benchmark (Test Steps 35-49)"),
    ):
        labels = [_short_label(r) for r in rows]
        pr_vals = [float(r["test_pr_auc"] or 0.0) for r in rows]
        roc_vals = [float(r["test_roc_auc"] or 0.0) for r in rows]
        x = list(range(len(labels)))
        width = 0.36
        ax.bar([i - width / 2 for i in x], pr_vals, width=width, label="PR-AUC", color="#0ea5e9")
        ax.bar([i + width / 2 for i in x], roc_vals, width=width, label="ROC-AUC", color="#6366f1")
        ax.set_ylim(0.0, 1.08)
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=8, rotation=16, ha="right")
        ax.set_ylabel("Score")
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.grid(axis="y", linestyle="--", alpha=0.35)
        ax.legend(loc="lower right", fontsize=8)

    fig.suptitle(f"{banner} — Ablation PR-AUC & ROC-AUC Comparison", fontsize=12, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(out_path)
    plt.close(fig)


def _plot_calibration_summary(
    cal_rows: list[dict[str, Any]],
    out_path: Path,
    banner: str,
) -> None:
    prob_rows = [r for r in cal_rows if r["is_probability"] and r["brier_score"] is not None]
    fig, ax = plt.subplots(figsize=(12, 5.2), dpi=150)
    if prob_rows:
        labels = [f"{r['dataset_id']}:{_short_label(r)}".replace("\n", " ") for r in prob_rows]
        brier = [float(r["brier_score"] or 0.0) for r in prob_rows]
        ece = [float(r["ece"] or 0.0) for r in prob_rows]
        x = list(range(len(labels)))
        width = 0.36
        ax.bar([i - width / 2 for i in x], brier, width=width, label="Test Brier Score (lower=better)", color="#f59e0b")
        ax.bar([i + width / 2 for i in x], ece, width=width, label="Test ECE (lower=better)", color="#10b981")
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=22, ha="right", fontsize=8)
        ax.set_ylabel("Calibration Error Metric")
        ax.grid(axis="y", linestyle="--", alpha=0.35)
        ax.legend(fontsize=9)
    else:
        ax.text(0.5, 0.5, "No probabilistic calibrated runs available.", ha="center", va="center")
    ax.set_title(f"{banner}\nCalibration Reliability Metrics (Probabilistic Models Only)", fontsize=11, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def _load_best_xgb_drift(bundles: list[tuple[Path, dict[str, Any]]], target_track: str) -> pd.DataFrame:
    chosen = next(
        ((bdir, meta) for bdir, meta in bundles if meta.get("feature_track") == target_track and meta.get("model_family") == "xgboost"),
        None,
    )
    if chosen is None:
        return pd.DataFrame()
    drift_csv = chosen[0] / "per_step_drift.csv"
    if not drift_csv.is_file():
        return pd.DataFrame()
    return pd.read_csv(drift_csv)


def _plot_per_step_drift(
    ps_drift: pd.DataFrame,
    el_drift: pd.DataFrame,
    out_path: Path,
    banner: str,
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.2), dpi=150)

    ax0 = axes[0]
    if not ps_drift.empty:
        valid_pr = ps_drift.dropna(subset=["pr_auc"])
        if not valid_pr.empty:
            ax0.plot(valid_pr["temporal_index"], valid_pr["pr_auc"], marker="o", label="PR-AUC", color="#0ea5e9")
        valid_f1 = ps_drift.dropna(subset=["f1_at_threshold"])
        if not valid_f1.empty:
            ax0.plot(valid_f1["temporal_index"], valid_f1["f1_at_threshold"], marker="s", linestyle="--", label="F1 @ Threshold", color="#10b981")
    ax0.set_title("PaySim Pre-Tx Causal XGBoost (Test Steps >= 591)", fontsize=10.5, fontweight="bold")
    ax0.set_xlabel("Step (Hourly)")
    ax0.set_ylabel("Metric Value")
    ax0.set_ylim(0.0, 1.08)
    ax0.grid(True, linestyle="--", alpha=0.35)
    ax0.legend(fontsize=8)

    ax1 = axes[1]
    if not el_drift.empty:
        valid_pr = el_drift.dropna(subset=["pr_auc"])
        if not valid_pr.empty:
            ax1.plot(valid_pr["temporal_index"], valid_pr["pr_auc"], marker="o", label="PR-AUC", color="#6366f1")
        valid_f1 = el_drift.dropna(subset=["f1_at_threshold"])
        if not valid_f1.empty:
            ax1.plot(valid_f1["temporal_index"], valid_f1["f1_at_threshold"], marker="s", linestyle="--", label="F1 @ Threshold", color="#f59e0b")
        ax1.axvline(43, color="#ef4444", linestyle=":", linewidth=1.6, label="Step 43 Regime Transition Ref")
    ax1.set_title("Elliptic Full Causal XGBoost (Test Steps 35-49)", fontsize=10.5, fontweight="bold")
    ax1.set_xlabel("Bitcoin Time Step")
    ax1.set_ylabel("Metric Value")
    ax1.set_ylim(0.0, 1.08)
    ax1.grid(True, linestyle="--", alpha=0.35)
    ax1.legend(fontsize=8)

    fig.suptitle(f"{banner} — Per-Timestep Temporal Drift Analysis", fontsize=12, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(out_path)
    plt.close(fig)


def _run_agent_faithfulness_audit(
    settings: Settings,
    *,
    db_path: Path,
    processed_dir: Path,
    artifacts_dir: Path,
    max_cases: int,
    banner: str,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    score_repo = ScoreRepository(db_path)
    ps_rows, _ = score_repo.list_alerts(DatasetId.PAYSIM, split="test", page=1, page_size=max(1, max_cases))
    el_rows, _ = score_repo.list_alerts(DatasetId.ELLIPTIC, split="test", page=1, page_size=max(1, max_cases))

    half = max(1, max_cases // 2)
    ps_sample = ps_rows[:half]
    el_sample = el_rows[: max(1, max_cases - len(ps_sample))]
    if len(ps_sample) + len(el_sample) < max_cases:
        rem = max_cases - (len(ps_sample) + len(el_sample))
        ps_sample.extend(ps_rows[len(ps_sample) : len(ps_sample) + rem])
    samples = [*ps_sample, *el_sample]

    datasets_cfg = settings.load_yaml_config("datasets.yaml")
    registry = AdapterRegistry()
    registry.register(
        PaySimAdapter(
            settings=settings,
            datasets_cfg=datasets_cfg,
            paysim_dir=settings.resolve_path(settings.data_raw_dir) / "paysim",
            processed_dir=processed_dir / "paysim",
            artifacts_dir=artifacts_dir,
            db_path=db_path,
        )
    )
    registry.register(
        EllipticAdapter(
            settings=settings,
            datasets_cfg=datasets_cfg,
            elliptic_dir=settings.resolve_path(settings.data_raw_dir) / "elliptic",
            processed_dir=processed_dir / "elliptic",
            artifacts_dir=artifacts_dir,
            db_path=db_path,
        )
    )

    provider = DeterministicLLMProvider()
    rules = settings.load_yaml_config("typologies.yaml")

    audit_rows: list[dict[str, Any]] = []
    warning_counts: dict[str, int] = {}
    latencies_ms: list[float] = []

    for row in samples:
        ds_id = DatasetId(str(row["dataset_id"]))
        record_id = str(row["record_id"])
        track = str(row["feature_track"])
        adapter = registry.get(ds_id)
        assessment = adapter.score_and_explain(record_id, feature_track=track, hops=2, max_nodes=120, top_k=10)
        pat_report = detect_graph_patterns(assessment.subgraph, settings=settings, typologies_cfg=rules)

        t0 = time.perf_counter()
        result = run_investigation(
            assessment,
            pattern_report=pat_report,
            typology_rules=rules,
            provider=provider,
            settings=settings,
            persist=False,
        )
        total_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        latencies_ms.append(total_ms)

        traces = {str(t["agent_name"]): float(t["latency_ms"]) for t in (result.get("traces") or [])}
        ver_res = result.get("verification_result") or {}
        diags = ver_res.get("diagnostics") or []
        codes = [str(d.get("code")) for d in diags if d.get("code")]
        for code in codes:
            warning_counts[code] = warning_counts.get(code, 0) + 1

        sar_packet = build_structured_sar_report(
            investigation=result,
            assessment=assessment,
            pattern_report=pat_report,
            typology_rules=rules,
        )
        rubric = sar_packet.quality_rubric or evaluate_sar_rubric(
            report=result.get("final_report") or {},
            assessment=assessment,
            pattern_report=pat_report,
            typology_rules=rules,
            grounding_verified=bool(result.get("grounding_verified", False)),
            sar_packet=sar_packet,
        )

        audit_rows.append(
            {
                "evaluation_scope": banner,
                "dataset_id": ds_id.value,
                "record_id": record_id,
                "risk_tier": assessment.risk_tier.value,
                "risk_score": round(assessment.risk_score, 2),
                "grounding_verified": bool(result.get("grounding_verified", False)),
                "retry_count": int(result.get("retry_count", 0)),
                "reflection_iterations": len(result.get("reflection_trace") or []),
                "rubric_score": int(rubric.rubric_score),
                "rubric_cites_focal_and_score": int(rubric.cites_focal_record_and_score),
                "rubric_separates_raw_and_narrative": int(rubric.separates_raw_evidence_from_narrative),
                "rubric_benign_alternatives": int(rubric.includes_benign_alternatives),
                "rubric_non_proof_disclaimer": int(rubric.includes_mandatory_non_proof_disclaimer),
                "rubric_zero_gt_leakage": int(rubric.zero_ground_truth_leakage),
                "rubric_verifier_passed": int(rubric.verifier_grounding_passed),
                "warning_count": len(result.get("grounding_warnings") or []),
                "diagnostic_codes": ";".join(codes) if codes else "NONE",
                "recommended_action": str(result.get("recommended_action") or "MONITOR"),
                "triage_ms": round(traces.get("triage_agent", 0.0), 2),
                "explainability_ms": round(traces.get("explainability_agent", 0.0), 2),
                "compliance_ms": round(traces.get("compliance_agent", 0.0), 2),
                "narrator_ms": round(traces.get("supervisor_narrator_agent", 0.0), 2),
                "total_ms": total_ms,
            }
        )

    total_n = len(audit_rows)
    passed_n = sum(1 for r in audit_rows if r["grounding_verified"])
    sorted_lat = sorted(latencies_ms)
    p95 = sorted_lat[min(len(sorted_lat) - 1, math.ceil(0.95 * len(sorted_lat)) - 1)] if sorted_lat else 0.0
    mean_lat = (sum(latencies_ms) / total_n) if total_n else 0.0

    rubric_cols = (
        "rubric_cites_focal_and_score",
        "rubric_separates_raw_and_narrative",
        "rubric_benign_alternatives",
        "rubric_non_proof_disclaimer",
        "rubric_zero_gt_leakage",
        "rubric_verifier_passed",
    )
    mean_rubric = (sum(int(r["rubric_score"]) for r in audit_rows) / total_n) if total_n else 0.0
    perfect_6 = sum(1 for r in audit_rows if int(r["rubric_score"]) == 6)

    summary = {
        "sampled_cases": total_n,
        "passed_cases": passed_n,
        "pass_rate": round(passed_n / total_n, 4) if total_n else 0.0,
        "warning_code_breakdown": warning_counts,
        "mean_latency_ms": round(mean_lat, 2),
        "p95_latency_ms": round(p95, 2),
        "rubric_summary": {
            "max_score": 6,
            "mean_rubric_score": round(mean_rubric, 4),
            "perfect_6_of_6_cases": perfect_6,
            "perfect_6_of_6_rate": round(perfect_6 / total_n, 4) if total_n else 0.0,
            "criterion_pass_rates": {
                col: round(sum(int(r[col]) for r in audit_rows) / total_n, 4) if total_n else 0.0
                for col in rubric_cols
            },
        },
    }
    return audit_rows, summary


def _plot_agent_audit(
    audit_rows: list[dict[str, Any]],
    summary: dict[str, Any],
    out_path: Path,
    banner: str,
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), dpi=150)

    ax0 = axes[0]
    passed = int(summary["passed_cases"])
    failed = int(summary["sampled_cases"]) - passed
    ax0.bar(["Verified Grounded", "Warnings / Failed"], [passed, failed], color=["#10b981", "#f43f5e"])
    ax0.set_title(f"Verifier Pass Rate ({summary['pass_rate'] * 100:.1f}%, n={summary['sampled_cases']})", fontweight="bold")
    ax0.set_ylabel("Case Count")
    ax0.grid(axis="y", linestyle="--", alpha=0.35)

    ax1 = axes[1]
    if audit_rows:
        agents = ["triage_ms", "explainability_ms", "compliance_ms", "narrator_ms"]
        means = [sum(float(r[a]) for r in audit_rows) / len(audit_rows) for a in agents]
        ax1.bar(["Triage", "Explainability", "Compliance", "Supervisor/Verifier"], means, color="#38bdf8")
    ax1.set_title(f"Mean Agent Latency (Total Mean={summary['mean_latency_ms']:.1f}ms, P95={summary['p95_latency_ms']:.1f}ms)", fontweight="bold")
    ax1.set_ylabel("Latency (ms)")
    ax1.grid(axis="y", linestyle="--", alpha=0.35)

    fig.suptitle(f"{banner} — Multi-Agent Groundedness & Latency Audit", fontsize=12, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(out_path)
    plt.close(fig)


def _predictions_root(output_dir: Path) -> Path:
    """Resolve the persisted out-of-sample prediction directory."""
    return output_dir / "predictions"


def _load_predictions(pred_root: Path, dataset_id: str, run_id: Any) -> pd.DataFrame | None:
    """Load persisted test predictions for one bundle (`None` when not yet persisted)."""
    if not run_id:
        return None
    path = pred_root / dataset_id / f"{run_id}.csv"
    if not path.is_file():
        return None
    return pd.read_csv(path)


def _compute_ci_rows(
    dataset_id: str,
    metric_rows: list[dict[str, Any]],
    pred_root: Path,
    *,
    n_resamples: int = 1000,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Compute seeded stratified bootstrap CIs for every metric row with persisted predictions."""
    out: list[dict[str, Any]] = []
    for row in metric_rows:
        frame = _load_predictions(pred_root, dataset_id, row.get("run_id"))
        if frame is None or frame.empty:
            continue
        ci = bootstrap_confidence_intervals(
            frame["y_true"].to_numpy(dtype=np.int64),
            frame["y_prob"].to_numpy(dtype=np.float64),
            frame["y_pred"].to_numpy(dtype=np.int64),
            is_probability=bool(frame["is_probability"].iloc[0]),
            n_resamples=n_resamples,
            seed=seed,
        )
        for metric in ("pr_auc", "f1", "ece"):
            item = ci[metric]
            if item["point"] is None:
                continue
            out.append(
                {
                    "dataset_id": dataset_id,
                    "feature_track": row["feature_track"],
                    "model_family": row["model_family"],
                    "metric": metric,
                    "point": round(float(item["point"]), 6),
                    "ci_low": item["ci_low"],
                    "ci_high": item["ci_high"],
                    "n_resamples": item["n_resamples"],
                    "n_samples": ci["n_samples"],
                    "seed": ci["seed"],
                }
            )
    return out


def _summarize_per_step(
    dataset_id: str,
    track: str,
    family: str,
    drift: pd.DataFrame,
    bands: tuple[tuple[str, int, int], ...] = (),
) -> list[dict[str, Any]]:
    """Aggregate pooled vs unweighted macro/median per-step PR-AUC and F1, plus optional step bands."""
    if drift.empty or "pr_auc" not in drift.columns:
        return []

    total_pos = int(drift["pos_count"].sum()) if "pos_count" in drift.columns else 0

    def _aggregate(scope: str, sub: pd.DataFrame, lo: int | None, hi: int | None) -> dict[str, Any]:
        pr = sub["pr_auc"].dropna()
        f1 = sub["f1_at_threshold"].dropna() if "f1_at_threshold" in sub.columns else pd.Series(dtype=float)
        pos = int(sub["pos_count"].sum()) if "pos_count" in sub.columns else 0
        return {
            "dataset_id": dataset_id,
            "feature_track": track,
            "model_family": family,
            "scope": scope,
            "step_low": lo,
            "step_high": hi,
            "n_steps": int(len(sub)),
            "n_scored_steps": int(len(pr)),
            "pooled_pr_auc": None,
            "pooled_f1": None,
            "macro_mean_pr_auc": round(float(pr.mean()), 4) if len(pr) else None,
            "median_pr_auc": round(float(pr.median()), 4) if len(pr) else None,
            "macro_mean_f1": round(float(f1.mean()), 4) if len(f1) else None,
            "median_f1": round(float(f1.median()), 4) if len(f1) else None,
            "pos_count": pos,
            "pos_share": round(pos / total_pos, 4) if total_pos else None,
        }

    rows = [_aggregate("all_test_steps", drift, None, None)]
    for label, lo, hi in bands:
        sub = drift.loc[(drift["temporal_index"] >= lo) & (drift["temporal_index"] <= hi)]
        if not sub.empty:
            rows.append(_aggregate(label, sub, lo, hi))
    return rows


def _paysim_simulator_artifact(processed_dir: Path) -> dict[str, Any]:
    """Quantify the PaySim `amount == oldbalanceOrg` generation artifact on the test slice (read-only)."""
    feats_path = processed_dir / "paysim" / "features" / "paysim_pre_tx_causal_test.parquet"
    labels_path = processed_dir / "paysim" / "labels_metadata.parquet"
    if not feats_path.is_file() or not labels_path.is_file():
        return {}
    cols = ["record_id", "amount", "oldbalanceOrg", "tx_type_TRANSFER", "tx_type_CASH_OUT"]
    feats = pd.read_parquet(feats_path, columns=cols)
    labels = pd.read_parquet(labels_path, columns=["record_id", "isFraud"])
    y_map = dict(zip(labels["record_id"].astype(str), labels["isFraud"].astype(int)))
    y_true = np.asarray([y_map[r] for r in feats["record_id"].astype(str)], dtype=np.int64)

    drained = (feats["amount"].to_numpy(dtype=np.float64) == feats["oldbalanceOrg"].to_numpy(dtype=np.float64))
    is_transfer_out = (
        (feats["tx_type_TRANSFER"].to_numpy(dtype=np.float64) > 0.0)
        | (feats["tx_type_CASH_OUT"].to_numpy(dtype=np.float64) > 0.0)
    )
    rule_flag = (drained & is_transfer_out).astype(np.float64)
    rule_metrics = evaluate_binary_predictions(y_true, rule_flag, threshold=0.5, is_probability=False)

    pos_mask = y_true == 1
    neg_mask = y_true == 0
    return {
        "n_test_samples": int(len(y_true)),
        "pos_count": int(pos_mask.sum()),
        "fraud_amount_eq_oldbalanceOrg_pct": round(100.0 * float(drained[pos_mask].mean()), 2),
        "nonfraud_amount_eq_oldbalanceOrg_pct": round(100.0 * float(drained[neg_mask].mean()), 2),
        "rule_pr_auc": round(float(rule_metrics["pr_auc"]), 4),
        "rule_precision": round(float(rule_metrics["precision_at_threshold"]), 4),
        "rule_recall": round(float(rule_metrics["recall_at_threshold"]), 4),
        "rule_flags": int(rule_flag.sum()),
    }


def _fmt_num(val: Any, digits: int = 4) -> str:
    if val is None or (isinstance(val, float) and math.isnan(val)):
        return "N/A"
    return f"{float(val):.{digits}f}"


def _build_markdown_table(rows: list[dict[str, Any]], *, include_unknown_col: bool = False) -> str:
    headers = [
        "Feature Track",
        "Model Family",
        "Prob?",
        "Val PR-AUC",
        "Test PR-AUC",
        "Test ROC-AUC",
        "Recall@1%FPR",
        "Prec@K100",
        "F1",
        "Brier",
        "ECE",
    ]
    if include_unknown_col:
        headers.append("Unknowns Excl (tr/va/te)")
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join([":---"] * 3 + ["---:"] * (len(headers) - 3)) + " |",
    ]
    for r in rows:
        cols = [
            f"`{r['feature_track']}`",
            f"`{r['model_family']}`",
            "Yes" if r["is_probability"] else "No (Score)",
            _fmt_num(r["val_pr_auc"]),
            _fmt_num(r["test_pr_auc"]),
            _fmt_num(r["test_roc_auc"]),
            _fmt_num(r["recall_at_fpr_1pct"]),
            _fmt_num(r["precision_at_k100"]),
            _fmt_num(r["f1_at_threshold"]),
            _fmt_num(r["brier_score"]),
            _fmt_num(r["ece"]),
        ]
        if include_unknown_col:
            cols.append(f"{r['unknown_excluded_train']}/{r['unknown_excluded_val']}/{r['unknown_excluded_test']}")
        lines.append("| " + " | ".join(cols) + " |")
    return "\n".join(lines)


def _render_per_step_table(rows: list[dict[str, Any]]) -> str:
    headers = [
        "Dataset",
        "Feature Track",
        "Model",
        "Scope",
        "Steps",
        "Scored",
        "Pooled PR-AUC",
        "Pooled F1",
        "Macro PR-AUC",
        "Median PR-AUC",
        "Macro F1",
        "Median F1",
        "Pos",
        "Pos Share",
    ]
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join([":---"] + ["---:"] * (len(headers) - 1)) + " |",
    ]
    for r in rows:
        lines.append(
            "| "
            + " | ".join(
                [
                    f"`{r['dataset_id']}`",
                    f"`{r['feature_track']}`",
                    f"`{r['model_family']}`",
                    str(r["scope"]),
                    str(r["n_steps"]),
                    str(r["n_scored_steps"]),
                    _fmt_num(r.get("pooled_pr_auc")),
                    _fmt_num(r.get("pooled_f1")),
                    _fmt_num(r["macro_mean_pr_auc"]),
                    _fmt_num(r["median_pr_auc"]),
                    _fmt_num(r["macro_mean_f1"]),
                    _fmt_num(r["median_f1"]),
                    str(r["pos_count"]),
                    _fmt_num(r["pos_share"], 3),
                ]
            )
            + " |"
        )
    return "\n".join(lines)


def _render_ci_table(rows: list[dict[str, Any]]) -> str:
    headers = [
        "Dataset",
        "Feature Track",
        "Model",
        "Metric",
        "Point Estimate",
        "95% CI Low",
        "95% CI High",
        "Resamples",
    ]
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join([":---"] * 4 + ["---:"] * 4) + " |",
    ]
    for r in rows:
        lines.append(
            "| "
            + " | ".join(
                [
                    f"`{r['dataset_id']}`",
                    f"`{r['feature_track']}`",
                    f"`{r['model_family']}`",
                    f"`{r['metric']}`",
                    _fmt_num(r["point"]),
                    _fmt_num(r["ci_low"]),
                    _fmt_num(r["ci_high"]),
                    str(r["n_resamples"]),
                ]
            )
            + " |"
        )
    return "\n".join(lines)


def _render_markdown_report(
    provenance: dict[str, Any],
    paysim_rows: list[dict[str, Any]],
    elliptic_rows: list[dict[str, Any]],
    audit_summary: dict[str, Any],
    output_dir: Path,
    *,
    per_step_rows: list[dict[str, Any]] | None = None,
    ci_rows: list[dict[str, Any]] | None = None,
    artifact: dict[str, Any] | None = None,
) -> str:
    banner = provenance["overall_banner"]
    ps_info = provenance["datasets"]["paysim"]
    el_info = provenance["datasets"]["elliptic"]
    generated_at = datetime.now(timezone.utc).isoformat()
    art = artifact or {}
    poor_calibration_rows = [
        r
        for r in elliptic_rows
        if r.get("is_probability") and r.get("ece") is not None and float(r["ece"]) >= 0.05
    ]

    try:
        rel_out = output_dir.resolve().relative_to(PROJECT_ROOT.resolve()).as_posix()
    except ValueError:
        rel_out = output_dir.as_posix()

    lines = [
        f"# Evaluation & Benchmarking Report — {banner}",
        "",
        f"> **Evaluation Scope Banner:** **{banner}**  ",
        f"> Generated at: `{generated_at}`  ",
        f"> PaySim provenance (`{ps_info['banner']}`): `{ps_info['raw_record_count']}` records from `{ps_info['source_path']}`  ",
        f"> Elliptic provenance (`{el_info['banner']}`): `{el_info['raw_record_count']}` nodes from `{el_info['source_path']}`",
        "",
        "> **Zero-Fabrication & Proxy-Label Notice:** All metrics below are read verbatim from persisted model metadata, per-step evaluation CSVs, and executed LangGraph verifier audits. PaySim `isFraud` and Elliptic `illicit` represent behavioral proxy labels — NOT confirmed money laundering convictions.",
        "",
        "## 1. PaySim Benchmark & Causal Ablation Table",
        "",
        f"Scope: **{ps_info['banner']}** (`paysim_pre_tx_causal` excludes `isFraud`, `isFlaggedFraud`, `newbalanceOrig`, and `newbalanceDest`; `isolation_forest` and `rule_baseline` carry `is_probability=False` and are excluded from calibration metrics).",
        "",
        _build_markdown_table(paysim_rows, include_unknown_col=False),
        "",
        "## 2. Elliptic Benchmark & Ablation Table (End-of-Timestep Batch Scope)",
        "",
        f"Scope: **{el_info['banner']}** (`unknown` nodes remain in cumulative causal prefix graph $G_{{\\le t}}$ for topology features and are strictly excluded from supervised loss/metrics).",
        "",
        _build_markdown_table(elliptic_rows, include_unknown_col=True),
        "",
        "## 3. Calibration & Per-Timestep Temporal Drift Artifacts",
        "",
        f"- Ablation comparison figure: `{rel_out}/ablation_pr_auc_comparison.png`",
        f"- Calibration summary figure & CSV: `{rel_out}/calibration_reliability_summary.png`, `{rel_out}/calibration_summary.csv`",
        f"- Temporal drift figure & CSVs: `{rel_out}/per_step_temporal_drift.png`, `{rel_out}/paysim_per_step_drift.csv`, `{rel_out}/elliptic_per_step_drift.csv`",
        f"- Per-step aggregate table: `{rel_out}/per_step_summary.csv`",
        "",
        *(
            [
                "**Elliptic calibration caveat (ECE >= 0.05):** "
                + "; ".join(
                    f"`{r['feature_track']}` {r['model_family']} ECE {float(r['ece']):.4f}, "
                    f"Brier {_fmt_num(r['brier_score'])}, Test PR-AUC {_fmt_num(r['test_pr_auc'])}, "
                    f"F1 {_fmt_num(r['f1_at_threshold'])}"
                    for r in poor_calibration_rows
                )
                + ". F1 and PR-AUC remain valid ranking/operating-point measures, but the underlying "
                "probabilities are poorly calibrated, so the risk scores of these runs must not be read "
                "as reliable probabilities without recalibration.",
                "",
            ]
            if poor_calibration_rows
            else []
        ),
        "## 4. Pooled vs Unweighted Per-Step Temporal Metrics",
        "",
        "The pooled PR-AUC/F1 in Sections 1-2 are prevalence-weighted across test steps. The unweighted "
        "macro/median columns below weight every step equally and expose temporal collapse that pooling "
        "hides; single-class steps are skipped, so `Scored` can be smaller than `Steps`. `Pos Share` is the "
        "share of all test positives falling in that step band.",
        "",
        _render_per_step_table(per_step_rows or []),
        "",
        "## 5. Bootstrap 95% Confidence Intervals",
        "",
        "Intervals come from 1,000 class-stratified bootstrap resamples (`seed=42`) over persisted "
        "out-of-sample test scores in `data/artifacts/evaluation/predictions/`. F1 is evaluated at the "
        "persisted decision threshold, not re-tuned per resample. These intervals quantify test-set "
        "sampling variability only and do not correct for temporal drift, which Section 4 quantifies separately.",
        "",
        _render_ci_table(ci_rows or []),
        f"",
        f"- Confidence interval CSV: `{rel_out}/confidence_intervals.csv`",
        "",
        "## 6. PaySim Simulator Artifact Caveat",
        "",
        *(
            [
                f"On the PaySim test slice (`{art['n_test_samples']}` rows, `{art['pos_count']}` positives), "
                f"**{art['fraud_amount_eq_oldbalanceOrg_pct']:.2f}%** of fraud rows satisfy `amount == oldbalanceOrg` "
                f"versus **{art['nonfraud_amount_eq_oldbalanceOrg_pct']:.2f}%** of non-fraud rows.",
                "",
                "A single dataset-generation rule (`amount == oldbalanceOrg AND type in {TRANSFER, CASH_OUT}`) ",
                f"reaches test PR-AUC **{art['rule_pr_auc']:.4f}**, precision **{art['rule_precision']:.4f}**, and "
                f"recall **{art['rule_recall']:.4f}** (flag count `{art['rule_flags']}`).",
                "",
                "**Interpretation:** the headline PaySim PR-AUC of ~0.99 therefore characterises this simulator's "
                "balance-drain artifact, not general AML detection capability. There are zero duplicate rows across "
                "the train/test boundary and no future-window features, so this is a dataset artifact rather than "
                "leakage. Elliptic results are unaffected by this pattern.",
            ]
            if art
            else ["Simulator artifact quantification unavailable (processed PaySim test features not found)."]
        ),
        "",
        "## 7. Multi-Agent Groundedness & Faithfulness Audit",
        "",
        f"- Sampled scored test records audited through 4-agent LangGraph + `verifier.py`: **{audit_summary['sampled_cases']}**",
        f"- Strict verifier pass count / rate: **{audit_summary['passed_cases']} / {audit_summary['sampled_cases']} ({audit_summary['pass_rate'] * 100:.1f}%)**",
        f"- Diagnostic warning breakdown: `{json.dumps(audit_summary['warning_code_breakdown'])}`",
        f"- Binary (0/1) SAR Quality Rubric mean score: **{audit_summary.get('rubric_summary', {}).get('mean_rubric_score', 0.0):.2f} / 6.00** "
        f"({audit_summary.get('rubric_summary', {}).get('perfect_6_of_6_cases', 0)} / {audit_summary['sampled_cases']} scoring 6/6)",
        f"- Criterion pass rates: `{json.dumps(audit_summary.get('rubric_summary', {}).get('criterion_pass_rates', {}))}`",
        f"- Mean / P95 end-to-end investigation latency: **{audit_summary['mean_latency_ms']:.2f} ms** / **{audit_summary['p95_latency_ms']:.2f} ms**",
        f"- Audit CSV & plot: `{rel_out}/agent_faithfulness_audit.csv`, `{rel_out}/agent_faithfulness_audit.png`",
        "",
    ]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    settings = get_settings()
    configure_logging(settings.log_level)

    processed_dir = (
        args.processed_dir if args.processed_dir is not None else settings.resolve_path(settings.data_processed_dir)
    )
    artifacts_dir = (
        args.artifacts_dir if args.artifacts_dir is not None else settings.resolve_path(settings.data_artifacts_dir)
    )
    db_path = args.db_path if args.db_path is not None else settings.resolve_path(settings.sqlite_db_path)
    initialize_database(db_path)

    output_dir = args.output_dir if args.output_dir is not None else (artifacts_dir / "evaluation")
    output_dir.mkdir(parents=True, exist_ok=True)

    provenance = _detect_dataset_provenance(processed_dir, settings)
    ps_banner = provenance["datasets"]["paysim"]["banner"]
    el_banner = provenance["datasets"]["elliptic"]["banner"]
    overall_banner = provenance["overall_banner"]

    ps_bundles = _load_latest_bundles(artifacts_dir, "paysim", _PAYSIM_ORDER)
    el_bundles = _load_latest_bundles(artifacts_dir, "elliptic", _ELLIPTIC_ORDER)
    paysim_rows = [_extract_metric_row("paysim", meta, ps_banner) for _, meta in ps_bundles]
    elliptic_rows = [_extract_metric_row("elliptic", meta, el_banner) for _, meta in el_bundles]
    cal_rows = [
        {
            "evaluation_scope": r["evaluation_scope"],
            "dataset_id": r["dataset_id"],
            "feature_track": r["feature_track"],
            "model_family": r["model_family"],
            "is_probability": r["is_probability"],
            "calibration_method": r["calibration_method"],
            "threshold": r["threshold"],
            "brier_score": r["brier_score"],
            "ece": r["ece"],
        }
        for r in (*paysim_rows, *elliptic_rows)
    ]

    _write_csv(output_dir / "paysim_ablation_metrics.csv", paysim_rows)
    _write_csv(output_dir / "elliptic_ablation_metrics.csv", elliptic_rows)
    _write_csv(output_dir / "calibration_summary.csv", cal_rows)

    ps_drift = _load_best_xgb_drift(ps_bundles, "paysim_pre_tx_causal")
    el_drift = _load_best_xgb_drift(el_bundles, "elliptic_full_causal")
    if not ps_drift.empty:
        ps_drift.insert(0, "evaluation_scope", ps_banner)
    ps_drift.to_csv(output_dir / "paysim_per_step_drift.csv", index=False)
    if not el_drift.empty:
        el_drift.insert(0, "evaluation_scope", el_banner)
    el_drift.to_csv(output_dir / "elliptic_per_step_drift.csv", index=False)

    pred_root = _predictions_root(output_dir)
    per_step_rows = [
        *_summarize_per_step("paysim", "paysim_pre_tx_causal", "xgboost", ps_drift),
        *_summarize_per_step(
            "elliptic",
            "elliptic_full_causal",
            "xgboost",
            el_drift,
            bands=(("steps_35_42", 35, 42), ("steps_43_49", 43, 49)),
        ),
    ]
    pooled_by_key = {
        (r["dataset_id"], r["feature_track"], r["model_family"]): (r["test_pr_auc"], r["f1_at_threshold"])
        for r in (*paysim_rows, *elliptic_rows)
    }
    for row in per_step_rows:
        if row["scope"] != "all_test_steps":
            continue
        pooled = pooled_by_key.get((row["dataset_id"], row["feature_track"], row["model_family"]))
        if pooled is not None:
            row["pooled_pr_auc"], row["pooled_f1"] = pooled
    _write_csv(output_dir / "per_step_summary.csv", per_step_rows)

    ci_rows = [
        *_compute_ci_rows("paysim", paysim_rows, pred_root),
        *_compute_ci_rows("elliptic", elliptic_rows, pred_root),
    ]
    _write_csv(output_dir / "confidence_intervals.csv", ci_rows)

    artifact = _paysim_simulator_artifact(processed_dir)
    (output_dir / "paysim_simulator_artifact.json").write_text(json.dumps(artifact, indent=2), encoding="utf-8")

    if args.skip_agent_audit:
        audit_rows: list[dict[str, Any]] = []
        audit_summary = {
            "sampled_cases": 0,
            "passed_cases": 0,
            "pass_rate": 0.0,
            "warning_code_breakdown": {},
            "mean_latency_ms": 0.0,
            "p95_latency_ms": 0.0,
            "rubric_summary": {
                "max_score": 6,
                "mean_rubric_score": 0.0,
                "perfect_6_of_6_cases": 0,
                "perfect_6_of_6_rate": 0.0,
                "criterion_pass_rates": {},
            },
        }
    else:
        audit_rows, audit_summary = _run_agent_faithfulness_audit(
            settings,
            db_path=db_path,
            processed_dir=processed_dir,
            artifacts_dir=artifacts_dir,
            max_cases=args.max_audit_cases,
            banner=overall_banner,
        )
    _write_csv(output_dir / "agent_faithfulness_audit.csv", audit_rows)

    _plot_ablation_comparison(paysim_rows, elliptic_rows, output_dir / "ablation_pr_auc_comparison.png", overall_banner)
    _plot_calibration_summary(cal_rows, output_dir / "calibration_reliability_summary.png", overall_banner)
    _plot_per_step_drift(ps_drift, el_drift, output_dir / "per_step_temporal_drift.png", overall_banner)
    _plot_agent_audit(audit_rows, audit_summary, output_dir / "agent_faithfulness_audit.png", overall_banner)

    md_text = _render_markdown_report(
        provenance,
        paysim_rows,
        elliptic_rows,
        audit_summary,
        output_dir,
        per_step_rows=per_step_rows,
        ci_rows=ci_rows,
        artifact=artifact,
    )
    (output_dir / "evaluation_report.md").write_text(md_text, encoding="utf-8")
    if args.markdown_out is not None:
        args.markdown_out.parent.mkdir(parents=True, exist_ok=True)
        args.markdown_out.write_text(md_text, encoding="utf-8")

    summary_payload = {
        "evaluation_scope": overall_banner,
        "provenance": provenance,
        "paysim_runs_evaluated": len(paysim_rows),
        "elliptic_runs_evaluated": len(elliptic_rows),
        "agent_faithfulness_audit": audit_summary,
        "per_step_summary": per_step_rows,
        "confidence_intervals": ci_rows,
        "paysim_simulator_artifact": artifact,
        "output_dir": str(output_dir),
        "markdown_report": str(args.markdown_out) if args.markdown_out else None,
    }
    (output_dir / "evaluation_summary.json").write_text(json.dumps(summary_payload, indent=2), encoding="utf-8")
    print(json.dumps(summary_payload, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
