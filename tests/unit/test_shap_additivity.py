"""Phase 04 unit tests for exact XGBoost TreeSHAP additivity, honest Elliptic labels, and isolation."""

from __future__ import annotations

import ast
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb

from domain.enums import DatasetId, FeatureGroup
from features.paysim_features import get_paysim_feature_columns
from xai.feature_translator import compute_graph_contribution_ratio
from xai.shap_engine import compute_global_shap_summary, explain_xgboost_batch


def test_xgb_tree_explainer_additivity_and_graph_ratio_paysim() -> None:
    rng = np.random.default_rng(42)
    cols = list(get_paysim_feature_columns("paysim_pre_tx_causal"))
    X = pd.DataFrame(rng.normal(0.0, 1.0, size=(80, len(cols))), columns=cols)
    # Create clear signal combining tabular amount and causal graph out-degree
    y = ((X["amount"] + 1.5 * X["orig_out_tx_count_24h"]) > 0.4).astype(np.int64).to_numpy()

    model = xgb.XGBClassifier(
        n_estimators=25,
        max_depth=3,
        learning_rate=0.1,
        random_state=42,
        eval_metric="aucpr",
        tree_method="hist",
    )
    model.fit(X, y)

    shap_res = explain_xgboost_batch(model, X.iloc[:20], DatasetId.PAYSIM, top_k=10, tol=1e-4)
    assert shap_res.max_additivity_error < 1e-4

    for idx in range(20):
        ratio = shap_res.per_record_graph_ratios[idx]
        assert 0.0 <= ratio <= 1.0
        attrs = shap_res.per_record_attributions[idx]
        assert len(attrs) == 10
        assert all(a.feature_group in {FeatureGroup.TABULAR_DOMAIN, FeatureGroup.GRAPH_TOPOLOGY} for a in attrs)

    global_summary = compute_global_shap_summary(model, X.iloc[:20], DatasetId.PAYSIM, top_k=15)
    assert global_summary["max_additivity_error"] < 1e-4
    assert abs(sum(global_summary["feature_group_shares"].values()) - 1.0) < 1e-3


def test_xgb_tree_explainer_additivity_and_honest_elliptic_labels() -> None:
    rng = np.random.default_rng(17)
    cols = ["feat_1", "feat_2", "feat_94", "feat_95", "feat_166", "tx_pagerank_le_t", "tx_in_degree_le_t"]
    X = pd.DataFrame(rng.normal(0.0, 1.0, size=(80, len(cols))), columns=cols)
    X["feat_1"] = rng.integers(1, 35, size=80).astype(float)
    y = ((X["feat_2"] - X["feat_95"] + X["tx_pagerank_le_t"]) > 0.2).astype(np.int64).to_numpy()

    model = xgb.XGBClassifier(
        n_estimators=20,
        max_depth=3,
        learning_rate=0.1,
        random_state=17,
        eval_metric="aucpr",
        tree_method="hist",
    )
    model.fit(X, y)

    shap_res = explain_xgboost_batch(model, X.iloc[:15], DatasetId.ELLIPTIC, top_k=7, tol=1e-4)
    assert shap_res.max_additivity_error < 1e-4

    labels_by_name = {
        a.feature_name: (a.display_label, a.feature_group)
        for a in shap_res.per_record_attributions[0]
    }
    assert labels_by_name["feat_1"] == ("Transaction Time Step (feat_1)", FeatureGroup.TABULAR_DOMAIN)
    assert labels_by_name["feat_2"] == ("Anonymized Local Tx Feature #2 (feat_2)", FeatureGroup.ANONYMIZED_LOCAL)
    assert labels_by_name["feat_94"] == ("Anonymized Local Tx Feature #94 (feat_94)", FeatureGroup.ANONYMIZED_LOCAL)
    assert labels_by_name["feat_95"] == ("Anonymized 1-Hop Aggregated Feature #95 (feat_95)", FeatureGroup.ANONYMIZED_NEIGHBOR_AGG)
    assert labels_by_name["feat_166"] == ("Anonymized 1-Hop Aggregated Feature #166 (feat_166)", FeatureGroup.ANONYMIZED_NEIGHBOR_AGG)
    assert labels_by_name["tx_pagerank_le_t"][1] == FeatureGroup.GRAPH_TOPOLOGY

    # Zero SHAP edge case returns 0.0 safely
    assert compute_graph_contribution_ratio(DatasetId.ELLIPTIC, cols, [0.0] * len(cols)) == 0.0


def test_static_ast_guard_forbids_evaluation_labels_in_xai_scoring_and_score_repo() -> None:
    backend_src = Path(__file__).resolve().parents[2] / "backend" / "src"
    files_to_check = [
        *list((backend_src / "xai").rglob("*.py")),
        backend_src / "ml" / "scoring.py",
        backend_src / "ml" / "calibration.py",
        backend_src / "ml" / "evaluation.py",
        backend_src / "ml" / "baselines.py",
    ]
    assert len(files_to_check) >= 4

    for py_file in files_to_check:
        source = py_file.read_text(encoding="utf-8")
        assert "EvaluationLabelRepository" not in source, f"Forbidden import in {py_file}"
        assert "evaluation_labels" not in source, f"Forbidden table reference in {py_file}"
        tree = ast.parse(source, filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module:
                assert "repositories" not in node.module, f"Forbidden repositories import in {py_file}"

    # Verify ScoreRepository itself never references evaluation_labels or EvaluationLabelRepository
    repo_source = (backend_src / "storage" / "repositories.py").read_text(encoding="utf-8")
    score_repo_section = repo_source.split("class ScoreRepository:", 1)[1]
    assert "EvaluationLabelRepository" not in score_repo_section
    assert "evaluation_labels" not in score_repo_section
