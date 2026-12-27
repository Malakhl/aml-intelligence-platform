# Academic Methodology & Research Limitations

## 1. Dual-Ontology Graph Isolation

Rather than collapsing heterogeneous financial datasets into a single undifferentiated schema, the platform enforces two strictly disjoint graph ontologies via Pydantic discriminated unions (`GraphSubgraphPayload` in `backend/src/domain/contracts.py`), isolated Neo4j node/relationship labels (`:PaySimAccount` / `:PAYSIM_TRANSFER` vs `:EllipticTx` / `:ELLIPTIC_FLOW`), isolated ML pipelines, and distinct Cytoscape.js visual encodings:

1. **PaySim (`account_transfer_network`)**:
   - **Prediction Unit**: Individual directed money transfer edge (`record_id`).
   - **Nodes**: Financial accounts prefixed `C` (Customer) or `M` (Merchant).
   - **Record Identity**: `ps_{file_sha256}_{source_row_index:07d}_{row_sha256_16}` computed prior to any sorting/filtering (`0` = first data row immediately after header), guaranteeing collision-free provenance across ~6.36M transactions.

2. **Elliptic (`transaction_dependency_graph`)**:
   - **Prediction Unit**: Bitcoin transaction node (`txId`) within discrete ~2-week time steps `t ∈ {1..49}`.
   - **Edges**: Directed UTXO payment-flow edges (`txId1->txId2`), checked with fail-fast duplicate edge rejection.
   - **Unknown Node Preservation**: Unlabeled `unknown` transactions (~77% of dataset) remain active in structural topology and Neo4j/NetworkX computations while strictly excluded from supervised training/validation/test loss and metrics. They are **never** relabeled as `"licit"`.

---

## 2. Temporal & Target Anti-Leakage Design

| Leakage Vector | Concrete Prevention Mechanism |
| :--- | :--- |
| **Chronological Data Splitting** | PaySim: `train <= 450`, `val 451..590`, `test >= 591`. Elliptic: `train <= 29`, `val 30..34`, `test 35..49`. Random splitting is prohibited. |
| **PaySim Pre-Tx Causality** | Vectorized CSR index (`paysim_features.py`) computes rolling `[t - W, t - 1]` behavioral/graph counts strictly for `step_prior < t` across `W ∈ {6, 24, 72}`. Same-step (`step == t`) and future (`step > t`) transfers never enter pre-transaction history. |
| **Simulator-Artifact Ablation** | `paysim_pre_tx_causal` strictly excludes `newbalanceOrig`, `newbalanceDest`, `isFraud`, and `isFlaggedFraud` to avoid synthetic post-tx balance-error shortcuts; `paysim_full_record` benchmarks that artifact explicitly. |
| **PaySim Rule Flag Isolation** | `isFlaggedFraud` is isolated to `labels_metadata.parquet` / `evaluation_labels` and evaluated only as a standalone Rule Baseline (`baselines.py`), never inside ML `X`. |
| **Elliptic Batch Causal Prefix** | `elliptic_features.py` restricts topology extraction for snapshot `t` to cumulative causal prefix graph $G_{\le t}$ (all nodes/edges with timestamp $\le t$, including valid cross-step edges $u \to v$ where $t_u < t_v \le t$), explicitly scoped as **end-of-timestep batch detection**. |
| **Ground-Truth Boundary** | Operational `scored_records` SQLite tables, Pydantic contracts, LangGraph state, SAR exports, and operational routers contain zero ground-truth label fields (`EvaluationLabelRepository` is statically AST-guarded to `routers/evaluation.py` only). |

---

## 3. Modeling, Validation-Only Calibration & Explainability

1. **Ablation Matrix**:
   - **PaySim**: Rule Baseline (`isFlaggedFraud`), balanced Logistic Regression, Random Forest, Isolation Forest (`is_probability=False`, calibrated probability metrics marked `N/A`), and cost-sensitive XGBoost across `paysim_tabular_only`, `paysim_pre_tx_causal`, and `paysim_full_record`.
   - **Elliptic**: Logistic Regression, Random Forest, and XGBoost across `elliptic_local_only` (`feat_1..94`), `elliptic_tabular_paper` (`feat_1..166`), and `elliptic_full_causal` (`feat_1..166` + explicit causal NetworkX centrality/ego features).
2. **Calibration & Thresholds**: Isotonic Regression vs Platt Scaling (`calibration.py`) and F1-optimal thresholds fit **strictly on validation split** (`validate_val_only_fit` raises `DataLeakageError` if passed test rows). Evaluated via PR-AUC, ROC-AUC, Recall@Fixed-FPR (`0.5%`, `1%`, `2%`), Precision@Top-K (`50`, `100`, `250`), Brier Score, Expected Calibration Error (ECE), and per-step drift CSVs (highlighting Elliptic step ~43 regime shift).
3. **Honest TreeSHAP**: Exact additivity verified on tree models (`abs(base_value + sum(shap) - raw_margin) < 1e-4`), partitioned by `FeatureGroup`. Elliptic features `feat_2..feat_166` are strictly labeled as `Anonymized Local Tx Feature #k` and `Anonymized 1-Hop Aggregated Feature #k` without invented domain meanings.

---

## 4. Known Limitations & Future Work

1. **Proxy-Label Semantics**: Neither PaySim (`isFraud`) nor Elliptic (`illicit`) represents ground-truth legal AML adjudications; findings prioritize triage only.
2. **Elliptic Intra-Step Batch Assumption**: Because Elliptic's public features `feat_95..166` aggregate 1-hop neighbors within the same discrete `time_step`, real-time streaming scoring in production would require strictly prior-step aggregation (`< t`) or streaming message passing.
3. **Bounded Graph Complexity Guards**: Subgraph extraction (`max_nodes <= 200`, `hops <= 3`) and deterministic pattern detection (`max_nodes_evaluated = 150`, `max_cycle_length = 4`, `max_chain_hops = 5`) prevent exponential combinatorial walks on dense super-hubs, at the cost of truncating extreme-degree neighborhoods (explicitly flagged via `truncated` / `truncated_by_complexity_guard`).
4. **PaySim Results Reflect the Simulator**: The rule `amount == oldbalanceOrg` alone reaches a PR-AUC of 0.9708, close to the 0.9929 of XGBoost. The PaySim score shows that the pipeline works; it does not predict performance on real transfers.
5. **Elliptic Model Fails After the Regime Shift**: Macro PR-AUC falls from 0.8959 (time steps 35–42) to 0.0457 (43–49). The model must not be relied on for those steps, and calibration on older data does not fix it.
6. **Graph Features Do Not Improve Accuracy**: Tabular-only models score the same or slightly better (PaySim 0.9948 vs 0.9929; Elliptic 0.7621 vs 0.7569). The graph is useful for explanation and investigation, not for a measured gain in detection.
7. **Risk Score Is Not a Probability of Laundering**: It is a model output used to order cases for review.
8. **Limited LLM Evidence**: Live Gemini testing covers three runs on two records: one four-agent run and one ReAct SAR run on a PaySim record, and one ReAct pattern run on an Elliptic record. The four-agent workflow and the SAR agent on Elliptic, and the correction loop, were tested offline only. See [the live validation report](live_llm_validation_report.md).
9. **Future Work**: Temporal Graph Networks (TGN/TGAT) preserving continuous inter-step edge timing, active-learning feedback loops from human analyst dispositions in `investigations`, and automated counterfactual recourse generation.
