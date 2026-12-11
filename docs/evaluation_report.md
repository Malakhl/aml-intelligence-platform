# Evaluation & Benchmarking Report — [REAL DATASET EVALUATION]

> **Evaluation Scope Banner:** **[REAL DATASET EVALUATION]**  
> Generated at: `2026-12-08T17:54:39.008733+00:00`  
> PaySim provenance (`[REAL DATASET EVALUATION]`): `6362620` records from `C:\Users\user\Desktop\aml-detection-platform\data\raw\paysim\PS_20174392719_1491204439457_log.csv`  
> Elliptic provenance (`[REAL DATASET EVALUATION]`): `203769` nodes from `C:\Users\user\Desktop\aml-detection-platform\data\raw\elliptic`

> **Zero-Fabrication & Proxy-Label Notice:** All metrics below are read verbatim from persisted model metadata, per-step evaluation CSVs, and executed LangGraph verifier audits. PaySim `isFraud` and Elliptic `illicit` represent behavioral proxy labels — NOT confirmed money laundering convictions.

## 1. PaySim Benchmark & Causal Ablation Table

Scope: **[REAL DATASET EVALUATION]** (`paysim_pre_tx_causal` excludes `isFraud`, `isFlaggedFraud`, `newbalanceOrig`, and `newbalanceDest`; `isolation_forest` and `rule_baseline` carry `is_probability=False` and are excluded from calibration metrics).

| Feature Track | Model Family | Prob? | Val PR-AUC | Test PR-AUC | Test ROC-AUC | Recall@1%FPR | Prec@K100 | F1 | Brier | ECE |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `rule_isFlaggedFraud_only` | `rule_baseline` | No (Score) | 0.0083 | 0.0171 | 0.5024 | 0.0047 | 0.2000 | 0.0094 | N/A | N/A |
| `paysim_pre_tx_causal` | `logistic_regression` | Yes | 0.7842 | 0.8206 | 0.9947 | 0.8462 | 1.0000 | 0.7495 | 0.0045 | 0.0019 |
| `paysim_pre_tx_causal` | `random_forest` | Yes | 1.0000 | 0.9988 | 0.9997 | 0.9994 | 0.9900 | 0.9976 | 0.0000 | 0.0000 |
| `paysim_pre_tx_causal` | `isolation_forest` | No (Score) | 0.1237 | 0.2407 | 0.9181 | 0.3426 | 0.4800 | 0.2448 | N/A | N/A |
| `paysim_tabular_only` | `xgboost` | Yes | 0.9967 | 0.9948 | 0.9997 | 0.9994 | 0.9900 | 0.9774 | 0.0004 | 0.0001 |
| `paysim_pre_tx_causal` | `xgboost` | Yes | 0.9947 | 0.9929 | 0.9996 | 0.9994 | 1.0000 | 0.9777 | 0.0005 | 0.0001 |
| `paysim_full_record` | `xgboost` | Yes | 1.0000 | 0.9994 | 0.9997 | 0.9994 | 1.0000 | 0.9994 | 0.0000 | 0.0000 |

## 2. Elliptic Benchmark & Ablation Table (End-of-Timestep Batch Scope)

Scope: **[REAL DATASET EVALUATION]** (`unknown` nodes remain in cumulative causal prefix graph $G_{\le t}$ for topology features and are strictly excluded from supervised loss/metrics).

| Feature Track | Model Family | Prob? | Val PR-AUC | Test PR-AUC | Test ROC-AUC | Recall@1%FPR | Prec@K100 | F1 | Brier | ECE | Unknowns Excl (tr/va/te) |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `elliptic_local_only` | `logistic_regression` | Yes | 0.5232 | 0.1602 | 0.8077 | 0.0000 | 0.5100 | 0.2673 | 0.1379 | 0.2008 | 94423/11948/50834 |
| `elliptic_full_causal` | `logistic_regression` | Yes | 0.6046 | 0.2095 | 0.8382 | 0.0000 | 0.6700 | 0.2853 | 0.1037 | 0.1301 | 94423/11948/50834 |
| `elliptic_full_causal` | `random_forest` | Yes | 0.9852 | 0.7337 | 0.9177 | 0.6214 | 1.0000 | 0.6985 | 0.0307 | 0.0218 | 94423/11948/50834 |
| `elliptic_local_only` | `xgboost` | Yes | 0.9907 | 0.7592 | 0.8884 | 0.6981 | 1.0000 | 0.7154 | 0.0270 | 0.0260 | 94423/11948/50834 |
| `elliptic_tabular_paper` | `xgboost` | Yes | 0.9757 | 0.7621 | 0.8786 | 0.7073 | 1.0000 | 0.6653 | 0.0353 | 0.0379 | 94423/11948/50834 |
| `elliptic_full_causal` | `xgboost` | Yes | 0.9709 | 0.7569 | 0.8790 | 0.6898 | 1.0000 | 0.7103 | 0.0325 | 0.0355 | 94423/11948/50834 |

## 3. Calibration & Per-Timestep Temporal Drift Artifacts

- Ablation comparison figure: `data/artifacts/evaluation/ablation_pr_auc_comparison.png`
- Calibration summary figure & CSV: `data/artifacts/evaluation/calibration_reliability_summary.png`, `data/artifacts/evaluation/calibration_summary.csv`
- Temporal drift figure & CSVs: `data/artifacts/evaluation/per_step_temporal_drift.png`, `data/artifacts/evaluation/paysim_per_step_drift.csv`, `data/artifacts/evaluation/elliptic_per_step_drift.csv`
- Per-step aggregate table: `data/artifacts/evaluation/per_step_summary.csv`

**Elliptic calibration caveat (ECE >= 0.05):** `elliptic_local_only` logistic_regression ECE 0.2008, Brier 0.1379, Test PR-AUC 0.1602, F1 0.2673; `elliptic_full_causal` logistic_regression ECE 0.1301, Brier 0.1037, Test PR-AUC 0.2095, F1 0.2853. F1 and PR-AUC remain valid ranking/operating-point measures, but the underlying probabilities are poorly calibrated, so the risk scores of these runs must not be read as reliable probabilities without recalibration.

## 4. Pooled vs Unweighted Per-Step Temporal Metrics

The pooled PR-AUC/F1 in Sections 1-2 are prevalence-weighted across test steps. The unweighted macro/median columns below weight every step equally and expose temporal collapse that pooling hides; single-class steps are skipped, so `Scored` can be smaller than `Steps`. `Pos Share` is the share of all test positives falling in that step band.

| Dataset | Feature Track | Model | Scope | Steps | Scored | Pooled PR-AUC | Pooled F1 | Macro PR-AUC | Median PR-AUC | Macro F1 | Median F1 | Pos | Pos Share |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `paysim` | `paysim_pre_tx_causal` | `xgboost` | all_test_steps | 153 | 57 | 0.9929 | 0.9777 | 0.9827 | 1.0000 | 0.9773 | 1.0000 | 1690 | 1.000 |
| `elliptic` | `elliptic_full_causal` | `xgboost` | all_test_steps | 15 | 15 | 0.7569 | 0.7103 | 0.4992 | 0.7360 | 0.4471 | 0.6095 | 1083 | 1.000 |
| `elliptic` | `elliptic_full_causal` | `xgboost` | steps_35_42 | 8 | 8 | N/A | N/A | 0.8959 | 0.9181 | 0.8131 | 0.8164 | 914 | 0.844 |
| `elliptic` | `elliptic_full_causal` | `xgboost` | steps_43_49 | 7 | 7 | N/A | N/A | 0.0457 | 0.0253 | 0.0289 | 0.0267 | 169 | 0.156 |

## 5. Bootstrap 95% Confidence Intervals

Intervals come from 1,000 class-stratified bootstrap resamples (`seed=42`) over persisted out-of-sample test scores in `data/artifacts/evaluation/predictions/`. F1 is evaluated at the persisted decision threshold, not re-tuned per resample. These intervals quantify test-set sampling variability only and do not correct for temporal drift, which Section 4 quantifies separately.

| Dataset | Feature Track | Model | Metric | Point Estimate | 95% CI Low | 95% CI High | Resamples |
| :--- | :--- | :--- | :--- | ---: | ---: | ---: | ---: |
| `paysim` | `rule_isFlaggedFraud_only` | `rule_baseline` | `pr_auc` | 0.0171 | 0.0142 | 0.0206 | 1000 |
| `paysim` | `rule_isFlaggedFraud_only` | `rule_baseline` | `f1` | 0.0094 | 0.0035 | 0.0164 | 1000 |
| `paysim` | `paysim_pre_tx_causal` | `logistic_regression` | `pr_auc` | 0.8206 | 0.8049 | 0.8347 | 1000 |
| `paysim` | `paysim_pre_tx_causal` | `logistic_regression` | `f1` | 0.7495 | 0.7310 | 0.7661 | 1000 |
| `paysim` | `paysim_pre_tx_causal` | `logistic_regression` | `ece` | 0.0019 | 0.0017 | 0.0022 | 1000 |
| `paysim` | `paysim_pre_tx_causal` | `random_forest` | `pr_auc` | 0.9988 | 0.9970 | 1.0000 | 1000 |
| `paysim` | `paysim_pre_tx_causal` | `random_forest` | `f1` | 0.9976 | 0.9958 | 0.9991 | 1000 |
| `paysim` | `paysim_pre_tx_causal` | `random_forest` | `ece` | 0.0000 | 0.0000 | 0.0001 | 1000 |
| `paysim` | `paysim_pre_tx_causal` | `isolation_forest` | `pr_auc` | 0.2407 | 0.2225 | 0.2611 | 1000 |
| `paysim` | `paysim_pre_tx_causal` | `isolation_forest` | `f1` | 0.2448 | 0.2354 | 0.2528 | 1000 |
| `paysim` | `paysim_tabular_only` | `xgboost` | `pr_auc` | 0.9948 | 0.9924 | 0.9969 | 1000 |
| `paysim` | `paysim_tabular_only` | `xgboost` | `f1` | 0.9774 | 0.9726 | 0.9823 | 1000 |
| `paysim` | `paysim_tabular_only` | `xgboost` | `ece` | 0.0001 | 0.0000 | 0.0002 | 1000 |
| `paysim` | `paysim_pre_tx_causal` | `xgboost` | `pr_auc` | 0.9929 | 0.9901 | 0.9953 | 1000 |
| `paysim` | `paysim_pre_tx_causal` | `xgboost` | `f1` | 0.9777 | 0.9729 | 0.9826 | 1000 |
| `paysim` | `paysim_pre_tx_causal` | `xgboost` | `ece` | 0.0001 | 0.0000 | 0.0002 | 1000 |
| `paysim` | `paysim_full_record` | `xgboost` | `pr_auc` | 0.9994 | 0.9982 | 1.0000 | 1000 |
| `paysim` | `paysim_full_record` | `xgboost` | `f1` | 0.9994 | 0.9985 | 1.0000 | 1000 |
| `paysim` | `paysim_full_record` | `xgboost` | `ece` | 0.0000 | 0.0000 | 0.0000 | 1000 |
| `elliptic` | `elliptic_local_only` | `logistic_regression` | `pr_auc` | 0.1602 | 0.1550 | 0.1655 | 1000 |
| `elliptic` | `elliptic_local_only` | `logistic_regression` | `f1` | 0.2673 | 0.2605 | 0.2746 | 1000 |
| `elliptic` | `elliptic_local_only` | `logistic_regression` | `ece` | 0.2008 | 0.1966 | 0.2047 | 1000 |
| `elliptic` | `elliptic_full_causal` | `logistic_regression` | `pr_auc` | 0.2095 | 0.1985 | 0.2203 | 1000 |
| `elliptic` | `elliptic_full_causal` | `logistic_regression` | `f1` | 0.2853 | 0.2746 | 0.2950 | 1000 |
| `elliptic` | `elliptic_full_causal` | `logistic_regression` | `ece` | 0.1301 | 0.1259 | 0.1344 | 1000 |
| `elliptic` | `elliptic_full_causal` | `random_forest` | `pr_auc` | 0.7337 | 0.7103 | 0.7565 | 1000 |
| `elliptic` | `elliptic_full_causal` | `random_forest` | `f1` | 0.6985 | 0.6759 | 0.7213 | 1000 |
| `elliptic` | `elliptic_full_causal` | `random_forest` | `ece` | 0.0218 | 0.0195 | 0.0243 | 1000 |
| `elliptic` | `elliptic_local_only` | `xgboost` | `pr_auc` | 0.7592 | 0.7349 | 0.7812 | 1000 |
| `elliptic` | `elliptic_local_only` | `xgboost` | `f1` | 0.7154 | 0.6946 | 0.7349 | 1000 |
| `elliptic` | `elliptic_local_only` | `xgboost` | `ece` | 0.0260 | 0.0238 | 0.0283 | 1000 |
| `elliptic` | `elliptic_tabular_paper` | `xgboost` | `pr_auc` | 0.7621 | 0.7382 | 0.7859 | 1000 |
| `elliptic` | `elliptic_tabular_paper` | `xgboost` | `f1` | 0.6653 | 0.6453 | 0.6846 | 1000 |
| `elliptic` | `elliptic_tabular_paper` | `xgboost` | `ece` | 0.0379 | 0.0352 | 0.0407 | 1000 |
| `elliptic` | `elliptic_full_causal` | `xgboost` | `pr_auc` | 0.7569 | 0.7330 | 0.7813 | 1000 |
| `elliptic` | `elliptic_full_causal` | `xgboost` | `f1` | 0.7103 | 0.6909 | 0.7299 | 1000 |
| `elliptic` | `elliptic_full_causal` | `xgboost` | `ece` | 0.0355 | 0.0330 | 0.0381 | 1000 |

- Confidence interval CSV: `data/artifacts/evaluation/confidence_intervals.csv`

## 6. PaySim Simulator Artifact Caveat

On the PaySim test slice (`135550` rows, `1690` positives), **97.04%** of fraud rows satisfy `amount == oldbalanceOrg` versus **0.00%** of non-fraud rows.

A single dataset-generation rule (`amount == oldbalanceOrg AND type in {TRANSFER, CASH_OUT}`) 
reaches test PR-AUC **0.9708**, precision **1.0000**, and recall **0.9704** (flag count `1640`).

**Interpretation:** the headline PaySim PR-AUC of ~0.99 therefore characterises this simulator's balance-drain artifact, not general AML detection capability. There are zero duplicate rows across the train/test boundary and no future-window features, so this is a dataset artifact rather than leakage. Elliptic results are unaffected by this pattern.

## 7. Multi-Agent Groundedness & Faithfulness Audit

- Sampled scored test records audited through 4-agent LangGraph + `verifier.py`: **50**
- Strict verifier pass count / rate: **50 / 50 (100.0%)**
- Diagnostic warning breakdown: `{}`
- Binary (0/1) SAR Quality Rubric mean score: **6.00 / 6.00** (50 / 50 scoring 6/6)
- Criterion pass rates: `{"rubric_cites_focal_and_score": 1.0, "rubric_separates_raw_and_narrative": 1.0, "rubric_benign_alternatives": 1.0, "rubric_non_proof_disclaimer": 1.0, "rubric_zero_gt_leakage": 1.0, "rubric_verifier_passed": 1.0}`
- Mean / P95 end-to-end investigation latency: **40.73 ms** / **52.45 ms**
- Audit CSV & plot: `data/artifacts/evaluation/agent_faithfulness_audit.csv`, `data/artifacts/evaluation/agent_faithfulness_audit.png`
