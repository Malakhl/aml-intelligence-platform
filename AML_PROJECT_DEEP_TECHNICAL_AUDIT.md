# Master-Level Deep Technical & Academic Audit: AI-Based Anti-Money Laundering Detection Platform

**Audit Target:** `c:\Users\user\Desktop\aml-detection-platform`  
**Audit Date:** 2026-12-06  
**Scope & Evidence Standard:** Every claim below is based exclusively on direct source-code inspection, configuration inspection, live SQLite/Neo4j/Docker/HTTP runtime reads, saved real-dataset model/evaluation artifacts (`6,362,620` PaySim records; `203,769` Elliptic nodes), and non-destructive tests executed during this audit.

**Evidence Classification Legend:**
- **`VERIFIED`**: Confirmed directly in inspected source code, persisted artifacts, or reproducible execution during this audit.
- **`PARTIALLY VERIFIED`**: Core implementation exists and works under constrained or offline conditions, but full scope, live external dependency behavior, or unconstrained methodology is not completely established.
- **`NOT VERIFIED`**: Insufficient evidence or tooling/environment unavailable during this audit (e.g., live external Ollama/OpenAI execution, full-dataset end-to-end retraining, online vulnerability audit).
- **`FAILED`**: Concrete implementation gap, documentation-vs-code divergence, or methodological flaw observed directly.

**Execution Provenance Labels:**
- **`[Executed during this audit]`**: Commands, pytest runs, Vitest/TypeScript checks, live Neo4j counts, SQLite read-only inspection, and HTTP GET checks run directly in this session.
- **`[Verified by source inspection]`**: Direct code/config/artifact reading in this session.
- **`[Previously documented / pre-existing artifact]`**: Artifacts generated prior to audit execution (specifically `data/` artifacts and `docs/evaluation_report.md` timestamped `2026-12-06T13:02:32+00:00`, cross-checked against on-disk JSON/CSV/SQLite state).

---

## 1. Executive Summary

| Dimension | Status | Core Audit Verdict |
| :--- | :--- | :--- |
| **Dual-Ontology Architecture & Isolation** | `VERIFIED` | Strictly isolated PaySim (`account_transfer_network`) and Elliptic (`transaction_dependency_graph`) schemas, Pydantic discriminated unions, Neo4j labels, feature tracks, and Cytoscape styles. Zero cross-ontology bridges in live Neo4j (`0`). |
| **Temporal & Target Anti-Leakage** | `VERIFIED` (with methodological caveats) | Chronological splits, binary-search CSR `step_prior < t`, `paysim_pre_tx_causal` stripping `newbalance*` and labels, and AST-guarded `EvaluationLabelRepository` work rigorously. Caveat: PaySim high tabular predictability (`0.9948` PR-AUC) still stems from simulator balance mechanics, and real Elliptic has `0` cross-step edges (`intra-step` batch coupling). |
| **Graph Analytics vs Tabular ML Reality** | `PARTIALLY VERIFIED` / Documentation Divergence | NetworkX is genuinely used in Elliptic prefix feature engineering (`elliptic_features.py`) and Elliptic `local_pagerank` (`networkx_builder.py`), **but NOT in PaySim feature engineering (NumPy CSR), PaySim subgraphs (plain BFS), or `pattern_detector.py`**. Neo4j is populated at ingestion (`778,857` PaySim accounts / `469,310` transfers; `203,769` Elliptic txs / `234,355` flows) and healthchecked, **but all runtime scoring and subgraph/pattern queries bypass Neo4j** and read Parquet files instead. Furthermore, explicit `GRAPH_TOPOLOGY` SHAP contribution is small on real data (`3.20%` PaySim, `2.88%` Elliptic), and `tabular_only` / `tabular_paper` XGBoost slightly beat `full_causal` XGBoost on Test PR-AUC. |
| **Six AML Graph Patterns** | `PARTIALLY VERIFIED` | All 6 patterns exist cleanly for both ontologies as **bounded local k-hop deterministic heuristics** (at most 1 "best" finding per motif, capped at `max_nodes_evaluated=150`). Scientifically heuristic rather than learned motif mining; Elliptic checks directed cycles even though UTXOs form DAGs and lacks amounts, causing potential benign hub/exchange false positives. |
| **Calibrated ML & Concept Drift** | `VERIFIED` | Cost-sensitive XGBoost + baselines + isotonic/sigmoid validation calibration work end-to-end on full Kaggle datasets (`6.36M` PaySim, `203k` Elliptic) with MLflow tracking. Real Elliptic exhibits realistic temporal regime collapse after step 42 (PR-AUC drops from `0.8608` at step 42 to `0.0248`–`0.1136` at steps 43–49). |
| **TreeSHAP Explainability** | `VERIFIED` | Exact `tree_path_dependent` `TreeExplainer` with strict log-odds additivity (`max_err < 1e-4`, observed `9.71e-7` to `8.44e-6`) and honest anonymized labeling of Elliptic `feat_2..166`. Caveat: SHAP explains raw XGBoost log-odds margins rather than post-`ProbabilityCalibrator` probabilities, and `global_shap` is computed only for XGBoost (missing on Random Forest despite UI copy claiming both). |
| **LangGraph Multi-Agent & Anti-Hallucination** | `PARTIALLY VERIFIED` | Genuine LangGraph `StateGraph` with parallel fan-out, conditional retry (`retry_count < 1`), closed-world proposition templates, entity-path binding, and contradiction checks. **Crucial honesty caveat:** In default `deterministic` mode, zero LLM inference runs; all payloads are rule-synthesized, and even in `LLM` mode, the full `grounded_candidate` JSON is injected into prompts while strict prose equality blocks free-form reasoning. Live Ollama/OpenAI endpoints were not executed (`NOT VERIFIED` live; mocked HTTP tests `VERIFIED`). |
| **SAR Export, FastAPI & React Stack** | `VERIFIED` (security & ops caveats) | 19 FastAPI routes with RFC 7807 errors, `X-Request-ID`, SQLite WAL, working JSON/HTML(XSS-escaped)/PDF(`fpdf2` wrapped) SAR exports, and 7 zero-fake-data React/Cytoscape/Recharts pages run live in healthy Docker Compose (`aml-neo4j`, `aml-api`, `aml-frontend`). Caveats: SSE replays post-hoc SQLite traces after synchronous `POST /run` completes rather than streaming live node execution; `API_AUTH_KEY` defaults off; `sqlite` DB reached `3.92 GB`. |

**Overall Verdict:** This is a **strong, methodologically disciplined, engineering-grade Master's research prototype** that cleanly surpasses toy notebooks in leakage prevention, test rigor (`82` backend tests + `8` Vitest UI tests passing), and closed-world verification—**provided the thesis narrative is framed honestly around its real empirical findings** (tabular simulator signals in PaySim, post-step-42 drift and small incremental graph gain in Elliptic, Parquet/NetworkX runtime execution vs Neo4j storage, and deterministic-template grounding vs open-ended LLM reasoning).

---

## 2. Actual Architecture Overview

Inspecting `backend/src/` and `docker-compose.yml` reveals a **split persistence-vs-compute runtime** that differs in three concrete respects from simplified diagrams in `docs/architecture_and_design.md`:

```mermaid
flowchart TB
    Raw["Raw Kaggle CSVs<br/>PaySim (6.36M rows) | Elliptic (203.7k nodes, 234.4k edges)"] --> Ingest["Ingestion CLI / API<br/>paysim_adapter.py | elliptic_adapter.py"]
    Ingest -->|"Split Parquet (No Labels)"| Parquet["data/processed/{dataset}/splits/*.parquet + edges.parquet"]
    Ingest -->|"Isolated Labels + Checksums"| SQLite[("SQLite WAL DB (3.92 GB)<br/>datasets_registry, evaluation_labels,<br/>scored_records, investigations, traces, audit_logs")]
    Ingest -->|"Ingestion Only (test_plus_alerts for PaySim)"| Neo4j[("Neo4j 5.26 Community<br/>:PaySimAccount (778.9k) | :EllipticTx (203.8k)")]

    Parquet -->|"NumPy CSR (PaySim, 0 NetworkX)<br/>NetworkX G_{<=t} Prefix (Elliptic)"| Features["Feature Parquets<br/>backend/src/features/*.py"]
    Features --> Train["trainer.py: XGBoost, LogReg, RF, IsoForest<br/>+ Val-Only ProbabilityCalibrator + MLflow"]
    SQLite -->|"Labels joined strictly inside trainer"| Train
    Train --> Artifacts["data/artifacts/models + mlflow.db"]
    Artifacts -->|"Batch Scoring + TreeSHAP (val+test)"| SQLite

    Parquet -->|"PyArrow Filter Pushdown + Pandas<br/>BFS (PaySim) / nx.DiGraph PR (Elliptic)"| Subgraph["networkx_builder.py<br/>Bounded k-hop Subgraph"]
    Subgraph --> Patterns["pattern_detector.py (Pure Python DFS/Windows)"]
    Subgraph --> Agents["LangGraph StateGraph (agents/graph.py)<br/>triage || explainability -> compliance -> supervisor/verifier"]
    Patterns --> Agents
    Agents --> SQLite
    SQLite --> SAR["reporting/sar_exporter.py (JSON/HTML/PDF)"]
    Artifacts --> API["FastAPI (/api/v1, 19 routes)"]
    SQLite --> API
    Subgraph --> API
    Neo4j -->|"Only /health check + /ingest write"| API
    API <-->|"Vite / Nginx :3000 -> api:8000"| UI["React 18 + TS + Cytoscape.js + Recharts"]
```

### Key Reality Checks vs Documentation (`VERIFIED` /Documentation Divergence)
1. **Runtime Graph Reads Do Not Query Neo4j (`FAILED` documentation claim vs code):**
   - `docs/architecture_and_design.md` (lines 72–73) depicts `ADAPTER <--> NEO4J` and `README.md` (lines 24–25) shows `Neo4j --> Interface`.
   - In actual code (`backend/src/datasets/paysim_adapter.py` lines 473–483; `elliptic_adapter.py` lines 294–302; `networkx_builder.py` lines 328–456), `extract_subgraph()` and `score_and_explain()` **never query Neo4j**; they read `data/processed/*/splits/*.parquet` and `edges.parquet` via PyArrow filter pushdown. Only `scripts/run_ingestion.py`, `api/routers/datasets.py` (lines 57–75), and `api/routers/health.py` (lines 54–62) connect to Neo4j.
2. **SSE Is Post-Hoc SQLite Trace Replay, Not Live Execution Streaming (`PARTIALLY VERIFIED`):**
   - `POST /api/v1/investigations/{dataset_id}/{record_id}/run` (`backend/src/api/routers/investigations.py` lines 70–105) runs LangGraph `compiled.invoke()` synchronously to completion and writes `agent_execution_traces` to SQLite. Afterward, `GET /api/v1/investigations/{investigation_id}/stream` (lines 108–161) opens SQLite, loops over the already-completed rows, and emits `agent_started`, `agent_completed`, and `done`.
3. **Rule Synthesis Precedes LLM Calls (`PARTIALLY VERIFIED`):**
   - All 4 LangGraph node functions pre-compute complete `det_payload` dictionaries and pass them inside `VERIFIED_CONTEXT_JSON` to `run_structured_step(...)` (`backend/src/agents/nodes/_common.py` lines 80–103). Under default `LLM_PROVIDER=deterministic`, `DeterministicLLMProvider` ignores prompts (`del system_prompt, user_prompt`, `deterministic.py` line 29) and only runs Pydantic `model_validate(context_payload)`.

---

## 3. Requirements Compliance Matrix

| Requirement Area | Target Component(s) | Status | Exact Evidence | Critical Gap / Uncertainty |
| :--- | :--- | :--- | :--- | :--- |
| **Dual Isolated Graph Ontologies** | `domain/contracts.py`, `neo4j_schema.py`, `adapters.py` | `VERIFIED` | `PaySimAccountGraphPayload` vs `EllipticTxGraphPayload` discriminated union (`contracts.py` L226–229); `:PaySimAccount` vs `:EllipticTx`; live Neo4j `cross_ontology_bridges=0`. | Neo4j stores isolated subgraphs without being queried at inference time. |
| **PaySim Crypto Identity & Split** | `paysim_adapter.py`, `contracts.py`, `datasets.yaml` | `VERIFIED` | `compute_paysim_record_id()` (`contracts.py` L85–102); streaming `250k` chunks; `train<=450`, `val 451..590`, `test>=591`. | PaySim simulated CSV ordering inside a single `step` cannot safely induce intra-step causality (`step_prior < t` strictly used). |
| **Elliptic Unknown Preservation & Batch Scope** | `elliptic_adapter.py`, `elliptic_features.py`, `trainer.py` | `VERIFIED` | Preserves `157,205` `unknown` nodes in `splits/` and `G_{<=t}`; excludes `(94423/11948/50834)` unknown rows in `_load_elliptic_splits` (`trainer.py` L177–188). | Real Elliptic has `0` cross-step edges (`ingest_manifest.json`), making `is_cross_step` / cross-step ratios zero everywhere. |
| **Causal Anti-Leakage Features** | `paysim_features.py`, `elliptic_features.py`, `calibration.py` | `VERIFIED` | `_SortedCausalCSR.query_bounds` strictly `< t` (`L137–147`); `paysim_pre_tx_causal` drops `newbalance*`; `validate_val_only_fit` (`calibration.py`). | Reusing `val` for XGB early stopping + calibration selection + threshold tuning creates mild validation-metric optimism (`val` only, not `test`). |
| **6 AML Structural Graph Patterns** | `pattern_detector.py`, `config/typologies.yaml` | `PARTIALLY VERIFIED` | All 6 implemented for both ontologies (`detect_paysim_patterns`, `detect_elliptic_patterns`). | Rule-based bounded DFS/degree heuristics returning `<= 1` best instance per motif; high false-positive susceptibility on benign hubs/merchants/exchanges. |
| **Baselines & Imbalance ML + MLflow** | `baselines.py`, `trainer.py`, `evaluation.py` | `VERIFIED` | Rule (`isFlaggedFraud`), LogReg, RF, IsoForest, XGBoost (`scale_pos_weight`); PR-AUC, Recall@FPR, Prec@K, Brier, ECE; MLflow experiment tracking (`3` experiments). | Baselines (`LogReg`, `RF`, `IsoForest`) only trained on single track per dataset, not full 3x4 ablation grid; RF hyperparams hardcoded in `baselines.py`, ignoring `models.yaml`. |
| **TreeSHAP Explanations & Honest Labels** | `shap_engine.py`, `feature_translator.py`, `feature_registry.py` | `VERIFIED` | `TreeExplainer(tree_path_dependent)`, additivity error `<= 8.44e-6 < 1e-4`; `feat_2..166` explicitly marked `is_anonymized=True`. | Explains raw log-odds margin before isotonic calibration; top-K UI subset doesn't sum to margin; RF lacks `global_shap` despite UI tooltip wording. |
| **4-Agent LangGraph + Closed-World Verifier** | `agents/graph.py`, `nodes/*.py`, `verifier.py`, `providers/*.py` | `PARTIALLY VERIFIED` | Genuine `StateGraph` parallel fan-out, conditional 1-retry loop, `PREDICATE_REGISTRY`, entity-path & contradiction checks (`test_agents_deterministic.py` 12 passed). | Default mode executes `DeterministicLLMProvider` (zero LLM inference); real Ollama/OpenAI runtime untested (`NOT VERIFIED`); `compliance_agent` omission of matching typology not caught if `"NO_TYPOLOGY_MATCH"`. |
| **12-Section SAR Export (JSON/HTML/PDF)** | `reporting/sar_exporter.py`, `routers/reports.py` | `VERIFIED` | All 12 sections implemented, Jinja2 `autoescape`, `fpdf2` `_pdf_safe_text` wrapping & Latin-1 normalization, safe filename sanitization, live 200 exports verified. | Academic prototype only — lacks FinCEN/goAML regulatory filing schema, SAR narrative identity/KYC enrichment, and formal filing audit lock. |
| **FastAPI, Auth, CORS, React/Cytoscape, Docker** | `api/*`, `frontend/src/*`, `docker/*`, `docker-compose.yml` | `VERIFIED` (security/ops caveats) | 19 routes live on `:3000/:8000`, `403` on `/evaluation/labels`, Cytoscape headless+DOM, Recharts, non-root `aml-api` + Nginx proxy. | `API_AUTH_KEY` empty by default (open unauthenticated operational endpoints); `aml-frontend` Nginx runs master as root; `aml_ops.db` is `3.92 GB`; zero browser E2E tests. |

---

## 4. Dataset and Graph Audit

### 4.1 Verified Corpus Inventory (`[Executed during this audit]` + Manifests)
Inspecting `data/raw/`, `data/processed/*/ingest_manifest.json`, live SQLite `data/db/aml_ops.db`, and live Neo4j via `query_ontology_counts()` confirms both full Kaggle datasets are ingested locally:

| Dataset | Ontology | Raw Records / Edges | Split Counts (`train` / `val` / `test`) | Positives (`fraud` or `illicit`) / Special Classes | Neo4j Counts (Live Verified) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **PaySim** | `account_transfer_network` | `6,362,620` transfers | `6,014,717` / `212,353` / `135,550` | Fraud: `5,057` / `1,466` / `1,690` (`8,213` total, `0.129%`); Flagged: `6` / `2` / `8` | `:PaySimAccount`: `778,857`; `:PAYSIM_TRANSFER`: `469,310` (`test_plus_alerts` profile, ~7.38% of edges) |
| **Elliptic** | `transaction_dependency_graph` | `203,769` txs / `234,355` edges | `120,804` / `15,461` / `67,504` | `illicit`: `4,545` (`2.23%`); `licit`: `42,019`; `unknown`: `157,205` (`77.15%`) | `:EllipticTx`: `203,769`; `:ELLIPTIC_FLOW`: `234,355` |
| **Isolation Check** | Cross-Ontology Bridge | — | — | — | `cross_ontology_bridges`: `0` |

### 4.2 Detailed Evidence & Methodological Findings

1. **PaySim Modeling (`VERIFIED`):**
   - **Evidence:** `backend/src/datasets/paysim_adapter.py` (`PaySimAdapter`, L184–532) and `backend/src/domain/contracts.py` (`PaySimAccountNode` L120–129, `PaySimTransferEdge` L132–167, `compute_paysim_record_id` L85–102).
   - **Mechanism:** Accounts (`C*`/`M*`) are graph nodes and individual transfers (`CASH_IN`, `CASH_OUT`, `DEBIT`, `PAYMENT`, `TRANSFER`) are scored edges carrying collision-resistant IDs `ps_{file_sha256}_{source_row_index:07d}_{row_sha256_16}` generated in streaming 250,000-row chunks (`validate_paysim_chunk`, `acquisition.py` L159–185).
   - **Critique / Remaining Uncertainty:** Because PaySim represents a bipartite/directed account-transfer multi-graph with repeated `(nameOrig, nameDest)` pairs across hourly steps `1..743`, indexing edges via row-level SHA-256 + row index is essential and well engineered. However, `isFraud` exclusively marks synthetic mobile-money account takeovers (`TRANSFER -> CASH_OUT` emptying simulated accounts), **not multi-stage money laundering networks** with off-platform layering or KYC metadata.

2. **Elliptic Modeling (`VERIFIED`, critical empirical caveat):**
   - **Evidence:** `backend/src/datasets/elliptic_adapter.py` (`EllipticAdapter`, L1–350) and `data/processed/elliptic/ingest_manifest.json`.
   - **Mechanism:** Transactions (`txId`) are nodes, edges are directed UTXO flows (`txId1->txId2`), duplicate edges fail fast (`if not edges_df["edge_id"].is_unique`, `elliptic_adapter.py`), `"unknown"` nodes (`157,205`) are preserved in `splits/*.parquet` and Neo4j while excluded strictly inside supervised training (`trainer.py` L177–188), and `EllipticTxNode.label_at_evaluation` hard-locks to `Literal["masked_for_inference"]` (`contracts.py` L187).
   - **Critical Empirical Finding:** Real Elliptic `ingest_manifest.json` records **`intra_step_edge_count: 234355` and `cross_step_edge_count: 0`**. Because public Elliptic partitions Bitcoin transactions into 49 disjoint ~2-week time snapshots with zero inter-step edges, cumulative causal prefix graphs $G_{\le t}$ are **disconnected unions of per-snapshot graphs**, and the engineered feature `tx_cross_step_in_ratio_le_t` (`elliptic_features.py` L169–170) evaluates to **`0.0` identically on every real transaction** (whereas synthetic fixtures generated cross-step edges in `scripts/generate_fixtures.py` L167–173).

3. **Ontology Isolation (`VERIFIED`):**
   - **Evidence:** `backend/src/domain/adapters.py` (`AdapterRegistry.register`, L50–60), `domain/contracts.py` (`GraphSubgraphPayload` discriminated union L226–229, `CanonicalRiskAssessment.enforce_ontology_and_focal_consistency` L265–289), `neo4j_schema.py` (`ensure_isolated_neo4j_schema`, `query_ontology_counts`), and frontend `paysimStyles.ts` vs `ellipticStyles.ts`. Cross-deserialization and cross-ontology assignment fail fast with `OntologyIsolationError` / `ValidationError`.

4. **Genuine Usage of NetworkX vs Neo4j (`PARTIALLY VERIFIED` / Divergence from Docs):**
   - **NetworkX:** `import networkx as nx` appears in **only 2 backend modules**:
     1. `backend/src/features/elliptic_features.py` (L11, `compute_causal_prefix_topology_features` L156–295): builds `nx.DiGraph` and undirected `nx.Graph` over $G_{\le t}$ to compute `tx_pagerank_le_t`, `tx_hits_hub_le_t`, `tx_hits_authority_le_t`, `tx_clustering_le_t`, `tx_kcore_le_t`, 1-hop neighbor statistics, and `nx.ego_graph(..., radius=2)` capped at `max_ego_nodes=200`.
     2. `backend/src/graph/networkx_builder.py` (L9, `build_elliptic_causal_subgraph` L278–292): computes bounded `local_pagerank` via `nx.pagerank(local_digraph)`.
     - **Important:** `build_paysim_causal_subgraph()` (`networkx_builder.py` L45–180), `paysim_features.py` (NumPy CSR), and `pattern_detector.py` (custom DFS) **do NOT use NetworkX**.
   - **Neo4j:** `neo4j_schema.py` creates schema constraints/indexes and loads `:PaySimAccount` (`test_plus_alerts` profile: accounts active in `val`/`test` transfers = `469,310` of `6.36M` rows) and all `:EllipticTx` nodes/edges. However, **zero operational runtime endpoints (`alerts`, `cases`, `analyze`, `graph`, `patterns`, `investigations`, `reports`) execute Cypher queries against Neo4j**. Neo4j functions as an ingestion graph store and `/health` connectivity probe, while all inference/exploration paths run on Parquet + Python/NetworkX.

---

## 5. Data Leakage Audit

| Leakage Check Vector | Status | Exact Source Location & Mechanism | Assessment & Caveats |
| :--- | :--- | :--- | :--- |
| **PaySim Temporal Split** | `VERIFIED` | `_split_utils.py` (`validate_split_cutoffs` L16–32, `assign_split_labels` L35–47); `config/datasets.yaml` L27–30 (`train<=450`, `val 451..590`, `test>=591`). | Strict chronological cutoffs with zero random splitting; enforced contiguity (`test_start_step == val_end_step + 1`). |
| **Elliptic Temporal Split** | `VERIFIED` | `elliptic_adapter.py` (`build_temporal_splits`); `config/datasets.yaml` L87–91 (`train<=29`, `val 30..34`, `test 35..49`). | Matches standard Weber et al. temporal benchmark split. |
| **Feature / Ground-Truth Separation** | `VERIFIED` | `PAYSIM_FORBIDDEN_SPLIT_COLUMNS` (`paysim_adapter.py`), `assert_columns_absent` (`_split_utils.py` L50–56), `ml/trainer.py` L104–106 & L170–172, `ml/scoring.py` L22–28 & L121–123. | Feature Parquets physically omit `isFraud`, `isFlaggedFraud`, `class`, `raw_class`, `proxy_ground_truth`. `labels_metadata.parquet` is joined strictly inside `trainer.py`. |
| **Operational API Label Isolation** | `VERIFIED` | `routers/evaluation.py` L1–49 + `tests/integration/test_api_endpoints.py` L429–447 (`test_static_ast_guard...`) + live `GET /api/v1/evaluation/labels/...` returning `403`. | Static AST guard + Pydantic `extra="forbid"` (`StrictBaseModel`) + SQLite column separation enforce zero label leakage unless `ENABLE_EVALUATION_LABEL_ENDPOINT=true` is explicitly toggled. |
| **Unknown Elliptic Preservation vs Exclusion** | `VERIFIED` | `elliptic_adapter.py` L206–209 (forbids mapping `"unknown"` -> `"licit"`); `elliptic_features.py` L330–355 (concats `train+val+test` node metadata with `time_step <= t`); `trainer.py` L177–188 (masks `"unknown"` out before supervised fit/eval). | All `157,205` unknown nodes remain active inside $G_{\le t}$ (`94,423` train, `11,948` val, `50,834` test excluded cleanly from supervised targets). |
| **PaySim Causal Rolling Windows** | `VERIFIED` | `backend/src/features/paysim_features.py`: `_SortedCausalCSR` (L98–150) using keys `(acct_ids << 20) | steps` with `q_lo = (safe << 20) | max(0, step - W)` and `q_hi = (safe << 20) | step` (`searchsorted(..., side="left")`); `build_paysim_causal_subgraph` (`networkx_builder.py` L77) `step < t`. | Strictly enforces `step_prior in [t - W, t - 1]`. Peer transactions at `step == t` and all `step > t` are mathematically unreachable (verified by mutation test `test_temporal_leakage.py` L52–88). |
| **PaySim Ordinal ID Dictionary Scope** | `VERIFIED` (Safe) | `paysim_features.py` `_encode_accounts` builds `acct_to_id` over all accounts across splits before sorting CSR events. | Benign: integer `acct_id` values are lookup indices only and never enter feature columns `X`; CSR bounds still exclude `step >= t`. |
| **`newbalanceOrig`, `newbalanceDest`, `orig_balance_error`** | `VERIFIED` (Explicitly Isolated) | `paysim_features.py` `_FULL_RECORD_ONLY_COLS` (L55–60) vs `paysim_pre_tx_causal` (51 features); `config/datasets.yaml` L36–45. | `paysim_pre_tx_causal` excludes all post-transaction balance columns (`newbalanceOrig`, `newbalanceDest`, `orig_balance_error`, `dest_balance_error`). Only `paysim_full_record` includes them explicitly to quantify simulator shortcut leakage (`PR-AUC 0.9994` vs `0.9929`). |
| **PaySim Remaining Pre-Tx Simulator Artifact** | `PARTIALLY VERIFIED` (Domain Limitation) | `data/artifacts/models/paysim/paysim_paysim_tabular_only_xgboost_9fbebff1/global_shap.json` & `paysim_pre_tx_causal_xgboost_45f1662d/global_shap.json`. | **Crucial finding:** Even with `newbalance*` removed, real `paysim_pre_tx_causal` achieves `Test PR-AUC = 0.9929`. Global SHAP shows `orig_amount_exceeds_oldbalance` (`1.530` mean `|SHAP|`) and `orig_balance_drain_ratio` (`0.843`) dominate because PaySim's agent simulator sets fraudulent `TRANSFER`/`CASH_OUT` `amount == oldbalanceOrg` or drains to zero—a *simulator data-generation artifact*, not temporal leakage in platform code. |
| **Elliptic `time_step` & Intra-Step Coupling (`feat_95..166`, PageRank/Centrality)** | `PARTIALLY VERIFIED` (Batch Scope Only) | `elliptic_features.py` L156–295 (`act_ts = np.maximum(src_ts, dst_ts)` for `step <= t`); `config/datasets.yaml` L57 (`operational_mode: end_of_timestep_batch`); `feature_registry.py`. | **Technical explanation:** Code never leaks future steps ($t' > t$). However, both Elliptic's native `feat_95..166` and `elliptic_features.py` PageRank/HITS/clustering/k-core aggregate **same-timestep peers (`time_step == t`)**. Thus real-time per-transaction scoring is not modeled (explicitly scoped as end-of-timestep batch detection). Additionally, `time_step` (`feat_1`) itself appears in `local_only` top-3 SHAP (`0.514`), making tree splits sensitive to temporal shift when illicit prevalence collapses after step 42! |
| **Preprocessing, Calibration & Threshold Selection** | `VERIFIED` (with Validation Reuse Caveat) | `baselines.py` (`assert_train_only_fit`, L20–33; `StandardScaler` inside LogReg `Pipeline` fit on `train` only); `calibration.py` (`validate_val_only_fit`, `ProbabilityCalibrator.fit`, `select_f1_threshold`, L121–171). | Zero `test` data ever touches scaling, early stopping, isotonic/sigmoid calibration, or F1 threshold optimization. **Subtle caveat:** Validation data is reused for three sequential choices: XGB `early_stopping_rounds=30`, selection between `isotonic` and `sigmoid` (all runs chose `isotonic`), and F1 threshold maximization. That explains why validation PR-AUC (`0.971–0.991` on Elliptic) is optimistically higher than calibration-unseen test data, though regime drift after step 42 dominates the gap. |

---

## 6. Graph Pattern Detection Audit

Inspected `backend/src/graph/pattern_detector.py` (L1–958) and `config/typologies.yaml` (L61–111). All 6 patterns operate strictly on the extracted bounded k-hop causal subgraph (`hops=2`, capped at `max_nodes_evaluated=150`, returning at most **1 representative finding per pattern type**).

| Pattern | Dataset | Exact Algorithm & Graph Structure | Thresholds (`config/typologies.yaml`) | Temporal & Amount Constraints | Neighborhood Bound | False-Positive / Methodological Critique |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **1. `LAYERING`** | PaySim | Bounded simple-path DFS (`_find_chronological_chains`, L143–197) over directed transfers with monotonic steps; selects longest/highest-volume chain. | `min_chain_edges >= 2`, `min_chain_amount >= 1000.0`, `max_step_gap_per_hop <= 24`, `max_chain_hops = 5`, `max_chains_returned = 25`. | Monotonic `nxt.step >= last_step` with hop gap `<= 24h`; per-edge `amount >= 1000.0`. | Extracted focal subgraph capped at `max_nodes_evaluated = 150`. | Any normal 2-hop payment sequence (Salary -> Rent/Utility or Supplier -> Subcontractor within 24h) satisfies `min_chain_edges >= 2`; ignores flow-conservation/fee-deduction similarity. |
| **1. `LAYERING`** | Elliptic | Same bounded simple-path DFS (`_find_chronological_chains`, L698–741) over directed UTXO edges. | `min_chain_edges >= 2`, `min_chain_span_steps >= 0`, `max_chain_hops = 5`. | Monotonic `step`; span `>= 0` (allows all intra-step chains). **Amounts: N/A (`{}`)**. | Bounded `<= 150` nodes. | Standard legitimate Bitcoin wallet peel chains (merchant change outputs within one block/step) trivially form length-2+ UTXO chains. |
| **2. `SMURFING_STRUCTURING`** | PaySim | Per-node inbound & outbound grouping + two-pointer sliding window (`_sliding_window_max`, L252–268) over filtered small edges (`L392–439`). | `amount <= 10000.0`, `min_split_count >= 3`, `min_total_structured_amount >= 5000.0`, `window_hours = 24`. | Window span `<= 24h`; per-leg cap `<= 10000.0` & sum `>= 5000.0`. | Bounded subgraph nodes. | **High FP risk:** Checks `amount <= 10000` (not structured *just below* reporting threshold e.g. `$8k–$9.9k`), so 3 routine consumer/merchant payments of `$2,000` (`Payments` included!) trigger `SMURFING_STRUCTURING`. |
| **2. `SMURFING_STRUCTURING`** | Elliptic | Per-node inbound/outbound sliding window over discrete steps (`L753–791`). | `min_split_count >= 3`, `window_steps = 2`. | Window `<= 2` time steps. **Amounts omitted (`{}`)**. | Bounded subgraph nodes. | Without amounts, identical to `FAN_IN`/`FAN_OUT` within 2 steps; routine UTXO multi-input consolidation or batch payout fires identically to structuring. |
| **3. `CIRCULAR_TRANSACTIONS`** | PaySim | Bounded canonical DFS cycle enumeration (`nxt > start` symmetry breaking, `_find_bounded_cycles`, L200–249) selecting highest-value cycle (`L442–489`). | `min_cycle_edges >= 2`, `max_cycle_length = 4`, `max_cycles_returned = 20`, `min_cycle_total_amount >= 500.0`. | **Bug / Gap:** Cycle DFS ignores chronological step monotonicity (`e_k.step >= e_{k-1}.step` is NOT checked in `_find_bounded_cycles`, L226–242!); sum `>= 500.0`. | Bounded `<= 150` nodes, `L <= 4`. | Bidirectional commerce/refunds `(A->B, B->A)` trigger `min_cycle_edges=2`. Lack of step ordering means backward-in-time directed return paths `A->B @t=50` + `B->A @t=10` still count as a "round-trip cycle". |
| **3. `CIRCULAR_TRANSACTIONS`** | Elliptic | Same `_find_bounded_cycles` (`L794–826`). | `min_cycle_edges >= 2`, `max_cycle_length = 4`. | No temporal check; no amounts. | Bounded subgraph. | **Theoretical flaw:** True Bitcoin UTXO transaction dependency graphs are **Directed Acyclic Graphs (DAGs)**—a transaction cannot spend outputs of its descendant (`cross-step` cycles violate chronology; intra-step spending cycles only arise from invalid/corrupt cycles). Check is structurally vacuous on valid UTXO DAGs. |
| **4. `FAN_IN`** | PaySim | In-degree & distinct-source count aggregation per node (`L491–535`). | `min_in_degree >= 3`, `min_unique_sources >= 3`, `min_total_inbound_amount >= 2000.0`. | Bounded to extracted 72h lookback window; sums amounts. | Bounded subgraph. | Legitimate merchants (`M*`), payroll receivers, utility billers naturally exhibit `unique_sources >= 3`. |
| **4. `FAN_IN`** | Elliptic | Node `in_degree` thresholding (`L829–858`). | `min_in_degree >= 3`. | Snapshot prefix `<= t`; no amounts. | Bounded subgraph. | Legitimate exchanges consolidating user deposits routinely have `in_degree >= 3`. |
| **5. `FAN_OUT`** | PaySim | Out-degree & distinct-target count aggregation per node (`L537–581`). | `min_out_degree >= 3`, `min_unique_targets >= 3`, `min_total_outbound_amount >= 2000.0`. | Bounded 72h subgraph; sums amounts. | Bounded subgraph. | Legitimate payroll distributors/businesses trigger identically without behavioral baseline comparison. |
| **5. `FAN_OUT`** | Elliptic | Node `out_degree` thresholding (`L861–890`). | `min_out_degree >= 3`. | Snapshot prefix `<= t`; no amounts. | Bounded subgraph. | Exchange batch withdrawals / mining-pool payouts routinely exceed `out_degree >= 3`. |
| **6. `RAPID_TRANSFERS`** | PaySim | Either sliding-window edge burst per node (`in+out`) OR earliest inbound->outbound turnaround pair `0 <= oe.step - ie.step <= 12h` (`L584–641`). | `min_burst_count >= 3` within `6h`, OR `passthrough <= 12h`. | Checks step difference only. **Ignores transfer amounts** during burst/passthrough pairing (`ie.amount` vs `oe.amount` unchecked). | Bounded subgraph. | Active customer accounts buying items + receiving salary within 12h satisfy `0 <= oe.step - ie.step <= 12` without pass-through amount correlation (`|in - out| / in`). |
| **6. `RAPID_TRANSFERS`** | Elliptic | Same-snapshot (`src_step == step`) total incident edge count (`intra_by_node`, L749–751, L893–922). | `min_burst_edges >= 3`. | Explicitly `step_span == 0` (same 2-week step!). | Bounded subgraph. | Because Elliptic steps are ~2 weeks wide (`cross_step_edge_count == 0`), **every** degree-3+ node in Elliptic occurs within "step_span == 0", conflating degree with "rapid velocity". |

**Conclusion:** These 6 detectors are **well-structured, bounded deterministic investigative heuristics**—**NOT statistical graph motif mining, subgraph isomorphism anomaly scoring, or learned GNN/dynamic motif detectors**. Code comments and `PatternDetectionReport.disclaimer` are commendably honest about this, though rule simplicity guarantees non-trivial benign false positives.

---

## 7. Machine Learning Audit

### 7.1 Implemented Models & Hyperparameters (`ml/trainer.py`, `ml/baselines.py`, `config/models.yaml`)
- **Rule Baseline (`evaluate_paysim_rule_baseline`):** Evaluates raw `isFlaggedFraud` strictly on PaySim from `labels_metadata.parquet` (`threshold=0.5`, `is_probability=False`).
- **Logistic Regression (`train_logistic_regression`):** `StandardScaler` + `LogisticRegression(class_weight="balanced", max_iter=1000, solver="lbfgs", random_state=42)` (`baselines.py` L66–94).
- **Random Forest (`train_random_forest`):** `RandomForestClassifier(n_estimators=200, max_depth=12, class_weight="balanced_subsample", random_state=42)` (`baselines.py` L97–118). **Code gap:** Hyperparameters are hardcoded in `baselines.py`, not read from `config/models.yaml`.
- **Isolation Forest (`train_isolation_forest`):** `IsolationForest(n_estimators=200, contamination="auto", random_state=42)` trained strictly unsupervised on `X_train`, calibrated via Train ECDF rank to `[0, 100]` (`anomaly_decision_to_score`, `calibration.py` L209–224, `is_probability=False`). Trained **only on PaySim** (`paysim_pre_tx_causal`), missing on Elliptic (`trainer.py` L765–781).
- **XGBoost (`_train_xgb_with_calibration`):** `n_estimators=300` (with `early_stopping_rounds=30`, `eval_metric="aucpr"` on `val`), `max_depth=6`, `learning_rate=0.05`, `subsample=0.8`, `colsample_bytree=0.8`, `min_child_weight=5` (dynamically reduced via `est_hessian // 6.0` on tiny synthetic splits, `trainer.py` L368–369), `scale_pos_weight = n_neg / n_pos` (`1188.3844` on PaySim, `8.1888` on Elliptic).

### 7.2 Real-Dataset Metrics (`[Pre-existing artifacts cross-verified against metadata.json & docs/evaluation_report.md]`)

**PaySim (`6,362,620` rows; `test_pos=1,690 / 135,550 = 1.247%`):**

| Track (Features) | Model | Val PR-AUC | Test PR-AUC | Test ROC-AUC | Recall@1%FPR | Prec@K100 | Test F1 | Test Brier / ECE |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `rule_isFlaggedFraud_only` | `rule_baseline` | `0.0083` | `0.0171` | `0.5024` | `0.0047` | `0.2000` | `0.0094` | N/A |
| `paysim_pre_tx_causal` (`51`) | `logistic_regression` | `0.7842` | `0.8206` | `0.9947` | `0.8462` | `1.0000` | `0.7495` | `0.0045 / 0.0019` |
| `paysim_pre_tx_causal` (`51`) | `random_forest` | `1.0000` | **`0.9988`** | **`0.9997`** | `0.9994` | `0.9900` | **`0.9976`** | `0.0000 / 0.0000` |
| `paysim_pre_tx_causal` (`51`) | `isolation_forest` | `0.1237` | `0.2407` | `0.9181` | `0.3426` | `0.4800` | `0.2448` | N/A |
| `paysim_tabular_only` (`16`) | `xgboost` | `0.9967` | `0.9948` | `0.9997` | `0.9994` | `0.9900` | `0.9774` | `0.0004 / 0.0001` |
| `paysim_pre_tx_causal` (`51`) | `xgboost` | `0.9947` | `0.9929` | `0.9996` | `0.9994` | `1.0000` | `0.9777` | `0.0005 / 0.0001` |
| `paysim_full_record` (`55`) | `xgboost` | `1.0000` | `0.9994` | `0.9997` | `0.9994` | `1.0000` | `0.9994` | `0.0000 / 0.0000` |

**Elliptic (`203,769` nodes; Unknowns Excluded `94,423 / 11,948 / 50,834`; `test`: `1,083` illicit / `16,670` labeled):**

| Track (Features) | Model | Val PR-AUC | Test PR-AUC | Test ROC-AUC | Recall@1%FPR | Prec@K100 | Test F1 | Test Brier / ECE |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `elliptic_local_only` (`94`) | `logistic_regression` | `0.5232` | `0.1602` | `0.8077` | `0.0000` | `0.5100` | `0.2673` | `0.1379 / 0.2008` |
| `elliptic_full_causal` (`181`) | `logistic_regression` | `0.6046` | `0.2095` | `0.8382` | `0.0000` | `0.6700` | `0.2853` | `0.1037 / 0.1301` |
| `elliptic_full_causal` (`181`) | `random_forest` | `0.9852` | `0.7337` | **`0.9177`** | `0.6214` | `1.0000` | `0.6985` | `0.0307 / 0.0218` |
| `elliptic_local_only` (`94`) | `xgboost` | `0.9907` | `0.7592` | `0.8884` | `0.6981` | `1.0000` | **`0.7154`** | `0.0270 / 0.0260` |
| `elliptic_tabular_paper` (`166`) | `xgboost` | `0.9757` | **`0.7621`** | `0.8786` | **`0.7073`** | `1.0000` | `0.6653` | `0.0353 / 0.0379` |
| `elliptic_full_causal` (`181`) | `xgboost` | `0.9709` | `0.7569` | `0.8790` | `0.6898` | `1.0000` | `0.7103` | `0.0325 / 0.0355` |

### 7.3 Critical ML Scientific Analysis (`VERIFIED`)
1. **Why PaySim Achieves ~0.99–1.00 Metrics (`paysim_features.py`, `global_shap.json`):**
   - Adding post-tx `newbalanceOrig` / `orig_balance_error` (`paysim_full_record`) pushes XGBoost to `0.9994` Test PR-AUC. Yet even **`paysim_tabular_only` (`0.9948`) outperforms `paysim_pre_tx_causal` (`0.9929`)**! Why? Real `global_shap.json` proves `orig_amount_exceeds_oldbalance` (`1.530` SHAP) and `orig_balance_drain_ratio` (`0.843`) separate simulated PaySim `isFraud=1` almost linearly with pre-transaction balance state alone (`amount == oldbalanceOrg` or `> oldbalanceOrg`), causing `paysim_pre_tx_causal` to early-stop at `best_iteration=47` (vs `187` on `tabular_only`), while Random Forest on `51` features hits `0.9988` Test PR-AUC. Thus PaySim's >0.99 scores reflect **PaySim's simulator rule generation rather than transferable real-world banking difficulty**.
2. **Do Graph Features Improve Elliptic Detection?**
   - **Under XGBoost, NO (not on aggregate Test PR-AUC):** `elliptic_tabular_paper` (`0.7621` Test PR-AUC, `0.7073` Recall@1%FPR) slightly beats both `elliptic_local_only` (`0.7592`) and `elliptic_full_causal` (`0.7569`), though `full_causal` beats `tabular_paper` on F1 (`0.7103` vs `0.6653`), Brier (`0.0325` vs `0.0353`), and ECE (`0.0355` vs `0.0379`). Only **Logistic Regression** gained clearly (`0.2095` vs `0.1602`). Meanwhile Random Forest beat all models on ROC-AUC (`0.9177`), showing stronger probability ranking across lower scores while XGBoost wins top-of-PR precision/recall.
   - **Temporal Concept Drift (`elliptic_per_step_drift.csv`):** XGBoost holds `PR-AUC 0.736–0.985` on test steps `35..42`, then **collapses abruptly at step 43 (`0.0248`), step 44 (`0.0285`), step 45 (`0.0058`), step 46 (`0.0214`), step 47 (`0.0253`), step 48 (`0.1007`), step 49 (`0.1136`)** — faithfully reproducing the documented Elliptic dark-market shutdown shift!
3. **Comparison Fairness & Artifact Hygiene Issues (`FAILED` minor engineering details):**
   - Baselines (`LogReg`, `RF`, `IsoForest`) are NOT evaluated across all ablation tracks (missing on `paysim_tabular_only`, `paysim_full_record`, `elliptic_tabular_paper`; `IsoForest` missing on Elliptic).
   - Running `run_training.py` twice left **19 metadata directories** under `data/artifacts/models/` (duplicates for PaySim XGBoost/LogReg/Rule), which `/api/v1/models` returns unsorted/un-deduplicated (`19` models in `ModelsPage`).
   - Synthetic fixture CSV generator (`scripts/generate_fixtures.py` L55–74) creates completely disjoint `amount` ranges (`[50, 25000]` vs `[45000, 260000]`), meaning synthetic unit/e2e tests pass trivially regardless of subtle feature bugs.

---

## 8. Explainable AI Audit

- **Explainer & Exact Additivity (`VERIFIED`):** `backend/src/xai/shap_engine.py` (`create_xgb_tree_explainer` L36–38, `assert_shap_additivity` L91–105, `explain_xgboost_batch` L108–159) uses `shap.TreeExplainer(model, feature_perturbation="tree_path_dependent")` and checks `abs(base_value + sum(all_shap) - raw_margin) < 1e-4` against `booster.predict(dmatrix, output_margin=True, iteration_range=(0, best_iter + 1))`. Saved real-dataset artifacts exhibit max additivity errors of **`6.33e-6` (Elliptic full causal)**, **`7.44e-6` (Elliptic local)**, **`6.08e-6` (Elliptic tabular)**, **`9.71e-7` (PaySim pre-tx)**, and **`8.44e-6` (PaySim full)**.
- **Feature Families & Honest Elliptic Semantics (`VERIFIED`):** `feature_registry.py` (`get_feature_group_map`, `get_feature_metadata`) and `feature_translator.py` map Elliptic `feat_2..94` to `anonymized_local` (`"Anonymized Local Tx Feature #k"`) and `feat_95..166` to `anonymized_neighbor_agg` (`"Anonymized 1-Hop Aggregated Feature #k"`), while `ShapWaterfallChart.tsx` (L65–73) renders explicit caveats without fabricated financial labels. Global shares in `elliptic_full_causal`: `59.91%` anonymized local, `37.16%` anonymized 1-hop agg, `2.88%` explicit `graph_topology`, `0.05%` `tabular_domain` (`feat_1`).
- **Two Concrete Gaps (`PARTIALLY VERIFIED` / `FAILED` minor UI inaccuracies):**
  1. **Raw Margin vs Calibrated Probability Gap:** `TreeExplainer` explains raw XGBoost log-odds trained with `scale_pos_weight` (`1188.4` on PaySim), **before** `ProbabilityCalibrator` (`isotonic`) maps probabilities onto `[0, 1]` and `[0, 100]` risk scores. Thus `shap_base_value + sum(top_k_shap)` neither equals the full margin (since `top_k=10` drops tail features) nor directly yields `calibrated_probability`, though `ShapWaterfallChart.tsx` accurately labels the axis `"log-odds / margin"` vs `"Calibrated prob"`.
  2. **Global SHAP Truncation & UI Mismatch:** `trainer.py` L431 computes `global_shap` only on the **first 500 chronological rows** (`X_test.iloc[:500]`), biasing Elliptic global importance toward steps `35..36` prior to step-43 drift. Additionally, `ModelsPage.tsx` L369 states SHAP applies to `(XGBoost / Random Forest)`, whereas `trainer.py` L601 sets `global_shap=None` for Random Forest (`[]` in artifacts), and `FeatureGroupBreakdown.tsx` L26–40 computes bar percentages over **Top-10** attributions while displaying the **all-feature** `graphContributionRatio` in its header.

---

## 9. Multi-Agent Architecture Audit

Inspecting `backend/src/agents/graph.py` (L1–178), `state.py` (L1–214), and `nodes/*.py` confirms a genuine compiled LangGraph `StateGraph(InvestigationState)` with `MemorySaver` checkpointer (`graph.py` L44–64):

| Agent Node (Exact Canonical Name) | Input State Consumed | Output State Produced | Invoked Tools / Pure Functions | LLM vs Deterministic Logic | Independence & Resilience |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **1. `triage_agent`** (`triage_agent.py`) | `assessment` (subgraph + temporal index), `pattern_report` | `triage_findings` (`TriageFindings`), 1 append-only `trace` | `build_deterministic_triage_payload`, `make_grounded_claim`, `make_ref`, `run_structured_step` | Deterministic rule synthesis builds 100% of `det_payload`, then passes it to `provider` (`Deterministic` or `Ollama`/`OpenAI`). | Runs in **parallel** with `explainability_agent` via LangGraph `START` fan-out (`graph.py` L51–52). Pydantic rejects cross-ontology payloads (`enforce_ontology_alignment`). |
| **2. `explainability_agent`** (`explainability_agent.py`) | `assessment` (`risk_score`, `calibrated_probability`, `shap_base_value`, `top_attributions`) | `explainability_report` (`ExplainabilityReport`), 1 `trace` | `build_deterministic_explainability_payload`, `run_structured_step` | Deterministic SHAP aggregation (`anon_abs` vs `topo_abs`) + proposition construction -> `provider`. | Independent parallel branch from `START` (`graph.py` L52). Never invents semantics for `feat_2..166`. |
| **3. `compliance_agent`** (`compliance_agent.py`) | `assessment`, `pattern_report`, `typology_rules`, `triage_findings`, `explainability_report`, `revision_feedback` | `compliance_assessment` (`ComplianceAssessment`), `retry_count`, 1 `trace` | `evaluate_typology_prerequisites`, `expected_disposition_for_assessment`, `run_structured_step` | **Deterministic branch ignores upstream agents** (`del triage_findings, explainability_report`, L49), recomputing directly from `assessment`, `pattern_report`, and `typologies.yaml`. Optional LLM receives triage/XAI strings + `grounded_candidate`. | Runs after join edge `["triage_agent", "explainability_agent"] -> "compliance_agent"` (`graph.py` L53). **Flaw on retry:** Deterministic branch does not alter behavior using `revision_feedback`. |
| **4. `supervisor_narrator_agent`** (`supervisor_narrator_agent.py`) | Full `InvestigationState` | `final_report`, `verification_result`, `grounding_passed`, `grounding_warnings`, `revision_feedback`, 1 `trace` | `compile_closed_world_report`, `run_structured_step`, `verify_investigation_report` | Compiles canonical claims & `SentenceClaimBinding`s, calls `provider`, then enforces `verifier.py`. | Catches `ValidationError` cleanly without crashing (L204–228). Conditional router `_grounding_router` loops to `compliance_agent` max **1 time** (`retry_count < 1`, `graph.py` L31–35), finalizing as `COMPLETED_WITH_WARNINGS` if retries exhaust. |

**Architectural Verdict (`PARTIALLY VERIFIED`):**
- **Strengths:** Real LangGraph topology (parallel fan-out + conditional retry + `operator.add` trace reducer + SQLite persistence), zero hidden state mutation on `assessment`/`pattern_report`, graceful provider timeout/HTTP failure error types (`ProviderConfigError`).
- **Critical Honesty Finding:** In default operation (`LLM_PROVIDER=deterministic`, including all `50` cases in `agent_faithfulness_audit.csv` sampled purely from `risk_score=100.0` `CRITICAL` alerts), agents do **not** run any language model—`DeterministicLLMProvider` returns `response_model.model_validate(det_payload)`. Furthermore, in `OllamaLLMProvider` / `OpenAILLMProvider`, `_common.py` hands the **pre-solved `grounded_candidate` JSON** inside `user_prompt` (`run_structured_step` L89–100) rather than asking an LLM to synthesize raw propositions from raw subgraph JSON alone—and `Ollama`/`OpenAI` live API calls were only unit-tested via `httpx.MockTransport` (`NOT VERIFIED` against live LLM inference weights).

---

## 10. Anti-Hallucination Audit

Inspecting `backend/src/agents/verifier.py` (L1–979) and `state.py` (L28–98):

1. **Allowlist & Safe Traversal (`VERIFIED`):** `PREDICATE_REGISTRY` (`verifier.py` L82–116) strictly binds **25 allowlisted predicates** to regex-whitelisted `source_path` patterns (`^risk_score$`, `^top_attributions\[\d+\]\.shap_value$`, `^subgraph\.nodes\[\d+\]\..*$`, `^pattern_report\.patterns_detected\[\d+\]\..*$`, etc.), optional units, and required `attribute_key`s. `resolve_evidence_path()` (L240–304) forbids `..`, `_` private attributes, and `eval()`, tracking exact `owning_entity_id` (`PaySimAccountNode.account_id`, `PaySimTransferEdge.record_id`, `EllipticTxNode.tx_id`, `EllipticFlowEdge.edge_id`, `pattern_report.case_id`).
2. **Five Rejection Capabilities Audited (`VERIFIED` with 2 gaps):**
   - **Unsupported numerical claims:** Rejected via `EXPECTED_VALUE_MISMATCH` (`_values_equal`, `tol=1e-4`, L520–528) and `PROPOSITION_MISMATCH` (`_OPERATORS[op_str]`, L561–574).
   - **Invented graph relationships / entity swapping:** Rejected via `INVALID_SOURCE_PATH` (L484–494), `ENTITY_PATH_MISMATCH` (`ref_rid != resolved.owning_entity_id or subject_id != ref_rid`, L496–507), and `DETECTED_GRAPH_PATTERN` / `PATTERN_HAS_RULE_STRENGTH` attribute binding.
   - **Unsupported transaction descriptions / qualitative prose hallucinations:** Rejected across `executive_summary`, `typology_mapping`, and `recommended_next_steps` via strict **closed-world compilation** (`render_canonical_statement`, L192–230; `NARRATIVE_PROPOSITION_MISMATCH` L576–586; `UNGROUNDED_NARRATIVE_ASSERTION` checking exact whitespace-normalized equality of `SentenceClaimBinding.text` and concatenated section prose, L842–864), plus regex scan `_FORBIDDEN_QUALITATIVE_ASSERTION_PATTERNS` (`kyc`, `shell company`, `offshore`, `sanctioned`, `arrested`, `convicted`, `beneficial ownership`, `prior criminal`, `proves money laundering`, L130–140).
   - **Incorrect SHAP attributions / claims:** Rejected if `shap_value`, `raw_value`, or `attribute_key` diverge from `assessment.top_attributions[idx]` (note: `verifier.py` verifies consistency against `CanonicalRiskAssessment`, assuming upstream SHAP engine passed its additivity gate).
   - **Ground-truth / unknown label claims:** Rejected via `_FORBIDDEN_GROUND_TRUTH_PATTERNS` (`isFraud`, `isFlaggedFraud`, `proxy_ground_truth`, `evaluation_labels`, `label_at_evaluation`, `confirmed illicit`, `ground truth`, L120–128) and absence of label predicates in `PREDICATE_REGISTRY`.
   - **Contradictions & Independent Typology Re-evaluation:** `_detect_contradictions` (L599–700) catches conflicting `==` values, contradictory `==`/`!=`, disjoint numeric bounds `[lo, hi]`, and conflicting `in` sets on shared `(subject_id, predicate, attribute_key)`. `MATCHES_TYPOLOGY_RULE` and `RECOMMENDS_DISPOSITION` re-run `evaluate_typology_prerequisites()` and `expected_disposition_for_assessment()`.

3. **Concrete Verifier Gaps Identified (`PARTIALLY VERIFIED`):**
   - **Gap A — Typology False-Omission Loophole (`verifier.py` L872):** When `compliance_agent` outputs `typology_id == "NO_TYPOLOGY_MATCH"`, line 872 skips checking whether any configured typology's prerequisites actually evaluated `True`—meaning false-negative omission of qualifying typologies passes silently.
   - **Gap B — Unconstrained Non-Core Prose Fields (`verifier.py` L932–944):** `benign_alternatives` and `limitations_and_uncertainty` (plus `explanation_notes`) are scanned ONLY against the 16 regex tokens in `_FORBIDDEN_*_PATTERNS`, **not** positive `SentenceClaimBinding` proposition checks. An LLM inserting unverified invented numbers or un-blocklisted speculative claims (e.g., `"high-risk jurisdiction exchange"`) inside `benign_alternatives` passes `verifier.py`.
   - **Gap C — Trade-Off of Closed-World Canonical Templates:** Requiring `executive_summary` to be an exact space-joined sequence of `render_canonical_statement()` templates eliminates hallucinated prose in core sections at the expense of **preventing genuine natural-language LLM reasoning** (essentially proving deterministic template fidelity rather than flexible open-domain factual verification).

---

## 11. SAR Reporting Audit

Inspecting `backend/src/reporting/sar_exporter.py` (L1–727) and live `/api/v1/reports/{id}/export` responses:
- **12-Section Structure & Strict Raw/AI Separation (`VERIFIED`):** `StructuredSarReport` separates `header` (Sections 1–2: IDs, timestamps, dataset, ontology, temporal index, execution mode), `raw_quantitative_evidence` (Sections 3–8: exact un-truncated `record_id`/`tx_id`/`edge_id` traceability, focal entity details, detected graph patterns, bounded subgraph counts, calibrated/raw risk score & tier, TreeSHAP attributions + anonymized caveat), `verified_grounded_claims` (Section 9: grounding flag, warnings, claim citations), `compiled_agent_narrative` (Section 10: closed-world narrative + benign hypotheses + agent trace timings), `analyst_review` (Section 11: disposition + explicitly tracks missing disposition/notes in `incomplete_fields` and `review_complete: bool`), and `disclaimers_and_limitations` (Section 12: dataset caveat, pattern disclaimer, investigation limitations, `MANDATORY_LEGAL_NON_PROOF_CAVEAT`).
- **JSON, HTML & PDF Robustness (`VERIFIED`):**
  - **JSON:** Clean Pydantic `model_dump_json(indent=2)`.
  - **HTML XSS Protection:** Uses Jinja2 `Environment(autoescape=select_autoescape(..., default_for_string=True, default=True))` (L32, L523–526), verified against `<script>alert(1)</script>` payloads (`test_sar_exporter.py`).
  - **PDF Rendering (`fpdf2`):** `_pdf_safe_text()` (L529–561) normalizes Unicode symbols (`→`, `≤`, `≥`, `—`, `–`, `…`, NBSP) to Latin-1 equivalents and wraps unbroken tokens `> 60` chars (like 91-char PaySim `record_id`s) so `multi_cell()` never throws `FPDFException`, verified by PyMuPDF text extraction in unit tests and live API export (`7,186` bytes `%PDF-1.3`).
- **Academic SAR Prototype vs Legally Compliant Regulatory SAR (`VERIFIED` Distinction):**
  - Suitable as a **research investigative decision-support prototype**, **NOT** a statutory regulatory FinCEN SAR (Form 111) or EU FIU goAML submission. Specifically, it lacks: (a) statutory subject PII/KYC identifiers (SSN/TIN, passport, incorporation jurisdiction, IP/device, beneficial owner registry—explicitly absent from PaySim/Elliptic), (b) FinCEN BSA E-Filing XML/goAML schema compliance & regulator filing workflow state machine, (c) multi-account aggregated case consolidation across an investigation period/instrument type, and (d) immutable compliance-officer legal sign-off lock/cryptographic signature preventing post-filing alteration (`PATCH /disposition` allows overwriting existing disposition/notes on `investigations` while appending only a delta row to `audit_logs`, `repositories.py` L807–830).

---

## 12. Backend and Frontend Audit

### 12.1 FastAPI Backend (`backend/src/api/` & `backend/src/storage/`)
All **19 routes** under `/api/v1` (verified via `test_openapi_schema_valid_and_complete` in `tests/integration/test_api_endpoints.py` L399–426) were inspected:

| Capability | Status | File & Line Evidence | Technical Assessment & Gaps |
| :--- | :--- | :--- | :--- |
| **Auth / API Key Guard** | `PARTIALLY VERIFIED` | `api/dependencies.py` (`verify_optional_api_key`, L36–53); all routers except `health.py` apply `dependencies=[Depends(verify_optional_api_key)]`. | Uses constant-time `secrets.compare_digest()`. **Operational gap:** When `API_AUTH_KEY` is blank/unset (as verified in `.env.example` L66 and live `.env` lacking `API_AUTH_KEY`), **every operational route—including `POST /ingest`, `POST /investigations/.../run`, and `PATCH /disposition`—allows unauthenticated access**. |
| **CORS Configuration** | `VERIFIED` | `api/main.py` L105–112; `core/config.py` L84, L120–122; `docker-compose.yml` L112. | Explicit origin allowlist (`localhost:5173`, `127.0.0.1:5173`, extended with `:3000` in Compose). Exposes `X-Request-ID` & `Content-Disposition`. **Caveat:** `allow_credentials=True` alongside `allow_methods=["*"]` & `allow_headers=["*"]` is permissive for production, though origins are enumerated (no wildcard `*`). |
| **RFC 7807 Error Handling** | `VERIFIED` | `api/main.py` (`_problem_response`, L55–76; handlers L123–219). | Unifies `StarletteHTTPException`, `RequestValidationError`, `ConfigurationError` (`400`), `DatasetIntegrityError` (`422`), `OntologyIsolationError` (`400`), `DataLeakageError` (`403`), `GroundTruthIsolationError` (`403`), `ProviderConfigError` (`503`), and generic `500`s into `application/problem+json` without stack traces. |
| **Pagination** | `VERIFIED` | `routers/alerts.py` L31–32 (`page >= 1`, `page_size <= 200`); `investigations.py` L52–53; `reports.py` L89–90; `repositories.py` L759–777. | Enforces upper bounds cleanly. **Scalability note:** Uses SQL `LIMIT ? OFFSET ?` over `scored_records` (`430,868` rows) rather than keyset/seek pagination. |
| **SSE Streaming** | `PARTIALLY VERIFIED` | `routers/investigations.py` (`stream_investigation`, L108–161). | Terminates cleanly after `done` (`Cache-Control: no-cache`, `X-Accel-Buffering: no`, Nginx `proxy_buffering off`). **Critical design limit:** Not live concurrent streaming of active LangGraph nodes; **POST `/run` executes synchronously first**, and `/stream` replays completed SQLite `traces` sequentially. |
| **Operational Label Isolation** | `VERIFIED` | `routers/evaluation.py` L37–41; `repositories.py` `ScoreRepository` L366–370; live `GET /evaluation/labels/paysim/x` -> `403`. | Strictly gated by `ENABLE_EVALUATION_LABEL_ENDPOINT=false` and enforced by static AST import checks across API and reporting modules. |
| **Request ID Tracking** | `VERIFIED` | `api/main.py` (`attach_request_id`, L114–121, `_SAFE_REQ_ID_RE`, L42). | Validates incoming `X-Request-ID` against `^[A-Za-z0-9_\-]{1,64}$` (preventing header injection) or issues UUID hex, echoing on both normal and RFC 7807 error responses. |
| **DB Transaction & State Handling** | `PARTIALLY VERIFIED` | `storage/sqlite_db.py` (`connect_sqlite`, `sqlite_session`, L102–125); `routers/datasets.py` L131–159. | WAL mode (`PRAGMA busy_timeout=5000`, `foreign_keys=ON`) with explicit commit/rollback per session. **Two gaps:** (a) `_run_ingest_job` stores job tracking in **in-memory `app.state.ingest_jobs = {}`**, breaking multi-worker deployments; (b) `data/db/aml_ops.db` sits at **3.92 GB** because 430k `shap_summary_json` blobs + 6.56M `evaluation_labels` rows share a single local SQLite file. |

### 12.2 React + TypeScript Frontend (`frontend/src/`)
Inspecting all 7 pages (`OverviewPage`, `AlertsPage`, `CaseWorkbenchPage`, `PatternsPage`, `ModelsPage`, `InvestigationsPage`, `ReportsPage`) and core components (`client.ts`, `GraphExplorer.tsx`, `ShapWaterfallChart.tsx`, `FeatureGroupBreakdown.tsx`, `AgentTimeline.tsx`, `EvidenceGroundingBadge.tsx`, `DispositionPanel.tsx`, `SarExportButtons.tsx`, `AmlContext.tsx`, `ErrorAlert.tsx`):

- **Real API Integration & Zero Fake Data (`VERIFIED`):** All 7 pages fetch directly via TanStack Query (`client.ts` L122–416); zero hardcoded fake telemetry arrays, mock metrics, or dummy charts exist. Loading (`LoadingState`), empty (`EmptyState`), and RFC 7807 `ProblemDetail` (`ErrorAlert` displaying HTTP code + `X-Request-ID`) states are handled consistently.
- **Cytoscape Graph Rendering (`VERIFIED`):** `GraphExplorer.tsx` (L94–158) builds ontology-isolated elements (`buildPaySimElements` / `buildEllipticElements`) with distinct layouts (`cose`, `breadthfirst`, `concentric`), click-to-inspect entity details, `EvidenceReference` focus navigation, and pattern-hit highlighting. Uses `headless: isJsdom` fallback under Vitest/jsdom cleanly.
- **Alert Filtering, SSE Stream & SAR Export (`VERIFIED`):** `AlertsPage.tsx` drives server-side pagination/sorting (`split`, `risk_tier`, `min_score`, `sort_by`, `sort_order`). `CaseWorkbenchPage.tsx` calls `POST /investigations/{dataset}/{id}/run` then consumes `GET /stream` via `fetch()` `ReadableStream` chunk parser (`client.ts` L284–346) updating `AgentTimeline`. `SarExportButtons.tsx` downloads JSON/HTML/PDF blobs using `Content-Disposition`.
- **Two Concrete Frontend Accuracy Defects (`FAILED` minor UI bugs):**
  1. **Misleading `Brier = 0` for Non-Probabilistic Models (`ModelsPage.tsx` L85 & L188):** `comparisonData` maps missing `test_brier_score` (`null`/`undefined` on `rule_baseline` and `isolation_forest`) to **`0`**, making uncalibrated non-probabilistic models visually look like perfect `0.00` Brier scores on the "lower is better" chart.
  2. **Misleading Random Forest SHAP Copy & Top-K Group Mismatch (`ModelsPage.tsx` L369; `FeatureGroupBreakdown.tsx` L26–52):** `ModelsPage.tsx` states `"Global TreeSHAP summary applies to tree-based models (XGBoost / Random Forest)"`, even though `trainer.py` L601 persists `global_shap=None` for Random Forest. Separately, `FeatureGroupBreakdown.tsx` charts Top-10 `|SHAP|` proportions while showing all-feature `graphContributionRatio` in its subtitle (its tooltip correctly says `"Top-K |SHAP| Share"`, mitigating ambiguity somewhat).

---

## 13. Security Audit

*(Per audit rules, zero `.env` secret values are disclosed.)*

| Security Control | Status | Inspected Evidence | Findings & Residual Risks |
| :--- | :--- | :--- | :--- |
| **Secrets Management** | `VERIFIED` | `.gitignore` L2–4; `.env.example`; `core/config.py` (`SecretStr`, L58, L74, L85); `.env` key scan. | Zero hardcoded secrets found in codebase, Dockerfiles, or Git config template. `.env` is gitignored (`SecretStr` wraps Neo4j/OpenAI/API passwords). |
| **Docker Non-Root Execution** | `PARTIALLY VERIFIED` | `docker/api.Dockerfile` L25–32 (`USER amluser`, UID `10001`); `docker/frontend.Dockerfile` L16–26 (`nginx:1.27-alpine`). | `aml-api` runs strictly as non-root `amluser`. However, **`aml-frontend` lacks a non-root `USER` directive** (Nginx master runs as root on port 80 inside the container, workers drop privileges). |
| **API Exposure & Authentication** | `PARTIALLY VERIFIED` | `docker-compose.yml` L82–83, L111; `api/dependencies.py` L36–53; live `.env` keys check. | Port `8000` (API) and `7474/7687` (Neo4j) are published to host `0.0.0.0`. **`API_AUTH_KEY` is NOT set in `.env`**, meaning `verify_optional_api_key` defaults to **open anonymous access** across `/alerts`, `/analyze`, `/datasets/ingest`, `/investigations/run`, `/disposition`, and `/reports`. |
| **Input Validation & Path Safety** | `VERIFIED` | `StrictBaseModel(extra="forbid")` (`contracts.py` L114–117); `_SAFE_ID_RE` (`investigations.py` L41, `reports.py` L39); `_SAFE_RUN_ID_RE` (`models.py` L24). | Strict validation rejects invalid enum/range parameters (`422`), prevents header/filename traversal (`..`, `%3B`, `$`), and `verifier.resolve_evidence_path()` blocks dunder/parent path escapes cleanly (zero `eval()`). |
| **XSS Protection** | `VERIFIED` | `reporting/sar_exporter.py` L32 (`Environment(autoescape=select_autoescape(..., default=True))`); React JSX escaping. | `render_sar_html` escapes `<script>` injections cleanly (verified by `test_sar_exporter.py`). No `dangerouslySetInnerHTML` in React frontend. |
| **CORS** | `VERIFIED` | `api/main.py` L105–112; `docker-compose.yml` L112. | Origin-restricted; `API_CORS_ORIGINS` is currently absent from `.env` so local `Settings` defaults to `:5173` while Compose injects `:3000` + `:5173`. |
| **Sensitive Dataset Fields** | `VERIFIED` | `labels_metadata.parquet`, `evaluation_labels` table, AST guard, `/evaluation/labels` (`403`). | Operational schemas omit all ground-truth labels cleanly. **Note:** `ENABLE_EVALUATION_LABEL_ENDPOINT` should remain `false` in any non-audit deployment. |
| **Dependency Vulnerabilities** | `NOT VERIFIED` | `.venv` package versions checked via `importlib.metadata`; `npm audit` attempt. | Installed Python stack includes `fastapi 0.165.1`, `starlette 1.10.0`, `pydantic 2.14.4`, `xgboost 2.1.4`, `scikit-learn 1.9.1`, `shap 0.54.1`, `langgraph 0.6.11`, `mlflow 2.22.5`, `neo4j 5.28.8`, `fpdf2 2.9.0`, `jinja2 3.1.6`, `pyarrow 19.0.1`, `uvicorn 0.55.0`. Neither `pip-audit` nor `safety` is installed in `.venv`, and `npm --prefix frontend audit` failed offline (`ENOTFOUND registry.npmjs.org`). CVE scan completeness is **NOT VERIFIED**. |

---

## 14. MLOps and Reproducibility Audit

- **Docker Compose & Persistence (`VERIFIED`):** `docker-compose.yml` orchestrates `neo4j:5.26-community` (named volumes `neo4j_data`, `neo4j_logs`, `neo4j_import` + Cypher healthcheck), `api` (bind-mounts `./data:/app/data` and `./config:/app/config:ro`), `frontend` (Nginx multi-stage Vite build), and optional `mlflow` (`profiles: ["mlops"]`, currently inactive). Compose overrides `NEO4J_URI=bolt://neo4j:7687` cleanly so containers do not hit `.env`'s `localhost:7687`.
- **Dataset Acquisition & SHA-256 Integrity (`VERIFIED` with operational caveat):** `scripts/acquire_datasets.py` + `datasets/acquisition.py` validate schemas cleanly and compute SHA-256 digests logged in `datasets_registry` and `ingest_manifest.json`. **Caveat:** Because `PAYSIM_EXPECTED_SHA256` and `ELLIPTIC_*_EXPECTED_SHA256` were left empty in `.env`, all manifests record **`checksum_verified: false`** (integrity digests were computed and recorded, not pinned against an external trusted reference hash).
- **Training Reproducibility & MLflow Tracking (`PARTIALLY VERIFIED`):** Seeds are pinned (`random_seed: 42`), hyperparameters are partly in `config/models.yaml` (except RF hardcoded in `baselines.py`), and MLflow logs params/metrics/artifacts into `data/db/mlflow.db` (`3` experiments). **Minor clutter flaw:** Repeated `run_training.py` executions created duplicate PaySim artifact directories (`19` bundles total instead of `13`), and **MLflow Model Registry** (`register_model` / stage transitions) is NOT used—inference uses local `latest_{track}.json` pointer JSON files (`trainer.py` L318–332).
- **Batch Scoring & Evaluation CLI (`VERIFIED`):** `scripts/run_batch_scoring.py` populated `430,868` `val+test` records into `scored_records`. `scripts/run_evaluation.py` reliably regenerates CSV tables, PNG curves, and `docs/evaluation_report.md` from saved metadata (`docs/` matches on-disk JSONs!). **Methodological flaw:** `_run_agent_faithfulness_audit` (`run_evaluation.py` L374–379) queries `page=1, page_size=50` ordered by `risk_score DESC`, so **all 50 audited cases had `risk_score=100.0` (`CRITICAL`)** and ran deterministic mode only.
- **Notebooks (`PARTIALLY VERIFIED`):** Both `notebooks/paysim_eda.ipynb` and `notebooks/elliptic_eda.ipynb` contain executed outputs from `2026-12-04T23:43Z`, **but those cached outputs reflect `[SYNTHETIC FIXTURE MODE]` (`120` PaySim rows, `90` Elliptic nodes)** before real Kaggle CSVs were placed on `2026-12-06`.
- **Clean-Environment Reproducibility Verdict (`VERIFIED` for pipeline, `PARTIALLY VERIFIED` end-to-end without Kaggle creds):** Another developer can cleanly reproduce Docker startup, synthetic fixture generation, full pytest (`82` tests), Vitest (`8` tests), and deterministic agent/SAR execution from `README.md`. Reproducing the `[REAL DATASET EVALUATION]` table additionally requires manual Kaggle placement (~1.2 GB raw CSVs) and multi-minute feature/training compute (creating ~3.92 GB SQLite + Parquet storage), and reproducing LLM-mode inference requires external Ollama/OpenAI setup.

---

## 15. Test Results

*(Every result below explicitly separates execution during this audit from source inspection and prior documentation.)*

| Suite / Check | Classification | Command / Method | Outcome & Exact Scope | Caveats / Notes |
| :--- | :--- | :--- | :--- | :--- |
| **Backend Unit Suite** | **`[Executed during this audit]`** (Sandboxed) | `.\.venv\Scripts\python.exe -m pytest tests/unit -v` | **`74 passed, 3 warnings in 21.76s`** | Pure `tmp_path` isolation; uses synthetic fixtures & **`httpx.MockTransport` mocks** for Ollama/OpenAI adapters. |
| **Full Backend Test Suite (Unit + Integration)** | **`[Executed during this audit]`** (Outside sandbox for `TestClient` loopback socket) | `.\.venv\Scripts\python.exe -m pytest -v` (`BypassSandbox: true`) | **`82 passed, 4 warnings in 362.56s (0:06:02)`** | All 74 unit + 8 integration tests (`test_api_endpoints.py` [3], `test_ingestion_pipeline.py` [2], `test_investigation_pipeline.py` [1], `test_pipeline_e2e_fixtures.py` [1], `test_pipeline_e2e_phase04.py` [1]). *Note:* Inside Windows sandbox, `test_api_endpoints.py` hung indefinitely on `TestClient`/`anyio` loopback socketpair creation (`>2m` stall). |
| **TypeScript Type Check** | **`[Executed during this audit]`** | `Set-Location frontend; npm.cmd exec -- tsc --noEmit` | **Exit `0` (zero TS errors)** | Verified clean strict-mode compilation across all 7 pages and components. *(Note: running `--prefix frontend` without changing dir prints help text and exits 1.)* |
| **Frontend Vitest Suite** | **`[Executed during this audit]`** | `npm.cmd --prefix frontend test` | **`1 test file (src/test/dashboard.test.tsx): 8 passed in 15.37s`** | Runs in `jsdom` with **mocked `global.fetch`** and `Cytoscape headless: true`. No real browser Playwright/Cypress UI E2E tests exist. |
| **Docker Compose Health** | **`[Executed during this audit]`** (`BypassSandbox: true`) | `docker compose ps` | **`aml-neo4j` (Up 45h, healthy), `aml-api` (Up 27m, healthy), `aml-frontend` (Up 27m, healthy)** | `mlflow` service (`mlops` profile) intentionally not running; MLflow uses file-mounted SQLite inside `aml-api`. |
| **Live API & SAR Export GET Checks** | **`[Executed during this audit]`** (`BypassSandbox: true`) | Python `urllib` HTTP GETs vs `http://127.0.0.1:3000` | `/` -> `200` HTML; `/health` -> `200` (`sqlite/mlflow/neo4j` all `healthy`); `/datasets` -> `200`; `/models` -> `200` (`19` runs); `/alerts?dataset_id=paysim&page_size=2` -> `200` (`total=347,903`); `/evaluation/labels/paysim/x` -> `403` RFC 7807; `/reports` -> `200` (`total=3`); `/reports/{id}/export?format=json\|html\|pdf` -> ALL `200` (`23,372 B`, `16,205 B`, `7,186 B %PDF-1.3`) | Read-only GET checks only (to preserve existing SQLite data per Audit Rule 4). Live `POST /investigations/.../run` and `PATCH /disposition` were verified via `TestClient` integration tests rather than mutating live `aml_ops.db`. |
| **Live Neo4j Ontology Counts** | **`[Executed during this audit]`** (`BypassSandbox: true`) | `query_ontology_counts(neo)` | `paysim_accounts=778,857`, `paysim_transfers=469,310`, `elliptic_txs=203,769`, `elliptic_flows=234,355`, `cross_ontology_bridges=0` | Confirms real-dataset ingestion and zero cross-ontology bridging in Neo4j. |
| **Production Frontend Bundle Build** | **`[Verified by source inspection]`** / Live container asset | Live `GET /` serves compiled bundle `/assets/index-hSd_5Zys.js` from `docker/frontend.Dockerfile` | Compiled container bundle active on `:3000`; host `npm run build` skipped to avoid mutating `frontend/dist/`. | Build steps confirmed inside `docker/frontend.Dockerfile` L1–15. |
| **Agent Faithfulness & Real-Dataset Metrics** | **`[Previously documented]` + Cross-verified against disk JSON/CSV** | `docs/evaluation_report.md`, `data/artifacts/models/*/metadata.json`, `agent_faithfulness_audit.csv` | `50/50` (`100%`) verifier pass rate (mean `28.64 ms`, P95 `40.74 ms`); PaySim XGB pre-tx PR-AUC `0.9929`; Elliptic XGB full-causal PR-AUC `0.7569`. | Audit sampled strictly top-25 `CRITICAL` (`risk_score=100.0`) rows per dataset in `deterministic` mode only. |
| **Static Linter & Vulnerability Audits** | **`FAILED` / `NOT VERIFIED` (Tools/Network Unavailable)** | `ruff check`, `pip-audit`, `npm audit` | `ruff` and `pip-audit`/`safety` not installed in `.venv`; `npm audit` failed offline (`ENOTFOUND registry.npmjs.org`). | Cannot certify clean CVE scan or zero lint warnings. |

---

## 16. Answers to All 20 Questions

**Q1. Does the actual implementation match the documented project architecture?**  
Mostly yes (`~85–90%`), with three important divergences between `README.md`/`docs/` and actual runtime code: (1) Neo4j is only written during ingestion and pinged on `/health`, whereas `docs/architecture_and_design.md` shows `ADAPTER <--> NEO4J`; runtime subgraph/pattern/ML extraction actually reads Parquet via PyArrow and Pandas/NetworkX. (2) SSE streaming (`investigations.py` L108–161) replays completed SQLite traces after synchronous `POST /run` finishes rather than streaming live async LangGraph execution. (3) Default agent runs rely entirely on deterministic rule payloads (`DeterministicLLMProvider`) rather than invoking live LLM reasoning.

**Q2. Is this genuinely a Graph Analytics project or mainly a tabular ML project with graph visualization?**  
In quantitative predictive modeling, **mainly tabular + domain-engineered gradient boosting enriched with graph-derived visual/investigative overlays**, with genuine NetworkX graph analytics on Elliptic feature extraction (`elliptic_features.py` PageRank/HITS/clustering/k-core/ego stats) and vectorized causal graph CSR windows on PaySim (`paysim_features.py`). Empirically on real datasets (`global_shap.json`), explicit `GRAPH_TOPOLOGY` features contribute only **`3.20%` of `|SHAP|`** on PaySim and **`2.88%`** on Elliptic, and `tabular_only`/`tabular_paper` XGBoost slightly beat `full_causal` XGBoost on Test PR-AUC (`0.9948` vs `0.9929` PaySim; `0.7621` vs `0.7569` Elliptic). Its graph identity shines primarily in **investigative subgraphs, deterministic motif heuristics, and UI triage**, not ML accuracy lift.

**Q3. Are the six AML patterns implemented correctly?**  
They are cleanly coded and bounded (`pattern_detector.py`), **but only as simplified deterministic local heuristics** (`<= 1` finding per motif inside `<= 150`-node subgraphs) rather than nuanced production AML detectors. Key flaws: (a) `CIRCULAR_TRANSACTIONS` does not check chronological monotonic ordering in PaySim and is structurally vacuous on Bitcoin UTXO DAGs in Elliptic; (b) `SMURFING_STRUCTURING` uses `<= 10000` ceiling without structuring-band proximity filtering; (c) `RAPID_TRANSFERS` on PaySim ignores in/out amount matching, and on Elliptic conflates node degree `>= 3` inside the same 2-week step with "rapid velocity"; (d) zero distinction between criminals and high-degree benign merchants/exchanges.

**Q4. Is the Multi-Agent System genuinely implemented with LangGraph?**  
**Yes.** `backend/src/agents/graph.py` L38–64 genuinely builds and compiles a LangGraph `StateGraph(InvestigationState)` with `MemorySaver`, `START` parallel fan-out into `triage_agent` and `explainability_agent`, fan-in join into `compliance_agent`, transition to `supervisor_narrator_agent`, and `add_conditional_edges` routing back once on failed verification (`retry_count < 1`).

**Q5. Are the four agents sufficiently independent and specialized?**  
Partially. Agents 1 (`triage_agent`: graph topology & patterns) and 2 (`explainability_agent`: TreeSHAP & anonymization safeguards) genuinely execute in parallel with distinct inputs/schemas (`TriageFindings`, `ExplainabilityReport`). However, Agent 3 (`compliance_agent`) in deterministic mode explicitly discards Agents 1 & 2 (`del triage_findings, explainability_report`, line 49) and recomputes from raw state, and Agent 4 (`supervisor_narrator_agent`) deterministically re-compiles canonical templates (`compile_closed_world_report`) before verification. When `LLM_PROVIDER=deterministic`, they act more like a 4-stage modular deterministic workflow hosted in LangGraph than four autonomous reasoning agents.

**Q6. Is the anti-hallucination mechanism technically credible?**  
**Yes for preventing invented numbers/entities in the 3 core report sections, with significant caveats regarding reasoning scope.** `verifier.py` enforces an allowlisted `PREDICATE_REGISTRY`, safe non-`eval` dotted-path traversal (`ENTITY_PATH_MISMATCH`), `1e-4` numeric tolerance, contradiction detection, ground-truth/qualitative blocklists, independent typology/disposition checks, and exact sentence-to-claim bindings (`UNGROUNDED_NARRATIVE_ASSERTION`). However: (a) strict canonical-template string equality prevents natural-language synthesis in LLM mode; (b) `benign_alternatives` and `limitations` only face keyword blocklisting rather than proposition binding; (c) `"NO_TYPOLOGY_MATCH"` skips checking false omissions.

**Q7. Is there any data leakage in PaySim or Elliptic?**  
No target leakage or future temporal leakage was found in feature engineering, splitting, calibration, or operational serving (`test_temporal_leakage.py`, `calibration.py`, AST guards). However, two **dataset/problem-formulation caveats** remain: (a) In **PaySim**, pre-transaction balance state alone (`oldbalanceOrg` vs `amount`) encodes simulator rules so strongly that `tabular_only` hits `0.9948` PR-AUC—a synthetic-simulator artifact; (b) In **Elliptic**, `feat_95..166` and `G_{<=t}` centrality features include **same-timestep (`time_step == t`) peers**, which is leak-free strictly under **end-of-timestep batch scoring** (explicitly documented), not real-time scoring. Also validation data is shared across early stopping, calibrator fitting, and threshold tuning.

**Q8. Are the reported ML metrics scientifically reliable?**  
**Computationally genuine, yes—every metric in `docs/evaluation_report.md` matches persisted real-dataset `metadata.json` and `mlflow.db` / CSVs verbatim**, with proper chronological splits and zero test leakage. **Scientifically**, however, two caveats apply: (a) PaySim's `0.9929–0.9994` PR-AUC reflects synthetic simulator separability rather than real financial crime difficulty; (b) Baseline models (`LogReg`, `RF`, `IsoForest`) were not run across every feature track, RF ignored `models.yaml` hyperparameters, and validation metrics are slightly optimistic due to reusing `val` across early stopping + isotonic fit + F1 thresholding (while test metrics suffer strong post-step-42 drift on Elliptic, which is honestly reported!).

**Q9. Does TreeSHAP provide genuine explanations of the predictions?**  
**Yes.** `shap_engine.py` uses exact `tree_path_dependent` `TreeExplainer` and enforces mathematical log-odds additivity (`max_additivity_error < 1e-4`; real runs `<= 8.44e-6`), properly distinguishing anonymized Elliptic features `feat_2..166` without inventing financial labels. The sole technical nuance is that TreeSHAP explains **uncalibrated raw XGBoost log-odds margins** (shifted by `scale_pos_weight`), not post-isotonic calibrated probabilities or `[0, 100]` scores, and `global_shap` summarizes only the first `500` chronological test samples.

**Q10. Is the Neo4j implementation meaningful and necessary?**  
**Schema-clean and meaningfully isolated during ingestion (`778k` PaySim accounts, `203k` Elliptic txs, `0` bridges), but architecturally unnecessary for the current runtime.** All runtime inference, subgraph extraction, pattern detection, and API reads work identically with `--skip-neo4j` because they query Parquet splits directly. Neo4j is currently used only for ingestion persistence, `/health`, and Cypher exploration outside the FastAPI/React app.

**Q11. Is NetworkX actually used?**  
**Yes, selectively (`VERIFIED`), though less broadly than docs imply.** NetworkX (`nx.DiGraph` / `nx.Graph`) computes genuine graph centrality/structural metrics for Elliptic features (`elliptic_features.py`: PageRank, HITS, clustering, k-core, neighbor means, bounded 2-hop ego stats) and Elliptic runtime subgraph `local_pagerank` (`networkx_builder.py` L278–292). Conversely, PaySim causal features (NumPy CSR), PaySim k-hop BFS (`networkx_builder.py`), and all 6 motif detectors (`pattern_detector.py`) do **not** use NetworkX.

**Q12. Is the SAR reporting system reliable as an academic prototype?**  
**Yes—strongly above average as an academic prototype.** `sar_exporter.py` cleanly separates quantitative evidence from AI narrative across 12 well-defined sections, renders JSON, XSS-safe Jinja2 HTML, and pure-Python `fpdf2` PDFs handling 91-char PaySim IDs and Unicode safely, tracks analyst review completeness honestly, and attaches mandatory non-proof disclaimers. It is explicitly **not** a legally compliant FinCEN Form 111 / goAML statutory filing system (missing KYC/PII, regulatory schemas, multi-event case aggregation, and legal immutability locks).

**Q13. Is the complete system reproducible?**  
**Offline and containerized pipeline: `VERIFIED` and highly reproducible** (`seed=42`, Pydantic Settings, `.env.example`, deterministic fixture generator, full 82-test backend + 8-test frontend suites, Docker Compose stack). Full real-dataset metrics require manually placing Kaggle CSVs (~1.2 GB) and pinning optional SHA-256 hashes (currently `checksum_verified: false`), while non-deterministic LLM runs depend on external Ollama/OpenAI instances.

**Q14. What are the five most important technical weaknesses?**  
(1) Neo4j runtime disconnect (ingested at ETL time, bypassed by Parquet/Python during all API queries); (2) Limited incremental ML value of graph features on real benchmarks (`tabular_only` / `tabular_paper` XGBoost beat `full_causal`, and Elliptic cross-step edges are `0`); (3) Default `deterministic` agent pipeline pre-computes `grounded_candidate` payloads and SSE replays SQLite post-hoc, meaning LLM reasoning isn't exercised by default or verified live; (4) Heuristic pattern detector lacks flow-conservation, chronological cycle validation (PaySim cycles / Elliptic DAG contradiction), and benign-hub suppression; (5) Security/ops rough edges: `API_AUTH_KEY` unset by default, `aml_ops.db` at `3.92 GB` SQLite, and duplicate artifact runs + `Brier=0` chart bug in `ModelsPage.tsx`.

**Q15. What are the five strongest contributions?**  
(1) Rigorous causal anti-leakage engineering (PaySim `< t` CSR binary search, `paysim_pre_tx_causal` ablation stripping `newbalance*`, `"unknown"` preservation without `"licit"` relabeling, AST/schema ground-truth isolation returning `403`); (2) Strict dual-ontology isolation (`PaySimAccountGraphPayload` vs `EllipticTxGraphPayload`) verified across Pydantic, Neo4j, XAI, and Cytoscape; (3) Closed-world typed proposition + entity-path binding verifier (`verifier.py`) eliminating fabricated numbers/entities/label leaks in core narrative sections; (4) Complete real-dataset execution (`6.36M` PaySim + `203k` Elliptic) cleanly exposing realistic concept drift at Elliptic step 43 and `isFlaggedFraud` baseline failure (`0.0171` PR-AUC); (5) End-to-end Dockerized FastAPI (RFC 7807) + React/Cytoscape/Recharts + tested 12-section SAR exporter.

**Q16. What could a Master's thesis jury criticize?**  
(a) Why claim a "Neo4j Graph Analytics + Multi-Agent LLM" system if Neo4j isn't queried at inference time and `LLM_PROVIDER=deterministic` uses zero neural language generation? (b) Why did explicit graph features (`full_causal`) not beat `tabular_paper` XGBoost on Elliptic (`0.7569` vs `0.7621`) or `tabular_only` on PaySim (`0.9929` vs `0.9948`)? (c) Why test `agent_faithfulness_audit` on only 50 `risk_score=100` deterministic cases instead of evaluating live Ollama/OpenAI models? (d) Why run deterministic DFS rules for Elliptic `CIRCULAR_TRANSACTIONS` when Bitcoin UTXO dependency graphs are DAGs? (e) Why skip GNN / Temporal Graph Network (TGN) / structural-embedding comparisons when framing graph-based AML?

**Q17. What questions might a professor ask during the defense?**  
See Section 20 below for 8 high-probability defense questions and rigorous, honest answers grounded in code and numbers.

**Q18. What should be improved before final academic submission?**  
See Section 21 Prioritized Improvement Roadmap (top items: fix `ModelsPage` Brier=0 & model deduplication, enforce PaySim chronological cycle constraint / drop vacuous Elliptic cycles, fix `verifier.py` `NO_TYPOLOGY_MATCH` loophole, run at least one live small-sample Ollama evaluation comparing raw LLM vs closed-world verifier rejection rates, either route `/graph` & `/patterns` through Neo4j Cypher or align architecture docs honestly with Parquet/NetworkX runtime, and stratify agent audit across risk tiers).

**Q19. Is the project sufficiently advanced for a Master's-level AI and Data Science project?**  
**Yes.** Integrating two distinct real-world datasets at full scale (`6.36M` + `203k`), mathematical temporal anti-leakage (`CSR`), validation-calibrated imbalanced ML + MLflow, exact TreeSHAP with additivity proofs, formal closed-world verification in LangGraph, and a full Dockerized FastAPI/React/Neo4j/SAR stack substantially exceeds standard Master's project baselines—provided documentation and oral framing candidly acknowledge its heuristic pattern limits, deterministic default agents, and real empirical ablation results.

**Q20. What is your final evaluation, with a score out of 10, supported by evidence?**  
**8.2 / 10 (Strong Master's Project — High Engineering & Anti-Leakage Rigor, Moderate Empirical Graph/LLM Depth; exact weighted mean `8.205`).** See Section 22 for the weighted rubric breakdown.

---

## 17. Critical Findings and Evidence

| ID | Severity | Classification | File / Symbol / Line(s) | Empirical Finding & Technical Impact |
| :--- | :--- | :--- | :--- | :--- |
| **CF-01** | High | `FAILED` (Doc vs Code Divergence) | `docs/architecture_and_design.md` L73; `paysim_adapter.py` L473; `networkx_builder.py` L328–456; `datasets.py` L57–75 | Docs portray `ADAPTER <--> NEO4J`, yet runtime subgraph/pattern/ML endpoints never query Neo4j and read Parquet splits directly. Neo4j only receives ingestion writes and `/health` pings. |
| **CF-02** | High | `VERIFIED` (Critical Scientific Result) | `data/artifacts/models/*/global_shap.json`; `docs/evaluation_report.md` L20–35 | On full real datasets, `paysim_tabular_only` (`0.9948` PR-AUC) slightly exceeds `paysim_pre_tx_causal` (`0.9929`), and `elliptic_tabular_paper` (`0.7621`) slightly exceeds `elliptic_full_causal` (`0.7569`). Explicit `GRAPH_TOPOLOGY` features contribute `3.20%` (PaySim) and `2.88%` (Elliptic) of `|SHAP|`. |
| **CF-03** | High | `VERIFIED` (Dataset Topology Constraint) | `data/processed/elliptic/ingest_manifest.json`; `features/elliptic_features.py` L169–170 | Real Elliptic has `234,355` intra-step edges and **`0` cross-step edges**, making `tx_cross_step_in_ratio_le_t` identically `0.0` and turning `G_{<=t}` into disconnected step snapshots. |
| **CF-04** | High | `PARTIALLY VERIFIED` (AI Scope Gap) | `agents/nodes/*.py`; `providers/deterministic.py` L29; `nodes/_common.py` L80–103; `scripts/run_evaluation.py` L374–408 | Default `deterministic` mode executes zero LLM inference; `compliance_agent` ignores upstream agent outputs deterministically (`L49`); `50/50` faithfulness audit tested only `risk_score=100.0` `CRITICAL` records in deterministic mode. Live Ollama/OpenAI not executed (`NOT VERIFIED`). |
| **CF-05** | Medium | `FAILED` (Pattern Algorithm Flaws) | `graph/pattern_detector.py` L200–249, L392–439, L584–641, L794–826 | `CIRCULAR_TRANSACTIONS` skips step monotonicity on PaySim (allowing backward time cycles) and searches cycles on Elliptic UTXO DAGs; PaySim smurfing lacks structuring lower bound and rapid pass-through ignores amount conservation. |
| **CF-06** | Medium | `PARTIALLY VERIFIED` (Verifier Loopholes) | `agents/verifier.py` L872, L932–944 | `verifier.py` ignores `NO_TYPOLOGY_MATCH` false omissions (L872), checks non-core prose (`benign_alternatives`, `limitations_and_uncertainty`) only via 16 regex terms rather than proposition binding (L932–944), and forces canonical templates in core sections. |
| **CF-07** | Medium | `FAILED` (UX / Metric Bug) | `frontend/src/pages/ModelsPage.tsx` L85, L188, L369; `routers/models.py` L27–76; `ml/trainer.py` L601 | `ModelsPage` renders `null` Brier scores (`rule_baseline`, `isolation_forest`) as `0` on "lower is better" Brier chart, mislabels Random Forest as having TreeSHAP UI support (`global_shap=None` in `trainer.py`), and lists 19 duplicate runs without deduplication. |
| **CF-08** | Medium | `PARTIALLY VERIFIED` (SSE & Security) | `api/routers/investigations.py` L108–161; `dependencies.py` L36–53; `docker/frontend.Dockerfile`; `.env` | `/stream` replays completed SQLite traces post-`POST /run` instead of live LangGraph streaming; `API_AUTH_KEY` unset -> open anonymous operational writes in default deploy; `aml-frontend` Nginx runs master as root; `aml_ops.db` grew to `3.92 GB`. |
| **CF-09** | Medium | `PARTIALLY VERIFIED` (Synthetic Test & Notebook Currency) | `scripts/generate_fixtures.py` L55–74; `notebooks/*.ipynb` | Synthetic PaySim fixture separates fraud by disjoint `amount` (`>=45k` vs `<=25k`), hiding subtle leakage or model bugs in CI. Notebooks still hold cached `2026-12-04` synthetic-fixture outputs. |
| **CF-10** | Low | `PARTIALLY VERIFIED` (Baseline Parity & Calibration Optimism) | `ml/trainer.py` L362–400, L708–781; `ml/baselines.py` L102–116 | `LogReg`/`RF`/`IsoForest` omitted from several ablation tracks (`IsoForest` missing on Elliptic); `RF` hardcodes hyperparams instead of reading `models.yaml`; reusing single `val` fold for early stopping + isotonic fit + F1 thresholding makes `val_pr_auc` optimistic (`0.971–0.991` on Elliptic). |

---

## 18. Five Main Strengths

1. **Methodologically Sound Temporal & Target Anti-Leakage Architecture (`VERIFIED`):** Vectorized `step_prior < t` CSR lookup (`paysim_features.py`), explicit ablation separating `newbalance*` simulator leakage (`paysim_pre_tx_causal` vs `paysim_full_record`), retention of `157,205` `unknown` Elliptic transactions inside $G_{\le t}$ without `"licit"` relabeling, AST-enforced `EvaluationLabelRepository` isolation, and validation-only probability calibration (`validate_val_only_fit`).
2. **Strict Dual-Ontology Type & Storage Isolation (`VERIFIED`):** `PaySimAccountGraphPayload` vs `EllipticTxGraphPayload` discriminated Pydantic contracts (`extra="forbid"`), isolated Neo4j constraints/labels verified at `cross_ontology_bridges=0`, dataset-specific Cytoscape encodings, and collision-resistant 91-char PaySim row-digest IDs handling `6.36M` transfers deterministically.
3. **Closed-World Proposition & Entity-Path Verification Gate (`VERIFIED` logic):** Rather than trusting regex or LLM self-reflection, `verifier.py` enforces an allowlisted 25-predicate registry, safe dotted-path traversal verifying entity ownership (`ENTITY_PATH_MISMATCH`), `1e-4` float checks, numeric interval contradiction detection, independent YAML typology recomputation, and strict 1-to-1 `SentenceClaimBinding` enforcement.
4. **Full Kaggle-Scale Execution & Honest Concept Drift Diagnostics (`VERIFIED` artifacts):** Successfully ingested, featured, trained, calibrated, and scored `6,362,620` PaySim transfers and `203,769` Elliptic transactions into SQLite (`430,868` `val+test` scored alerts with precomputed SHAP) and MLflow (`3` experiments), surfaced PaySim's `isFlaggedFraud` baseline failure (`0.0171` PR-AUC), and quantified Elliptic's post-step-42 regime collapse (`0.86` -> `0.025` PR-AUC).
5. **Reproducible Engineering, Test Discipline & Complete SAR Prototype (`VERIFIED`):** Clean Docker Compose stack (`aml-neo4j`, `aml-api`, `aml-frontend` all live healthy), RFC 7807 API errors with `X-Request-ID`, XSS-escaped HTML and wrapped pure-Python `fpdf2` SAR exports preserving missing analyst sign-offs, and `82` backend + `8` frontend Vitest tests passing.

---

## 19. Five Main Weaknesses

1. **Neo4j Runtime Disconnection vs Documented Architecture (`CF-01`):** Neo4j absorbs `778k` PaySim + `203k` Elliptic nodes/edges at ingestion but sits idle during all interactive API scoring, subgraph extraction, and pattern detection calls, which run on Parquet + Python/NetworkX instead.
2. **Negligible / Negative Incremental Graph ML Lift on Real Benchmarks (`CF-02`, `CF-03`):** On both real datasets, `full_causal` XGBoost slightly underperforms `tabular_only`/`tabular_paper` XGBoost on Test PR-AUC, explicit NetworkX features contribute `< 3.3%` of SHAP magnitude, and real Elliptic contains `0` cross-step edges (rendering cross-step features identically `0`).
3. **Rule-Template Default Multi-Agent Execution & Untested Live LLMs (`CF-04`, `CF-06`):** All real-dataset investigations & `50/50` faithfulness tests ran via `DeterministicLLMProvider` (ignoring prompts and validating pre-computed rules). Live Ollama/OpenAI behavior, JSON conformance failure rates, and retry recovery on real cases remain `NOT VERIFIED`.
4. **Over-Permissive Heuristic Graph Pattern Rules (`CF-05`):** The 6 motif detectors return single bounded local matches without flow-conservation checks, chronological cycle constraints on PaySim, or domain false-positive filtering (and test directed cycles on DAG-structured UTXOs in Elliptic).
5. **Security, UI Metric & Storage Hygiene Gaps (`CF-07`, `CF-08`, `CF-10`):** Unset `API_AUTH_KEY` leaves live API endpoints unauthenticated; `ModelsPage.tsx` plots missing Brier scores as `0.00` and misstates RF SHAP support; `run_evaluation.py` faithfulness check tests only `risk_score=100` alerts; `aml_ops.db` grew to `3.92 GB` in local SQLite.

---

## 20. Academic Defense Questions and Suggested Technical Answers

1. **Q: Your thesis highlights Neo4j, NetworkX, and Graph Analytics—why didn't explicit graph features beat XGBoost on `tabular_paper` (`0.7569` vs `0.7621`) or `tabular_only` (`0.9929` vs `0.9948`)?**  
   *Suggested Answer:* Show both `global_shap.json` and `ingest_manifest.json`: in Elliptic, the dataset's native 72 features (`feat_95..166`) already encode 1-hop aggregated neighbor statistics (`37.16%` of `|SHAP|`), and all `234,355` real Elliptic edges occur strictly within single snapshots (`cross_step_edge_count=0`), leaving zero cross-snapshot signal and minor marginal value for unweighted PageRank/k-core (`2.88%` SHAP). In PaySim, synthetic agent rules determine `isFraud` directly from pre-tx balance ratios (`orig_amount_exceeds_oldbalance` = `1.530` SHAP). Thus adding high-dimensional graph covariates slightly triggers earlier early-stopping (`iter 47` vs `187` on PaySim). However, graph structure **dramatically aids linear models (`Elliptic LogReg 0.2095` vs `0.1602`) and human explainability/subgraph triage** (`GraphExplorer` + 6 patterns).

2. **Q: Why is Neo4j deployed if FastAPI endpoints read subgraphs from Parquet rather than Cypher?**  
   *Suggested Answer:* Be transparent: Neo4j enforces isolated property-graph constraints (`:PaySimAccount` vs `:EllipticTx`, verified `0` cross-bridges across ~982k nodes and ~703k edges) for enterprise graph persistence and Cypher exploration, whereas Parquet filter pushdown + NetworkX was chosen on the FastAPI read path for zero-copy local latency, deterministic strict `< t` temporal slicing per step, and self-contained offline testability (`--skip-neo4j`). We acknowledge this as an architectural split that future work should unify behind Neo4j temporal Cypher projections.

3. **Q: If `deterministic_fallback` bypasses the LLM and closed-world verification forces canonical templates, what does LangGraph + `verifier.py` actually prove scientifically?**  
   *Suggested Answer:* It proves an architectural safety guarantee—**strict structural separation of quantitative computation from natural-language orchestration**, paired with a formal verification gate that catches entity-path swaps, wrong rule strengths, fabricated typology matches, ground-truth leakage, and prose hallucinations (demonstrated via negative adversarial unit tests on mocked Ollama/OpenAI HTTP transports). The trade-off is high precision and zero hallucination in core sections at the cost of narrative rigidity.

4. **Q: What caused XGBoost Test PR-AUC on Elliptic to collapse from `0.985` (step 35) and `0.861` (step 42) down to `0.006–0.114` on steps `43..49`?**  
   *Suggested Answer:* Point to `elliptic_per_step_drift.csv`: steps `43..49` capture the real-world darknet market closure regime shift where transaction volume/prevalence shifts sharply (`pos_rate` drops from `11.1%` at step 42 to `1.5%`/`0.4%`/`0.28%` at steps 44–46) and tree splits conditioned on historical time step (`feat_1` in top-3 `local_only` SHAP) plus stationary feature distributions fail to generalize without continual retraining or domain adaptation.

5. **Q: Isn't PaySim `0.9929` PR-AUC after dropping `newbalanceOrig` suspiciously high? Did you miss temporal leakage?**  
   *Suggested Answer:* Cite `test_temporal_leakage.py` (proving identical predictions under future/same-step mutations) and `global_shap.json`: no temporal leakage occurred. Instead, PaySim's simulator creates `TRANSFER`/`CASH_OUT` frauds whose `amount` equals or exceeds `oldbalanceOrg` (`orig_amount_exceeds_oldbalance` + `orig_balance_drain_ratio` sum to `2.373` mean `|SHAP|`), an inherent simulator artifact that also explains why Random Forest hits `0.9988`.

6. **Q: Why does `pattern_detector.py` check `CIRCULAR_TRANSACTIONS` on Elliptic if Bitcoin UTXO graphs are DAGs?**  
   *Suggested Answer:* Acknowledge candidly that true UTXO spending graphs are acyclic DAGs, so directed cycles should not appear in clean UTXO data; retaining the unified 6-pattern interface across both adapters caught structural symmetry across schema tests while highlighting why future domain-specific Elliptic detectors should replace `CIRCULAR_TRANSACTIONS` with **peeling-chain splitting ratios** or **coin-mixing CoinJoin motifs**.

7. **Q: Why wasn't a Graph Neural Network (GCN / GraphSAGE / GAT / TGN) benchmarked alongside XGBoost?**  
   *Suggested Answer:* Prioritize tabular gradient boosting with exact `TreeExplainer` log-odds additivity verification (`< 1e-4` mathematical guarantee) plus causal graph features (`Weber et al.` showed RF/XGBoost outperformed vanilla GCN on Elliptic without careful regularization) so every operational alert has fast, auditable feature attributions for compliant human-in-the-loop SAR triage. Adding TGN/GraphSAGE is the top empirical research extension in Section 21.

8. **Q: Could an analyst deploy this SAR exporter in a bank tomorrow?**  
   *Suggested Answer:* No—and Section 12 explicitly prohibits claiming that. It is an investigative triage prototype; production regulatory deployment requires FinCEN Form 111 / goAML XML mapping, PII/KYC customer entity resolution, multi-account case aggregation, mandatory `X-API-Key`/OAuth2 RBAC enforcement, WORM/immutable disposition locking, and formal model validation governance (SR 11-7).

---

## 21. Prioritized Improvement Roadmap

| Priority | Action Item | Files Affected | Expected Technical / Academic Gain |
| :--- | :--- | :--- | :--- |
| **P0 (Critical)** | **Fix `ModelsPage.tsx` `Brier = 0` chart bug, RF SHAP copy, and duplicate model runs listing.** | `frontend/src/pages/ModelsPage.tsx`, `backend/src/api/routers/models.py` | Prevents `rule_baseline`/`isolation_forest` from rendering as perfect `0.00` Brier score; deduplicates latest runs cleanly. |
| **P0 (Critical)** | **Require API Auth by default (or explicit insecure-dev flag) & non-root Nginx (`frontend.Dockerfile`).** | `backend/src/api/dependencies.py`, `docker/frontend.Dockerfile`, `.env.example` | Closes unauthenticated write exposure (`POST /ingest`, `/run`, `PATCH /disposition`) and hardens frontend container privileges. |
| **P1 (High)** | **Fix PaySim cycle chronology & specialize Elliptic UTXO patterns; verify `"NO_TYPOLOGY_MATCH"` omissions.** | `backend/src/graph/pattern_detector.py`, `backend/src/agents/verifier.py` | Prevents backward-time PaySim cycles, suppresses trivial merchant/exchange FPs, drops vacuous Elliptic cycle scan (or swaps for CoinJoin heuristic), and closes typology false-negative loophole. |
| **P1 (High)** | **Run & report genuine Ollama local-LLM benchmark (`n >= 20` stratified alerts) without passing `grounded_candidate` answers inside prompt.** | `scripts/run_evaluation.py`, `backend/src/agents/nodes/*.py`, `docs/evaluation_report.md` | Empirically measures real LLM JSON validity, hallucination rejection rate, retry recovery rate, and latency across `CRITICAL`/`HIGH`/`MEDIUM`/`LOW`. |
| **P1 (High)** | **Align Neo4j vs Parquet documentation & optionally implement one real Cypher query path + `async` true LangGraph `.stream()` SSE.** | `docs/architecture_and_design.md`, `backend/src/graph/neo4j_schema.py`, `backend/src/api/routers/investigations.py` | Eliminates doc-vs-code discrepancies and turns SSE from post-hoc replay into true step-by-step streaming. |
| **P2 (Medium)** | **Complete full ablation grid (`LogReg`, `RF`, `IsoForest` across all tracks + `models.yaml` RF parity) & re-execute EDA notebooks on real Kaggle data.** | `backend/src/ml/trainer.py`, `baselines.py`, `notebooks/*.ipynb` | Ensures balanced fair model comparison and brings notebooks up to date with `6.36M` / `203k` real datasets. |
| **P2 (Medium)** | **Benchmark a temporal-aware GNN (GraphSAGE / TGN) or unsupervised anomaly ensemble across Elliptic steps `43..49` drift.** | `backend/src/ml/`, `scripts/run_evaluation.py` | Directly addresses Elliptic post-step-42 regime collapse and deepens graph-learning novelty. |

---

## 22. Final Academic Evaluation

| Evaluation Criterion | Weight | Score (/10) | Concise Justification |
| :--- | :---: | :---: | :--- |
| **Engineering Architecture & Dual-Ontology Rigor** | 20% | **8.8 / 10** | Exemplary Pydantic v2 contracts, cryptographic IDs, AST isolation, Docker Compose stack, RFC 7807 API, clean React/Cytoscape UI; penalized slightly for Neo4j runtime disconnect and duplicate training bundles. |
| **Data Leakage Prevention & Experimental Hygiene** | 20% | **9.0 / 10** | Exceptional chronological CSR strictly `< t`, `newbalance*` ablation, `"unknown"` preservation, val-only calibration, and mutation leakage tests; minor validation-fold reuse caveat. |
| **Graph Analytics & AML Pattern Depth** | 15% | **6.8 / 10** | Clean bounded k-hop NetworkX topology on Elliptic and 6 well-documented motif detectors; weakened by heuristic FP proneness, PaySim backward cycle bug, vacuous Elliptic cycles, and small (`<3.3%`) ML lift on real data. |
| **Machine Learning, Calibration & XAI Rigor** | 20% | **8.4 / 10** | Full real Kaggle scale (`6.36M` + `203k`), imbalance-proper metrics, verified isotonic calibration, honest step-43 drift reporting, exact `TreeExplainer` additivity (`<= 8.44e-6`); minor baseline-grid omissions and `ModelsPage` Brier=0 display bug. |
| **Multi-Agent System, Anti-Hallucination & SAR Utility** | 15% | **7.5 / 10** | Authentic LangGraph `StateGraph` + credible closed-world proposition/entity verifier + robust XSS-safe/Unicode-safe 12-section SAR exporter; constrained by deterministic-first orchestration, untested live LLM inference, and post-hoc SSE replay. |
| **Reproducibility, Testing & Academic Honesty** | 10% | **8.2 / 10** | 82/82 backend + 8/8 frontend tests passing during audit, live healthy Docker stack, frank proxy-label disclaimers; minor gaps in notebook staleness (`2026-12-04` fixture outputs) and unpinned SHA-256 flags. |

**Final Composite Score:** **8.2 / 10** (weighted mean: `8.205`)

**Concluding Academic Recommendation:**  
The platform is **architecturally and methodologically strong enough to earn high distinction as a Master's project**, **provided** the author resolves the P0 UI/security fixes, removes the two documentation overclaims (Neo4j runtime querying and real-time vs post-hoc SSE), and presents the empirical real-dataset findings transparently—centering the thesis contribution on **verifiable, leakage-free causal engineering and closed-world agent grounding** rather than overclaiming graph ML uplift or autonomous LLM reasoning.
