# AI-Based Anti-Money Laundering Detection Platform — System Architecture & Technical Design

> [!IMPORTANT]
> **Project Scope & Epistemic Stance:** This is a Master's-level academic research and engineering platform integrating **graph analytics**, **explainable machine learning (XAI)**, and a **four-agent LangGraph investigation system** across two distinct transaction domains (**PaySim** mobile money and **Elliptic** Bitcoin). All modeling, scoring, and investigative outputs preserve strict semantic separation between datasets, prevent temporal/target leakage, and explicitly surface proxy-label limitations.

---

## 1. Complete Requirements Analysis & Research Principles

### 1.1 Functional & Engineering Objectives
1. **Dual-Domain Graph & Tabular Risk Scoring**: Ingest, validate, persist, and analyze both **PaySim** (~6.36M synthetic mobile money transfers) and **Elliptic** (~203,769 Bitcoin transactions across 49 time steps) without conflating their graph ontologies.
2. **Causal Anti-Leakage Feature Engineering**: Extract temporal behavioral and structural graph features strictly respecting causality ($t_{\text{feature}} \le t_{\text{event}}$), preserving unlabeled (`unknown`) nodes in the Elliptic graph structure while excluding them from supervised loss.
3. **Class-Imbalance-Aware & Calibrated ML**: Train and benchmark baselines and XGBoost classifiers using cost-sensitive learning, chronological validation thresholding, probability calibration, and imbalance-appropriate metrics (PR-AUC, Recall@Fixed-FPR, Precision@Top-K, Brier score).
4. **Local & Global Explainability (SHAP)**: Provide exact `TreeExplainer` attributions for every score, split cleanly into domain/tabular vs. graph-topology contributions, using strictly honest feature descriptions (never fabricating meanings for Elliptic anonymized features `feat_2..feat_166`).
5. **Four-Agent Investigation Pipeline (LangGraph)**: Automate triage, XAI attribution grounding, typology/compliance mapping, and verified narrative synthesis using **Gemini** as the LLM provider in use, **Ollama** and **OpenAI** as optional adapters, and a fully functional **deterministic offline mode** so core graph/ML pipelines and all automated tests run without any LLM connection.
6. **Interactive Investigator Workbench**: Deliver a FastAPI REST/SSE backend and a React + TypeScript + Tailwind CSS frontend featuring ontology-aware **Cytoscape.js** subgraph inspection, **Recharts** XAI/evaluation visualizations, and human-in-the-loop case disposition.
7. **MLOps, Dataset Governance & Reproducibility**: Provide safe manual and optional explicit-opt-in Kaggle dataset acquisition with dynamic schema/integrity/checksum verification (never auto-downloading or committing raw data), prepare **MLflow** configuration in Phase 01 (with the tracking server provisioned in the MLOps/modeling stage), provision **Neo4j** cleanly via **Docker Compose**, enforce Pydantic v2 data contracts, and verify behavior with **Pytest**.

### 1.2 Non-Negotiable Research Rules
- **PaySim Fraud $\neq$ Confirmed AML**: PaySim's `isFraud` marks simulated account-takeover/cash-out fraud scenarios (`TRANSFER` followed by `CASH_OUT`). Findings are framed as *AML-relevant behavioral proxies* (rapid pass-through, mule emptying), never as confirmed money laundering.
- **Elliptic Illicit $\neq$ Proof of Laundering**: Elliptic's `illicit` (`class=1`) label reflects entities linked to scams, darknet markets, ransomware, malware, or terrorist financing—not proven money laundering convictions.
- **Zero Metric Fabrication**: Every reported metric, SHAP value, and agent citation must originate directly from executed artifacts and raw tool outputs.

---

## 2. High-Level System Architecture & Module Responsibilities

```mermaid
flowchart TB
    subgraph DataPlane["1. Data & Ingestion Plane"]
        RAW["Raw Datasets (PaySim CSV / Elliptic CSVs)"]
        INGEST["Ingestion & Schema Validators"]
        SPLIT["Chronological Temporal Splitters"]
        RAW --> INGEST --> SPLIT
    end

    subgraph GraphFeaturePlane["2. Dual-Ontology Graph & Feature Plane"]
        PS_BUILD["PaySim Account-Transfer Builder"]
        EL_BUILD["Elliptic Tx-Flow Graph Builder"]
        NEO4J[("Neo4j Property Graph (Isolated Subgraphs)")]
        FEAT["Causal Feature & NetworkX Engine"]
        SPLIT --> PS_BUILD --> FEAT
        SPLIT --> EL_BUILD --> FEAT
        PS_BUILD --> NEO4J
        EL_BUILD --> NEO4J
    end

    subgraph MLPlane["3. ML, Calibration & XAI Plane"]
        TRAIN["Training & Imbalance Pipeline (Sklearn / XGBoost)"]
        CAL["Validation Probability Calibrator"]
        SHAP_ENG["SHAP TreeExplainer Engine"]
        MLFLOW[("MLflow Tracking & Model Registry")]
        FEAT --> TRAIN --> CAL --> SHAP_ENG
        TRAIN --> MLFLOW
        CAL --> MLFLOW
    end

    subgraph AgentPlane["4. Multi-Agent Investigation Plane (LangGraph)"]
        TRIAGE["Agent 1: Graph Triage"]
        XAI_AG["Agent 2: XAI Evidence"]
        COMP["Agent 3: Compliance & Typology"]
        SUP["Agent 4: Supervisor & Grounding Gate"]
        TRIAGE --> COMP
        XAI_AG --> COMP
        COMP --> SUP
    end

    subgraph ServicePlane["5. Backend API & Persistence Plane"]
        ADAPTER["Common Transaction-Analysis Interface"]
        API["FastAPI REST + SSE Gateway"]
        SQLITE[("SQLite Operational & Audit DB")]
        API <--> ADAPTER
        ADAPTER <--> NEO4J
        ADAPTER <--> SHAP_ENG
        API <--> AgentPlane
        API <--> SQLITE
    end

    subgraph UIPlane["6. Investigator Frontend (React + TS)"]
        OV["Overview & Posture"]
        QUEUE["Alert Triage Queue"]
        WORK["Case Workbench (Cytoscape.js + Recharts)"]
        OBS["MLflow & XAI Observatory"]
        UIPlane <--> API
    end
```

### 2.1 Module Responsibility Matrix

| Layer / Module | Primary Responsibility | Strict Boundary / What It Must NOT Do |
| :--- | :--- | :--- |
| `src/core/config.py` & `logging.py` | Environment-driven Pydantic `Settings`, structured JSON logging, seed control | Never hardcode credentials, paths, model names, or API keys |
| `src/domain/contracts.py` | Canonical Pydantic v2 analysis contracts & discriminated graph schemas | Never collapse account nodes and transaction nodes into one generic schema |
| `src/datasets/acquisition.py` | Acquisition guide, file/schema/integrity checks, optional SHA-256 checksum check, explicit opt-in Kaggle CLI wrapper | Never auto-download large datasets without explicit user approval or commit raw CSVs |
| `src/datasets/` (`paysim.py`, `elliptic.py`) | Raw ingestion, ontology adapters, proxy-label metadata, chronological split boundaries | Never perform random row splitting or drop `unknown` Elliptic nodes prior to graph construction |
| `src/graph/` (`neo4j_repo.py`, `networkx_ops.py`, `pattern_detector.py`) | Isolated Neo4j ingestion/queries, bounded k-hop NetworkX extraction, deterministic Pattern Detection (Layering, Smurfing, Cycles, Fan-in/out, Rapid Transfers) | Never run cross-dataset Cypher queries, compute future-window features, or invoke LLMs |
| `src/features/` (`paysim_features.py`, `elliptic_features.py`) | Causal temporal velocity/balance/flow features + NetworkX topology extraction | Never access target labels (`isFraud`, `class`) or future timestamps ($t' > t$) |
| `src/ml/` (`trainer.py`, `calibration.py`, `evaluator.py`) | Baselines, XGBoost training, `scale_pos_weight`, probability calibration, MLflow logging | Never fit scalers/calibrators/thresholds on test splits or depend on LLM services |
| `src/xai/shap_engine.py` | `TreeExplainer` local attributions, global feature group breakdown, semantic dictionary | Never invent human-readable meanings for Elliptic anonymized features `feat_2..feat_166` |
| `src/agents/` (`providers/*`, `nodes/*.py`, `graph.py`, `verifier.py`) | 4-agent LangGraph investigation orchestration, Gemini/Ollama/OpenAI/Deterministic providers, groundedness gate | Never fabricate IDs, scores, ground-truth labels, or unsupported regulatory determinations |
| `src/reporting/sar_exporter.py` | Structured SAR investigation export in JSON, HTML (Jinja2), and PDF formats | Never export unverified ground-truth evaluation labels inside operational SAR reports |
| `src/reporting/sar_case_file.py` | Case explanation, second verification at export, key network tables, and analyst checklist for the SAR | Never call an LLM or change the stored investigation |
| `src/agents/evidence_review.py` | Finds evidence an agent left out and free text it invented; sends it through the bounded retry loop | Never accept text that the case evidence does not support |
| `src/storage/` (`sqlite_repo.py`, `artifact_store.py`) | Operational case queue, investigation traces, analyst dispositions, Parquet/model I/O | Never overwrite immutable raw datasets or raw audit logs |
| `src/api/` (`main.py`, `routers/*.py`) | FastAPI lifecycle, dependency injection, REST endpoints, SAR export, SSE agent streaming | Never execute heavy full-dataset model training synchronously inside an HTTP request |
| `notebooks/` (`paysim_eda.ipynb`, `elliptic_eda.ipynb`) | Academic exploratory data analysis on PaySim and Elliptic temporal/label/topology distributions | Never modify raw source data or leak test-set distributions into modeling thresholds |
| `frontend/` | Investigator UI (`npm.cmd` locally; Docker build in deployment phase), Cytoscape.js & Recharts | Never modify PowerShell execution policy or display proxy scores as confirmed AML proof |

---

## 3. Complete Repository Folder Structure

```text
aml-detection-platform/
├── .env.example                          # Env template: Neo4j, MLflow config, Ollama/OpenAI, paths, seeds
├── .gitignore                            # Protects .env, data/raw/, data/processed/, data/artifacts/, data/db/
├── docker-compose.yml                    # Phase 01: Neo4j (volumes, healthcheck, ports); Phase 04/08 adds MLflow/API/frontend
├── pyproject.toml                        # Python dependencies (optional 'download' extra for Kaggle CLI)
├── README.md
│
├── docker/
│   ├── api.Dockerfile                    # Python 3.12 slim backend image (API/deployment phase)
│   ├── mlflow.Dockerfile                 # MLflow tracking server image (provisioned in Phase 04 MLOps stage)
│   └── frontend.Dockerfile               # Node build + Nginx image (introduced in deployment phase)
│
├── config/
│   ├── datasets.yaml                     # Dataset split cutoffs, required schemas, optional SHA-256 checksums, caveats
│   ├── typologies.yaml                   # Structured AML proxy red-flag reference rules
│   └── models.yaml                       # Baseline & XGBoost hyperparameter grids
│
├── data/                                 # Gitignored local storage (mounted in Docker)
│   ├── raw/
│   │   ├── paysim/                       # Original PaySim CSV placed manually or via opt-in CLI
│   │   └── elliptic/                     # elliptic_txs_features.csv, _classes.csv, _edgelist.csv
│   ├── processed/                        # Parquet temporal splits & engineered feature matrices
│   ├── artifacts/                        # Trained models, calibrators, SHAP background caches
│   ├── db/                               # SQLite operational DB (aml_ops.db) & MLflow DB
│   └── fixtures/                         # Tiny deterministic synthetic datasets for fast tests
│
├── backend/
│   └── src/
│       ├── __init__.py
│       ├── core/
│       │   ├── config.py                 # Pydantic BaseSettings (zero hardcoded secrets or model names)
│       │   ├── logging.py                # Structured JSON logger + correlation ID
│       │   └── exceptions.py             # Typed domain & HTTP exceptions
│       ├── domain/
│       │   ├── enums.py                  # DatasetId, RiskTier, GraphOntology, Disposition, LLMProviderKind
│       │   ├── contracts.py              # Common Transaction-Analysis & Discriminated Graph DTOs
│       │   └── adapters.py               # BaseDatasetAdapter ABC & Registry
│       ├── datasets/
│       │   ├── acquisition.py            # Acquisition instructions, schema/integrity & checksum validator, opt-in Kaggle CLI
│       │   ├── paysim_adapter.py         # PaySim ingestion, validation, split, subgraph adapter
│       │   └── elliptic_adapter.py       # Elliptic ingestion, validation, split, subgraph adapter
│       ├── graph/
│       │   ├── neo4j_client.py           # Neo4j driver wrapper & healthcheck (connects to Docker Neo4j)
│       │   ├── neo4j_schema.py           # Isolated constraints/indexes + Cypher loader queries
│       │   ├── networkx_builder.py       # Bounded causal k-hop & cumulative prefix NetworkX extractors
│       │   └── pattern_detector.py       # Deterministic patterns: Layering, Smurfing, Cycles, Fan-in/out, Rapid Transfers
│       ├── features/
│       │   ├── paysim_features.py        # Strict prior-step (step < t) account velocity & ego features
│       │   ├── elliptic_features.py      # Causal (<= t) NetworkX topology + label-free feature matrix
│       │   └── feature_registry.py       # Semantic metadata & feature-group tagging
│       ├── ml/
│       │   ├── baselines.py              # Heuristic rule & Logistic Regression baselines
│       │   ├── trainer.py                # XGBoost cost-sensitive training & MLflow logging
│       │   ├── calibration.py            # Validation-only Platt/Isotonic calibration & threshold tuning
│       │   └── evaluation.py             # PR-AUC, Recall@FPR, Precision@K, per-step stability
│       ├── xai/
│       │   ├── shap_engine.py            # TreeExplainer local/global + additivity verification
│       │   └── feature_translator.py     # Honest human-readable SHAP factor formatting
│       ├── agents/
│       │   ├── state.py                  # LangGraph InvestigationState & structured outputs
│       │   ├── providers/
│       │   │   ├── base.py               # BaseLLMProvider protocol for structured JSON completion
│       │   │   ├── deterministic.py      # Zero-dependency deterministic offline provider
│       │   │   ├── ollama_adapter.py     # Optional local Ollama provider adapter (env-configured)
│       │   │   ├── openai_adapter.py     # Optional separate OpenAI adapter (env-configured)
│       │   │   └── factory.py            # Env-driven provider selector
│       │   ├── graph.py                  # Compiled LangGraph StateGraph + checkpointing
│       │   ├── verifier.py               # Deterministic groundedness & anti-hallucination gate
│       │   └── nodes/
│       │       ├── triage_agent.py               # Agent 1 (node: triage_agent)
│       │       ├── explainability_agent.py       # Agent 2 (node: explainability_agent)
│       │       ├── compliance_agent.py           # Agent 3 (node: compliance_agent)
│       │       └── supervisor_narrator_agent.py  # Agent 4 (node: supervisor_narrator_agent)
│       ├── reporting/
│       │   └── sar_exporter.py           # Structured SAR report export in JSON, HTML (Jinja2), and PDF
│       ├── storage/
│       │   ├── sqlite_db.py              # Schema DDL, WAL setup, connection pool
│       │   └── repositories.py           # Case, ScoreIndex, EvaluationLabel, Investigation, Audit repositories
│       └── api/
│           ├── main.py                   # FastAPI app factory & lifespan management
│           ├── dependencies.py           # DI providers for adapters, Neo4j, SQLite, MLflow
│           └── routers/
│               ├── health.py
│               ├── datasets.py
│               ├── models.py
│               ├── alerts.py
│               ├── analyze.py
│               ├── graph.py
│               └── investigations.py       # Includes SAR export endpoint (?format=json|html|pdf)
│
├── notebooks/                            # Master's academic EDA notebooks (Phase 02)
│   ├── paysim_eda.ipynb                  # PaySim distribution, temporal steps, balance artifacts & proxy labels
│   └── elliptic_eda.ipynb                # Elliptic timestep distribution, unknown/illicit/licit & cross-step edges
│
├── scripts/
│   ├── acquire_datasets.py               # CLI: instructions, CSV/schema/checksum verification, explicit opt-in Kaggle download
│   ├── generate_fixtures.py              # Deterministic tiny PaySim/Elliptic test fixtures
│   ├── run_ingestion.py                  # CLI: validate & load datasets into Parquet + Neo4j
│   ├── run_training.py                   # CLI: train baselines/XGBoost + log to MLflow
│   ├── run_batch_scoring.py              # CLI: populate scored_records & precompute SHAP top-k
│   └── run_evaluation.py                 # CLI: generate thesis tables, ablations & agent audit
│
├── tests/
│   ├── conftest.py
│   ├── unit/
│   │   ├── test_contracts_and_isolation.py
│   │   ├── test_dataset_acquisition.py
│   │   ├── test_llm_provider_config.py
│   │   ├── test_temporal_leakage.py
│   │   ├── test_paysim_features.py
│   │   ├── test_elliptic_features.py
│   │   ├── test_calibration_metrics.py
│   │   ├── test_shap_additivity.py
│   │   └── test_agents_deterministic.py
│   └── integration/
│       ├── test_api_endpoints.py
│       ├── test_sqlite_repositories.py
│       └── test_pipeline_e2e_fixtures.py
│
├── frontend/
│   ├── package.json
│   ├── tsconfig.json
│   ├── tailwind.config.ts
│   ├── vite.config.ts
│   └── src/
│       ├── main.tsx
│       ├── App.tsx
│       ├── api/                          # Typed Axios/Fetch API client & SSE hook
│       ├── types/                        # TS mirrors of Pydantic contracts (discriminated unions)
│       ├── components/
│       │   ├── layout/                   # Sidebar, DatasetSelector, ResearchDisclaimerBanner
│       │   ├── graph/
│       │   │   ├── GraphExplorer.tsx     # Ontology router wrapping Cytoscape.js
│       │   │   ├── paysimStyles.ts       # Account node & transfer edge stylesheet
│       │   │   └── ellipticStyles.ts     # Bitcoin Tx node & dependency edge stylesheet
│       │   ├── xai/
│       │   │   ├── ShapWaterfallChart.tsx
│       │   │   └── FeatureGroupBreakdown.tsx
│       │   ├── agents/
│       │   │   ├── AgentTimeline.tsx
│       │   │   ├── EvidenceGroundingBadge.tsx
│       │   │   └── DispositionPanel.tsx
│       │   └── charts/
│       │       ├── TemporalDriftChart.tsx
│       │       ├── PrCurveComparison.tsx
│       │       └── RiskDistributionChart.tsx
│       └── pages/
│           ├── OverviewPage.tsx
│           ├── AlertsQueuePage.tsx
│           ├── CaseInvestigationPage.tsx
│           └── ModelObservatoryPage.tsx
│
└── docs/                                 # Synced architecture & experiment reports (Phase 01+)
```

---

## 4. Dual-Dataset Data Flow & Common Transaction-Analysis Interface

### 4.1 Semantic Separation Between Datasets

Merging PaySim and Elliptic into a single homogeneous graph would invalidate the domain semantics of both datasets. The platform enforces **ontology isolation** at the schema, database, feature, agent, and UI layers:

| Dimension | PaySim Dataset | Elliptic Dataset |
| :--- | :--- | :--- |
| **Graph Ontology Type** | `account_transfer_network` | `transaction_dependency_graph` |
| **Graph Nodes** | **Financial Accounts** (`C*` customer, `M*` merchant) | **Bitcoin Transactions** (`txId`) |
| **Graph Edges** | **Money Transfers** (`step`, `type`, `amount`, balances) | **UTXO Payment-Flow Dependencies** (`txId1 -> txId2`) |
| **Graph Multiplicity** | Directed Temporal Multigraph (repeated edges across steps) | Directed Causal Graph (preserving both intra-step and cross-step dependencies $\le t$) |
| **Prediction Unit** | Individual **Transfer Edge** (`record_id`, enriched with strictly prior-step account state) | Individual **Transaction Node** (`txId`, enriched with causal prefix topology $\le t$) |
| **Time & Latency Scope** | Hourly discrete `step` ($1 \dots 743$, ~30 days; no reliable intra-step sub-ordering); **pre-tx scoring** uses strictly `step_prior < t` | Bi-weekly discrete `time_step` ($1 \dots 49$); **end-of-timestep batch detection** at the close of `time_step = t` (does NOT claim transaction-level real-time detection) |
| **Target Labels & Caveat** | `isFraud` ($\approx 0.13\%$ positive); synthetic account-takeover fraud proxy, **not confirmed AML** | `1` illicit ($\approx 9.8\%$ of labeled), `2` licit, `unknown` ($\approx 77\%$ never converted to licit); cybercrime proxy, **not proof of laundering** |

### 4.2 End-to-End Dual Data Flow

```mermaid
flowchart LR
    PS_RAW["PaySim Raw CSV (~6.36M transfers)"] --> PS_VAL["PaySim Validator (Full-row record_id + step ordering)"]
    EL_RAW["Elliptic CSVs (features + classes + edges)"] --> EL_VAL["Elliptic Validator (Label Isolation + Preserve unknown)"]

    PS_VAL --> PS_GRAPH["Account-Transfer Builder (Strictly step_prior < t + Neo4j)"]
    EL_VAL --> EL_GRAPH["Tx-Flow Builder (End-of-Step Batch Prefix G<=t + Neo4j)"]

    PS_GRAPH --> PS_FEAT["PaySim Causal Feature Matrix"]
    EL_GRAPH --> EL_FEAT["Elliptic Label-Free Tabular + NetworkX Matrix"]

    PS_FEAT --> PS_MDL["PaySim XGBoost + Calibrator + SHAP"]
    EL_FEAT --> EL_MDL["Elliptic XGBoost + Calibrator + SHAP"]

    PS_MDL --> IFACE["Common Transaction-Analysis Interface (Zero Ground Truth Access)"]
    EL_MDL --> IFACE

    IFACE --> AGENT["4-Agent LangGraph System (Structured Citation Grounding)"]
    IFACE --> API["FastAPI + React/Cytoscape Workbench"]
```

### 4.3 Common Transaction-Analysis Interface Design

We apply the **Adapter Pattern** paired with a **Discriminated Union** for graph payloads. Both datasets share a unified outer envelope for scoring, XAI, case queuing, and agent evaluation, while their graph subgraphs remain strictly typed and mutually incompatible at runtime and compile time.

```python
from abc import ABC, abstractmethod
from typing import Annotated, Literal, Union
from pydantic import BaseModel, Field

class PaySimAccountNode(BaseModel):
    node_kind: Literal["account"] = "account"
    account_id: str
    account_prefix: Literal["C", "M", "UNKNOWN"]
    in_degree_window: int
    out_degree_window: int
    total_sent_window: float
    total_received_window: float

class PaySimTransferEdge(BaseModel):
    edge_kind: Literal["money_transfer"] = "money_transfer"
    record_id: str                          # Cryptographically collision-resistant ps_{file_sha256}_{source_row_index:07d}_{row_sha256_16}
    source_row_index: int                   # 0-based raw CSV data row index (0 = first data row after header, pre-sort/pre-filter)
    file_sha256: str = Field(min_length=64, max_length=64)  # Complete 64-hex SHA-256 of raw source CSV
    source_account: str
    target_account: str
    step: int
    tx_type: Literal["CASH_IN", "CASH_OUT", "DEBIT", "PAYMENT", "TRANSFER"]
    amount: float
    is_focal_record: bool = False

class PaySimAccountGraphPayload(BaseModel):
    graph_ontology: Literal["account_transfer_network"] = "account_transfer_network"
    focal_record_id: str
    hop_depth: int
    truncated: bool = False
    nodes: list[PaySimAccountNode]
    edges: list[PaySimTransferEdge]

class EllipticTxNode(BaseModel):
    node_kind: Literal["bitcoin_transaction"] = "bitcoin_transaction"
    tx_id: str
    time_step: int
    label_at_evaluation: Literal["masked_for_inference"] = "masked_for_inference"  # Inference/agent DTOs never expose ground truth
    in_degree: int
    out_degree: int
    local_pagerank: float
    is_focal_record: bool = False

class EllipticFlowEdge(BaseModel):
    edge_kind: Literal["transaction_dependency"] = "transaction_dependency"
    edge_id: str                            # Unique canonical f"{source_tx_id}->{target_tx_id}" (duplicate pairs rejected at ingestion)
    source_tx_id: str
    target_tx_id: str
    source_time_step: int
    target_time_step: int
    is_cross_step: bool = False

class EllipticTxGraphPayload(BaseModel):
    graph_ontology: Literal["transaction_dependency_graph"] = "transaction_dependency_graph"
    focal_record_id: str
    hop_depth: int
    truncated: bool = False
    nodes: list[EllipticTxNode]
    edges: list[EllipticFlowEdge]

GraphSubgraphPayload = Annotated[
    Union[PaySimAccountGraphPayload, EllipticTxGraphPayload],
    Field(discriminator="graph_ontology"),
]

class ShapFeatureAttribution(BaseModel):
    feature_name: str
    display_label: str
    feature_group: Literal["tabular_domain", "anonymized_local", "anonymized_neighbor_agg", "graph_topology"]
    raw_value: float | str | None
    shap_value: float
    direction: Literal["increases_risk", "decreases_risk", "neutral"]

class CanonicalRiskAssessment(BaseModel):
    dataset_id: Literal["paysim", "elliptic"]
    record_id: str
    entity_focus_label: str                 # e.g., "Transfer C123 -> C456 @ step 240" or "Bitcoin Tx 230425980"
    graph_ontology: Literal["account_transfer_network", "transaction_dependency_graph"]
    temporal_index: int                     # step (PaySim) or time_step (Elliptic)
    model_run_id: str
    raw_probability: float
    calibrated_probability: float
    risk_score: float = Field(ge=0.0, le=100.0)
    risk_tier: Literal["LOW", "MEDIUM", "HIGH", "CRITICAL"]
    label_semantics_disclaimer: str
    shap_base_value: float
    top_attributions: list[ShapFeatureAttribution]
    graph_contribution_ratio: float         # Share of |SHAP| from explicit graph topology features
    subgraph: GraphSubgraphPayload

class BaseDatasetAdapter(ABC):
    dataset_id: Literal["paysim", "elliptic"]
    graph_ontology: Literal["account_transfer_network", "transaction_dependency_graph"]

    @abstractmethod
    def validate_raw_files(self) -> dict[str, int | bool | str]: ...

    @abstractmethod
    def build_temporal_splits(self) -> dict[str, str]: ...

    @abstractmethod
    def extract_subgraph(self, record_id: str, hops: int = 2, max_nodes: int = 120) -> GraphSubgraphPayload: ...

    @abstractmethod
    def score_and_explain(self, record_id: str, feature_track: str = "full_graph") -> CanonicalRiskAssessment: ...
```

### 4.4 Dataset Acquisition, Verification & Checksum Policy (Phase 01 Deliverable)

Because raw datasets are large and excluded from version control, Phase 01 provides dedicated acquisition guidance and integrity tooling (`backend/src/datasets/acquisition.py` and `scripts/acquire_datasets.py`) with strict safety guarantees:

1. **Manual Placement (Default Workflow)**:
   - Clear instructions (`python scripts/acquire_datasets.py --instructions`) detail official sources (Kaggle PaySim1 & Elliptic Bitcoin Transaction Dataset) and exact target locations:
     - `data/raw/paysim/`: Original PaySim CSV file (defaults to `PS_20174392719_1491204439457_log.csv` or env-configured `PAYSIM_RAW_FILENAME`).
     - `data/raw/elliptic/`: `elliptic_txs_features.csv`, `elliptic_txs_classes.csv`, `elliptic_txs_edgelist.csv`.
2. **Optional Kaggle CLI Support (Strict Explicit Opt-In)**:
   - Kaggle CLI download (`python scripts/acquire_datasets.py --dataset <paysim|elliptic> --download --confirm`) is strictly **opt-in** and invokes the optional `kaggle` CLI only when explicitly requested with `--confirm`.
   - The system **never** downloads datasets automatically on startup, during tests, or inside API calls. `kaggle` is declared as an optional extra (`[project.optional-dependencies] download`) rather than a required core dependency.
3. **File, Schema, Data Integrity & Optional Checksum Validation**:
   - **Existence & Non-Empty Check**: Confirms expected CSV files exist and are non-empty.
   - **Dynamic Schema Inspection & Required Columns**:
     - **PaySim**: Inspects actual CSV header and validates exact required columns (`step`, `type`, `amount`, `nameOrig`, `oldbalanceOrg`, `newbalanceOrig`, `nameDest`, `oldbalanceDest`, `newbalanceDest`, `isFraud`, `isFlaggedFraud`), valid `type` categories, non-negative `amount`, `step >= 1`, and binary flags `{0, 1}`.
     - **Elliptic**: Inspects the actual headerless `elliptic_txs_features.csv` schema dynamically at acquisition (verifying uniform column width, non-null integer `txId` at column `0`, integer `time_step` $1 \dots 49$ at column `1` / `feat_1`, numeric finite anonymized feature columns without NaN/Inf, and verifying observed feature count against the canonical 167-column layout: `txId` + `feat_1` [`time_step`] + 93 anonymized local features [`feat_2..feat_94`] + 72 anonymized 1-hop aggregated features [`feat_95..feat_166`] = `166` features / `165` anonymized attributes), plus `elliptic_txs_classes.csv` (`txId`, `class` in `{"1", "2", "unknown"}`), `elliptic_txs_edgelist.csv` (`txId1`, `txId2`), and cross-file `txId` alignment. Enforces strict edge uniqueness (rejecting duplicate `(txId1, txId2)` pairs with fail-fast `IntegrityError`) and logs exact counts of intra-timestep vs. cross-timestep edges observed.
   - **SHA-256 Checksum Validation**: Computes SHA-256 digests and verifies against trusted checksums configured in `config/datasets.yaml` or `.env` whenever a trusted checksum is provided; logs computed hashes cleanly when no reference checksum is pinned yet and fails fast on mismatch.
4. **Git Hygiene**: `.gitignore` unconditionally excludes `data/raw/`, `data/processed/`, `data/artifacts/`, `data/db/`, and `.env`.

### 4.5 Record Identity, Edge Identity & Ground-Truth Isolation Guarantees

1. **Deterministic & Cryptographically Collision-Resistant PaySim Record Identity (`record_id`)**:
   - Because PaySim raw CSV files lack a native transaction ID column, ingestion computes and preserves the **complete raw file SHA-256 (`file_sha256`, 64 hex chars)** in `datasets_registry.file_sha256`, Parquet metadata, Neo4j `:PAYSIM_TRANSFER.file_sha256`, and `PaySimTransferEdge.file_sha256`.
   - Prior to any sorting or filtering, every data row is assigned its immutable 0-based **`source_row_index`**, explicitly defined as **`source_row_index = 0` for the first data row immediately following the CSV header line**.
   - Each transfer receives a deterministic, cryptographically collision-resistant, full-row-verified identifier:
     `record_id = f"ps_{file_sha256}_{source_row_index:07d}_{row_sha256_16}"`
     where `row_sha256_16` is the first 16 hex characters (64 bits) of `SHA256(canonical_full_raw_row)` hashing **all 11 raw columns** in fixed canonical schema order (`step|type|amount|nameOrig|oldbalanceOrg|newbalanceOrig|nameDest|oldbalanceDest|newbalanceDest|isFraud|isFlaggedFraud` using exact raw normalized string values).
   - **Reproducibility & Collision Resistance Semantics**:
     - *Reproducibility*: Re-ingesting the same immutable raw CSV deterministically produces identical `file_sha256`, `source_row_index`, and `row_sha256_16` across Parquet splits/features, Neo4j `:PAYSIM_TRANSFER {record_id, source_row_index, file_sha256}`, SQLite tables, `CanonicalRiskAssessment`, API endpoints, and agent traces.
     - *Practical Collision Resistance vs. Theoretical Possibility*: SHA-256 provides an **extremely strong practical collision-resistance guarantee**, not a mathematical impossibility of collision; combining full 256-bit `file_sha256` with the unique intra-file `source_row_index` and 64-bit `row_sha256_16` yields cryptographically collision-resistant identifiers while detecting partial-row mutations or differing CSV versions.
     - *Fail-Fast Uniqueness Enforcement*: Ingestion explicitly asserts `len(unique_record_ids) == row_count` (alongside Neo4j/SQLite uniqueness constraints) and **fails fast (`IntegrityError`)** if any duplicate `record_id` or `file_sha256` mismatch is encountered. `record_id` is strictly an identifier key and never enters model feature matrices `X`.
2. **Strict Unique Directed Elliptic Edge Identity (`edge_id`)**:
   - In Elliptic, `elliptic_txs_edgelist.csv` defines directed UTXO payment-flow dependencies (`source_tx_id -> target_tx_id`). To keep contracts, NetworkX `nx.DiGraph`, Neo4j `:ELLIPTIC_FLOW`, and `EvidenceReference` citations consistent, the platform enforces a **strict duplicate-edge rejection policy**:
     - Ingestion checks for duplicate `(source_tx_id, target_tx_id)` pairs across `elliptic_txs_edgelist.csv` and **fails fast with `IntegrityError`** if any duplicate directed edge pair is present (never silently collapsing duplicate edges in `nx.DiGraph` or creating ambiguous Neo4j edges).
     - Each validated edge receives canonical unique identifier `edge_id = f"{source_tx_id}->{target_tx_id}"`, enforced uniquely across `EllipticFlowEdge`, `nx.DiGraph`, Neo4j `:ELLIPTIC_FLOW` (`REQUIRE r.edge_id IS UNIQUE`), and entity-bound citation verification.
3. **Enforceable Ground-Truth Isolation Boundary (`evaluation_labels` vs. Operational/Inference Stack)**:
   - Ground-truth targets (`isFraud` for PaySim; `class` in `{"1", "2", "unknown"}` for Elliptic) are stored **exclusively** in isolated evaluation storage: `data/processed/{dataset_id}/labels_metadata.parquet` and a dedicated SQLite table **`evaluation_labels`** accessed only through **`EvaluationLabelRepository`**.
   - `isFraud` (PaySim) and `class` (Elliptic) must **never** enter model feature matrices `X`, historical/graph features, SHAP inputs, or operational/agent DTOs. `"unknown"` labels are **never** silently converted to `"licit"` (`0`) anywhere; they remain explicitly `"unknown"` and are excluded from supervised training/evaluation loss while remaining active inside graph topology.
   - **Hard Dependency & DTO Boundary**:
     - `scored_records`, `ScoreRepository`, `CaseRepository`, `InvestigationRepository`, `CanonicalRiskAssessment`, `GraphSubgraphPayload`, `EllipticTxNode` (`label_at_evaluation: Literal["masked_for_inference"] = "masked_for_inference"`), and `InvestigationState` **contain zero ground-truth fields** and **cannot import or inject `EvaluationLabelRepository`**.
     - Operational API routes (`/api/v1/alerts`, `/api/v1/analyze`, `/api/v1/cases/...`, `/api/v1/graph/...`, `/api/v1/investigations/...`) never read or return `proxy_ground_truth`. Ground-truth comparison is exposed solely via `ml/evaluation.py` and the research-only evaluation endpoints (`/api/v1/models/{run_id}/evaluation`, plus opt-in `/api/v1/evaluation/labels/{dataset_id}/{record_id}` gated by `ENABLE_EVALUATION_LABEL_ENDPOINT`).

---

## 5. Technical Design: Anti-Leakage, Graph Analytics, Imbalance & XAI

### 5.1 Chronological Splitting, Operational Detection Semantics & Leakage Prevention

> [!CAUTION]
> Random cross-validation or global graph statistics across all timestamps introduce severe **temporal and target leakage**. All splits, feature aggregations, scalers, calibrators, and decision thresholds are strictly chronological.

1. **PaySim Temporal Partitioning (`step` $1 \dots 743$)**:
   - **Train**: `step` $1 \dots 450$ (~60% chronological timeline)
   - **Validation**: `step` $451 \dots 590$ (hyperparameter tuning, probability calibration, operating threshold selection)
   - **Test**: `step` $591 \dots 743$ (frozen holdout evaluation only)
   - **Strict Inter-Step Causality (No Intra-Step Ordering)**: PaySim's hourly `step` bucket has no guaranteed sub-hour chronological ordering across rows within the same `step`. Therefore, historical features MUST never assume intra-step sequence or compute same-step cumulative aggregates. For any focal transfer at `step = t`, all historical behavioral and graph features use **strictly earlier steps only** (`step_prior < t`, window $[t - W, t - 1]$). Other transfers in the current step (`step == t`) are excluded from the focal transaction's historical graph features.
   - **Target- & Flag-Label Exclusion (`isFraud` & `isFlaggedFraud`) and Simulator Artifact Ablation**:
     - **`isFraud`** (target label) is isolated exclusively in `evaluation_labels` / `labels_metadata.parquet` and is **strictly excluded from BOTH `paysim_pre_tx_causal` and `paysim_full_record`**, as well as from all graph features, SHAP inputs, and operational/agent DTOs.
     - **`isFlaggedFraud`** is **strictly excluded from BOTH ML model feature matrices** (`paysim_pre_tx_causal` and `paysim_full_record`) and is used **only by the separate Rule Baseline** (`src/ml/baselines.py`).
     - In PaySim, `newbalanceOrig`, `newbalanceDest`, and discrepancies `oldbalanceOrg - amount != newbalanceOrig` are documented synthetic simulator artifacts that encode fraud patterns trivially. To preserve scientific honesty, ML experiments evaluate **two explicit PaySim feature tracks**:
       - `paysim_pre_tx_causal`: Excludes `isFraud`, `isFlaggedFraud`, `newbalanceOrig`, `newbalanceDest`, and any same-step (`step == t`) peer transfers; uses only pre-transaction focal attributes (`type`, `amount`, `oldbalanceOrg`, `oldbalanceDest`, account prefixes) and **strictly prior-step historical graph features** over $[t - W, t)$.
       - `paysim_full_record`: Includes `newbalanceOrig` and `newbalanceDest` for the documented simulator-artifact ablation (alongside `type`, `amount`, `oldbalanceOrg`, `oldbalanceDest`, account prefixes, and strictly prior-step historical graph features over $[t - W, t)$), **and must NEVER include `isFraud` or `isFlaggedFraud`**.
2. **Elliptic Temporal Partitioning & End-of-Timestep Batch Semantics (`time_step` $1 \dots 49$)**:
   - Follows the canonical Weber et al. (2019) split: **Train** `time_step` $1 \dots 29$, **Validation** `time_step` $30 \dots 34$ (keeping `1..34` as total pre-test history), **Test** `time_step` $35 \dots 49$.
   - **Explicit Operational Semantics — Batch End-of-Timestep Detection (Not Real-Time)**: In Elliptic, each `time_step` represents a discrete ~2-week snapshot window containing intra-step transaction edges and pre-computed snapshot neighbor aggregates (`feat_95..feat_166`). Accordingly, scoring transactions at `time_step = t` using $G_{\le t}$ is explicitly defined as **batch detection evaluated at the close of discrete `time_step = t`**, and **does NOT claim sub-step or transaction-level real-time detection**.
   - **How Real-Time Transaction-Level Scoring Would Differ**: If transaction-level real-time detection were intended on streaming Bitcoin transactions, the pipeline would be required to (a) drop all snapshot-aggregated neighbor features (`feat_95..feat_166`), (b) drop intra-step future/downstream edges and same-step co-occurring neighbors whose confirmation post-dates the focal transaction's exact timestamp, and (c) restrict graph context strictly to confirmed ancestor UTXOs with timestamps $t_{\text{ancestor}} < t_{\text{focal}}$.
   - **Causal Prefix Graph & Cross-Timestep Dependency Preservation**: Rather than partitioning each `time_step` in isolation (which would silently discard valid cross-timestep edges), topology features for batch evaluation at the close of `time_step = t` are computed on the **cumulative causal prefix graph** $G_{\le t} = (V_{\le t}, E_{\le t})$, where $V_{\le t} = \{v : \text{time\_step}(v) \le t\}$ and $E_{\le t} = \{(u, v) \in E : \text{time\_step}(u) \le t \land \text{time\_step}(v) \le t\}$. Zero nodes, edges, or features from future timesteps `time_step > t` are ever visible.
   - **Crucial Graph & Label Integrity Rule**: All ~157,205 `unknown` transactions up to `time_step = t` are **retained in $G_{\le t}$** when computing NetworkX structural features (`in_degree`, `out_degree`, `pagerank`, `k_core`, `clustering`, `ego_density`) because removing unlabeled nodes breaks payment-flow connectivity. Labels (`1`, `2`, `unknown`) are never encoded as features or converted to `licit` (`unknown != licit`); `unknown` nodes are excluded solely from supervised loss computation and labeled evaluation metrics.
   - **Concept Drift Diagnostics**: Report test metrics both aggregated across `35..49` and **step-by-step** to expose the known step-43 dark-market shutdown distribution shift.

### 5.2 Scalable Graph Feature Engineering (6.36M PaySim Rows + Elliptic Causal Graph)

Loading 6.36M PaySim edges into a single monolithic Python `NetworkX.MultiDiGraph` causes excessive memory usage and $O(V \cdot E)$ centrality bottlenecks. We solve this cleanly using a **two-tier architecture**:

1. **Tier 1 — Vectorized Strict-Prior-Step Graph & Velocity Features (PaySim Full Dataset)**:
   - Computed by first aggregating per-account/per-pair statistics at the hourly `step` level and then applying causal prefix/sliding-window shifts (`shift(1)` over `step` indices so step $t$ aggregates strictly $step_{\text{prior}} \in [t - W, t - 1]$ for $W \in \{6, 24, 72\}$ hours):
     - Origin/destination rolling out-degree, in-degree, unique counterparty count, net flow imbalance, prior-step rapid pass-through indicator (prior `TRANSFER` received before current `CASH_OUT` at `step_prior < t`), `orig_balance_drain_ratio` (`amount / (oldbalanceOrg + eps)`), counterparty fan-in/fan-out asymmetry.
2. **Tier 2 — Bounded NetworkX Subgraph & Motif Analytics**:
   - **PaySim**: On-demand and batch-cached **2-hop causal ego-subgraphs** for a focal transfer at `step = t`: ML feature extraction constructs the ego-graph strictly from prior-step edges `step in [t - W, t - 1]` (with `max_nodes=120`) into `nx.MultiDiGraph` to compute prior density, reciprocity, short cycle count (length $\le 4$), and ego-betweenness. For Neo4j/UI investigation rendering, the focal transfer edge (`step = t`) is displayed alongside its causal prior-step context `[t - W, t)`.
   - **Elliptic**: Iterates chronologically $t = 1 \dots 49$, incrementally inserting $V_t$ and edges $(u, v)$ with $\max(\text{time\_step}(u), \text{time\_step}(v)) = t$ into a persistent causal `nx.DiGraph` $G_{\le t}$ (~203k nodes / ~234k edges total, easily fitting in memory). At each step $t$, structural features (`in_degree`, `out_degree`, `total_degree`, `degree_ratio`, `pagerank`, `hub_score`, `authority_score`, `undirected_clustering`, `core_number`, `ego_2hop_size`, `ego_2hop_density`) and 1-hop structural neighbor summaries (**strictly label-free**) are evaluated on $G_{\le t}$ for nodes in $V_t$, preserving all valid cross-timestep historical dependencies while guaranteeing zero future leakage ($t' > t$).

### 5.3 Class Imbalance, Calibration & Evaluation Metrics

- **No Accuracy Metric**: Under 0.13% (PaySim) or 9.8% (Elliptic) positive prevalence, accuracy is misleading and omitted as a decision criterion.
- **Training Imbalance Strategy**: Cost-sensitive objective (`scale_pos_weight = N_neg / N_pos` computed strictly on the **Train** split) paired with controlled hyperparameter regularization (`max_depth`, `min_child_weight`, `subsample`). We intentionally avoid naive SMOTE on graph-tabular vectors because interpolating synthetic vectors violates discrete degree/flow conservation invariants and risks temporal leakage.
- **Probability Calibration**: Fit **Isotonic Regression** and **Platt Scaling (Logistic Calibration)** on the **Validation** split (`calib_val`), selecting the calibrator with the lowest **Brier Score / Expected Calibration Error (ECE)** so that `risk_score = round(100 * calibrated_probability, 2)` has well-grounded probabilistic meaning.
- **Primary Evaluation Metrics**:
  - **PR-AUC (Average Precision)** — primary ranking metric under extreme imbalance.
  - **Recall @ Fixed FPR** ($\text{FPR} \in \{0.5\%, 1.0\%, 2.0\%\}$) & **Precision @ Top-$K$** ($K \in \{50, 100, 250\}$ per evaluation window) — models real AML analyst investigation budgets.
  - **F1-Score** at the validation-optimized operating threshold, plus **ROC-AUC** and **Brier Score**.

### 5.4 Explainable ML (SHAP) Architecture

- Uses `shap.TreeExplainer` over the uncalibrated XGBoost tree ensemble (explaining log-odds margin, with exact additivity verification: `abs(base_value + sum(shap_values) - raw_margin) < 1e-4`), paired with validation-calibrated risk probability mapping.
- **Honest Feature Dictionary**:
  - **PaySim**: Maps every feature to plain-English financial & graph meaning (e.g., `orig_out_deg_24h` -> *"Origin account distinct recipients in prior steps [t-24, t-1]"*).
  - **Elliptic**: Strictly names `feat_1` as `"Transaction Time Step (feat_1)"`, `feat_2..feat_94` as `"Anonymized Local Tx Feature #k (feat_k)"` (93 attributes), and `feat_95..feat_166` as `"Anonymized 1-Hop Aggregated Feature #k (feat_k)"` (72 attributes)—using exact observed feature boundaries verified at acquisition—while giving full semantic explanations to our **explicitly engineered NetworkX graph features** (`tx_in_degree_le_t`, `local_pagerank_le_t`, etc.).
- Computes `graph_contribution_ratio = sum(|shap_graph|) / sum(|shap_all|)` for every scored record so researchers and agents can quantify how much topology contributed vs. tabular features.

---

## 6. Database Schemas & Data Contracts

### 6.1 Neo4j Property Graph Schema (Strictly Isolated Ontologies)

Neo4j stores the two datasets under completely disjoint node labels, relationship types, constraints, and indexes. No query or constraint ever bridges `:PaySimAccount` and `:EllipticTx`.

```cypher
// === PAYSIM GRAPH ONTOLOGY (Account-Transfer Network) ===
CREATE CONSTRAINT paysim_account_unique IF NOT EXISTS
FOR (a:PaySimAccount) REQUIRE a.account_id IS UNIQUE;

CREATE INDEX paysim_account_prefix_idx IF NOT EXISTS
FOR (a:PaySimAccount) ON (a.account_prefix);

// Relationship :PAYSIM_TRANSFER properties:
//   record_id (str, cryptographically collision-resistant ps_{file_sha256}_{source_row_index:07d}_{row_sha256_16}),
//   source_row_index (int, 0 = first data row after header), file_sha256 (str, 64-hex), step (int),
//   tx_type (str), amount (float), oldbalance_orig (float), oldbalance_dest (float), split (str)
CREATE CONSTRAINT paysim_transfer_record_unique IF NOT EXISTS
FOR ()-[r:PAYSIM_TRANSFER]-() REQUIRE r.record_id IS UNIQUE;

CREATE INDEX paysim_transfer_step_idx IF NOT EXISTS
FOR ()-[r:PAYSIM_TRANSFER]-() ON (r.step);

// === ELLIPTIC GRAPH ONTOLOGY (Bitcoin Transaction-Flow Graph) ===
CREATE CONSTRAINT elliptic_tx_unique IF NOT EXISTS
FOR (t:EllipticTx) REQUIRE t.tx_id IS UNIQUE;

CREATE INDEX elliptic_tx_timestep_idx IF NOT EXISTS
FOR (t:EllipticTx) ON (t.time_step);

// Relationship :ELLIPTIC_FLOW properties:
//   edge_id (str, unique "{source_tx_id}->{target_tx_id}"; duplicate pairs rejected at ingestion),
//   source_time_step (int), target_time_step (int), is_cross_step (bool)
//   Note: Causal queries for a focal tx at time_step = t filter neighbor.time_step <= t,
//   preserving valid historical cross-step dependencies while blocking future nodes/edges (t' > t).
CREATE CONSTRAINT elliptic_flow_edge_unique IF NOT EXISTS
FOR ()-[r:ELLIPTIC_FLOW]-() REQUIRE r.edge_id IS UNIQUE;
```

> [!NOTE]
> **Neo4j Docker Compose Runtime & Scale Guardrail**:
> - **Docker Compose Provisioning (No Local Install Required)**: `docker-compose.yml` provisions `neo4j` (`neo4j:5.26-community`) with persistent named volumes (`neo4j_data:/data`, `neo4j_logs:/logs`, `neo4j_import:/var/lib/neo4j/import`), environment-driven credentials (`NEO4J_USER` / `NEO4J_PASSWORD` from `.env`, zero hardcoded secrets in code), configurable host ports (`NEO4J_HTTP_PORT`, `NEO4J_BOLT_PORT`), memory tuning (`NEO4J_HEAP_INITIAL`, `NEO4J_HEAP_MAX`, `NEO4J_PAGECACHE`), and a Bolt/Cypher `healthcheck`.
> - **Lifecycle Commands**: Start via `docker compose up -d neo4j` and stop safely via `docker compose down` (preserving persistent named volumes).
> - **PaySim Ingestion Profiles**: Loading all 6.36M transfers blindly can overwhelm a developer container. Neo4j ingestion supports configurable profiles (`INGEST_PAYSIM_PROFILE=dev_window|test_plus_alerts|full`) using batched `UNWIND` (`batch_size=5000`), guaranteeing validation/test investigative windows plus k-hop neighborhoods of flagged records while Parquet + Pandas handle full-scale 6.36M feature computation.

### 6.2 SQLite Operational, Case & Audit Schema (`data/db/aml_ops.db`)

SQLite (Python stdlib `sqlite3` in `WAL` mode, behind a clean Repository abstraction) stores operational metadata, scored alert queues, LangGraph case traces, analyst dispositions, and audit logs with zero extra database container overhead.

```sql
PRAGMA journal_mode = WAL;
PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS datasets_registry (
    dataset_id          TEXT PRIMARY KEY,          -- 'paysim' | 'elliptic'
    graph_ontology      TEXT NOT NULL,             -- 'account_transfer_network' | 'transaction_dependency_graph'
    file_sha256         TEXT NOT NULL,             -- Complete 64-hex raw file SHA-256 (or deterministic manifest SHA-256 for multi-file Elliptic)
    file_checksums_json TEXT NOT NULL,             -- Per-file 64-hex SHA-256 map for all raw CSV files
    raw_record_count    INTEGER NOT NULL,
    train_cutoff        INTEGER NOT NULL,
    val_cutoff          INTEGER NOT NULL,
    proxy_caveat        TEXT NOT NULL,
    ingested_at         TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS scored_records (
    dataset_id              TEXT NOT NULL,
    record_id               TEXT NOT NULL,
    split                   TEXT NOT NULL,         -- 'train' | 'val' | 'test'
    temporal_index          INTEGER NOT NULL,
    entity_focus_label      TEXT NOT NULL,
    model_run_id            TEXT NOT NULL,
    feature_track           TEXT NOT NULL,         -- 'pre_tx_causal' | 'full_graph' | etc.
    raw_probability         REAL NOT NULL,
    calibrated_probability  REAL NOT NULL,
    risk_score              REAL NOT NULL,         -- 0.0 .. 100.0
    risk_tier               TEXT NOT NULL,         -- 'LOW' | 'MEDIUM' | 'HIGH' | 'CRITICAL'
    graph_contrib_ratio     REAL NOT NULL,
    shap_summary_json       TEXT NOT NULL,         -- Serialized top-k ShapFeatureAttribution list (zero ground truth)
    scored_at               TEXT NOT NULL,
    PRIMARY KEY (dataset_id, record_id, model_run_id)
);
CREATE INDEX IF NOT EXISTS idx_scored_queue
    ON scored_records (dataset_id, risk_score DESC, split, risk_tier);

-- Dedicated ground-truth table accessed ONLY by EvaluationLabelRepository (never injected into inference, API case/alert DTOs, or agents)
CREATE TABLE IF NOT EXISTS evaluation_labels (
    dataset_id              TEXT NOT NULL,
    record_id               TEXT NOT NULL,
    split                   TEXT NOT NULL,
    proxy_ground_truth      TEXT NOT NULL,         -- '0'/'1' (PaySim) or 'illicit'/'licit'/'unknown' (Elliptic; 'unknown' never mapped to 'licit')
    label_source            TEXT NOT NULL,
    created_at              TEXT NOT NULL,
    PRIMARY KEY (dataset_id, record_id)
);
CREATE INDEX IF NOT EXISTS idx_eval_labels_split
    ON evaluation_labels (dataset_id, split, proxy_ground_truth);

CREATE TABLE IF NOT EXISTS investigations (
    investigation_id        TEXT PRIMARY KEY,      -- UUIDv4
    dataset_id              TEXT NOT NULL,
    record_id               TEXT NOT NULL,
    model_run_id            TEXT NOT NULL,
    execution_mode          TEXT NOT NULL,         -- Source of the official report: 'deterministic' | 'llm' | 'mixed' | 'deterministic_fallback'
    status                  TEXT NOT NULL,         -- 'RUNNING' | 'COMPLETED' | 'FAILED'
    grounding_verified      INTEGER NOT NULL,      -- 0 or 1
    grounding_warnings_json TEXT NOT NULL,
    recommended_action      TEXT NOT NULL,
    final_report_json       TEXT NOT NULL,         -- Serialized InvestigationReport
    analyst_disposition     TEXT,                  -- 'CONFIRMED_SUSPICIOUS' | 'FALSE_POSITIVE' | 'ESCALATED' | 'PENDING'
    analyst_notes           TEXT,
    created_at              TEXT NOT NULL,
    updated_at              TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_inv_record
    ON investigations (dataset_id, record_id, created_at DESC);

CREATE TABLE IF NOT EXISTS agent_execution_traces (
    trace_id            TEXT PRIMARY KEY,
    investigation_id    TEXT NOT NULL REFERENCES investigations(investigation_id) ON DELETE CASCADE,
    step_order          INTEGER NOT NULL,
    agent_name          TEXT NOT NULL,             -- 'triage_agent' | 'explainability_agent' | 'compliance_agent' | 'supervisor_narrator_agent'
    iteration           INTEGER NOT NULL DEFAULT 1,
    input_digest_json   TEXT NOT NULL,
    output_payload_json TEXT NOT NULL,
    latency_ms          REAL NOT NULL,
    token_usage_json    TEXT,
    created_at          TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS audit_logs (
    event_id        INTEGER PRIMARY KEY AUTOINCREMENT,
    actor           TEXT NOT NULL,                 -- 'system' | 'agent:supervisor' | 'analyst'
    action          TEXT NOT NULL,
    dataset_id      TEXT,
    record_id       TEXT,
    investigation_id TEXT,
    details_json    TEXT NOT NULL,
    created_at      TEXT NOT NULL
);
```

### 6.3 Analytical Parquet & MLflow Artifact Contracts

- `data/processed/{dataset_id}/splits/{train,val,test}.parquet`: Strict chronological partitions (`paysim` includes `record_id`, `source_row_index`, `step`; `elliptic` includes `txId`, `time_step` — labels stored separately).
- `data/processed/{dataset_id}/labels_metadata.parquet`: Isolated evaluation/training ground-truth targets (`isFraud` for PaySim; `class` in `{"1", "2", "unknown"}` for Elliptic—never joined into inference matrices or agent inputs).
- `data/processed/{dataset_id}/features/{track}_{split}.parquet`: Strictly label-free engineered feature matrices indexed by `record_id` + `temporal_index`.
- **MLflow Tracking Scope**: Phase 01 prepares `.env.example` / Pydantic `Settings` configuration (`MLFLOW_TRACKING_URI`, experiment names) only; provisioning the containerized MLflow server (`docker/mlflow.Dockerfile` / Compose `mlflow` service) is deferred to **Phase 04 (MLOps & Modeling)** and **Phase 08 (Deployment)**. When active, MLflow logs parameters (`dataset_id`, `feature_track`, `scale_pos_weight`, `train_cutoff`, `val_cutoff`, `random_seed`), metrics (`pr_auc`, `roc_auc`, `recall_at_fpr_01`, `precision_at_100`, `brier_score`, `ece`), model binaries (`xgboost`, `calibrator.pkl`), global SHAP summary JSON, and per-timestep drift metrics CSV.

---

## 7. Four-Agent LangGraph Architecture & Communication Design

### 7.1 Graph Topology & Control Flow

```mermaid
flowchart TD
    START(["START (CanonicalRiskAssessment + Subgraph)"]) --> TRIAGE["Agent 1: triage_agent (Graph & Structural Anomaly)"]
    START --> EXPLAIN["Agent 2: explainability_agent (SHAP Attribution Synthesis)"]
    TRIAGE --> COMP["Agent 3: compliance_agent (AML Typology & Caveats)"]
    EXPLAIN --> COMP
    COMP --> SUP["Agent 4: supervisor_narrator_agent (Narrative + Grounding Gate)"]
    SUP --> COND{"Grounding Gate Passed?"}
    COND -->|"Yes"| END_NODE(["END (Verified InvestigationReport)"])
    COND -->|"No & retry_count == 0"| COMP
    COND -->|"No & retry_count >= 1"| END_NODE
```

```mermaid
sequenceDiagram
    participant API as FastAPI SSE Endpoint
    participant LG as LangGraph Orchestrator
    participant A1 as Agent 1 (Triage)
    participant A2 as Agent 2 (Explainability)
    participant A3 as Agent 3 (Compliance)
    participant A4 as Agent 4 (Supervisor Gate)
    participant VER as Deterministic Verifier

    API->>LG: Invoke(record_id, CanonicalRiskAssessment)
    par Independent Evidence Analysis
        LG->>A1: Analyze graph ontology & topology metrics
        LG->>A2: Analyze SHAP attributions & feature groups
    end
    A1-->>LG: TriageFindings (typed StructuredPropositions + entity-bound evidence_refs)
    A2-->>LG: ExplainabilityReport (typed StructuredPropositions + entity-bound evidence_refs)
    LG->>A3: Synthesize TriageFindings + ExplainabilityReport + typologies.yaml
    A3-->>LG: ComplianceAssessment (rule/disposition propositions + caveats)
    LG->>A4: Compile InvestigationReport from verified GroundedClaims & canonical templates
    A4->>VER: Validate allowlisted predicates, entity-path binding, proposition values, contradictions & closed-world prose
    alt Verification Fails & retry_count == 0
        VER-->>LG: Proposition/entity mismatch, contradiction, or unsupported fact -> retry_count += 1
        LG->>A3: Revise assessment with correction feedback
    else Verification Passes or Retry Exhausted
        VER-->>A4: Groundedness badge + structured verification diagnostics
        A4-->>API: Final InvestigationReport + Agent Traces
    end
```

### 7.2 Shared Typed State, Canonical Naming & Agent Responsibilities

All agent identifiers, LangGraph node names, SQLite `agent_execution_traces.agent_name` values, and Python module names follow an exact 1-to-1 naming convention:

| Agent # | Canonical `agent_name` & LangGraph Node | Python Module (`backend/src/agents/nodes/`) | Structured Output Schema |
| :--- | :--- | :--- | :--- |
| **Agent 1** | `triage_agent` | `triage_agent.py` | `TriageFindings` |
| **Agent 2** | `explainability_agent` | `explainability_agent.py` | `ExplainabilityReport` |
| **Agent 3** | `compliance_agent` | `compliance_agent.py` | `ComplianceAssessment` |
| **Agent 4** | `supervisor_narrator_agent` | `supervisor_narrator_agent.py` | `InvestigationReport` |

```python
PredicateName = Literal[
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
    "MATCHES_TYPOLOGY_RULE",
    "RECOMMENDS_DISPOSITION",
]

class EvidenceReference(BaseModel):
    record_id: str                           # Must match the EXACT owning entity of source_path (focal record, node, or edge)
    source_path: str                         # Deterministic dotted/indexed path into CanonicalRiskAssessment
    expected_value: float | int | str | bool

class StructuredProposition(BaseModel):
    subject_id: str                          # Exact entity ID (focal record_id, account_id, tx_id, or edge_id)
    predicate: PredicateName                 # Strictly constrained to the allowlisted predicate vocabulary
    operator: Literal["==", "!=", ">=", "<=", ">", "<", "in"]
    value: float | int | str | bool | list[str]
    unit: str | None = None                  # e.g., "score_0_100", "currency_units", "step", "log_odds", "ratio"
    attribute_key: str | None = None         # Required for feature-scoped predicates (e.g., top_attributions[k].feature_name)

class GroundedClaim(BaseModel):
    claim_id: str
    section: Literal["executive_summary", "typology_mapping", "recommended_next_steps", "triage", "explainability"]
    proposition: StructuredProposition
    evidence_refs: list[EvidenceReference] = Field(min_length=1)
    rendered_statement: str                  # Deterministically compiled from `proposition` via canonical sentence templates

class SentenceClaimBinding(BaseModel):
    section: Literal["executive_summary", "typology_mapping", "recommended_next_steps"]
    sentence_index: int
    text: str                                # Strictly rendered from or equivalent to linked verified propositions (zero added facts)
    supporting_claim_ids: list[str] = Field(min_length=1)

class TypologyMappingItem(BaseModel):
    typology_id: str                         # Key in config/typologies.yaml
    typology_label: str
    rationale: str
    supporting_claim_ids: list[str] = Field(min_length=1)

class RecommendedStepItem(BaseModel):
    action_code: Literal["DISMISS_LOW_RISK", "MONITOR", "ENHANCED_DUE_DILIGENCE", "ESCALATE_STR_REVIEW"]
    instruction: str
    supporting_claim_ids: list[str] = Field(min_length=1)

class InvestigationReport(BaseModel):
    executive_summary: str
    summary_claims: list[GroundedClaim] = Field(min_length=1)
    typology_mapping: list[TypologyMappingItem] = Field(min_length=1)
    typology_claims: list[GroundedClaim] = Field(min_length=1)
    recommended_next_steps: list[RecommendedStepItem] = Field(min_length=1)
    next_step_claims: list[GroundedClaim] = Field(min_length=1)
    sentence_bindings: list[SentenceClaimBinding] = Field(min_length=1)
    limitations_and_uncertainty: str         # Includes mandatory dataset proxy-label disclaimer

class InvestigationState(TypedDict):
    investigation_id: str
    assessment: CanonicalRiskAssessment          # Read-only raw quantitative & graph truth (zero ground-truth labels)
    typology_rules: dict                         # Deterministic rules loaded from config/typologies.yaml
    triage_findings: dict | None                 # Output of Agent 1 (triage_agent)
    explainability_report: dict | None           # Output of Agent 2 (explainability_agent)
    compliance_assessment: dict | None           # Output of Agent 3 (compliance_agent)
    final_report: dict | None                    # Output of Agent 4 (supervisor_narrator_agent)
    grounding_passed: bool
    grounding_warnings: list[str]
    retry_count: int
    traces: Annotated[list[dict], operator.add]  # Append-only execution audit reducer
```

1. **Agent 1 (`triage_agent`, `nodes/triage_agent.py`)**:
   - **Ontology-Specific Prompts & Metrics**:
     - For `account_transfer_network` (PaySim): Inspects prior-step (`step_prior < t`) sender/receiver degree skew, prior-step rapid pass-through indicators, balance depletion (`amount / oldbalanceOrg`), short cycles, and merchant counterparty patterns. Emits `TriageFindings` as allowlisted `StructuredProposition` claims bound strictly to the exact owning `subgraph.nodes[i]` (`account_id`) or `subgraph.edges[j]` (`record_id`).
     - For `transaction_dependency_graph` (Elliptic): Inspects UTXO peeling/fan-out chains, local PageRank/k-core position within the causal prefix graph $G_{\le t}$ (including cross-timestep historical edges $\le t$), ego-net density, and structural topology—with all node labels strictly `"masked_for_inference"` and explicitly forbidden from treating transaction nodes as bank accounts.
2. **Agent 2 (`explainability_agent`, `nodes/explainability_agent.py`)**:
   - Runs in parallel with `triage_agent` so SHAP interpretation is unbiased by narrative framing.
   - Emits `StructuredProposition` claims (`HAS_RISK_SCORE`, `HAS_CALIBRATED_PROBABILITY`, `HAS_RISK_TIER`, `HAS_SHAP_BASE_VALUE`, `HAS_SHAP_ATTRIBUTION`, `HAS_FEATURE_RAW_VALUE`, `HAS_GRAPH_CONTRIBUTION_RATIO`) bound to `assessment.record_id` at `top_attributions[k]` / root fields. Flags when Elliptic predictions rely predominantly on anonymized features `feat_2..feat_166` vs. explicit auditable NetworkX topology features.
3. **Agent 3 (`compliance_agent`, `nodes/compliance_agent.py`)**:
   - Cross-references `triage_agent` + `explainability_agent` verified propositions against `config/typologies.yaml` (e.g., *Layering / Rapid Pass-Through*, *Structuring / Smurfing*, *Peeling Chain*, *Hub Mixing Proxy*), emitting `MATCHES_TYPOLOGY_RULE` and `RECOMMENDS_DISPOSITION` propositions anchored to the prerequisite evidence references.
   - Explicitly evaluates benign alternative explanations (e.g., high-volume merchant settlement in PaySim, exchange batch payout in Elliptic) and injects mandatory dataset proxy disclaimers.
4. **Agent 4 (`supervisor_narrator_agent`, `nodes/supervisor_narrator_agent.py`)**:
   - Compiles `InvestigationReport` strictly from the verified `StructuredProposition` claims (`summary_claims`, `typology_claims`, `next_step_claims`), rendering every factual sentence in `executive_summary`, `typology_mapping`, and `recommended_next_steps` deterministically from canonical predicate templates and registering `sentence_bindings`. Narrative prose may only summarize or connect verified propositions and must never introduce new factual assertions, values, or identifiers.
   - Invokes `verifier.py` before accepting the final report; triggers at most 1 bounded revision loop (`retry_count < 1`) back to `compliance_agent` if any validation rule fails.

### 7.3 Enforceable Structured Proposition & Citation Verification (`verifier.py`)

Rather than relying on free-text entailment heuristics, `verifier.py` enforces **typed, deterministic predicate validation** and **closed-world narrative compilation**:

1. **Primary Verification — Typed Proposition, Entity-Path Binding & Contradiction Rules**:
   - **Allowlisted Predicate & Path-Compatibility Rules (`PREDICATE_REGISTRY`)**: Every `StructuredProposition.predicate` must appear in the allowlisted `PredicateName` vocabulary, and every `EvidenceReference.source_path` must match the allowed path specification for that predicate (e.g., `TRANSFER_HAS_AMOUNT` requires `subgraph.edges[*].amount` and optional `unit == "currency_units"`; `TX_HAS_LOCAL_PAGERANK` requires `subgraph.nodes[*].local_pagerank`; `HAS_SHAP_ATTRIBUTION` requires `attribute_key == resolved.feature_name` on `top_attributions[k].shap_value`).
   - **Entity-to-Path Binding (Zero Cross-Entity Misattribution)**: `verifier.py` traverses `EvidenceReference.source_path` safely on `state["assessment"]` (dotted fields and integer list indices only; zero `eval`) and asserts `ref.record_id == owning_entity_id(source_path)` AND `proposition.subject_id == ref.record_id` (root/SHAP $\to$ `assessment.record_id`; `subgraph.nodes[i]` $\to$ `account_id`/`tx_id`; `subgraph.edges[j]` $\to$ `record_id`/`edge_id`). Mismatches fail immediately with `ENTITY_PATH_MISMATCH`.
   - **Proposition-to-Assessment Consistency**: Verifies `ref.expected_value` matches the resolved field value (`abs(a - b) <= 1e-4` for floats), AND evaluates `proposition.operator(resolved_value, proposition.value) is True` (rejecting distorted thresholds or fabricated inequalities as `PROPOSITION_MISMATCH`). For `MATCHES_TYPOLOGY_RULE` and `RECOMMENDS_DISPOSITION`, deterministically re-evaluates prerequisite metric thresholds against `config/typologies.yaml` and risk-tier policy.
   - **Cross-Claim Contradiction Detection**: Checks all propositions sharing `(subject_id, predicate, attribute_key)` and rejects mutually contradictory assertions (e.g., conflicting equality values, infeasible numeric intervals such as `> 80` alongside `< 40`, or conflicting disposition actions).
   - **Closed-World Narrative Compilation Gate**: Requires every factual sentence across `executive_summary`, `typology_mapping[*].rationale`, and `recommended_next_steps[*].instruction` to be linked in `sentence_bindings` and match the deterministic canonical rendering of its linked verified `GroundedClaim` propositions (with zero ungrounded qualitative or factual assertions outside the verified proposition set).
   - **Ground-Truth & Disclaimer Gate**: Verifies zero ground-truth label tokens/fields appear in claims or paths and confirms mandatory proxy-label caveats are present.
2. **Supplementary Verification — Prose Consistency Scan**:
   - As a secondary safeguard only, regex/pattern checks inspect prose to catch any stray unreferenced entity IDs or contradicting numeric values.

### 7.4 LLM Provider Abstraction & Offline Decoupling (`backend/src/agents/providers/`)
   - **Environment-Driven Provider Selection**: Controlled exclusively via `.env` (`LLM_PROVIDER=deterministic|gemini|ollama|openai`, `GEMINI_API_KEY`, `GEMINI_MODEL`, `OLLAMA_BASE_URL`, `OLLAMA_MODEL`, `OPENAI_API_KEY`, `OPENAI_MODEL`, `LLM_TEMPERATURE`, `LLM_TIMEOUT_SECONDS`). Zero API keys or model names are hardcoded in source files.
   - **Gemini**: a failed or over-quota request falls back to the deterministic provider, and every trace records the provider that answered.
   - **Local LLM Provider (`ollama_adapter.py`)**: Uses a lightweight `httpx` JSON-schema completion adapter targeting Ollama's local `/api/chat` endpoint (`http://localhost:11434` locally or `http://host.docker.internal:11434` from containers), validating all agent outputs against Pydantic schemas.
   - **Optional Separate Adapter (`openai_adapter.py`)**: Isolated adapter targeting OpenAI's `/v1/chat/completions` API only when explicitly configured via `LLM_PROVIDER=openai` and `OPENAI_API_KEY`.
   - **Deterministic Offline Mode (`deterministic.py`)**: Executes the full four-agent LangGraph graph (`triage_agent`, `explainability_agent`, `compliance_agent`, `supervisor_narrator_agent`) and groundedness `verifier.py` using deterministic rule/template synthesis over quantitative NetworkX/Neo4j subgraph stats, SHAP attributions, and `config/typologies.yaml`.
   - **Zero LLM Dependency for Core ML/Graph & CI**: Graph analytics (NetworkX, Neo4j), feature engineering, XGBoost training/calibration, SHAP explanations, and **all automated Pytest suites** run with zero LLM connection.

---

## 8. Backend API Architecture (FastAPI)

All endpoints live under `/api/v1`, validate I/O with Pydantic v2, attach `X-Request-ID` correlation headers, and return structured RFC 7807 error objects (`type`, `title`, `status`, `detail`, `request_id`).

| Method | Endpoint | Purpose | Key Request / Query Params | Response Model |
| :--- | :--- | :--- | :--- | :--- |
| `GET` | `/api/v1/health` | Liveness & dependency readiness | — | `HealthResponse` (API, Neo4j, SQLite, MLflow, LLM mode) |
| `GET` | `/api/v1/datasets` | List datasets, split bounds & semantic caveats | — | `list[DatasetMetadataResponse]` |
| `POST` | `/api/v1/datasets/{dataset_id}/ingest` | Trigger background validation/Neo4j sync | `IngestRequest` (`profile`, `dry_run`, `skip_neo4j`) | `JobStatusResponse` (`202 Accepted`) |
| `GET` | `/api/v1/datasets/jobs/{job_id}` | Poll background ingestion job status | `job_id` | `JobStatusResponse` |
| `GET` | `/api/v1/models` | List MLflow runs & baseline/ablation metrics | `dataset_id`, `feature_track` | `list[ModelRunSummary]` |
| `GET` | `/api/v1/models/{run_id}/evaluation` | Full metrics, `per_step_drift`, calibration, global SHAP | — | `ModelEvaluationDetail` |
| `GET` | `/api/v1/evaluation/labels/{dataset_id}/{record_id}` | Isolated research-audit ground truth (`EvaluationLabelRepository`, gated by env flag) | — | `EvaluationLabelAuditDTO` (`403` when disabled) |
| `GET` | `/api/v1/alerts` | Paginated, sortable triage queue (zero ground-truth fields) | `dataset_id`, `split`, `risk_tier`, `min_score`, `sort_by`, `sort_order`, `page`, `page_size` | `PaginatedAlertsResponse` |
| `POST` | `/api/v1/analyze` | Score & explain record via Common Interface | `AnalyzeRequest` (`dataset_id`, `record_id`, `hops`) | `CanonicalRiskAssessment` |
| `GET` | `/api/v1/cases/{dataset_id}/{record_id}` | Full case packet: score, SHAP, subgraph, patterns, latest investigation | `hops` (1..3), `max_nodes`, `top_k` | `CaseDetailResponse` |
| `GET` | `/api/v1/graph/{dataset_id}/{record_id}` | Ontology-specific bounded k-hop subgraph | `hops` (1..3), `max_nodes` ($\le 200$) | `GraphSubgraphPayload` |
| `GET` | `/api/v1/patterns/{dataset_id}/{record_id}` | Deterministic 6-motif graph pattern report | `hops` (1..3), `max_nodes` ($\le 200$) | `PatternDetectionReport` |
| `GET` | `/api/v1/investigations` | Paginated list of persisted investigations | `dataset_id`, `record_id`, `page`, `page_size` | `PaginatedInvestigationsResponse` |
| `POST` | `/api/v1/investigations/{dataset_id}/{record_id}/run` | Start 4-agent LangGraph investigation | `InvestigationRunRequest` (`mode`: `auto\|deterministic`) | `InvestigationDetailResponse` |
| `GET` | `/api/v1/investigations/{investigation_id}/stream` | Server-Sent Events (SSE) live agent step stream | — | `text/event-stream` (`agent_started`, `agent_completed`, `done`) |
| `PATCH` | `/api/v1/investigations/{investigation_id}/disposition` | Human-in-the-loop analyst sign-off + audit log | `DispositionRequest` (`disposition`, `notes`, `actor`) | `InvestigationDetailResponse` |
| `GET` | `/api/v1/reports` | Paginated list of available SAR reports | `dataset_id`, `page`, `page_size` | `PaginatedReportsResponse` |
| `GET` | `/api/v1/reports/{investigation_id}` | Preview structured 12-section SAR JSON report | `investigation_id` | `StructuredSarReport` |
| `GET` | `/api/v1/reports/{investigation_id}/export` | Download verified SAR report attachment | `format` (`json\|html\|pdf`) | JSON / Jinja2 HTML / PDF download |

---

## 9. Frontend Architecture (React + TypeScript + Tailwind CSS + Cytoscape.js + Recharts)

### 9.1 Pages & Layout Hierarchy
- **Global Shell**: Persistent top bar with **Dataset Context Switcher** (`PaySim — Account Network` vs. `Elliptic — Bitcoin Tx Graph`), **Ontology Indicator Pill**, **Research Audit Overlay Toggle** (default blind; when enabled and allowed by server config, fetches isolated `/api/v1/evaluation/labels/...` separately from inference/case DTOs), and an unmistakable **Research Disclaimer Banner** clarifying proxy-label semantics.
1. **Overview & Posture (`/`)**:
   - Dataset statistics, split coverage, alert volume by risk tier, temporal risk/class distribution chart (Recharts `AreaChart` / `ComposedChart`), and quick links to top critical alerts.
2. **Alert Triage Queue (`/alerts`)**:
   - Server-paginated table filtering by `risk_tier`, `split` (`val`/`test`), `min_score`, and investigation status. Displays `record_id`, `entity_focus_label`, calibrated `risk_score`, `graph_contrib_ratio`, top SHAP factor, and one-click jump to workbench.
3. **Case & Graph Investigation Workbench (`/cases/:dataset/:recordId`)**:
   - **Left/Top — Ontology-Aware Cytoscape.js Explorer (`GraphExplorer.tsx`)**:
     - Dynamically switches stylesheet & inspector fields by `graph_ontology` discriminated union:
       - **PaySim (`account_transfer_network`)**: Circular customer nodes vs. square merchant nodes; edge thickness scaled by $\log(1 + \text{amount})$; focal transfer highlighted in amber/crimson; node tooltip shows account balance & rolling degree.
       - **Elliptic (`transaction_dependency_graph`)**: Hexagonal transaction nodes colored by risk tier (`label_at_evaluation="masked_for_inference"`; `unknown` never merged into `licit`); directed arrows strictly labeled *"UTXO Payment Flow"* (never *"transfer"* or *"account"*); node inspector shows `time_step`, `in_degree`, `out_degree`, `local_pagerank`, and cross-step edge flags.
     - Interactive controls: Hop slider (`1–3`), layout picker (`cose`, `breadthfirst`, `concentric`), node/edge detail drawer.
   - **Right/Bottom — XAI & Multi-Agent Panel**:
     - **Recharts SHAP Attribution Waterfall (`ShapWaterfallChart.tsx`)**: Diverging horizontal bars (`+risk` red, `-risk` blue) + `FeatureGroupBreakdown` donut/bar comparing tabular vs. explicit graph topology contribution.
     - **4-Agent LangGraph Inspector (`AgentTimeline.tsx`)**: Live SSE timeline (`triage_agent` + `explainability_agent` -> `compliance_agent` -> `supervisor_narrator_agent`), groundedness verification pill (`Verified` / warnings) with clickable structured `EvidenceReference` inspector, full structured JSON/Markdown report tabs, and **Analyst Disposition Form** (`DispositionPanel.tsx`).
4. **Model & XAI Observatory (`/models`)**:
   - Recharts comparison across Rule Baseline, Logistic Regression, XGBoost (Tabular-Only), and XGBoost (Tabular + Graph): **PR Curves**, **Calibration Reliability Diagrams**, **Elliptic Per-Timestep Stability (Steps 35–49)**, and **Global SHAP Importance**.

### 9.2 Local Frontend Tooling & Deployment Boundary
- **Windows Local Development**: All frontend CLI workflows use `npm.cmd` (`npm.cmd install`, `npm.cmd run dev`, `npm.cmd run build`, `npm.cmd test`) without modifying Windows PowerShell execution policies.
- **Containerized Frontend Build**: `docker/frontend.Dockerfile` (multi-stage Node build + Nginx serving/API proxy) is introduced during the deployment phase (Phase 07/08) rather than Phase 01 so early backend/ML iteration stays lightweight.

---

## 10. Testing & Research Evaluation Strategy

### 10.1 Automated Software & Integrity Tests (`pytest` + Vitest)
1. **Ontology, Contract, Record Identity & Edge Identity Tests**:
   - Verify `PaySimAccountGraphPayload` and `EllipticTxGraphPayload` cannot parse or deserialize cross-domain nodes/edges; verify API rejects cross-dataset queries.
   - Verify PaySim `record_id` (`ps_{file_sha256}_{source_row_index:07d}_{row_sha256_16}`) embeds the **complete 64-hex source CSV `file_sha256`**, `source_row_index` (explicitly verifying `0` is the first data row immediately after the CSV header prior to sorting/filtering), and 16-hex full-row SHA-256 over all 11 columns; verify distinct CSV versions produce distinct `file_sha256` prefixes, identical re-ingestion yields bit-identical IDs, and duplicate `record_id` triggers fail-fast `IntegrityError`.
   - Verify Elliptic `EllipticFlowEdge.edge_id` (`f"{source_tx_id}->{target_tx_id}"`) uniqueness across ingestion, NetworkX `nx.DiGraph`, and Neo4j `:ELLIPTIC_FLOW`, and assert negative test cases reject duplicate `(source_tx_id, target_tx_id)` pairs with fail-fast `IntegrityError`.
2. **Dataset Acquisition & Integrity Tests**: Verify dynamic CSV header/column inspection, cross-file `txId` checks, duplicate Elliptic edgelist row rejection, optional SHA-256 checksum matching/mismatch rejection, and ensure automatic download is never triggered without explicit confirmation.
3. **LLM Provider Isolation Tests**: Verify `deterministic`, `ollama`, and `openai` config parsing without hardcoded keys/models, confirm core ML/graph imports never require an LLM connection, and validate tests pass offline.
4. **Causal Anti-Leakage & Enforceable Ground-Truth Isolation Unit Tests (Mandatory Gate)**:
   - **PaySim Inter-Step Causality**: Construct synthetic PaySim timelines; mutate/inject transfers in **both** the same step ($t$) and future steps ($t + \Delta t$) and assert pre-transaction historical graph features at step $t$ are **bit-for-bit identical**.
   - **PaySim Target- & Flag-Label Exclusion (`isFraud` & `isFlaggedFraud`)**: Mutate `isFraud` (`0 <-> 1`) and `isFlaggedFraud` (`0 <-> 1`) on an otherwise identical PaySim input record and assert **both** `paysim_pre_tx_causal` and `paysim_full_record` model feature matrices `X` remain **bit-for-bit identical** (confirming zero `isFraud`/`isFlaggedFraud` columns in `X`, graph features, SHAP inputs, or operational/agent DTOs), while evaluating the `isFlaggedFraud` Rule Baseline separately in `src/ml/baselines.py`.
   - **Elliptic Batch Causal Prefix & Label Isolation**: Assert feature matrices contain zero label columns (`class`), `unknown` nodes remain present in $G_{\le t}$ and are never silently converted to `licit`, valid cross-timestep historical dependencies ($u \to v$ with $t_u < t_v \le t$) are preserved while edges/nodes with $t' > t$ are excluded, and `EllipticTxNode.label_at_evaluation` rejects anything other than `"masked_for_inference"`.
   - **Repository & DTO Boundary Enforcement**: Assert `proxy_ground_truth` does not exist on `scored_records`, `CanonicalRiskAssessment`, `InvestigationState`, or operational API responses; verify `EvaluationLabelRepository` is never imported in `src/features/`, `src/xai/`, `src/agents/`, or operational API routers.
   - **Split Isolation**: Assert scalers, calibrators, and operating thresholds raise an error if passed `test` rows during `.fit()`.
5. **SHAP Mathematical Consistency Tests**: Assert `abs(base_value + sum(all_shap) - raw_model_margin) < 1e-4` across test fixtures; assert Elliptic anonymized features `feat_2..feat_166` never emit fabricated domain names.
6. **Deterministic Multi-Agent, Typed Proposition & Entity-Path Grounding Tests**:
   - Run full 4-agent LangGraph graph (`triage_agent`, `explainability_agent`, `compliance_agent`, `supervisor_narrator_agent`) in `deterministic` mode on fixture cases and verify all `StructuredProposition` objects, `EvidenceReference` bindings, and canonically compiled `sentence_bindings` pass `verifier.py`.
   - **Negative Citation & Predicate-Allowlist Tests**: Assert `verifier.py` rejects (a) non-allowlisted `predicate` names, (b) empty `evidence_refs`, (c) invalid `source_path` or `source_path` incompatible with the declared `predicate`, (d) unknown `record_id`, and (e) mismatched `expected_value`.
   - **Negative Entity-Path Binding Tests (`ENTITY_PATH_MISMATCH`)**: Assert `verifier.py` rejects citations where `record_id` points to `node_A` (or `edge_1` or a neighbor node) while `source_path` resolves to `subgraph.nodes[k]` owned by `node_B`, `subgraph.edges[m]` owned by `edge_2`, or root `risk_score` owned by `assessment.record_id`.
   - **Negative Proposition-vs-Data Mismatch Tests (`PROPOSITION_MISMATCH`)**: Assert `verifier.py` rejects claims whose `StructuredProposition` (`operator`, `value`, or `subject_id`) fails against the cited `CanonicalRiskAssessment` data (e.g., `TRANSFER_HAS_AMOUNT >= 500000` citing an edge whose actual `amount` is `150.0`, or `MATCHES_TYPOLOGY_RULE` lacking required `config/typologies.yaml` prerequisites).
   - **Negative Contradictory Claims Tests**: Assert `verifier.py` rejects reports containing conflicting propositions on the same `(subject_id, predicate, attribute_key)` (e.g., `HAS_RISK_TIER == "CRITICAL"` alongside `HAS_RISK_TIER == "LOW"`, disjoint numeric inequalities, or conflicting `RECOMMENDS_DISPOSITION` decisions).
   - **Negative Unsupported Qualitative / Narrative Fact Tests**: Inject unsupported qualitative assertions containing **zero numbers and zero entity IDs** into `executive_summary`, `typology_mapping`, or `recommended_next_steps` (e.g., *"Account failed prior KYC checks"*, *"Customer controls offshore shell companies"*, or any prose diverging from verified canonical proposition templates) and assert `verifier.py` rejects the report and triggers the bounded retry/warning path.
7. **API & End-to-End Integration Tests**: Run FastAPI `TestClient` against SQLite temp DB + mocked/ephemeral Neo4j + tiny synthetic fixtures (`scripts/generate_fixtures.py`) verifying ingestion -> scoring -> subgraph -> investigation -> disposition persistence.

### 10.2 Academic Research Evaluation Protocol

| Track | Model Variants Evaluated | Controlled Comparison |
| :--- | :--- | :--- |
| **PaySim Ablation** | Rule Baseline (`isFlaggedFraud`), Logistic Regression (`balanced`), XGBoost (`paysim_pre_tx_causal`), XGBoost (`paysim_pre_tx_causal + ego_graph`), XGBoost (`paysim_full_record + ego_graph`) | Quantifies true gain of strict prior-step causal graph features vs. simulator balance artifacts |
| **Elliptic Ablation** | Logistic Regression (`feat_1..feat_94`), XGBoost (`feat_1..feat_94` local only), XGBoost (`feat_1..feat_166` paper features), XGBoost (`feat_1..feat_166 + explicit NetworkX causal topology`) | Quantifies marginal lift of explicit causal prefix graph features over anonymized 1-hop aggregates (end-of-timestep batch scope) |
| **Calibration & Thresholds** | Uncalibrated XGBoost vs. Platt vs. Isotonic (fit on Validation only) | Measured via ECE, Brier Score, Recall @ 1% FPR, Precision @ Top-100 |
| **Temporal Robustness** | Rolling per-step evaluation across PaySim `591..743` and Elliptic `35..49` | Exposes concept drift around Elliptic step 43 |
| **Agent Faithfulness Audit** | Typed proposition + entity-bound verifier pass rate across 50 sampled test cases | Target: **0% unflagged entity mismatch, proposition contradiction, or unsupported assertion** |

---

## 11. Technical Risks, Limitations & Mitigation Strategies

| Risk Category | Specific Risk / Limitation | Impact | Concrete Mitigation Strategy |
| :--- | :--- | :--- | :--- |
| **Label Validity** | PaySim (`isFraud`) and Elliptic (`illicit`) are proxy labels, not proven AML convictions | Overclaiming AML efficacy invalidates academic rigor | Enforce explicit `label_semantics_disclaimer` in schemas, agent prompts, API responses, and UI banners |
| **Elliptic Batch vs. Real-Time Scope** | Elliptic `feat_95..feat_166` and intra-step edges span a discrete ~2-week `time_step` | Claiming real-time transaction-level scoring on Elliptic would suffer intra-step leakage | Explicitly scope Elliptic as **end-of-timestep batch detection**; document exact exclusions needed for real-time streaming |
| **Simulator Leakage** | PaySim `newbalanceOrig`/`newbalanceDest` exhibit synthetic error patterns | Artificially inflated PR-AUC unrelated to real AML behavior | Maintain separate `pre_tx_causal` vs. `full_record` ablation tracks; document findings openly |
| **Temporal & Target Leakage** | Future or same-step PaySim transfers leaking into history; Elliptic future nodes/edges or ground-truth labels leaking into features/agents | Invalidates evaluation metrics | Chronological splits; PaySim strictly `step_prior < t`; Elliptic causal prefix $G_{\le t}$ + isolated `evaluation_labels` table + `masked_for_inference`; automated Pytest gate |
| **Elliptic Partial Labeling & Drift** | ~77% nodes are `unknown`; dark-market shutdown at step ~43 causes sharp concept drift; cross-timestep edges or duplicate raw edges may exist | Dropping `unknown` or isolating timesteps breaks connectivity; duplicate edges skew degrees | Retain `unknown` nodes in causal prefix $G_{\le t}$; preserve cross-timestep historical edges $\le t$; fail fast on duplicate edgelist pairs; report per-timestep metrics `35..49` |
| **Scale & Memory** | 6.36M PaySim rows can exhaust RAM in NetworkX or stall Neo4j bulk ingestion | OOM crashes during development or Docker runs | Vectorized causal Pandas/NumPy features for full scale; bounded 2-hop NetworkX ego graphs; configurable Neo4j ingestion profiles |
| **LLM Availability & Hallucination** | Local Ollama server may be absent in CI/tests, or LLM outputs may misattribute entities, contradict evidence, or insert unsupported qualitative claims | Unreliable investigations or subtle qualitative hallucinations | Typed `StructuredProposition` allowlist + entity-bound citation check + contradiction check + canonical closed-world narrative compilation in `verifier.py` + deterministic offline mode |
| **Environment Quirks** | Windows PowerShell execution policy blocks `npm.ps1`; Neo4j Docker memory limits | Friction during local setup and integration | Strictly use `npm.cmd` locally (no PowerShell policy changes); defer Docker frontend build to deployment phase; provision Neo4j in `docker-compose.yml` with explicit healthcheck & volumes |
| **Dataset Governance** | Unverified manual CSVs or accidental Git commits of multi-hundred-MB datasets | Corrupt pipelines or bloated repository history | Strict `.gitignore`, manual placement verification + dynamic schema/integrity/SHA-256 validator (`acquire_datasets.py`), explicit `--confirm` required for optional Kaggle CLI download |

---

## 12. Detailed Phased Development Roadmap

Each phase ends with concrete verification checks before advancing.

| Phase | Scope & Deliverables | Key Verification Gate |
| :--- | :--- | :--- |
| **Phase 01: Scaffolding, Contracts, Acquisition & Neo4j Infra** | Repo skeleton (including `notebooks/` placeholder), `.gitignore`, `pyproject.toml`, `.env.example` (including MLflow config keys only), `docker-compose.yml` (Neo4j with persistent volumes, env credentials, healthcheck, configurable ports), `config/` YAMLs, structured logging, Pydantic v2 `contracts.py`, `BaseDatasetAdapter`, SQLite schema (`datasets_registry.file_sha256`, `scored_records`, isolated `evaluation_labels`), `acquisition.py` + `scripts/acquire_datasets.py`, LLM provider adapters (`deterministic`, `ollama`, `openai`), `generate_fixtures.py` | `pytest` unit suite passes offline (`test_contracts_and_isolation.py`, `test_dataset_acquisition.py`, `test_llm_provider_config.py`); `docker compose up -d neo4j` reaches healthy state |
| **Phase 02: Dataset Ingestion, EDA Notebooks & Dual-Ontology Neo4j** | `paysim_adapter.py` (cryptographically collision-resistant `record_id` with full `file_sha256` & `source_row_index = 0` after header), `elliptic_adapter.py` (duplicate-edge `IntegrityError`, label isolation into `evaluation_labels` & `unknown` preservation), raw validators, chronological splitters, `neo4j_schema.py`, batched loader CLI (`run_ingestion.py`), plus Master's EDA notebooks (`notebooks/paysim_eda.ipynb`, `notebooks/elliptic_eda.ipynb`) | Both datasets ingest cleanly into Parquet splits, isolated `evaluation_labels` & isolated Neo4j subgraphs (`:PaySimAccount` vs. `:EllipticTx` with unique edge constraints); EDA notebooks execute cleanly |
| **Phase 03: Causal Feature, Pattern Detection & NetworkX Pipeline** | `paysim_features.py` (strictly `step_prior < t`, `pre_tx_causal` vs `full_record`), `elliptic_features.py` (batch end-of-timestep causal prefix graph $G_{\le t}$ preserving cross-step edges & `unknown` nodes, strictly label-free), deterministic **Graph Pattern Detection module** (`backend/src/graph/pattern_detector.py`: Layering, Smurfing, Cycles, Fan-in, Fan-out, Rapid Transfers with structured evidence), bounded k-hop extractors | Anti-leakage & pattern-detection unit tests pass (`test_temporal_leakage.py`, pattern unit tests); feature matrices persisted deterministically |
| **Phase 04: Modeling, Calibration, MLflow & SHAP** | Provision running MLflow tracking server (`docker/mlflow.Dockerfile` + Compose `mlops` profile), `baselines.py`, `trainer.py`, `calibration.py`, `evaluation.py`, `shap_engine.py`, `run_training.py`, `run_batch_scoring.py` | All ablation runs logged to MLflow; SHAP additivity tests pass; scored queue populated in SQLite without ground-truth columns |
| **Phase 05: Four-Agent LangGraph Investigation System** | `state.py` (`PredicateName`, `StructuredProposition`, `EvidenceReference`, `GroundedClaim`, `SentenceClaimBinding`, `InvestigationReport`), wired `providers/` (Ollama primary, OpenAI optional, deterministic offline), canonical nodes (`triage_agent`, `explainability_agent`, `compliance_agent`, `supervisor_narrator_agent`), proposition & entity-bound `verifier.py`, `graph.py` | End-to-end deterministic agent, `ENTITY_PATH_MISMATCH`, `PROPOSITION_MISMATCH`, contradiction & unsupported qualitative claim tests pass (`test_agents_deterministic.py`) |
| **Phase 06: FastAPI Backend, Reporting & SSE Streaming** | Complete FastAPI routers (`/health`, `/datasets`, `/models`, `/evaluation/labels` gated, `/alerts`, `/analyze`, `/cases`, `/graph`, `/investigations` + SSE + disposition + **SAR export `/export?format=json\|html\|pdf`**), `backend/src/reporting/sar_exporter.py` (JSON, Jinja2 HTML, PDF) | Integration tests (`test_api_endpoints.py`, `test_sar_exporter.py`, `test_pipeline_e2e_fixtures.py`) pass with 100% contract & ground-truth isolation validation |
| **Phase 07: React + TypeScript Investigator Workbench** | Vite + React + TS + Tailwind app built locally via `npm.cmd`, Overview, Alerts Queue, ontology-aware Cytoscape.js explorer, Recharts SHAP/Evaluation charts, Agent timeline, structured proposition/citation inspector, JSON/HTML/PDF SAR download & disposition UI | `tsc --noEmit`, `npm.cmd run build`, and UI verification against live API |
| **Phase 08: Deployment Containers, Academic Benchmarking & Final Polish** | `docker/frontend.Dockerfile` + `docker/api.Dockerfile` + full Compose deployment stack, full-dataset evaluation run, ablation tables, per-timestep drift plots, agent groundedness audit, `docs/` sync, reproducibility README | Reproducible end-to-end execution, Docker frontend/API/MLflow builds & thesis-ready artifact verification |

### 12.1 Planned Phase 01 Deliverables (Detailed Checklist — Strictly Scoped)
1. **Repository Hygiene & Configuration**:
   - `.gitignore` (explicitly excluding `data/raw/`, `data/processed/`, `data/artifacts/`, `data/db/`, `.env`), `.env.example` (env-driven Neo4j, MLflow config keys, Ollama, optional OpenAI, `ENABLE_EVALUATION_LABEL_ENDPOINT=false`, and dataset paths with zero hardcoded secrets or model names), `pyproject.toml`, `README.md` (with Neo4j Docker startup/shutdown, dataset manual placement, and Windows `npm.cmd` usage instructions), `notebooks/.gitkeep` placeholder for Phase 02 EDA notebooks (`paysim_eda.ipynb`, `elliptic_eda.ipynb`).
   - `config/datasets.yaml`, `config/typologies.yaml`, `config/models.yaml`.
2. **Docker Compose Neo4j Infrastructure (MLflow Service Deferred)**:
   - `docker-compose.yml` provisioning `neo4j` (`neo4j:5.26-community`) with persistent named volumes (`neo4j_data`, `neo4j_logs`, `neo4j_import`), env-based auth (`NEO4J_USER`, `NEO4J_PASSWORD`), configurable ports (`NEO4J_HTTP_PORT`, `NEO4J_BOLT_PORT`), memory settings, and an explicit health check.
   - **MLflow Scope in Phase 01**: Prepares configuration keys (`MLFLOW_TRACKING_URI`, experiment names) in `.env.example` and `config.py` only; provisioning the running MLflow tracking container is deferred to **Phase 04 (MLOps/Modeling)** and **Phase 08 (Deployment)**.
3. **Core Settings, Logging & Persistence Foundation**:
   - `backend/src/core/config.py` (Pydantic `BaseSettings`), `logging.py` (JSON structured logger), `exceptions.py`.
   - `backend/src/storage/sqlite_db.py` (initializing `datasets_registry` with `file_sha256` & `file_checksums_json`, `scored_records`, isolated `evaluation_labels`, `investigations`, `agent_execution_traces`, `audit_logs` in WAL mode).
4. **Canonical Transaction-Analysis Interface & Ontology Contracts**:
   - `backend/src/domain/enums.py`, `contracts.py` (discriminated union `PaySimAccountGraphPayload | EllipticTxGraphPayload`, cryptographically collision-resistant PaySim `record_id` using full 64-hex `file_sha256` + `source_row_index` [0 = first data row after header] + `row_sha256_16`, unique `EllipticFlowEdge.edge_id`, Elliptic `label_at_evaluation: Literal["masked_for_inference"]`, zero ground-truth fields in operational DTOs), and `adapters.py` (`BaseDatasetAdapter` + registry).
5. **Dataset Acquisition, Verification & Synthetic Fixture Tooling**:
   - `backend/src/datasets/acquisition.py` + `scripts/acquire_datasets.py`: manual acquisition instructions, file existence checks, dynamic CSV schema inspection (including Elliptic column-width, finite-value, and duplicate-edge `IntegrityError` checks), PaySim & Elliptic integrity checks, full-file SHA-256 digest generation & optional trusted checksum validation, and strictly explicit opt-in Kaggle CLI download (`--download --confirm`, never automatic).
   - `scripts/generate_fixtures.py`: generates small deterministic synthetic PaySim & Elliptic CSV fixtures under `data/fixtures/` for fast offline testing.
6. **LLM Provider Abstraction Skeleton**:
   - `backend/src/agents/providers/` (`base.py`, `deterministic.py`, `ollama_adapter.py`, `openai_adapter.py`, `factory.py`) wired via env vars with zero LLM dependency in core graph/ML layers.
7. **Phase 01 Pytest Suite**:
   - `tests/unit/test_contracts_and_isolation.py`, `tests/unit/test_dataset_acquisition.py`, `tests/unit/test_llm_provider_config.py` — all running offline without Neo4j or external LLM services required.

---

## 13. Architecture Consistency Confirmations & Phase Status

1. **Consistency Check**: All sections align on strict PaySim `isFraud` and `isFlaggedFraud` exclusion from **both** `paysim_pre_tx_causal` and `paysim_full_record` model feature matrices (isolating `isFraud` solely in `evaluation_labels` / `labels_metadata.parquet` and confining `isFlaggedFraud` solely to the separate Rule Baseline), cryptographically collision-resistant PaySim `record_id` (`ps_{file_sha256}_{source_row_index:07d}_{row_sha256_16}` with `source_row_index = 0` at first data row after header and full 64-hex `file_sha256` provenance), strict unique Elliptic `edge_id` (`IntegrityError` on duplicate pairs across ingestion/NetworkX/Neo4j/verifier), entity-bound `EvidenceReference.source_path` (`ENTITY_PATH_MISMATCH`), typed `StructuredProposition` allowlists + deterministic validation + canonical closed-world narrative compilation across all report sections, Elliptic's **end-of-timestep batch detection** scope, enforceable `evaluation_labels` / `EvaluationLabelRepository` isolation, dynamically verified Elliptic schema (`feat_1..feat_166`), strict PaySim prior-step causality (`step_prior < t`), Elliptic causal prefix graphs $G_{\le t}$, canonical agent naming, Phase 01 MLflow config-only scope, and the three integrated Master's additions (`notebooks/` EDA in Phase 02, `pattern_detector.py` in Phase 03, and JSON/HTML/PDF SAR export in Phase 06/07).
2. **Strict Separation of PaySim and Elliptic Pipelines**: PaySim (`account_transfer_network`: accounts as nodes, money transfers as edges, edge-level scoring) and Elliptic (`transaction_dependency_graph`: Bitcoin transactions as nodes, UTXO dependencies as edges, batch end-of-timestep node-level scoring preserving `unknown` topology without converting `unknown` to `licit`) never share graph labels, feature extractors, models, or Cytoscape.js visual grammars.
3. **Clear Four-Agent Responsibilities**:
   - **Agent 1 (`triage_agent` / `nodes/triage_agent.py`)**: Structural graph & temporal neighborhood anomaly analysis tailored strictly to the active dataset ontology, emitting allowlisted `StructuredProposition` claims with entity-bound `EvidenceReference` citations.
   - **Agent 2 (`explainability_agent` / `nodes/explainability_agent.py`)**: Independent SHAP attribution synthesis (`base_value`, top drivers, tabular vs. graph contribution ratio, honest anonymized Elliptic labeling) emitting typed `StructuredProposition` claims.
   - **Agent 3 (`compliance_agent` / `nodes/compliance_agent.py`)**: Deterministic AML typology mapping (`config/typologies.yaml`), benign alternative hypothesis check, and mandatory proxy-label caveats emitting typed rule/disposition propositions.
   - **Agent 4 (`supervisor_narrator_agent` / `nodes/supervisor_narrator_agent.py`)**: Compiles `InvestigationReport` deterministically from verified `StructuredProposition` claims and enforces allowlist, entity-path binding, proposition-data consistency, contradiction detection, and closed-world narrative rules via `verifier.py` (with regex strictly supplementary; bounded 1-retry loop).
4. **Offline Deterministic Workflow Confirmation**: Setting `LLM_PROVIDER=deterministic` (default for CI/tests) executes the complete 4-agent LangGraph state graph, typed proposition verifier, and all core NetworkX/ML/SHAP pipelines **without any external LLM or internet dependency**.

**Status**: Phases 01–08 fully implemented (Docker Compose stack for Neo4j, MLflow, FastAPI API, and Nginx React/TypeScript SPA; causal feature engineering & pattern detection; MLflow/XGBoost/TreeSHAP pipeline; 4-agent LangGraph + deterministic verifier; SAR JSON/HTML/PDF export; academic evaluation CLI & benchmarking reports). See [docs/api_reference.md](api_reference.md), [docs/agent_protocol.md](agent_protocol.md), [docs/methodology_and_limitations.md](methodology_and_limitations.md), and [docs/evaluation_report.md](evaluation_report.md).
