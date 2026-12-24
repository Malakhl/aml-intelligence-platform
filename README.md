# AI-Based Anti-Money Laundering (AML) Detection & Graph Intelligence Platform

Master's-level academic research and engineering platform unifying **ontology-isolated graph analytics**, **calibrated & explainable machine learning (TreeSHAP)**, **deterministic structural pattern detection**, a **four-agent LangGraph investigation pipeline with strict proposition verification**, **structured 12-section SAR export (JSON/HTML/PDF)**, and a **React + TypeScript + Cytoscape.js workbench**.

> **Mandatory AML Compliance & Research Proxy Disclaimer**  
> This software is strictly an **academic research and investigative decision-support prototype**, **not** a certified production regulatory compliance system.  
> - **PaySim (`isFraud`)**: Represents synthetic simulated account-takeover and cash-out fraud scenarios — **not** confirmed money laundering or statutory SAR filing proof.  
> - **Elliptic (`illicit`)**: Represents Bitcoin transactions attributed to cybercrime categories (darknet markets, ransomware, scams) — **not** proven money laundering convictions.  
> - Every score, TreeSHAP value, deterministic graph pattern, and multi-agent report supports human-in-the-loop analyst triage only.

---

## Architecture Overview

```mermaid
flowchart TB
    Raw["Raw CSVs (PaySim 6.36M / Elliptic 203k)"] --> Ingest["Ingestion & Cryptographic Record Identity"]
    Ingest --> Splits["Chronological Temporal Splits (Parquet)"]
    Ingest --> AuditDB[("Isolated evaluation_labels (SQLite)")]
    Splits --> Neo4j[("Neo4j Property Graph (:PaySimAccount / :EllipticTx)")]
    Splits --> Feat["Causal Feature Engine (PaySim step < t / Elliptic prefix <= t)"]
    Feat --> Train["Ablation Baselines & Calibrated XGBoost + MLflow"]
    Train --> Score["Batch Scoring + TreeSHAP -> scored_records (SQLite)"]
    Score --> Interface["Common Transaction-Analysis Interface"]
    Neo4j --> Interface
    Interface --> Patterns["Deterministic Graph Pattern Detector (6 Motifs)"]
    Interface --> Agents["4-Agent LangGraph + verifier.py Closed-World Gate"]
    Patterns --> Agents
    Agents --> SAR["Structured SAR Exporter (JSON / HTML / PDF)"]
    Agents --> API["FastAPI REST + SSE Backend (/api/v1)"]
    SAR --> API
    API --> UI["React + TypeScript + Cytoscape.js + Recharts Dashboard"]
```

### Strict Dual-Ontology Separation
- **PaySim (`account_transfer_network`)**: Accounts (`:PaySimAccount`, Customer `C` / Merchant `M`) as nodes; directed transfers (`:PAYSIM_TRANSFER`) as scored edge records using collision-resistant `record_id = ps_{file_sha256}_{source_row_index:07d}_{row_sha256_16}` and strict prior-step causality (`step_prior < t`).
- **Elliptic (`transaction_dependency_graph`)**: Bitcoin transactions (`:EllipticTx`) as nodes evaluated at **end-of-timestep batch scope**; UTXO edges (`:ELLIPTIC_FLOW`, unique `txId1->txId2`) preserve `"unknown"` nodes (~77%) inside causal prefix graphs $G_{\le t}$ without conflating `"unknown"` with `"licit"`.

---

## Prerequisites

- **Python**: `3.12+` (virtual environment at `.venv`)
- **Node.js & npm**: `Node 20+` (`Node 22/24` verified; use **`npm.cmd`** on Windows PowerShell without modifying execution policies)
- **Docker Desktop / Docker Compose**: Compose v2+ (`neo4j:5.26-community`, optional `mlops` profile for MLflow, containerized `api` and `frontend`)
- **Optional Local LLM**: [Ollama](https://ollama.com/) (`LLM_PROVIDER=ollama`), OpenAI (`LLM_PROVIDER=openai`), or Google Gemini (`LLM_PROVIDER=gemini` with `GEMINI_API_KEY` and `GEMINI_MODEL`; falls back to the deterministic provider when Gemini is unavailable or over quota); defaults cleanly to `LLM_PROVIDER=deterministic` for reproducible offline execution and automated tests.

---

## Environment Setup

Copy `.env.example` to `.env` and populate secrets locally (never commit `.env`):

```powershell
Copy-Item .env.example .env
```

Key environment variables:
- `NEO4J_USER` / `NEO4J_PASSWORD`: Required before starting Neo4j or API containers.
- `LLM_PROVIDER`: `deterministic` (default) | `gemini` | `ollama` | `openai`.
- `ENABLE_EVALUATION_LABEL_ENDPOINT`: Defaults to `false` (returns HTTP `403` RFC 7807 on `/api/v1/evaluation/labels/...`).
- `API_AUTH_KEY`: Optional shared `X-API-Key` header guard across operational endpoints.

---

## Windows Local Development Quickstart

### 1. Python Environment & Backend API

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -e ".[dev]" -c constraints.txt

# Start Neo4j graph database container
docker compose up -d neo4j

# Launch FastAPI backend (port 8000)
.\.venv\Scripts\python.exe -m uvicorn api.main:app --app-dir backend/src --host 127.0.0.1 --port 8000 --reload
```

### 2. Frontend Workbench (Windows `npm.cmd`)

```powershell
Set-Location frontend
npm.cmd install
npm.cmd run dev
```

Open `http://localhost:5173` (Vite dev server proxies `/api` to `VITE_API_BASE_URL`, defaulting to `http://127.0.0.1:8000`).

Frontend quality gates:
```powershell
Set-Location frontend
npm.cmd exec tsc -- --noEmit
npm.cmd test
npm.cmd run build
```

Backend test suite:
```powershell
.\.venv\Scripts\python.exe -m pytest -v
```

---

## Kaggle Dataset Acquisition & End-to-End Real-Dataset Pipeline

Raw Kaggle CSVs are gitignored (`data/raw/`) and are **never downloaded automatically**.

### Step 1: Acquire & Verify Raw CSVs
Print manual placement instructions or run explicit opt-in Kaggle download (requires `~/.kaggle/kaggle.json` and `pip install -e ".[download]"`):

```powershell
# Manual placement instructions
.\.venv\Scripts\python.exe scripts\acquire_datasets.py --instructions

# Or explicit opt-in Kaggle CLI downloads
.\.venv\Scripts\python.exe scripts\acquire_datasets.py --dataset paysim --download --confirm
.\.venv\Scripts\python.exe scripts\acquire_datasets.py --dataset elliptic --download --confirm

# Validate schemas, unique edges, finite values & optional SHA-256 checksums
.\.venv\Scripts\python.exe scripts\acquire_datasets.py --verify
```

Expected raw file locations:
- `data/raw/paysim/PS_20174392719_1491204439457_log.csv`
- `data/raw/elliptic/elliptic_txs_features.csv`
- `data/raw/elliptic/elliptic_txs_classes.csv`
- `data/raw/elliptic/elliptic_txs_edgelist.csv`

*(For rapid offline smoke testing without downloading Kaggle data, use `.\.venv\Scripts\python.exe scripts\generate_fixtures.py`.)*

### Step 2: Execute Full Reproducible Pipeline

```powershell
# 1. Chronological splits, cryptographic record IDs, isolated SQLite labels & Neo4j loading
.\.venv\Scripts\python.exe scripts\run_ingestion.py --dataset all --profile test_plus_alerts

# 2. Causal anti-leakage feature engineering & cumulative prefix topology Parquets
.\.venv\Scripts\python.exe -c "import sys; sys.path.insert(0, 'backend/src'); from features.paysim_features import build_paysim_feature_matrices; from features.elliptic_features import build_elliptic_feature_matrices; build_paysim_feature_matrices(); build_elliptic_feature_matrices()"

# 3. Baseline & XGBoost ablation training, validation calibration, SHAP & MLflow tracking
.\.venv\Scripts\python.exe scripts\run_training.py --dataset all

# 4. Batch scoring + precomputed local TreeSHAP into SQLite scored_records (val + test)
.\.venv\Scripts\python.exe scripts\run_batch_scoring.py --dataset all --splits val test

# 5. Reproducible evaluation CSV tables, PNG drift/calibration plots & faithfulness audit
.\.venv\Scripts\python.exe scripts\run_evaluation.py
```

Generated artifacts live under `data/artifacts/evaluation/` with a synced report in [`docs/evaluation_report.md`](docs/evaluation_report.md), automatically stamped `[REAL DATASET EVALUATION]` or `[SYNTHETIC FIXTURE EVALUATION]`.

---

## Full Docker Compose Deployment Stack

Build and launch the containerized stack (`neo4j`, `api`, `frontend`, plus optional `mlops` MLflow UI):

```powershell
# Validate compose config
docker compose --profile mlops config -q

# Build application images
docker compose build api frontend mlflow

# Start core services (Neo4j -> FastAPI -> Nginx + React SPA on port 3000)
docker compose up -d

# Or include standalone MLflow UI server on port 5000
docker compose --profile mlops up -d

# Check status and logs
docker compose ps
```

Services exposed by default:
- **React + Nginx Workbench**: `http://localhost:3000` (proxies `/api/` to internal `http://api:8000` with SSE buffering disabled)
- **FastAPI REST & OpenAPI Docs**: `http://localhost:8000/docs`
- **Neo4j Browser / Bolt**: `http://localhost:7474` / `bolt://localhost:7687`
- **MLflow Tracking UI (`--profile mlops`)**: `http://localhost:5000`

Stop containers cleanly while keeping persistent volumes (`neo4j_data`, `./data/db`, `./data/artifacts`):
```powershell
docker compose --profile mlops down
```

Run either the Docker API or the local API, not both: they use the same SQLite file and port 8000, and SQLite
cannot be shared safely between Windows and a container.

Ports are published on `127.0.0.1` only (`BIND_ADDRESS`). Set `API_AUTH_KEY` before opening them to a network.

### Back Up and Upgrade the Database

```powershell
.\.venv\Scripts\python.exe scripts\backup_database.py --keep 3
```

The copy is checked and saved in `data/db/backups`. If a new version needs extra columns, the API stops at startup and lists them. Make a backup, then start once with `DB_AUTO_MIGRATE=true`.

---

## Further Documentation
- [System Architecture & Technical Design](docs/architecture_and_design.md)
- [Academic Methodology & Limitations](docs/methodology_and_limitations.md)
- [Multi-Agent Protocol & Verifier Rules](docs/agent_protocol.md)
- [Live LLM Validation](docs/live_llm_validation_report.md)
- [FastAPI & SSE API Reference](docs/api_reference.md)
- [Latest Evaluation & Benchmarking Report](docs/evaluation_report.md)
