# FinTrace

**Privacy-First AI Financial Fraud Intelligence and Investigation Platform**

FinTrace is a **dataset-independent**, locally operated financial fraud intelligence and investigation platform. It combines canonical schema mapping, supervised and unsupervised ML fraud detection, memory-bounded graph intelligence, SHAP explainability, transparent composite risk scoring, case management, PDF report export, and a loopback-only local Investigation Assistant.

> **Deployment Status:** Prepared for local execution and container builds. Not yet publicly deployed.

---

## Problem Statement

Financial fraud investigation teams face three recurring challenges:
1. **Schema rigidity:** Fraud tools are often hardcoded to one bank or dataset format, breaking when applied to new transaction exports.
2. **Opaque black-box scores:** Investigators receive unexplained alert scores or uncalibrated heuristics presented as "fraud probabilities," making triage and auditability difficult.
3. **Privacy constraints:** Sensitive transaction records cannot be sent to external third-party cloud LLM APIs.

---

## Solution Overview

FinTrace provides an end-to-end investigation workspace where investigators can upload arbitrary transaction datasets (CSV, TSV, Parquet, JSON, JSONL), review and confirm automatically suggested canonical column mappings, train or run dataset-compatible ML models, inspect account relationship networks, review SHAP feature attributions and graph evidence, manage investigation cases, export PDF reports, and query a local-only Investigation Assistant.

---

## Key Features

- **Dataset-Independent Ingestion & Adaptability:** Automatic schema inspection and dataset-specific suggested mappings requiring explicit user confirmation (`confirmed: true`), persisted per dataset, with configurable negative amounts, currency/unit tracking, and graph coverage eligibility checks (default `50%`).
- **Leakage-Safe ML Lifecycle:** Excludes target labels, rule flags, post-transaction balances, monotonic time indices (`time_step`, `day_index`), and intra-step-ambiguous account history. Supports supervised (`LogisticRegression`, `RandomForest`, `HistGradientBoosting`, `Dummy`) and unsupervised (`IsolationForest`, `RobustZScoreBaseline`) training, model monitoring/drift indicators, and strict separation between raw scores, calibrated probabilities, and heuristic scores.
- **Scalable Graph Intelligence & Interactive Account Network:** Vectorized account-level features and bounded directed traversal graphs (`max_nodes`, `max_edges`, `max_cycle_depth`) with an interactive **Account Network** embedded on the Dashboard (zoom, pan, node drag, search, risk/amount/type/group filters, directional edges, fullscreen, and dynamic node/edge details).
- **Explainable AI & Transparent Composite Scoring:** SHAP `TreeExplainer`/`LinearExplainer` attributions paired with family-max + noisy-OR deduplicated graph heuristics to compute a transparent `0–100` triage score (explicitly labeled as a heuristic, not a probability).
- **Investigation Workflow, Cases & PDF Export:** Prioritized Fraud Alerts, Transaction Investigation with chronological account timelines, Investigation Case Management (`Open`, `Under Review`, `Confirmed Fraud`, `False Positive`, `Closed`), and downloadable fintech-style PDF investigation reports.
- **Local Investigation Assistant:** Strictly loopback-only Ollama integration (`127.0.0.1:11434`) with transparent deterministic evidence-based fallback when Ollama is offline.
- **Local Auth & Dataset Isolation:** Salted `scrypt` password hashing, SHA-256-hashed session tokens, owner-based dataset isolation, upload size/type limits, path traversal protection, and restricted CORS.

---

## Technology Stack

- **Backend:** Python 3.11, FastAPI, Uvicorn, Pydantic Settings, `python-multipart`
- **Data / ML / Graph / XAI:** NumPy, Pandas, PyArrow, Matplotlib, scikit-learn, joblib, SHAP
- **Local AI (Optional):** Ollama (loopback `http://127.0.0.1:11434`, recommended `llama3.2:3b` or `qwen2.5:3b`)
- **Frontend:** React 19 (JavaScript/JSX), Vite 6, custom glassmorphism dark-navy CSS & SVG visualizations
- **Testing:** pytest, httpx, FastAPI `TestClient`

---

## System Architecture

```text
Raw Dataset (CSV / TSV / Parquet / JSON / JSONL)
          │
          ▼
Dataset Adaptability Layer (backend/app/data_processing/)
  • Schema inspector & dataset-specific mapping suggestions (confirmation required)
  • Explicit adapters (PaySimAdapter, GenericConfigAdapter, registry)
  • Canonical schema, leakage quarantine & non-destructive cleaning
          │
          ├──► ML Engine (backend/app/ml_engine/)
          │      • FeatureContract, atomic chronological splits
          │      • Supervised & Unsupervised training + FeatureContract validation
          │      • Disjoint calibration & raw-score vs. probability separation
          │
          └──► Graph Intelligence Engine (backend/app/graph_engine/)
                 • Vectorized account-level features across valid edges
                 • Bounded directed graph, BFS neighborhoods, cycle/group detectors
                 • Explainable heuristic indicators (never auto-labels fraud)
          │
          ▼
Explainability & Risk Scoring (backend/app/explainability/)
  • SHAP feature attributions + graph evidence linking
  • Anti-double-counting composite triage score (0–100 uncalibrated heuristic)
          │
          ▼
Investigation Assistant (backend/app/ai_assistant/)
  • Loopback-only Ollama client + deterministic evidence fallback
  • Read-only grounded retrieval & prompt-injection refusals
          │
          ▼
Protected FastAPI Backend (/api/v1) ◄──► React + Vite Dashboard (127.0.0.1:5173)
```

---

## ML & Graph Intelligence Workflow

1. **Upload & Inspect:** Upload CSV/TSV/Parquet/JSON/JSONL; the backend computes a SHA-256 checksum, profiles columns, and suggests a canonical mapping.
2. **Confirm & Validate:** Review and confirm the mapping (`confirmed: true`), validate types/labels/graph coverage, and inspect dataset capabilities.
3. **Train / Load Model:** Automatically train a dataset-compatible supervised or unsupervised model (or skip ML with `Model=None` for graph-only triage).
4. **Analyze & Score:** Run bounded background analysis (`Phase 2 -> Phase 4 -> Phase 3 -> Phase 5`) on a consistent dataset slice.
5. **Investigate:** Triage prioritized alerts, explore the interactive account network, inspect SHAP drivers and chronological timelines, record case notes, export PDF reports, and query the Investigation Assistant.

---

## Dataset Adaptability

FinTrace is not hardcoded to PaySim. Every dataset is mapped to a canonical transaction schema (`transaction_id`, `timestamp` / `time_step`, `origin_account_id`, `destination_account_id`, `amount`, `transaction_type`, `fraud_label`, plus optional balances and extra features).
- **Supervised mode** activates when a valid binary fraud label is present.
- **Unsupervised mode** (`IsolationForest` / `RobustZScoreBaseline`) activates when labels are unavailable, clearly reporting anomaly scores rather than fraud probabilities.
- **Graph-only mode** operates whenever origin and destination account IDs meet minimum non-null coverage (`50%` default).

---

## Explainability & Investigation Workflow

- **ML Explainability:** Uses SHAP (`TreeExplainer` / `LinearExplainer`) to show top positive/negative feature drivers; reports an honest unavailable state when unsupported.
- **Graph Explainability:** Links each indicator (`high_frequency_transfers`, `unusually_high_volume`, `high_counterparty_connectivity`, `concentrated_transaction_flow`, `circular_transaction_pattern`, `unusual_connected_group`) to exact account IDs, thresholds, and transaction references.
- **Composite Triage Score:** Combines ML and graph evidence transparently without double-counting correlated graph signals, and never labels heuristic scores as probabilities.

---

## Visual Artifacts (EDA Charts)

Exploratory data analysis charts generated from PaySim exploration (`analysis/eda.py`) are stored under `analysis/charts/`:

- `analysis/charts/01_class_imbalance_log.png` — Fraud vs. legitimate class imbalance (log scale)
- `analysis/charts/02_type_volume.png` — Transaction volume by payment type
- `analysis/charts/03_amount_distribution_density.png` — Transaction amount density distribution
- `analysis/charts/04_balance_leakage_diagnostic.png` — Post-transaction balance leakage diagnostic

*(Interactive UI screenshots are not committed to the repository; start the local frontend to view all screens.)*

---

## Installation & Local Setup (macOS / Apple Silicon M4)

### 1. Backend Environment

```bash
cd backend
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements-explainability.txt -r requirements-dev.txt
cp .env.example .env
```

### 2. Frontend Setup

```bash
cd frontend
npm install
```

### 3. Run Locally

**Terminal 1 — Backend:**
```bash
cd backend
source .venv/bin/activate
uvicorn app.main:app --reload --host 127.0.0.1 --port 8000
```

**Terminal 2 — Frontend:**
```bash
cd frontend
npm run dev
```

Open `http://127.0.0.1:5173/`.

### 4. Enable Local Ollama (Optional)

```bash
brew install ollama
ollama serve
ollama pull llama3.2:3b
```
Set `OLLAMA_MODEL=llama3.2:3b` in `backend/.env` (keep `OLLAMA_BASE_URL=http://127.0.0.1:11434`). When Ollama is offline, FinTrace automatically uses deterministic evidence-based assistance.

---

## Docker Deployment Instructions

1. **Backend (`backend/Dockerfile`):**
   ```bash
   docker build -f backend/Dockerfile -t fintrace-backend .
   docker run -p 8000:8000 \
     -e APP_ENV=production \
     -e SECRET_KEY="$(python3 -c 'import secrets; print(secrets.token_urlsafe(32))')" \
     -e CORS_ORIGINS="https://your-frontend.example.com" \
     fintrace-backend
   ```
2. **Frontend (`frontend/Dockerfile`):**
   ```bash
   docker build -f frontend/Dockerfile \
     --build-arg VITE_API_BASE_URL="https://your-backend.example.com" \
     -t fintrace-frontend .
   docker run -p 8080:80 fintrace-frontend
   ```

---

## API Documentation (`/api/v1`)

Interactive OpenAPI documentation is available in `development` mode at `http://127.0.0.1:8000/docs` (disabled in `production`).

- **Public:** `GET /api/v1/health`, `POST /api/v1/auth/login`, `POST /api/v1/auth/logout`
- **Authenticated (`Authorization: Bearer <token>`):**
  - `GET /api/v1/auth/me`, `GET /api/v1/status`
  - `POST /api/v1/datasets/upload`, `GET /api/v1/datasets`, `GET /api/v1/datasets/{dataset_id}`, `DELETE /api/v1/datasets/{dataset_id}`
  - `POST /api/v1/datasets/{dataset_id}/validate`, `POST /api/v1/datasets/{dataset_id}/analyze`
  - `GET /api/v1/jobs`, `GET /api/v1/jobs/{job_id}`
  - `POST /api/v1/datasets/{dataset_id}/train`, `POST /api/v1/datasets/{dataset_id}/predict`, `GET /api/v1/datasets/{dataset_id}/monitoring`
  - `GET /api/v1/datasets/{dataset_id}/graph/summary`, `GET /api/v1/datasets/{dataset_id}/graph/network`, `GET /api/v1/datasets/{dataset_id}/graph/accounts/{account_id}`
  - `GET /api/v1/datasets/{dataset_id}/investigations`, `GET /api/v1/datasets/{dataset_id}/investigations/{transaction_ref}`, `GET /api/v1/datasets/{dataset_id}/investigations/{transaction_ref}/report.pdf`
  - `GET /api/v1/datasets/{dataset_id}/accounts/{account_id}/timeline`
  - `GET /api/v1/datasets/{dataset_id}/cases`, `POST /api/v1/datasets/{dataset_id}/cases`, `PATCH /api/v1/datasets/{dataset_id}/cases/{case_id}`
  - `GET /api/v1/datasets/{dataset_id}/dashboard/summary`, `GET /api/v1/datasets/{dataset_id}/alerts`
  - `GET /api/v1/assistant/status`, `POST /api/v1/datasets/{dataset_id}/assistant/query`

---

## Hackathon Demo Credentials

For hackathon judging and local evaluation only (`ENABLE_DEMO_MODE=true`, `role=investigator`, isolated workspace with a preloaded synthetic demo dataset):

- **User ID:** `admin`
- **Password:** `login123`

*(Disable `ENABLE_DEMO_MODE=false` before any non-demo or production deployment.)*

---

## Verified Test Results

- **Backend Test Suite (`backend/.venv/bin/pytest backend/tests -q`):** **65 passed** (`4 warnings`, `22.08s`).
- **Frontend Production Build (`npm --prefix frontend run build`):** **Passed** (`43 modules transformed`, built in `663ms`).

---

## Future Scope

- PostgreSQL/SQLite persistence and distributed job queue (Celery/RQ) for multi-worker deployments
- HTTPS/TLS reverse proxy and Nginx `/api` proxy configuration for unified container hosting
- Streaming transaction ingestion and real-time webhook alerting
- Role-based access control expansion and centralized audit log shipping

---

## Project Information

- **Project Name:** FinTrace
- **Track / Event:** SNAPDRAGON 2026 Global Hackathon
- **Repository:** https://github.com/sanjaysivakumar18/FinTrace.git

---

## Security Limitations

- Designed for **local loopback operation (`127.0.0.1`)**, not direct public internet exposure without TLS, rate limiting, and persistent database/object storage.
- PaySim is a synthetic dataset: high ML metrics on PaySim reflect synthetic full-balance-drain rules (`amount == oldbalanceOrg`) and do not guarantee real-world fraud detection performance.
