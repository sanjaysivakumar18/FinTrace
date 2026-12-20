# FinTrace
### Adaptive Financial Fraud Intelligence & Investigation Platform

<p align="center">
  <strong>DETECT. INVESTIGATE. EXPLAIN.</strong>
</p>

<p align="center">
  <a href="https://frontend-ten-lac-14.vercel.app/">
    <strong>🚀 OPEN LIVE APPLICATION</strong>
  </a>
</p>

<p align="center">
  <a href="https://drive.google.com/file/d/1rGVsa_Trc2nDur9B-Z38tQowBpaZJmDs/view?usp=drivesdk">
    <strong>📊 VIEW PROJECT PRESENTATION</strong>
  </a>
</p>

<p align="center">
  A unified platform combining Machine Learning, Graph Intelligence and Explainable AI to transform heterogeneous financial transaction data into actionable investigation insights.
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.11-blue?logo=python" alt="Python"/>
  <img src="https://img.shields.io/badge/FastAPI-Backend-009688?logo=fastapi" alt="FastAPI"/>
  <img src="https://img.shields.io/badge/React-Frontend-61DAFB?logo=react" alt="React"/>
  <img src="https://img.shields.io/badge/Machine%20Learning-Scikit--learn-orange" alt="Machine Learning"/>
  <img src="https://img.shields.io/badge/Explainable%20AI-SHAP-purple" alt="Explainable AI"/>
  <img src="https://img.shields.io/badge/Graph%20Intelligence-NetworkX-green" alt="Graph Intelligence"/>
</p>

---

## 1. Project Overview

Financial fraud is becoming increasingly sophisticated. Suspicious activities are no longer limited to individual transactions; they can involve multiple interconnected accounts, unusual transaction patterns and complex networks of financial relationships.

Conventional fraud detection systems often depend on fixed dataset structures, predefined rules and isolated transaction-level analysis. These limitations make it difficult to adapt to unfamiliar datasets and uncover complex suspicious activities.

**FinTrace** is an adaptive financial fraud intelligence and investigation platform designed to address these challenges.

It transforms heterogeneous financial transaction datasets into structured intelligence by integrating:

- Automated dataset schema inspection and adaptation.
- Supervised and unsupervised Machine Learning.
- Graph-based account relationship analysis.
- SHAP-based model explainability.
- Interactive investigation and alert management.

Rather than simply flagging transactions, FinTrace helps investigators understand suspicious activity through transaction evidence, model predictions and connected account relationships.

## 2. Problem Statement

Financial institutions and fraud investigation teams face several challenges:

1. **Dataset Diversity:** Financial datasets come in different formats, schemas and naming conventions.
2. **Evolving Fraud Patterns:** Fixed rules may fail to identify previously unseen suspicious behaviour.
3. **Disconnected Analysis:** Individual transaction analysis can overlook suspicious relationships between accounts.
4. **Lack of Explainability:** Predictions without understandable evidence are difficult to trust.
5. **Investigation Complexity:** Analysts often need multiple tools to connect transactions, accounts and risk indicators.

## 3. Proposed Solution

FinTrace provides an integrated investigation environment that converts raw financial transaction data into actionable intelligence.

Users can upload datasets, inspect their schemas, configure field mappings, validate data, train compatible models and perform fraud analysis.

The platform combines ML-based transaction risk prediction with unsupervised anomaly detection and graph-based relationship analysis.

Investigators can then explore prioritised alerts, inspect account networks and examine feature contributions to understand why a transaction was flagged.

## 4. Key Features

### 4.1 Dataset-Independent Architecture

FinTrace is designed to work with different financial transaction dataset structures.

- Supports CSV, TSV, Parquet, JSON and JSONL.
- Automatic schema inspection.
- Suggested field mappings.
- Custom JSON mapping configuration.
- Dataset validation and preprocessing.
- Feature engineering.
- Canonical transaction representation.
- Persistent dataset-specific configurations.

### 4.2 Machine Learning Engine

FinTrace integrates supervised and unsupervised learning approaches for transaction analysis.

**Supervised models**

- Logistic Regression
- Random Forest
- HistGradientBoosting
- Dummy baseline

**Unsupervised models**

- Isolation Forest
- Robust Z-Score baseline

Model evaluation includes:

- Precision
- Recall
- F1-score
- ROC-AUC
- PR-AUC
- Confusion Matrix
- Optional probability calibration

The platform supports dataset-specific model training and analysis workflows.

### 4.3 Graph Intelligence

Financial fraud can involve multiple accounts connected through suspicious transaction relationships.

FinTrace uses graph-based analysis to examine these relationships and identify potentially unusual network behaviour.

Implemented graph indicators include:

- High-frequency transfers.
- Unusually high transaction volume.
- High counterparty connectivity.
- Concentrated transaction flow.
- Potential circular flow.
- Unusual connected groups.

**Interactive account network capabilities:**

- Zoom and pan.
- Drag and explore nodes.
- Account search.
- Node and relationship filtering.
- Suspicious edge highlighting.
- Connected cluster exploration.
- Account detail inspection.
- Focus and fullscreen modes.

Graph indicators are investigative signals and do not independently establish that an account is fraudulent.

### 4.4 Explainable AI

FinTrace integrates SHAP-based explanations to make ML predictions more understandable.

Capabilities include:

- Feature contribution analysis.
- Transaction-level prediction explanations.
- Risk breakdown.
- Model evidence inspection.
- Combined ML and graph investigation insights.

This helps investigators understand the factors contributing to a model's prediction instead of relying only on a risk score.

### 4.5 Interactive Investigation Dashboard

The dashboard provides a unified view of financial intelligence.

It includes:

- Transaction statistics.
- Risk distribution.
- Model status.
- Graph indicators.
- Priority alerts.
- Dataset selection.
- Interactive account network.

### 4.6 Alerts and Transaction Investigation

Investigators can:

- Browse prioritised alerts.
- Filter and paginate alert records.
- Inspect transaction details.
- View ML prediction information.
- Examine anomaly metrics.
- Review SHAP explanations.
- Explore graph-based evidence.

### 4.7 Investigation Assistant

FinTrace includes an optional Investigation Assistant for exploring dataset-backed evidence.

- Local Ollama integration when available.
- Context-aware suggested questions.
- Evidence references.
- Deterministic evidence-based fallback when Ollama is unavailable.

The fallback is explicitly identified and is not represented as an LLM-generated response.

### 4.8 Security and Privacy

- Salted scrypt password hashing.
- Opaque session tokens.
- Dataset ownership and access isolation.
- Upload validation.
- Path traversal protection.
- Environment-based configuration.
- Controlled local AI integration.

## 5. System Architecture

```mermaid
flowchart TD
    A[Financial Transaction Dataset] --> B[Dataset Upload]
    B --> C[Automatic Schema Inspection]
    C --> D[Field Mapping]
    D --> E[Validation and Preprocessing]
    E --> F[Feature Engineering]

    F --> G[Machine Learning Engine]
    F --> H[Graph Intelligence Engine]

    G --> I[Risk Prediction]
    G --> J[SHAP Explainability]
    H --> K[Account Network Analysis]

    I --> L[Investigation Engine]
    J --> L
    K --> L

    L --> M[FastAPI Backend]
    M --> N[React Dashboard]

    N --> O[Priority Alerts]
    N --> P[Transaction Investigation]
    N --> Q[Interactive Account Network]
    N --> R[Investigation Assistant]
```

## 6. Application Workflow

| Step | Process | Description |
|---|---|---|
| 01 | Upload | Import financial transaction datasets. |
| 02 | Inspect | Automatically inspect dataset structure and fields. |
| 03 | Map | Map dataset columns to the canonical transaction schema. |
| 04 | Validate | Check data quality and compatibility. |
| 05 | Train | Train compatible Machine Learning models. |
| 06 | Analyse | Generate transaction predictions and graph indicators. |
| 07 | Investigate | Explore alerts, transactions and account networks. |
| 08 | Explain | Examine model explanations and supporting evidence. |

## 7. Technology Stack

| Category | Technologies |
|---|---|
| Programming Language | Python 3.11 |
| Frontend | React, JavaScript, Vite |
| Backend | FastAPI |
| Machine Learning | Scikit-learn |
| Explainable AI | SHAP |
| Graph Intelligence | NetworkX |
| Data Processing | Pandas, NumPy |
| AI Integration | Ollama |
| API Architecture | REST APIs |
| Containerisation | Docker |
| Version Control | Git, GitHub |

## 8. Project Architecture

```text
FinTrace/
│
├── backend/
│   ├── app/
│   │   ├── api/
│   │   ├── services/
│   │   ├── ml/
│   │   ├── graph/
│   │   ├── explainability/
│   │   ├── assistant/
│   │   └── core/
│   ├── tests/
│   └── requirements.txt
│
├── frontend/
│   ├── src/
│   │   ├── components/
│   │   ├── pages/
│   │   ├── services/
│   │   └── ...
│   └── package.json
│
├── analysis/
├── models/
├── .env.example
├── .gitignore
├── docker-compose.yml
└── README.md
```

*The directory structure above is a conceptual overview. Refer to the repository for the exact implementation.*

## 9. Project Presentation

Explore the complete FinTrace hackathon presentation:

**[📊 VIEW FINTRACE PROJECT PRESENTATION](https://drive.google.com/file/d/1rGVsa_Trc2nDur9B-Z38tQowBpaZJmDs/view?usp=drivesdk)**

## 10. Application Screenshots

Application screenshots can be added here to demonstrate the actual working interface.

Recommended screenshots:

- Main Dashboard
- Dataset Upload and Mapping
- Interactive Account Network
- Alerts and Risk Analysis
- Transaction Investigation
- SHAP Explainability
- Investigation Assistant

Example image references:

```markdown
![FinTrace Dashboard](screenshots/dashboard.png)

![Account Network](screenshots/account-network.png)

![Investigation Page](screenshots/investigation.png)
```

## 11. Installation and Local Setup

### Prerequisites

- Python 3.11
- Node.js and npm
- Git

### Step 1: Clone the repository

```bash
git clone https://github.com/sanjaysivakumar18/FinTrace.git
cd FinTrace
```

### Step 2: Backend setup

```bash
cd backend

python3.11 -m venv .venv
source .venv/bin/activate

pip install -r requirements.txt
```

Configure environment variables using the provided `.env.example` template.

### Step 3: Start the backend

Use the actual backend application entry point and startup command documented in the repository configuration.

The local API is expected at:

```text
http://127.0.0.1:8000
```

API documentation:

```text
http://127.0.0.1:8000/docs
```

### Step 4: Frontend setup

Open another terminal:

```bash
cd frontend

npm install
npm run dev
```

Open the frontend URL displayed by Vite, typically:

```text
http://127.0.0.1:5173
```

## 12. Docker Deployment

The project includes Docker deployment configuration.

After configuring the required environment variables and persistent storage:

```bash
docker compose build
docker compose up -d
```

Check running services:

```bash
docker compose ps
```

View service logs:

```bash
docker compose logs -f
```

Stop the services:

```bash
docker compose down
```

Refer to the Docker configuration and `.env.example` for deployment-specific settings.

## 13. Hackathon Demo Access

**Judge Demo Credentials**

| Field | Value |
|---|---|
| Username | `admin` |
| Password | `login123` |

These credentials are intended exclusively for the isolated hackathon demonstration environment. They must not be reused for production deployment.

## 14. Testing and Verification

The latest recorded local verification reported:

| Verification | Result |
|---|---|
| Backend automated tests | 66 passed |
| Frontend production build | Passed |
| Authentication and logout | Verified |
| Dataset upload | Verified |
| Automatic schema mapping | Verified |
| Dataset validation | Verified |
| ML model training | Verified |
| Transaction analysis | Verified |
| Alerts generation | Verified |
| Account graph analysis | Verified |
| SHAP explanations | Verified |
| Investigation Assistant fallback | Verified |

*These results describe local verification. Public deployment and live browser interaction require separate verification.*

## 15. Future Scope

- Real-time transaction monitoring.
- Advanced graph neural network models.
- Temporal fraud pattern detection.
- Model drift monitoring.
- Enhanced investigator case management.
- Integration with external financial intelligence systems.
- Scalable cloud deployment.

## 16. Repository and Live Application

**GitHub Repository:**

[https://github.com/sanjaysivakumar18/FinTrace](https://github.com/sanjaysivakumar18/FinTrace)

**Live Application:**

[https://frontend-ten-lac-14.vercel.app/](https://frontend-ten-lac-14.vercel.app/)

**Project Presentation:**

[View FinTrace Presentation](https://drive.google.com/file/d/1rGVsa_Trc2nDur9B-Z38tQowBpaZJmDs/view?usp=drivesdk)

## 17. Conclusion

FinTrace aims to move financial fraud analysis beyond isolated transaction-level detection.

By combining adaptive dataset processing, Machine Learning, graph-based relationship intelligence and explainable investigation, it provides a unified environment for identifying suspicious patterns and examining the evidence behind them.

Its focus is not simply on detecting anomalies, but on helping investigators understand the relationships, patterns and contributing factors behind potentially suspicious financial activity.

---

<p align="center">
  <strong>FINTRACE</strong>
  <br/>
  Detect. Investigate. Explain.
  <br/><br/>
  <em>Developed for SNAPDRAGON 2026</em>
</p>
