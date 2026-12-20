# FinTrace
### AI-Powered Financial Fraud Intelligence & Investigation Platform

<p align="center">
  <strong>Detect. Investigate. Explain.</strong>
</p>

<p align="center">
  A privacy-first, dataset-independent platform combining Machine Learning, Graph Intelligence and Explainable AI to identify suspicious financial transactions and support fraud investigations.
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.11-blue?logo=python" alt="Python 3.11"/>
  <img src="https://img.shields.io/badge/FastAPI-Backend-009688?logo=fastapi" alt="FastAPI"/>
  <img src="https://img.shields.io/badge/React-Frontend-61DAFB?logo=react" alt="React"/>
  <img src="https://img.shields.io/badge/Machine%20Learning-Enabled-orange" alt="Machine Learning"/>
  <img src="https://img.shields.io/badge/Explainable%20AI-SHAP-purple" alt="Explainable AI"/>
</p>

---

## Project Overview

Financial fraud is becoming increasingly complex, with suspicious activities often distributed across multiple transactions, accounts and interconnected networks.

Traditional fraud detection systems frequently depend on fixed schemas, predefined rules and isolated transaction-level analysis. These approaches can struggle when datasets change or fraud patterns become more sophisticated.

**FinTrace** addresses this challenge through an integrated fraud intelligence and investigation platform.

It combines:

- Machine Learning for transaction-level risk prediction.
- Unsupervised learning for anomaly detection.
- Graph intelligence for identifying suspicious account relationships.
- Explainable AI for understanding model predictions.
- Interactive investigation tools for analysts.

FinTrace is designed to adapt to different financial transaction datasets through automatic schema inspection and configurable field mapping.

## Problem Statement

Financial institutions face several challenges:

1. Financial transaction datasets have different schemas and structures.
2. Traditional rule-based systems can miss complex suspicious patterns.
3. Fraud activities can involve multiple interconnected accounts.
4. Machine Learning predictions are difficult to trust without explanations.
5. Investigators need a unified platform to analyse transactions, accounts and relationships.

## Our Solution

FinTrace provides a unified intelligence dashboard that transforms raw financial transaction datasets into actionable investigation insights.

Users can upload transaction datasets, automatically inspect their structure, map fields, validate data, train compatible models and run fraud analysis.

The platform combines transaction-level ML predictions with graph-based suspicious activity indicators and explainability to support evidence-driven investigations.

## Key Features

### 1. Dataset-Independent Processing

- Supports CSV, TSV, Parquet, JSON and JSONL uploads.
- Automatic schema inspection.
- Suggested field mappings.
- Custom JSON mapping configuration.
- Dataset validation and preprocessing.
- Feature engineering and canonical transaction representation.
- Persistent dataset-specific configurations.

### 2. Machine Learning Intelligence

FinTrace supports multiple supervised and unsupervised approaches.

**Supervised models**
- Logistic Regression
- Random Forest
- HistGradientBoosting
- Dummy baseline

**Unsupervised models**
- Isolation Forest
- Robust Z-Score baseline

Evaluation metrics include:

- Precision
- Recall
- F1-score
- ROC-AUC
- PR-AUC
- Confusion Matrix
- Optional probability calibration

The platform supports model training and analysis workflows for uploaded datasets.

### 3. Graph Intelligence

FinTrace analyses relationships between accounts and transactions to identify potentially suspicious network behaviour.

Graph indicators include:

- High-frequency transfers
- Unusually high transaction volume
- High counterparty connectivity
- Concentrated transaction flow
- Potential circular flow
- Unusual connected groups

The interactive account network supports:

- Zoom and pan
- Node dragging
- Account search
- Node filtering
- Suspicious edge highlighting
- Cluster exploration
- Account detail inspection
- Focus and fullscreen modes

Graph indicators are investigative signals, not automatic proof of fraud.

### 4. Explainable AI

FinTrace integrates SHAP-based explanations to help investigators understand model predictions.

Capabilities include:

- Feature contribution analysis
- Prediction explanations
- Risk breakdown
- Transaction-level investigation insights
- Graph evidence alongside ML evidence

### 5. Fraud Investigation Dashboard

The dashboard provides:

- Total transaction statistics
- Risk distribution
- Model status
- Suspicious activity indicators
- Priority alerts
- Dataset selection
- Interactive account network

### 6. Alerts and Transaction Investigation

Investigators can:

- Browse prioritised alerts.
- Filter and paginate alert records.
- Inspect transaction-level details.
- View ML prediction information.
- Review anomaly metrics.
- Explore SHAP explanations.
- Examine graph evidence.

### 7. Investigation Assistant

An optional investigation assistant helps users explore evidence and ask questions about selected datasets.

It supports local Ollama integration when available.

When Ollama is unavailable, FinTrace provides a deterministic evidence-based fallback. The fallback is clearly identified and is not presented as an LLM-generated response.

### 8. Security and Privacy

- Password hashing using salted scrypt.
- Opaque session tokens.
- Dataset ownership and access isolation.
- Upload validation.
- Path traversal protection.
- Controlled local AI integration.
- Environment-based configuration.

## System Architecture

```mermaid
flowchart TD
    A[Financial Transaction Dataset] --> B[Dataset Upload]
    B --> C[Schema Inspection]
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

    N --> O[Alerts]
    N --> P[Transaction Investigation]
    N --> Q[Interactive Account Network]
    N --> R[Investigation Assistant]
```

## Technology Stack

| Component | Technologies |
|---|---|
| Frontend | React, Vite, JavaScript |
| Backend | Python, FastAPI |
| Machine Learning | Scikit-learn |
| Explainable AI | SHAP |
| Graph Intelligence | NetworkX |
| Data Processing | Pandas, NumPy |
| Local AI | Ollama |
| API Communication | REST API |
| Containerisation | Docker |
| Version Control | Git, GitHub |

## Application Workflow

1. **Upload:** The investigator uploads a financial transaction dataset.
2. **Inspect:** FinTrace examines the dataset schema and available fields.
3. **Map:** The system suggests mappings to its canonical transaction schema.
4. **Validate:** Data quality and compatibility are checked.
5. **Train:** Compatible ML models are trained using the selected dataset.
6. **Analyse:** Transaction-level predictions and graph indicators are generated.
7. **Investigate:** Analysts inspect alerts, transactions and account relationships.
8. **Explain:** Model and graph evidence help investigators understand suspicious activity.

## Project Presentation

**FinTrace – Hackathon Presentation**

[View Project PPT on Google Drive](https://drive.google.com/file/d/1rGVsa_Trc2nDur9B-Z38tQowBpaZJmDs/view?usp=drivesdk)

## Screenshots

Add actual application screenshots here after deployment.

Suggested screenshots:

- Login page
- Main dashboard
- Interactive account network
- Dataset upload and mapping
- Alerts page
- Transaction investigation
- SHAP explanation
- Investigation Assistant

Example:

```markdown
![FinTrace Dashboard](screenshots/dashboard.png)
![Account Network](screenshots/account-network.png)
![Investigation Page](screenshots/investigation.png)
```

## Installation and Local Setup

### Prerequisites

- Python 3.11
- Node.js and npm
- Git

### 1. Clone the repository

```bash
git clone https://github.com/sanjaysivakumar18/FinTrace.git
cd FinTrace
```

### 2. Set up the backend

```bash
cd backend

python3.11 -m venv .venv
source .venv/bin/activate

pip install -r requirements.txt
```

Configure environment variables using the provided `.env.example` template.

### 3. Start the backend

Use the backend entry point and startup command documented in the project configuration.

The API is expected to be available locally at:

```text
http://127.0.0.1:8000
```

API documentation:

```text
http://127.0.0.1:8000/docs
```

### 4. Set up the frontend

Open another terminal:

```bash
cd frontend

npm install
npm run dev
```

Open the local frontend URL printed by Vite, typically:

```text
http://127.0.0.1:5173
```

## Docker Deployment

The project includes Docker deployment configuration.

After configuring the required production environment variables and persistent storage, use:

```bash
docker compose build
docker compose up -d
```

Check service status:

```bash
docker compose ps
```

View logs:

```bash
docker compose logs -f
```

Stop services:

```bash
docker compose down
```

Refer to the deployment configuration and `.env.example` for the required settings.

## Hackathon Judge Access

**Demo login credentials**

| Field | Value |
|---|---|
| Username | `admin` |
| Password | `login123` |

These credentials are intended only for the isolated hackathon demonstration environment. They must not be reused as production credentials.

## Testing and Verification

The latest recorded local verification reported:

| Test | Result |
|---|---|
| Backend automated tests | 65 passed |
| Frontend production build | Passed |
| Authentication and logout | Verified |
| Dataset upload | Verified |
| Dataset validation | Verified |
| ML model training | Verified |
| Fraud analysis and alerts | Verified |
| Account graph analysis | Verified |
| SHAP explanations | Verified |
| Investigation Assistant fallback | Verified |
| Dataset and model persistence after backend restart | Verified |

**Note:** Public deployment and live browser interaction should be independently verified before being considered complete.

## Future Scope

- Real-time transaction stream monitoring.
- Advanced graph neural network models.
- Temporal fraud pattern detection.
- More sophisticated model monitoring and drift detection.
- Investigator case management enhancements.
- Integration with external financial intelligence systems.
- Scalable cloud deployment.

## Repository

GitHub:

[https://github.com/sanjaysivakumar18/FinTrace](https://github.com/sanjaysivakumar18/FinTrace)

## Conclusion

FinTrace aims to make financial fraud investigation more adaptable, explainable and evidence-driven.

By combining Machine Learning, Graph Intelligence and Explainable AI in one platform, it helps investigators move beyond isolated transaction flags towards understanding suspicious financial behaviour and connected account networks.

**FinTrace — Detect. Investigate. Explain.**

---

*Developed as a hackathon project for SNAPDRAGON 2026.*
