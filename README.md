# Telecom Customer Churn Analysis Platform

An end-to-end, production-ready Data Science & Machine Learning web application for predicting telecom customer churn, quantifying revenue at risk, explaining predictions with SHAP, running SQLite analytics, and recommending targeted retention actions.

## Key Capabilities

- **Leakage-Free ML Pipeline**: Stratified train / validation / test workflow comparing Random Forest, XGBoost, Gradient Boosting, and Logistic Regression with independent preprocessing pipelines, PR-AUC, Brier score calibration, and validation-tuned decision thresholds.
- **Explainable AI (SHAP & Permutation Importance)**: Real `TreeExplainer` SHAP global & per-customer attributions alongside scikit-learn `permutation_importance`.
- **Customer Segmentation & Revenue at Risk**: Mutually exclusive segments (`At Risk`, `Dormant`, `Loyal`), risk categories (`High`, `Medium`, `Low`), revenue-at-risk calculation, and explainable retention actions.
- **SQL Analytics**: SQLite analytical queries for call duration, customer value/CLV, service complaints, and usage aggregation, verified against Pandas.
- **Hardened FastAPI Backend & Interactive Dashboard**: Isolated per-request CSV scoring, strict schema/size validation, `/health` probe, CORS configuration, XSS-safe vanilla JS dashboard with search/filters, and Docker/Render deployment support.

## Architecture

```text
Raw Telecom CSVs ──▶ Schema & Split Validation ──▶ Leakage-Free Feature Engineering
                                                            │
     ┌──────────────────────────────────────────────────────┴──────────────────────┐
     ▼                                                                             ▼
SQLite Analytics (sql/*.sql)                                  Stratified Train / Val / Test
     │                                                                             │
     ▼                                                                             ▼
BI Summaries                                                  Random Forest / XGBoost / GB / LR
                                                                                   │
                                                                                   ▼
FastAPI Backend (webapp.py) ◀── Model + Metadata + SHAP + Segmentation ◀───────────┘
     │
     ▼
Responsive Analytics Dashboard (index.html, script.js, styles.css)
```

## Model Performance (Held-Out Test Set, Leakage-Free)

| Model | Val ROC-AUC | Test Accuracy | Test Precision | Test Recall | Test F1 | Test ROC-AUC | Test PR-AUC |
|---|---|---|---|---|---|---|---|
| **Random Forest** *(Selected)* | **87.31%** | **97.75%** | **97.62%** | **86.32%** | **91.62%** | **93.30%** | **90.84%** |
| XGBoost | 87.12% | 97.75% | 97.62% | 86.32% | 91.62% | 93.34% | 90.88% |
| Gradient Boosting | 86.79% | 97.90% | 100.00% | 85.26% | 92.05% | 92.86% | 90.67% |
| Logistic Regression | 81.56% | 87.71% | 55.12% | 73.68% | 63.06% | 87.46% | 60.64% |

*(Note: Earlier pre-audit metrics of 99.25% accuracy / 99.82% ROC-AUC were caused by post-outcome target leakage in `customer_feedback.csv`, which has been removed.)*

## Quick Start

### 1. Setup Environment
```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Run the ML & Analytics Pipeline
```powershell
$env:PYTHONPATH = "$PWD\src"
python -m telecom_churn.pipeline
```

### 3. Start the Web Application
```powershell
$env:PYTHONPATH = "$PWD\src"
python webapp.py
```
Open `http://127.0.0.1:8000` (API docs at `http://127.0.0.1:8000/docs`).

### 4. Run Tests
```powershell
.venv\Scripts\python.exe -m pytest -v
```

## Docker & Cloud Deployment
Build and run locally with Docker:
```bash
docker build -t telecom-churn-app .
docker run -p 8000:8000 telecom-churn-app
```
A `render.yaml` Blueprint and `.env.example` are included for one-click deployment on Render (Docker Web Service with `/health` check).

## Documentation
See [docs/TECHNICAL_DOCUMENTATION.md](docs/TECHNICAL_DOCUMENTATION.md) for the complete Data Dictionary, Feature Dictionary, Model Evaluation Report, SQL Schema, API Reference, and Testing Report.
