# RetailIQ

[![CI Pipeline](https://github.com/adlimujahidull/retailiq/actions/workflows/ci.yml/badge.svg)](https://github.com/adlimujahidull/retailiq/actions/workflows/ci.yml)
[![Python 3.11](https://img.shields.io/badge/python-3.11-blue.svg)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.104+-green.svg)](https://fastapi.tiangolo.com/)

RetailIQ is an end-to-end Machine Learning system designed to predict customer review risks, estimate shipping logistics durations, and segment customer purchasing behaviors using real-world e-commerce transactional data (~99,000 orders across 9 relational tables from the Olist dataset).

---

## Technical Overview

The platform addresses three core operational problems in e-commerce:

1. **Review Risk Classification**: Identifies orders at high risk of receiving negative customer ratings ($\le 2$ stars) prior to delivery. Utilizes Bayesian historical seller risk rates, interstate route risk indexes, product category risk metrics, and class-balanced calibrated classifiers.
2. **Delivery Duration Regression**: Predicts actual delivery transit times in days using Haversine geographic distances between sellers and buyers, package dimensions, freight cost ratios, and daily logistics velocity requirements.
3. **Customer Behavioral Segmentation**: Clusters unique customers into four actionable business segments using log-standardized Recency, Frequency, and Monetary (RFM) metrics via K-Means.

---

## System Architecture

```mermaid
flowchart LR
    A[Raw Relational CSVs] --> B[DuckDB Ingestion & Feature Pipeline]
    B --> C[Parquet Feature Store]
    C --> D[Model Training & Cross-Validation]
    D --> E[Serialized Model Artifacts]
    E --> F[FastAPI REST API Server]
    F --> G[Streamlit Operational Dashboard]
    F --> H[Natural Language Rule Engine]
```

---

## Model Evaluation & Performance Benchmarks

### 1. Review Risk Classification (`is_bad_review` $\le 2$ stars)
- **Dataset Size**: 95,832 order records
- **Class Distribution**: 87.2% Positive / Neutral, 12.8% Negative
- **Validation**: Stratified 80/20 Train-Test Split (Seed = 42)

| Model Architecture | Accuracy | Precision | Recall | F1-Score | ROC-AUC | PR-AUC |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|
| Baseline (Dummy Classifier) | 87.19% | 0.00% | 0.00% | 0.0000 | 0.5000 | 0.1281 |
| **Logistic Regression (Class-Balanced & Tuned)** | **67.60%** | **22.84%** | **61.10%** | **0.3338** | **0.7154** | **0.2680** |
| Gradient Boosting Classifier | 87.16% | 36.85% | 4.68% | 0.0831 | **0.7251** | **0.2725** |
| Stacking Ensemble (LR + RF + XGBoost) | 87.15% | 37.05% | 4.36% | 0.0780 | 0.7209 | 0.2700 |
| XGBoost Classifier | 73.10% | 23.30% | 52.63% | 0.3219 | 0.6940 | 0.2538 |
| Random Forest Classifier | 86.82% | 27.20% | 3.42% | 0.0608 | 0.6870 | 0.2418 |

> **Note on Performance**: In raw e-commerce order metadata, customer reviews are inherently noisy due to unobserved external factors. Prioritizing high recall (61.10%) enables customer support operations to proactively mitigate ~61% of potential negative experiences before delivery.

### 2. Delivery Time Regression (Shipping Days)
- **Dataset Size**: 95,824 delivered orders
- **Target Variable**: Actual transit duration in days (Mean: 12.52 days, Std: 9.46 days)

| Model Architecture | MAE (Days) | RMSE (Days) | $R^2$ Score | MAE Improvement vs Baseline |
|:---|:---:|:---:|:---:|:---:|
| Baseline (Mean Estimator) | 6.373 | 9.352 | -0.0001 | 0.00 days |
| Ridge Regression | 5.136 | 8.106 | 0.2486 | -1.237 days |
| Random Forest Regressor | 5.115 | 8.071 | 0.2550 | -1.258 days |
| **Gradient Boosting Regressor** | **5.082** | **8.074** | **0.2545** | **-1.291 days** |

### 3. Customer RFM Segmentation
- **Dataset Size**: 93,358 unique customers
- **Segmentation Method**: K-Means Clustering ($k=4$, Silhouette Score = 0.3856)

| Cluster Segment | Customer Count | Avg Recency | Avg Frequency | Avg Monetary Spend |
|:---|:---:|:---:|:---:|:---:|
| **High-Value Champions** | 2,801 | 148 days | 1.12 | R$ 260.05 |
| **Recent Active Low-Spend** | 16,106 | 134 days | 1.00 | R$ 116.90 |
| **At-Risk High Spenders** | 37,747 | 375 days | 1.04 | R$ 237.20 |
| **Dormant / Churned** | 36,704 | 368 days | 1.00 | R$ 45.13 |

---

## Directory Structure

```
retailiq/
├── pyproject.toml             # Project build configuration and dependencies
├── README.md                  # System documentation
├── Dockerfile                 # Multi-stage container definition
├── docker-compose.yml         # Container service orchestration
├── data/                      # Raw datasets and processed Parquet feature store
├── src/retailiq/              # Core Python package
│   ├── data/                  # Ingestion (DuckDB), cleaning, and feature engineering
│   ├── models/                # Training, validation, SHAP analysis, and serialization
│   ├── api/                   # FastAPI application routes and Pydantic schemas
│   └── llm/                   # Natural language explanation rule engine
├── dashboard/                 # Streamlit web application
├── models/                    # Serialized model artifacts (.joblib)
├── tests/                     # Automated test suite (pytest)
└── reports/figures/           # Generated evaluation plots and figures
```

---

## Local Setup & Execution

### 1. Installation
```bash
git clone https://github.com/adlimujahidull/retailiq.git
cd retailiq
pip install -e .
```

### 2. Pipeline Execution
```bash
# Build feature store from raw CSVs
python -m retailiq.data.build_dataset

# Train model components
python -m retailiq.models.train_classifier
python -m retailiq.models.train_regressor
python -m retailiq.models.train_clustering
```

### 3. Serving API & UI Dashboard
```bash
# Start FastAPI server
uvicorn retailiq.api.main:app --reload --port 8000

# Start Streamlit dashboard (in a separate terminal)
streamlit run dashboard/app.py
```

### 4. Running Tests
```bash
pytest -v
```

---

## Containerized Deployment

To build and run the application stack with Docker Compose:

```bash
docker compose up --build
```

- REST API Interface: `http://localhost:8000/docs`
- Operational Dashboard: `http://localhost:8501`
