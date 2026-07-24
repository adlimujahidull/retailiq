# RetailIQ — End-to-End ML & AI Platform for E-Commerce Operations

[![CI Pipeline](https://github.com/adlimujahidull/retailiq/actions/workflows/ci.yml/badge.svg)](https://github.com/adlimujahidull/retailiq/actions/workflows/ci.yml)
[![Python 3.11](https://img.shields.io/badge/python-3.11-blue.svg)](https://www.python.org/downloads/release/python-3110/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.104+-green.svg)](https://fastapi.tiangolo.com/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.28+-red.svg)](https://streamlit.io/)

**RetailIQ** is an end-to-end Machine Learning and AI production platform designed to optimize e-commerce logistics and customer operations using the Olist Brazilian E-Commerce dataset (~99,000 order records across 9 relational tables).

---

## 🚀 Key Platform Capabilities

1. **Review-Risk Classifier (Classification)**: Identifies incoming high-risk orders likely to result in poor review ratings ($\le 2$ stars) with Bayesian seller historical risk encoding, interstate route risk index, peak-season temporal flags, Stacking Ensembles, and optimal decision threshold tuning.
2. **Delivery Duration Estimator (Regression)**: Accurately estimates actual shipping delivery time in days using seller-buyer Haversine distances, freight metrics, and package dimensions.
3. **Customer Segmentation Engine (Clustering)**: Groups customers into actionable business personas (e.g. *High-Value Champions*, *At-Risk High Spenders*, *Recent Active Low-Spend*, *Dormant/Churned*) using log-standardized RFM (Recency, Frequency, Monetary) analytics via K-Means.
4. **FastAPI Serving Layer**: Production-grade RESTful API with Pydantic schema validation and automatic Swagger documentation.
5. **Streamlit Operations Dashboard**: Interactive visual web interface for non-technical stakeholders with 1-click sample order presets, real-time risk gauges, SHAP driver inspection, and segment breakdowns.
6. **LLM Explainer**: Translates complex model probabilities and SHAP driver metrics into plain-English narratives and recommended customer service actions.
7. **MLOps Rigor**: Automated unit testing with `pytest`, code quality linting with `ruff`, and CI workflow setup.

---

## 🏗️ Architecture & Flow

```mermaid
flowchart LR
    A[Raw Olist CSVs] --> B[Data Pipeline<br/>clean + validate + feature engineering]
    B --> C[(Feature Store<br/>parquet / DuckDB)]
    C --> D[ML Training<br/>sklearn pipelines]
    D --> E[(Model Registry<br/>MLflow / joblib)]
    E --> F[FastAPI<br/>/predict endpoints]
    F --> G[Streamlit Dashboard]
    F --> H[LLM Explainer<br/>SHAP -> plain English]
    D -.experiments.-> I[MLflow Tracking]
    F --> J[Docker / docker-compose]
```

---

## 📊 Empirical Model Benchmarks

### 1. Review-Risk Classifier (`is_bad_review` $\le 2$ stars)
- **Dataset Size**: 95,832 orders (Target Imbalance: 87.2% Good / 12.8% Bad)
- **Selected Best Model**: **Logistic Regression (GridSearchCV Tuned & Balanced)**
- **Model Card Document**: [`models/model_card_classifier.md`](file:///c:/Users/ASUS%20TUF/Documents/ML%20Project/models/model_card_classifier.md)

| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC | PR-AUC |
|-------|----------|-----------|--------|----------|---------|--------|
| Baseline (Dummy) | 87.19% | 0.00% | 0.00% | 0.0000 | 0.5000 | 0.1281 |
| **Logistic Regression (Tuned)** 🏆 | **67.92%** | **22.75%** | **60.81%** | **0.3313** | **0.7156** | **0.2678** |
| Gradient Boosting | 87.15% | 36.80% | 4.64% | 0.0825 | **0.7246** | **0.2721** |
| Stacking Ensemble (LR+RF+XGB) | 87.16% | 37.10% | 4.52% | 0.0805 | 0.7213 | 0.2704 |
| XGBoost Classifier | 73.12% | 23.35% | 53.52% | 0.3252 | 0.6933 | 0.2541 |
| Random Forest | 86.80% | 27.12% | 3.18% | 0.0569 | 0.6881 | 0.2425 |

*Artifacts generated*: [Confusion Matrix](file:///c:/Users/ASUS%20TUF/Documents/ML%20Project/reports/figures/confusion_matrix_logisticregression.png) | [SHAP Feature Summary](file:///c:/Users/ASUS%20TUF/Documents/ML%20Project/reports/figures/shap_summary_logisticregression.png)

---

### 2. Delivery-Time Regressor (Actual Shipping Days)
- **Dataset Size**: 95,824 delivered orders
- **Target Mean**: 12.52 days (std: 9.46 days)
- **Selected Best Model**: **Gradient Boosting Regressor**

| Model | MAE (days) | RMSE (days) | $R^2$ Score | Improvement vs Baseline |
|-------|------------|-------------|-------------|-------------------------|
| Baseline (Mean Predictor) | 6.373 | 9.352 | -0.0001 | 0.00 days |
| Ridge Regression | 5.136 | 8.106 | 0.2486 | -1.237 days |
| Random Forest Regressor | 5.115 | 8.071 | 0.2550 | -1.258 days |
| **Gradient Boosting Regressor** 🏆 | **5.082** | **8.074** | **0.2545** | **-1.291 days** |

*Artifacts generated*: [Residual Distribution Plot](file:///c:/Users/ASUS%20TUF/Documents/ML%20Project/reports/figures/residual_plot_gradientboostingregressor.png)

---

### 3. Customer RFM Segmentation (K-Means Clustering)
- **Dataset Size**: 93,358 unique customers
- **Feature Space**: Log-transformed Recency, Frequency, and Monetary metrics
- **Optimal Clusters**: $k=4$ (Silhouette Score: 0.3856)

| Cluster Persona | Customer Count | Avg Recency (Days) | Avg Frequency | Avg Monetary (BRL) |
|-----------------|----------------|-------------------|---------------|--------------------|
| **High-Value Champions** | 2,801 | 148 days | 1.12 | R$ 260.05 |
| **Recent Active Low-Spend** | 16,106 | 134 days | 1.00 | R$ 116.90 |
| **At-Risk High Spenders** | 37,747 | 375 days | 1.04 | R$ 237.20 |
| **Dormant / Churned** | 36,704 | 368 days | 1.00 | R$ 45.13 |

*Artifacts generated*: [RFM Cluster Profiles](file:///c:/Users/ASUS%20TUF/Documents/ML%20Project/reports/figures/cluster_rfm_profiles.png)

---

## 🛠️ Project Structure

```
retailiq/
├── pyproject.toml             # Project dependencies and tool configurations
├── README.md                  # Project overview and documentation
├── Dockerfile                 # Multi-stage Docker container build
├── docker-compose.yml         # Container orchestrator
├── data/                      # Raw CSVs & processed parquet feature store
├── notebooks/                 # Jupyter notebooks for EDA and modeling experiments
├── src/retailiq/              # Core Python package
│   ├── data/                  # Ingestion (DuckDB), cleaning, and feature engineering
│   ├── models/                # Training, evaluation, SHAP, & joblib serialization
│   ├── api/                   # FastAPI application & Pydantic schemas
│   └── llm/                   # LLM natural language explanation engine
├── dashboard/                 # Streamlit web application
├── models/                    # Serialized trained model artifacts (.joblib)
├── tests/                     # Automated pytest test suite
└── reports/figures/           # Generated metrics plots and confusion matrices
```

---

## 💻 How to Run Locally

### 1. Installation
```bash
# Clone the repository
git clone https://github.com/adlimujahidull/retailiq.git
cd retailiq

# Install dependencies in editable mode
pip install -e .
```

### 2. Build Dataset & Train Models
```bash
# Step 1: Run data ingestion & feature store generation
python -m retailiq.data.build_dataset

# Step 2: Train & evaluate models
python -m retailiq.models.train_classifier
python -m retailiq.models.train_regressor
python -m retailiq.models.train_clustering
```

### 3. Launch FastAPI Server
```bash
uvicorn retailiq.api.main:app --reload --port 8000
```
- Open Swagger Docs: `http://localhost:8000/docs`

### 4. Launch Streamlit Dashboard
```bash
streamlit run dashboard/app.py
```
- Open Dashboard UI: `http://localhost:8501`

### 5. Run Automated Tests
```bash
pytest -v
```

---

## 🐳 Docker Deployment

To launch the full system (API + Dashboard) via Docker Compose:

```bash
docker compose up --build
```
- FastAPI API: `http://localhost:8000`
- Streamlit Dashboard: `http://localhost:8501`
