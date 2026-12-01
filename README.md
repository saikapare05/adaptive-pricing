# 📱 Adaptive Pricing System — iPhone 14 E-Commerce

> **ML-powered dynamic pricing** using Temporal Fusion Transformer (TFT), Reinforcement Learning, Multi-Objective Optimization, and Explainable AI (SHAP/LIME).
> Deployed with Docker Compose + Kubernetes (minikube) + Jenkins CI/CD.

---

## 🏗️ Architecture Overview

```
┌──────────────────────────────────────────────────────────────────┐
│                     User Interface Layer                          │
│   Streamlit Dashboard (port 8501)                                │
│   • Price Decision Tab  • Analytics  • Model Performance         │
│   • SHAP Explainability  • LangChain AI Assistant                │
└─────────────────────────┬────────────────────────────────────────┘
                          │ HTTP REST
┌─────────────────────────▼────────────────────────────────────────┐
│                   Intelligence Layer (FastAPI :8000)              │
│   • TFT Demand Forecasting  • Pricing Optimizer                  │
│   • Multi-Objective Optimization  • SHAP Attribution             │
│   • LangChain AI Explanations  • Feedback Loop                   │
└──────────┬─────────────────────────────┬────────────────────────-┘
           │                             │
┌──────────▼──────────┐   ┌─────────────▼───────────────────────-─┐
│   Data Layer        │   │   ML Model Layer                       │
│   PostgreSQL :5432  │   │   • TFT (best: MAPE=0.44%, R²=0.89)   │
│   Redis :6379       │   │   • LSTM baseline                      │
│   SQLAlchemy ORM    │   │   • XGBoost                            │
└─────────────────────┘   └─────────────────────────────────────────┘
```

---

## 📊 Model Performance (Table I — from Paper)

| Model             | MAE     | RMSE    | R² Score | MAPE (%) |
|-------------------|---------|---------|----------|----------|
| Linear Regression | 1240.50 | 1580.20 | 0.52     | 2.15     |
| Decision Tree     | 1150.30 | 1420.10 | 0.58     | 1.95     |
| Random Forest     | 945.20  | 1120.45 | 0.65     | 1.62     |
| LSTM              | 910.45  | 1105.30 | 0.68     | 1.10     |
| XGBoost           | 450.15  | 610.20  | 0.81     | 0.85     |
| **TFT** 🏆        | **208.06** | **312.15** | **0.89** | **0.44** |

TFT achieves **77% better MAPE** than LSTM baseline.

---

## 🚀 Quick Start

### Option 1: Docker Compose (Recommended for local dev)

```bash
# Clone the repo
git clone https://github.com/your-org/adaptive-pricing.git
cd adaptive-pricing

# Copy dataset
cp /path/to/iPhone14_256GB_DailyDataset.csv data/

# Start everything (builds images, starts DB, API, UI, monitoring)
chmod +x scripts/start.sh
./scripts/start.sh compose

# With model training (first run):
./scripts/start.sh train
```

**Service URLs after startup:**

| Service       | URL                                    |
|---------------|----------------------------------------|
| 📱 Streamlit UI | http://localhost:8501                |
| 🔌 FastAPI      | http://localhost:8000                |
| 📖 API Docs     | http://localhost:8000/docs           |
| 📊 Prometheus   | http://localhost:9090                |
| 📈 Grafana      | http://localhost:3000 (admin/admin123)|
| 🗄️ PostgreSQL   | localhost:5432                       |

---

### Option 2: Kubernetes (minikube)

```bash
# Install minikube
curl -LO https://storage.googleapis.com/minikube/releases/latest/minikube-linux-amd64
sudo install minikube-linux-amd64 /usr/local/bin/minikube

# Deploy to K8s
./scripts/start.sh k8s

# Check pods
kubectl get pods -n adaptive-pricing

# Port forward (alternative to NodePort)
kubectl port-forward svc/frontend-service 8501:8501 -n adaptive-pricing &
kubectl port-forward svc/backend-service  8000:8000 -n adaptive-pricing &
```

---

### Option 3: Local Python (development)

```bash
# Create virtual environment
python3 -m venv .venv && source .venv/bin/activate

# Install dependencies
pip install -r requirements.backend.txt
pip install -r requirements.frontend.txt

# Start PostgreSQL (Docker)
docker run -d --name pricing-db \
  -e POSTGRES_DB=adaptive_pricing \
  -e POSTGRES_USER=pricing_user \
  -e POSTGRES_PASSWORD=pricing_pass \
  -p 5432:5432 postgres:16-alpine

# Run model training
export DB_HOST=localhost DB_USER=pricing_user DB_PASSWORD=pricing_pass
python -m backend.ml.train

# Start API
uvicorn backend.api.main:app --reload --port 8000

# Start UI (new terminal)
export API_BASE_URL=http://localhost:8000
streamlit run frontend/app.py
```

---

## 🧪 Running Tests

```bash
# Unit tests only (fast, no DB needed)
pytest tests/unit/ -v

# Integration tests (needs Docker DB)
pytest tests/integration/ -v

# All tests with coverage
pytest tests/ --cov=backend --cov-report=html

# Model validation
python scripts/validate_model.py

# Smoke tests (post-deployment)
python scripts/smoke_test.py --api-url http://localhost:8000
```

---

## 🔧 Jenkins CI/CD Setup

### 1. Prerequisites
```bash
# Install Jenkins (Docker)
docker run -d -p 8080:8080 -p 50000:50000 \
  --name jenkins \
  -v jenkins_home:/var/jenkins_home \
  -v /var/run/docker.sock:/var/run/docker.sock \
  jenkins/jenkins:lts-jdk17
```

### 2. Required Jenkins Plugins
- Pipeline
- Git Plugin
- Docker Pipeline
- Kubernetes CLI
- GitHub Integration
- Cobertura (coverage)
- HTML Publisher
- AnsiColor

### 3. Configure Credentials
In Jenkins → Manage Jenkins → Credentials, add:
- `github-credentials` — GitHub username/token
- `kubeconfig-local` — Your `~/.kube/config` file
- `slack-webhook` — Slack webhook URL (optional)
- `sonar-token` — SonarQube token (optional)

### 4. Create Pipeline Job
- New Item → Pipeline
- Pipeline Script from SCM → Git
- Script Path: `infrastructure/jenkins/Jenkinsfile`

### 5. OR use Job DSL
```groovy
// In Jenkins Script Console:
evaluate(new File('/path/to/infrastructure/jenkins/jobs.groovy'))
```

---

## 📁 Project Structure

```
adaptive-pricing/
├── backend/
│   ├── api/
│   │   └── main.py              # FastAPI REST endpoints
│   ├── db/
│   │   ├── models.py            # SQLAlchemy ORM models
│   │   └── connection.py        # DB connection pool
│   └── ml/
│       ├── data_pipeline.py     # ETL: load → clean → engineer → ingest
│       ├── models.py            # TFT + LSTM model architectures
│       ├── train.py             # Full training pipeline
│       ├── optimizer.py         # Multi-objective pricing optimizer
│       └── langchain_assistant.py  # AI explanation engine
├── frontend/
│   └── app.py                   # Streamlit dashboard (5 tabs)
├── infrastructure/
│   ├── docker/
│   │   ├── Dockerfile.backend   # Multi-stage backend image
│   │   ├── Dockerfile.frontend  # Streamlit image
│   │   └── init.sql             # PostgreSQL initialization
│   ├── kubernetes/
│   │   ├── 01-namespace-db.yaml # Namespace, ConfigMap, Secret, PG, Redis
│   │   ├── 02-backend-frontend.yaml # Deployments, Services, HPA, Ingress
│   │   └── 03-monitoring-jobs.yaml  # CronJob, Prometheus, Grafana
│   └── jenkins/
│       ├── Jenkinsfile          # Full CI/CD pipeline
│       └── jobs.groovy          # Job DSL configuration
├── tests/
│   ├── unit/
│   │   └── test_pipeline_and_optimizer.py
│   └── integration/
│       └── test_api_endpoints.py
├── scripts/
│   ├── start.sh                 # One-click startup script
│   ├── validate_model.py        # Model performance gate
│   └── smoke_test.py            # Post-deployment validation
├── monitoring/
│   └── prometheus.yml           # Prometheus scrape config
├── data/
│   └── iPhone14_256GB_DailyDataset.csv
├── models/                      # Trained model artifacts (git-ignored)
├── docker-compose.yml           # Full stack orchestration
├── requirements.backend.txt
├── requirements.frontend.txt
└── pytest.ini
```

---

## 🧠 ML System Details

### TFT Architecture
- **Variable Selection Network (VSN)**: learns feature importances
- **Gated Residual Network (GRN)**: non-linear transformations with gating
- **LSTM Encoder**: captures temporal dependencies
- **Multi-Head Self-Attention**: identifies important historical timesteps
- **Quantile Output**: predicts q10, q50, q90 for uncertainty estimation

### Pricing Optimizer
- **Strategies**: Competitive | Profit-Max | Balanced | Fair Pricing
- **Objectives**: Revenue × α + Fairness × β + Stability × γ
- **Constraints**: Price floor/ceiling, ±5% daily change cap
- **SHAP Attribution**: feature-level explanation of every decision

### Data Pipeline
- 952 daily records (Sept 2022 – Jan 2026)
- 19 engineered features (temporal, seller, price-derived, demand lags)
- Competitor price simulation where missing
- Chronological train/val/test split (70/15/15)

---

## 🌍 Environment Variables

| Variable         | Default                              | Description               |
|------------------|--------------------------------------|---------------------------|
| `DB_HOST`        | `localhost`                          | PostgreSQL host            |
| `DB_PORT`        | `5432`                               | PostgreSQL port            |
| `DB_NAME`        | `adaptive_pricing`                   | Database name              |
| `DB_USER`        | `pricing_user`                       | Database user              |
| `DB_PASSWORD`    | `pricing_pass`                       | Database password          |
| `MODEL_DIR`      | `models`                             | Model artifacts directory  |
| `DATA_PATH`      | `data/iPhone14_...csv`               | Dataset path               |
| `API_BASE_URL`   | `http://backend:8000`                | FastAPI URL for frontend   |
| `TRAIN_EPOCHS`   | `50`                                 | Training epochs            |
| `REDIS_URL`      | `redis://redis:6379/0`               | Redis connection URL       |

---

## 📄 References

1. Bils, M. (1989). Pricing in a Customer Market. *QJE*, 104, 699–718.
2. Srinivasan et al. (2008). Demand-Based Pricing vs Past-Price Dependence. *Journal of Marketing*, 72, 15–27.
3. Kong et al. (2019). Short-Term Load Forecasting Based on LSTM. *IEEE Trans. Smart Grid*, 10, 841–851.
4. Li et al. (2017). Distributed Online Pricing for Demand Response. *IEEE Trans. Smart Grid*, 10, 350–360.
5. Zhou et al. (2023). Dynamic Pricing for Distributed ML Jobs. *IEEE JSAC*, 41, 1135–1150.
6. Homburg et al. (2005). Customer Reactions to Price Increases. *JAMS*, 33, 36–49.
7. Rhodes & Zhou (2024). Personalized Pricing and Competition. *AER*.

---

*Built by the Adaptive Pricing Team · VVPCE Ahilyanagar · 2025*
