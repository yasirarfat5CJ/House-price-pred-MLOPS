"""
# MLOps Architecture Documentation

## System Overview

This document provides a comprehensive technical overview of the Housing Price Prediction MLOps pipeline, including architecture decisions, data flows, and deployment patterns.

"""


# ARCHITECTURE DOCUMENTATION
# ==========================
# Housing Price Prediction - MLOps Pipeline
#
# Last Updated: June 2024
# Version: 1.0.0


## 1. HIGH-LEVEL ARCHITECTURE
## ===========================

```
┌─────────────────────────────────────────────────────────────┐
│                    ML PIPELINE ORCHESTRATION                 │
├─────────────────────────────────────────────────────────────┤
│                                                               │
│  ┌─────────────────┐  ┌──────────────────┐  ┌─────────────┐  │
│  │ Data Sources    │  │ Reference Data   │  │ Production  │  │
│  │                 │  │ (Baseline)       │  │ Data        │  │
│  └────────┬────────┘  └────────┬─────────┘  └──────┬──────┘  │
│           │                    │                    │         │
│           └────────────────────┼────────────────────┘         │
│                                ▼                              │
│                    ┌──────────────────────┐                   │
│                    │  Data Preprocessing  │                   │
│                    │  (src/preprocess.py) │                   │
│                    │                      │                   │
│                    │ • Feature Scaling    │                   │
│                    │ • Imputation         │                   │
│                    │ • Normalization      │                   │
│                    └────────────┬─────────┘                   │
│                                 ▼                             │
│                    ┌──────────────────────┐                   │
│                    │  Model Training      │                   │
│                    │  (src/train.py)      │                   │
│                    │                      │                   │
│                    │ • Random Forest      │                   │
│                    │ • MLflow Tracking    │                   │
│                    │ • Artifact Storage   │                   │
│                    └────────────┬─────────┘                   │
│                                 ▼                             │
│                    ┌──────────────────────┐                   │
│                    │  Model Registry      │                   │
│                    │  mlruns/artifacts/   │                   │
│                    │                      │                   │
│                    │ • model.pkl          │                   │
│                    │ • preprocessor.pkl   │                   │
│                    └────────────┬─────────┘                   │
│                                 ▼                             │
│            ┌────────────────────────────────────┐             │
│            │                                    │             │
│     ┌──────▼──────┐             ┌───────▼──────┐│             │
│     │  API Server │             │  Monitoring  ││             │
│     │ (FastAPI)   │             │ (Evidently)  ││             │
│     │  :8000      │             │              ││             │
│     └─────────────┘             └──────┬───────┘│             │
│                                        │        │             │
│                                  Drift Detected│             │
│                                        │        │             │
│                                        ▼        ▼             │
│                              Trigger Retraining │             │
│                              Loop ──────────────┘             │
│                                                               │
└─────────────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────────────┐
│                    CICD & DEPLOYMENT                         │
├─────────────────────────────────────────────────────────────┤
│                                                               │
│  GitHub Actions (Weekly/Manual)                              │
│  ↓                                                            │
│  Run Monitor Pipeline                                        │
│  ↓                                                            │
│  Detect Drift?                                               │
│  ├─ Yes → Retrain → Upload Artifacts                         │
│  └─ No → Continue Monitoring                                 │
│  ↓                                                            │
│  Deploy (Optional)                                           │
│  ├─ Docker Container                                         │
│  ├─ Kubernetes Pod                                           │
│  └─ Cloud Service (AWS/GCP/Azure)                            │
│                                                               │
└─────────────────────────────────────────────────────────────┘
```


## 2. DETAILED COMPONENT ARCHITECTURE
## ===================================

### 2.1 Data Preprocessing (`src/preprocess.py`)

**Purpose**: Handle data generation, feature engineering, and scaling

**Key Components**:
```python
generate_reference_dataset()  # Generate 1000 baseline samples
generate_production_dataset() # Generate 200 samples with 30% drift
create_preprocessor()        # Create sklearn Pipeline
fit_preprocessor()           # Fit on training data
preprocess_data()            # Transform new data
save_preprocessor()          # Persist to disk
load_preprocessor()          # Load from disk
```

**Data Pipeline**:
```
Raw Features              Scaled Features
──────────────────────────────────────────
sqft (800-4000)    →  [scaled: -2 to +2]
bedrooms (1-5)     →  [scaled: -1 to +1]
bathrooms (1-3.5)  →  [scaled: -1 to +1]
age (0-60)         →  [scaled: -2 to +2]
```

**Design Decisions**:
- StandardScaler: Normalized distribution for RF model
- SimpleImputer: Handle missing values (mean strategy)
- ColumnTransformer: Modular, reproducible preprocessing
- Artifact Persistence: Preprocessor saved separately from model


### 2.2 Model Training (`src/train.py`)

**Purpose**: Train, evaluate, and log models with MLflow

**Training Pipeline**:
```python
ModelTrainer
├── load_data()           # Load CSV dataset
├── preprocess()          # Apply preprocessing pipeline
├── train()               # Fit Random Forest
├── evaluate()            # Calculate metrics
├── save_artifacts()      # Persist model & preprocessor
└── log_to_mlflow()       # Log to MLflow
```

**Model Configuration**:
- Algorithm: Random Forest Regressor
- n_estimators: 100 (configurable)
- max_depth: 15 (prevents overfitting)
- random_state: 42 (reproducibility)

**Metrics Tracked**:
```
Root Mean Squared Error (RMSE)
Mean Absolute Error (MAE)
R-squared (R²) Score
```

**MLflow Integration**:
```
Run
├── Params: n_estimators, max_depth, test_size
├── Metrics: rmse, mae, r2
├── Artifacts:
│   ├── model/
│   │   ├── model.pkl
│   │   └── metadata.yaml
│   └── artifacts/
│       └── preprocessor.pkl
└── Tags: model_version, dataset, etc.
```


### 2.3 Monitoring & Drift Detection (`src/monitor.py`)

**Purpose**: Detect data drift and trigger retraining

**Monitoring Pipeline**:
```python
DriftMonitor
├── load_datasets()       # Load reference + production data
├── detect_drift()        # Run Evidently tests
├── should_retrain()      # Check thresholds
└── trigger_retraining()  # Retrain if drift detected
```

**Drift Detection Method**:
- Statistical Test: Wasserstein Distance
- Features Monitored: sqft, price
- Threshold: 0.5 (p-value)

**Drift Scenario**:
```
Reference Distribution    Production Distribution
───────────────────────   ────────────────────────
sqft: μ=2000, σ=500      sqft: μ=2600, σ=500 ← 30% shift
price: μ=150k, σ=50k     price: μ=195k, σ=50k ← 30% shift

Result: Wasserstein distance > threshold
Action: Trigger retraining on combined dataset
```

**Retraining Logic**:
```
If drift_detected AND drift_score > threshold:
  1. Combine reference + production data
  2. Save combined_data.csv
  3. Execute train.py with combined data
  4. Log new model version
  5. Update artifacts (model.pkl, preprocessor.pkl)
Else:
  Continue monitoring
```


### 2.4 FastAPI Application (`api/main.py`, `api/schemas.py`)

**API Architecture**:
```
┌──────────────────────────────────────┐
│         FastAPI Application          │
├──────────────────────────────────────┤
│  Startup: Load model & preprocessor  │
├──────────────────────────────────────┤
│  Routes:                             │
│  ├─ GET  /           → Root info     │
│  ├─ GET  /health     → Status check  │
│  ├─ POST /predict    → Prediction    │
│  ├─ GET  /docs       → Swagger UI    │
│  └─ GET  /redoc      → ReDoc         │
├──────────────────────────────────────┤
│  Shutdown: Cleanup resources         │
└──────────────────────────────────────┘
```

**Pydantic Schemas**:
```python
HousingFeatures              # Input validation
├── sqft: float (500-10000)
├── bedrooms: int (1-10)
├── bathrooms: float (1-10, multiple of 0.5)
└── age_of_house: int (0-150)

PredictionResponse           # Output response
├── predicted_price: float
├── features: HousingFeatures
└── model_version: str

HealthResponse               # Health check
├── status: str
├── model_loaded: bool
└── preprocessor_loaded: bool
```

**Request/Response Flow**:
```
HTTP POST /predict
├── Body: HousingFeatures (JSON)
├── Validation: Pydantic schema check
├── Transform: Apply preprocessor
├── Inference: Model.predict()
└── Response: PredictionResponse (JSON)

HTTP Status Codes:
├── 200: Success
├── 422: Validation error
├── 500: Server error
└── 503: Service unavailable
```


### 2.5 Containerization (Dockerfile)

**Multi-Stage Build Strategy**:
```
Stage 1: Builder
├── Base: python:3.10-slim
├── Install: build-essential, pip packages
└── Output: Compiled Python packages

Stage 2: Runtime
├── Base: python:3.10-slim
├── Copy: Python packages from builder
├── Copy: Application code
├── Expose: Port 8000
└── Health: Curl-based health checks

Optimization:
├── Minimal base image
├── No build tools in final image
├── Efficient layer caching
└── Total size: ~500MB
```


### 2.6 CI/CD Pipeline (GitHub Actions)

**Workflow Triggers**:
```yaml
on:
  workflow_dispatch:        # Manual trigger via UI
  schedule:
    - cron: '0 0 * * 1'    # Weekly (Monday 00:00 UTC)
```

**Pipeline Steps**:
```
1. Checkout Code
2. Setup Python 3.10
3. Install Dependencies
4. Generate Datasets
5. Run Monitoring (src/monitor.py)
   ├── Detect Drift
   ├── If detected: Trigger Retraining
   └── Log Results
6. Upload Artifacts
7. Generate Report
8. Notify Status
```


## 3. DATA FLOW DIAGRAMS
## ====================

### 3.1 Training Flow

```
CSV Dataset
    ↓
Preprocess (StandardScaler)
    ↓
Train-Test Split (80-20)
    ↓
Train Random Forest
    ↓
Evaluate (RMSE, MAE, R²)
    ↓
MLflow
├── Log Metrics
├── Log Hyperparams
├── Log Model Artifact
└── Log Preprocessor

Save to Disk
├── mlruns/artifacts/model.pkl
└── mlruns/artifacts/preprocessor.pkl
```


### 3.2 Prediction Flow

```
HTTP Request (/predict)
    ↓
Parse JSON → HousingFeatures
    ↓
Pydantic Validation
    ├─ sqft in range?
    ├─ bedrooms in range?
    ├─ bathrooms multiple of 0.5?
    └─ age valid?
    ↓
Load Preprocessor (mlruns/artifacts/preprocessor.pkl)
    ↓
Transform Features (StandardScaler)
    ↓
Load Model (mlruns/artifacts/model.pkl)
    ↓
Model.predict() → Price
    ↓
PredictionResponse (JSON)
    ↓
HTTP 200 Response
```


### 3.3 Drift Detection & Retraining Flow

```
Reference Data (Baseline)     Production Data (New)
         ↓                              ↓
    Load CSV                      Load CSV
         └──────────────┬─────────────┘
                        ↓
               Evidently AI Tests
               (Wasserstein Distance)
                        ↓
                Is Drift Score
                  > Threshold?
                    /          \
                   /            \
                NO              YES
                ↓                ↓
            Continue         Combine Datasets
            Monitor          (ref + prod)
                                ↓
                           Save combined.csv
                                ↓
                           Retrain Model
                                ↓
                        Log to MLflow (v1.1)
                                ↓
                        Update Artifacts
                                ↓
                        API Loads New Model
```


## 4. DEPLOYMENT ARCHITECTURES
## ============================

### 4.1 Local Development

```
Developer Machine
├── Python 3.10 venv
├── MLflow (localhost:5000)
├── FastAPI (localhost:8000)
├── SQLite (mlruns/)
└── CSV Files (data/)
```

**Commands**:
```bash
python setup.py           # Complete setup
make api                  # Start API
make monitor              # Run drift detection
make mlflow               # View experiments
```


### 4.2 Docker Deployment

```
Docker Host
├── Container: housing-price-api:v1.0
│   ├── FastAPI (0.0.0.0:8000)
│   ├── Model Artifacts (mounted)
│   └── Datasets (mounted)
└── Health Check: /health (30s interval)

Volumes:
├── ./mlruns:/app/mlruns        (R/W)
└── ./data:/app/data            (R/W)
```

**Commands**:
```bash
docker build -t housing-price-api:v1.0 .
docker run -p 8000:8000 \
  -v $(pwd)/mlruns:/app/mlruns \
  -v $(pwd)/data:/app/data \
  housing-price-api:v1.0
```


### 4.3 Docker Compose (Development)

```
Docker Compose Services
├── API Service (housing-price-api:v1.0)
│   ├── Port: 8000
│   ├── Health Check: enabled
│   └── Network: mlops-network
│
└── MLflow Service (mlflow:latest)
    ├── Port: 5000
    ├── Backend: file:///mlflow/mlruns
    └── Network: mlops-network

Volumes:
├── ./mlruns (shared)
└── ./data (shared)
```

**Commands**:
```bash
docker-compose up -d      # Start all services
docker-compose ps         # Check status
docker-compose logs -f    # View logs
docker-compose down       # Stop services
```


### 4.4 Kubernetes Deployment

```
Kubernetes Cluster
│
├── Namespace: mlops-prod
│
├── Deployment: housing-price-api
│   ├── Replicas: 3
│   ├── Image: gcr.io/project/housing-price-api:v1.0
│   ├── Port: 8000
│   ├── Resources:
│   │   ├── Requests: 256Mi memory, 100m CPU
│   │   └── Limits: 512Mi memory, 500m CPU
│   ├── Liveness Probe: /health (30s)
│   └── Readiness Probe: /health (10s)
│
├── Service: housing-price-api-svc
│   ├── Type: LoadBalancer
│   └── Port: 8000:8000
│
├── ConfigMap: model-config
│   ├── MODEL_VERSION=v1.0
│   └── DRIFT_THRESHOLD=0.5
│
├── PersistentVolume: model-storage
│   ├── Size: 10Gi
│   ├── AccessMode: ReadWriteMany
│   └── Path: /models
│
└── CronJob: drift-monitor
    ├── Schedule: 0 0 * * 1 (Weekly)
    ├── Image: ghcr.io/project/mlops-monitor:v1.0
    └── Command: python src/monitor.py
```


## 5. CONFIGURATION MANAGEMENT
## ============================

### 5.1 Environment Variables

```python
# .env file or environment
API_HOST=0.0.0.0
API_PORT=8000
MLFLOW_TRACKING_URI=mlruns
MLFLOW_EXPERIMENT_NAME=housing_price_prediction
DRIFT_THRESHOLD=0.5
MODEL_VERSION=v1.0
LOG_LEVEL=INFO
```

### 5.2 Configuration Hierarchy

```
Default Values (hardcoded)
        ↓
Environment Variables
        ↓
.env File
        ↓
Command Line Arguments
        ↓
Runtime Configuration
```


## 6. ERROR HANDLING & RECOVERY
## =============================

### 6.1 Data Validation

```python
Pydantic Schema Validation
├── Type checking
├── Range validation
├── Custom validators
└── Detailed error messages
```

### 6.2 Model Loading

```python
Startup
├── Try load model
│   ├── If missing → Log ERROR
│   ├── If corrupted → Log ERROR
│   └── If loaded → Continue
├── Try load preprocessor
│   ├── If missing → Log ERROR
│   ├── If corrupted → Log ERROR
│   └── If loaded → Continue
└── Set model_loaded flag
```

### 6.3 Prediction Error Handling

```python
Predict Endpoint
├── Validate input (422 error)
├── Check model loaded (503 error)
├── Try preprocess
│   └── On error → 500 error
├── Try predict
│   └── On error → 500 error
└── Validate output (negative price → 0)
```


## 7. MONITORING & OBSERVABILITY
## =============================

### 7.1 Application Metrics

```
Health Check (/health)
├── Model loaded: Yes/No
├── Preprocessor loaded: Yes/No
└── Status: Healthy/Unhealthy

MLflow Tracking
├── Run ID
├── Experiment Name
├── Metrics: RMSE, MAE, R²
├── Parameters: n_estimators, max_depth
└── Artifacts: model, preprocessor
```

### 7.2 Drift Monitoring

```
Evidently AI Tests
├── Feature: sqft
│   ├── Distribution shift: Yes/No
│   ├── Wasserstein distance: 0.72
│   └── P-value: < 0.001
└── Feature: price
    ├── Distribution shift: Yes/No
    ├── Wasserstein distance: 0.68
    └── P-value: < 0.001

Decision: Retrain if any feature exceeds threshold
```

### 7.3 API Logs

```
Format: timestamp | level | component | message

Examples:
2024-06-01T10:30:45 | INFO | API | Server started
2024-06-01T10:30:46 | INFO | API | Model loaded
2024-06-01T10:31:00 | INFO | API | Health check: OK
2024-06-01T10:31:15 | INFO | API | Prediction request: sqft=2500
2024-06-01T10:31:15 | INFO | API | Prediction result: $450,000.50
```


## 8. SECURITY CONSIDERATIONS
## ==========================

### 8.1 Input Validation

✓ Pydantic schema validation
✓ Range checks for all features
✓ Type enforcement
✓ Sanitized error messages

### 8.2 Model Safety

✓ Output validation (non-negative prices)
✓ Bounds checking
✓ Exception handling

### 8.3 Deployment Security

✓ Docker minimal base image
✓ Non-root user execution (recommended)
✓ Health checks for availability
✓ No credentials in code

### 8.4 Data Privacy

✓ Local data storage
✓ No external API calls
✓ No PII in logs
✓ Configurable retention policies


## 9. PERFORMANCE CHARACTERISTICS
## ===============================

### 9.1 API Performance

```
Latency:
├── Cold start: 2-3 seconds
├── Warm start: <100ms
├── Per prediction: 50-80ms
└── Health check: <5ms

Throughput:
├── Single instance: ~10-15 req/sec
├── With 3 replicas: ~30-45 req/sec
└── With load balancing: Horizontal scaling

Memory:
├── Model artifacts: ~300MB
├── Preprocessor: ~50MB
├── Runtime overhead: ~150MB
└── Total: ~500MB per container
```

### 9.2 Training Performance

```
Dataset size: 1000 samples
├── Preprocessing: 1-2 seconds
├── Model training: 3-5 seconds
├── Evaluation: 1-2 seconds
└── Total: 5-9 seconds

MLflow logging: 500ms - 1s

Retraining (1200 samples): 10-15 seconds
```

### 9.3 Monitoring Performance

```
Drift detection:
├── Data loading: 1-2 seconds
├── Statistical tests: 3-5 seconds
├── Report generation: 1-2 seconds
└── Total: 5-9 seconds

Retraining (if triggered): +10-15 seconds
```


## 10. TECHNOLOGY RATIONALE
## =======================

### Why Random Forest?

✓ Non-linear relationships
✓ Feature importance insights
✓ Robust to outliers
✓ Fast inference
✓ Minimal preprocessing needs
✗ Large model size (handled with serialization)

### Why Scikit-Learn?

✓ Production-ready
✓ Excellent documentation
✓ Ecosystem (joblib, Pipeline)
✓ Reproducibility
✓ Simple API

### Why FastAPI?

✓ Modern async support
✓ Automatic Swagger UI
✓ Pydantic validation
✓ Fast performance
✓ Easy deployment

### Why MLflow?

✓ Experiment tracking
✓ Model registry
✓ Reproducibility
✓ UI for exploration
✓ No infrastructure overhead

### Why Evidently AI?

✓ Statistical rigor
✓ Multiple test methods
✓ Configurable thresholds
✓ Clear drift reports
✓ Production-ready

### Why Docker?

✓ Environment consistency
✓ Easy deployment
✓ Kubernetes integration
✓ Cloud compatibility
✓ CI/CD friendly


## 11. FUTURE ENHANCEMENTS
## =======================

Planned features:
- [ ] A/B testing framework
- [ ] Model explainability (SHAP/LIME)
- [ ] Advanced monitoring dashboard
- [ ] Automated hyperparameter tuning
- [ ] Multi-model ensemble
- [ ] Feature store integration
- [ ] Advanced security (API keys, SSL)
- [ ] Database backend for artifact storage
- [ ] Streaming prediction support
- [ ] Model versioning and rollback


---

**Document Status**: Final
**Version**: 1.0.0
**Last Updated**: June 2024
**Maintainer**: MLOps Team
