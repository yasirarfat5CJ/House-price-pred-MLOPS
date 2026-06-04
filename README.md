# MLOps Pipeline: Housing Price Prediction

An end-to-end MLOps pipeline for real estate price prediction with automated data drift detection, model retraining, API serving, frontend controls, and containerization.

> **Dataset scope:** This project intentionally uses synthetic housing data. The goal is to demonstrate MLOps practices, not to provide market-grade real estate valuation. In a production deployment, `production.csv` would be replaced by real incoming listing, transaction, or broker data.

## Project Overview

This project demonstrates enterprise-grade machine learning operations (MLOps) practices including:

- **Data Preprocessing**: Scikit-Learn Pipeline with ColumnTransformer for numeric scaling and categorical encoding
- **Model Training**: Random Forest Regressor with MLflow experiment tracking
- **Experiment Tracking**: MLflow logging of hyperparameters, metrics, and artifacts
- **Data Drift Detection**: Evidently AI statistical tests to detect distribution shifts
- **Automated Retraining**: Programmatic trigger for model retraining when drift detected
- **Production API**: FastAPI with Pydantic validation and health checks
- **Containerization**: Multi-stage Docker build for production deployment
- **CI/CD Automation**: GitHub Actions workflow for scheduled monitoring and retraining

## System Architecture

```
├── .github/workflows/
│   └── ml_pipeline.yml              # CI/CD automation workflow
├── src/
│   ├── __init__.py
│   ├── preprocess.py                # Data processing & feature engineering
│   ├── train.py                     # Model training with MLflow
│   └── monitor.py                   # Drift detection & retraining logic
├── api/
│   ├── __init__.py
│   ├── main.py                      # FastAPI application
│   └── schemas.py                   # Pydantic validation schemas
├── data/
│   ├── reference.csv                # Synthetic training baseline (1000 samples)
│   ├── production.csv               # Synthetic production drift simulation (200 samples)
│   └── combined.csv                 # Combined dataset (after retraining)
├── mlruns/
│   ├── artifacts/
│   │   ├── model.pkl                # Trained model artifact
│   │   └── preprocessor.pkl         # Fitted preprocessor artifact
│   └── [experiment tracking logs]
├── Dockerfile                       # Multi-stage production build
├── requirements.txt                 # Python dependencies
├── setup.py                         # Setup and demo script
└── README.md                        # This file
```

## Technical Stack

| Component | Technology | Version |
|-----------|-----------|---------|
| Language | Python | 3.10+ |
| ML Framework | Scikit-Learn | 1.4.1 |
| Experiment Tracking | MLflow | 2.10.2 |
| Web Framework | FastAPI | 0.109.2 |
| Server | Uvicorn | 0.27.0 |
| Data Validation | Pydantic | 2.6.3 |
| Drift Detection | Evidently AI | 0.4.22 |
| Containerization | Docker | - |
| CI/CD | GitHub Actions | - |

## Feature Details

### 1. Data Preprocessing (`src/preprocess.py`)

**Dataset Generation:**
- Generates synthetic housing dataset with realistic property, location, and amenity features
- Reference dataset: 1,000 samples with baseline distributions
- Production dataset: 200 samples with intentionally shifted distributions to simulate drift

**Features:**
- `sqft`: Square footage
- `bedrooms`: Number of bedrooms
- `bathrooms`: Number of bathrooms
- `age_of_house`: Age in years
- `parking`: Number of parking spaces
- `floor`: Floor number
- `nearby_school`: Whether a school is nearby
- `nearby_metro`: Whether metro/transit is nearby
- `location`: Neighborhood/locality
- `city`: City
- `area`: City zone/area
- `property_type`: Apartment, independent house, villa, or studio
- `furnishing`: Furnishing level
- `condition`: Property condition
- `price`: Target variable (house price)

**Preprocessing Pipeline:**
- StandardScaler for numeric feature normalization
- OneHotEncoder for categorical features
- SimpleImputer for missing values
- ColumnTransformer for organized feature engineering
- Fitted preprocessor saved as artifact for consistent production inference

### 2. Model Training (`src/train.py`)

**Model Configuration:**
- Algorithm: Random Forest Regressor (100 trees)
- Max depth: 15 levels
- Train-test split: 80-20%

**MLflow Integration:**
- Logs all hyperparameters to MLflow
- Logs metrics: RMSE, MAE, R-squared
- Saves model artifact using `mlflow.sklearn.log_model()`
- Saves preprocessor as MLflow artifact for reproducibility

**Usage:**
```python
from src.train import train_model
result = train_model(n_estimators=100, max_depth=15)
```

### 3. Drift Detection & Retraining (`src/monitor.py`)

**Evidently AI Integration:**
- Uses Wasserstein statistical test for drift detection
- Monitors `sqft` and `price` features for distribution shifts
- Configurable drift threshold (default: 0.5)

In this repository, drift is demonstrated by comparing the synthetic baseline dataset with a synthetic production dataset. With real data, this same monitoring step would compare recent incoming records against the training baseline.

**Retraining Trigger Logic:**
```
IF drift_score[feature] > threshold THEN:
    1. Combine reference + production data
    2. Retrain model on combined dataset
    3. Log new model with updated metrics
    4. Update production artifacts
ELSE:
    No action taken
```

**Example Output:**
```
Drift Detection Results:
sqft: ✓ DRIFT DETECTED (score: 0.7234)
price: ✓ DRIFT DETECTED (score: 0.6891)

Drift Detected! Kicking off retraining pipeline...
```

### 4. FastAPI Application (`api/main.py`)

**Endpoints:**

| Endpoint | Method | Purpose |
|----------|--------|---------|
| `/` | GET | Root with API info |
| `/health` | GET | Health check |
| `/predict` | POST | Make price prediction |
| `/docs` | GET | Swagger UI documentation |
| `/redoc` | GET | ReDoc documentation |

**Request Schema:**
```json
{
  "sqft": 2500,
  "bedrooms": 3,
  "bathrooms": 2.5,
  "age_of_house": 10,
  "parking": 1,
  "floor": 5,
  "nearby_school": 1,
  "nearby_metro": 1,
  "location": "Bandra",
  "city": "Mumbai",
  "area": "West Mumbai",
  "property_type": "Apartment",
  "furnishing": "Semi-furnished",
  "condition": "Good"
}
```

**Response Schema:**
```json
{
  "predicted_price": 450000.50,
  "features": {
    "sqft": 2500,
    "bedrooms": 3,
    "bathrooms": 2.5,
    "age_of_house": 10,
    "parking": 1,
    "floor": 5,
    "nearby_school": 1,
    "nearby_metro": 1,
    "location": "Bandra",
    "city": "Mumbai",
    "area": "West Mumbai",
    "property_type": "Apartment",
    "furnishing": "Semi-furnished",
    "condition": "Good"
  },
  "model_version": "v1.0"
}
```

**Error Handling:**
- 422: Invalid input (Pydantic validation error)
- 500: Model inference failure
- 503: Model/preprocessor not loaded

### 5. Containerization (`Dockerfile`)

**Multi-stage Build:**
1. **Builder stage**: Installs dependencies in a temporary container
2. **Runtime stage**: Copies only necessary files and Python packages

**Features:**
- Based on `python:3.10-slim` for minimal size
- Health check using curl to `/health` endpoint
- Automatic model artifact loading on startup
- Production-ready with `PYTHONUNBUFFERED=1`

**Build & Run:**
```bash
# Build image
docker build -t housing-price-api:v1.0 .

# Run container
docker run -p 8000:8000 housing-price-api:v1.0

# Test API
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"sqft":2500,"bedrooms":3,"bathrooms":2.5,"age_of_house":10,"parking":1,"floor":5,"nearby_school":1,"nearby_metro":1,"location":"Bandra","city":"Mumbai","area":"West Mumbai","property_type":"Apartment","furnishing":"Semi-furnished","condition":"Good"}'
```

### 6. CI/CD Automation (`.github/workflows/ml_pipeline.yml`)

**Triggers:**
- Manual trigger via GitHub Actions UI
- Weekly schedule (Mondays at 00:00 UTC)

**Workflow Steps:**
1. Checkout repository
2. Setup Python 3.10
3. Install dependencies
4. Generate reference/production datasets
5. Run drift monitoring (`src/monitor.py`)
6. Upload artifacts (mlruns, data)
7. Generate monitoring report
8. Notify completion

**Artifacts Retention:**
- ML artifacts: 30 days
- Datasets: 7 days

## Installation & Setup

### Prerequisites
- Python 3.10+
- pip or conda
- Node.js 20+ and npm, for the React frontend

### React Frontend

The project includes an interactive React dashboard in `frontend/` for API health checks, scenario-based housing inputs, live price predictions, model-readiness indicators, and recent prediction history.

```bash
# Terminal 1: start the FastAPI prediction API
uvicorn api.main:app --host 0.0.0.0 --port 8000

# Terminal 2: start the React UI
cd frontend
npm install
npm run dev
```

Open `http://127.0.0.1:5173` and keep `VITE_API_BASE_URL=http://localhost:8000` if your API is running on the default port.
- Docker (optional)
- Git (optional)

### Quick Start

1. **Clone repository:**
   ```bash
   git clone <repository-url>
   cd MLOPS-PROJECT
   ```

2. **Run automated setup:**
   ```bash
   python setup.py
   ```

   This will:
   - Check Python version
   - Install all dependencies
   - Generate datasets
   - Train initial model
   - Run drift monitoring
   - Test API with sample prediction

3. **Manual setup (if needed):**
   ```bash
   # Install dependencies
   pip install -r requirements.txt
   
   # Generate datasets
   python -c "from src.preprocess import initialize_datasets; initialize_datasets()"
   
   # Train model
   python src/train.py
   
   # Run monitoring
   python src/monitor.py
   ```

## Usage Examples

### Training a Model

```python
from src.train import ModelTrainer

trainer = ModelTrainer(data_path="data/reference.csv")
result = trainer.full_pipeline(n_estimators=100, max_depth=15)

print(f"Run ID: {result['run_id']}")
print(f"RMSE: {result['metrics']['rmse']:.2f}")
print(f"R²: {result['metrics']['r2']:.4f}")
```

### Running Drift Detection

```python
from src.monitor import DriftMonitor

monitor = DriftMonitor(
    reference_path="data/reference.csv",
    production_path="data/production.csv",
    drift_threshold=0.5
)

results = monitor.run_monitoring_pipeline()

if results['retraining']['retrain_triggered']:
    print("Model retrained successfully!")
```

### Making Predictions via API

```bash
# Start API server
uvicorn api.main:app --reload

# Make prediction request
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "sqft": 2500,
    "bedrooms": 3,
    "bathrooms": 2.5,
    "age_of_house": 10,
    "parking": 1,
    "floor": 5,
    "nearby_school": 1,
    "nearby_metro": 1,
    "location": "Bandra",
    "city": "Mumbai",
    "area": "West Mumbai",
    "property_type": "Apartment",
    "furnishing": "Semi-furnished",
    "condition": "Good"
  }'
```

### Python API Client

```python
import requests
import json

url = "http://localhost:8000/predict"
data = {
    "sqft": 2500,
    "bedrooms": 3,
    "bathrooms": 2.5,
    "age_of_house": 10,
    "parking": 1,
    "floor": 5,
    "nearby_school": 1,
    "nearby_metro": 1,
    "location": "Bandra",
    "city": "Mumbai",
    "area": "West Mumbai",
    "property_type": "Apartment",
    "furnishing": "Semi-furnished",
    "condition": "Good"
}

response = requests.post(url, json=data)
result = response.json()

print(f"Predicted Price: ${result['predicted_price']:,.2f}")
```

## Monitoring MLflow

MLflow UI displays all training runs, metrics, and parameters:

```bash
mlflow ui
# Open http://localhost:5000
```

Features:
- Compare different training runs
- View hyperparameter configurations
- Track metrics across experiments
- Download model artifacts

## Production Deployment

### Docker Deployment

```bash
# Build image
docker build -t housing-price-api:latest .

# Run with volume mounts for persistence
docker run -v $(pwd)/mlruns:/app/mlruns \
           -v $(pwd)/data:/app/data \
           -p 8000:8000 \
           housing-price-api:latest

# Health check
curl http://localhost:8000/health
```

### Kubernetes Deployment

```yaml
apiVersion: apps/v1
kind: Deployment
metadata:
  name: housing-price-api
spec:
  replicas: 3
  selector:
    matchLabels:
      app: housing-price-api
  template:
    metadata:
      labels:
        app: housing-price-api
    spec:
      containers:
      - name: api
        image: housing-price-api:latest
        ports:
        - containerPort: 8000
        livenessProbe:
          httpGet:
            path: /health
            port: 8000
          initialDelaySeconds: 5
          periodSeconds: 10
```

## Performance Metrics

### Model Performance (Reference Dataset)

- **RMSE**: ~128,000
- **MAE**: ~101,000
- **R² Score**: ~0.68

(Exact values depend on random seed and hyperparameters)

### API Performance

- **Startup time**: ~2-3 seconds
- **Inference time**: <100ms per prediction
- **Memory footprint**: ~500MB (model + preprocessor)

## Drift Detection Example

### Scenario

Reference dataset features follow baseline synthetic distributions:
- sqft: average around 2,000
- price: baseline synthetic target generated from property, location, and amenity factors

Production dataset intentionally shifts distributions:
- sqft is scaled upward
- price is scaled upward
- parking, metro proximity, furnishing, and property mix also shift

### Detection Result

```
Wasserstein Test Results:
sqft:  DRIFT DETECTED (p-value < 0.001, distance=0.72)
price: DRIFT DETECTED (p-value < 0.001, distance=0.68)

Actions:
1. Combined reference + production data
2. Retrained model on 1200 samples
3. Logged new model (v1.1)
4. Updated production artifacts
```

## Troubleshooting

### Issue: Model artifacts not found

**Solution:**
```bash
python src/train.py  # Train initial model first
```

### Issue: API returns 503 Service Unavailable

**Solution:**
```bash
# Check artifacts exist
ls -la mlruns/artifacts/

# Retrain if missing
python src/train.py
```

### Issue: Drift detection fails with Evidently error

**Solution:**
```bash
# Reinstall evidently
pip install --force-reinstall evidently==0.4.22

# Regenerate datasets
python -c "from src.preprocess import initialize_datasets; initialize_datasets()"
```

### Issue: Docker build fails

**Solution:**
```bash
# Build without cache
docker build --no-cache -t housing-price-api:latest .

# Check Docker is running
docker ps
```

## Contributing

1. Fork repository
2. Create feature branch: `git checkout -b feature/xyz`
3. Commit changes: `git commit -am 'Add feature'`
4. Push branch: `git push origin feature/xyz`
5. Submit pull request

## Best Practices Implemented

✓ **Modular Code**: Separated concerns (preprocessing, training, monitoring, API)
✓ **Type Hints**: Full type annotations for maintainability
✓ **Error Handling**: Comprehensive exception handling with meaningful messages
✓ **Documentation**: Docstrings and comments throughout codebase
✓ **Testing**: Input validation with Pydantic schemas
✓ **Logging**: Detailed progress logging at each pipeline stage
✓ **Versioning**: Model versioning with MLflow and Docker tags
✓ **Reproducibility**: Fixed random seeds and configuration management
✓ **Security**: Input validation, error message sanitization
✓ **Performance**: Efficient preprocessing pipeline, async API endpoints
✓ **Scalability**: Containerized for cloud deployment (Kubernetes, ECS)
✓ **Monitoring**: Data drift detection with automated retraining

## Real Data Extension

The current CSV files are synthetic and designed for repeatable MLOps demonstrations. To turn this into a real valuation product, replace or supplement `data/production.csv` with real incoming data from:

- broker/company listing databases
- actual sale/transaction records
- permitted real estate APIs
- approved public datasets or government registries
- periodic CSV/Excel imports from a business data source

Real retraining requires the target `price` column. Without real prices, the system can monitor input drift, but it cannot measure prediction error or retrain a reliable pricing model.

## License

MIT License - See LICENSE file for details

## Support

For issues, questions, or suggestions:
1. Check existing issues on GitHub
2. Create detailed bug report with steps to reproduce
3. Include Python version, OS, and error messages

## Project Status

- ✅ Core pipeline implementation
- ✅ Data drift detection
- ✅ FastAPI application
- ✅ Docker containerization
- ✅ GitHub Actions workflow
- 🔄 Kubernetes manifests (optional)
- 🔄 Advanced monitoring dashboards (optional)
- 🔄 Model explainability features (SHAP, LIME)

---

**Last Updated**: June 2026
**Python Version**: 3.10+
**Status**: MLOps-ready demo using synthetic data
