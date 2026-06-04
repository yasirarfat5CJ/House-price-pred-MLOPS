"""Quick Start Guide for MLOps Pipeline."""

# QUICK START GUIDE - Housing Price Prediction MLOps Pipeline
#
# This guide will get you up and running in under 5 minutes.


# 1. INSTALLATION
# ===============

# Option A: Automated Setup (Recommended)
python setup.py

# Option B: Manual Setup
pip install -r requirements.txt
python -c "from src.preprocess import initialize_datasets; initialize_datasets()"
python src/train.py
python src/monitor.py


# 2. START THE API
# ================

# Option A: Direct execution
uvicorn api.main:app --reload

# Option B: Using make
make api

# Option C: Docker
docker build -t housing-price-api:v1.0 .
docker run -p 8000:8000 housing-price-api:v1.0

# Option D: Docker Compose (API + MLflow)
docker-compose up


# 3. TEST THE API
# ===============

# Check health status
curl http://localhost:8000/health

# Make a prediction
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "sqft": 2500,
    "bedrooms": 3,
    "bathrooms": 2.5,
    "age_of_house": 10
  }'

# View API documentation
# - Swagger UI: http://localhost:8000/docs
# - ReDoc: http://localhost:8000/redoc


# 4. MONITOR DATA DRIFT
# =====================

# Run drift detection and automatic retraining
python src/monitor.py

# Or using make
make monitor


# 5. VIEW EXPERIMENTS
# ===================

# Launch MLflow UI
mlflow ui
# Then open http://localhost:5000 in your browser

# Or using make
make mlflow


# 6. MAKE PREDICTIONS (Python)
# =============================

import requests

url = "http://localhost:8000/predict"
data = {
    "sqft": 2500,
    "bedrooms": 3,
    "bathrooms": 2.5,
    "age_of_house": 10
}

response = requests.post(url, json=data)
result = response.json()

print(f"Predicted Price: ${result['predicted_price']:,.2f}")


# 7. USEFUL COMMANDS
# ==================

make help              # Show all available commands
make install          # Install dependencies
make setup            # Complete setup
make train            # Train model
make monitor          # Run drift detection
make docker-build     # Build Docker image
make docker-compose-up  # Start services
make clean            # Clean generated files


# 8. PROJECT STRUCTURE
# ====================

MLOPS-PROJECT/
├── src/                      # ML pipeline source code
│   ├── preprocess.py        # Data preprocessing
│   ├── train.py             # Model training with MLflow
│   └── monitor.py           # Drift detection & retraining
├── api/                      # FastAPI application
│   ├── main.py              # API endpoints
│   └── schemas.py           # Pydantic schemas
├── data/                     # Datasets
│   ├── reference.csv        # Training data (1000 samples)
│   └── production.csv       # Production data (200 samples)
├── mlruns/                   # MLflow artifacts
│   └── artifacts/
│       ├── model.pkl        # Trained model
│       └── preprocessor.pkl # Preprocessor
├── .github/workflows/        # CI/CD
│   └── ml_pipeline.yml      # GitHub Actions workflow
├── Dockerfile                # Docker build
├── docker-compose.yml        # Docker Compose
├── requirements.txt          # Python dependencies
├── setup.py                  # Setup script
├── README.md                 # Full documentation
└── tests.py                  # Unit tests


# 9. API EXAMPLES
# ===============

# Python with requests
import requests
response = requests.post("http://localhost:8000/predict", 
    json={"sqft": 3000, "bedrooms": 4, "bathrooms": 3, "age_of_house": 5})
print(response.json())

# cURL
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"sqft":3000,"bedrooms":4,"bathrooms":3,"age_of_house":5}'

# JavaScript/Node.js
fetch('http://localhost:8000/predict', {
  method: 'POST',
  headers: {'Content-Type': 'application/json'},
  body: JSON.stringify({sqft: 3000, bedrooms: 4, bathrooms: 3, age_of_house: 5})
}).then(r => r.json()).then(data => console.log(data))


# 10. TROUBLESHOOTING
# ===================

# If setup fails:
# 1. Check Python version: python --version (need 3.10+)
# 2. Try reinstalling: pip install --force-reinstall -r requirements.txt
# 3. Check error logs: cat setup.py output

# If API won't start:
# 1. Ensure port 8000 is free: lsof -i :8000
# 2. Retrain model: python src/train.py
# 3. Check artifacts exist: ls -la mlruns/artifacts/

# If Docker fails:
# 1. Rebuild without cache: docker build --no-cache -t housing-price-api:v1.0 .
# 2. Ensure Docker is running: docker ps

# If monitoring fails:
# 1. Regenerate datasets: python -c "from src.preprocess import initialize_datasets; initialize_datasets()"
# 2. Reinstall evidently: pip install --force-reinstall evidently==0.4.22


# 11. NEXT STEPS
# ==============

# - Explore API documentation at http://localhost:8000/docs
# - View training metrics in MLflow UI
# - Check data drift detection results
# - Deploy with Docker or Kubernetes
# - Integrate with CI/CD pipeline
# - Monitor model performance in production
# - Set up alerts for data drift


# SUPPORT
# =======

# Documentation: See README.md
# Issues: Check troubleshooting section
# Tests: Run `pytest tests.py -v`


print("Quick Start Guide - See this file for detailed instructions")
