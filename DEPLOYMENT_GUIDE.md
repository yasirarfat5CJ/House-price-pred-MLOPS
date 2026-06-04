# MLOps Pipeline - Deployment & Installation Guide

## ⚡ Quick Start (5 Minutes)

### Option 1: Automated Setup (Recommended)
```bash
cd /home/yasirarfat18/MLOPS-PROJECT
python setup.py
```

This will:
✓ Check Python version (3.10+)
✓ Install all dependencies
✓ Generate datasets
✓ Train initial model
✓ Run drift monitoring
✓ Test API

### Option 2: Manual Setup
```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Generate datasets
python -c "from src.preprocess import initialize_datasets; initialize_datasets()"

# 3. Train model
python src/train.py

# 4. Verify drift monitoring
python src/monitor.py

# 5. Start API
uvicorn api.main:app --reload
```

## 📦 Installation Methods

### Local Installation

```bash
# Install dependencies
pip install -r requirements.txt

# Verify installation
python verify_project.sh

# Check all imports
python -c "import pandas, numpy, sklearn, mlflow, fastapi, pydantic"
```

### Using Virtual Environment

```bash
# Create virtual environment
python -m venv venv

# Activate
source venv/bin/activate  # Linux/Mac
# or
venv\Scripts\activate  # Windows

# Install dependencies
pip install -r requirements.txt
```

### Using Docker

```bash
# Build image
docker build -t housing-price-api:v1.0 .

# Run container
docker run -p 8000:8000 \
  -v $(pwd)/mlruns:/app/mlruns \
  -v $(pwd)/data:/app/data \
  housing-price-api:v1.0
```

### Using Docker Compose

```bash
# Start all services
docker-compose up -d

# Check services
docker-compose ps

# View logs
docker-compose logs -f api

# Stop services
docker-compose down
```

## 🚀 Running the Pipeline

### 1. Generate Datasets
```bash
python -c "from src.preprocess import initialize_datasets; initialize_datasets()"
```

### 2. Train Model
```bash
python src/train.py
```

### 3. Start API
```bash
uvicorn api.main:app --reload
```

### 4. Make Predictions
```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"sqft":2500,"bedrooms":3,"bathrooms":2.5,"age_of_house":10}'
```

### 5. Monitor Drift
```bash
python src/monitor.py
```

### 6. View Experiments
```bash
mlflow ui
```

## 🐳 Docker Deployment

```bash
docker build -t housing-price-api:v1.0 .
docker run -p 8000:8000 housing-price-api:v1.0
```

---

For more details, see README.md and ARCHITECTURE.md.
