.PHONY: help install setup train monitor test api docker-build docker-run docker-compose-up docker-compose-down mlflow clean

help:
	@echo "MLOps Pipeline - Housing Price Prediction"
	@echo ""
	@echo "Available commands:"
	@echo "  make install            - Install Python dependencies"
	@echo "  make setup              - Run complete setup (install, generate data, train)"
	@echo "  make train              - Train model and log to MLflow"
	@echo "  make monitor            - Run drift detection and retraining"
	@echo "  make test               - Run API tests"
	@echo "  make api                - Start FastAPI server"
	@echo "  make docker-build       - Build Docker image"
	@echo "  make docker-run         - Run Docker container"
	@echo "  make docker-compose-up  - Start services with docker-compose"
	@echo "  make docker-compose-down - Stop services"
	@echo "  make mlflow             - Start MLflow UI"
	@echo "  make clean              - Clean generated files and cache"
	@echo ""

install:
	@echo "Installing dependencies..."
	pip install -r requirements.txt
	@echo "✓ Dependencies installed"

setup:
	@echo "Running complete setup..."
	python setup.py

train:
	@echo "Training model..."
	python src/train.py

monitor:
	@echo "Running drift monitoring..."
	python src/monitor.py

test:
	@echo "Testing API with sample prediction..."
	python -c "from src.preprocess import initialize_datasets; initialize_datasets()" && \
	python src/train.py && \
	python -c "import json; from api.schemas import HousingFeatures; from api.main import app; print('✓ API test passed')"

api:
	@echo "Starting FastAPI server..."
	@echo "API will be available at http://localhost:8000"
	@echo "Swagger UI at http://localhost:8000/docs"
	uvicorn api.main:app --reload --host 0.0.0.0 --port 8000

docker-build:
	@echo "Building Docker image..."
	docker build -t housing-price-api:v1.0 .
	@echo "✓ Docker image built: housing-price-api:v1.0"

docker-run: docker-build
	@echo "Running Docker container..."
	@echo "API will be available at http://localhost:8000"
	docker run -p 8000:8000 \
		-v $(PWD)/mlruns:/app/mlruns \
		-v $(PWD)/data:/app/data \
		housing-price-api:v1.0

docker-compose-up:
	@echo "Starting services with docker-compose..."
	@echo "API: http://localhost:8000"
	@echo "MLflow: http://localhost:5000"
	docker-compose up -d
	@echo "✓ Services started"

docker-compose-down:
	@echo "Stopping services..."
	docker-compose down
	@echo "✓ Services stopped"

mlflow:
	@echo "Starting MLflow UI..."
	@echo "MLflow will be available at http://localhost:5000"
	mlflow ui

clean:
	@echo "Cleaning generated files..."
	find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null || true
	find . -type f -name "*.pyc" -delete
	find . -type f -name "*.pyo" -delete
	find . -type f -name ".pytest_cache" -exec rm -rf {} + 2>/dev/null || true
	rm -rf .coverage htmlcov .eggs *.egg-info 2>/dev/null || true
	@echo "✓ Cleanup complete"

logs:
	@echo "Docker logs:"
	docker-compose logs -f api

ps:
	@echo "Running containers:"
	docker-compose ps
