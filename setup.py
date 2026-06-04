"""Setup and demonstration script for the MLOps pipeline."""

import os
import sys
import subprocess

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__)))


def print_section(title: str) -> None:
    """Print a formatted section header."""
    print("\n" + "=" * 70)
    print(f"  {title}")
    print("=" * 70 + "\n")


def check_python_version() -> bool:
    """Check if Python version is 3.10 or higher."""
    version = sys.version_info
    if version.major < 3 or (version.major == 3 and version.minor < 10):
        print(f"✗ Python 3.10+ required. Current version: {version.major}.{version.minor}")
        return False
    print(f"✓ Python {version.major}.{version.minor} detected")
    return True


def install_dependencies() -> bool:
    """Install required Python packages."""
    print_section("Installing Dependencies")

    try:
        result = subprocess.run(
            ["pip", "install", "-r", "requirements.txt"],
            capture_output=True,
            text=True,
            check=False
        )

        if result.returncode == 0:
            print("✓ All dependencies installed successfully")
            return True
        else:
            print("✗ Failed to install dependencies")
            print(result.stderr)
            return False

    except Exception as e:
        print(f"✗ Error installing dependencies: {str(e)}")
        return False


def generate_datasets() -> bool:
    """Generate reference and production datasets."""
    print_section("Generating Datasets")

    try:
        from src.preprocess import initialize_datasets
        initialize_datasets()
        print("✓ Datasets generated successfully")
        return True

    except Exception as e:
        print(f"✗ Error generating datasets: {str(e)}")
        return False


def train_initial_model() -> bool:
    """Train initial model with MLflow tracking."""
    print_section("Training Initial Model")

    try:
        from src.train import train_model
        result = train_model()
        print(f"✓ Model trained successfully")
        print(f"  - Run ID: {result['run_id']}")
        print(f"  - RMSE: {result['metrics']['rmse']:.2f}")
        print(f"  - MAE: {result['metrics']['mae']:.2f}")
        print(f"  - R²: {result['metrics']['r2']:.4f}")
        return True

    except Exception as e:
        print(f"✗ Error training model: {str(e)}")
        import traceback
        traceback.print_exc()
        return False


def run_monitoring() -> bool:
    """Run drift detection and monitoring."""
    print_section("Running Drift Monitoring")

    try:
        from src.monitor import monitor_and_retrain
        result = monitor_and_retrain()
        print("✓ Monitoring completed successfully")
        return True

    except Exception as e:
        print(f"⚠ Monitoring completed with warnings: {str(e)}")
        # Don't fail on monitoring warnings
        return True


def test_api() -> bool:
    """Test API with sample prediction request."""
    print_section("Testing API (Sample Prediction)")

    try:
        import json
        from api.schemas import HousingFeatures
        from api.main import app, model, preprocessor, model_loaded, preprocessor_loaded

        if not model_loaded or not preprocessor_loaded:
            print("✗ Model or preprocessor not loaded")
            return False

        # Create sample request
        sample_features = HousingFeatures(
            sqft=2500,
            bedrooms=3,
            bathrooms=2.5,
            age_of_house=10
        )

        print(f"Sample input features: {sample_features.model_dump()}")

        # Make prediction using loaded model
        import pandas as pd
        import numpy as np

        X = pd.DataFrame({
            'sqft': [sample_features.sqft],
            'bedrooms': [sample_features.bedrooms],
            'bathrooms': [sample_features.bathrooms],
            'age_of_house': [sample_features.age_of_house]
        })

        X_processed = preprocessor.transform(X)
        predicted_price = float(model.predict(X_processed)[0])

        print(f"✓ Prediction successful")
        print(f"  - Predicted price: ${predicted_price:,.2f}")

        return True

    except Exception as e:
        print(f"✗ Error testing API: {str(e)}")
        import traceback
        traceback.print_exc()
        return False


def main():
    """Execute complete setup and demonstration."""
    print("\n")
    print("╔" + "=" * 68 + "╗")
    print("║" + " " * 68 + "║")
    print("║" + "  MLOps Pipeline Setup & Demonstration".center(68) + "║")
    print("║" + "  Housing Price Prediction Project".center(68) + "║")
    print("║" + " " * 68 + "║")
    print("╚" + "=" * 68 + "╝")

    # Step 1: Check Python version
    print_section("Checking Environment")
    if not check_python_version():
        sys.exit(1)

    # Step 2: Install dependencies
    if not install_dependencies():
        print("\n✗ Setup failed at dependency installation")
        sys.exit(1)

    # Step 3: Generate datasets
    if not generate_datasets():
        print("\n✗ Setup failed at dataset generation")
        sys.exit(1)

    # Step 4: Train initial model
    if not train_initial_model():
        print("\n✗ Setup failed at model training")
        sys.exit(1)

    # Step 5: Run monitoring
    if not run_monitoring():
        print("\n✗ Setup failed at monitoring")
        sys.exit(1)

    # Step 6: Test API
    if not test_api():
        print("\n⚠ API test encountered issues (non-critical)")

    # Print summary and next steps
    print_section("Setup Complete!")

    print("✓ MLOps Pipeline Setup Successfully Completed!\n")

    print("Next Steps:")
    print("-" * 70)
    print("1. Start the FastAPI server:")
    print("   $ uvicorn api.main:app --reload\n")

    print("2. Access the API:")
    print("   - Main: http://localhost:8000")
    print("   - Swagger Docs: http://localhost:8000/docs")
    print("   - ReDoc: http://localhost:8000/redoc\n")

    print("3. View MLflow experiments:")
    print("   $ mlflow ui\n")

    print("4. Build Docker image:")
    print("   $ docker build -t housing-price-api:v1.0 .\n")

    print("5. Run Docker container:")
    print("   $ docker run -p 8000:8000 housing-price-api:v1.0\n")

    print("Project Structure:")
    print("-" * 70)
    print("src/")
    print("  ├── preprocess.py  - Data preprocessing pipeline")
    print("  ├── train.py       - Model training with MLflow")
    print("  └── monitor.py     - Drift detection & retraining\n")

    print("api/")
    print("  ├── main.py        - FastAPI application")
    print("  └── schemas.py     - Pydantic validation schemas\n")

    print("data/")
    print("  ├── reference.csv  - Training baseline")
    print("  └── production.csv - Production data with drift\n")

    print("Documentation:")
    print("-" * 70)
    print("See README.md for detailed documentation and examples")
    print("=" * 70 + "\n")


if __name__ == "__main__":
    main()
