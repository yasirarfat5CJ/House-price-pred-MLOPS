"""Unit tests for MLOps pipeline components."""

import os
import sys
import tempfile
import pytest
import pandas as pd
import numpy as np

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '.'))


class TestPreprocessing:
    """Tests for data preprocessing module."""

    def test_generate_reference_dataset(self):
        """Test reference dataset generation."""
        from src.preprocess import FEATURE_COLUMNS, generate_reference_dataset

        df = generate_reference_dataset(n_samples=100)

        assert len(df) == 100
        assert list(df.columns) == FEATURE_COLUMNS + ['price']
        assert df['sqft'].min() > 0
        assert df['bedrooms'].min() >= 1
        assert df['bathrooms'].min() >= 1
        assert df['location'].notna().all()
        assert df['city'].notna().all()
        assert df['price'].min() > 0

    def test_generate_production_dataset(self):
        """Test production dataset generation with drift."""
        from src.preprocess import generate_reference_dataset, generate_production_dataset

        ref_df = generate_reference_dataset(n_samples=100)
        prod_df = generate_production_dataset(n_samples=100)

        # Production should have higher sqft and price on average
        assert prod_df['sqft'].mean() > ref_df['sqft'].mean() * 1.2
        assert prod_df['price'].mean() > ref_df['price'].mean() * 1.2

    def test_create_preprocessor(self):
        """Test preprocessor creation."""
        from src.preprocess import create_preprocessor, generate_reference_dataset, fit_preprocessor, preprocess_data

        preprocessor = create_preprocessor()
        df = generate_reference_dataset(n_samples=50)

        # Fit preprocessor
        preprocessor = fit_preprocessor(df, preprocessor)

        # Transform data
        X_transformed = preprocess_data(df, preprocessor)

        assert X_transformed.shape[0] == 50
        assert X_transformed.shape[1] > 4
        assert not np.isnan(X_transformed).any()

    def test_preprocessor_persistence(self):
        """Test saving and loading preprocessor."""
        from src.preprocess import (
            create_preprocessor,
            generate_reference_dataset,
            fit_preprocessor,
            save_preprocessor,
            load_preprocessor,
            preprocess_data
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            prep_path = os.path.join(tmpdir, "preprocessor.pkl")

            preprocessor = create_preprocessor()
            df = generate_reference_dataset(n_samples=50)
            preprocessor = fit_preprocessor(df, preprocessor)

            # Save
            save_preprocessor(preprocessor, prep_path)
            assert os.path.exists(prep_path)

            # Load
            loaded_preprocessor = load_preprocessor(prep_path)

            # Verify works
            X_original = preprocess_data(df, preprocessor)
            X_loaded = preprocess_data(df, loaded_preprocessor)

            assert np.allclose(X_original, X_loaded)


class TestTraining:
    """Tests for model training module."""

    def test_model_trainer_initialization(self):
        """Test ModelTrainer initialization."""
        from src.train import ModelTrainer

        with tempfile.TemporaryDirectory() as tmpdir:
            trainer = ModelTrainer(
                data_path=os.path.join(tmpdir, "data.csv"),
                mlflow_tracking_uri=os.path.join(tmpdir, "mlruns")
            )

            assert trainer.model is None
            assert trainer.preprocessor is None

    def test_model_training_pipeline(self):
        """Test complete training pipeline (may be slow)."""
        from src.train import ModelTrainer
        from src.preprocess import generate_reference_dataset

        with tempfile.TemporaryDirectory() as tmpdir:
            # Generate test data
            data_path = os.path.join(tmpdir, "train_data.csv")
            df = generate_reference_dataset(n_samples=100)
            df.to_csv(data_path, index=False)

            # Train model
            trainer = ModelTrainer(
                data_path=data_path,
                mlflow_tracking_uri=os.path.join(tmpdir, "mlruns")
            )

            result = trainer.full_pipeline(n_estimators=10, max_depth=5)

            assert result['run_id'] is not None
            assert 'metrics' in result
            assert 'rmse' in result['metrics']
            assert 'mae' in result['metrics']
            assert 'r2' in result['metrics']
            assert result['metrics']['r2'] > 0


class TestSchemas:
    """Tests for Pydantic schemas."""

    def _valid_features(self):
        return {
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
            "condition": "Good",
        }

    def test_housing_features_validation(self):
        """Test HousingFeatures schema validation."""
        from api.schemas import HousingFeatures

        # Valid input
        features = HousingFeatures(**self._valid_features())
        assert features.sqft == 2500

        # Invalid sqft (too small)
        with pytest.raises(ValueError):
            HousingFeatures(**{**self._valid_features(), "sqft": 100})

        # Invalid bedrooms (out of range)
        with pytest.raises(ValueError):
            HousingFeatures(**{**self._valid_features(), "bedrooms": 15})

        # Invalid bathrooms (not multiple of 0.5)
        with pytest.raises(ValueError):
            HousingFeatures(**{**self._valid_features(), "bathrooms": 2.3})

        # Invalid categorical value
        with pytest.raises(ValueError):
            HousingFeatures(**{**self._valid_features(), "city": "Unknown City"})

    def test_prediction_response_schema(self):
        """Test PredictionResponse schema."""
        from api.schemas import PredictionResponse, HousingFeatures

        features = HousingFeatures(**self._valid_features())

        response = PredictionResponse(
            predicted_price=450000.50,
            features=features,
            model_version="v1.0"
        )

        assert response.predicted_price == 450000.50
        assert response.model_version == "v1.0"

    def test_health_response_schema(self):
        """Test HealthResponse schema."""
        from api.schemas import HealthResponse

        response = HealthResponse(
            status="healthy",
            model_loaded=True,
            preprocessor_loaded=True
        )

        assert response.status == "healthy"
        assert response.model_loaded is True


class TestDataGeneration:
    """Tests for dataset initialization."""

    def test_initialize_datasets(self):
        """Test dataset initialization."""
        from src.preprocess import initialize_datasets

        with tempfile.TemporaryDirectory() as tmpdir:
            initialize_datasets(data_dir=tmpdir)

            reference_path = os.path.join(tmpdir, "reference.csv")
            production_path = os.path.join(tmpdir, "production.csv")

            assert os.path.exists(reference_path)
            assert os.path.exists(production_path)

            ref_df = pd.read_csv(reference_path)
            prod_df = pd.read_csv(production_path)

            assert len(ref_df) == 1000
            assert len(prod_df) == 200


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
