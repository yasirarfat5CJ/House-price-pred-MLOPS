"""Model training with MLflow experiment tracking and artifact management."""

import os
import sys
import json
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import mlflow
import mlflow.sklearn
import joblib

# Add src to path for imports
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from src.preprocess import (
    FEATURE_COLUMNS,
    create_preprocessor,
    fit_preprocessor,
    preprocess_data,
    save_preprocessor,
    initialize_datasets,
)


class ModelTrainer:
    """Handles model training, evaluation, and artifact management."""

    def __init__(
        self,
        data_path: str = "data/reference.csv",
        mlflow_tracking_uri: str = "sqlite:///mlflow.db",
        experiment_name: str = "housing_price_prediction"
    ):
        """
        Initialize the trainer.

        Args:
            data_path: Path to training data CSV.
            mlflow_tracking_uri: MLflow tracking URI (uses SQLite by default).
            experiment_name: Name of the MLflow experiment.
        """
        self.data_path = data_path
        self.mlflow_tracking_uri = mlflow_tracking_uri
        self.experiment_name = experiment_name
        self.model = None
        self.preprocessor = None
        self.X_train = None
        self.X_test = None
        self.y_train = None
        self.y_test = None

        # Allow file store if needed (for backward compatibility)
        os.environ['MLFLOW_ALLOW_FILE_STORE'] = 'true'

        # Configure MLflow with SQLite backend for stability
        mlflow.set_tracking_uri(mlflow_tracking_uri)
        mlflow.set_experiment(experiment_name)

    def load_data(self) -> None:
        """Load training data from CSV."""
        if not os.path.exists(self.data_path):
            print(f"Data file {self.data_path} not found. Initializing datasets...")
            initialize_datasets()

        df = pd.read_csv(self.data_path)
        print(f"Loaded {len(df)} samples from {self.data_path}")

        # Split features and target
        X = df[FEATURE_COLUMNS]
        y = df['price']

        # Train-test split
        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )
        print(f"Train set: {len(self.X_train)}, Test set: {len(self.X_test)}")

    def preprocess(self) -> None:
        """Fit preprocessor and transform data."""
        self.preprocessor = create_preprocessor()
        self.preprocessor = fit_preprocessor(self.X_train, self.preprocessor)

        self.X_train = preprocess_data(self.X_train, self.preprocessor)
        self.X_test = preprocess_data(self.X_test, self.preprocessor)

        print("Data preprocessing completed")

    def train(
        self,
        n_estimators: int = 100,
        max_depth: int = 15,
        random_state: int = 42
    ) -> None:
        """
        Train a Random Forest model.

        Args:
            n_estimators: Number of trees in the forest.
            max_depth: Maximum depth of trees.
            random_state: Random seed.
        """
        self.model = RandomForestRegressor(
            n_estimators=n_estimators,
            max_depth=max_depth,
            random_state=random_state,
            n_jobs=-1
        )
        self.model.fit(self.X_train, self.y_train)
        print(f"Model trained with {n_estimators} trees and max_depth={max_depth}")

    def evaluate(self) -> dict:
        """
        Evaluate model on test set.

        Returns:
            Dictionary of evaluation metrics.
        """
        y_pred = self.model.predict(self.X_test)

        metrics = {
            'rmse': float(np.sqrt(mean_squared_error(self.y_test, y_pred))),
            'mae': float(mean_absolute_error(self.y_test, y_pred)),
            'r2': float(r2_score(self.y_test, y_pred))
        }

        print(f"Evaluation Metrics: RMSE={metrics['rmse']:.2f}, "
              f"MAE={metrics['mae']:.2f}, R²={metrics['r2']:.4f}")

        return metrics

    def save_artifacts(self, artifacts_dir: str = "mlruns/artifacts") -> str:
        """
        Save model and preprocessor artifacts.

        Args:
            artifacts_dir: Directory to save artifacts.

        Returns:
            Path to the artifacts directory.
        """
        os.makedirs(artifacts_dir, exist_ok=True)

        model_path = os.path.join(artifacts_dir, "model.pkl")
        preprocessor_path = os.path.join(artifacts_dir, "preprocessor.pkl")

        joblib.dump(self.model, model_path)
        joblib.dump(self.preprocessor, preprocessor_path)

        print(f"Artifacts saved to {artifacts_dir}")
        return artifacts_dir

    def log_to_mlflow(
        self,
        metrics: dict,
        hyperparams: dict,
        artifacts_dir: str = "mlruns/artifacts"
    ) -> str:
        """
        Log model, metrics, hyperparameters to MLflow.

        Args:
            metrics: Dictionary of evaluation metrics.
            hyperparams: Dictionary of hyperparameters.
            artifacts_dir: Directory containing artifacts.

        Returns:
            MLflow run ID.
        """
        with mlflow.start_run():
            # Log hyperparameters
            mlflow.log_params(hyperparams)

            # Log metrics
            mlflow.log_metrics(metrics)

            # Log model
            mlflow.sklearn.log_model(self.model, "model")

            # Log preprocessor as artifact
            preprocessor_path = os.path.join(artifacts_dir, "preprocessor.pkl")
            mlflow.log_artifact(preprocessor_path, "artifacts")

            run_id = mlflow.active_run().info.run_id
            print(f"MLflow run ID: {run_id}")
            return run_id

    def full_pipeline(
        self,
        n_estimators: int = 100,
        max_depth: int = 15,
        random_state: int = 42
    ) -> dict:
        """
        Execute complete training pipeline.

        Args:
            n_estimators: Number of trees.
            max_depth: Max depth of trees.
            random_state: Random seed.

        Returns:
            Dictionary with metrics and run information.
        """
        print("=" * 60)
        print("Starting Model Training Pipeline")
        print("=" * 60)

        self.load_data()
        self.preprocess()
        self.train(n_estimators=n_estimators, max_depth=max_depth, random_state=random_state)
        metrics = self.evaluate()

        hyperparams = {
            'n_estimators': n_estimators,
            'max_depth': max_depth,
            'random_state': random_state,
            'test_size': 0.2
        }

        artifacts_dir = self.save_artifacts()
        run_id = self.log_to_mlflow(metrics, hyperparams, artifacts_dir)

        result = {
            'run_id': run_id,
            'metrics': metrics,
            'hyperparams': hyperparams,
            'artifacts_dir': artifacts_dir
        }

        print("=" * 60)
        print("Training Pipeline Completed Successfully")
        print("=" * 60)

        return result


def train_model(
    data_path: str = "data/reference.csv",
    n_estimators: int = 100,
    max_depth: int = 15
) -> dict:
    """
    Convenience function to train a model with default settings.

    Args:
        data_path: Path to training data.
        n_estimators: Number of trees.
        max_depth: Max depth of trees.

    Returns:
        Training result dictionary.
    """
    trainer = ModelTrainer(data_path=data_path)
    return trainer.full_pipeline(n_estimators=n_estimators, max_depth=max_depth)


if __name__ == "__main__":
    result = train_model()
    print("\nFinal Result:")
    print(json.dumps(result, indent=2, default=str))
