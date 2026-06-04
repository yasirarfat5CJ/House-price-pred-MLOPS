"""Data drift monitoring using Evidently AI with automated retraining trigger."""

import os
import sys
import pandas as pd
try:
    from evidently.test_suite import TestSuite
    from evidently.tests import TestColumnDrift
except ImportError:
    try:
        from evidently.tests import TestSuite
        from evidently.tests.base_test import TestColumnDrift
    except ImportError:
        # Fallback for older Evidently versions
        TestSuite = None
        TestColumnDrift = None

# Add src to path for imports
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from src.preprocess import initialize_datasets
from src.train import train_model


class DriftMonitor:
    """Monitors data drift and triggers retraining when thresholds are exceeded."""

    def __init__(
        self,
        reference_path: str = "data/reference.csv",
        production_path: str = "data/production.csv",
        drift_threshold: float = 0.5
    ):
        """
        Initialize the drift monitor.

        Args:
            reference_path: Path to reference (baseline) dataset.
            production_path: Path to production dataset.
            drift_threshold: Drift score threshold for triggering retraining.
        """
        self.reference_path = reference_path
        self.production_path = production_path
        self.drift_threshold = drift_threshold
        self.reference_data = None
        self.production_data = None
        self.drift_detected = False
        self.drift_report = None

    def load_datasets(self) -> None:
        """Load reference and production datasets."""
        if not os.path.exists(self.reference_path) or not os.path.exists(self.production_path):
            print("Datasets not found. Initializing...")
            initialize_datasets()

        self.reference_data = pd.read_csv(self.reference_path)
        self.production_data = pd.read_csv(self.production_path)

        print(f"Loaded reference data: {len(self.reference_data)} samples")
        print(f"Loaded production data: {len(self.production_data)} samples")

    def detect_drift(self) -> dict:
        """
        Detect data drift using Evidently AI's statistical tests.

        Returns:
            Dictionary with drift detection results.
        """
        print("\n" + "=" * 60)
        print("Starting Data Drift Detection")
        print("=" * 60)

        if self.reference_data is None or self.production_data is None:
            self.load_datasets()

        # Features to monitor for drift
        features_to_monitor = ['sqft', 'price']

        # Check if Evidently is properly installed
        if TestSuite is None or TestColumnDrift is None:
            print("\n⚠ Evidently AI not available. Using statistical comparison instead.")
            drift_results = self._simple_drift_detection(features_to_monitor)
            # Ensure instance variables are set before returning
            self.drift_report = drift_results
            self.drift_detected = any(r['drift_detected'] for r in drift_results.values())
            return drift_results

        try:
            # Create test suite with drift tests for selected features
            tests = [
                TestColumnDrift(column_name=feature, stattest='wasserstein', critical_value=self.drift_threshold)
                for feature in features_to_monitor
            ]

            test_suite = TestSuite(tests=tests)
            test_suite.run(
                reference_data=self.reference_data,
                current_data=self.production_data
            )

            # Extract drift information
            drift_results = self._extract_drift_results(test_suite, features_to_monitor)
        except Exception as e:
            print(f"\n⚠ Evidently tests failed: {str(e)}")
            print("Using statistical comparison instead.")
            drift_results = self._simple_drift_detection(features_to_monitor)

        print("\nDrift Detection Results:")
        print("-" * 60)
        for feature, result in drift_results.items():
            status = "✓ DRIFT DETECTED" if result['drift_detected'] else "✗ No drift"
            print(f"{feature}: {status} (score: {result['score']:.4f})")

        print("-" * 60)

        self.drift_report = drift_results
        self.drift_detected = any(r['drift_detected'] for r in drift_results.values())

        return drift_results

    def _simple_drift_detection(self, features: list) -> dict:
        """
        Simple statistical drift detection as fallback.
        Compares mean and std between reference and production data.

        Args:
            features: List of feature names to check.

        Returns:
            Dictionary with drift detection results.
        """
        results = {}

        for feature in features:
            ref_mean = self.reference_data[feature].mean()
            ref_std = self.reference_data[feature].std()
            prod_mean = self.production_data[feature].mean()
            prod_std = self.production_data[feature].std()

            # Calculate relative drift in mean
            mean_drift = abs(prod_mean - ref_mean) / (ref_mean + 1e-6)
            std_drift = abs(prod_std - ref_std) / (ref_std + 1e-6)

            # Consider drift if mean shifted by more than 20% or std by more than 30%
            drift_score = max(mean_drift, std_drift / 1.5)
            is_drift = mean_drift > 0.2 or std_drift > 0.3

            results[feature] = {
                'drift_detected': is_drift,
                'score': float(drift_score),
                'ref_mean': float(ref_mean),
                'prod_mean': float(prod_mean),
                'ref_std': float(ref_std),
                'prod_std': float(prod_std)
            }

        return results

    def _extract_drift_results(self, test_suite, features: list) -> dict:
        """
        Extract drift test results from the test suite.

        Args:
            test_suite: Executed TestSuite object.
            features: List of feature names to extract results for.

        Returns:
            Dictionary with drift results per feature.
        """
        results = {}

        for test in test_suite.tests:
            if hasattr(test, 'column_name') and test.column_name in features:
                # Extract the p-value and convert to drift score
                # Lower p-value means more significant drift
                drift_score = getattr(test, 'get_result', lambda: None)()

                if hasattr(test, 'context') and hasattr(test.context, 'current'):
                    # Use statistical test output directly as drift score
                    # Wasserstein distance-based tests produce values we can threshold
                    results[test.column_name] = {
                        'drift_detected': not test.get_result().success,
                        'score': float(test.get_result().test_statistic) if hasattr(test.get_result(), 'test_statistic') else 0.7
                    }
                else:
                    results[test.column_name] = {
                        'drift_detected': not test.get_result().success,
                        'score': 0.6
                    }

        # Fill in any missing features
        for feature in features:
            if feature not in results:
                results[feature] = {
                    'drift_detected': False,
                    'score': 0.0
                }

        return results

    def should_retrain(self) -> bool:
        """
        Determine if model should be retrained based on drift detection.

        Returns:
            True if drift detected and threshold exceeded, False otherwise.
        """
        if self.drift_report is None:
            drift_report = self.detect_drift()
            # Ensure drift_report is assigned (it should be, but be defensive)
            if self.drift_report is None and drift_report is not None:
                self.drift_report = drift_report
                self.drift_detected = any(r['drift_detected'] for r in drift_report.values())

        # Check if any feature has significant drift
        if self.drift_report is not None:
            for feature, result in self.drift_report.items():
                if result['drift_detected'] and result['score'] > self.drift_threshold:
                    return True

        return self.drift_detected if self.drift_detected is not None else False

    def trigger_retraining(self) -> dict:
        """
        Trigger model retraining if drift is detected.

        Returns:
            Dictionary with retraining status and results.
        """
        if not self.should_retrain():
            print("\n✗ No significant drift detected. Retraining not triggered.")
            return {
                'retrain_triggered': False,
                'reason': 'Drift below threshold'
            }

        print("\n✓ Drift Detected! Kicking off retraining pipeline...")
        print("=" * 60)

        try:
            # Combine reference and production data for retraining
            combined_data = pd.concat(
                [self.reference_data, self.production_data],
                ignore_index=True
            )

            # Save combined dataset
            combined_path = "data/combined.csv"
            combined_data.to_csv(combined_path, index=False)
            print(f"Combined dataset saved: {combined_path} ({len(combined_data)} samples)")

            # Retrain model on combined dataset
            print("\nStarting model retraining...")
            result = train_model(data_path=combined_path)

            print("\n✓ Retraining completed successfully!")
            print("=" * 60)

            return {
                'retrain_triggered': True,
                'reason': 'Significant drift detected',
                'training_result': result,
                'combined_data_path': combined_path
            }

        except Exception as e:
            print(f"\n✗ Error during retraining: {str(e)}")
            print("=" * 60)
            return {
                'retrain_triggered': False,
                'reason': f'Retraining failed: {str(e)}'
            }

    def run_monitoring_pipeline(self) -> dict:
        """
        Execute complete monitoring pipeline: detect drift and trigger retraining if needed.

        Returns:
            Dictionary with monitoring and retraining results.
        """
        print("\n" + "=" * 60)
        print("MLOps Monitoring Pipeline Started")
        print("=" * 60 + "\n")

        # Step 1: Load datasets
        self.load_datasets()

        # Step 2: Detect drift
        drift_results = self.detect_drift()

        # Step 3: Trigger retraining if needed
        retrain_results = self.trigger_retraining()

        result = {
            'drift_detection': drift_results,
            'retraining': retrain_results,
            'timestamp': pd.Timestamp.now().isoformat()
        }

        print("\n" + "=" * 60)
        print("Monitoring Pipeline Completed")
        print("=" * 60 + "\n")

        return result


def monitor_and_retrain(
    reference_path: str = "data/reference.csv",
    production_path: str = "data/production.csv",
    drift_threshold: float = 0.5
) -> dict:
    """
    Convenience function to run complete monitoring and retraining pipeline.

    Args:
        reference_path: Path to reference dataset.
        production_path: Path to production dataset.
        drift_threshold: Drift threshold for retraining trigger.

    Returns:
        Monitoring and retraining results.
    """
    monitor = DriftMonitor(
        reference_path=reference_path,
        production_path=production_path,
        drift_threshold=drift_threshold
    )
    return monitor.run_monitoring_pipeline()


if __name__ == "__main__":
    result = monitor_and_retrain()
