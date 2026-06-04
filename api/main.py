"""Production FastAPI application for housing price predictions."""

import os
import sys
import numpy as np
from fastapi import FastAPI, HTTPException, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
import joblib

# Add src to path for imports
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from api.schemas import HousingFeatures, PredictionResponse, HealthResponse, ErrorResponse
from src.preprocess import FEATURE_COLUMNS, load_preprocessor


# Application configuration
MODEL_PATH = "mlruns/artifacts/model.pkl"
PREPROCESSOR_PATH = "mlruns/artifacts/preprocessor.pkl"
MODEL_VERSION = "v1.0"

# Initialize FastAPI app
app = FastAPI(
    title="Housing Price Prediction API",
    description="ML model for predicting housing prices based on features",
    version=MODEL_VERSION
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "http://localhost:4173",
        "http://127.0.0.1:4173",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global model and preprocessor state
model = None
preprocessor = None
model_loaded = False
preprocessor_loaded = False


def load_model_artifacts() -> tuple:
    """
    Load model and preprocessor from disk on startup.

    Returns:
        Tuple of (model, preprocessor).

    Raises:
        FileNotFoundError: If artifacts cannot be found.
    """
    try:
        if not os.path.exists(MODEL_PATH):
            raise FileNotFoundError(f"Model artifact not found at {MODEL_PATH}")

        if not os.path.exists(PREPROCESSOR_PATH):
            raise FileNotFoundError(f"Preprocessor artifact not found at {PREPROCESSOR_PATH}")

        model = joblib.load(MODEL_PATH)
        preprocessor = joblib.load(PREPROCESSOR_PATH)

        print(f"✓ Model loaded from {MODEL_PATH}")
        print(f"✓ Preprocessor loaded from {PREPROCESSOR_PATH}")

        return model, preprocessor

    except FileNotFoundError as e:
        print(f"✗ Error loading artifacts: {str(e)}")
        return None, None


@app.on_event("startup")
async def startup_event():
    """Load model artifacts on application startup."""
    global model, preprocessor, model_loaded, preprocessor_loaded

    print("\n" + "=" * 60)
    print("FastAPI Application Startup")
    print("=" * 60)

    model, preprocessor = load_model_artifacts()

    model_loaded = model is not None
    preprocessor_loaded = preprocessor is not None

    if model_loaded and preprocessor_loaded:
        print("\n✓ Application ready to serve predictions")
        print("=" * 60 + "\n")
    else:
        print("\n✗ Application startup incomplete. Model artifacts not loaded.")
        print("=" * 60 + "\n")


@app.on_event("shutdown")
async def shutdown_event():
    """Cleanup on application shutdown."""
    print("\n" + "=" * 60)
    print("FastAPI Application Shutdown")
    print("=" * 60 + "\n")


@app.get("/health", response_model=HealthResponse, tags=["Health"])
async def health_check() -> HealthResponse:
    """
    Health check endpoint to verify model is loaded and ready.

    Returns:
        HealthResponse with status and model loading information.
    """
    if not model_loaded or not preprocessor_loaded:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Model or preprocessor not loaded"
        )

    return HealthResponse(
        status="healthy",
        model_loaded=model_loaded,
        preprocessor_loaded=preprocessor_loaded
    )


@app.post(
    "/predict",
    response_model=PredictionResponse,
    status_code=status.HTTP_200_OK,
    tags=["Predictions"]
)
async def predict(features: HousingFeatures) -> PredictionResponse:
    """
    Make a housing price prediction based on input features.

    Args:
        features: HousingFeatures with property, location, and amenity details.

    Returns:
        PredictionResponse with predicted price and model version.

    Raises:
        HTTPException: If model not loaded or prediction fails.
    """
    # Verify model is loaded
    if not model_loaded or not preprocessor_loaded:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Model or preprocessor not loaded. Service unavailable."
        )

    try:
        # Convert input features to DataFrame format expected by preprocessor
        import pandas as pd
        X = pd.DataFrame({column: [getattr(features, column)] for column in FEATURE_COLUMNS})

        # Preprocess features
        X_processed = preprocessor.transform(X)

        # Make prediction
        predicted_price = float(model.predict(X_processed)[0])

        # Ensure price is non-negative
        if predicted_price < 0:
            predicted_price = 0.0

        return PredictionResponse(
            predicted_price=predicted_price,
            features=features,
            model_version=MODEL_VERSION
        )

    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Prediction failed: {str(e)}"
        )


@app.exception_handler(ValueError)
async def validation_exception_handler(request, exc):
    """Handle validation errors from Pydantic."""
    return JSONResponse(
        status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
        content={
            "error": "Validation Error",
            "detail": str(exc)
        }
    )


@app.get("/", tags=["Root"])
async def root():
    """Root endpoint with API information."""
    return {
        "message": "Housing Price Prediction API",
        "version": MODEL_VERSION,
        "endpoints": {
            "/health": "Health check endpoint",
            "/predict": "Make a prediction",
            "/docs": "Interactive API documentation (Swagger UI)",
            "/redoc": "Alternative API documentation (ReDoc)"
        }
    }


if __name__ == "__main__":
    import uvicorn

    print("Starting FastAPI server...")
    uvicorn.run(
        app,
        host="0.0.0.0",
        port=8000,
        log_level="info"
    )
