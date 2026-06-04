"""Pydantic data validation schemas for FastAPI endpoints."""

from typing import Literal
from pydantic import BaseModel, Field, validator


class HousingFeatures(BaseModel):
    """Schema for housing prediction features."""

    sqft: float = Field(..., gt=0, description="Square footage of the house")
    bedrooms: int = Field(..., ge=1, le=10, description="Number of bedrooms")
    bathrooms: float = Field(..., ge=1, le=10, description="Number of bathrooms")
    age_of_house: int = Field(..., ge=0, le=150, description="Age of the house in years")
    parking: int = Field(..., ge=0, le=5, description="Number of parking spaces")
    floor: int = Field(..., ge=0, le=60, description="Floor number, use 0 for ground floor")
    nearby_school: int = Field(..., ge=0, le=1, description="Whether a school is nearby")
    nearby_metro: int = Field(..., ge=0, le=1, description="Whether metro/transit is nearby")
    location: Literal[
        'Colaba', 'Worli', 'Lower Parel', 'Bandra', 'Andheri', 'Juhu',
        'Dadar', 'Chembur', 'Powai', 'Whitefield', 'Marathahalli',
        'Indiranagar', 'Jayanagar', 'HSR Layout', 'Koramangala',
        'Hebbal', 'Yelahanka', 'Thanisandra', 'Saket', 'Vasant Kunj',
        'Greater Kailash', 'Janakpuri', 'Rajouri Garden', 'Dwarka',
        'Karol Bagh', 'Connaught Place', 'Patel Nagar', 'Gachibowli',
        'Madhapur', 'Kondapur', 'Banjara Hills', 'Jubilee Hills',
        'Begumpet', 'Uppal', 'Nagole', 'LB Nagar'
    ] = Field(..., description="Neighborhood or locality")
    city: Literal['Mumbai', 'Bangalore', 'Delhi', 'Hyderabad'] = Field(..., description="City")
    area: Literal[
        'South Mumbai', 'West Mumbai', 'Central Mumbai',
        'East Bangalore', 'South Bangalore', 'North Bangalore',
        'South Delhi', 'West Delhi', 'Central Delhi',
        'West Hyderabad', 'Central Hyderabad', 'East Hyderabad'
    ] = Field(..., description="City area or zone")
    property_type: Literal['Apartment', 'Independent House', 'Villa', 'Studio'] = Field(
        ..., description="Type of property"
    )
    furnishing: Literal['Unfurnished', 'Semi-furnished', 'Furnished'] = Field(
        ..., description="Furnishing level"
    )
    condition: Literal['Needs Renovation', 'Average', 'Good', 'Excellent'] = Field(
        ..., description="Property condition"
    )

    @validator('sqft')
    def sqft_must_be_reasonable(cls, v):
        """Validate sqft is within reasonable range."""
        if v < 500 or v > 10000:
            raise ValueError('Square footage must be between 500 and 10000')
        return v

    @validator('bathrooms')
    def bathrooms_must_be_reasonable(cls, v):
        """Validate bathrooms is in increments of 0.5."""
        if v % 0.5 != 0:
            raise ValueError('Bathrooms must be in increments of 0.5')
        return v

    class Config:
        """Pydantic config."""
        json_schema_extra = {
            "example": {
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
        }


class PredictionResponse(BaseModel):
    """Schema for prediction response."""

    predicted_price: float = Field(..., description="Predicted price of the house")
    features: HousingFeatures = Field(..., description="Input features used for prediction")
    model_version: str = Field(..., description="Version/ID of the model used")

    class Config:
        """Pydantic config."""
        json_schema_extra = {
            "example": {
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
        }


class HealthResponse(BaseModel):
    """Schema for health check response."""

    status: str = Field(..., description="Health status")
    model_loaded: bool = Field(..., description="Whether model is loaded in memory")
    preprocessor_loaded: bool = Field(..., description="Whether preprocessor is loaded")

    class Config:
        """Pydantic config."""
        json_schema_extra = {
            "example": {
                "status": "healthy",
                "model_loaded": True,
                "preprocessor_loaded": True
            }
        }


class ErrorResponse(BaseModel):
    """Schema for error responses."""

    error: str = Field(..., description="Error message")
    detail: str = Field(None, description="Additional error details")

    class Config:
        """Pydantic config."""
        json_schema_extra = {
            "example": {
                "error": "Invalid Input",
                "detail": "Feature 'sqft' must be greater than 0"
            }
        }
