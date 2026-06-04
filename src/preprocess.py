"""Data preprocessing pipeline for housing price prediction."""

import os
import pandas as pd
import numpy as np
from sklearn.preprocessing import OneHotEncoder, StandardScaler
try:
    from sklearn.impute import SimpleImputer
except ImportError:
    from sklearn.preprocessing import Imputer as SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
import joblib


NUMERIC_FEATURES = [
    'sqft',
    'bedrooms',
    'bathrooms',
    'age_of_house',
    'parking',
    'floor',
    'nearby_school',
    'nearby_metro',
]

CATEGORICAL_FEATURES = [
    'location',
    'city',
    'area',
    'property_type',
    'furnishing',
    'condition',
]

FEATURE_COLUMNS = NUMERIC_FEATURES + CATEGORICAL_FEATURES

CITY_AREAS = {
    'Mumbai': {
        'South Mumbai': ['Colaba', 'Worli', 'Lower Parel'],
        'West Mumbai': ['Bandra', 'Andheri', 'Juhu'],
        'Central Mumbai': ['Dadar', 'Chembur', 'Powai'],
    },
    'Bangalore': {
        'East Bangalore': ['Whitefield', 'Marathahalli', 'Indiranagar'],
        'South Bangalore': ['Jayanagar', 'HSR Layout', 'Koramangala'],
        'North Bangalore': ['Hebbal', 'Yelahanka', 'Thanisandra'],
    },
    'Delhi': {
        'South Delhi': ['Saket', 'Vasant Kunj', 'Greater Kailash'],
        'West Delhi': ['Janakpuri', 'Rajouri Garden', 'Dwarka'],
        'Central Delhi': ['Karol Bagh', 'Connaught Place', 'Patel Nagar'],
    },
    'Hyderabad': {
        'West Hyderabad': ['Gachibowli', 'Madhapur', 'Kondapur'],
        'Central Hyderabad': ['Banjara Hills', 'Jubilee Hills', 'Begumpet'],
        'East Hyderabad': ['Uppal', 'Nagole', 'LB Nagar'],
    },
}

CITY_MULTIPLIERS = {
    'Mumbai': 1.55,
    'Bangalore': 1.25,
    'Delhi': 1.30,
    'Hyderabad': 1.05,
}

LOCATION_MULTIPLIERS = {
    'Colaba': 1.45,
    'Worli': 1.40,
    'Lower Parel': 1.32,
    'Bandra': 1.36,
    'Andheri': 1.18,
    'Juhu': 1.34,
    'Dadar': 1.20,
    'Chembur': 1.10,
    'Powai': 1.22,
    'Whitefield': 1.12,
    'Marathahalli': 1.03,
    'Indiranagar': 1.24,
    'Jayanagar': 1.14,
    'HSR Layout': 1.16,
    'Koramangala': 1.26,
    'Hebbal': 1.08,
    'Yelahanka': 0.98,
    'Thanisandra': 1.00,
    'Saket': 1.20,
    'Vasant Kunj': 1.25,
    'Greater Kailash': 1.34,
    'Janakpuri': 1.02,
    'Rajouri Garden': 1.06,
    'Dwarka': 0.98,
    'Karol Bagh': 1.08,
    'Connaught Place': 1.42,
    'Patel Nagar': 1.00,
    'Gachibowli': 1.14,
    'Madhapur': 1.18,
    'Kondapur': 1.08,
    'Banjara Hills': 1.28,
    'Jubilee Hills': 1.34,
    'Begumpet': 1.10,
    'Uppal': 0.94,
    'Nagole': 0.92,
    'LB Nagar': 0.90,
}


def _sample_locations(n_samples: int) -> tuple:
    """Sample consistent city, area, and location combinations."""
    city_names = list(CITY_AREAS.keys())
    city_probs = [0.28, 0.30, 0.22, 0.20]
    cities = np.random.choice(city_names, size=n_samples, p=city_probs)

    areas = []
    locations = []
    for city in cities:
        city_areas = CITY_AREAS[city]
        area = np.random.choice(list(city_areas.keys()))
        location = np.random.choice(city_areas[area])
        areas.append(area)
        locations.append(location)

    return cities, np.array(areas), np.array(locations)


def _price_from_features(
    sqft,
    bedrooms,
    bathrooms,
    age_of_house,
    parking,
    floor,
    nearby_school,
    nearby_metro,
    city,
    location,
    property_type,
    furnishing,
    condition,
    market_multiplier: float = 1.0,
):
    """Create a synthetic target that gives location and amenities real weight."""
    property_type_bonus = {
        'Apartment': 1.00,
        'Independent House': 1.18,
        'Villa': 1.35,
        'Studio': 0.82,
    }
    furnishing_bonus = {
        'Unfurnished': 0.96,
        'Semi-furnished': 1.03,
        'Furnished': 1.10,
    }
    condition_bonus = {
        'Needs Renovation': 0.86,
        'Average': 0.96,
        'Good': 1.05,
        'Excellent': 1.14,
    }

    base_price = (
        85 * sqft +
        26000 * bedrooms +
        22000 * bathrooms -
        650 * age_of_house +
        18000 * parking +
        3500 * np.minimum(floor, 20) +
        22000 * nearby_school +
        28000 * nearby_metro
    )

    multiplier = np.array([CITY_MULTIPLIERS[item] for item in city])
    multiplier *= np.array([LOCATION_MULTIPLIERS[item] for item in location])
    multiplier *= np.array([property_type_bonus[item] for item in property_type])
    multiplier *= np.array([furnishing_bonus[item] for item in furnishing])
    multiplier *= np.array([condition_bonus[item] for item in condition])

    noise = np.random.normal(0, 65000, len(sqft))
    price = (base_price * multiplier * market_multiplier) + noise
    return np.maximum(price, 50000)


def generate_reference_dataset(n_samples: int = 1000, random_state: int = 42) -> pd.DataFrame:
    """
    Generate baseline training dataset with realistic housing features.

    Args:
        n_samples: Number of samples to generate.
        random_state: Seed for reproducibility.

    Returns:
        DataFrame with housing features and prices.
    """
    np.random.seed(random_state)

    sqft = np.random.normal(2000, 500, n_samples)
    sqft = np.clip(sqft, 800, 4000)

    bedrooms = np.random.randint(1, 6, n_samples)
    bathrooms = np.random.uniform(1, 3.5, n_samples)
    bathrooms = np.round(bathrooms, 1)

    age_of_house = np.random.randint(1, 60, n_samples)

    parking = np.random.choice([0, 1, 2, 3], size=n_samples, p=[0.15, 0.48, 0.30, 0.07])
    floor = np.random.randint(0, 31, n_samples)
    nearby_school = np.random.choice([0, 1], size=n_samples, p=[0.28, 0.72])
    nearby_metro = np.random.choice([0, 1], size=n_samples, p=[0.42, 0.58])
    city, area, location = _sample_locations(n_samples)
    property_type = np.random.choice(
        ['Apartment', 'Independent House', 'Villa', 'Studio'],
        size=n_samples,
        p=[0.62, 0.18, 0.12, 0.08]
    )
    furnishing = np.random.choice(
        ['Unfurnished', 'Semi-furnished', 'Furnished'],
        size=n_samples,
        p=[0.30, 0.45, 0.25]
    )
    condition = np.random.choice(
        ['Needs Renovation', 'Average', 'Good', 'Excellent'],
        size=n_samples,
        p=[0.12, 0.30, 0.42, 0.16]
    )

    price = _price_from_features(
        sqft,
        bedrooms,
        bathrooms,
        age_of_house,
        parking,
        floor,
        nearby_school,
        nearby_metro,
        city,
        location,
        property_type,
        furnishing,
        condition,
    )

    return pd.DataFrame({
        'sqft': sqft,
        'bedrooms': bedrooms,
        'bathrooms': bathrooms,
        'age_of_house': age_of_house,
        'parking': parking,
        'floor': floor,
        'nearby_school': nearby_school,
        'nearby_metro': nearby_metro,
        'location': location,
        'city': city,
        'area': area,
        'property_type': property_type,
        'furnishing': furnishing,
        'condition': condition,
        'price': price
    })


def generate_production_dataset(n_samples: int = 200, random_state: int = 123) -> pd.DataFrame:
    """
    Generate production dataset with deliberately introduced data drift.
    Scales sqft and price up by 30% to simulate market changes.

    Args:
        n_samples: Number of samples to generate.
        random_state: Seed for reproducibility.

    Returns:
        DataFrame with drifted housing features and prices.
    """
    np.random.seed(random_state)

    # Scale sqft up by 30%
    sqft = np.random.normal(2000 * 1.3, 500, n_samples)
    sqft = np.clip(sqft, 800, 4000)

    bedrooms = np.random.randint(1, 6, n_samples)
    bathrooms = np.random.uniform(1, 3.5, n_samples)
    bathrooms = np.round(bathrooms, 1)

    age_of_house = np.random.randint(1, 60, n_samples)

    parking = np.random.choice([0, 1, 2, 3], size=n_samples, p=[0.10, 0.42, 0.36, 0.12])
    floor = np.random.randint(0, 36, n_samples)
    nearby_school = np.random.choice([0, 1], size=n_samples, p=[0.22, 0.78])
    nearby_metro = np.random.choice([0, 1], size=n_samples, p=[0.32, 0.68])
    city, area, location = _sample_locations(n_samples)
    property_type = np.random.choice(
        ['Apartment', 'Independent House', 'Villa', 'Studio'],
        size=n_samples,
        p=[0.58, 0.18, 0.18, 0.06]
    )
    furnishing = np.random.choice(
        ['Unfurnished', 'Semi-furnished', 'Furnished'],
        size=n_samples,
        p=[0.24, 0.42, 0.34]
    )
    condition = np.random.choice(
        ['Needs Renovation', 'Average', 'Good', 'Excellent'],
        size=n_samples,
        p=[0.08, 0.26, 0.44, 0.22]
    )

    price = _price_from_features(
        sqft,
        bedrooms,
        bathrooms,
        age_of_house,
        parking,
        floor,
        nearby_school,
        nearby_metro,
        city,
        location,
        property_type,
        furnishing,
        condition,
        market_multiplier=1.3,
    )

    return pd.DataFrame({
        'sqft': sqft,
        'bedrooms': bedrooms,
        'bathrooms': bathrooms,
        'age_of_house': age_of_house,
        'parking': parking,
        'floor': floor,
        'nearby_school': nearby_school,
        'nearby_metro': nearby_metro,
        'location': location,
        'city': city,
        'area': area,
        'property_type': property_type,
        'furnishing': furnishing,
        'condition': condition,
        'price': price
    })


def create_preprocessor() -> ColumnTransformer:
    """
    Create a reusable preprocessing pipeline using ColumnTransformer.
    Applies StandardScaler to numeric features and OneHotEncoder to categoricals.

    Returns:
        Fitted ColumnTransformer for preprocessing.
    """
    numeric_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='mean')),
        ('scaler', StandardScaler())
    ])

    categorical_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='most_frequent')),
        ('encoder', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
    ])

    preprocessor = ColumnTransformer(
        transformers=[
            ('num', numeric_transformer, NUMERIC_FEATURES),
            ('cat', categorical_transformer, CATEGORICAL_FEATURES)
        ]
    )

    return preprocessor


def fit_preprocessor(data: pd.DataFrame, preprocessor: ColumnTransformer) -> ColumnTransformer:
    """
    Fit the preprocessor on the provided data.

    Args:
        data: DataFrame to fit on.
        preprocessor: ColumnTransformer instance.

    Returns:
        Fitted ColumnTransformer.
    """
    preprocessor.fit(data[FEATURE_COLUMNS])
    return preprocessor


def preprocess_data(data: pd.DataFrame, preprocessor: ColumnTransformer) -> np.ndarray:
    """
    Transform data using the fitted preprocessor.

    Args:
        data: DataFrame to transform.
        preprocessor: Fitted ColumnTransformer.

    Returns:
        Transformed numpy array.
    """
    return preprocessor.transform(data[FEATURE_COLUMNS])


def save_preprocessor(preprocessor: ColumnTransformer, filepath: str) -> None:
    """
    Save fitted preprocessor to disk.

    Args:
        preprocessor: Fitted ColumnTransformer.
        filepath: Path to save the preprocessor.
    """
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    joblib.dump(preprocessor, filepath)
    print(f"Preprocessor saved to {filepath}")


def load_preprocessor(filepath: str) -> ColumnTransformer:
    """
    Load preprocessor from disk.

    Args:
        filepath: Path to the saved preprocessor.

    Returns:
        Loaded ColumnTransformer.
    """
    return joblib.load(filepath)


def initialize_datasets(data_dir: str = "data") -> None:
    """
    Initialize reference and production datasets if they don't exist.

    Args:
        data_dir: Directory to store datasets.
    """
    os.makedirs(data_dir, exist_ok=True)

    reference_path = os.path.join(data_dir, "reference.csv")
    production_path = os.path.join(data_dir, "production.csv")

    if not os.path.exists(reference_path):
        print("Generating reference dataset...")
        ref_data = generate_reference_dataset()
        ref_data.to_csv(reference_path, index=False)
        print(f"Reference dataset saved to {reference_path}")

    if not os.path.exists(production_path):
        print("Generating production dataset...")
        prod_data = generate_production_dataset()
        prod_data.to_csv(production_path, index=False)
        print(f"Production dataset saved to {production_path}")


if __name__ == "__main__":
    initialize_datasets()
