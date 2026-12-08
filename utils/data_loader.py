from pathlib import Path

import numpy as np
import pandas as pd

from .errors import DataLoadingError
from .logging_config import get_application_logger

PROJECT_PATH = Path(__file__).resolve().parent.parent
DIR_DATA = PROJECT_PATH / "data"


def load_and_combine_wine_data():
    """Combine red and white wine CSV files and save the merged dataset."""
    logger = get_application_logger()
    logger.info("Dataset loading started")

    red_path = DIR_DATA / "winequality-red.csv"
    white_path = DIR_DATA / "winequality-white.csv"

    if not red_path.exists() or not white_path.exists():
        raise DataLoadingError("Wine CSV source files are missing from data/")

    try:
        red = pd.read_csv(red_path, sep=";")
        white = pd.read_csv(white_path, sep=";")
    except (OSError, pd.errors.ParserError) as error:
        raise DataLoadingError("Could not parse the wine CSV files") from error

    if list(red.columns) != list(white.columns):
        raise DataLoadingError("Red and white wine files have different columns")

    red["wine_type"] = "red"
    white["wine_type"] = "white"
    combined = pd.concat([red, white], ignore_index=True)
    combined.to_csv(DIR_DATA / "wine_quality.csv", index=False)
    logger.info("Dataset loading completed: red and white data combined")
    return combined


def load_wine_data():
    """Load the combined wine-quality CSV dataset."""
    combined_path = DIR_DATA / "wine_quality.csv"
    try:
        data = pd.read_csv(combined_path)
    except FileNotFoundError as error:
        raise DataLoadingError("Combined wine dataset was not found") from error
    except (OSError, pd.errors.ParserError) as error:
        raise DataLoadingError("Could not parse wine_quality.csv") from error

    if data.empty:
        raise DataLoadingError("wine_quality.csv contains no rows")
    return data


def clean_wine_data(data):
    """Handle missing values and return a numeric feature matrix plus quality labels."""
    if not isinstance(data, pd.DataFrame):
        raise DataLoadingError("Wine data must be a pandas DataFrame")

    data = data.copy()
    missing = data.isna().sum()
    missing_columns = missing[missing > 0]
    if not missing_columns.empty:
        numeric_columns = data.select_dtypes(include=[np.number]).columns
        data[numeric_columns] = data[numeric_columns].fillna(data[numeric_columns].median())

    if "quality" not in data.columns:
        raise DataLoadingError("The dataset must contain a 'quality' column")

    labels = data["quality"].copy()
    feature_columns = [
        column for column in data.select_dtypes(include=[np.number]).columns
        if column != "quality"
    ]
    if not feature_columns:
        raise DataLoadingError("No numeric feature columns were found")

    features = data[feature_columns].to_numpy(dtype=float)
    if not np.isfinite(features).all():
        raise DataLoadingError("Feature matrix contains NaN or infinite values")

    return features, labels.to_numpy(), feature_columns


def validate_data():
    """Load, inspect, and return a cleaned Wine Quality DataFrame."""
    combined_path = DIR_DATA / "wine_quality.csv"
    if not combined_path.exists():
        load_and_combine_wine_data()

    data = load_wine_data()
    numeric_data = data.select_dtypes(include=[np.number])
    if "quality" not in numeric_data.columns:
        raise DataLoadingError("The dataset must contain a 'quality' column")

    print("Dataset shape:", data.shape)
    print("Missing values:", int(data.isna().sum().sum()))
    print("Duplicate rows:", int(data.duplicated().sum()))
    return data


if __name__ == "__main__":
    validate_data()