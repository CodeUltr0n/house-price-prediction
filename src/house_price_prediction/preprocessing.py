"""Data loading, cleaning, and leak-free preprocessing for house prices."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .config import (
    CATEGORICAL_FEATURES,
    ID_COLUMN,
    NUMERIC_FEATURES,
    RANDOM_STATE,
    REQUIRED_COLUMNS,
    TARGET_COLUMN,
    TEST_SIZE,
)


def load_housing_data(csv_path: str | Path) -> pd.DataFrame:
    """Load housing dataset and verify required columns."""
    path = Path(csv_path)
    if not path.is_file():
        raise FileNotFoundError(f"Housing dataset not found: {path}")

    df = pd.read_csv(path)
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")
    if df.empty:
        raise ValueError("Housing dataset is empty.")
    return df


def prepare_labeled_housing_data(
    df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.Series]:
    """Filter to labeled records with non-null SalePrice and drop Id."""
    labeled = df.dropna(subset=[TARGET_COLUMN]).drop(columns=[ID_COLUMN]).copy()
    if labeled.empty:
        raise ValueError("No labeled rows with non-null SalePrice found.")
    y = labeled[TARGET_COLUMN].astype(float)
    X = labeled.drop(columns=[TARGET_COLUMN]).copy()
    return X, y


def build_preprocessor() -> ColumnTransformer:
    """Build ColumnTransformer for numeric and categorical housing features."""
    num_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    cat_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "encoder",
                OneHotEncoder(
                    drop="first", sparse_output=False, handle_unknown="ignore"
                ),
            ),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("num", num_pipe, list(NUMERIC_FEATURES)),
            ("cat", cat_pipe, list(CATEGORICAL_FEATURES)),
        ]
    )


def split_housing_dataset(
    X: pd.DataFrame,
    y: pd.Series,
    test_size: float = TEST_SIZE,
    random_state: int = RANDOM_STATE,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Split labeled properties into train and test subsets."""
    return train_test_split(X, y, test_size=test_size, random_state=random_state)
