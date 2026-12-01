"""Configuration constants for house price prediction."""

from __future__ import annotations

ID_COLUMN = "Id"
TARGET_COLUMN = "SalePrice"
TEST_SIZE = 0.2
RANDOM_STATE = 42

CATEGORICAL_FEATURES = (
    "MSZoning",
    "LotConfig",
    "BldgType",
    "Exterior1st",
)

NUMERIC_FEATURES = (
    "MSSubClass",
    "LotArea",
    "OverallCond",
    "YearBuilt",
    "YearRemodAdd",
    "BsmtFinSF2",
    "TotalBsmtSF",
)

REQUIRED_COLUMNS = (
    ID_COLUMN,
    *NUMERIC_FEATURES,
    *CATEGORICAL_FEATURES,
    TARGET_COLUMN,
)
