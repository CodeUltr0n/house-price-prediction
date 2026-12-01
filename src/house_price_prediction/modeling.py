"""Regression model benchmarking and error metrics for house prices."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Lasso, LinearRegression, Ridge
from sklearn.metrics import (
    mean_absolute_error,
    mean_absolute_percentage_error,
    mean_squared_error,
    r2_score,
)
from sklearn.pipeline import Pipeline

from .config import RANDOM_STATE
from .preprocessing import build_preprocessor


@dataclass(frozen=True)
class RegressionEvaluation:
    """Test metrics and fitted pipeline for one regression model."""

    model_name: str
    r2: float
    mae: float
    rmse: float
    mape_pct: float
    y_pred: np.ndarray
    pipeline: Pipeline


def benchmark_regressors(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
    random_state: int = RANDOM_STATE,
) -> list[RegressionEvaluation]:
    """Train and evaluate linear and tree-ensemble regression models."""
    regressors = {
        "LinearRegression": LinearRegression(),
        "Ridge (alpha=10)": Ridge(alpha=10.0),
        "Lasso (alpha=100)": Lasso(alpha=100.0, max_iter=5000, random_state=random_state),
        "RandomForestRegressor": RandomForestRegressor(
            n_estimators=200, random_state=random_state
        ),
        "GradientBoostingRegressor": GradientBoostingRegressor(
            n_estimators=200, random_state=random_state
        ),
    }

    results: list[RegressionEvaluation] = []
    for name, reg in regressors.items():
        pipe = Pipeline(
            steps=[("preprocessor", build_preprocessor()), ("regressor", reg)]
        )
        pipe.fit(X_train, y_train)
        y_pred = pipe.predict(X_test)
        rmse = float(np.sqrt(mean_squared_error(y_test, y_pred)))
        results.append(
            RegressionEvaluation(
                model_name=name,
                r2=float(r2_score(y_test, y_pred)),
                mae=float(mean_absolute_error(y_test, y_pred)),
                rmse=rmse,
                mape_pct=float(mean_absolute_percentage_error(y_test, y_pred) * 100.0),
                y_pred=y_pred,
                pipeline=pipe,
            )
        )
    return results
