<div align="center">

# House Price Prediction System

### End-to-End Regression Pipeline Comparing Linear Models & Tree Ensembles

[![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://python.org)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-Regression-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white)](https://scikit-learn.org)
[![Pandas](https://img.shields.io/badge/Pandas-Tabular_ML-150458?style=for-the-badge&logo=pandas&logoColor=white)](https://pandas.pydata.org)
[![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-F37626?style=for-the-badge&logo=jupyter&logoColor=white)](https://jupyter.org)

A residential real estate valuation pipeline built on **2,919 property records** (`1,460` labeled sales with `SalePrice` across 12 structural, zoning, lot, and exterior features). Upgrades the starter [`notebooks/House.ipynb`](notebooks/House.ipynb) baseline (`R² = 0.3469`, where missing targets had been mean-imputed) to a leak-free `ColumnTransformer` + `Pipeline` benchmark achieving **`R² = 0.8477`** with `GradientBoostingRegressor`.

</div>

---

## Model Benchmark Results (80/20 Split on 1,460 Labeled Sales)

| Model | R² Score (higher = better) | MAE ($) | RMSE ($) | MAPE (%) |
|-------|----------------------------|---------|----------|----------|
| **GradientBoostingRegressor** | **0.8477** | **22,865.86** | **34,180.71** | 14.06% |
| **RandomForestRegressor** | 0.8204 | 23,049.18 | 37,114.95 | **14.04%** |
| **LinearRegression** | 0.6195 | 34,122.85 | 54,022.75 | 19.78% |
| **Lasso (`alpha=100`)** | 0.6177 | 34,307.69 | 54,151.78 | 20.30% |
| **Ridge (`alpha=10`)** | 0.6105 | 34,763.68 | 54,658.29 | 20.39% |

### Key Takeaways

- **Eliminating Target-Imputation Distortion:** In the raw `2,919`-row CSV, `1,459` test-split rows have missing `SalePrice`. Filtering strictly to the `1,460` labeled properties lifts `LinearRegression` test `R²` from `0.3469` to `0.6195`.
- **Tree Ensembles Capture Nonlinear Valuation:** `GradientBoostingRegressor` improves `R²` by `+0.2282` over `LinearRegression` (`0.8477` vs `0.6195`) and reduces RMSE by `~$19,842`.
- **Top Price Drivers:** `TotalBsmtSF` (`0.360`), `YearBuilt` (`0.273`), `LotArea` (`0.141`), `MSSubClass` (`0.116`), and `YearRemodAdd` (`0.049`).

![Model Comparison](outputs/figures/model_comparison.png)

![Actual vs Predicted and Residuals](outputs/figures/actual_vs_predicted_residuals.png)

![Feature Importances](outputs/figures/feature_importances.png)

---

## Project Structure

```
house-price-prediction/
├── data/
│   └── HousePricePrediction.csv
├── notebooks/
│   └── House.ipynb
├── src/
│   └── house_price_prediction/
│       ├── __init__.py
│       ├── config.py
│       ├── preprocessing.py
│       ├── modeling.py
│       └── pipeline.py
├── scripts/
│   └── run_pipeline.py
├── tests/
│   └── test_pipeline.py
├── outputs/
│   ├── figures/
│   ├── feature_importances.csv
│   ├── metrics.json
│   └── model_benchmark.csv
├── .gitignore
└── requirements.txt
```

---

## Quickstart

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python scripts/run_pipeline.py
python -m unittest discover -s tests -v
```
