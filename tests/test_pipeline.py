"""Tests for House Price Prediction pipeline."""

from __future__ import annotations

from pathlib import Path
import sys
import tempfile
import unittest

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from house_price_prediction.pipeline import run_housing_pipeline  # noqa: E402
from house_price_prediction.preprocessing import (  # noqa: E402
    load_housing_data,
    prepare_labeled_housing_data,
)

DATA_PATH = REPO_ROOT / "data" / "HousePricePrediction.csv"


class TestHousePricePipeline(unittest.TestCase):
    def test_labeled_filtering(self) -> None:
        df = load_housing_data(DATA_PATH)
        self.assertEqual(len(df), 2919)
        X, y = prepare_labeled_housing_data(df)
        self.assertEqual(len(X), 1460)
        self.assertFalse(y.isna().any())

    def test_end_to_end_pipeline_outputs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            out_dir = Path(tmp_dir)
            res = run_housing_pipeline(DATA_PATH, output_dir=out_dir, save_outputs=True)
            self.assertEqual(len(res.evaluations), 5)
            self.assertGreater(res.best_model.r2, 0.70)
            for name in (
                "model_benchmark.csv",
                "feature_importances.csv",
                "metrics.json",
                "figures/model_comparison.png",
                "figures/actual_vs_predicted_residuals.png",
                "figures/feature_importances.png",
            ):
                self.assertTrue((out_dir / name).is_file(), f"Missing {name}")


if __name__ == "__main__":
    unittest.main()
