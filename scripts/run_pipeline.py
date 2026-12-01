"""CLI runner for House Price Prediction regression benchmarks."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from house_price_prediction.pipeline import run_housing_pipeline  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Benchmark house price regression models and export plots."
    )
    parser.add_argument(
        "--data",
        type=Path,
        default=REPO_ROOT / "data" / "HousePricePrediction.csv",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=REPO_ROOT / "outputs",
    )
    parser.add_argument("--no-save", action="store_true")
    args = parser.parse_args()

    res = run_housing_pipeline(
        data_path=args.data,
        output_dir=args.output_dir,
        save_outputs=not args.no_save,
    )
    print(f"Raw rows: {res.raw_rows} | Labeled properties: {res.labeled_rows}")
    print(res.summary_table.to_string(index=False))


if __name__ == "__main__":
    main()
