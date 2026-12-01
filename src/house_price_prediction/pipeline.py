"""End-to-end house price prediction pipeline, plots, and metric export."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from .config import RANDOM_STATE
from .modeling import RegressionEvaluation, benchmark_regressors
from .preprocessing import (
    load_housing_data,
    prepare_labeled_housing_data,
    split_housing_dataset,
)


@dataclass(frozen=True)
class HousingPipelineResult:
    """Outputs and diagnostics from house price regression benchmarking."""

    raw_rows: int
    labeled_rows: int
    evaluations: list[RegressionEvaluation]
    best_model: RegressionEvaluation
    summary_table: pd.DataFrame
    feature_importances: pd.DataFrame


def _plot_model_comparison(summary_df: pd.DataFrame, output_path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2))
    sns.barplot(
        data=summary_df,
        x="model_name",
        y="r2",
        hue="model_name",
        palette="viridis",
        legend=False,
        ax=axes[0],
    )
    axes[0].set_title("Test R² Score by Model")
    axes[0].set_xlabel("")
    axes[0].set_ylabel("R²")
    axes[0].set_ylim(0, 1.0)
    axes[0].tick_params(axis="x", rotation=20)

    sns.barplot(
        data=summary_df,
        x="model_name",
        y="rmse",
        hue="model_name",
        palette="magma",
        legend=False,
        ax=axes[1],
    )
    axes[1].set_title("Test RMSE ($) by Model (Lower is Better)")
    axes[1].set_xlabel("")
    axes[1].set_ylabel("RMSE ($)")
    axes[1].tick_params(axis="x", rotation=20)

    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def _plot_actual_vs_predicted(
    y_test: pd.Series, best_model: RegressionEvaluation, output_path: Path
) -> None:
    residuals = y_test.to_numpy() - best_model.y_pred
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2))

    axes[0].scatter(y_test, best_model.y_pred, alpha=0.55, s=24, color="#2a9d8f")
    min_v = float(min(y_test.min(), best_model.y_pred.min()))
    max_v = float(max(y_test.max(), best_model.y_pred.max()))
    axes[0].plot([min_v, max_v], [min_v, max_v], "r--", linewidth=1.8)
    axes[0].set_title(f"Actual vs. Predicted SalePrice\n({best_model.model_name}, R²={best_model.r2:.3f})")
    axes[0].set_xlabel("Actual SalePrice ($)")
    axes[0].set_ylabel("Predicted SalePrice ($)")

    sns.histplot(residuals, bins=30, kde=True, color="#e76f51", ax=axes[1])
    axes[1].axvline(0, color="black", linestyle="--", linewidth=1.2)
    axes[1].set_title("Test Residual Distribution (Actual - Predicted)")
    axes[1].set_xlabel("Residual ($)")
    axes[1].set_ylabel("Count")

    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def _plot_feature_importance(fi_df: pd.DataFrame, output_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(10, 5.5))
    sns.barplot(
        data=fi_df.head(12),
        x="importance",
        y="feature",
        hue="feature",
        palette="crest",
        legend=False,
        ax=ax,
    )
    ax.set_title("Top Housing Price Drivers (Best Tree Ensemble Importance)")
    ax.set_xlabel("Importance")
    ax.set_ylabel("")
    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def run_housing_pipeline(
    data_path: str | Path,
    output_dir: str | Path | None = None,
    save_outputs: bool = True,
) -> HousingPipelineResult:
    """Run housing regression benchmarks and save evaluation outputs."""
    raw_df = load_housing_data(data_path)
    X, y = prepare_labeled_housing_data(raw_df)
    X_train, X_test, y_train, y_test = split_housing_dataset(
        X, y, random_state=RANDOM_STATE
    )
    evals = benchmark_regressors(
        X_train, X_test, y_train, y_test, random_state=RANDOM_STATE
    )

    summary_rows = [
        {
            "model_name": ev.model_name,
            "r2": round(ev.r2, 4),
            "mae": round(ev.mae, 2),
            "rmse": round(ev.rmse, 2),
            "mape_pct": round(ev.mape_pct, 2),
        }
        for ev in evals
    ]
    summary_df = pd.DataFrame(summary_rows).sort_values(by="r2", ascending=False)
    best_model = max(evals, key=lambda ev: ev.r2)

    pre = best_model.pipeline.named_steps["preprocessor"]
    reg = best_model.pipeline.named_steps["regressor"]
    feature_names = pre.get_feature_names_out()
    if hasattr(reg, "feature_importances_"):
        importances = reg.feature_importances_
    else:
        tree_eval = next(
            ev for ev in evals if hasattr(ev.pipeline.named_steps["regressor"], "feature_importances_")
        )
        feature_names = tree_eval.pipeline.named_steps["preprocessor"].get_feature_names_out()
        importances = tree_eval.pipeline.named_steps["regressor"].feature_importances_

    fi_df = (
        pd.DataFrame({"feature": feature_names, "importance": importances})
        .sort_values("importance", ascending=False)
        .reset_index(drop=True)
    )

    result = HousingPipelineResult(
        raw_rows=len(raw_df),
        labeled_rows=len(X),
        evaluations=evals,
        best_model=best_model,
        summary_table=summary_df,
        feature_importances=fi_df,
    )

    if save_outputs and output_dir is not None:
        out_path = Path(output_dir)
        fig_dir = out_path / "figures"
        fig_dir.mkdir(parents=True, exist_ok=True)
        _plot_model_comparison(summary_df, fig_dir / "model_comparison.png")
        _plot_actual_vs_predicted(y_test, best_model, fig_dir / "actual_vs_predicted_residuals.png")
        _plot_feature_importance(fi_df, fig_dir / "feature_importances.png")

        summary_df.to_csv(out_path / "model_benchmark.csv", index=False)
        fi_df.to_csv(out_path / "feature_importances.csv", index=False)
        payload = {
            "raw_rows": result.raw_rows,
            "labeled_rows": result.labeled_rows,
            "best_model": {
                "model_name": best_model.model_name,
                "r2": round(best_model.r2, 4),
                "mae": round(best_model.mae, 2),
                "rmse": round(best_model.rmse, 2),
                "mape_pct": round(best_model.mape_pct, 2),
            },
            "benchmarks": summary_rows,
        }
        (out_path / "metrics.json").write_text(json.dumps(payload, indent=2) + "\n")

    return result
