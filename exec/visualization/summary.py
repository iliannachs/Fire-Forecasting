"""Combined reconstruction, scores and SHAP plots for a saved experiment."""
import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import mean_squared_error, r2_score


def _one_table(directory, pattern):
    paths = sorted(directory.glob(pattern))
    if len(paths) != 1:
        raise ValueError(f"Expected one {pattern} in {directory}, found {len(paths)}.")
    return pd.read_csv(paths[0])


def _check_table(frame, label, expected_years):
    required = {"year", "burned_area", "predicted"}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"{label} table is missing columns: {sorted(missing)}.")
    if frame.empty:
        raise ValueError(f"{label} table is empty.")
    values = frame[["year", "burned_area", "predicted"]].to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise ValueError(f"{label} table contains non-finite values.")
    unexpected = set(frame["year"]) - set(expected_years)
    if unexpected:
        raise ValueError(f"{label} table has unexpected years: {sorted(unexpected)}.")


def load_results(directory):
    """Load the historical predictions and, when available, the final refit."""
    directory = Path(directory)
    with (directory / "settings_snapshot.json").open() as f:
        settings = json.load(f)["settings"]

    train = _one_table(directory, "training_table_*.csv")
    test = _one_table(directory, "test_table_*.csv")
    evaluation_year = settings["EVALUATION_YEAR"]
    refit_path = directory / f"final_refit_evaluation_{evaluation_year}.csv"
    if refit_path.exists():
        evaluation = pd.read_csv(refit_path)
        target_model = "final refit (train + test)"
    else:
        evaluation = _one_table(directory, "evaluation_*.csv")
        target_model = "training model (no final refit)"
        print(f"No final refit predictions found in {directory}; using training-model evaluation.")

    _check_table(train, "Training", settings["TRAIN_YEARS"])
    _check_table(test, "Test", settings["TEST_YEARS"])
    _check_table(evaluation, "Evaluation", [evaluation_year])
    return settings, train, test, evaluation, target_model


def scores(frame):
    """Pixel and annual-total scores for the rows in a prediction table."""
    observed, predicted = frame["burned_area"], frame["predicted"]
    annual = frame.groupby("year")[["burned_area", "predicted"]].sum()
    return {
        "pixel_r2": r2_score(observed, predicted) if len(frame) > 1 else np.nan,
        "pixel_rmse": np.sqrt(mean_squared_error(observed, predicted)),
        "annual_r2": (
            r2_score(annual["burned_area"], annual["predicted"])
            if len(annual) > 1 else np.nan
        ),
    }


def _period_label(frame):
    years = sorted(frame["year"].unique())
    return f"{years[0]}-{years[-1]}\n({len(years)} years)"


def create_summary(directory):
    """Write experiment_summary.png using the experiment's saved outputs."""
    directory = Path(directory)
    settings, train, test, evaluation, target_model = load_results(directory)
    shap_paths = [
        directory / "shap_summary_beeswarm.png",
        directory / "shap_importance_bar.png",
    ]
    for path in shap_paths:
        if not path.is_file():
            raise FileNotFoundError(f"SHAP figure not found: {path}")

    all_years = pd.concat([train, test, evaluation], ignore_index=True)
    annual = all_years.groupby("year")[["burned_area", "predicted"]].sum()
    historical = pd.concat([train, test], ignore_index=True).groupby("year")["predicted"].sum()
    target_year = settings["EVALUATION_YEAR"]
    train_scores, test_scores, eval_scores = map(scores, (train, test, evaluation))
    observed_total = evaluation["burned_area"].sum()
    predicted_total = evaluation["predicted"].sum()
    error_pct = (
        f"{100 * (predicted_total - observed_total) / observed_total:+.1f}%"
        if observed_total != 0 else "n/a (observed = 0)"
    )

    fig, axes = plt.subplots(2, 2, figsize=(18, 12), layout="constrained")
    try:
        ax = axes[0, 0]
        ax.axvspan(min(test["year"]) - 0.5, max(test["year"]) + 0.5,
                   color="#dce8f5", label="Test period")
        ax.axvspan(target_year - 0.5, target_year + 0.5,
                   color="#b8d3ec", label="Target year")
        ax.plot(annual.index, annual["burned_area"], "-o", color="#1f77b4",
                markersize=4, label="Observed")
        ax.plot(historical.index, historical, "-s", color="#ff7f0e",
                markersize=4, label="Predicted: training model")
        ax.scatter([target_year], [predicted_total], color="#c44e52", marker="D",
                   s=55, zorder=5, label=f"Target: {target_model}")
        ax.set_title("Annual cluster burned area")
        ax.set_xlabel("Year")
        ax.set_ylabel("Burned area (ha)")
        ax.set_ylim(bottom=0)
        ax.grid(True, linestyle="--", alpha=0.3)
        ax.legend(fontsize=8, loc="best")

        ax = axes[0, 1]
        ax.axis("off")
        ax.set_title("Scores by period", pad=10)
        cells = [
            ["Annual total R²", f"{train_scores['annual_r2']:.3f}",
             f"{test_scores['annual_r2']:.3f}", "n/a: one year"],
            ["Pixel R²", f"{train_scores['pixel_r2']:.3f}",
             f"{test_scores['pixel_r2']:.3f}", f"{eval_scores['pixel_r2']:.3f}"],
            ["Pixel RMSE (ha)", f"{train_scores['pixel_rmse']:,.0f}",
             f"{test_scores['pixel_rmse']:,.0f}", f"{eval_scores['pixel_rmse']:,.0f}"],
            ["Observed total (ha)", "-", "-", f"{observed_total:,.0f}"],
            ["Predicted total (ha)", "-", "-", f"{predicted_total:,.0f}"],
            ["Total error", "-", "-", error_pct],
        ]
        table = ax.table(
            cellText=cells,
            colLabels=["Metric", f"Training\n{_period_label(train)}",
                       f"Testing\n{_period_label(test)}", f"Target\n{target_year}"],
            cellLoc="center", loc="center",
            colWidths=[0.35, 0.21, 0.21, 0.23],
        )
        table.auto_set_font_size(False)
        table.set_fontsize(9)
        table.scale(1, 2.2)
        ax.text(0.5, 0.05, f"Target: {target_model}\n"
                "Training scores are in-sample; test scores are held-out.",
                ha="center", va="bottom", transform=ax.transAxes, fontsize=9)

        for ax, path in zip(axes[1], shap_paths):
            ax.imshow(plt.imread(path))
            ax.axis("off")

        fig.suptitle(
            f"{settings['EXPERIMENT_NAME']} | cluster {settings['CLUSTER_TO_MODEL']}\n"
            "SHAP: training model evaluated on test years",
            fontsize=15,
        )
        output = directory / "experiment_summary.png"
        fig.savefig(output, dpi=200)
    finally:
        plt.close(fig)
    print(f"Saved combined figure: {output}")
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment_dir", type=Path, help="Experiment's cluster directory")
    args = parser.parse_args()
    create_summary(args.experiment_dir)


if __name__ == "__main__":
    main()
