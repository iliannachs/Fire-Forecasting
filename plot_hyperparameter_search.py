"""Compare candidate training and stored validation scores in trial order.

Run: python plot_hyperparameter_search.py outputs/experiments/EXPERIMENT/cluster_0
Each candidate is refitted on the saved training table; annual training scores
and a PNG are saved in the supplied directory. Use --training-scores PATH to
plot previously calculated training scores without refitting. The test period
is not used.

Run with --parameter-figure to plot RMSE against each hyperparameter using the
existing hyperparameter_training_scores.csv; this mode never refits models.
"""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import r2_score
from xgboost import XGBRegressor

from exec.model.trainer import ModelTrainer


def training_scores(experiment_dir, candidates):
    with (experiment_dir / "settings_snapshot.json").open() as f:
        settings = json.load(f)["settings"]
    training = pd.read_csv(experiment_dir / "training_table_2000_2019.csv")
    years = set(settings["TRAIN_YEARS"])
    if set(training["year"].unique()) != years:
        raise ValueError("Saved training table years do not match the experiment settings")
    saved_model = XGBRegressor()
    saved_model.load_model(experiment_dir / "xgb_model.json")
    features = saved_model.get_booster().feature_names
    if not features or any(feature not in training for feature in features):
        raise ValueError("Saved model feature names are missing from the training table")
    if training[["year", "burned_area", *features]].isna().any().any():
        raise ValueError("Saved training table contains missing targets or predictor values")

    param_names = list(settings["PARAM_DISTRIBUTIONS"])
    missing = [name for name in param_names if name not in candidates]
    if missing:
        raise ValueError(f"Search CSV is missing hyperparameters: {', '.join(missing)}")
    trainer = ModelTrainer(SimpleNamespace(**settings), None)
    observed = training.groupby("year")["burned_area"].sum()
    scores = []
    for row in candidates.to_dict("records"):
        params = {name: row[name] for name in param_names}
        model = trainer.make_xgb(params)
        model.fit(training[features], training["burned_area"], verbose=False)
        predicted = np.clip(model.predict(training[features]), 0, None)
        annual = pd.Series(predicted, index=training.index).groupby(training["year"]).sum()
        scores.append({
            "candidate": row["candidate"],
            "training_annual_rmse": float(np.sqrt(np.mean((observed - annual) ** 2))),
            "training_annual_r2": float(r2_score(observed, annual)),
        })
        print(f"Refitted candidate {row['candidate']}/{len(candidates)}", flush=True)
    return pd.DataFrame(scores)


def best_training_progression(training, validation, direction):
    best = training.cummin() if direction == "min" else training.cummax()
    previous = best.shift()
    improved = training.lt(previous) if direction == "min" else training.gt(previous)
    improved.iloc[0] = True
    indices = pd.Series(np.arange(len(training))).where(improved.to_numpy()).ffill().astype(int)
    return best.to_numpy(), validation.iloc[indices.to_numpy()].to_numpy()


def load_scores(experiment_dir, training_scores_path=None):
    experiment_dir = Path(experiment_dir)
    csv_path = experiment_dir / "xgboost_hyperparameter_search.csv"
    data = pd.read_csv(csv_path)
    columns = ["candidate", "validation_annual_rmse", "mean_validation_annual_r2"]
    missing = [column for column in columns if column not in data]
    if missing:
        raise ValueError(f"{csv_path} is missing required columns: {', '.join(missing)}")
    if data.empty:
        raise ValueError(f"{csv_path} contains no candidates")
    for column in columns:
        data[column] = pd.to_numeric(data[column], errors="raise")
        if not np.isfinite(data[column]).all():
            raise ValueError(f"{csv_path} contains non-finite values in {column}")
    candidates = data["candidate"]
    if (candidates <= 0).any() or (candidates % 1 != 0).any() or candidates.duplicated().any():
        raise ValueError(f"{csv_path} has invalid or duplicate candidate numbers")
    data = data.sort_values("candidate").reset_index(drop=True)
    if training_scores_path is None:
        train = training_scores(experiment_dir, data)
        scores_path = experiment_dir / "hyperparameter_training_scores.csv"
        train.to_csv(scores_path, index=False)
        print(f"Saved {scores_path}")
    else:
        train = pd.read_csv(training_scores_path)
        required = ["candidate", "training_annual_rmse", "training_annual_r2"]
        missing = [column for column in required if column not in train]
        if missing:
            raise ValueError(f"{training_scores_path} is missing columns: {', '.join(missing)}")
        for column in required:
            train[column] = pd.to_numeric(train[column], errors="raise")
            if not np.isfinite(train[column]).all():
                raise ValueError(f"{training_scores_path} has non-finite values in {column}")
        if train["candidate"].duplicated().any() or set(train["candidate"]) != set(data["candidate"]):
            raise ValueError("Training scores must contain exactly the search candidate IDs")
    data = data.merge(train, on="candidate", validate="one_to_one", sort=False)
    return data


def plot_search(experiment_dir, training_scores_path=None):
    experiment_dir = Path(experiment_dir)
    data = load_scores(experiment_dir, training_scores_path)

    fig, axes = plt.subplots(2, 1, figsize=(10, 7), sharex=True, constrained_layout=True)
    try:
        metrics = [
            ("validation_annual_rmse", "training_annual_rmse", "Annual RMSE (ha)", "min"),
            ("mean_validation_annual_r2", "training_annual_r2", "Annual R²", "max"),
        ]
        for ax, (column, train_column, label, direction) in zip(axes, metrics):
            best, corresponding = best_training_progression(
                data[train_column], data[column], direction
            )
            ax.step(data["candidate"], best, where="post", color="tab:blue",
                    linewidth=2, label="Best training so far (in-sample)")
            ax.step(data["candidate"], corresponding, where="post", color="tab:red",
                    linewidth=2, label="Validation of best-training candidate")
            ax.set_ylabel(label)
            ax.grid(alpha=0.25)
            ax.legend()
        axes[-1].set_xlabel("Hyperparameter trial")
        fig.suptitle(
            f"Best training score and corresponding validation score\n"
            f"{experiment_dir.parent.name} / {experiment_dir.name}"
        )
        output = experiment_dir / "hyperparameter_search_scores.png"
        fig.savefig(output, dpi=200)
    finally:
        plt.close(fig)
    print(f"Saved {output}")
    return output


def plot_parameters(experiment_dir, training_scores_path=None):
    experiment_dir = Path(experiment_dir)
    scores_path = training_scores_path or experiment_dir / "hyperparameter_training_scores.csv"
    data = load_scores(experiment_dir, scores_path)
    with (experiment_dir / "settings_snapshot.json").open() as f:
        settings = json.load(f)["settings"]
    parameters = list(settings["PARAM_DISTRIBUTIONS"])
    if not parameters:
        raise ValueError("The experiment settings contain no hyperparameters")
    for name in parameters:
        if name not in data:
            raise ValueError(f"Search CSV is missing hyperparameter {name}")
        data[name] = pd.to_numeric(data[name], errors="raise")
        if not np.isfinite(data[name]).all():
            raise ValueError(f"Hyperparameter {name} has non-finite values")

    with (experiment_dir / "best_params.json").open() as f:
        best = json.load(f)
    if set(best["params"]) != set(parameters):
        raise ValueError("Selected hyperparameters do not match the saved experiment settings")
    selected = data
    for name in parameters:
        selected = selected.loc[np.isclose(selected[name], best["params"][name], rtol=1e-12, atol=0)]
    if selected.empty:
        raise ValueError("Selected hyperparameters are not present in the search CSV")
    for score in ("training_annual_rmse", "validation_annual_rmse"):
        if not np.allclose(selected[score], selected[score].iloc[0], rtol=1e-10, atol=0):
            raise ValueError(f"Repeated selected hyperparameters have different {score} values")
    if not np.isclose(selected["selection_score"].iloc[0], best["best_selection_score"],
                      rtol=1e-10, atol=0):
        raise ValueError("Selected candidate score does not match best_params.json")
    selected = selected.iloc[0]

    years = sorted(settings["TRAIN_YEARS"])
    train_period = f"{years[0]}-{years[-1]}"
    scheme = settings.get("TUNING_SCHEME", "original")
    if scheme == "yearly_forward":
        valid_years = [year for year in years if year >= settings["TUNING_FIRST_VALIDATION_YEAR"]]
        if not valid_years:
            raise ValueError("No validation years found in the saved experiment settings")
        validation = f"Validation ({valid_years[0]}-{valid_years[-1]}, yearly-forward)"
    else:
        validation = f"Validation ({scheme} folds)"

    columns = min(2, len(parameters))
    rows = (len(parameters) + columns - 1) // columns
    fig, axes = plt.subplots(rows, columns, figsize=(6 * columns, 6 * rows),
                             squeeze=False, sharey=True)
    try:
        for ax, name in zip(axes.flat, parameters):
            medians = data.groupby(name, sort=True)[
                ["training_annual_rmse", "validation_annual_rmse"]
            ].median()
            for score, color, label in [
                ("training_annual_rmse", "tab:blue", f"Training ({train_period}, in-sample)"),
                ("validation_annual_rmse", "tab:red", validation),
            ]:
                ax.scatter(data[name], data[score], color=color, alpha=0.25, s=14)
                ax.plot(medians.index, medians[score], color=color, marker="o",
                        linewidth=2, label=f"{label}: median")
            ax.scatter(selected[name], selected["training_annual_rmse"], marker="*",
                       s=180, facecolors="white", edgecolors="black", linewidths=1.5,
                       zorder=5, label="Selected candidate: training")
            ax.scatter(selected[name], selected["validation_annual_rmse"], marker="*",
                       s=180, color="black", zorder=5, label="Selected candidate: validation")
            ax.set_xlabel(name)
            ax.set_ylabel("Annual RMSE (ha)")
            ax.set_title(f"{name} (n={len(data)} trials)")
            ax.grid(alpha=0.25)
        for ax in list(axes.flat)[len(parameters):]:
            ax.set_visible(False)
        handles, labels = axes.flat[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="upper center", ncol=2, frameon=False,
                   bbox_to_anchor=(0.5, 0.96))
        fig.suptitle("Training and validation RMSE by hyperparameter", fontsize=15, y=0.995)
        fig.text(0.5, 0.015,
                 "Points: individual trials; lines: medians at each value. "
                 "Other hyperparameters vary; these are not controlled effects.",
                 ha="center", fontsize=9)
        fig.tight_layout(rect=(0, 0.04, 1, 0.92))
        output = experiment_dir / "hyperparameter_rmse_by_parameter.png"
        fig.savefig(output, dpi=200)
    finally:
        plt.close(fig)
    print(f"Saved {output}")
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment_dir", type=Path, help="Experiment's cluster directory")
    parser.add_argument("--training-scores", type=Path,
                        help="Previously saved hyperparameter_training_scores.csv")
    parser.add_argument("--parameter-figure", action="store_true",
                        help="Plot stored RMSE by parameter without refitting")
    args = parser.parse_args()
    if args.parameter_figure:
        plot_parameters(args.experiment_dir, args.training_scores)
    else:
        plot_search(args.experiment_dir, args.training_scores)


if __name__ == "__main__":
    main()
