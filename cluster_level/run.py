"""Fit annual cluster-total burned area using saved baseline pixel tables."""
import hashlib
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
import xgboost
from sklearn.metrics import r2_score
from sklearn.model_selection import ParameterSampler
from xgboost import XGBRegressor


HERE = Path(__file__).resolve().parent


def cluster_table(frame, features, years, cluster):
    required = ["year", "lat", "lon", "cluster", "burned_area", *features]
    missing = set(required) - set(frame.columns)
    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")
    frame = frame[required].copy()
    if frame.empty or not np.isfinite(frame.to_numpy(dtype=float)).all():
        raise ValueError("Pixel table is empty or contains non-finite values.")
    if set(frame["year"]) != set(years):
        raise ValueError("Pixel table years do not match the saved experiment settings.")
    if set(frame["cluster"]) != {cluster}:
        raise ValueError("Pixel table contains unexpected clusters.")
    if frame.duplicated(["year", "lat", "lon"]).any():
        raise ValueError("Duplicate pixel-year rows found.")

    reference = None
    for year, group in frame.groupby("year", sort=True):
        cells = set(zip(group["lat"], group["lon"]))
        if reference is None:
            reference = cells
        elif cells != reference:
            raise ValueError(f"Cluster pixel mask differs in {year}.")

    annual = frame.groupby("year", as_index=False).agg(
        {"burned_area": "sum", **{feature: "mean" for feature in features}}
    )
    return annual, reference


def make_model(params, seed):
    return XGBRegressor(
        objective="reg:squarederror", eval_metric="rmse", tree_method="hist",
        random_state=seed, n_jobs=1, verbosity=0, **params,
    )


def predict(model, frame, features):
    return np.clip(model.predict(frame[features]), 0, None)


def score(observed, predicted):
    return {
        "r2": float(r2_score(observed, predicted)),
        "rmse_ha": float(np.sqrt(np.mean((observed - predicted) ** 2))),
    }


def tune(train, features, settings, n_candidates):
    first_year = settings["TUNING_FIRST_VALIDATION_YEAR"]
    years = sorted(train["year"])
    validation_years = [year for year in years if year >= first_year]
    if len(validation_years) < 2:
        raise ValueError("Forward validation requires at least two validation years.")
    candidates = ParameterSampler(
        settings["PARAM_DISTRIBUTIONS"], n_iter=n_candidates,
        random_state=settings["RANDOM_STATE"],
    )
    results, best_predictions = [], None
    best_score = -np.inf
    for index, params in enumerate(candidates, 1):
        predictions = []
        for year in validation_years:
            fit = train[train["year"] < year]
            valid = train[train["year"] == year]
            if fit.empty or len(valid) != 1:
                raise ValueError(f"Invalid forward-validation fold for {year}.")
            model = make_model(params, settings["RANDOM_STATE"])
            model.fit(fit[features], fit["burned_area"], verbose=False)
            predictions.append({
                "year": year,
                "observed": float(valid["burned_area"].iloc[0]),
                "predicted": float(predict(model, valid, features)[0]),
                "training_mean": float(fit["burned_area"].mean()),
            })
        folds = pd.DataFrame(predictions)
        result = score(folds["observed"], folds["predicted"])
        baseline_sse = float(((folds["observed"] - folds["training_mean"]) ** 2).sum())
        if baseline_sse == 0:
            raise ValueError("Forward-validation baseline has zero squared error.")
        skill = 1 - float(((folds["observed"] - folds["predicted"]) ** 2).sum()) / baseline_sse
        if not np.isfinite(result["r2"]) or not np.isfinite(skill):
            raise ValueError("Non-finite forward-validation score.")
        results.append({
            "candidate": index, "annual_r2": result["r2"],
            "annual_rmse_ha": result["rmse_ha"], "skill_vs_training_mean": skill,
            **params,
        })
        print(f"Candidate {index}/{n_candidates}: annual R2={result['r2']:.5f}", flush=True)
        if result["r2"] > best_score:
            best_score = result["r2"]
            best_params = params
            best_predictions = folds

    if best_predictions is None:
        raise ValueError("No hyperparameter candidates were evaluated.")
    return best_params, best_predictions, pd.DataFrame(results).sort_values(
        "annual_r2", ascending=False, kind="stable"
    )


def plot_comparison(annual, predictions, output):
    fig, ax = plt.subplots(figsize=(11, 5))
    observed_color = "tab:blue"
    ax.plot(annual["year"], annual["burned_area"], "-o", color=observed_color,
            label="Observed", markersize=4)
    historical = predictions[predictions["period"] != "target"]
    target_row = predictions[predictions["period"] == "target"].iloc[0]
    target_year = int(target_row["year"])
    for column, label, color in [
        ("cluster_prediction", "Cluster model", "tab:orange"),
        ("pixel_prediction", "Pixel model", "tab:green"),
    ]:
        ax.plot(historical["year"], historical[column], "-o",
                color=color, label=label, markersize=4)
        ax.scatter(target_year, target_row[column], marker="D", s=45, color=color, zorder=3)
        ax.annotate(f"{label}: {target_row[column]:,.0f} ha",
                    (target_year, target_row[column]), xytext=(8, 0),
                    textcoords="offset points", color=color, va="center", fontsize=8)
    ax.annotate(f"Observed: {target_row['burned_area']:,.0f} ha",
                (target_year, target_row["burned_area"]), xytext=(8, 0),
                textcoords="offset points", color=observed_color, va="center", fontsize=8)
    test = predictions[predictions["period"] == "test"]["year"]
    ax.axvspan(test.min() - 0.5, test.max() + 0.5, color="lightblue", alpha=0.25)
    ax.axvspan(target_year - 0.5, target_year + 0.5, color="grey", alpha=0.15)
    cluster_r2 = r2_score(predictions["burned_area"], predictions["cluster_prediction"])
    pixel_r2 = r2_score(predictions["burned_area"], predictions["pixel_prediction"])
    first_year = int(predictions["year"].min())
    ax.set(xlabel="Year", ylabel="Cluster burned area (ha)",
           title=f"Annual cluster totals: test shaded, {target_year} diamonds = final refit\n"
                 f"Overall R² ({first_year}–{target_year}): cluster {cluster_r2:.3f} | "
                 f"pixel {pixel_r2:.3f} (includes in-sample years)")
    ax.set_xlim(right=target_year + 3)
    ax.set_ylim(bottom=0)
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(output, dpi=200)
    plt.close(fig)


def main():
    config = json.loads((HERE / "settings.json").read_text())
    source = (HERE / config["source"]).resolve()
    output = (HERE / config["output"]).resolve()
    if not output.is_relative_to(HERE) or output == HERE:
        raise ValueError("Output must be a subdirectory of cluster_level.")
    if output.exists():
        raise FileExistsError(f"Output already exists: {output}; choose a new output directory.")
    files = {
        "settings": source / "settings_snapshot.json",
        "metrics": source / "metrics.csv",
        "train": source / "training_table_2000_2019.csv",
        "test": source / "test_table_2020_2024.csv",
        "target": source / "evaluation_2025.csv",
        "refit": source / "final_refit_evaluation_2025.csv",
    }
    input_hashes = {name: hashlib.sha256(path.read_bytes()).hexdigest()
                    for name, path in files.items()}
    settings = json.loads(files["settings"].read_text())["settings"]
    if settings["TUNING_SCHEME"] != "yearly_forward" or settings["TUNING_METRIC"] != "annual_r2":
        raise ValueError("Source must use yearly-forward tuning with annual R2.")
    pixel_metrics = pd.read_csv(files["metrics"]).iloc[0]
    features = pixel_metrics["features"].split(", ")
    if len(features) != len(set(features)):
        raise ValueError("Duplicate feature names in source metrics.")
    frames = {name: pd.read_csv(files[name]) for name in ("train", "test", "target", "refit")}
    years = settings["TRAIN_YEARS"] + settings["TEST_YEARS"] + [settings["EVALUATION_YEAR"]]
    if len(set(years)) != len(years):
        raise ValueError("Training, test and target years must not overlap.")
    if not (max(settings["TRAIN_YEARS"]) < min(settings["TEST_YEARS"])
            and max(settings["TEST_YEARS"]) < settings["EVALUATION_YEAR"]):
        raise ValueError("Training, test and target periods must be chronological.")
    for name, expected in (
        ("train", settings["TRAIN_YEARS"]), ("test", settings["TEST_YEARS"]),
        ("target", [settings["EVALUATION_YEAR"]]), ("refit", [settings["EVALUATION_YEAR"]]),
    ):
        if set(frames[name]["year"]) != set(expected):
            raise ValueError(f"Unexpected years in {name} table.")
    frame = pd.concat([frames[name] for name in ("train", "test", "target")], ignore_index=True)
    annual, cells = cluster_table(frame, features, years, settings["CLUSTER_TO_MODEL"])
    _, refit_cells = cluster_table(
        frames["refit"], features, [settings["EVALUATION_YEAR"]], settings["CLUSTER_TO_MODEL"]
    )
    if refit_cells != cells:
        raise ValueError("Refit evaluation pixel mask differs from the original tables.")
    target = frames["target"].sort_values(["lat", "lon"])
    refit = frames["refit"].sort_values(["lat", "lon"])
    if not np.allclose(target["burned_area"], refit["burned_area"], rtol=0, atol=1e-8):
        raise ValueError("Refit and original target observations differ.")

    train = annual[annual["year"].isin(settings["TRAIN_YEARS"])].copy()
    test = annual[annual["year"].isin(settings["TEST_YEARS"])].copy()
    target = annual[annual["year"] == settings["EVALUATION_YEAR"]].copy()
    best_params, folds, search = tune(train, features, settings, config["n_parameter_candidates"])
    model = make_model(best_params, settings["RANDOM_STATE"])
    model.fit(train[features], train["burned_area"], verbose=False)
    final_model = make_model(best_params, settings["RANDOM_STATE"])
    final_training = pd.concat([train, test], ignore_index=True)
    final_model.fit(final_training[features], final_training["burned_area"], verbose=False)

    historical = pd.concat([train, test], ignore_index=True)
    predictions = annual[["year", "burned_area"]].copy()
    predictions["period"] = np.where(
        predictions["year"].isin(settings["TRAIN_YEARS"]), "train",
        np.where(predictions["year"].isin(settings["TEST_YEARS"]), "test", "target"),
    )
    predictions["cluster_prediction"] = np.concatenate([
        predict(model, historical, features), predict(final_model, target, features),
    ])
    pixel_historical = pd.concat([frames["train"], frames["test"]]).groupby("year")["predicted"].sum()
    pixel_target = frames["refit"].groupby("year")["predicted"].sum()
    predictions["pixel_prediction"] = predictions["year"].map(pd.concat([pixel_historical, pixel_target]))
    if predictions[["cluster_prediction", "pixel_prediction"]].isna().any().any():
        raise ValueError("Missing annual predictions.")

    summary = {}
    for period in ("train", "test"):
        part = predictions[predictions["period"] == period]
        summary[period] = {
            "cluster_model": score(part["burned_area"], part["cluster_prediction"]),
            "pixel_model": score(part["burned_area"], part["pixel_prediction"]),
        }
    target_row = predictions[predictions["period"] == "target"].iloc[0]
    summary["target"] = {
        "year": int(target_row["year"]), "observed_ha": float(target_row["burned_area"]),
        "cluster_prediction_ha": float(target_row["cluster_prediction"]),
        "pixel_prediction_ha": float(target_row["pixel_prediction"]),
    }
    summary["forward_validation"] = {
        "cluster_model": score(folds["observed"], folds["predicted"]),
        "cluster_skill_vs_training_mean": float(search.iloc[0]["skill_vs_training_mean"]),
        "pixel_model_r2": float(pixel_metrics["best_mean_validation_annual_r2"]),
        "pixel_model_rmse_ha": float(pixel_metrics["best_validation_annual_rmse"]),
        "pixel_model_skill_vs_training_mean": float(pixel_metrics["best_pooled_validation_skill_vs_mean"]),
    }
    provenance = {
        "source": str(source), "input_sha256": input_hashes,
        "config": config, "source_settings": settings, "features": features,
        "n_cluster_pixels": len(cells),
        "versions": {"numpy": np.__version__, "pandas": pd.__version__,
                     "sklearn": sklearn.__version__, "xgboost": xgboost.__version__},
        "best_params": best_params,
    }

    if any(hashlib.sha256(path.read_bytes()).hexdigest() != input_hashes[name]
           for name, path in files.items()):
        raise RuntimeError("Source files changed during the run; results were not saved.")
    output.mkdir(parents=True, exist_ok=False)
    annual.to_csv(output / "cluster_year_data.csv", index=False)
    folds.to_csv(output / "forward_validation.csv", index=False)
    search.to_csv(output / "hyperparameter_search.csv", index=False)
    predictions.to_csv(output / "annual_predictions.csv", index=False)
    (output / "metrics.json").write_text(json.dumps(summary, indent=2) + "\n")
    (output / "provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")
    model.save_model(str(output / "training_model.json"))
    final_model.save_model(str(output / "final_refit_model.json"))
    plot_comparison(annual, predictions, output / "comparison.png")
    print(json.dumps(summary, indent=2))
    print(f"Saved results to {output}")


if __name__ == "__main__":
    main()
