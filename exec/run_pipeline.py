"""
Entry point of the pipeline. Run from anywhere with:

    python exec/run_pipeline.py                 # uses settings.py
    python exec/run_pipeline.py settings_sib4   # uses settings_sib4.py

All configuration is read from the chosen settings file in the project root
(default: settings.py). Paths and values are defined only in that file.

Stages: read data -> preprocess -> train (or load) model -> predict ->
evaluate -> save tables and figures; optional data diagnostics, SHAP analysis,
and SEAS5 seasonal forecasting.
"""
import sys
from pathlib import Path

# Make the project root (settings.py, exec/) importable independent of the working directory.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import importlib  # noqa: E402

# Optional first argument: name of the settings module (without .py).
settings = importlib.import_module(sys.argv[1] if len(sys.argv) > 1 else "settings")

from exec.cache import DiskCache  # noqa: E402
from exec.data.reader import DataReader  # noqa: E402
from exec.evaluation.evaluator import Evaluator  # noqa: E402
from exec.evaluation.explainer import Explainer  # noqa: E402
from exec.experiment import Experiment  # noqa: E402
from exec.model.predictor import Predictor  # noqa: E402
from exec.model.predictor_selector import PredictorSelector  # noqa: E402
from exec.model.trainer import ModelTrainer  # noqa: E402
from exec.preprocessing.preprocessor import Preprocessor  # noqa: E402
from exec.visualization.plotter import Plotter  # noqa: E402
from exec.visualization.summary import create_summary  # noqa: E402
from exec.visualization.visualizer import DataVisualizer  # noqa: E402


def main():
    experiment = Experiment(settings)
    print(f"Experiment: {settings.EXPERIMENT_NAME}  ->  {experiment.dir}")

    enabled = getattr(settings, "VARIABLE_SELECTOR", False)
    if not isinstance(enabled, bool):
        raise ValueError("VARIABLE_SELECTOR must be a boolean.")
    has_selection = (
        Path(experiment.path("predictor_selection.json")).exists()
        or Path(experiment.path("predictor_selection_running.json")).exists()
    )
    selection_active = enabled or has_selection
    trainer = ModelTrainer(settings, experiment)
    selector = PredictorSelector(settings, experiment, trainer) if selection_active else None
    if selection_active and not getattr(settings, "SELECTOR_COMMON_CASES", False):
        raise ValueError("Predictor selection requires SELECTOR_COMMON_CASES=True.")
    if selection_active and settings.RUN_SEAS5_FORECAST:
        raise ValueError(
            "SEAS5 forecasts for selected candidate pools are not yet supported: "
            "daily predictors and common-case forecast masks need matching inputs. "
            "Set RUN_SEAS5_FORECAST=False for this selection experiment."
        )

    cache = DiskCache(settings.CACHE_DIR, overwrite=settings.OVERWRITE_CACHE)

    # 1.-2. Read and preprocess (burned area grid, clusters, predictors, pixel tables)
    reader = DataReader(settings)
    preprocessor = Preprocessor(settings, reader, cache)
    predictors = preprocessor.prepare_fields()
    if getattr(settings, "RUN_DATA_DIAGNOSTICS", False):
        fields, metadata = preprocessor.diagnostic_fields(predictors)
        DataVisualizer(settings, experiment.dir, fields, preprocessor.cluster, metadata).run()
    df_train, df_test, df_eval, feature_cols = preprocessor.prepare_tables(
        predictors,
        coverage_path=experiment.path("selection_coverage.csv") if selection_active else None,
    )

    # 3. Hyperparameter tuning + model for independent test-period evaluation
    selection = None
    if selector is not None:
        selection = selector.load(feature_cols)
        if selection is None:
            if not enabled:
                raise RuntimeError("Predictor selection was expected but no saved result was found.")
            if Path(experiment.path("xgb_model.json")).exists():
                raise RuntimeError("A model already exists; use a new experiment for selection.")
            meteo = list(settings.ERA5_PREDICTORS)
            from exec.preprocessing.daily_era5_predictors import feature_names

            daily_names = feature_names(settings.DAILY_ERA5_SETTINGS)
            daily_subset = getattr(settings, "DAILY_ERA5_FEATURES", None)
            if daily_subset is not None:
                unknown = sorted(set(daily_subset) - set(daily_names))
                if unknown:
                    raise ValueError(f"Unknown DAILY_ERA5_FEATURES: {unknown}")
                if len(daily_subset) != len(set(daily_subset)):
                    raise ValueError("DAILY_ERA5_FEATURES contains duplicate names.")
                daily_names = list(daily_subset)
            meteo += daily_names
            sib4 = list(settings.SIB4_PREDICTORS_BY_CLUSTER[settings.CLUSTER_TO_MODEL]) \
                if settings.USE_SIB4 else []
            if meteo + sib4 != feature_cols:
                raise ValueError("Prepared predictor order does not match the candidate pools.")
            selection = selector.select(df_train, meteo, sib4)
        feature_cols = selection["features"]
        print("Selected predictors:", feature_cols)
    model, best_result = trainer.train(
        df_train, feature_cols,
        selected_result=selection["best_result"] if selection is not None else None,
    )

    # 4. Predictions for training, test and evaluation years
    predictor = Predictor(model, feature_cols)
    df_train = predictor.predict(df_train)
    df_test = predictor.predict(df_test)
    df_eval = predictor.predict(df_eval)

    # 5. Evaluation
    evaluator = Evaluator(settings)
    metrics_df = evaluator.metrics(df_train, df_test, df_eval, feature_cols, best_result)
    metrics_df.to_csv(experiment.path("metrics.csv"), index=False)
    print("\nFINAL METRICS")
    print(metrics_df.T)

    fi = evaluator.feature_importance(model, feature_cols)
    fi.to_csv(experiment.path("feature_importance.csv"), index=False)

    perm_df = evaluator.permutation_importance(model, df_test, feature_cols)
    perm_df.to_csv(experiment.path("permutation_importance_test.csv"), index=False)

    # 6. Prediction tables
    df_train.to_csv(experiment.path("training_table_2000_2019.csv"), index=False)
    df_test.to_csv(experiment.path("test_table_2020_2024.csv"), index=False)
    df_eval.to_csv(experiment.path("evaluation_2025.csv"), index=False)

    # Refit with the selected parameters on all pre-evaluation train and test years.
    final_model = trainer.final_refit(df_train, df_test, feature_cols, best_result)
    final_eval = Predictor(final_model, feature_cols).predict(df_eval)
    final_eval.to_csv(
        experiment.path(f"final_refit_evaluation_{settings.EVALUATION_YEAR}.csv"),
        index=False,
    )
    print(
        f"Final refit {settings.EVALUATION_YEAR} predicted total: "
        f"{final_eval['predicted'].sum():.2f} ha"
    )

    # 7. Figures
    plotter = Plotter(settings, experiment)
    plotter.feature_importance(fi)
    plotter.permutation_importance(perm_df)
    annual_totals = evaluator.annual_totals(df_train, df_test, df_eval)
    plotter.annual_reconstruction(annual_totals)

    # 8. SHAP analysis on the test years (optional)
    if getattr(settings, "RUN_SHAP", False):
        Explainer(settings, experiment).run(model, df_test, feature_cols)
        create_summary(experiment.dir)
    else:
        print("Combined figure not updated: RUN_SHAP is False.")

    # 9. SEAS5 seasonal forecast with the trained model (optional).
    if getattr(settings, "RUN_SEAS5_FORECAST", False):
        from exec.forecast.forecaster import SeasonalForecaster

        SeasonalForecaster(settings, preprocessor, experiment, cache).run(
            model, feature_cols, annual_totals, evaluation_predictions=df_eval
        )

    print("\nDone.")
    print("Output directory:", experiment.dir)


if __name__ == "__main__":
    main()
