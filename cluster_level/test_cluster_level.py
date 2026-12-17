import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
from matplotlib.colors import to_rgba

from cluster_level.run import cluster_table, main, plot_comparison, plt, tune


class ClusterLevelTests(unittest.TestCase):
    def test_plot_labels_target_values_and_mixed_period_scores(self):
        predictions = pd.DataFrame({
            "year": [2001, 2002, 2003],
            "period": ["train", "test", "target"],
            "burned_area": [10.0, 20.0, 30.0],
            "cluster_prediction": [12.0, 21.0, 28.0],
            "pixel_prediction": [8.0, 18.0, 24.0],
        })
        with tempfile.TemporaryDirectory() as directory:
            with patch("cluster_level.run.plt.close"):
                plot_comparison(predictions, predictions, Path(directory) / "plot.png")
                fig = plt.gcf()
            try:
                ax = fig.axes[0]
                self.assertIn("cluster 0.955 | pixel 0.780", ax.get_title())
                self.assertIn("includes in-sample years", ax.get_title())
                self.assertEqual(
                    {text.get_text() for text in ax.texts},
                    {"Observed: 30 ha", "Cluster model: 28 ha", "Pixel model: 24 ha"},
                )
                np.testing.assert_allclose(ax.collections[0].get_facecolors()[0],
                                           to_rgba(ax.lines[1].get_color()))
                np.testing.assert_allclose(ax.collections[1].get_facecolors()[0],
                                           to_rgba(ax.lines[2].get_color()))
            finally:
                plt.close(fig)

    def test_aggregation_sums_target_and_means_predictors(self):
        frame = pd.DataFrame([
            (2001, 1, 1, 0, 10.0, 2.0),
            (2001, 1, 2, 0, 20.0, 4.0),
            (2002, 1, 1, 0, 40.0, 6.0),
            (2002, 1, 2, 0, 80.0, 8.0),
        ], columns=["year", "lat", "lon", "cluster", "burned_area", "feature"])
        annual, cells = cluster_table(frame, ["feature"], [2001, 2002], 0)
        self.assertEqual(annual["burned_area"].tolist(), [30.0, 120.0])
        self.assertEqual(annual["feature"].tolist(), [3.0, 7.0])
        self.assertEqual(len(cells), 2)

    def test_incomplete_or_duplicate_pixel_year_is_rejected(self):
        frame = pd.DataFrame([
            (2001, 1, 1, 0, 10.0, 2.0),
            (2001, 1, 2, 0, 20.0, 4.0),
            (2002, 1, 1, 0, 40.0, 6.0),
        ], columns=["year", "lat", "lon", "cluster", "burned_area", "feature"])
        with self.assertRaisesRegex(ValueError, "mask differs"):
            cluster_table(frame, ["feature"], [2001, 2002], 0)
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            cluster_table(pd.concat([frame, frame.iloc[[0]]]), ["feature"], [2001, 2002], 0)

    def test_tuning_uses_forward_folds_and_prior_training_mean(self):
        train = pd.DataFrame({
            "year": [2001, 2002, 2003, 2004],
            "burned_area": [10.0, 40.0, 20.0, 80.0],
            "feature": [0.0, 1.0, 2.0, 3.0],
        })
        settings = {
            "TUNING_FIRST_VALIDATION_YEAR": 2003,
            "RANDOM_STATE": 42,
            "PARAM_DISTRIBUTIONS": {"n_estimators": [2, 3], "max_depth": [1]},
        }
        best, folds, results = tune(train, ["feature"], settings, 2)
        self.assertEqual(folds["year"].tolist(), [2003, 2004])
        np.testing.assert_allclose(folds["training_mean"], [25.0, 70.0 / 3.0])
        self.assertEqual(len(results), 2)
        self.assertEqual(best["n_estimators"], results.iloc[0]["n_estimators"])

    def test_complete_run_keeps_inputs_and_writes_annual_results(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "source"
            source.mkdir()
            settings = {
                "TRAIN_YEARS": [2001, 2002, 2003, 2004],
                "TEST_YEARS": [2005, 2006],
                "EVALUATION_YEAR": 2007,
                "CLUSTER_TO_MODEL": 0,
                "TUNING_SCHEME": "yearly_forward",
                "TUNING_METRIC": "annual_r2",
                "TUNING_FIRST_VALIDATION_YEAR": 2003,
                "RANDOM_STATE": 42,
                "PARAM_DISTRIBUTIONS": {"n_estimators": [2, 3], "max_depth": [1]},
            }
            (root / "settings.json").write_text(json.dumps({
                "source": "source", "output": "results", "n_parameter_candidates": 2,
            }))
            (source / "settings_snapshot.json").write_text(json.dumps({"settings": settings}))
            pd.DataFrame([{
                "features": "feature", "best_mean_validation_annual_r2": 0.1,
                "best_validation_annual_rmse": 5.0,
                "best_pooled_validation_skill_vs_mean": 0.2,
            }]).to_csv(source / "metrics.csv", index=False)
            data = pd.DataFrame([
                {"year": year, "lat": 1, "lon": pixel, "cluster": 0,
                 "burned_area": float((year - 2000) ** 2 + pixel),
                 "feature": float(year - 2000 + pixel), "predicted": float(year - 2000)}
                for year in range(2001, 2008) for pixel in (1, 2)
            ])
            for name, years in [
                ("training_table_2000_2019.csv", settings["TRAIN_YEARS"]),
                ("test_table_2020_2024.csv", settings["TEST_YEARS"]),
                ("evaluation_2025.csv", [2007]),
                ("final_refit_evaluation_2025.csv", [2007]),
            ]:
                data[data["year"].isin(years)].to_csv(source / name, index=False)
            original = {p.name: p.read_bytes() for p in source.iterdir()}
            with patch("cluster_level.run.HERE", root):
                main()
                with self.assertRaises(FileExistsError):
                    main()
            self.assertEqual(original, {p.name: p.read_bytes() for p in source.iterdir()})
            output = root / "results"
            predictions = pd.read_csv(output / "annual_predictions.csv")
            self.assertEqual(predictions["period"].tolist(), ["train"] * 4 + ["test"] * 2 + ["target"])
            self.assertEqual(predictions["burned_area"].iloc[-1], 101)
            self.assertEqual(predictions["pixel_prediction"].iloc[-1], 14)
            self.assertEqual(len(pd.read_csv(output / "forward_validation.csv")), 2)
            self.assertTrue((output / "training_model.json").is_file())
            self.assertTrue((output / "final_refit_model.json").is_file())
            self.assertTrue((output / "comparison.png").is_file())


if __name__ == "__main__":
    unittest.main()
