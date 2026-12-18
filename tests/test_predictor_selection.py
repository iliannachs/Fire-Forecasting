import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from exec.model.predictor_selector import PredictorSelector
from exec.preprocessing.daily_era5_predictors import (
    feature_names,
    precipitation_factor,
    seasonal_features,
)
from exec.preprocessing.preprocessor import Preprocessor, build_pft_field_from_nlu


class Experiment:
    fingerprint = "selection-settings"

    def __init__(self, path):
        self.dir = path

    def path(self, name):
        return str(self.dir / name)


def selector_settings():
    return SimpleNamespace(
        TRAIN_YEARS=[2001, 2002],
        SELECTOR_MAX_METEO=8,
        SELECTOR_MAX_SIB=8,
        SELECTOR_MIN_IMPROVEMENT=0.01,
        SELECTOR_DUP_R=0.9,
    )


def test_forward_selection_tunes_each_set_and_uses_relative_rmse(tmp_path, monkeypatch):
    scores = {
        ("a",): 100.0, ("b",): 110.0, ("c",): 120.0,
        ("a", "b"): 99.0, ("a", "c"): 100.0,
        ("a", "b", "c"): 98.02,
        ("a", "b", "d"): 98.01,
    }

    class Trainer:
        metric = "annual_rmse"

        def tune(self, frame, features, save):
            assert save is False
            assert set(frame.year) == {2001, 2002}
            score = scores[tuple(features)]
            return {
                "params": {"max_depth": len(features)},
                "best_selection_score": score, "tuning_metric": self.metric,
            }

    frame = pd.DataFrame({
        "year": [2001, 2001, 2002, 2002],
        "burned_area": [1.0, 2.0, 3.0, 4.0],
        "a": [1, 2, 3, 4], "b": [2, 3, 1, 4],
        "c": [3, 1, 4, 2], "d": [4, 2, 1, 3],
    })
    selector = PredictorSelector(selector_settings(), Experiment(tmp_path), Trainer())
    monkeypatch.setattr(selector, "_duplicate", lambda *_: None)

    result = selector.select(frame, ["a", "b", "c"], ["d"])

    assert result["features"] == ["a", "b", "d"]
    assert result["best_result"]["best_selection_score"] == 98.01
    assert selector.load(["a", "b", "c", "d"]) == result
    assert not (tmp_path / "predictor_selection_running.json").exists()
    attempted = pd.read_csv(tmp_path / "selection_all_candidates.csv")
    assert attempted.loc[attempted.candidate == "c", "validation_rmse"].min() == 98.02
    with pytest.raises(ValueError, match="different candidate pool"):
        selector.load(["a", "b", "d", "c"])

    assert "ERA5_PREDICTORS" in result
    assert "DAILY_ERA5_FEATURES" in result
    assert "SIB4_PREDICTORS_BY_CLUSTER" in result
    assert "BEST_PARAMETERS" in result


def test_correlation_filter_and_interrupted_reuse(tmp_path):
    trainer = SimpleNamespace(metric="annual_rmse")
    selector = PredictorSelector(selector_settings(), Experiment(tmp_path), trainer)
    frame = pd.DataFrame({
        "a": [0.0, 1.0, 2.0, 3.0],
        "negative": [0.0, -1.0, -2.0, -3.0],
        "different": [0.0, 1.0, 0.0, 1.0],
    })
    assert selector._duplicate(frame, "negative", ["a"]) == "a"
    assert selector._duplicate(frame, "different", ["a"]) is None
    Path(selector.running_path).write_text(json.dumps({"fingerprint": selector.exp.fingerprint}))
    with pytest.raises(RuntimeError, match="interrupted"):
        selector.load(["a"])


def daily_config():
    return {
        "tmax_thresholds_c": [30, 35, 40], "dry_day_mm": 1.0,
        "hot_day_c": 30, "vpd_high_kpa": 3.0, "antecedent_days": 30,
    }


def test_daily_features_preserve_thresholds_and_missing_values():
    times = pd.date_range("2001-05-01", "2001-08-31", freq="1D")
    shape = (len(times), 1, 1)
    daily = xr.Dataset(
        {name: (("time", "lat", "lon"), np.full(shape, value))
         for name, value in (("tmax", 20.0), ("tp", 0.5), ("vpd", 1.0), ("wind", 4.0))},
        coords={"time": times, "lat": [40.0], "lon": [-4.0]},
    )
    daily["tmax"].loc[{"time": "2001-07-12"}] = 35.0
    result = seasonal_features(daily, 2001, daily_config())
    assert len(feature_names(daily_config())) == 17
    assert result["days_tmax_ge_30"].item() == 1
    assert result["days_tmax_ge_35"].item() == 1
    assert result["days_tmax_ge_40"].item() == 0
    assert result["max_dry_spell"].item() == 92
    assert result["tp_prev30_mm"].item() == 15
    daily["tp"].loc[{"time": "2001-07-13"}] = np.nan
    assert np.isnan(seasonal_features(daily, 2001, daily_config())["dry_days"].item())
    with pytest.raises(ValueError, match="Missing daily ERA5"):
        seasonal_features(daily.isel(time=slice(5, None)), 2001, daily_config())


def test_precipitation_units_and_missing_sib4_pft():
    assert precipitation_factor("mm/s", 1) == 3600
    assert precipitation_factor("m", 1) == 1000
    with pytest.raises(ValueError, match="Unknown"):
        precipitation_factor("unknown", 1)
    ds = xr.Dataset({
        "value": (("nlu", "landpoints"), [[1.0, 2.0]]),
        "lu_area": (("nlu", "landpoints"), [[0.5, 0.5]]),
        "lu_pref": (("nlu", "landpoints"), [[1, 2]]),
    })
    result = build_pft_field_from_nlu(ds, "value", 1, require_valid=True)
    assert result.values[0] == 0.5
    assert np.isnan(result.values[1])

    zero_result = build_pft_field_from_nlu(ds, "value", 1, require_valid=False)
    assert zero_result.values[0] == 0.5
    assert zero_result.values[1] == 0.0


def test_candidate_complete_cases_keep_full_cluster_rows(tmp_path):
    selector = PredictorSelector(selector_settings(), Experiment(tmp_path), SimpleNamespace(metric="annual_rmse"))
    frame = pd.DataFrame({
        "year": [2001, 2001, 2002, 2002],
        "burned_area": [1.0, 2.0, 3.0, 4.0],
        "a": [1.0, 2.0, np.nan, 4.0],
        "b": [2.0, 3.0, 4.0, 5.0],
    })
    result = selector._complete_cases(frame, ["a", "b"])
    assert len(result) == 3


def test_daily_forecast_source_planning():
    from exec.forecast.forecaster import SeasonalForecaster

    forecaster = SeasonalForecaster.__new__(SeasonalForecaster)
    settings = SimpleNamespace(
        ERA5_PREDICTORS={},
        DAILY_ERA5_FEATURES=["tmax_mean", "dry_days"],
        USE_SIB4=False,
        SIB4_PREDICTORS_BY_CLUSTER={},
        CLUSTER_TO_MODEL=0,
    )
    forecaster.s = settings
    specs = forecaster._predictor_specs()
    init = {"init_month": 2, "leads": {5: 4, 6: 5, 7: 6, 8: 7}}
    plan = forecaster._plan("feb2025", init, ["tmax_mean", "dry_days"], specs)
    assert set(plan["source"]) == {"seas5_daily"}
