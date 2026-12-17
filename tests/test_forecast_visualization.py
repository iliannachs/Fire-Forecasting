from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import xarray as xr

from exec.forecast.forecaster import SeasonalForecaster
from exec.preprocessing.preprocessor import Preprocessor, monthly_aggregate
from exec.visualization.forecast_plotter import ForecastPlotter


def test_monthly_aggregate_reduces_each_calendar_month():
    field = xr.DataArray(
        [1.0, 3.0, 5.0],
        dims=("valid_time",),
        coords={"valid_time": pd.to_datetime(
            ["2025-04-01", "2025-04-02", "2025-05-01"]
        )},
        attrs={"units": "K"},
        name="temperature",
    )

    result = monthly_aggregate(field)
    sum_result = monthly_aggregate(field, agg="sum")

    np.testing.assert_allclose(result.values, [2.0, 5.0])
    np.testing.assert_allclose(sum_result.values, [4.0, 5.0])
    assert pd.DatetimeIndex(result.time.values).strftime("%Y-%m-%d").tolist() == [
        "2025-04-01", "2025-05-01"
    ]
    assert result.attrs["units"] == "K"


def test_preprocessor_returns_requested_monthly_fields_on_burn_grid():
    times = pd.to_datetime([
        "2024-06-01", "2024-06-02", "2024-07-01", "2024-08-01",
    ])
    values = np.arange(16.0).reshape(4, 2, 2)

    class Reader:
        def read_era5(self, needed):
            assert needed == {"t2m"}
            return xr.Dataset({
                "t2m": xr.DataArray(
                    values,
                    dims=("valid_time", "latitude", "longitude"),
                    coords={
                        "valid_time": times,
                        "latitude": [40.0, 41.0],
                        "longitude": [-5.0, -4.0],
                    },
                    attrs={"units": "K"},
                )
            })

    settings = SimpleNamespace(
        ERA5_PREDICTORS={"t2m": {"months": [6, 7, 8], "agg": "mean"}},
        USE_SIB4=False,
    )
    preprocessor = Preprocessor(settings, Reader(), cache=None)
    preprocessor.burn_05 = xr.DataArray(
        np.zeros((1, 2, 2)),
        dims=("time", "lat", "lon"),
        coords={
            "time": [pd.Timestamp("2024-01-01")],
            "lat": [40.0, 41.0],
            "lon": [-5.0, -4.0],
        },
    )

    result = preprocessor.monthly_predictor_fields([2024], [6, 7])["t2m"]

    assert result.time.dt.month.values.tolist() == [6, 7]
    np.testing.assert_allclose(result.values[0], values[:2].mean(axis=0))
    np.testing.assert_allclose(result.values[1], values[2])


def test_february_initialisation_uses_forecast_april_and_may():
    forecaster = object.__new__(SeasonalForecaster)
    init = {
        "init_month": 2,
        "leads": {2: 1, 3: 2, 4: 3, 5: 4, 6: 5, 7: 6, 8: 7},
        "sib4_pre_season_from_forecast": True,
    }
    specs = {
        "t2m": {"kind": "era5", "months": [6, 7, 8]},
        "cwt_stem_shb": {"kind": "sib4", "months": [4, 5]},
    }

    plan = forecaster._plan("feb2025", init, list(specs), specs).set_index("feature")

    assert plan.loc["t2m", "source"] == "seas5"
    assert plan.loc["cwt_stem_shb", "source"] == "sib4_forecast"
    assert not plan["uses_data_after_initialisation"].any()


def test_june_driver_series_keeps_preinitialisation_values_out_of_forecast():
    forecaster = object.__new__(SeasonalForecaster)
    forecaster.s = SimpleNamespace(
        CLUSTER_TO_MODEL=0,
        FORECAST_YEAR=2025,
        FORECAST_CLIM_YEARS=[2023, 2024],
        FORECAST_ENSEMBLES=["00", "01"],
    )
    lat = np.array([40.0, 41.0])
    lon = np.array([-5.0, -4.0])
    forecaster.pre = SimpleNamespace(
        cluster=xr.DataArray(
            np.zeros((2, 2)), dims=("lat", "lon"),
            coords={"lat": lat, "lon": lon},
        ),
        burn_05=xr.DataArray(
            np.zeros((1, 2, 2)), dims=("time", "lat", "lon"),
            coords={
                "time": [pd.Timestamp("2025-01-01")], "lat": lat, "lon": lon,
            },
        ),
    )
    times = pd.to_datetime([
        f"{year}-{month:02d}-01"
        for year in (2023, 2024, 2025)
        for month in range(2, 9)
    ])
    history = xr.DataArray(
        np.ones((len(times), 2, 2)),
        dims=("time", "lat", "lon"),
        coords={"time": times, "lat": lat, "lon": lon},
        attrs={"units": "K"},
    )
    forecast = xr.DataArray(
        np.full((3, 2, 2), 5.0),
        dims=("time", "lat", "lon"),
        coords={
            "time": pd.to_datetime(["2025-06-01", "2025-07-01", "2025-08-01"]),
            "lat": lat,
            "lon": lon,
        },
    )
    captured = {}

    class Plotter:
        def driver_analysis(self, **kwargs):
            captured.update(kwargs)

    spec = {"t2m": {"kind": "era5", "months": [6, 7, 8], "agg": "mean"}}
    forecaster._plot_driver_analysis(
        Plotter(),
        "jun2025",
        {"init_month": 6, "leads": {6: 1, 7: 2, 8: 3}},
        spec,
        {"t2m": history},
        {"t2m": {"00": forecast, "01": forecast}},
    )

    assert captured["forecast_maps"][4][3] == "Pre-init historical"
    assert captured["forecast_maps"][4][2] == 0
    assert np.isnan(captured["forecast_series"][:, :4]).all()
    np.testing.assert_allclose(captured["forecast_series"][:, 4:], 5.0)


def test_burned_area_map_uses_cluster_mask_and_ensemble_mean():
    forecaster = object.__new__(SeasonalForecaster)
    forecaster.s = SimpleNamespace(
        CLUSTER_TO_MODEL=0,
        FORECAST_YEAR=2025,
        FORECAST_CLIM_YEARS=[2024],
    )
    lat = np.array([40.0, 41.0])
    lon = np.array([-5.0, -4.0])
    forecaster.pre = SimpleNamespace(
        cluster=xr.DataArray(
            [[0, 1], [0, 1]], dims=("lat", "lon"),
            coords={"lat": lat, "lon": lon},
        ),
        burn_05=xr.DataArray(
            [[[1.0, 2.0], [3.0, 4.0]], [[5.0, 6.0], [7.0, 8.0]]],
            dims=("time", "lat", "lon"),
            coords={
                "time": pd.to_datetime(["2024-01-01", "2025-01-01"]),
                "lat": lat,
                "lon": lon,
            },
        ),
    )
    evaluation = pd.DataFrame({
        "lat": [40.0, 41.0], "lon": [-5.0, -5.0], "predicted": [10.0, 20.0],
    })
    pixels = pd.DataFrame({
        "ensemble": ["00", "01", "00", "01"],
        "lat": [40.0, 40.0, 41.0, 41.0],
        "lon": [-5.0, -5.0, -5.0, -5.0],
        "predicted": [10.0, 30.0, 20.0, 40.0],
    })
    captured = {}

    class Plotter:
        def burned_area_comparison(self, **kwargs):
            captured.update(kwargs)

    forecaster._plot_burned_area_comparison(
        Plotter(), "feb2025", pixels, evaluation
    )

    np.testing.assert_allclose(captured["climatology"][:, 0], [1.0, 3.0])
    np.testing.assert_allclose(captured["observed"][:, 0], [5.0, 7.0])
    np.testing.assert_allclose(captured["era5_prediction"][:, 0], [10.0, 20.0])
    np.testing.assert_allclose(captured["ensemble_mean"][:, 0], [20.0, 30.0])
    assert np.isnan(captured["ensemble_mean"][:, 1]).all()


def test_driver_and_burned_area_plots_write_figures(tmp_path):
    settings = SimpleNamespace(CLUSTER_TO_MODEL=1, FORECAST_YEAR=2025)
    plotter = ForecastPlotter(settings, Path(tmp_path), "feb2025")
    months = list(range(2, 9))
    shape = (2, 2)
    cluster_mask = np.array([[True, False], [True, False]])
    climate_maps = {
        month: (np.ones(shape), np.full(shape, 0.2)) for month in months
    }
    era5_maps = {month: np.full(shape, 1.1) for month in months}
    forecast_maps = {
        month: (np.full(shape, 1.2), np.full(shape, 0.1), 2, "SEAS5")
        for month in months
    }

    plotter.driver_analysis(
        feature="t2m",
        months=months,
        climatology_maps=climate_maps,
        era5_maps=era5_maps,
        forecast_maps=forecast_maps,
        cluster_mask=cluster_mask,
        lat=np.array([40.0, 41.0]),
        lon=np.array([-5.0, -4.0]),
        climatology_series={"mean": np.ones(7), "std": np.full(7, 0.2)},
        era5_series=np.full(7, 1.1),
        forecast_series=np.full((2, 7), 1.2),
        units="K",
        aggregation="mean",
        predictor_months=[6, 7, 8],
        lead_by_month={month: month - 1 for month in months},
        era5_label="ERA5 2025",
    )
    plotter.burned_area_comparison(
        climatology=np.ones(shape),
        observed=np.full(shape, 2.0),
        era5_prediction=np.full(shape, 3.0),
        ensemble_mean=np.full(shape, 4.0),
        lat=np.array([40.0, 41.0]),
        lon=np.array([-5.0, -4.0]),
        cluster_mask=cluster_mask,
    )

    assert (tmp_path / "cluster1_driver_t2m_timeseries_2025.png").is_file()
    assert (tmp_path / "cluster1_driver_t2m_maps_2025.png").is_file()
    assert (tmp_path / "cluster1_burned_area_comparison_2025.png").is_file()
