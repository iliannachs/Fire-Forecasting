"""Plot 2025 monthly cluster means from the historical and forecast inputs.

Run from this directory: python plot_input_timeseries.py
The predictor definitions and cluster grid come from settings_seas_1000.
SiB4 PFT fields use the pipeline's land-unit-area-weighted contribution.
Precipitation is deliberately shown in the pipeline's original input units:
ERA5 in m and SEAS5 in mm/s (SEAS5_UNIT_FACTORS["tp"] is 1).
"""
import calendar
from pathlib import Path
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
import xarray as xr

import settings_seas_1000 as settings
from exec.cache import DiskCache
from exec.data.reader import DataReader, mask_fill_values
from exec.forecast.seas5_reader import MissingForecastData, Seas5Reader, vpd_from_kelvin
from exec.preprocessing.preprocessor import (
    Preprocessor,
    build_pft_field_from_nlu,
    monthly_aggregate,
    parse_label,
    to_latlon_grid,
)


MONTHS = list(range(1, 9))
CLUSTERS = list(range(settings.K))
METEO = list(settings.ERA5_PREDICTORS)
SIB4 = list(dict.fromkeys(
    name for specs in settings.SIB4_PREDICTORS_BY_CLUSTER.values() for name in specs
))
COLORS = ("#0072b2", "#d55e00", "#009e73")
ROOT = Path(__file__).resolve().parent


def cluster_values(field, cluster):
    values = np.asarray(field.transpose("lat", "lon"))
    labels = np.asarray(cluster)
    return np.array([
        np.nanmean(values[labels == number])
        if np.isfinite(values[labels == number]).any() else np.nan
        for number in CLUSTERS
    ])


def historical_meteo(pre, cluster):
    ds = pre.reader.read_era5(METEO)
    result = {name: np.full((len(MONTHS), len(CLUSTERS)), np.nan) for name in METEO}
    units = {name: ds[name].attrs.get("units", "") for name in METEO}
    units.update(windspeed="m s-1", vpd="kPa")
    try:
        for name in METEO:
            da = ds[name].sel(valid_time=slice("2025-01-01", "2025-08-31"))
            da = monthly_aggregate(da, "mean")
            da = da.rename({"latitude": "lat", "longitude": "lon"}).sortby("lat").sortby("lon")
            da = pre._align_to_burn_grid(da).load()
            for idx, date in enumerate(pd.DatetimeIndex(da.time.values)):
                if date.year == settings.FORECAST_YEAR and date.month in MONTHS:
                    result[name][date.month - 1] = cluster_values(da.isel(time=idx), cluster)
    finally:
        ds.close()
    return result, units


def sib4_month(path, labels, pre, cluster, units, missing):
    """Read one SiB4 month and aggregate identically to the model's PFT fields."""
    out = {name: np.full(len(CLUSTERS), np.nan) for name in labels}
    if not path.exists():
        missing.add(f"Missing SiB4 file: {path}")
        return out
    with xr.open_dataset(path, engine="netcdf4") as ds:
        inside = (
            (ds.latsib >= settings.IBERIA_LAT_MIN)
            & (ds.latsib <= settings.IBERIA_LAT_MAX)
            & (ds.lonsib >= settings.IBERIA_LON_MIN)
            & (ds.lonsib <= settings.IBERIA_LON_MAX)
        )
        ds = ds.isel(landpoints=np.flatnonzero(inside.values))
        lookup = dict(zip(ds.pft_names.values.astype(str), ds.pft_refnums.values.astype(int)))
        needed = {parse_label(label)[0] for label in labels}
        available = needed.intersection(ds.data_vars)
        for variable in available:
            units.setdefault(variable, ds[variable].attrs.get("units", "unit not specified"))
        ds = ds[["latsib", "lonsib", "lu_area", "lu_pref", *sorted(available)]].load()
        for label in labels:
            variable, pft = parse_label(label)
            if variable not in available or pft not in lookup:
                missing.add(f"Missing SiB4 variable/PFT {label} in {path.parent}")
                continue
            land = build_pft_field_from_nlu(ds, variable, lookup[pft]).mean("time")
            grid = to_latlon_grid(land, ds)
            grid = pre._align_to_burn_grid(grid).load()
            out[label] = cluster_values(grid, cluster)
    return out


def historical_sib4(pre, cluster, units, missing):
    result = {name: np.full((len(MONTHS), len(CLUSTERS)), np.nan) for name in SIB4}
    for month in MONTHS:
        path = settings.SIB4_DIR / f"qsib_{settings.FORECAST_YEAR}{month:02d}.lu.qp3.nc"
        fields = sib4_month(path, SIB4, pre, cluster, units, missing)
        for name, value in fields.items():
            result[name][month - 1] = value
    return result


def forecast_meteo(reader, init, member, month, cluster, missing):
    out = {name: np.full(len(CLUSTERS), np.nan) for name in METEO}
    path = Path(reader.seas5_path(init, month, member))
    if not path.exists():
        missing.add(f"Missing SEAS5 file: {path}")
        return out
    ds = reader._open_month(path, month)
    try:
        base = {}
        for name in ("t2m", "d2m", "tp", "windspeed"):
            try:
                base[name] = reader._raw(ds, name).mean("time").load()
            except MissingForecastData as exc:
                missing.add(str(exc))
        if "t2m" in base and "d2m" in base:
            base["vpd"] = vpd_from_kelvin(base["t2m"], base["d2m"])
        for name, value in base.items():
            grid = reader.pre._align_to_burn_grid(value).load()
            out[name] = cluster_values(grid, cluster)
    finally:
        ds.close()
    return out


def forecast_inputs(pre, cluster, units, missing):
    reader = Seas5Reader(settings, pre)
    result = {}
    for init_name, init in settings.SEAS5_INITIALISATIONS.items():
        n = len(settings.FORECAST_ENSEMBLES)
        met = {name: np.full((n, len(MONTHS), len(CLUSTERS)), np.nan) for name in METEO}
        sib = {name: np.full((n, len(MONTHS), len(CLUSTERS)), np.nan) for name in SIB4}
        for i, member in enumerate(settings.FORECAST_ENSEMBLES):
            print(f"{init_name}: member {member} ({i + 1}/{n})", flush=True)
            for month in init["leads"]:
                if month not in MONTHS:
                    continue
                met_fields = forecast_meteo(reader, init, member, month, cluster, missing)
                sib_path = Path(reader.sib4_path(init, month, member))
                sib_fields = sib4_month(sib_path, SIB4, pre, cluster, units, missing)
                for name, values in met_fields.items():
                    met[name][i, month - 1] = values
                for name, values in sib_fields.items():
                    sib[name][i, month - 1] = values
        result[init_name] = (met, sib)
    return result


def draw_figure(names, historical, forecasts, kind, units, output):
    columns = 3
    rows = (len(names) + columns - 1) // columns
    fig, axes = plt.subplots(rows, columns, figsize=(18, rows * 3.1), squeeze=False)
    styles = {"feb2025": "--", "jun2025": ":"}
    for ax, name in zip(axes.flat, names):
        for c, color in zip(CLUSTERS, COLORS):
            ax.plot(MONTHS, historical[name][:, c], color=color, lw=1.6, marker="o", ms=2.5)
            for init_name, fields in forecasts.items():
                values = fields[0 if kind == "meteo" else 1][name][:, :, c]
                valid = np.isfinite(values).any(axis=0)
                if valid.any():
                    selected = values[:, valid]
                    with warnings.catch_warnings():
                        warnings.filterwarnings("ignore", message="All-NaN slice encountered")
                        avg = np.nanmean(selected, axis=0)
                        low = np.nanmin(selected, axis=0)
                        high = np.nanmax(selected, axis=0)
                    months = np.asarray(MONTHS)[valid]
                    ax.plot(months, avg, color=color, linestyle=styles[init_name], lw=1.5)
                    ax.fill_between(months, low, high, color=color, alpha=0.09)
        if kind == "sib4":
            variable, _ = parse_label(name)
            unit = units.get(variable, "unit not specified") + " x PFT area fraction"
        elif name == "tp":
            unit = "ERA5: m; SEAS5: mm/s (unconverted)"
        else:
            unit = units.get(name, "unit not specified")
        ax.set_title(name, loc="left", fontweight="bold")
        ax.set_ylabel(unit, fontsize=8)
        ax.set_xticks(MONTHS, [calendar.month_abbr[m] for m in MONTHS])
        ax.grid(alpha=0.25)
        ax.tick_params(labelsize=8)
        ax.ticklabel_format(axis="y", style="sci", scilimits=(-3, 4))
        if kind == "sib4" and not any(
            np.isfinite(fields[1][name]).any() for fields in forecasts.values()
        ):
            ax.text(0.5, 0.92, "Forecast predictor unavailable", ha="center",
                    va="top", transform=ax.transAxes, fontsize=8, color="firebrick")
    for ax in list(axes.flat)[len(names):]:
        ax.set_visible(False)
    handles = [
        Line2D([0], [0], color=color, lw=2, label=f"Cluster {c}")
        for c, color in zip(CLUSTERS, COLORS)
    ] + [
        Line2D([0], [0], color="black", lw=1.5, linestyle=style, label=label)
        for style, label in [("-", "ERA5 / ERA5-driven SiB4"), ("--", "February forecast"),
                             (":", "June forecast")]
    ]
    fig.legend(handles=handles, loc="upper center", ncol=6, frameon=False,
               bbox_to_anchor=(0.5, 0.975))
    fig.suptitle(
        f"2025 monthly cluster means: {'meteorology' if kind == 'meteo' else 'SiB4'}\n"
        "Forecast lines: ensemble mean; shading: member minimum–maximum",
        fontsize=14, y=0.995,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.945))
    fig.savefig(output, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {output}", flush=True)


def main():
    reader = DataReader(settings)
    pre = Preprocessor(settings, reader, DiskCache(settings.CACHE_DIR))
    pre.burned_area_grid()
    cluster = pre.fire_clusters()
    missing = set()
    sib_units = {}
    print("Reading 2025 historical inputs", flush=True)
    met, met_units = historical_meteo(pre, cluster)
    sib = historical_sib4(pre, cluster, sib_units, missing)
    print("Reading forecast ensembles", flush=True)
    forecasts = forecast_inputs(pre, cluster, sib_units, missing)
    draw_figure(METEO, met, forecasts, "meteo", met_units, ROOT / "input_meteo_2025.png")
    draw_figure(SIB4, sib, forecasts, "sib4", sib_units, ROOT / "input_sib4_2025.png")
    for message in sorted(missing):
        print(f"WARNING: {message}", flush=True)


if __name__ == "__main__":
    main()
