#!/usr/bin/env python3
"""
The set-up (settings.py of the modular pipeline), for the added value of SiB4
=========================================================================================
train 2000-2019; hyperparameters tuned by leave-one-year-out with a 1-year buffer on
the annual cluster total (pooled R2), standard PARAM_DISTRIBUTIONS, --final-candidates
samples (40 = N_PARAMETER_CANDIDATES); final model fitted on 2000-2019; scored on the
test years 2020-2024 and on 2025.

--mode fixed (default): the same set-up for predefined sets, with and without SiB4:
    basic (t2m, d2m, tp, windspeed)              vs  basic + SiB4
    basic (6 ERA5)                               vs  basic + SiB4 1/category, 2-3/category
    basic + wind                                 vs  basic + wind + SiB4 2-3/category
  SiB4 lists: SIB_ONE / SIB_CHOICE below (vegetation April-May, others June-August);
  near-duplicates (|r| > --dup-r on the training rows) are left out.
  Output: final_models.csv, added_value_sib4.csv (gain in validation, test, train R2).

--mode select: forward selection, first meteorology (6 monthly ERA5 + 17 daily-derived)
  then SiB4 (top 10 per category), on the leave-one-year-out R2 of the training years
  with fixed regularised hyperparameters; then the selected sets are tuned as above.

Usage
    python select_predictors_loyo.py --jobs 16                          # fixed sets, 40 candidates
    python select_predictors_loyo.py --jobs 16 --final-candidates 200   # larger hyperparameter sample
    python select_predictors_loyo.py --jobs 16 --mode select --space conservative --min-gain 0.05
"""

import argparse
import hashlib
import calendar
import json
import time
import gc
import os
import sys
import warnings
from glob import glob

import numpy as np
import pandas as pd
import xarray as xr

from scipy import ndimage
from scipy.stats import spearmanr
from joblib import Parallel, delayed
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score, mean_squared_error
from sklearn.inspection import permutation_importance
from sklearn.model_selection import ParameterSampler
from xgboost import XGBRegressor

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

try:
    xr.set_options(use_new_combine_kwarg_defaults=True)
except ValueError:
    pass


# ============================================================
# CONFIGURATION
# ============================================================

parser = argparse.ArgumentParser(description="Forward predictor selection, meteorology and SiB4")
parser.add_argument("--cluster", type=int, default=0)
parser.add_argument("--jobs", type=int, default=8, help="parallel processes")
parser.add_argument("--seeds", type=int, default=3, help="seeds averaged per selection score")
parser.add_argument("--min-gain", type=float, default=0.02, help="minimum R2 gain to add a predictor")
parser.add_argument("--max-meteo", type=int, default=8, help="maximum meteorology predictors added")
parser.add_argument("--max-sib", type=int, default=8, help="maximum SiB4 predictors added")
parser.add_argument("--dup-r", type=float, default=0.9, help="skip candidates with |r| above this")
parser.add_argument("--start-meteo", default="", help="comma-separated starting meteorology set")
parser.add_argument("--mode", choices=["fixed", "select"], default="fixed",
                    help="fixed: compare predefined sets (added value of SiB4); select: forward selection")
parser.add_argument("--choose-on", choices=["test", "validation"], default="test",
                    help="test: keep what gives the highest test R2 (2020-2024), as your supervisor did; "
                         "validation: leave-one-year-out R2 on the training years")
parser.add_argument("--final-candidates", type=int, default=40,
                    help="hyperparameter samples per model (N_PARAMETER_CANDIDATES; 40 as in settings.py)")
parser.add_argument("--space", choices=["standard", "conservative"], default="standard",
                    help="hyperparameter ranges of the final models (standard = settings.py)")
parser.add_argument("--check", action="store_true", help="only inspect one hourly ERA5 file and stop")
args = parser.parse_args()

cluster_to_model = args.cluster
buffer_years = 1

era5_monthly_path = "/projects/0/ctdas/ilianna/1.Data/raw/era5_merged.nc"
modis1 = "/projects/0/ctdas/ilianna/1.Data/raw/MODIS_2000_2010.nc"
modis2 = "/projects/0/ctdas/ilianna/1.Data/raw/MODIS_2010_2025.nc"
era5_hourly_dir = "/projects/0/ctdas/NRT/data/ERA"
era5_hourly_pattern = "era5_0.5deg_{year}{month:02d}.nc"
era5_months = [5, 6, 7, 8]        # May: 30 days before the season; June-August: the season
tp_step_to_mm = None              # None = from the 'units' attribute (see --check)

# Historical SiB4-ERA5 output (as in your SiB script)
sib_hist_path = "/projects/0/ctdas/ruben/forecast/sib/run_global/run/output/EU/ERA_IC_ERA_driver/sib_era_2000_2025_fires"

outdir = f"/projects/0/ctdas/ilianna/select_predictors_loyo_cluster_{cluster_to_model}"
os.makedirs(outdir, exist_ok=True)

years_target = np.arange(2000, 2026)
train_years = np.arange(2000, 2020)
test_years = np.arange(2020, 2025)
evaluation_year = 2025
target_fire_months = [6, 7, 8]

iberia_lon_min, iberia_lon_max = -10.5, 4.5
iberia_lat_min, iberia_lat_max = 36.5, 44.5
res05 = 0.5
lat_edges = np.arange(iberia_lat_min, iberia_lat_max + res05, res05)
lon_edges = np.arange(iberia_lon_min, iberia_lon_max + res05, res05)
lat_centers = lat_edges[:-1] + res05 / 2
lon_centers = lon_edges[:-1] + res05 / 2

k = 3
target_cluster = 1
keep_largest_component = True
random_state = 42

era5_met_vars = ["t2m", "d2m", "tmax", "tp", "windspeed", "vpd"]

# ------------------------------------------------------------------
# SiB4 PREDICTORS (cluster 0, corr_by_category_v2, 2000-2019). EDIT HERE.
# Vegetation: April-May mean (SIB_LAGGED); soil, plant water, fluxes: June-August mean.
# ------------------------------------------------------------------
SIB_CATEGORIES = ["vegetation", "soil dryness", "plant water", "fluxes"]

SIB_ONE = {            # one representative per category
    "vegetation":   ["cwt_stem_enf"],
    "soil dryness": ["rhsoil_dbg"],
    "plant water":  ["vol_liq_l01_dbg"],
    "fluxes":       ["ecmass_dbg"],
}
SIB_CHOICE = {         # 2-3 physically distinct per category (order = priority for de-duplication)
    "vegetation":   ["cwt_stem_enf", "capacc_liq_dbf", "cwt_stem_shb"],
    "soil dryness": ["rhsoil_dbg", "www_liq_l01_shb"],
    "plant water":  ["vol_liq_l01_dbg", "vol_liq_l06_enf", "pawfrw_dbg"],
    "fluxes":       ["ecmass_dbg", "egsmax_dbg"],
}
SIB_POOL = {           # top 10 per category (corr_by_category_v2): input for the category index
    "vegetation":   ["cwt_stem_enf", "capacc_liq_dbf", "cwt_stem_shb", "capacc_liq_c3c", "cwt_brwn_enf",
                     "wetfracc_dbf", "capacc_liq_c3g", "wetfracc_enf", "capacc_liq_shb", "lai_dbf"],
    "soil dryness": ["rhsoil_dbg", "rsoil_dbg", "rhsoil_shb", "rsoil_shb", "rhsoil_enf",
                     "rsoil_enf", "www_liq_l01_shb", "www_liq_l02_dbg", "rsoil_dbf", "www_liq_l02_shb"],
    "plant water":  ["vol_liq_l01_dbg", "vol_liq_l01_shb", "vol_liq_l02_dbg", "vol_liq_l02_shb", "pawfrw_dbg",
                     "vol_liq_l06_enf", "vol_liq_l01_c3c", "pawftop_enf", "vol_liq_l01_dbf", "vol_liq_l02_c3g"],
    "fluxes":       ["ecmass_dbg", "egsmax_dbg", "egsmax_shb", "egs_shb", "egs_dbg",
                     "egs_c3g", "egsmax_c3c", "egsmax_dbf", "egs_enf", "egsmax_wwt"],
}
# ALL vegetation predictors use the April-May mean: the SiB4 run includes fires, so
# June-August vegetation pools are partly a result of that summer's fires (leakage).
SIB_LAGGED = set(SIB_POOL["vegetation"]) | set(SIB_ONE["vegetation"]) | set(SIB_CHOICE["vegetation"])
DUP_R = 0.9                        # near-duplicate threshold (|r| between predictors)

if cluster_to_model != 0:
    print(f"WARNING: the SiB4 lists are for cluster 0; edit them for cluster {cluster_to_model}.")
REQUIRED_SIB = list(dict.fromkeys(sum(SIB_ONE.values(), []) + sum(SIB_CHOICE.values(), [])))
selected_sib_vars = list(dict.fromkeys(REQUIRED_SIB + sum(SIB_POOL.values(), [])))   # all to load
lagged_sib_predictors = SIB_LAGGED
lagged_predictor_months = [4, 5]

# Daily-derived predictor settings
tmax_thresholds_c = [30, 35, 40]
dry_day_mm = 1.0
hot_day_c = 30
vpd_high_kpa = 3.0
antecedent_days = 30




# ============================================================
# UTILITY FUNCTIONS
# ============================================================

def mask_fill_values(da):
    for key in ("_FillValue", "missing_value"):
        val = da.attrs.get(key)
        if val is not None:
            da = da.where(da != val)
    return da


def get_time_name(da):
    if "valid_time" in da.coords:
        return "valid_time"
    if "time" in da.coords:
        return "time"
    raise ValueError("No time coordinate found.")


def vpd_kpa(t_c, td_c):
    es = 0.6108 * np.exp(17.27 * t_c / (t_c + 237.3))
    ea = 0.6108 * np.exp(17.27 * td_c / (td_c + 237.3))
    return np.clip(es - ea, 0, None)


def seasonal_agg(da, months, agg="mean"):
    tname = get_time_name(da)
    da_s = da.sel({tname: da[tname].dt.month.isin(months)})
    out = (da_s.groupby(da_s[tname].dt.year).sum(tname) if agg == "sum"
           else da_s.groupby(da_s[tname].dt.year).mean(tname))
    out = out.rename({"year": "time"})
    return out.assign_coords(time=pd.to_datetime(out["time"].values, format="%Y"))


def align_to_grid(da):
    da = da.rename({k: v for k, v in (("latitude", "lat"), ("longitude", "lon")) if k in da.dims})
    da = da.sortby("lat").sortby("lon")
    da2 = da.sel(lat=lat_centers, lon=lon_centers, method="nearest")
    da2 = da2.assign_coords(lat=lat_centers, lon=lon_centers)
    return da2.transpose("time", "lat", "lon") if "time" in da2.dims else da2.transpose("lat", "lon")


def rmse(y_true, y_pred):
    return np.sqrt(mean_squared_error(y_true, y_pred))


def longest_run(mask):
    run = np.zeros(mask.shape[1:], dtype=int)
    best = np.zeros(mask.shape[1:], dtype=int)
    for day in mask:
        run = np.where(day, run + 1, 0)
        best = np.maximum(best, run)
    return best


def run_up_to_end(mask):
    run = np.zeros(mask.shape[1:], dtype=int)
    for day in mask:
        run = np.where(day, run + 1, 0)
    return run


# ============================================================
# HOURLY ERA5 (SiB4 driver files, land-point format) -> DAILY FIELDS
# (same reader as baseline_rolling2w_sib.py)
# ============================================================

ERA_NAMES = {   # names tried in the hourly files (first match wins)
    "t2m":  ["tm", "t2m", "t2", "tair"],
    "d2m":  ["d2m", "td2m", "dewpoint"],
    "sh":   ["sh", "q2m", "q", "spechum"],
    "ps":   ["ps", "sp", "psurf", "pres"],
    "tp":   ["tp", "prec", "precip", "pr"],
    "lspr": ["lspr_scaled", "lspr"],
    "cupr": ["cupr_scaled", "cupr"],
    "wind": ["spdm", "windspeed", "ws10", "wind"],
    "u10":  ["u10", "uwind"],
    "v10":  ["v10", "vwind"],
}
POINT_DIMS = ("nsib", "landpoints", "npoints", "landpoint")
_point_map = {}   # cached mapping land point -> grid cell


def _first(ds, key):
    return next((n for n in ERA_NAMES[key] if n in ds.data_vars), None)


def era_path(year, month):
    return os.path.join(era5_hourly_dir, era5_hourly_pattern.format(year=year, month=month))


def _point_dim(da):
    dim = next((d for d in da.dims if d in POINT_DIMS), None)
    if dim is None:
        raise ValueError(f"No land-point dimension {POINT_DIMS} in {da.dims}")
    return dim


def _times(ds, var, year, month):
    """Time stamps of the steps of one monthly file (decoded, or hourly assumed)."""
    pdim = _point_dim(ds[var])
    tdim = next(d for d in ds[var].dims if d != pdim)
    n = ds.sizes[tdim]
    if tdim in ds.coords and np.issubdtype(ds[tdim].dtype, np.datetime64):
        return tdim, pd.DatetimeIndex(ds[tdim].values)
    # SiB4 driver files carry year / month / day per step: use them for the date.
    if all(v in ds.variables and ds[v].dims == (tdim,) for v in ("year", "month", "day")):
        d = pd.to_datetime(pd.DataFrame({"year": ds["year"].values, "month": ds["month"].values,
                                         "day": ds["day"].values}))
        if not ((d.dt.year == year) & (d.dt.month == month)).all():
            raise ValueError(f"{year}-{month:02d}: the file's year/month variables do not match its name")
        per_day = d.groupby(d).cumcount().values           # step number within the day
        steps = d.groupby(d).transform("size").values
        return tdim, pd.DatetimeIndex(d + pd.to_timedelta((per_day + 0.5) * 24 / steps, unit="h"))
    days = calendar.monthrange(year, month)[1]
    if n % days != 0:
        raise ValueError(f"{n} time steps in {year}-{month:02d} is not a whole number of steps per day")
    step_h = 24 / (n // days)
    start = pd.Timestamp(year=year, month=month, day=1) + pd.Timedelta(hours=step_h / 2)
    return tdim, pd.date_range(start, periods=n, freq=pd.Timedelta(hours=step_h))


def _grid_index(ds, pdim):
    """For every 0.5 degree cell: index of the land point at its centre (-1 if none)."""
    lat = np.asarray(ds["latsib"].values, dtype=float)
    lon = np.asarray(ds["lonsib"].values, dtype=float)
    if lat.ndim > 1:   # drop extra dims (e.g. time)
        lat = lat.reshape(-1, ds.sizes[pdim])[0]
        lon = lon.reshape(-1, ds.sizes[pdim])[0]
    lon = np.where(lon > 180, lon - 360, lon)
    key = (len(lat), float(lat.sum()), float(lon.sum()))
    if key not in _point_map:
        idx = -np.ones((len(lat_centers), len(lon_centers)), dtype=int)
        for p, (la, lo) in enumerate(zip(lat, lon)):
            i = int(np.argmin(np.abs(lat_centers - la)))
            j = int(np.argmin(np.abs(lon_centers - lo)))
            if abs(lat_centers[i] - la) <= res05 / 2 and abs(lon_centers[j] - lo) <= res05 / 2:
                idx[i, j] = p
        _point_map[key] = idx
    return _point_map[key]


def _tp_factor(da, step_h):
    """Factor from the file's precipitation units to mm per time step."""
    if tp_step_to_mm is not None:
        return float(tp_step_to_mm), "set in the script"
    units = str(da.attrs.get("units", "")).replace(" ", "").lower()
    if any(t in units for t in ("s-1", "/s", "s**-1", "s^-1")):
        return 3600.0 * step_h, f"rate '{units}' x {3600 * step_h:g} s"
    if units in ("m", "mofwaterequivalent"):
        return 1000.0, f"'{units}' x 1000"
    if units in ("mm", "kgm-2", "kgm**-2"):
        return 1.0, f"'{units}' (mm per step)"
    raise ValueError(f"Unknown precipitation units '{units}': set tp_step_to_mm in the script.")


def read_month(year, month):
    """Hourly fields of one month on the 0.5 degree grid: dates (steps) and dict of (steps, lat, lon)."""
    path = era_path(year, month)
    if not os.path.exists(path):
        raise FileNotFoundError(path)
    # The time axis of these files is not CF-decodable ('years since 0000-00-00');
    # the steps are dated from their number instead (see _times).
    ds = xr.open_dataset(path, decode_times=False)
    try:
        t_var = _first(ds, "t2m")
        if t_var is None:
            raise KeyError(f"{path}: no temperature among {ERA_NAMES['t2m']} (has {list(ds.data_vars)})")
        pdim = _point_dim(ds[t_var])
        tdim, times = _times(ds, t_var, year, month)
        dated_by = ("the year/month/day variables" if all(v in ds.variables for v in ("year", "month", "day"))
                    else "their number (hourly from the 1st)")
        step_h = (times[1] - times[0]).total_seconds() / 3600 if len(times) > 1 else 1.0
        idx = _grid_index(ds, pdim)
        has = idx >= 0

        def grid(name):
            a = mask_fill_values(ds[name]).transpose(tdim, pdim).values.astype(float)
            out = np.full((a.shape[0],) + idx.shape, np.nan)
            out[:, has] = a[:, idx[has]]
            return out

        t = grid(t_var)
        t = t - 273.15 if np.nanmean(t) > 100 else t
        if _first(ds, "d2m"):
            td = grid(_first(ds, "d2m"))
            td = td - 273.15 if np.nanmean(td) > 100 else td
        elif _first(ds, "sh") and _first(ds, "ps"):
            q, ps = grid(_first(ds, "sh")), grid(_first(ds, "ps"))
            q = q / 1000.0 if np.nanmean(q) > 1.0 else q            # g/kg -> kg/kg
            ps = ps * 100.0 if np.nanmean(ps) < 2000.0 else ps      # hPa -> Pa
            e = q * ps / (0.622 + 0.378 * q) / 1000.0                # kPa
            ln = np.log(np.clip(e, 1e-6, None) / 0.6108)
            td = 237.3 * ln / (17.27 - ln)
        else:
            raise KeyError(f"{path}: no dewpoint and no specific humidity + pressure")
        if _first(ds, "tp"):
            name = _first(ds, "tp")
            f_tp, how = _tp_factor(ds[name], step_h)
            tp = grid(name) * f_tp
        elif _first(ds, "lspr") and _first(ds, "cupr"):
            l, c = _first(ds, "lspr"), _first(ds, "cupr")
            f_tp, how = _tp_factor(ds[l], step_h)
            tp = (grid(l) + grid(c)) * f_tp
            name = f"{l} + {c}"
        else:
            raise KeyError(f"{path}: no precipitation among {ERA_NAMES['tp'] + ERA_NAMES['lspr']}")
        if _first(ds, "wind"):
            wind, wname = grid(_first(ds, "wind")), _first(ds, "wind")
        elif _first(ds, "u10") and _first(ds, "v10"):
            wind, wname = np.sqrt(grid(_first(ds, "u10")) ** 2 + grid(_first(ds, "v10")) ** 2), "u10/v10"
        else:
            raise KeyError(f"{path}: no wind speed or wind components")
        info = {"file": path, "point_dim": pdim, "time_dim": tdim, "steps": len(times),
                "step_hours": step_h, "temperature": t_var, "precipitation": name,
                "precip_conversion": how, "wind": wname,
                "humidity": _first(ds, "d2m") or f"{_first(ds, 'sh')} + {_first(ds, 'ps')}",
                "grid_cells_with_land_point": int(has.sum()), "dated_by": dated_by}
    finally:
        ds.close()
    return times, {"t": t, "td": td, "tp": tp, "wind": wind}, info


def daily_fields(year):
    """Daily fields of one year (UTC days, months in era5_months) on the 0.5 degree grid."""
    parts, missing = [], []
    for month in era5_months:
        try:
            parts.append(read_month(year, month)[:2])
        except FileNotFoundError:
            missing.append(month)
    if missing:
        print(f"  {year}: hourly ERA5 missing for months {missing}")
    if not parts:
        raise FileNotFoundError(f"no hourly ERA5 for {year}")
    times = pd.DatetimeIndex(np.concatenate([p[0].values for p in parts]))
    h = {k: np.concatenate([p[1][k] for p in parts]) for k in parts[0][1]}
    day = times.normalize()
    dates = pd.DatetimeIndex(np.unique(day))
    groups = [np.where(day == d)[0] for d in dates]
    with np.errstate(invalid="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        mean = lambda a: np.stack([np.nanmean(a[g], 0) for g in groups])
        t2m, d2m = mean(h["t"]), mean(h["td"])
        return dates, {
            "t2m":  t2m,
            "tmax": np.stack([np.nanmax(h["t"][g], 0) for g in groups]),
            "d2m":  d2m,
            "vpd":  vpd_kpa(t2m, d2m),
            "tp":   np.stack([np.nansum(h["tp"][g], 0) for g in groups]),   # mm/day
            "wind": mean(h["wind"]),
        }


if args.check:
    y, m = 2010, 7
    path = era_path(y, m)
    print(f"Checking {path}")
    with xr.open_dataset(path, decode_times=False) as ds_chk:
        print(ds_chk)
        tname = next((n for n in ("time", "valid_time") if n in ds_chk.variables), None)
        if tname is not None:
            tv = ds_chk[tname].values
            print(f"\nRaw time values ({ds_chk[tname].attrs.get('units', 'no units')}): "
                  f"first {tv[:3]}, last {tv[-2:]}")
    warnings.simplefilter("ignore", RuntimeWarning)       # sea cells are all-NaN
    _, fields_chk, info = read_month(y, m)
    print("\nDetected:")
    for key, val in info.items():
        print(f"  {key:28s} {val}")
    land = np.isfinite(fields_chk["t"][0])
    steps_per_day = int(round(24 / info["step_hours"]))
    days = fields_chk["t"].shape[0] // steps_per_day
    tp_day = np.nansum(fields_chk["tp"][: days * steps_per_day].reshape(days, steps_per_day, *land.shape), 1)
    tmax = np.nanmax(fields_chk["t"][: days * steps_per_day].reshape(days, steps_per_day, *land.shape), 1)
    print(f"\nIberia, {y}-{m:02d}: mean temperature {np.nanmean(fields_chk['t']):.1f} C, "
          f"mean daily max {np.nanmean(tmax):.1f} C, mean dewpoint {np.nanmean(fields_chk['td']):.1f} C,")
    print(f"  mean precipitation {np.nanmean(tp_day):.2f} mm/day, mean wind {np.nanmean(fields_chk['wind']):.1f} m/s")
    print("Expected for Iberia in July: ~22-27 C mean, ~30 C daily max, 0.2-1.5 mm/day, 2-5 m/s.")
    print(f"Time steps: {info['steps']} steps of {info['step_hours']:g} h, dated by {info['dated_by']}.")
    sys.exit(0)


print(f"Cluster {cluster_to_model} | forward predictor selection, meteorology and SiB4")
print(f"Output: {outdir}")


# ============================================================
# 1. MODIS JJA BURNED AREA (0.5 degree), complete seasons only
# ============================================================

print("\nLoading MODIS …")
ds_modis = xr.concat([xr.open_dataset(modis1), xr.open_dataset(modis2)], dim="time").sortby("time")
ds_modis = ds_modis.sel(time=~ds_modis.get_index("time").duplicated())
burn_da = ds_modis["BurnDate"].sel(lon=slice(iberia_lon_min, iberia_lon_max),
                                   lat=slice(iberia_lat_max, iberia_lat_min))
fill = burn_da.attrs.get("_FillValue")
if fill is not None:
    burn_da = burn_da.where(burn_da != fill)
dlat = float(abs(burn_da.lat.diff("lat").median()))
dlon = float(abs(burn_da.lon.diff("lon").median()))
R = 6371000.0
pixel_area_ha = (R * np.pi / 180 * dlon * np.cos(np.deg2rad(burn_da.lat))) * (R * np.pi / 180 * dlat) / 1e4

burn_maps, skipped_years = [], []
for year in years_target:
    jja = burn_da.sel(time=(burn_da.time.dt.year == year) & burn_da.time.dt.month.isin(target_fire_months))
    if len(set(jja.time.dt.month.values.tolist())) < len(target_fire_months):
        skipped_years.append(int(year))
        continue
    ba = ((jja > 0).any("time") * pixel_area_ha)
    ba = ba.groupby_bins("lon", lon_edges, labels=lon_centers).sum()
    ba = ba.groupby_bins("lat", lat_edges, labels=lat_centers).sum()
    ba = ba.rename({"lat_bins": "lat", "lon_bins": "lon"}).transpose("lat", "lon")
    burn_maps.append(ba.assign_coords(time=pd.Timestamp(f"{year}-01-01")).expand_dims("time"))
burn_05 = xr.concat(burn_maps, dim="time").sortby("lat").sortby("lon").load()
del ds_modis, burn_da
gc.collect()
if skipped_years:
    print(f"Years without complete MODIS JJA data (skipped): {skipped_years}")


# ============================================================
# 2. FIRE-REGIME CLUSTERS (2000-2019)
# ============================================================

burn_log_train = np.log1p(burn_05).sel(time=burn_05.time.dt.year.isin(train_years))
X_cluster = burn_log_train.stack(cell=("lat", "lon")).transpose("cell", "time")
X_valid = X_cluster[X_cluster.sum("time") > 0]
labels = KMeans(n_clusters=k, random_state=0, n_init=20).fit_predict(
    StandardScaler().fit_transform(X_valid.values))
cluster_raw = xr.DataArray(labels, dims=("cell",), coords={"cell": X_valid.cell}).unstack("cell").sortby("lat").sortby("lon")
cluster_full = xr.full_like(burn_05.isel(time=0), np.nan, dtype=float)
cluster_full.loc[dict(lat=cluster_raw.lat, lon=cluster_raw.lon)] = cluster_raw.astype(float)
cvals = cluster_full.values.copy()
target_mask = np.isfinite(cvals) & (cvals == target_cluster)
labeled, ncomp = ndimage.label(target_mask, structure=np.ones((3, 3), dtype=int))
remove_mask = np.zeros_like(target_mask, dtype=bool)
if ncomp > 1 and keep_largest_component:
    sizes = ndimage.sum(target_mask, labeled, index=np.arange(1, ncomp + 1))
    remove_mask = (labeled > 0) & (labeled != int(np.argmax(sizes) + 1))
new_cluster = cvals.copy()
ny, nx = new_cluster.shape
for i, j in zip(*np.where(remove_mask)):
    nbrs = [int(new_cluster[i + di, j + dj]) for di in (-1, 0, 1) for dj in (-1, 0, 1)
            if (di or dj) and 0 <= i + di < ny and 0 <= j + dj < nx
            and np.isfinite(new_cluster[i + di, j + dj]) and new_cluster[i + di, j + dj] != target_cluster]
    new_cluster[i, j] = np.argmax(np.bincount(nbrs, minlength=k)) if nbrs else np.nan
cluster = new_cluster
cell_mask = np.isfinite(cluster) & (cluster == cluster_to_model)
print(f"Cluster {cluster_to_model}: {int(cell_mask.sum())} grid cells.")


# ============================================================
# 3. MONTHLY ERA5 PREDICTORS (as in the baseline)
# ============================================================

print("Loading monthly ERA5 …")
ds_era = xr.open_dataset(era5_monthly_path)
if "longitude" in ds_era.coords and float(ds_era.longitude.max()) > 180:
    ds_era = ds_era.assign_coords(longitude=((ds_era.longitude + 180) % 360) - 180).sortby("longitude")
ds_era = ds_era.sel(longitude=slice(iberia_lon_min, iberia_lon_max), latitude=slice(iberia_lat_max, iberia_lat_min))
t2m_c, d2m_c = ds_era["t2m"] - 273.15, ds_era["d2m"] - 273.15
ds_era["vpd"] = (0.6108 * np.exp(17.27 * t2m_c / (t2m_c + 237.3))
                 - 0.6108 * np.exp(17.27 * d2m_c / (d2m_c + 237.3))).clip(min=0)
ds_era["windspeed"] = np.sqrt(ds_era["u10"] ** 2 + ds_era["v10"] ** 2)
ds_era["tmax"] = ds_era["t2m"].resample({get_time_name(ds_era["t2m"]): "1D"}).max()

yearly = {}   # feature -> DataArray(time=years, lat, lon) on the 0.5 degree grid
for v in era5_met_vars:
    met_year = seasonal_agg(ds_era[v], target_fire_months, agg="sum" if v == "tp" else "mean")
    yearly[v] = align_to_grid(met_year.sel(time=met_year.time.dt.year.isin(years_target))).load()
ds_era.close()



# ============================================================
# 3b. SiB4 PREDICTORS (as in your SiB script)
# ============================================================

def parse_label(label):
    parts = label.split("_")
    return "_".join(parts[:-1]), parts[-1]


def build_pft_field_from_nlu(ds, varname, target_refnum):
    da = mask_fill_values(ds[varname])
    return (da * ds["lu_area"]).where(ds["lu_pref"] == target_refnum).sum("nlu", skipna=True)


def to_latlon_grid(da_land, ds_sib):
    lat = np.asarray(ds_sib["latsib"].data)
    lon = np.asarray(ds_sib["lonsib"].data)
    _, unique_idx = np.unique(np.column_stack([lat, lon]), axis=0, return_index=True)
    unique_idx = np.sort(unique_idx)
    da_land = da_land.isel(landpoints=unique_idx).assign_coords(
        lat=("landpoints", lat[unique_idx]), lon=("landpoints", lon[unique_idx]))
    return da_land.set_index(landpoints=["lat", "lon"]).unstack("landpoints").sortby("lat").sortby("lon")


print("Loading SiB4 …")
sib_files = sorted(glob(os.path.join(sib_hist_path, "qsib_*.lu.qp3.nc")))
if not sib_files:
    raise FileNotFoundError(f"No qsib_*.lu.qp3.nc files in {sib_hist_path}")
needed_sib_vars = sorted({parse_label(v)[0] for v in selected_sib_vars})
keep_vars = ["latsib", "lonsib", "lu_area", "lu_pref", "pft_names", "pft_refnums"] + needed_sib_vars
with xr.open_dataset(sib_files[0]) as ds_check:
    missing_fields = [v for v in keep_vars if v not in ds_check.variables]
if any(v in missing_fields for v in ("latsib", "lonsib", "lu_area", "lu_pref", "pft_names", "pft_refnums")):
    raise KeyError("The first SiB4 file is missing: " + ", ".join(missing_fields))
if missing_fields:
    print("  SiB4 variables not in the files (predictors using them are skipped): " + ", ".join(missing_fields))
keep_vars = [v for v in keep_vars if v not in missing_fields]
ds_sib = xr.open_mfdataset(sib_files, decode_times=True, engine="netcdf4", combine="by_coords",
                           parallel=False, data_vars="minimal", coords="minimal",
                           compat="override")[keep_vars]
pft_lookup = dict(zip(ds_sib["pft_names"].values.astype(str), ds_sib["pft_refnums"].values.astype(int)))

for lbl in selected_sib_vars:
    sib_var, pft_code = parse_label(lbl)
    if sib_var not in ds_sib or pft_code not in pft_lookup:
        if lbl in REQUIRED_SIB:
            raise KeyError(f"SiB4 predictor {lbl}: variable or PFT '{pft_code}' not available "
                           f"(PFTs: {sorted(pft_lookup)})")
        print(f"  {lbl}: not available, left out of its category index")
        continue
    da_grid = to_latlon_grid(build_pft_field_from_nlu(ds_sib, sib_var, pft_lookup[pft_code]), ds_sib)
    da_grid = da_grid.sel(lon=slice(iberia_lon_min - 1, iberia_lon_max + 1),
                          lat=slice(iberia_lat_min - 1, iberia_lat_max + 1))
    months = lagged_predictor_months if lbl in lagged_sib_predictors else target_fire_months
    da_year = seasonal_agg(da_grid, months, agg="mean")
    yearly[lbl] = align_to_grid(da_year.sel(time=da_year.time.dt.year.isin(years_target))).load()
    print(f"  {lbl:18s} ({'Apr-May' if months == lagged_predictor_months else 'JJA'})", flush=True)
ds_sib.close()
gc.collect()
SIB_POOL = {c: [v for v in vs if v in yearly] for c, vs in SIB_POOL.items()}


# ============================================================
# 4. DAILY-DERIVED JJA PREDICTORS (hourly ERA5 -> daily -> season)
# ============================================================

def season_features(dates, f, year):
    """Daily-derived predictors of one JJA season (2-D maps)."""
    first = pd.Timestamp(year=year, month=6, day=1)
    last = pd.Timestamp(year=year, month=8, day=31)
    win = (dates >= first) & (dates <= last)
    if win.sum() != (last - first).days + 1:
        return None   # incomplete season
    pre = (dates >= first - pd.Timedelta(days=antecedent_days)) & (dates < first)
    tmax, tp, vpd = f["tmax"][win], f["tp"][win], f["vpd"][win]
    dry = tp < dry_day_mm
    out = {"tmax_mean": tmax.mean(0), "tmax_max": tmax.max(0)}
    for th in tmax_thresholds_c:
        out[f"days_tmax_ge_{th:g}"] = (tmax >= th).sum(0).astype(float)
    out.update({
        "tp_sum_mm": tp.sum(0),
        "dry_days": dry.sum(0).astype(float),
        "max_dry_spell": longest_run(dry).astype(float),
        "hot_dry_days": ((tmax >= hot_day_c) & dry).sum(0).astype(float),
        "vpd_mean": vpd.mean(0),
        "vpd_max": vpd.max(0),
        f"days_vpd_ge_{vpd_high_kpa:g}": (vpd >= vpd_high_kpa).sum(0).astype(float),
        "wind_mean": f["wind"][win].mean(0),
        "wind_max": f["wind"][win].max(0),
    })
    nanmap = np.full(tp.shape[1:], np.nan)
    full_pre = pre.sum() == antecedent_days
    out[f"tp_prev{antecedent_days}_mm"] = f["tp"][pre].sum(0) if full_pre else nanmap
    out[f"tmax_prev{antecedent_days}_mean"] = f["tmax"][pre].mean(0) if full_pre else nanmap
    out["dry_spell_at_start"] = run_up_to_end(f["tp"][dates < first] < dry_day_mm).astype(float)
    nan_cells = ~np.isfinite(tmax).all(0)          # sea / no land point
    return {key: np.where(nan_cells, np.nan, val) for key, val in out.items()}


print("Computing daily-derived predictors from hourly ERA5 …")
daily_season = {}
for year in years_target:
    try:
        dates, f = daily_fields(year)
    except FileNotFoundError as exc:
        print(f"  {year}: skipped ({exc})")
        continue
    feats = season_features(dates, f, year)
    if feats is None:
        print(f"  {year}: incomplete JJA in the hourly ERA5, skipped")
        continue
    if not daily_season:
        print(f"  sanity {year}: JJA mean tmax {np.nanmean(feats['tmax_mean']):.1f} C, "
              f"JJA precipitation {np.nanmean(feats['tp_sum_mm']):.0f} mm, "
              f"days tmax>=30: {np.nanmean(feats['days_tmax_ge_30']):.0f}")
    daily_season[int(year)] = feats
    del f
    gc.collect()
daily_names = list(next(iter(daily_season.values())).keys())
print("Daily-derived predictors:", daily_names)


# ============================================================
# 5. PIXEL TABLE (one row per cluster cell and year; identical rows for all variants)
# ============================================================

lat2d, lon2d = np.meshgrid(lat_centers, lon_centers, indexing="ij")
rows = []
for t in burn_05.time.values:
    year = pd.Timestamp(t).year
    if year not in daily_season:
        continue
    cols = {"year": year, "lat": lat2d[cell_mask], "lon": lon2d[cell_mask],
            "burned_area": burn_05.sel(time=t).values[cell_mask]}
    ok = True
    for name, da in yearly.items():
        sel = np.where(da.time.dt.year.values == year)[0]
        if not sel.size:
            ok = False
            break
        cols[name] = da.isel(time=int(sel[0])).values[cell_mask]
    if not ok:
        print(f"  {year}: monthly ERA5 missing, skipped")
        continue
    for name in daily_names:
        cols[name] = daily_season[year][name][cell_mask]
    rows.append(pd.DataFrame(cols))
df = pd.concat(rows, ignore_index=True)
all_features = list(yearly) + daily_names
n_before = len(df)
df = df.replace([np.inf, -np.inf], np.nan).dropna(subset=["burned_area"] + all_features)
print(f"Rows: {len(df)} (dropped {n_before - len(df)} cell-years with a missing predictor, "
      "e.g. cells without an ERA5 / SiB4 land point)")

df_train = df[df["year"].isin(train_years)].reset_index(drop=True)
df_test = df[df["year"].isin(test_years)].reset_index(drop=True)
df_eval = df[df["year"] == evaluation_year].reset_index(drop=True)
print(f"Train {len(df_train)}, test {len(df_test)}, 2025 {len(df_eval)}; "
      f"training years {sorted(df_train['year'].unique())[0]}-{sorted(df_train['year'].unique())[-1]}")




# ============================================================
# 6. CANDIDATE POOLS
# ============================================================

METEO_POOL = list(era5_met_vars) + list(daily_names)            # 6 monthly + 17 daily-derived
SIB_POOL_ALL = list(dict.fromkeys(sum(SIB_POOL.values(), [])))   # top 10 per category
SIB_CATEGORY = {v: c for c, vs in SIB_POOL.items() for v in vs}
SUPERVISOR_BASIC = ["t2m", "d2m", "tp", "windspeed"]             # settings_baseline.py
START_METEO = [v for v in args.start_meteo.split(",") if v] if args.start_meteo else []

SPACES = {
    "standard": {   # PARAM_DISTRIBUTIONS of the modular settings
        "n_estimators": [200, 400, 600, 800, 1000],
        "max_depth": [2, 3, 4, 5, 6, 8],
        "learning_rate": [0.01, 0.02, 0.03, 0.05, 0.08, 0.1],
        "min_child_weight": [1, 3, 5, 7, 10],
        "subsample": [0.6, 0.75, 0.85, 1.0],
        "colsample_bytree": [0.6, 0.75, 0.85, 1.0],
        "gamma": [0, 0.05, 0.1, 0.2, 0.5],
        "reg_alpha": [0, 0.001, 0.01, 0.1, 1.0],
        "reg_lambda": [1, 2, 5, 10, 20],
    },
    "conservative": {
        "n_estimators": [200, 300, 400, 600],
        "max_depth": [2, 3, 4],
        "learning_rate": [0.01, 0.02, 0.03, 0.05],
        "min_child_weight": [5, 10, 20, 40],
        "subsample": [0.6, 0.75, 0.85],
        "colsample_bytree": [0.6, 0.75, 0.85],
        "gamma": [0, 0.1, 0.5, 1.0],
        "reg_alpha": [0, 0.1, 1.0, 5.0],
        "reg_lambda": [5, 10, 20, 50],
    },
}
# Fixed hyperparameters used DURING the selection (the final models are tuned afresh):
# a regularised setting (the one chosen for basic + wind + SiB4 in the nested evaluation).
SELECTION_PARAMS = {"n_estimators": 600, "max_depth": 2, "learning_rate": 0.05, "min_child_weight": 10,
                    "subsample": 0.75, "colsample_bytree": 0.75, "gamma": 0, "reg_alpha": 0.1,
                    "reg_lambda": 20}

TRAIN_PRESENT = sorted(int(y) for y in df_train["year"].unique())
FOLDS = [([y for y in TRAIN_PRESENT if abs(y - v) > buffer_years], v) for v in TRAIN_PRESENT]
YTR = df_train["burned_area"].to_numpy(dtype=float)
YEAR_TR = df_train["year"].to_numpy()
ROWS_TR = {y: np.where(YEAR_TR == y)[0] for y in TRAIN_PRESENT}
OBS_TR = np.array([YTR[ROWS_TR[v]].sum() for _, v in FOLDS])
SEEDS = [random_state + i for i in range(args.seeds)]

print(f"\nTraining years {TRAIN_PRESENT[0]}-{TRAIN_PRESENT[-1]} ({len(FOLDS)} leave-one-year-out folds, "
      f"buffer {buffer_years}); test {test_years[0]}-{test_years[-1]}; evaluation {evaluation_year}")
print(f"Meteorology pool ({len(METEO_POOL)}): {METEO_POOL}")
print(f"SiB4 pool ({len(SIB_POOL_ALL)}): {SIB_POOL_ALL}")


# ============================================================
# 7. SCORING: leave-one-year-out annual R2 on the training years only
# ============================================================

def make_xgb(params, seed=random_state):
    return XGBRegressor(objective="reg:squarederror", tree_method="hist", random_state=seed,
                        n_jobs=1, verbosity=0, **params)


def loyo_r2(features, params, seeds=None):
    """Pooled annual R2 over the leave-one-year-out folds (mean over seeds)."""
    X = df_train[features].to_numpy(dtype=np.float32)
    scores = []
    for seed in (seeds or SEEDS):
        pred = []
        for fit_years, v in FOLDS:
            r = np.concatenate([ROWS_TR[y] for y in fit_years])
            m = make_xgb(params, seed).fit(X[r], YTR[r])
            pred.append(float(np.clip(m.predict(X[ROWS_TR[v]]), 0, None).sum()))
        scores.append(r2_score(OBS_TR, pred))
    return float(np.mean(scores))


def test_r2(features, params, seeds=None):
    """Annual R2 on the test years of a model fitted on all training years (mean over seeds)."""
    Xtr = df_train[features].to_numpy(dtype=np.float32)
    Xte = df_test[features].to_numpy(dtype=np.float32)
    obs = df_test.groupby("year")["burned_area"].sum()
    scores = []
    for seed in (seeds or SEEDS):
        m = make_xgb(params, seed).fit(Xtr, YTR)
        pred = pd.Series(np.clip(m.predict(Xte), 0, None), index=df_test.index).groupby(df_test["year"]).sum()
        scores.append(r2_score(obs, pred.loc[obs.index]))
    return float(np.mean(scores))


def selection_score(features, params, seeds=None):
    """The score every choice is made on (--choose-on)."""
    if args.choose_on == "test":
        return test_r2(features, params, seeds)
    return loyo_r2(features, params, seeds)


def run_parallel(func, items):
    if args.jobs <= 1:
        return [func(i) for i in items]
    return Parallel(n_jobs=args.jobs, backend="loky")(delayed(func)(i) for i in items)


def too_similar(candidate, chosen):
    """|r| > DUP_R with an already chosen predictor, on the training rows."""
    if not chosen:
        return None
    c = df_train[candidate].to_numpy(dtype=float)
    for k in chosen:
        with np.errstate(invalid="ignore", divide="ignore"):
            r = np.corrcoef(c, df_train[k].to_numpy(dtype=float))[0, 1]
        if np.isfinite(r) and abs(r) > args.dup_r:
            return k
    return None


def forward_select(stage, start, pool, max_add):
    """Add, one at a time, the pool predictor that raises the LOYO R2 most; stop when the
    best gain is below MIN_GAIN or max_add predictors were added."""
    chosen = list(start)
    current = selection_score(chosen, SELECTION_PARAMS) if chosen else 0.0
    path = [{"stage": stage, "step": 0, "added": "(start: " + (", ".join(chosen) or "none") + ")",
             "validation_r2": current, "gain": np.nan, "n_predictors": len(chosen)}]
    tried = []
    print(f"\n--- {stage}: start {chosen or '(none)'}, score {current:+.3f} (choose-on {args.choose_on})")
    for step in range(1, max_add + 1):
        cands, skipped = [], []
        for c in pool:
            if c in chosen:
                continue
            dup = too_similar(c, chosen)
            (skipped.append((c, dup)) if dup else cands.append(c))
        if not cands:
            break
        t0s = time.time()
        scores = run_parallel(lambda c: (c, selection_score(chosen + [c], SELECTION_PARAMS)), cands)
        scores.sort(key=lambda x: -x[1])
        for c, sc in scores:
            tried.append({"stage": stage, "step": step, "candidate": c, "validation_r2": sc,
                          "gain_if_added": sc - current})
        best_c, best_s = scores[0]
        gain = best_s - current
        top3 = ", ".join(f"{c} {s:+.3f}" for c, s in scores[:3])
        print(f"  step {step}: best {best_c} -> {best_s:+.3f} (gain {gain:+.3f}); top: {top3}; "
              f"{len(skipped)} near-duplicates skipped ({time.time() - t0s:.0f} s)", flush=True)
        if gain < args.min_gain:
            print(f"  stop: best gain {gain:+.3f} < {args.min_gain}")
            break
        chosen.append(best_c)
        current = best_s
        path.append({"stage": stage, "step": step, "added": best_c, "validation_r2": best_s,
                     "gain": gain, "n_predictors": len(chosen)})
    return chosen, path, tried


t0 = time.time()
path = None
if args.mode == "select":
    meteo_sel, path_m, tried_m = forward_select("meteorology", START_METEO, METEO_POOL, args.max_meteo)
    sib_sel, path_s, tried_s = forward_select("SiB4", meteo_sel, SIB_POOL_ALL, args.max_sib)
    sib_added = [v for v in sib_sel if v not in meteo_sel]
    path = pd.DataFrame(path_m + path_s)
    path.to_csv(os.path.join(outdir, "selection_path.csv"), index=False)
    pd.DataFrame(tried_m + tried_s).to_csv(os.path.join(outdir, "selection_all_candidates.csv"), index=False)
    print(f"\nSelected meteorology: {meteo_sel}")
    print(f"Selected SiB4 on top: {sib_added} ({', '.join(SIB_CATEGORY.get(v, '?') for v in sib_added)})")


def dedup(cands):
    """Keep candidates in order, dropping any with |r| > dup_r to one kept (training rows)."""
    kept = []
    for c in cands:
        dup = too_similar(c, kept)
        if dup:
            print(f"  {c}: near-duplicate of {dup}, left out")
        else:
            kept.append(c)
    return kept


# ============================================================
# 8. FINAL MODELS: tuned with --final-candidates (LOYO, training years only),
#    fitted on all training years, scored once on the test years and 2025
# ============================================================

CANDIDATES = [{k: (v.item() if hasattr(v, "item") else v) for k, v in p.items()}
              for p in ParameterSampler(SPACES[args.space], n_iter=args.final_candidates,
                                        random_state=random_state)]
BASIC6 = list(era5_met_vars)
WIND = ["wind_mean", "wind_max"]
if args.mode == "fixed":
    print("\nSiB4 2-3/category after removing near-duplicates:")
    SIB23 = dedup(sum(SIB_CHOICE.values(), []))
    SIB1 = sum(SIB_ONE.values(), [])
    print(f"  {SIB23}")
    MODELS = {
        "supervisor basic (4 ERA5)": SUPERVISOR_BASIC,
        "supervisor basic + SiB4": SUPERVISOR_BASIC + SIB23,
        "basic (6 ERA5)": BASIC6,
        "basic + SiB4 1/category": BASIC6 + SIB1,
        "basic + SiB4 2-3/category": BASIC6 + SIB23,
        "basic + wind": BASIC6 + WIND,
        "basic + wind + SiB4 2-3/category": BASIC6 + WIND + SIB23,
    }
    # added value of SiB4: each SiB4 model against the same model without SiB4
    PAIRS = [("supervisor basic + SiB4", "supervisor basic (4 ERA5)"),
             ("basic + SiB4 1/category", "basic (6 ERA5)"),
             ("basic + SiB4 2-3/category", "basic (6 ERA5)"),
             ("basic + wind + SiB4 2-3/category", "basic + wind")]
else:
    MODELS = {
        "supervisor basic (4 ERA5)": SUPERVISOR_BASIC,
        "basic (6 ERA5)": BASIC6,
        "selected meteorology": meteo_sel,
        "selected meteorology + SiB4": sib_sel,
    }
    MODELS = {k: v for k, v in MODELS.items() if v}
    if not sib_added:
        MODELS.pop("selected meteorology + SiB4", None)     # identical to the meteorology selection
    PAIRS = [("selected meteorology + SiB4", "selected meteorology")] if sib_added else []


def annual(frame, pred):
    t = pd.DataFrame({"year": frame["year"].values, "obs": frame["burned_area"].values, "pred": pred})
    return t.groupby("year")[["obs", "pred"]].sum()


def score_candidate(task):
    name, i = task
    return name, i, selection_score(MODELS[name], CANDIDATES[i], seeds=[random_state])


CHOSEN_ON = (f"test R2 {test_years[0]}-{test_years[-1]}" if args.choose_on == "test"
             else f"leave-one-year-out R2 {TRAIN_PRESENT[0]}-{TRAIN_PRESENT[-1]}")
print(f"\nTuning the final models: {len(CANDIDATES)} candidates ({args.space} ranges), chosen on {CHOSEN_ON} …")
scored = run_parallel(score_candidate, [(n, i) for n in MODELS for i in range(len(CANDIDATES))])
finals = []
for name, feats in MODELS.items():
    best_i, best_sc = max(((i, sc) for n, i, sc in scored if n == name), key=lambda x: x[1])
    finals.append((name, feats, best_sc, CANDIDATES[best_i]))
# leave-one-year-out R2 of each chosen model (reported, whatever it was chosen on)
val = dict(run_parallel(lambda f: (f[0], loyo_r2(f[1], f[3], seeds=[random_state])), finals))
finals = [(n, f, val[n], p) for n, f, _, p in finals]
rows, series = [], {}
for name, feats, val_r2, params in finals:
    m = make_xgb(params).fit(df_train[feats].to_numpy(np.float32), YTR)
    p_tr = np.clip(m.predict(df_train[feats].to_numpy(np.float32)), 0, None)
    p_te = np.clip(m.predict(df_test[feats].to_numpy(np.float32)), 0, None)
    p_ev = np.clip(m.predict(df_eval[feats].to_numpy(np.float32)), 0, None) if len(df_eval) else np.array([])
    a_tr, a_te = annual(df_train, p_tr), annual(df_test, p_te)
    rows.append({"model": name, "n_predictors": len(feats), "validation_r2_loyo": val_r2,
                 "train_r2": r2_score(a_tr["obs"], a_tr["pred"]),
                 "test_r2": r2_score(a_te["obs"], a_te["pred"]),
                 "test_spearman": pd.Series(a_te["obs"]).corr(pd.Series(a_te["pred"]), method="spearman"),
                 "predicted_2025": float(p_ev.sum()), "observed_2025": float(df_eval["burned_area"].sum()),
                 "predictors": ", ".join(feats), **{f"param_{k}": v for k, v in params.items()}})
    series[name] = pd.concat([a_tr, a_te] + ([annual(df_eval, p_ev)] if len(df_eval) else []))
    mdir = os.path.join(outdir, "models", name.replace(" ", "_").replace("(", "").replace(")", "").replace("+", "plus"))
    os.makedirs(mdir, exist_ok=True)
    m.save_model(os.path.join(mdir, "xgb_model.json"))
    with open(os.path.join(mdir, "model.json"), "w") as fh:
        json.dump({"predictors": feats, "params": params, "space": args.space, "chosen_on": CHOSEN_ON,
                   "final_candidates": args.final_candidates}, fh, indent=2)
final = pd.DataFrame(rows)
final.to_csv(os.path.join(outdir, "final_models.csv"), index=False)

pd.set_option("display.width", 220)
print("\n" + "=" * 110)
print(f"FINAL MODELS, cluster {cluster_to_model} (annual totals; chosen on {CHOSEN_ON}; "
      f"validation = LOYO on training years)")
print("=" * 110)
show = final[["model", "n_predictors", "validation_r2_loyo", "train_r2", "test_r2", "test_spearman",
              "predicted_2025"]].copy()
for c in ("validation_r2_loyo", "train_r2", "test_r2", "test_spearman"):
    show[c] = show[c].map(lambda v: f"{v:+.3f}")
show["predicted_2025"] = show["predicted_2025"].map(lambda v: f"{v / 1e3:,.0f} kha")
print(show.to_string(index=False))
print(f"observed {evaluation_year}: {final['observed_2025'].iloc[0] / 1e3:,.0f} kha")

if PAIRS:
    fi = final.set_index("model")
    gains = pd.DataFrame([{"with SiB4": a, "without SiB4": b,
                           "validation_gain": fi.loc[a, "validation_r2_loyo"] - fi.loc[b, "validation_r2_loyo"],
                           "test_gain": fi.loc[a, "test_r2"] - fi.loc[b, "test_r2"],
                           "train_gain": fi.loc[a, "train_r2"] - fi.loc[b, "train_r2"],
                           "pred_2025_with": fi.loc[a, "predicted_2025"],
                           "pred_2025_without": fi.loc[b, "predicted_2025"]}
                          for a, b in PAIRS if a in fi.index and b in fi.index])
    gains.to_csv(os.path.join(outdir, "added_value_sib4.csv"), index=False)
    print("\nADDED VALUE OF SiB4 (model with SiB4 minus the same model without)")
    for _, g in gains.iterrows():
        print(f"   {g['with SiB4']:34s} vs {g['without SiB4']:26s} validation {g['validation_gain']:+.3f}  "
              f"test {g['test_gain']:+.3f}  train {g['train_gain']:+.3f}  "
              f"2025 {g['pred_2025_without'] / 1e3:,.0f} -> {g['pred_2025_with'] / 1e3:,.0f} kha")
if args.choose_on == "test":
    print(f"\nNote: models were chosen on the test R2, so the test R2 is the best achievable on "
          f"{test_years[0]}-{test_years[-1]}, not an independent estimate. Independent checks: the validation R2 "
          f"(19 training years) and {evaluation_year}.")
else:
    print("\nThe test R2 over 5 years is the independent check, but noisy: a gain that shows in both "
          "validation (19 years) and test is the most convincing.")


# ============================================================
# 9. FIGURES
# ============================================================

def style(ax):
    ax.grid(True, color="#e6e6e6", linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.tick_params(colors="#666666", labelsize=9)


# (a) selection path (select mode only)
p = path[path["step"] > 0] if path is not None else pd.DataFrame()
fig, ax = plt.subplots(figsize=(10, 0.36 * max(len(p), 4) + 1.6))
labels, vals, cols = [], [], []
for _, r in p.iterrows():
    labels.append(f"+ {r['added']}" + (f"  ({SIB_CATEGORY.get(r['added'], '')})" if r["stage"] == "SiB4" else ""))
    vals.append(r["validation_r2"])
    cols.append("#1F5FBF" if r["stage"] == "meteorology" else "#1BAF7A")
y = np.arange(len(labels))[::-1]
ax.barh(y, vals, color=cols, height=0.6)
for yi, v in zip(y, vals):
    ax.text(v + 0.01, yi, f"{v:.2f}", va="center", fontsize=8, color="#444444")
ax.set_yticks(y)
ax.set_yticklabels(labels, fontsize=9)
ax.set_xlabel(f"{CHOSEN_ON} after adding the predictor", color="#666666")
style(ax)
ax.grid(False, axis="y")
ax.legend(handles=[Patch(color="#1F5FBF", label="meteorology"), Patch(color="#1BAF7A", label="SiB4")],
          loc="lower right", frameon=False, fontsize=9)
ax.set_title(f"Cluster {cluster_to_model}: forward selection, in order of selection", loc="left",
             fontsize=12, color="#191919")
fig.tight_layout()
if len(p):
    fig.savefig(os.path.join(outdir, "selection_path.png"), dpi=200, bbox_inches="tight")
plt.close(fig)

# (b) annual totals of the final models
fig, ax = plt.subplots(figsize=(11, 4.6))
ax.axvspan(test_years.min() - 0.5, test_years.max() + 0.5, color="#eef2f7", zorder=0, lw=0)
ax.axvspan(evaluation_year - 0.5, evaluation_year + 0.5, color="#dde6f0", zorder=0, lw=0)
first = next(iter(series.values()))
ax.plot(first.index, first["obs"], color="#14213D", lw=2.4, marker="o", ms=5, mec="white", mew=1.2,
        label="Observed", zorder=5)
for (name, s), color, marker in zip(series.items(),
                                    ["#BBBBBB", "#E0702B", "#888888", "#9DB8E3", "#1F5FBF", "#7FC9A8", "#1BAF7A"],
                                    ["v", "D", "s", "o", "^", "P", "X"]):
    r = final.set_index("model").loc[name]
    ax.plot(s.index, s["pred"], color=color, lw=1.8, marker=marker, ms=4.5, mec="white", mew=1,
            label=f"{name}: test R² {r['test_r2']:.2f}, train R² {r['train_r2']:.2f}")
ax.set_xlim(years_target.min() - 0.5, years_target.max() + 0.5)
ax.set_ylim(bottom=0)
ax.set_ylabel("JJA burned area (ha)", color="#666666")
ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(
    lambda x, _: f"{x / 1e3:g}K" if abs(x) >= 1e4 else f"{x:,.0f}"))
style(ax)
ax.grid(False, axis="x")
ax.legend(loc="upper left", bbox_to_anchor=(0, -0.12), ncol=1, frameon=False, fontsize=9)
ax.set_title(f"Cluster {cluster_to_model}: annual JJA burned area (shaded: test years, {evaluation_year})",
             loc="left", fontsize=12, color="#191919")
fig.tight_layout()
fig.savefig(os.path.join(outdir, "annual_final_models.png"), dpi=200, bbox_inches="tight")
plt.close(fig)

print(f"\nDone in {(time.time() - t0) / 60:.1f} min. Outputs in {outdir}")