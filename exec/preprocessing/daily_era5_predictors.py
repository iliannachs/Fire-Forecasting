"""Legacy hourly ERA5 driver features on the model grid."""
import calendar
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

from exec.data.reader import mask_fill_values


NAMES = {
    "t": ("tm", "t2m", "t2", "tair"),
    "td": ("d2m", "td2m", "dewpoint"),
    "q": ("sh", "q2m", "q", "spechum"),
    "ps": ("ps", "sp", "psurf", "pres"),
    "tp": ("tp", "prec", "precip", "pr"),
    "lspr": ("lspr_scaled", "lspr"),
    "cupr": ("cupr_scaled", "cupr"),
    "wind": ("spdm", "windspeed", "ws10", "wind"),
    "u": ("u10", "uwind"),
    "v": ("v10", "vwind"),
}
POINT_DIMS = ("nsib", "landpoints", "npoints", "landpoint")


def feature_names(config):
    return (
        ["tmax_mean", "tmax_max"]
        + [f"days_tmax_ge_{value:g}" for value in config["tmax_thresholds_c"]]
        + [
            "tp_sum_mm", "dry_days", "max_dry_spell", "hot_dry_days",
            "vpd_mean", "vpd_max", f"days_vpd_ge_{config['vpd_high_kpa']:g}",
            "wind_mean", "wind_max",
            f"tp_prev{config['antecedent_days']}_mm",
            f"tmax_prev{config['antecedent_days']}_mean", "dry_spell_at_start",
        ]
    )


def precipitation_factor(units, step_hours):
    units = str(units).replace(" ", "").lower()
    if any(token in units for token in ("s-1", "/s", "s**-1", "s^-1")):
        return 3600.0 * step_hours
    if units in ("m", "mofwaterequivalent"):
        return 1000.0
    if units in ("mm", "kgm-2", "kgm**-2"):
        return 1.0
    raise ValueError(f"Unknown hourly precipitation units {units!r}.")


def _first(ds, name):
    return next((value for value in NAMES[name] if value in ds), None)


def _longest_run(mask):
    run = np.zeros(mask.shape[1:], dtype=int)
    best = np.zeros_like(run)
    for day in mask:
        run = np.where(day, run + 1, 0)
        best = np.maximum(best, run)
    return best


def seasonal_features(daily, year, config):
    first = pd.Timestamp(year=year, month=6, day=1)
    last = pd.Timestamp(year=year, month=8, day=31)
    previous = first - pd.Timedelta(days=config["antecedent_days"])
    expected = pd.date_range(previous, last, freq="1D")
    if not expected.isin(pd.DatetimeIndex(daily.time.values)).all():
        raise ValueError(f"Missing daily ERA5 data for the {year} season or antecedent period.")
    season = daily.sel(time=slice(first, last))
    antecedent = daily.sel(time=slice(previous, first - pd.Timedelta(days=1)))
    before = daily.sel(time=slice(None, first - pd.Timedelta(days=1)))
    tmax, tp, vpd, wind = (season[name] for name in ("tmax", "tp", "vpd", "wind"))
    valid_t = np.isfinite(tmax).all("time")
    valid_tp = np.isfinite(tp).all("time")
    dry = tp < config["dry_day_mm"]
    out = {
        "tmax_mean": tmax.mean("time", skipna=False),
        "tmax_max": tmax.max("time", skipna=False),
        "tp_sum_mm": tp.sum("time", skipna=False),
        "dry_days": dry.sum("time").where(valid_tp),
        "max_dry_spell": xr.DataArray(
            _longest_run(dry.values), dims=("lat", "lon"),
            coords={"lat": tp.lat, "lon": tp.lon},
        ).where(valid_tp),
        "hot_dry_days": ((tmax >= config["hot_day_c"]) & dry).sum("time").where(
            valid_t & valid_tp
        ),
        "vpd_mean": vpd.mean("time", skipna=False),
        "vpd_max": vpd.max("time", skipna=False),
        f"days_vpd_ge_{config['vpd_high_kpa']:g}": (
            vpd >= config["vpd_high_kpa"]
        ).sum("time").where(np.isfinite(vpd).all("time")),
        "wind_mean": wind.mean("time", skipna=False),
        "wind_max": wind.max("time", skipna=False),
        f"tp_prev{config['antecedent_days']}_mm": antecedent.tp.sum("time", skipna=False),
        f"tmax_prev{config['antecedent_days']}_mean": antecedent.tmax.mean("time", skipna=False),
    }
    for threshold in config["tmax_thresholds_c"]:
        out[f"days_tmax_ge_{threshold:g}"] = (tmax >= threshold).sum("time").where(valid_t)
    run = np.zeros(before.tp.shape[1:], dtype=int)
    for day in (before.tp < config["dry_day_mm"]).values:
        run = np.where(day, run + 1, 0)
    out["dry_spell_at_start"] = xr.DataArray(
        run, dims=("lat", "lon"), coords={"lat": tp.lat, "lon": tp.lon},
    ).where(np.isfinite(before.tp).all("time"))
    return xr.Dataset({name: out[name] for name in feature_names(config)}).expand_dims(
        time=[pd.Timestamp(year=year, month=1, day=1)]
    )


class DailyEra5Predictors:
    def __init__(self, settings, preprocessor):
        self.s = settings
        self.pre = preprocessor
        self.config = settings.DAILY_ERA5_SETTINGS

    def fields(self):
        grid = self.pre.burn_05
        years = []
        for year in self.s.YEARS_TARGET:
            key = {
                "year": year, "root": str(self.s.HOURLY_ERA5_DIR),
                "pattern": self.s.HOURLY_ERA5_PATTERN, "config": self.config,
                "lat": grid.lat.values.tolist(), "lon": grid.lon.values.tolist(),
                "resolution": self.s.GRID_RESOLUTION,
            }
            years.append(self.pre.cache.get_or_compute(
                "daily_era5", key, lambda year=year: self._year(year)
            ))
        result = xr.concat(years, dim="time")
        all_names = feature_names(self.config)
        subset = getattr(self.s, "DAILY_ERA5_FEATURES", None)
        selected = all_names if subset is None else list(subset)
        unknown = sorted(set(selected) - set(all_names))
        if unknown:
            raise ValueError(f"Unknown DAILY_ERA5_FEATURES: {unknown}")
        if len(selected) != len(set(selected)):
            raise ValueError("DAILY_ERA5_FEATURES contains duplicate names.")
        return {name: result[name] for name in selected}

    def _year(self, year):
        parts = [self._month(year, month) for month in (5, 6, 7, 8)]
        hourly = xr.concat(parts, dim="time")
        daily = xr.Dataset({
            "tmax": hourly.t.resample(time="1D").max(skipna=False),
            "tp": hourly.tp.resample(time="1D").sum(skipna=False),
            "wind": hourly.wind.resample(time="1D").mean(skipna=False),
        })
        t = hourly.t.resample(time="1D").mean(skipna=False)
        td = hourly.td.resample(time="1D").mean(skipna=False)
        daily["vpd"] = (
            0.6108 * np.exp(17.27 * t / (t + 237.3))
            - 0.6108 * np.exp(17.27 * td / (td + 237.3))
        ).clip(min=0)
        return seasonal_features(daily, year, self.config)

    def _month(self, year, month):
        path = Path(self.s.HOURLY_ERA5_DIR) / self.s.HOURLY_ERA5_PATTERN.format(
            year=year, month=month
        )
        if not path.exists():
            raise FileNotFoundError(f"Missing hourly ERA5 candidate input: {path}")
        with xr.open_dataset(path, decode_times=False) as ds:
            tname = _first(ds, "t")
            if tname is None:
                raise KeyError(f"No temperature variable in {path}")
            point = next((name for name in POINT_DIMS if name in ds[tname].dims), None)
            if point is None or len(ds[tname].dims) != 2:
                raise ValueError(f"Unsupported hourly temperature dimensions in {path}")
            time = next(dim for dim in ds[tname].dims if dim != point)
            n = ds.sizes[time]
            days = calendar.monthrange(year, month)[1]
            if n == 0 or n % days:
                raise ValueError(f"Incomplete hourly ERA5 month: {path}")
            step_hours = 24 / (n // days)
            timestamps = pd.date_range(
                pd.Timestamp(year=year, month=month, day=1)
                + pd.Timedelta(hours=step_hours / 2),
                periods=n, freq=pd.Timedelta(hours=step_hours),
            )
            if all(name in ds for name in ("year", "month", "day")):
                actual = pd.to_datetime({
                    name: np.asarray(ds[name].values) for name in ("year", "month", "day")
                })
                if not np.array_equal(pd.DatetimeIndex(actual).normalize(), timestamps.normalize()):
                    raise ValueError(f"Hourly ERA5 date variables do not match {path}")

            lat = np.asarray(ds.latsib.values).reshape(-1, ds.sizes[point])[0]
            lon = np.asarray(ds.lonsib.values).reshape(-1, ds.sizes[point])[0]
            lon = np.where(lon > 180, lon - 360, lon)
            glat, glon = self.pre.burn_05.lat.values, self.pre.burn_05.lon.values
            indices = np.full((len(glat), len(glon)), -1, dtype=int)
            for idx, (la, lo) in enumerate(zip(lat, lon)):
                i, j = np.abs(glat - la).argmin(), np.abs(glon - lo).argmin()
                if abs(glat[i] - la) <= self.s.GRID_RESOLUTION / 2 and abs(glon[j] - lo) <= self.s.GRID_RESOLUTION / 2:
                    indices[i, j] = idx
            valid = indices >= 0
            selected = np.unique(indices[valid])
            if not selected.size:
                raise ValueError(f"No ERA5 land points match the model grid in {path}")

            def read(name):
                source = mask_fill_values(ds[name]).isel({point: selected})
                values = source.transpose(time, point).values.astype(float)
                mapped = np.full((n, len(glat), len(glon)), np.nan)
                mapped[:, valid] = values[:, np.searchsorted(selected, indices[valid])]
                return mapped

            t = read(tname)
            if np.nanmean(t) > 100:
                t -= 273.15
            tdname = _first(ds, "td")
            if tdname:
                td = read(tdname)
                if np.nanmean(td) > 100:
                    td -= 273.15
            elif _first(ds, "q") and _first(ds, "ps"):
                q, ps = read(_first(ds, "q")), read(_first(ds, "ps"))
                if np.nanmean(q) > 1:
                    q /= 1000.0
                if np.nanmean(ps) < 2000:
                    ps *= 100.0
                e = q * ps / (0.622 + 0.378 * q) / 1000.0
                log = np.log(np.clip(e, 1e-6, None) / 0.6108)
                td = 237.3 * log / (17.27 - log)
            else:
                raise KeyError(f"No dewpoint or specific humidity and pressure in {path}")
            tpname = _first(ds, "tp")
            if tpname:
                tp = read(tpname) * precipitation_factor(ds[tpname].attrs.get("units", ""), step_hours)
            elif _first(ds, "lspr") and _first(ds, "cupr"):
                left, right = _first(ds, "lspr"), _first(ds, "cupr")
                factor = precipitation_factor(ds[left].attrs.get("units", ""), step_hours)
                if precipitation_factor(ds[right].attrs.get("units", ""), step_hours) != factor:
                    raise ValueError(f"Precipitation components have different units in {path}")
                tp = (read(left) + read(right)) * factor
            else:
                raise KeyError(f"No precipitation in {path}")
            windname = _first(ds, "wind")
            if windname:
                wind = read(windname)
            elif _first(ds, "u") and _first(ds, "v"):
                wind = np.hypot(read(_first(ds, "u")), read(_first(ds, "v")))
            else:
                raise KeyError(f"No wind speed or components in {path}")
            return xr.Dataset(
                {name: (("time", "lat", "lon"), value)
                 for name, value in (("t", t), ("td", td), ("tp", tp), ("wind", wind))},
                coords={"time": timestamps, "lat": glat, "lon": glon},
            )

    def historical_daily_fields(self, year):
        """Return hourly ERA5 resampled to daily fields for antecedent periods."""
        parts = [self._month(year, month) for month in (5, 6, 7, 8)]
        hourly = xr.concat(parts, dim="time")
        daily = xr.Dataset({
            "tmax": hourly.t.resample(time="1D").max(skipna=False),
            "tp": hourly.tp.resample(time="1D").sum(skipna=False),
            "wind": hourly.wind.resample(time="1D").mean(skipna=False),
        })
        t = hourly.t.resample(time="1D").mean(skipna=False)
        td = hourly.td.resample(time="1D").mean(skipna=False)
        daily["vpd"] = (
            0.6108 * np.exp(17.27 * t / (t + 237.3))
            - 0.6108 * np.exp(17.27 * td / (td + 237.3))
        ).clip(min=0)
        return daily
