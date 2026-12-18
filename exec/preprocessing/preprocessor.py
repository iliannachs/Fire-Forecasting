"""
Preprocessing: target burned-area grid, fire-regime clusters, yearly predictor
fields and the pixel tables used for training/testing.

Expensive steps are cached (see exec/cache.py) and only recomputed when the
cache file is missing or OVERWRITE_CACHE = True.
"""
import numpy as np
import pandas as pd
import xarray as xr
from scipy import ndimage
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

from exec.data.reader import get_time_name, mask_fill_values


def seasonal_agg(da, months, agg="mean"):
    """Aggregate the given calendar months of every year (mean or sum)."""
    tname = get_time_name(da)
    da_s = da.sel({tname: da[tname].dt.month.isin(months)})
    if agg == "sum":
        out = da_s.groupby(da_s[tname].dt.year).sum(tname)
    else:
        out = da_s.groupby(da_s[tname].dt.year).mean(tname)
    out = out.rename({"year": "time"})
    out = out.assign_coords(time=pd.to_datetime(out["time"].values, format="%Y"))
    return out


def monthly_aggregate(da, agg="mean"):
    """Reduce sub-monthly values to one value per calendar month."""
    tname = get_time_name(da)
    periods = pd.DatetimeIndex(da[tname].values).to_period("M")
    values = []
    for period in sorted(periods.unique()):
        indices = np.flatnonzero(periods == period)
        subset = da.isel({tname: indices})
        if agg == "sum":
            value = subset.sum(tname, skipna=True)
        else:
            value = subset.mean(tname, skipna=True)
        value.attrs = da.attrs.copy()
        values.append(value.expand_dims(time=[period.to_timestamp()]))
    if not values:
        raise ValueError("Cannot aggregate an empty time series.")
    result = xr.concat(values, dim="time")
    result.name = da.name
    result.attrs = da.attrs.copy()
    return result


def parse_label(label):
    """'cwt_stem_enf' -> ('cwt_stem', 'enf')."""
    parts = label.split("_")
    return "_".join(parts[:-1]), parts[-1]


def build_pft_field_from_nlu(ds, varname, target_refnum, require_valid=False):
    """Area-weighted sum of a land-unit variable over all land units of one PFT.

    An absent PFT is a valid zero contribution, not missing data.  A PFT that
    is present but for which the variable itself is unavailable remains NaN.
    """
    da = mask_fill_values(ds[varname])
    mask = ds["lu_pref"] == target_refnum
    weighted = (da * ds["lu_area"]).where(mask)
    result = weighted.sum(
        "nlu", skipna=True, min_count=1 if require_valid else None
    )
    pft_present = mask.any("nlu")
    if require_valid:
        result = result.where(pft_present, np.nan)
    else:
        result = result.where(pft_present, 0.0)
    return result


def to_latlon_grid(da_land, ds_sib):
    """Convert SiB4 land points to a regular lat/lon grid."""
    lat = np.asarray(ds_sib["latsib"].data)
    lon = np.asarray(ds_sib["lonsib"].data)

    pairs = np.column_stack([lat, lon])
    _, unique_idx = np.unique(pairs, axis=0, return_index=True)
    unique_idx = np.sort(unique_idx)

    da_land = da_land.isel(landpoints=unique_idx)
    da_land = da_land.assign_coords(
        lat=("landpoints", lat[unique_idx]),
        lon=("landpoints", lon[unique_idx]),
    )

    return (
        da_land.set_index(landpoints=["lat", "lon"])
        .unstack("landpoints")
        .sortby("lat")
        .sortby("lon")
    )

class Preprocessor:
    """Builds everything that is needed before a model can be trained."""

    def __init__(self, settings, reader, cache):
        self.s = settings
        self.reader = reader
        self.cache = cache
        self.burn_05 = None   # burned area on the 0.5 degree grid (target)
        self.cluster = None   # fire-regime cluster map

    # ------------------------------------------------------------
    # helpers (grid alignment)
    # ------------------------------------------------------------
    def _align_to_burn_grid(self, da):
        """Nearest-neighbour regridding of a predictor onto the burned-area grid."""
        burn = self.burn_05
        da2 = da.sel(lat=burn.lat, lon=burn.lon, method="nearest")
        da2 = da2.assign_coords(lat=burn.lat.values, lon=burn.lon.values)
        if "time" in da2.dims:
            return da2.transpose("time", "lat", "lon")
        return da2.transpose("lat", "lon")

    def _safe_2d(self, da):
        return (
            da.squeeze(drop=True)
            .assign_coords(lat=self.burn_05.lat.values, lon=self.burn_05.lon.values)
            .transpose("lat", "lon")
        )

    def _domain_key(self):
        s = self.s
        return {
            "lon": [s.IBERIA_LON_MIN, s.IBERIA_LON_MAX],
            "lat": [s.IBERIA_LAT_MIN, s.IBERIA_LAT_MAX],
            "years": list(s.YEARS_TARGET),
        }

    # ------------------------------------------------------------
    # 1. MODIS burned area on the 0.5 degree grid
    # ------------------------------------------------------------
    def burned_area_grid(self):
        key = {
            **self._domain_key(),
            "modis": [str(p) for p in self.s.MODIS_PATHS],
            "res": self.s.GRID_RESOLUTION,
            "months": list(self.s.TARGET_FIRE_MONTHS),
        }
        self.burn_05 = self.cache.get_or_compute(
            "burned_area_0.5deg", key, self._compute_burned_area_grid
        )
        return self.burn_05

    def _compute_burned_area_grid(self):
        s = self.s
        burn_da = self.reader.read_modis_burn_date()

        dlat = float(abs(burn_da.lat.diff("lat").median()))
        dlon = float(abs(burn_da.lon.diff("lon").median()))

        # Pixel area (ha) from spherical geometry: dy = R dlat, dx = R dlon cos(lat)
        R = 6371000.0
        deg2rad = np.pi / 180.0
        dy = R * deg2rad * dlat
        dx = R * deg2rad * dlon * np.cos(np.deg2rad(burn_da.lat))
        pixel_area_ha = (dx * dy) / 1e4

        res = s.GRID_RESOLUTION
        lat_edges = np.arange(s.IBERIA_LAT_MIN, s.IBERIA_LAT_MAX + res, res)
        lon_edges = np.arange(s.IBERIA_LON_MIN, s.IBERIA_LON_MAX + res, res)
        lat_centers = lat_edges[:-1] + res / 2
        lon_centers = lon_edges[:-1] + res / 2

        burn_maps_05 = []
        for year in s.YEARS_TARGET:
            jja = burn_da.sel(
                time=(
                    (burn_da.time.dt.year == year)
                    & (burn_da.time.dt.month.isin(s.TARGET_FIRE_MONTHS))
                )
            )
            if jja.time.size == 0:
                continue

            # A pixel counts as burned once if it burned on any day of the season.
            burned_any = (jja > 0).any("time")
            burned_area_native_ha = burned_any * pixel_area_ha

            ba_lon = burned_area_native_ha.groupby_bins(
                "lon", lon_edges, labels=lon_centers
            ).sum()
            ba05 = ba_lon.groupby_bins("lat", lat_edges, labels=lat_centers).sum()
            ba05 = ba05.rename({"lat_bins": "lat", "lon_bins": "lon"}).transpose("lat", "lon")

            burn_maps_05.append(
                ba05.assign_coords(time=pd.Timestamp(f"{year}-01-01")).expand_dims("time")
            )

        burn_05 = xr.concat(burn_maps_05, dim="time").sortby("lat").sortby("lon")
        return burn_05.load()

    # ------------------------------------------------------------
    # 2. Fire-regime clusters (K-means on training years only)
    # ------------------------------------------------------------
    def fire_clusters(self):
        s = self.s
        key = {
            **self._domain_key(),
            "modis": [str(p) for p in s.MODIS_PATHS],
            "res": s.GRID_RESOLUTION,
            "months": list(s.TARGET_FIRE_MONTHS),
            "train_years": list(s.TRAIN_YEARS),
            "k": s.K,
            "target_cluster": s.TARGET_CLUSTER,
            "keep_largest": s.KEEP_LARGEST_COMPONENT,
            "kmeans_random_state": s.KMEANS_RANDOM_STATE,
            "kmeans_n_init": s.KMEANS_N_INIT,
        }
        self.cluster = self.cache.get_or_compute(
            "fire_clusters", key, self._compute_fire_clusters
        )
        return self.cluster

    def _compute_fire_clusters(self):
        s = self.s
        burn_05 = self.burn_05

        # Log transform stabilises the skewed burned-area totals.
        burn_log = np.log1p(burn_05)

        # Only the training years are used so no future information enters the clusters.
        burn_log_train = burn_log.sel(time=burn_log.time.dt.year.isin(s.TRAIN_YEARS))

        X_cluster = burn_log_train.stack(cell=("lat", "lon")).transpose("cell", "time")
        valid = X_cluster.sum("time") > 0
        X_valid = X_cluster[valid]

        data_std = StandardScaler().fit_transform(X_valid.values)

        labels = KMeans(
            n_clusters=s.K,
            random_state=s.KMEANS_RANDOM_STATE,
            n_init=s.KMEANS_N_INIT,
        ).fit_predict(data_std)

        cluster_1d = xr.DataArray(
            labels, dims=("cell",), coords={"cell": X_valid.cell}, name="cluster"
        )
        cluster_raw = cluster_1d.unstack("cell").sortby("lat").sortby("lon")

        cluster_full = xr.full_like(burn_05.isel(time=0), np.nan, dtype=float)
        cluster_full.loc[dict(lat=cluster_raw.lat, lon=cluster_raw.lon)] = cluster_raw.astype(float)
        cluster_vals = cluster_full.values.copy()

        # Spatial cleanup: keep only the largest connected (8-neighbour) body of
        # TARGET_CLUSTER; isolated cells get the majority cluster of their neighbours.
        target_mask = np.isfinite(cluster_vals) & (cluster_vals == s.TARGET_CLUSTER)
        labeled, ncomp = ndimage.label(target_mask, structure=np.ones((3, 3), dtype=int))
        remove_mask = np.zeros_like(target_mask, dtype=bool)

        if ncomp > 1 and s.KEEP_LARGEST_COMPONENT:
            sizes = ndimage.sum(target_mask, labeled, index=np.arange(1, ncomp + 1))
            keep_label = int(np.argmax(sizes) + 1)
            remove_mask = (labeled > 0) & (labeled != keep_label)

        new_cluster = cluster_vals.copy()
        ny, nx = new_cluster.shape

        for i, j in zip(*np.where(remove_mask)):
            neighbors = []
            for di in [-1, 0, 1]:
                for dj in [-1, 0, 1]:
                    if di == 0 and dj == 0:
                        continue
                    ii, jj = i + di, j + dj
                    if 0 <= ii < ny and 0 <= jj < nx:
                        val = new_cluster[ii, jj]
                        if np.isfinite(val) and val != s.TARGET_CLUSTER:
                            neighbors.append(int(val))

            if neighbors:
                new_cluster[i, j] = np.argmax(np.bincount(neighbors, minlength=s.K))
            else:
                new_cluster[i, j] = np.nan

        return xr.DataArray(
            new_cluster,
            dims=("lat", "lon"),
            coords={"lat": burn_05.lat.values, "lon": burn_05.lon.values},
            name="cluster",
        )

    # ------------------------------------------------------------
    # 3. ERA5 predictors (yearly fields on the burned-area grid)
    # ------------------------------------------------------------
    def meteorology(self):
        """Dict {feature name: DataArray(time, lat, lon)} for the ERA5 predictors."""
        s = self.s
        specs = s.ERA5_PREDICTORS
        met_yearly = {}
        ds_era = None   # opened lazily, only if something is not cached yet

        for name, spec in specs.items():
            var = spec.get("variable", name)
            months, agg = list(spec["months"]), spec.get("agg", "mean")

            key = {
                **self._domain_key(),
                "era5": str(s.ERA5_PATH), "variable": var,
                "months": months, "agg": agg,
                "grid": [s.GRID_RESOLUTION, list(map(float, self.burn_05.lat.values)),
                         list(map(float, self.burn_05.lon.values))],
            }

            def compute(var=var, months=months, agg=agg):
                nonlocal ds_era
                if ds_era is None:
                    ds_era = self.reader.read_era5(
                        {spec.get("variable", n) for n, spec in specs.items()}
                    )
                met_year = seasonal_agg(ds_era[var], months=months, agg=agg)
                met_year = met_year.rename(
                    {"latitude": "lat", "longitude": "lon"}
                ).sortby("lat").sortby("lon")
                met_year = met_year.sel(time=met_year.time.dt.year.isin(s.YEARS_TARGET))
                return self._align_to_burn_grid(met_year).load()

            met_yearly[name] = self.cache.get_or_compute(f"era5_{name}", key, compute)

        print("Meteorological variables:", list(met_yearly.keys()))
        return met_yearly

    # ------------------------------------------------------------
    # 4. SiB4 predictors (yearly fields on the burned-area grid)
    # ------------------------------------------------------------
    def sib4(self):
        """Dict {feature name: DataArray(time, lat, lon)} for the SiB4 predictors."""
        s = self.s
        if not s.USE_SIB4:
            return {}

        specs = s.SIB4_PREDICTORS_BY_CLUSTER.get(s.CLUSTER_TO_MODEL)
        if not specs:
            raise ValueError(
                f"USE_SIB4 = True but no SiB4 predictors defined for cluster {s.CLUSTER_TO_MODEL}."
            )

        sib_yearly = {}
        opened = None   # (dataset, PFT lookup), opened lazily

        for name, spec in specs.items():
            label = spec.get("variable", name)
            months, agg = list(spec["months"]), spec.get("agg", "mean")

            key = {
                **self._domain_key(),
                "sib4_dir": str(s.SIB4_DIR), "label": label,
                "months": months, "agg": agg,
                "grid": [s.GRID_RESOLUTION, list(map(float, self.burn_05.lat.values)),
                         list(map(float, self.burn_05.lon.values))],
            }

            def compute(label=label, months=months, agg=agg):
                nonlocal opened
                if opened is None:
                    needed = {parse_label(spec.get("variable", n))[0] for n, spec in specs.items()}
                    opened = self.reader.read_sib4(needed)
                ds_sib, pft_lookup = opened

                sib_var, pft_code = parse_label(label)
                if sib_var not in ds_sib or pft_code not in pft_lookup:
                    raise ValueError(
                        f"SiB4 predictor {label}: variable or PFT code unavailable"
                    )

                da_land = build_pft_field_from_nlu(
                    ds_sib, sib_var, pft_lookup[pft_code],
                    require_valid=False,
                )
                da_grid = to_latlon_grid(da_land, ds_sib)
                da_grid = da_grid.sel(
                    lon=slice(s.IBERIA_LON_MIN, s.IBERIA_LON_MAX),
                    lat=slice(s.IBERIA_LAT_MIN, s.IBERIA_LAT_MAX),
                ).sortby("lat").sortby("lon")

                da_year = seasonal_agg(da_grid, months, agg=agg)
                da_year = da_year.sel(time=da_year.time.dt.year.isin(s.YEARS_TARGET))
                return self._align_to_burn_grid(da_year).load()

            sib_yearly[name] = self.cache.get_or_compute(f"sib4_{name}", key, compute)

        print("SiB4 predictors:", list(sib_yearly.keys()))
        return sib_yearly

    def monthly_predictor_fields(self, years, months):
        """Return monthly predictor fields on the burned-area grid for diagnostics."""
        s = self.s
        if self.burn_05 is None:
            self.burned_area_grid()

        years = set(map(int, years))
        months = set(map(int, months))
        year_values = sorted(years)
        month_values = sorted(months)
        fields = {}

        met_specs = s.ERA5_PREDICTORS
        needed_met = {spec.get("variable", name) for name, spec in met_specs.items()}
        ds_era = self.reader.read_era5(needed_met)
        try:
            for name, spec in met_specs.items():
                variable = spec.get("variable", name)
                raw = ds_era[variable]
                time_name = get_time_name(raw)
                keep = (
                    raw[time_name].dt.year.isin(year_values)
                    & raw[time_name].dt.month.isin(month_values)
                )
                da = monthly_aggregate(
                    raw.sel({time_name: keep}), spec.get("agg", "mean")
                )
                da = da.rename({"latitude": "lat", "longitude": "lon"})
                da = self._align_to_burn_grid(da.sortby("lat").sortby("lon")).load()
                fields[name] = da
        finally:
            ds_era.close()

        if s.USE_SIB4:
            sib_specs = s.SIB4_PREDICTORS_BY_CLUSTER.get(s.CLUSTER_TO_MODEL, {})
            needed_sib = {
                parse_label(spec.get("variable", name))[0]
                for name, spec in sib_specs.items()
            }
            ds_sib, pft_lookup = self.reader.read_sib4(needed_sib)
            try:
                for name, spec in sib_specs.items():
                    label = spec.get("variable", name)
                    sib_var, pft_code = parse_label(label)
                    if sib_var not in ds_sib or pft_code not in pft_lookup:
                        raise ValueError(
                            f"SiB4 predictor {label}: variable or PFT code unavailable"
                        )
                    source_units = ds_sib[sib_var].attrs.get("units")
                    da_land = build_pft_field_from_nlu(
                        ds_sib, sib_var, pft_lookup[pft_code]
                    )
                    da_grid = to_latlon_grid(da_land, ds_sib).sel(
                        lon=slice(s.IBERIA_LON_MIN, s.IBERIA_LON_MAX),
                        lat=slice(s.IBERIA_LAT_MIN, s.IBERIA_LAT_MAX),
                    ).sortby("lat").sortby("lon")
                    time_name = get_time_name(da_grid)
                    keep = (
                        da_grid[time_name].dt.year.isin(year_values)
                        & da_grid[time_name].dt.month.isin(month_values)
                    )
                    da = monthly_aggregate(
                        da_grid.sel({time_name: keep}), spec.get("agg", "mean")
                    )
                    if source_units:
                        da.attrs["units"] = f"{source_units} x land-unit area"
                    fields[name] = self._align_to_burn_grid(da).load()
            finally:
                ds_sib.close()

        return fields

    # ------------------------------------------------------------
    # 5. Pixel tables
    # ------------------------------------------------------------
    def _build_pixel_table(self, only_years, predictors, feature_cols, coverage=None):
        """One row per grid cell and year of the modelled cluster."""
        rows = []

        for t in self.burn_05.time.values:
            year = pd.Timestamp(t).year
            if year not in only_years:
                continue

            data_vars = {
                "burned_area": self.burn_05.sel(time=t).squeeze(drop=True),
                "cluster": self.cluster,
            }

            for name, da in predictors.items():
                matching = da.time.dt.year.values == year
                if matching.any():
                    data_vars[name] = self._safe_2d(da.isel(time=np.where(matching)[0][0]))

            missing = [v for v in feature_cols if v not in data_vars]
            if missing:
                if coverage is not None:
                    raise ValueError(f"Missing predictor years for {year}: {missing}")
                print(f"Skipping {year}: missing {missing}")
                continue

            # (lat, lon) row order is kept identical to the original stack(cell=("lat", "lon")).
            df_year = (
                xr.Dataset(data_vars)
                .to_dataframe(dim_order=["lat", "lon"])
                .reset_index()
            )
            df_year["year"] = year
            if coverage is not None:
                cluster = df_year[df_year["cluster"] == self.s.CLUSTER_TO_MODEL]
                valid = cluster[["burned_area"] + feature_cols].replace(
                    [np.inf, -np.inf], np.nan
                )
                complete = valid.notna().all(axis=1)
                for name in ["burned_area"] + feature_cols:
                    coverage.append({
                        "year": year, "feature": name, "cluster_rows": len(cluster),
                        "missing_rows": int(valid[name].isna().sum()),
                        "common_complete_rows": int(complete.sum()),
                    })
            rows.append(df_year)

        if not rows:
            raise ValueError(f"No pixel data found for years {sorted(only_years)}.")

        df = pd.concat(rows, ignore_index=True)
        df = df[["year", "lat", "lon", "cluster", "burned_area"] + feature_cols]
        df = df.replace([np.inf, -np.inf], np.nan)
        df = df[np.isfinite(df["cluster"])].copy()
        df = df[np.isfinite(df["burned_area"])].copy()
        df["cluster"] = df["cluster"].astype(int)
        df = df[df["cluster"] == self.s.CLUSTER_TO_MODEL].copy()

        if df.empty:
            raise ValueError(
                f"No valid pixels found for cluster {self.s.CLUSTER_TO_MODEL}. "
                "Check K, CLUSTER_TO_MODEL and the spatial mask."
            )
        return df

    def prepare_fields(self):
        """Prepare the annual fields and fixed cluster map used by the model."""
        s = self.s
        self.burned_area_grid()
        self.fire_clusters()

        predictors = {}
        predictors.update(self.meteorology())
        if hasattr(s, "DAILY_ERA5_SETTINGS"):
            from exec.preprocessing.daily_era5_predictors import DailyEra5Predictors

            daily = DailyEra5Predictors(s, self).fields()
            duplicate = set(predictors) & set(daily)
            if duplicate:
                raise ValueError(f"Predictor names used by monthly and daily ERA5: {duplicate}")
            predictors.update(daily)
        sib = self.sib4()
        duplicate = set(predictors) & set(sib)
        if duplicate:
            raise ValueError(f"Predictor names used by both ERA5 and SiB4: {duplicate}")
        predictors.update(sib)

        feature_cols = list(predictors.keys())
        if not feature_cols:
            raise ValueError("No predictors selected in settings.py.")
        return predictors

    def prepare_tables(self, predictors, coverage_path=None):
        """Build the model tables from prepared fields."""
        s = self.s
        feature_cols = list(predictors)

        coverage = [] if coverage_path is not None else None
        df_train = self._build_pixel_table(set(s.TRAIN_YEARS), predictors, feature_cols, coverage)
        df_test = self._build_pixel_table(set(s.TEST_YEARS), predictors, feature_cols, coverage)
        df_eval = self._build_pixel_table({s.EVALUATION_YEAR}, predictors, feature_cols, coverage)
        if coverage is not None:
            pd.DataFrame(coverage).to_csv(coverage_path, index=False)
            for label, frame, expected in (
                ("training", df_train, set(s.TRAIN_YEARS)),
                ("test", df_test, set(s.TEST_YEARS)),
                ("evaluation", df_eval, {s.EVALUATION_YEAR}),
            ):
                missing = expected - set(frame["year"])
                if missing:
                    raise ValueError(f"No common complete {label} cases in years {sorted(missing)}.")

        print("\nFeatures used:")
        for f in feature_cols:
            print(" ", f)
        print("\nNumber of rows:")
        print("Train:", len(df_train))
        print("Test:", len(df_test))
        print("Evaluation:", len(df_eval))

        return df_train, df_test, df_eval, feature_cols

    def prepare(self):
        """Run preprocessing and return training, test and evaluation tables."""
        return self.prepare_tables(self.prepare_fields())

    def diagnostic_fields(self, predictors):
        """Mask model fields where the source contained no valid observations."""
        s = self.s
        years = list(s.DIAGNOSTICS_REFERENCE_YEARS) + [s.DIAGNOSTICS_COMPARISON_YEAR]
        if not s.DIAGNOSTICS_REFERENCE_YEARS or len(set(years)) != len(years):
            raise ValueError("Diagnostic reference years must be nonempty and all years unique.")
        fields = {"burned_area": self.burn_05, **predictors}
        if len(fields) != len(predictors) + 1:
            raise ValueError("Predictor name 'burned_area' conflicts with the target.")
        for name, field in fields.items():
            available = set(field.time.dt.year.values.tolist())
            missing = sorted(set(years) - available)
            if missing:
                raise ValueError(f"Diagnostic field {name!r} is missing years: {missing}")

        domain = self._domain_key()
        burn_key = {
            **domain, "modis": [str(p) for p in s.MODIS_PATHS],
            "res": s.GRID_RESOLUTION, "months": list(s.TARGET_FIRE_MONTHS),
        }

        def burn_validity():
            burn = self.reader.read_modis_burn_date()
            res = s.GRID_RESOLUTION
            lat_edges = np.arange(s.IBERIA_LAT_MIN, s.IBERIA_LAT_MAX + res, res)
            lon_edges = np.arange(s.IBERIA_LON_MIN, s.IBERIA_LON_MAX + res, res)
            lat_centers = lat_edges[:-1] + res / 2
            lon_centers = lon_edges[:-1] + res / 2
            masks = []
            for year in years:
                season = burn.sel(time=(burn.time.dt.year == year)
                                  & burn.time.dt.month.isin(s.TARGET_FIRE_MONTHS))
                if not season.time.size:
                    raise ValueError(f"MODIS has no target-season data for {year}.")
                valid = np.isfinite(season).any("time")
                valid = valid.groupby_bins("lon", lon_edges, labels=lon_centers).sum()
                valid = valid.groupby_bins("lat", lat_edges, labels=lat_centers).sum()
                valid = valid.rename({"lat_bins": "lat", "lon_bins": "lon"})
                masks.append((valid > 0).assign_coords(
                    time=pd.Timestamp(f"{year}-01-01")
                ).expand_dims("time"))
            return xr.concat(masks, dim="time").sortby("lat").sortby("lon").load()

        burn_key["diagnostic_years"] = years
        masks = {"burned_area": self.cache.get_or_compute(
            "diagnostic_modis_valid", burn_key, burn_validity
        )}
        metadata = {"burned_area": {
            "units": "ha", "months": list(s.TARGET_FIRE_MONTHS),
            "aggregation": "burned once per season",
        }}

        era_specs = s.ERA5_PREDICTORS
        ds_era = self.reader.read_era5(
            {spec.get("variable", name) for name, spec in era_specs.items()}
        ) if era_specs else None
        for name, spec in era_specs.items():
            var = spec.get("variable", name)
            source = ds_era[var]
            tname = get_time_name(source)
            season = source.sel({tname: source[tname].dt.month.isin(spec["months"])
                                 & source[tname].dt.year.isin(years)})
            missing = sorted(set(years) - set(season[tname].dt.year.values.tolist()))
            if missing:
                raise ValueError(f"ERA5 source {name!r} is missing seasonal years: {missing}")
            valid = np.isfinite(season).groupby(season[tname].dt.year).any(tname)
            valid = valid.rename({"year": "time", "latitude": "lat", "longitude": "lon"})
            valid = valid.assign_coords(time=pd.to_datetime(valid.time.values, format="%Y"))
            masks[name] = self._align_to_burn_grid(valid.sortby("lat").sortby("lon")).load()
            unit_source = ds_era["t2m"] if var == "tmax" else (
                ds_era["u10"] if var == "windspeed" else source
            )
            units = "kPa" if var == "vpd" else unit_source.attrs.get("units", "units unavailable")
            metadata[name] = {
                "units": units, "months": list(spec["months"]),
                "aggregation": spec.get("agg", "mean"), "source_variable": var,
            }

        if s.USE_SIB4:
            specs = s.SIB4_PREDICTORS_BY_CLUSTER[s.CLUSTER_TO_MODEL]
            needed = {parse_label(spec.get("variable", name))[0]
                      for name, spec in specs.items()}
            ds_sib, lookup = self.reader.read_sib4(needed)
            land = ((ds_sib["latsib"] >= s.IBERIA_LAT_MIN)
                    & (ds_sib["latsib"] <= s.IBERIA_LAT_MAX)
                    & (ds_sib["lonsib"] >= s.IBERIA_LON_MIN)
                    & (ds_sib["lonsib"] <= s.IBERIA_LON_MAX))
            ds_sib = ds_sib.isel(landpoints=np.flatnonzero(land.values))
            if not ds_sib.sizes["landpoints"]:
                raise ValueError("No SiB4 land points found in the diagnostic domain.")
            for name, spec in specs.items():
                label = spec.get("variable", name)
                var, pft = parse_label(label)
                if var not in ds_sib or pft not in lookup:
                    raise ValueError(f"SiB4 predictor {label}: variable or PFT code unavailable")
                source = mask_fill_values(ds_sib[var])

                def sib_validity(source=source, pft=pft, label=label,
                                 months=list(spec["months"])):
                    tname = get_time_name(source)
                    season = source.sel({tname: source[tname].dt.month.isin(months)
                                         & source[tname].dt.year.isin(years)})
                    missing = sorted(set(years) - set(season[tname].dt.year.values.tolist()))
                    if missing:
                        raise ValueError(
                            f"SiB4 source {label!r} is missing seasonal years: {missing}"
                        )
                    valid = (np.isfinite(season) & np.isfinite(ds_sib["lu_area"])
                             & (ds_sib["lu_area"] > 0)
                             & (ds_sib["lu_pref"] == lookup[pft])).any("nlu")
                    valid = valid.groupby(valid[tname].dt.year).any(tname)
                    valid = valid.rename({"year": "time"})
                    valid = valid.assign_coords(
                        time=pd.to_datetime(valid.time.values, format="%Y")
                    )
                    valid = to_latlon_grid(valid, ds_sib).fillna(False).astype(bool)
                    return self._align_to_burn_grid(valid).load()

                key = {
                    **domain, "sib4_dir": str(s.SIB4_DIR),
                    "pattern": s.SIB4_FILE_PATTERN, "label": label,
                    "months": list(spec["months"]), "diagnostic_years": years,
                    "grid": [list(map(float, self.burn_05.lat.values)),
                             list(map(float, self.burn_05.lon.values))],
                }
                masks[name] = self.cache.get_or_compute(f"diagnostic_sib4_{name}_valid",
                                                        key, sib_validity)
                metadata[name] = {
                    "units": source.attrs.get("units", "units unavailable"),
                    "months": list(spec["months"]), "aggregation": spec.get("agg", "mean"),
                    "source_variable": label,
                }

        for name, field in fields.items():
            missing = sorted(set(years) - set(masks[name].time.dt.year.values.tolist()))
            if missing:
                raise ValueError(f"Diagnostic source {name!r} is missing years: {missing}")
            fields[name] = field.where(masks[name])
        return fields, metadata
