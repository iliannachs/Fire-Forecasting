"""Figures of the SEAS5 ensemble forecast (same designs as the original SEAS5 scripts)."""
import re

import matplotlib

matplotlib.use("Agg")   # no display needed on a cluster
import matplotlib.pyplot as plt
import numpy as np

try:   # cartopy is optional; without it the map has no coastlines
    import cartopy.crs as ccrs
    import cartopy.feature as cfeature
except ImportError:
    ccrs = None


class ForecastPlotter:
    def __init__(self, settings, outdir, init_name):
        self.s = settings
        self.outdir = outdir
        self.init = init_name

    def _save(self, fig, name):
        fig.savefig(self.outdir / f"cluster{self.s.CLUSTER_TO_MODEL}_{name}_{self.s.FORECAST_YEAR}.png",
                    dpi=200)
        plt.close(fig)

    def _driver_map(self, ax, data, title, lat, lon, cluster_mask, vmin, vmax,
                    cmap="viridis"):
        values = np.asarray(data, dtype=float)
        if np.isfinite(values).any():
            image = ax.pcolormesh(
                lon, lat, values, cmap=cmap, vmin=vmin, vmax=vmax, shading="auto"
            )
            if np.asarray(cluster_mask).any():
                ax.contour(
                    lon, lat, np.asarray(cluster_mask, dtype=float),
                    levels=[0.5], colors="black", linewidths=0.8,
                )
        else:
            image = None
            ax.text(0.5, 0.5, "Unavailable", transform=ax.transAxes,
                    ha="center", va="center")
        ax.set(title=title, xlabel="Longitude", ylabel="Latitude")
        ax.set_xlim(float(np.min(lon)), float(np.max(lon)))
        ax.set_ylim(float(np.min(lat)), float(np.max(lat)))
        return image

    def driver_analysis(
        self, feature, months, climatology_maps, era5_maps, forecast_maps,
        cluster_mask, lat, lon, climatology_series, era5_series,
        forecast_series, units, aggregation, predictor_months, lead_by_month,
        era5_label,
    ):
        """Save monthly cluster time series and full-domain driver maps."""
        import calendar

        s = self.s
        x = np.arange(len(months))
        month_labels = [
            f"{calendar.month_abbr[month]}\nL{lead_by_month[month]}"
            if month in lead_by_month else f"{calendar.month_abbr[month]}\npre-init"
            for month in months
        ]
        clim_mean = np.asarray(climatology_series["mean"], dtype=float)
        clim_std = np.asarray(climatology_series["std"], dtype=float)
        era5_values = np.asarray(era5_series, dtype=float)
        forecast_values = np.asarray(forecast_series, dtype=float)

        fig, ax = plt.subplots(figsize=(11, 5), constrained_layout=True)
        ax.fill_between(
            x, clim_mean - clim_std, clim_mean + clim_std,
            color="grey", alpha=0.2, label="2001–2024 interannual spread",
        )
        ax.plot(x, clim_mean, "-o", color="black", label="Climatology (2001–2024)")
        ax.plot(x, era5_values, "-s", color="darkorange", label=era5_label)
        if forecast_values.ndim == 2:
            for member in forecast_values:
                ax.plot(x, member, color="steelblue", alpha=0.12, linewidth=0.7)
            low = np.full(len(months), np.nan)
            high = np.full(len(months), np.nan)
            mean = np.full(len(months), np.nan)
            for index in range(len(months)):
                finite = forecast_values[:, index]
                finite = finite[np.isfinite(finite)]
                if finite.size:
                    low[index], high[index] = np.percentile(finite, [10, 90])
                    mean[index] = finite.mean()
            ax.fill_between(x, low, high, color="steelblue", alpha=0.2,
                            label="Forecast 10–90th percentile")
            ax.plot(x, mean, "-o", color="royalblue",
                    label=f"{self.init} SEAS5 forecast")
        ax.set_xticks(x, month_labels)
        ax.set_ylabel(f"Cluster-mean {feature} ({units})")
        ax.set_xlabel("Month")
        ax.set_title(
            f"Cluster {s.CLUSTER_TO_MODEL}: {feature} monthly driver "
            f"({self.init}; aggregation: {aggregation}; model months: "
            f"{','.join(map(str, predictor_months))})"
        )
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
        self._save(fig, f"driver_{re.sub(r'[^A-Za-z0-9_.-]+', '_', feature)}_timeseries")

        all_means = []
        spread_values = []
        for month in months:
            climate, _ = climatology_maps[month]
            forecast_mean, forecast_std, _, _ = forecast_maps[month]
            all_means.extend([
                np.asarray(climate, dtype=float).ravel(),
                np.asarray(era5_maps[month], dtype=float).ravel(),
                np.asarray(forecast_mean, dtype=float).ravel(),
            ])
            spread_values.append(np.asarray(forecast_std, dtype=float).ravel())
        valid_means = np.concatenate(all_means)
        valid_means = valid_means[np.isfinite(valid_means)]
        valid_spread = np.concatenate(spread_values)
        valid_spread = valid_spread[np.isfinite(valid_spread)]
        if valid_means.size:
            vmin, vmax = np.nanpercentile(valid_means, [2, 98])
            if vmin == vmax:
                vmax = vmin + 1
        else:
            vmin, vmax = 0, 1
        spread_max = float(np.nanpercentile(valid_spread, 98)) if valid_spread.size else 1
        if not np.isfinite(spread_max) or spread_max <= 0:
            spread_max = 1

        fig, axes = plt.subplots(
            len(months), 4, figsize=(17, max(3.2 * len(months), 6)),
            squeeze=False, layout="constrained",
        )
        mean_image = spread_image = None
        for row, month in enumerate(months):
            climate, _ = climatology_maps[month]
            forecast_mean, forecast_std, n_members, source = forecast_maps[month]
            source_label = (
                f"{source} (n={n_members}, lead {lead_by_month[month]})"
                if month in lead_by_month else source
            )
            spread_label = (
                f"{source} ensemble SD"
                if source.startswith("SEAS5") else "No ensemble spread"
            )
            panels = (
                (climate, "Climatology mean", "viridis", vmin, vmax),
                (era5_maps[month], era5_label, "viridis", vmin, vmax),
                (forecast_mean, source_label,
                 "viridis", vmin, vmax),
                (forecast_std, spread_label, "magma", 0, spread_max),
            )
            for col, (values, title, cmap, low, high) in enumerate(panels):
                image = self._driver_map(
                    axes[row, col], values, f"{month_labels[row]}: {title}",
                    lat, lon, cluster_mask, low, high, cmap,
                )
                if col == 0:
                    mean_image = image
                elif col == 3:
                    spread_image = image
        if mean_image is not None:
            fig.colorbar(
                mean_image, ax=axes[:, :3].ravel().tolist(), shrink=0.8,
                label=units,
            )
        if spread_image is not None:
            fig.colorbar(
                spread_image, ax=axes[:, 3].ravel().tolist(), shrink=0.8,
                label=f"{units} (ensemble SD)",
            )
        fig.suptitle(
            f"Cluster {s.CLUSTER_TO_MODEL} outline over Iberia: {feature} "
            f"({self.init}; climatology 2001–2024)"
        )
        self._save(fig, f"driver_{re.sub(r'[^A-Za-z0-9_.-]+', '_', feature)}_maps")

    def burned_area_comparison(self, climatology, observed, era5_prediction,
                               ensemble_mean, lat, lon, cluster_mask):
        """Compare observed and predicted JJA burned-area maps for the target cluster."""
        s = self.s
        values = [np.asarray(item, dtype=float) for item in (
            climatology, observed, era5_prediction, ensemble_mean
        )]
        values = [np.where(cluster_mask, item, np.nan) for item in values]
        finite = np.concatenate([item[np.isfinite(item)] for item in values])
        vmax = float(np.nanpercentile(finite, 98)) if finite.size else 1.0
        if not np.isfinite(vmax) or vmax <= 0:
            vmax = 1.0

        fig, axes = plt.subplots(1, 4, figsize=(17, 5), layout="constrained")
        labels = (
            "Observed climatology (2001–2024)",
            f"Observed {s.FORECAST_YEAR}",
            f"ERA5-driven model {s.FORECAST_YEAR}",
            f"{self.init} SEAS5 ensemble mean {s.FORECAST_YEAR}",
        )
        image = None
        for ax, data, title in zip(axes, values, labels):
            image = self._driver_map(
                ax, data, title, lat, lon, cluster_mask, 0, vmax, "YlOrRd"
            )
        if image is not None:
            fig.colorbar(image, ax=axes, shrink=0.8, label="JJA burned area (ha)")
        fig.suptitle(
            f"Cluster {s.CLUSTER_TO_MODEL}: observed and predicted JJA burned area "
            f"({self.init}; climatology 2001–2024)"
        )
        self._save(fig, "burned_area_comparison")

    def spaghetti(self, ens_df, clim, annual_totals, observed, era5_ref):
        s, y = self.s, self.s.FORECAST_YEAR
        vals = ens_df["predicted_total_ha"].to_numpy()
        mean = float(vals.mean())
        p10, p90 = np.percentile(vals, [10, 90])
        prev = clim.loc[clim["year"] == y - 1, "burned_area"]
        start = float(prev.iloc[0]) if not prev.empty else mean

        fig, ax = plt.subplots(figsize=(15, 6), constrained_layout=True)
        ax.fill_between([y - 1, y], [start, p10], [start, p90],
                        color="steelblue", alpha=0.15, label="10–90th pct range")
        colors = plt.cm.cool((vals - vals.min()) / max(vals.max() - vals.min(), 1))
        for c, v in zip(colors, vals):
            ax.plot([y - 1, y], [start, v], color=c, alpha=0.4, linewidth=0.8)
            ax.scatter(y, v, color=c, s=25, alpha=0.7, zorder=3)

        hist = clim[clim["year"] < y]
        ax.plot(hist["year"], hist["burned_area"], "-o", color="#1f77b4", linewidth=2,
                markersize=5, label=f"Observed ({hist['year'].min()}-{hist['year'].max()})", zorder=5)
        if annual_totals is not None:
            ax.plot(annual_totals.index, annual_totals["predicted"], "--", color="gray",
                    linewidth=1.4, alpha=0.8, label="ERA5-driven model", zorder=4)
        ax.plot([y - 1, y], [start, mean], color="black", linewidth=2.5, zorder=6,
                label="SEAS5 ensemble mean")
        ax.scatter(y, mean, color="black", marker="D", s=100, zorder=7)
        if np.isfinite(era5_ref):
            ax.scatter(y, era5_ref, color="crimson", marker="x", s=140, linewidths=2.5,
                       zorder=8, label=f"ERA5-driven {y}")
        if np.isfinite(observed):
            ax.scatter(y, observed, color="darkorange", marker="*", s=250, zorder=9,
                       label=f"Observed {y}  ({observed:,.0f} ha)")

        t0, t1 = min(s.TEST_YEARS), max(s.TEST_YEARS)
        ax.axvspan(t0 - 0.5, t1 + 0.5, color="#dce8f5", alpha=0.4, label="Test period")
        first = int(clim["year"].min())
        ax.set_xlim(first - 0.5, y + 0.5)
        ax.set_xticks(np.arange(first, y + 1, 5))
        ax.set_ylim(bottom=0)
        ax.set_xlabel("Year", fontsize=12)
        ax.set_ylabel("JJA burned area (ha)", fontsize=12)
        ax.set_title(f"Cluster {s.CLUSTER_TO_MODEL} ({s.EXPERIMENT_NAME}): observed + "
                     f"SEAS5 {self.init} forecast ({len(vals)} members)", fontsize=13)
        ax.grid(True, linestyle="--", linewidth=0.4, alpha=0.5)
        ax.legend(loc="upper left", fontsize=9, framealpha=0.9)
        self._save(fig, "spaghetti_seas5")

    def violin(self, ens_df, observed, era5_ref):
        s = self.s
        vals = ens_df["predicted_total_ha"].to_numpy()
        mean, median = float(vals.mean()), float(np.median(vals))

        fig, ax = plt.subplots(figsize=(7, 6), constrained_layout=True)
        parts = ax.violinplot(vals, positions=[1], widths=0.6, showmedians=False, showextrema=False)
        for pc in parts["bodies"]:
            pc.set_facecolor("steelblue")
            pc.set_alpha(0.5)
        ax.boxplot(vals, positions=[1], widths=0.25, patch_artist=True,
                   boxprops=dict(facecolor="steelblue", alpha=0.6),
                   medianprops=dict(color="white", linewidth=2),
                   flierprops=dict(marker="o", markersize=4, markerfacecolor="steelblue", alpha=0.6))
        ax.scatter(np.ones(len(vals)), vals, color="steelblue", alpha=0.5, s=20, zorder=3)
        ax.axhline(mean, color="black", linewidth=1.8, linestyle="--",
                   label=f"Ensemble mean  {mean:,.0f} ha")
        if np.isfinite(era5_ref):
            ax.axhline(era5_ref, color="crimson", linewidth=1.8, linestyle=":",
                       label=f"ERA5-driven  {era5_ref:,.0f} ha")
        if np.isfinite(observed):
            ax.axhline(observed, color="darkorange", linewidth=1.8, linestyle="-.",
                       label=f"Observed  {observed:,.0f} ha")
        ax.set_xticks([1])
        ax.set_xticklabels([f"SEAS5\n{self.init}"])
        ax.set_ylabel("JJA burned area (ha)", fontsize=12)
        ax.set_title(f"Cluster {s.CLUSTER_TO_MODEL}: ensemble distribution {s.FORECAST_YEAR}\n"
                     f"n={len(vals)}, mean={mean:,.0f} ha, median={median:,.0f} ha", fontsize=11)
        ax.legend(fontsize=9, framealpha=0.9)
        ax.grid(True, axis="y", linestyle="--", linewidth=0.4, alpha=0.5)
        ax.set_ylim(bottom=0)
        self._save(fig, "violin_box_seas5")

    def percentile_bins(self, ens_df):
        s = self.s
        counts = (ens_df.groupby("percentile_bin", observed=False)["ensemble"].count()
                  .reindex(s.PERCENTILE_LABELS, fill_value=0))
        n = len(ens_df)
        fig, ax = plt.subplots(figsize=(8, 5), constrained_layout=True)
        colors = plt.cm.RdYlBu_r(np.linspace(0.1, 0.9, len(s.PERCENTILE_LABELS)))
        bars = ax.bar(s.PERCENTILE_LABELS, counts.values, color=colors, edgecolor="white")
        for bar, c in zip(bars, counts.values):
            if c > 0:
                ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.3,
                        f"{c}\n({100 * c / n:.0f}%)", ha="center", va="bottom", fontsize=9)
        ax.set_xlabel("Percentile bin (relative to the observed climatology)", fontsize=11)
        ax.set_ylabel("Number of ensemble members", fontsize=11)
        ax.set_title(f"Cluster {s.CLUSTER_TO_MODEL}: SEAS5 {self.init} – severity distribution\n"
                     f"({n} members)", fontsize=12)
        ax.set_ylim(0, max(counts.values) * 1.25 + 1)
        ax.grid(True, axis="y", linestyle="--", linewidth=0.4, alpha=0.5)
        self._save(fig, "percentile_bins_seas5")

    def spatial_mean(self, pixel_df, burn_05):
        """Ensemble-mean predicted burned area per pixel (pixels missing in a member count as 0)."""
        s = self.s
        n = pixel_df["ensemble"].nunique()
        grid = (pixel_df.groupby(["lat", "lon"])["predicted"].sum() / n).to_xarray()
        grid = grid.reindex(lat=burn_05.lat.values, lon=burn_05.lon.values,
                            method="nearest", tolerance=1e-6)
        vmax = max(float(np.nanpercentile(grid.values, 98)), 1.0)

        if ccrs is not None:
            fig = plt.figure(figsize=(10, 6))
            ax = fig.add_subplot(1, 1, 1, projection=ccrs.PlateCarree())
            ax.set_extent([s.IBERIA_LON_MIN, s.IBERIA_LON_MAX, s.IBERIA_LAT_MIN, s.IBERIA_LAT_MAX],
                          crs=ccrs.PlateCarree())
            ax.add_feature(cfeature.LAND, facecolor="0.95")
            ax.add_feature(cfeature.OCEAN, facecolor="white")
            ax.add_feature(cfeature.COASTLINE, linewidth=0.8)
            ax.add_feature(cfeature.BORDERS, linewidth=0.6)
            gl = ax.gridlines(draw_labels=True, linewidth=0.3, alpha=0.4)
            gl.top_labels = gl.right_labels = False
            kw = {"transform": ccrs.PlateCarree()}
        else:
            fig, ax = plt.subplots(figsize=(10, 6))
            ax.set_xlabel("Longitude")
            ax.set_ylabel("Latitude")
            kw = {}

        im = ax.pcolormesh(grid.lon.values, grid.lat.values, grid.values,
                           cmap="YlOrRd", vmin=0, vmax=vmax, shading="auto", **kw)
        cbar = plt.colorbar(im, ax=ax, orientation="vertical", pad=0.03, shrink=0.85)
        cbar.set_label("Ensemble-mean predicted burned area (ha)", fontsize=10)
        ax.set_title(f"Cluster {s.CLUSTER_TO_MODEL}: SEAS5 {self.init} ensemble-mean JJA "
                     f"burned area {s.FORECAST_YEAR}\n({n} members)", fontsize=12)
        fig.tight_layout()
        self._save(fig, "spatial_mean_seas5")
