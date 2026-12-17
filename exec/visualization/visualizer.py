"""Exploratory diagnostics of the model's annual, gridded inputs."""
import json
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def correlations(frame):
    """Pairwise Pearson correlations and counts, leaving constant series missing."""
    frame = frame.replace([np.inf, -np.inf], np.nan)
    valid = frame.notna().astype(int)
    return frame.corr(method="pearson", min_periods=2), valid.T.dot(valid)


def pixel_correlations(target, predictor):
    """Correlate two (year, lat, lon) arrays using paired finite years."""
    valid = np.isfinite(target) & np.isfinite(predictor)
    count = valid.sum(axis=0)
    x = np.where(valid, target, 0)
    y = np.where(valid, predictor, 0)
    with np.errstate(divide="ignore", invalid="ignore"):
        x_mean = x.sum(axis=0) / count
        y_mean = y.sum(axis=0) / count
        dx = np.where(valid, target - x_mean, 0)
        dy = np.where(valid, predictor - y_mean, 0)
        denominator = np.sqrt((dx ** 2).sum(axis=0) * (dy ** 2).sum(axis=0))
        result = (dx * dy).sum(axis=0) / denominator
    result = np.where((count >= 2) & (denominator > 0), result, np.nan)
    return result, count


class DataVisualizer:
    """Write diagnostics without changing the model fields or pixel tables."""

    def __init__(self, settings, experiment_dir, fields, cluster, metadata):
        self.s = settings
        self.output = Path(experiment_dir) / "data_diagnostics"
        self.reference = list(settings.DIAGNOSTICS_REFERENCE_YEARS)
        self.comparison = settings.DIAGNOSTICS_COMPARISON_YEAR
        if not self.reference or len(set(self.reference)) != len(self.reference):
            raise ValueError("Diagnostic reference years must be nonempty and unique.")
        if self.comparison in self.reference:
            raise ValueError("Diagnostic comparison year must not be a reference year.")
        self.years = sorted(self.reference + [self.comparison])
        self.mask = np.asarray(cluster.values == settings.CLUSTER_TO_MODEL)
        if not self.mask.any():
            raise ValueError(f"No cells in diagnostic cluster {settings.CLUSTER_TO_MODEL}.")
        self.lat, self.lon = cluster.lat.values, cluster.lon.values
        self.metadata = metadata
        self.fields = {}
        expected = {"burned_area", *settings.ERA5_PREDICTORS}
        if settings.USE_SIB4:
            expected.update(settings.SIB4_PREDICTORS_BY_CLUSTER[settings.CLUSTER_TO_MODEL])
        if set(fields) != expected or set(metadata) != expected:
            raise ValueError(
                f"Diagnostic variables do not match settings: "
                f"missing fields {sorted(expected - set(fields))}, "
                f"unexpected fields {sorted(set(fields) - expected)}, "
                f"missing metadata {sorted(expected - set(metadata))}, "
                f"unexpected metadata {sorted(set(metadata) - expected)}."
            )
        filenames = [self._filename(name) for name in fields]
        if len(set(filenames)) != len(filenames):
            raise ValueError("Selected variable names collide in diagnostic filenames.")
        for name, field in fields.items():
            if not np.array_equal(field.lat.values, self.lat) or not np.array_equal(
                field.lon.values, self.lon
            ):
                raise ValueError(f"Diagnostic grid for {name} differs from the cluster grid.")
            years = field.time.dt.year.values
            if len(set(years)) != len(years):
                raise ValueError(f"Diagnostic field {name} has duplicate years.")
            missing = sorted(set(self.years) - set(years))
            if missing:
                raise ValueError(f"Diagnostic field {name} is missing years: {missing}")
            selected = field.isel(time=[int(np.flatnonzero(years == y)[0]) for y in self.years])
            data = np.asarray(selected.transpose("time", "lat", "lon").values, dtype=float)
            self.fields[name] = np.where(self.mask & np.isfinite(data), data, np.nan)

    def _label(self, name):
        info = self.metadata[name]
        months = ",".join(map(str, info["months"]))
        return (f"{name} [{info['units']}]; seasonal {info['aggregation']}; "
                f"months {months}; cluster {self.s.CLUSTER_TO_MODEL}")

    def _filename(self, name):
        return re.sub(r"[^A-Za-z0-9_.-]+", "_", name)

    def _save_heatmap(self, matrix, title, path):
        fig, ax = plt.subplots(figsize=(max(7, len(matrix) * 0.65),
                                        max(6, len(matrix) * 0.6)))
        image = ax.imshow(matrix.to_numpy(), vmin=-1, vmax=1, cmap="RdBu_r")
        ax.set_xticks(range(len(matrix)), matrix.columns, rotation=45, ha="right")
        ax.set_yticks(range(len(matrix)), matrix.index)
        ax.set_title(title)
        fig.colorbar(image, ax=ax, label="Pearson correlation")
        fig.tight_layout()
        fig.savefig(path, dpi=180)
        plt.close(fig)

    def _plot_grid(self, ax, data, title, vmin, vmax, cmap="viridis"):
        image = ax.pcolormesh(self.lon, self.lat, data, shading="nearest",
                              vmin=vmin, vmax=vmax, cmap=cmap)
        ax.set(xlabel="Longitude", ylabel="Latitude", title=title)
        return image

    def _annual(self):
        rows = []
        total = int(self.mask.sum())
        for name, data in self.fields.items():
            count = np.isfinite(data).sum(axis=(1, 2))
            sums = np.where(count > 0, np.nansum(data, axis=(1, 2)), np.nan)
            with np.errstate(divide="ignore", invalid="ignore"):
                means = np.where(count > 0, sums / count, np.nan)
            for year, value, mean, n in zip(self.years, sums, means, count):
                rows.append({"year": year, "variable": name, "sum": value,
                             "mean": mean, "valid_cells": n, "cluster_cells": total,
                             "coverage_fraction": n / total})
        annual = pd.DataFrame(rows)
        annual.to_csv(self.output / "annual_values.csv", index=False)
        return annual

    def _time_series(self, annual):
        for name in self.fields:
            frame = annual[annual.variable == name].set_index("year")
            columns = ["sum"] if name == "burned_area" else ["sum", "mean"]
            fig, axes = plt.subplots(len(columns) + 1, 1, sharex=True,
                                     figsize=(10, 3 * (len(columns) + 1)))
            for ax, column in zip(axes, columns):
                series = frame[column]
                ax.plot(series.index, series, "-o", markersize=3)
                ax.scatter([self.comparison], [series.loc[self.comparison]],
                           color="red", zorder=3, label=str(self.comparison))
                reference = series.loc[self.reference].mean()
                if np.isfinite(reference):
                    ax.axhline(reference, color="grey", linestyle="--",
                               label="Reference-period mean")
                label = "Total burned area" if name == "burned_area" else (
                    "Sum of grid-cell values" if column == "sum" else "Cluster mean"
                )
                ax.set_ylabel(f"{label}\n({self.metadata[name]['units']})")
                ax.legend(fontsize=8)
                ax.grid(alpha=0.3)
            axes[-1].bar(frame.index, frame.valid_cells)
            axes[-1].set(ylabel=f"Valid cells\n(of {int(self.mask.sum())})", xlabel="Year")
            axes[-1].set_ylim(0, max(1, int(self.mask.sum()) * 1.05))
            fig.suptitle(self._label(name))
            fig.tight_layout()
            fig.savefig(self.output / f"timeseries_{self._filename(name)}.png", dpi=180)
            plt.close(fig)

    def _maps(self):
        ref_index = [self.years.index(y) for y in self.reference]
        target_index = self.years.index(self.comparison)
        for name, values in self.fields.items():
            ref = values[ref_index]
            count = np.isfinite(ref).sum(axis=0)
            with np.errstate(divide="ignore", invalid="ignore"):
                climate = np.where(count > 0, np.nansum(ref, axis=0) / count, np.nan)
            target = values[target_index]
            finite = np.concatenate([climate[np.isfinite(climate)], target[np.isfinite(target)]])
            vmin, vmax = (float(finite.min()), float(finite.max())) if finite.size else (0, 1)
            if vmin == vmax:
                vmax = vmin + 1
            fig, axes = plt.subplots(1, 2, figsize=(11, 4), layout="constrained")
            self._plot_grid(axes[0], climate, "Reference annual mean", vmin, vmax)
            image = self._plot_grid(axes[1], target, str(self.comparison), vmin, vmax)
            fig.colorbar(image, ax=axes, label=self.metadata[name]["units"])
            fig.suptitle(self._label(name) + f"\nReference: {min(self.reference)}-{max(self.reference)}")
            fig.savefig(self.output / f"maps_{self._filename(name)}.png", dpi=180)
            plt.close(fig)
            lat, lon = np.meshgrid(self.lat, self.lon, indexing="ij")
            pd.DataFrame({
                "lat": lat[self.mask], "lon": lon[self.mask],
                "reference_mean": climate[self.mask], "reference_valid_years": count[self.mask],
                "comparison_value": target[self.mask],
            }).to_csv(self.output / f"maps_{self._filename(name)}.csv", index=False)

    def _temporal(self, annual):
        table = annual.pivot(index="year", columns="variable", values="sum")
        table = table[list(self.fields)]
        for label, years in (("reference", self.reference), ("including_comparison", self.years)):
            matrix, counts = correlations(table.loc[years])
            matrix.to_csv(self.output / f"temporal_correlation_{label}.csv")
            counts.to_csv(self.output / f"temporal_paired_years_{label}.csv")
            self._save_heatmap(
                matrix, f"Annual sums, cluster {self.s.CLUSTER_TO_MODEL}: "
                f"{min(years)}-{max(years)} ({label.replace('_', ' ')})\n"
                "Sums of grid-cell values; pairwise Pearson r",
                self.output / f"temporal_correlation_{label}.png",
            )

    def _spatial(self):
        matrices = []
        names = list(self.fields)
        for index, year in enumerate(self.years):
            frame = pd.DataFrame({name: data[index][self.mask]
                                  for name, data in self.fields.items()})
            matrix, counts = correlations(frame)
            matrix.to_csv(self.output / f"spatial_correlation_{year}.csv")
            counts.to_csv(self.output / f"spatial_paired_cells_{year}.csv")
            if year in self.reference:
                matrices.append(matrix.to_numpy())
            if year == self.comparison:
                self._save_heatmap(matrix, f"Within-year spatial correlation, "
                                   f"cluster {self.s.CLUSTER_TO_MODEL}: {year}",
                                   self.output / f"spatial_correlation_{year}.png")
        stack = np.stack(matrices)
        median = pd.DataFrame(
            pd.DataFrame(stack.reshape(len(matrices), -1)).median().to_numpy().reshape(
                len(names), len(names)
            ),
            index=names, columns=names,
        )
        median.to_csv(self.output / "spatial_correlation_reference_median.csv")
        pd.DataFrame(np.isfinite(stack).sum(axis=0), index=names, columns=names).to_csv(
            self.output / "spatial_reference_valid_years.csv"
        )
        self._save_heatmap(
            median, f"Median of yearly spatial correlations, cluster "
            f"{self.s.CLUSTER_TO_MODEL}: "
            f"{min(self.reference)}-{max(self.reference)}\nNot pooled across years",
            self.output / "spatial_correlation_reference_median.png",
        )

    def _pixel_temporal(self):
        index = [self.years.index(y) for y in self.reference]
        target = self.fields["burned_area"][index]
        lat, lon = np.meshgrid(self.lat, self.lon, indexing="ij")
        for name, values in self.fields.items():
            if name == "burned_area":
                continue
            corr, count = pixel_correlations(target, values[index])
            corr = np.where(self.mask, corr, np.nan)
            fig, ax = plt.subplots(figsize=(7, 5), layout="constrained")
            image = self._plot_grid(ax, corr, "Per-pixel temporal Pearson r", -1, 1, "RdBu_r")
            fig.colorbar(image, ax=ax, label="Correlation with burned area")
            fig.suptitle(self._label(name) + f"\n{min(self.reference)}-{max(self.reference)}")
            fig.savefig(self.output / f"pixel_temporal_correlation_{self._filename(name)}.png",
                        dpi=180)
            plt.close(fig)
            pd.DataFrame({"lat": lat[self.mask], "lon": lon[self.mask],
                          "correlation": corr[self.mask],
                          "paired_years": count[self.mask]}).to_csv(
                self.output / f"pixel_temporal_correlation_{self._filename(name)}.csv",
                index=False,
            )

    def run(self):
        self.output.mkdir(parents=True, exist_ok=True)
        with (self.output / "metadata.json").open("w") as f:
            json.dump({"reference_years": self.reference, "comparison_year": self.comparison,
                       "cluster": self.s.CLUSTER_TO_MODEL, "variables": self.metadata}, f, indent=2)
        annual = self._annual()
        self._time_series(annual)
        self._maps()
        self._temporal(annual)
        self._spatial()
        self._pixel_temporal()
        print(f"Data diagnostics saved to {self.output}")
