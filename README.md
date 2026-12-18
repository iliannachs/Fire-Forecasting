# Fire-Forecasting-modular

Modular XGBoost pipeline to predict **June–August burned area on the Iberian Peninsula** (MODIS, 0.5° grid) from ERA5 meteorology and, optionally, SiB4 biosphere variables. Its purpose is to quantify the **added value of SiB4 information** by comparing runs with and without biosphere predictors.

The processing is a restructured version of the original `baseline_code_JJA*.py` scripts (the ERA5-only run reproduces the original outputs exactly). Everything that used to be hard-coded is now in a settings file.

## Quick start

```bash
pip install numpy pandas xarray scipy scikit-learn xgboost matplotlib netcdf4 dask shap hyperopt

# 1. edit paths and predictors in settings.py (or a copy, see below)
# 2a. run on terminal
python exec/run_pipeline.py                    # uses settings.py
python exec/run_pipeline.py [settings_file]    # uses settings file

# 2b. run as job
sbatch submit_pipeline [settings_file]         # takes the settings file that is given as argument
```


The first run is slow: it builds the cached intermediate data and runs the hyperparameter search. Later runs reuse the cache and stored model.

## Repository structure

```text
Fire-Forecasting-modular/
├── README.md
├── settings.py              # ALL paths and settings (default)
├── settings_baseline.py     # example: ERA5-only experiment
├── settings_baseline_hyperopt_rmse.py  # ERA5-only, Hyperopt, annual RMSE
├── settings_sib4.py         # example: ERA5 + SiB4 experiment
├── settings_selector.py     # example: automatic forward predictor selection
├── .gitignore               # outputs/ is not tracked
├── exec/
│   ├── run_pipeline.py      # entry point; connects the stages
│   ├── cache.py             # DiskCache: store/reuse expensive results
│   ├── experiment.py        # experiment folder + settings snapshot
│   ├── data/reader.py                  # DataReader
│   ├── preprocessing/preprocessor.py   # Preprocessor
│   ├── preprocessing/daily_era5_predictors.py # hourly ERA5-derived features
│   ├── model/trainer.py                # ModelTrainer
│   ├── model/predictor_selector.py     # optional forward predictor selection
│   ├── model/predictor.py              # Predictor
│   ├── evaluation/evaluator.py         # Evaluator
│   ├── forecast/
│   │   ├── forecaster.py               # optional SEAS5 ensemble forecast
│   │   └── seas5_reader.py             # SEAS5 and forecast-driven SiB4 inputs
│   └── visualization/
│       ├── forecast_plotter.py         # SEAS5 forecast figures
│       ├── plotter.py                  # model evaluation figures
│       └── summary.py                  # combined figure for saved experiments
└── outputs/                 # generated, ignored by Git
    ├── cache/
    └── experiments/<EXPERIMENT_NAME>/cluster_<N>/
```

## Pipeline stages

| Stage | Class | What it does |
|---|---|---|
| 1 | `DataReader` | Opens MODIS BurnDate, ERA5 (derives `windspeed`, `vpd`, `tmax` when requested) and SiB4 land-unit files. |
| 2 | `Preprocessor` | Pixel area → 0.5° JJA burned-area grid (ha); K-means fire regimes on training years only (log1p + standardisation, largest-component cleanup of `TARGET_CLUSTER`); yearly predictor fields; pixel-year tables for train / test / evaluation. |
| 3 | `ModelTrainer` | Random or Hyperopt search over `PARAM_DISTRIBUTIONS`, ranked by the configured annual-total score; fit on training years and, separately, refit on training and test years. |
| 4 | `Predictor` | Predictions, clipped at 0. |
| 5 | `Evaluator` | Pixel and annual R², RMSE, XGBoost and test-set permutation importance. |
| 6 | `Plotter` | Importance plots and observed-vs-predicted annual totals. |
| 7 | `Explainer` | Optional SHAP analysis of the training-period model on the test years (`RUN_SHAP`). |
| 8 | `SeasonalForecaster` | Optional SEAS5 ensemble forecast using the trained model (`RUN_SEAS5_FORECAST`). |

## Automatic predictor selection

The pipeline can optionally run training-only forward predictor selection before
it fits the final model. Enable it with `VARIABLE_SELECTOR = True` in a settings
module, for example:

```bash
python exec/run_pipeline.py settings_selector
```

`settings_selector.py` demonstrates a cluster-0 forward-selection run. It uses
monthly ERA5 predictors, 17 ERA5 features derived from hourly land-point data,
and a configured pool of SiB4 predictors. The selector is **not** an independent
model-fitting mode: it repeatedly calls the normal `ModelTrainer`, so the same
search method, tuning scheme, tuning metric, parameter distribution and random
seed are used for every candidate feature set.

### Selection workflow

1. `Preprocessor.prepare_fields()` prepares monthly ERA5 fields, hourly-derived
   ERA5 fields when `DAILY_ERA5_SETTINGS` is present, and the configured SiB4
   fields. It then builds pixel-year training, test and evaluation tables.
2. `PredictorSelector` first considers meteorological candidates. After an
   meteorological selection is complete, it considers SiB4 candidates on top
   of that meteorological selection.
3. For every eligible candidate, the selector appends it to the current ordered
   feature list and runs the existing hyperparameter search for that complete
   feature set. Candidate searches use only `TRAIN_YEARS`; no test or evaluation
   observations are used to select predictors or hyperparameters.
4. Candidates are skipped if their absolute Pearson correlation with an already
   selected feature is greater than `0.9`, calculated across the training
   cell-year table. Constant candidate or selected series are not treated as
   correlated.
5. The first meteorological predictor is the candidate with the lowest tuned
   validation annual RMSE. After that, the selector keeps a candidate only if
   it lowers RMSE by at least `SELECTOR_MIN_IMPROVEMENT` relative to the current
   model. This rule is:

   $$
   \frac{RMSE_{current} - RMSE_{candidate}}{RMSE_{current}} \geq
   SELECTOR\_MIN\_IMPROVEMENT
   $$

   The default value is `0.01` (1%). The new selection becomes the baseline
   for the next step. The SiB4 stage starts from the selected meteorological
   model.
6. Selection stops when no eligible candidate passes the threshold or when the
   meteorological/SiB4 stage reaches its configured maximum of eight predictors.
   The selected feature names, tuned parameters and search result are then passed
   to the normal training, test-prediction, evaluation and final-refit stages.

Thus the workflow is:

```text
prepare monthly ERA5 + daily-derived ERA5 + SiB4 fields
            -> build training-only table
            -> tune each candidate feature set
            -> rank by training-validation annual RMSE
            -> skip correlated candidates
            -> retain features meeting the 1% relative improvement rule
            -> train and evaluate the final selected model
```

### Hyperparameter searches during selection

The selector does not use the legacy fixed XGBoost settings. For every candidate
feature set it calls `ModelTrainer.tune()` with the configured `SEARCH_METHOD`:

- `SEARCH_METHOD = "random"` samples the discrete lists in
  `PARAM_DISTRIBUTIONS` using `RANDOM_STATE`. Staged search is available with
  `N_OPTIMIZATIONS > 1`.
- `SEARCH_METHOD = "hyperopt"` uses TPE and `N_PARAMETER_CANDIDATES` as the
  total trial budget. Hyperopt can use discrete choices and continuous or
  integer distributions. `N_OPTIMIZATIONS > 1` is not supported with Hyperopt.

The candidate set is ranked using `TUNING_METRIC = "annual_r2"` or
`"annual_rmse"` and the selected `TUNING_SCHEME` (`original`, `pooled`,
`yearly_forward`, or `leave_one_year_out`). Selection is substantially
more expensive than a normal run because each eligible candidate set requires a
complete configured hyperparameter search across all validation folds.
Because predictor selection and hyperparameter tuning repeatedly use the same
training-validation folds, the resulting score is a selection-validation score,
not an independent test score. The 2020–2024 test period and 2025 evaluation
period remain independent of feature and parameter choice.

See **Hyperparameter search methods** and **Hyperparameter tuning schemes**
below for details of trial budgets, staged search, folds and annual scoring.

### Daily ERA5 candidates

When `DAILY_ERA5_SETTINGS` is present, the preprocessor derives hourly ERA5
features for May–August and for the configured 30-day antecedent period:

- mean and maximum of JJA daily maximum temperature;
- JJA counts at temperature thresholds;
- JJA precipitation sum, dry days and maximum dry spell;
- hot-dry days;
- mean and maximum JJA VPD;
- VPD threshold counts;
- mean and maximum JJA wind;
- antecedent precipitation and temperature summaries;
- dry-spell state at the start of JJA.

Files are cached separately by year in `outputs/cache/daily_era5__<hash>.pkl`.
With `OVERWRITE_CACHE = True`, the hourly files are reopened and recomputed for
all years. With `OVERWRITE_CACHE = False`, existing yearly cache entries are
loaded. Missing daily ERA5 data for the JJA season or antecedent period raises
an explicit error rather than silently filling gaps.

### Common cases and coverage

When `SELECTOR_COMMON_CASES = True`, candidate comparisons use only complete
pixel-years for the current candidate pool. Required selector settings are:

- `SELECTOR_MIN_IMPROVEMENT = 0.01`
- `SELECTOR_DUP_R = 0.9`
- `SELECTOR_MAX_METEO = 8`
- `SELECTOR_MAX_SIB = 8`
- `SELECTOR_COMMON_CASES = True`

`selection_coverage.csv` reports cluster rows, missing rows and common complete
rows for each feature and year. Inspect this file before scientific use:
missing source fields or incomplete monthly/daily coverage can reduce the
training table unevenly. Candidate models are also not compared in the same
frame if their common complete cases differ.

### Saved selection reuse and compatibility

A completed selection is saved in the experiment folder as:

- `predictor_selection.json`: completed selection fingerprint, candidate pool, ordered selected features and winning tuning result.
- `selection_path.csv`: selected feature and relative RMSE improvement at each selection step.
- `selection_all_candidates.csv`: candidates attempted by each step, including correlation skips and tuned validation RMSEs.
- `selection_coverage.csv`: row and missingness coverage for each candidate feature and training year.

`VARIABLE_SELECTOR=True` runs selection if no compatible completed selection is
saved. A compatible selection is reused instead of repeating the expensive
search. `VARIABLE_SELECTOR=False` does not discard or change a saved selection,
and may reuse it from the same experiment. If no saved selection exists, an
experiment with selection disabled keeps the normal configured-predictor
behavior.

The selection switch and coverage settings do not change the experiment name or
trained-model fingerprint. A saved selection with an incompatible fingerprint,
candidate pool, feature order or model parameters is rejected explicitly.
An interrupted selection raises an error and requires a new experiment name.
`OVERWRITE_MODEL` controls model/hyperparameter overwrite behavior; it must not
be used to silently restart a completed or interrupted selection.

### SEAS5 and selected predictors

Predictor selection is currently incompatible with
`RUN_SEAS5_FORECAST = True`. The pipeline stops with an explicit error when both
are active because the current forecast reader does not yet provide matching
forecast fields and common-case validity masks for monthly ERA5,
hourly-derived ERA5 and SiB4 candidate predictors. Daily extremes and spells
cannot be reconstructed from monthly forecast means, so forecast support must
be added with matching temporal definitions before selected daily predictors
can be applied to SEAS5 ensemble data.

## Optional SEAS5 seasonal forecast

The pipeline can apply the trained model to each configured SEAS5 ensemble
member after the normal training, evaluation, and plotting stages. The feature
fields are assembled from SEAS5 meteorology, optionally SEAS5-driven SiB4
fields, and historical fields for predictors unavailable at initialization.
The forecast stage uses the training-period model and its training feature
order; it does not replace or retune the model.
Forecast meteorological predictors use the names, months, and aggregation in
`ERA5_PREDICTORS`. `SEAS5_VARIABLES` maps ERA5 base variables to raw SEAS5
file names; it does not select additional model predictors.

To enable it, set `RUN_SEAS5_FORECAST = True` in the settings module used for
the run. It is `False` by default, so ordinary pipeline runs do not read SEAS5
or SiB4 forecast data. Review the configured roots, file patterns, forecast
year, ensemble list, initialization lead mappings, SiB4 directories, and unit
factors against the available forecast files before enabling it.

`FORECAST_CLIM_YEARS` determines the observed climatology used to rank forecast
ensemble totals. It must exclude `FORECAST_YEAR`; the supplied settings use
2001–2024 for the 2025 forecast. Percentile bins are configured by
`PERCENTILE_BINS` and `PERCENTILE_LABELS`.

Forecast outputs are written under
`outputs/experiments/<EXPERIMENT_NAME>/cluster_<N>/seas5_<initialisation>/`.
They include predictor-source and consistency tables, per-member regional and
pixel predictions, ensemble summary/chance tables, and spaghetti, violin,
percentile-bin, and spatial-mean figures. Missing forecast files or variables
can cause individual ensemble members to be skipped.

The forecast stage also writes two driver-analysis figures for every configured
ERA5 and SiB4 predictor: a February–August cluster-mean time series and a
monthly map comparison over Iberia with the modeled cluster outlined. The
figures show the 2001–2024 monthly climatology, 2025 ERA5 or ERA5-driven SiB4
reference values, and the initialization's SEAS5 ensemble mean and spread where
forecast data are available. They label units, predictor aggregation/months,
forecast lead, and available member count. Pre-initialization values for the
June run are labeled as historical; unavailable post-initialization data are
left missing.

A `burned_area_comparison` figure maps the 2001–2024 observed climatology,
observed 2025 JJA burned area, the ERA5-driven model prediction, and the
SEAS5 ensemble-mean prediction for the modeled cluster only. These are seasonal
JJA totals, not monthly burned-area predictions. The existing spaghetti and
violin figures continue to show historical annual totals and the 2025
ensemble-total distribution.

For the February 2025 initialization, the supplied forecast settings use
SEAS5 leads 1–7 for February–August. April and May driver fields and the
April–May SiB4 predictors therefore come from the forecast-driven data rather
than historical post-initialization values. The June initialization uses
forecast inputs for June–August and historical values for earlier months.

Forecast-only settings are included in each settings snapshot but do not
change the trained-model compatibility fingerprint. This allows changing or
enabling a forecast without forcing model retraining.

Periods (editable): train 2001–2019, test 2020–2024, evaluation 2025.

With the default `settings.py`, `yearly_forward` tuning samples 40 parameter
combinations. For each combination, models are fitted on 2001–2009, then
2001–2010, and so on through 2001–2018, validating on the following year each
time. Each model minimizes pixel-level squared error. Validation predictions
are clipped at zero and summed over the eligible cluster pixels for each year.
The candidate with the highest pooled R² across the ten annual totals for
2010–2019 is selected: R² = 1 - SSE / SST, where SSE is the sum of squared
annual prediction errors and SST is the sum of squared deviations of the
observed annual totals from their mean. If a fold's training table exceeds
`MAX_ROWS_PER_FOLD`, it is subsampled with an equal quota per year.

The selected parameters are fitted on 2001–2019 and evaluated on 2020–2024.
Afterwards a separate model is fitted with the same parameters on both periods
(2001–2024) and used for the final 2025 prediction. This refit does not retune
on the test years, and does not change the original test metrics. It uses the
same cluster map constructed from 2001–2019. All configured training and test
years must have pixel data and precede the evaluation year.

## Settings (`settings.py`)

Only UPPERCASE names are used. Main groups:

- **Experiment and paths**: `MANUAL_EXPERIMENT_NAME`, `EXPERIMENT_NAME`,
  `OUTPUT_DIR`, `CACHE_DIR`; input data in `DATA_DIR`, `ERA5_PATH`,
  `MODIS_PATHS`, `SIB4_DIR`. Output paths are relative to the repository;
  input paths must be set for your system. There are no command-line path
  overrides.
- **Domain, years, clustering**: `IBERIA_*`, `YEARS_TARGET`, `TRAIN_YEARS`, `TEST_YEARS`, `EVALUATION_YEAR`, `K`, `TARGET_CLUSTER`, `CLUSTER_TO_MODEL`, …
- **Predictors and lags**:
  - `ERA5_PREDICTORS = {name: {"months": [...], "agg": "mean"|"sum"}}`
  - `USE_SIB4` switches SiB4 predictors on or off.
  - `SIB4_PREDICTORS_BY_CLUSTER = {cluster: {label: {...}}}`, where the label is `<sib4 variable>_<PFT>`, e.g. `cwt_stem_enf`.
  - `months` is the lag window (e.g. `[6, 7, 8]` = JJA, `[4, 5]` = April–May). The same variable can be used several times under different names with `"variable": "t2m"`.
  - The available ERA5 and SiB4 variables and PFT codes are listed as comments in the file.
- **Predictor selection**:
  `VARIABLE_SELECTOR`, `SELECTOR_MIN_IMPROVEMENT`, `SELECTOR_DUP_R`,
  `SELECTOR_MAX_METEO`, `SELECTOR_MAX_SIB`, `SELECTOR_COMMON_CASES`,
  `HOURLY_ERA5_DIR`, `HOURLY_ERA5_PATTERN`, and `DAILY_ERA5_SETTINGS`.
  Selection is blocked when `RUN_SEAS5_FORECAST=True` until matching forecast
  definitions are implemented.
- **Diagnostics**: `RUN_SHAP` switches the SHAP analysis on or off.
- **SEAS5 forecast**: `RUN_SEAS5_FORECAST`, `FORECAST_YEAR`,
  `FORECAST_ENSEMBLES`, `FORECAST_CLIM_YEARS`, `SEAS5_ROOT`,
  `SEAS5_FILE_PATTERN`, and `SEAS5_INITIALISATIONS` configure the optional
  forecast stage and its inputs.
- **Model**: `SEARCH_METHOD`, `RANDOM_STATE`, `N_PARAMETER_CANDIDATES`, `PARAM_DISTRIBUTIONS`, `VALIDATION_FOLDS`, `MAX_ROWS_PER_FOLD`, `PERMUTATION_N_REPEATS`.
- **Tuning scheme**: `TUNING_SCHEME`, `TUNING_METRIC`, `TUNING_FIRST_VALIDATION_YEAR`, `TUNING_BUFFER_YEARS` (see "Hyperparameter tuning schemes").

### Experiment names

`EXPERIMENT_NAME` is generated from the settings as
`<driver>[_sib4]_<search_method>_<fold>_<metric>_<trial_count>`. The driver is
`seas5` when `RUN_SEAS5_FORECAST` is true and `era5` otherwise. `_sib4` is
included only when `USE_SIB4` is true. `yearly_forward` is shortened to
`forward`, and `annual_r2` / `annual_rmse` become `r2` / `rmse`. The final
count is `N_PARAMETER_CANDIDATES * N_OPTIMIZATIONS` (`N_OPTIMIZATIONS` defaults
to 1).

Set `MANUAL_EXPERIMENT_NAME` to a non-empty string to override the generated
name; leave it as `None` for automatic naming. With SiB4 enabled, Hyperopt,
yearly-forward RMSE tuning, and 10 candidates, the generated name is
`era5_sib4_hyperopt_forward_rmse_10`.
If two runs have identical name components but differ in other settings, use
different manual names to keep their outputs separate.

To run several experiments, copy a settings file (e.g. `settings_myexp.py`),
adjust its experiment settings, and run `python exec/run_pipeline.py settings_myexp`.
Set `MANUAL_EXPERIMENT_NAME` if you need to reuse a particular existing output
folder name.

Known fix versus the original SiB4 script: the missing comma in the cluster-1 soil list (`"rhsoil_c3g" "pawfrw_sha"`) is corrected.

## Caching and reruns

| What | Where | Recomputed when |
|---|---|---|
| Burned-area grid, clusters, yearly predictor fields (one file per predictor) | `outputs/cache/<name>__<hash>.pkl` | file missing, or `OVERWRITE_CACHE = True` |
| Hyperparameter search and trained model | experiment folder (`xgb_model.json`, `best_params.json`) | files missing, or `OVERWRITE_MODEL = True` |
| Final refit model | experiment folder (`final_refit_model.json`) | refitted on every run using the selected parameters |

The hash in the cache file name is derived from the settings that influence that result (domain, years, variable, months, aggregation, …). Changing such a setting creates a new cache file instead of silently reusing a stale one. A new user starts with an empty `outputs/`, so the first run recreates everything.

If an experiment folder already exists and its scientific settings differ from the current settings, the run stops with an error. Choose a new `EXPERIMENT_NAME` or set `OVERWRITE_MODEL = True`.
The supplied `settings_baseline.py` has `OVERWRITE_MODEL = True`, so it retunes
and overwrites its experiment's models on every run.

## Experiment outputs

`outputs/experiments/<EXPERIMENT_NAME>/cluster_<N>/` contains:

- `settings_snapshot.json`: all settings used, with a fingerprint. For SiB4 runs this includes the predictors actually used.
- `settings_used.py`: literal copy of the settings file.
- `xgb_model.json`, `best_params.json`, `best_xgboost_parameters.csv`, `xgboost_hyperparameter_search.csv`
- `tuning_distributions.json`: parameter values sampled in each iteration, when staged search is enabled.
- `final_refit_model.json`: model fitted on training plus test years using the selected parameters.
- `final_refit_evaluation_2025.csv`: 2025 pixel predictions from the refitted model, including observed values and differences.
- `metrics.csv`: metrics from the training-period model, including its independent test-period metrics and its 2025 evaluation.
- `feature_importance.csv` / `.png`, `permutation_importance_test.csv`, `permutation_importance.png`
- `training_table_2000_2019.csv`, `test_table_2020_2024.csv`, `evaluation_2025.csv` (predictions from the training-period model, per pixel and year, with `predicted` and `difference`; filenames are fixed even when the training start year changes)
- `shap_summary_beeswarm.png`, `shap_importance_bar.png`, `shap_values.csv` (only if `RUN_SHAP = True`): SHAP on the test years 2020–2024. `shap_values.csv` has one row per pixel and year with a `shap_<feature>` column per predictor, and is reused on the next run unless `OVERWRITE_MODEL = True`.
- `annual_reconstruction_cluster_<N>.png`: reconstruction from the training-period model, not the final refit.
- `experiment_summary.png`: combined reconstruction, period scores and test-period SHAP plots.

The pipeline creates the summary after SHAP when `RUN_SHAP = True`. To generate
it for an existing experiment without rerunning training, run from the project
root:

```bash
python -m exec.visualization.summary outputs/experiments/era5_baseline/cluster_0
```

The summary requires the saved training, test and evaluation tables, settings
snapshot, and both SHAP images. If final-refit predictions exist, they are used
for the target-year point and scores; otherwise the training-model evaluation
is used and labelled. The target-year annual R² is not defined for one year.
The SHAP plots always describe the training-period model on the test years,
not the final refit. If `RUN_SHAP = False`, the pipeline does not update the
summary.

## Exploratory data diagnostics

Set `RUN_DATA_DIAGNOSTICS = True` in the selected settings file to run
diagnostics before pixel-table filtering and model training. The default is
`False`. `DIAGNOSTICS_REFERENCE_YEARS` defaults to 2001–2024 and
`DIAGNOSTICS_COMPARISON_YEAR` to 2025. All requested years must be present in
the preprocessed fields and source data. Diagnostics use the selected predictors
and the fixed `CLUSTER_TO_MODEL` map fitted on `TRAIN_YEARS`; they do not
redefine the cluster, retune, or change model inputs. Diagnostic-only settings
do not affect the model compatibility fingerprint.

Outputs are in `outputs/experiments/<EXPERIMENT_NAME>/cluster_<N>/data_diagnostics/`:

- `annual_values.csv` and `timeseries_<variable>.png`: cluster sums,
  predictor means, valid-cell counts and coverage. Burned-area sums are in ha;
  meteorological and other predictor sums are **sums of grid-cell values**, not
  spatially integrated physical quantities. The dashed line is the mean of
  the available annual reference values.
- `maps_<variable>.png` and `.csv`: the per-cell mean of available annual
  reference-season values versus the comparison year, with a shared colour
  scale. The CSV includes the number of reference years available at each cell.
- `temporal_correlation_{reference,including_comparison}.{csv,png}` and
  corresponding `temporal_paired_years_*.csv`: pairwise Pearson correlations
  between annual cluster **sums**, not pixel-level relationships.
- `spatial_correlation_<year>.csv` and `spatial_paired_cells_<year>.csv`:
  pairwise correlations across matching cluster cells within each year. The
  comparison year has a heatmap. The reference summary heatmap and CSV contain
  the median of yearly coefficients, not a pooled correlation;
  `spatial_reference_valid_years.csv` counts coefficients used in each median.
- `pixel_temporal_correlation_<predictor>.{csv,png}`: per-cell correlations
  between burned area and each predictor over reference years. The CSV includes
  paired-year counts.

Every correlation uses pairwise finite values and is missing for constant
series or fewer than two pairs. Years with no valid cells have missing sums
and means, not zero. Coverage counts refer to the fixed cluster mask, but
different variables and years can have different valid cells. To avoid
inheriting false zeros from the existing model preprocessing, diagnostics also
read source data to construct validity masks: a cell requires at least one valid
source observation in the configured season (and, for SiB4, a valid land unit
of the requested PFT). The MODIS mask requires at least one valid native pixel
in the model grid cell. This may require additional I/O; the MODIS and SiB4
validity masks are cached. These masks do not change the model's cached values.

Validity counts do **not** guarantee complete monthly, native-pixel or land-unit
coverage. Partial missingness can still affect a seasonal field, and the
existing model preprocessing does not retain enough information to quantify
all such effects. In particular, MODIS missing native observations can reduce
estimated burned area and missing SiB4 land-unit contributions can reduce
weighted sums. Inspect coverage alongside the plots.

The configured `t2m`, `d2m`, windspeed and VPD use seasonal means; VPD and
windspeed are derived before that aggregation. `tp` uses a seasonal sum of the
input values, not a spatial precipitation volume. In the supplied ERA5 file,
`tp` has units `m` and `GRIB_stepType=avgad`; the pipeline sums the available
monthly values without multiplying by month length. Do **not** assume this is a
seasonal precipitation accumulation without confirming the source product's
accumulation convention. Similarly, ERA5 monthly means are not day-weighted.
SiB4 seasonal means average the available time samples; the supplied monthly
files contain sub-daily samples. No aggregation or model setting is changed by
diagnostics.

These are descriptive correlations, not evidence of causation; pixels and
consecutive years need not be independent. Inspecting 2025 is useful, but
choosing features or methods from these plots makes it less independent as a
final evaluation year.

## Notes

- **ERA5 `tmax`:** if the ERA5 file holds monthly data, the daily maximum in the original script is effectively monthly `t2m`.
- **Cluster 3:** with `K = 3`, valid clusters are 0, 1 and 2.
- **Tuning metric:** the default `settings.py` uses `yearly_forward` and annual R²; other settings files can choose differently.
- **Reproducibility:** results are tied to the library versions used (including Hyperopt, NumPy, XGBoost, scikit-learn and xarray). Tuning with the same seed and settings gives the same results in the same environment.

## Hyperparameter search methods

`SEARCH_METHOD` selects `"random"` or `"hyperopt"` (TPE). Older settings
files without this option use random search. Both methods propose values from
the configured `PARAM_DISTRIBUTIONS` and use the same validation folds and
selection metric; neither changes the pixel-level training objective.
Hyperopt requires the `hyperopt` package, which is not imported for random runs.

For continuous ranges, use the separate 200-trial experiment:

```bash
python exec/run_pipeline.py settings_baseline_hyperopt_continuous_200
# or: sbatch submit_pipeline settings_baseline_hyperopt_continuous_200
```

It inherits the ERA5-only, yearly-forward annual RMSE settings from
`settings_baseline_hyperopt_rmse.py` and uses the same minimum and maximum
values as that experiment's five discrete lists. `max_depth` is sampled as
an integer from 2 through 8; learning rate, minimum child weight, subsample
and column subsample are continuous uniform ranges. Omitted XGBoost parameters
still use installed-version defaults. The ten folds require 2,000 validation
model fits, plus the training-period fit and final refit. This experiment
inherits `OVERWRITE_MODEL = True`: rerunning it retunes and overwrites results.
The settings snapshot records all effective settings; `settings_used.py` imports
the base settings file, so retain that file and its version for reproduction.

Hyperopt `PARAM_DISTRIBUTIONS` entries may be lists (discrete choices) or
`{"type": "uniform", "low": ..., "high": ...}` for continuous values, or
`{"type": "integer", "low": ..., "high": ...}` for integer values with
inclusive integer bounds. Integer sampling uses quantized uniform draws.
Range entries are not supported by random search.

The separate ERA5-only experiment `settings_baseline_hyperopt_rmse.py` uses
Hyperopt, yearly-forward validation and pooled annual RMSE:

```bash
python exec/run_pipeline.py settings_baseline_hyperopt_rmse
# or: sbatch submit_pipeline settings_baseline_hyperopt_rmse
```

It tunes the five uncommented distributions. Omitted `n_estimators`, `gamma`,
`reg_alpha` and `reg_lambda` use the installed XGBoost version's defaults.
Like its baseline source, this settings file has `OVERWRITE_MODEL = True`, so
each run retunes and overwrites that experiment's models.
For a comparison, copy this settings file, change `SEARCH_METHOD` to `"random"`
and give the copy a different `EXPERIMENT_NAME`; keep the other scientific
settings identical. Search method and relevant settings are fingerprinted.

For Hyperopt, `N_PARAMETER_CANDIDATES` is the total trial budget, not an
increment; TPE may propose the same combination more than once. Its initial
trials are random, so 40 trials leave limited opportunity for adaptive search.
Consider a larger budget when computationally practical. With ten forward
folds, 40 trials require 400 validation model fits, plus the final fits.
`RANDOM_STATE` seeds both methods. An interrupted Hyperopt search restarts
rather than resuming individual trials. Staged search (`N_OPTIMIZATIONS > 1`)
is supported only for random search.

## Hyperparameter tuning schemes

All schemes judge candidates on the **annual regional total** of burned area in held-out validation years. They differ in how the folds are built and how the score is aggregated. Choose with `TUNING_SCHEME` and `TUNING_METRIC` in the settings file.
The default `settings.py` selects `"yearly_forward"`; older settings files
that omit `TUNING_SCHEME` retain the `"original"` compatibility fallback.

| `TUNING_SCHEME` | Folds | Score |
|---|---|---|
| `"original"` | `VALIDATION_FOLDS` (2 validation years each) | R² per fold, mean over folds (as in the original scripts) |
| `"pooled"` | `VALIDATION_FOLDS` | predictions of all folds pooled, one score over all 6 validation years |
| `"yearly_forward"` | train on years before Y, validate on Y, for Y = `TUNING_FIRST_VALIDATION_YEAR` (default 2010) to 2019 | pooled over the 10 validation years; about 3× more model fits per candidate |
| `"leave_one_year_out"` | every training year Y is validated once; fit on all other training years except the `TUNING_BUFFER_YEARS` (default 1) neighbours on each side of Y | the out-of-fold annual totals of all years are pooled into one R²; one fit per training year per candidate (about 19 with the current data, roughly 6× the cost of `"original"`) |

`TUNING_METRIC` is `"annual_r2"` (higher is better) or `"annual_rmse"` (lower is better; no variance denominator).

### Staged hyperparameter search

`N_OPTIMIZATIONS` defaults to 1 when absent: this is the original random search.
For a separate staged baseline run, use:

```bash
sbatch submit_pipeline settings_baseline_staged
```

In `settings_baseline_staged.py`, `N_PARAMETER_CANDIDATES = 40` and
`N_OPTIMIZATIONS = 2` request 40 candidates per iteration (80 in total).
Each candidate uses all validation folds, so yearly-forward tuning with ten
folds fits 800 models. Increase the job time limit if needed.

The first iteration samples the original discrete `PARAM_DISTRIBUTIONS` with
the original seed. After each iteration, the five best candidates across all
iterations define the next discrete distributions. For each parameter, the
new values include each top candidate's value, its neighboring values and
their midpoints. A top value at an edge also extends one neighboring step
beyond that edge, including its midpoint; values outside the supported
XGBoost parameter limits are omitted. Integer parameters use the integer
neighbors of each midpoint. A singleton distribution cannot expand.
Parameters are sampled independently from these lists, so new combinations
can mix values from different top candidates. New candidates already evaluated
are excluded; if there are not enough unique combinations, tuning raises an
error. Later iterations use `RANDOM_STATE + iteration - 1`.

The search CSV includes an `iteration` column for staged runs and ranks all
candidates together. The saved `tuning_distributions.json` records the values
used in each iteration. More searches can overfit the same validation years;
the test period and target year are not used to refine the distributions.

**Why the original scheme is problematic.** Each fold's R² rests on only **two data points**. R² is relative to the variance of the observed totals, so if the two years burned similar amounts, even a small error gives a very large negative R². Validation scores are therefore extreme (about -22 for ERA5 and -8 for SiB4 in the stored original runs), while test-period R² is much better. The candidate ranking is driven by a few lucky or unlucky years, so the chosen hyperparameters may not generalise, and with-versus-without-SiB4 differences may partly reflect this noise.

**Extra diagnostics.** The search CSV (`xgboost_hyperparameter_search.csv`) always contains, for every candidate:
- `mean_validation_annual_r2` and `std_validation_annual_r2`
- `validation_annual_rmse`
- `pooled_validation_annual_r2`
- `pooled_validation_skill_vs_mean`: 1 − SSE / SSE of a reference forecast (the mean annual total of the fit years). A value above 0 means better than that reference.
- `selection_score`: the value actually used for ranking

`metrics.csv` also records the scheme, metric and these best-candidate values.

**Notes.**
- Each experiment stores its scheme in `settings_snapshot.json`. Choose a new `EXPERIMENT_NAME` when you switch scheme, otherwise the run stops (see "Caching and reruns").
- `"yearly_forward"` keeps the time order for model fitting. The cluster map is still fitted on all training years, including the validation years.
- `"leave_one_year_out"` does train on later years, which is acceptable for ranking candidates but not for estimating operational skill. The buffer (`TUNING_BUFFER_YEARS`) drops neighbouring years to limit leakage through year-to-year memory (fuel, soil moisture); `0` gives plain leave-one-year-out. Check the annual totals for a strong trend before relying on it. The test years (2020–2024) and 2025 are never used in tuning. The K-means clusters use all training years, which is a mild leak in every scheme.
- Use identical folds and seeds for the ERA5 and ERA5+SiB4 experiments so tuning noise is not attributed to SiB4.
- With about 20 annual points per cluster, differences between candidates, and between experiments, can still be within noise. For the with-versus-without-SiB4 comparison, consider a bootstrap or repeated-seed spread of the test metrics.
- Folds with a single validation year have no R². Those entries are NaN in `fold_annual_r2`, and only pooled scores are used.
