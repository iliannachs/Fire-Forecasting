# Fire Forecasting Version Comparison and Merge Log

## Step 1 — Compare the two project folders

**Status:** Inspection and comparison only. No application code, model settings,
or forecast configuration has been merged or changed.

**Comparison date:** 2026-12-17  
**Target/newer copy:** `Fire-Forecasting_v20261217`  
**Older source:** `Fire-Forecasting_v20261130`

### Summary

The 2026-11-30 folder contains an optional SEAS5 ensemble forecasting stage
that is absent from the 2026-12-17 folder. Its implementation includes a
forecast reader, an ensemble forecaster, forecast plots, forecast settings,
and an optional pipeline invocation.

The 2026-12-17 copy has newer model-development and analysis functionality
that must be retained: a broader hyperparameter-search implementation,
exploratory data diagnostics, and a separate cluster-level workflow. The two
versions also differ in their shared pipeline interfaces, so copying the older
pipeline or settings files wholesale would overwrite newer functionality.

### Repository state and comparison scope

- Both folders are treated as complete versions to compare. **Every file
  present in each folder is in scope, including modified and untracked files;
  commit status does not determine whether a file is considered part of that
  version.**
- `Fire-Forecasting_v20261130` has Git metadata showing branch
  `fire-forecasting-modular`, at commit `710388d` (`Modular fire forecasting
  pipeline`), tracking `origin/fire-forecasting-modular`. Its current folder
  also contains modified `README.md`,
  `exec/experiment.py`, `exec/model/trainer.py`, `exec/run_pipeline.py`,
  `settings.py`, `settings_baseline.py`, `settings_sib4.py`, and
  `submit_pipeline`; it also contains `exec/forecast/`,
  `exec/visualization/forecast_plotter.py`, and
  `exec/visualization/summary.py`. All of these files were included in the
  comparison as part of the older version.
- `Fire-Forecasting_v20261217` has no `.git` metadata in the inspected folder.
  Its history and cleanliness could not be established from this copy.
- The comparison covers project source, settings, documentation, and
  folder-level artifacts. Generated model/output files are identified
  separately from application source; whether any such artifacts are needed
  is a later merge decision.

### Findings: SEAS5 functionality present only in the older folder

The following implementation files are present in the 2026-11-30 folder and
absent from the 2026-12-17 copy:

- `exec/forecast/forecaster.py` — optional seasonal forecast orchestration:
  assigns each trained-model predictor to forecast, forecast-driven SiB4, or
  historical input; applies the trained model to ensemble members; calculates
  regional totals and climatological percentile summaries; writes prediction
  tables and predictor-consistency diagnostics.
- `exec/forecast/seas5_reader.py` — reads and aligns SEAS5 meteorology and
  SEAS5-driven SiB4 fields with the historical preprocessing/grid conventions.
  It includes derived-variable handling and unit conversion hooks.
- `exec/visualization/forecast_plotter.py` — ensemble forecast
  spaghetti/distribution/percentile-bin plots and an ensemble-mean spatial
  plot.

The older `settings.py` adds an optional `RUN_SEAS5_FORECAST` switch and
forecast-specific configuration for year, ensemble members, observed
climatology years, percentile bins, SEAS5 file layout and variables, unit
factors, and initialization/lead mappings with associated SiB4 forecast
directories. The switch is off by default in that file. These are scientific
and data-location settings; this comparison does not select or change any of
their values.

The older `exec/run_pipeline.py` invokes `SeasonalForecaster` after model
training, predictions, evaluation, and plots, passing the trained model,
feature order, and annual totals. There is no comparable SEAS5 stage in the
newer pipeline.

### Findings: functionality to preserve from the newer folder

- **Hyperparameter search:** the newer `exec/model/trainer.py` supports both
  random and Hyperopt search (`SEARCH_METHOD`), while the older working copy
  does not. The newer implementation also validates that Hyperopt and staged
  optimization options are used consistently. Both copies contain tuning
  schemes and staged-search logic, but the newer README additionally documents
  continuous Hyperopt search and its use.
- **Exploratory diagnostics:** the newer `exec/visualization/visualizer.py`
  and `Preprocessor` diagnostic APIs produce annual, temporal, spatial, and
  per-pixel diagnostics. New settings include `RUN_DATA_DIAGNOSTICS`,
  `DIAGNOSTICS_REFERENCE_YEARS`, and `DIAGNOSTICS_COMPARISON_YEAR`. The newer
  `exec/experiment.py` excludes diagnostic-only controls from experiment
  fingerprints.
- **Preprocessing API:** the newer `exec/preprocessing/preprocessor.py`
  separates field preparation (`prepare_fields`) from table preparation
  (`prepare_tables`) and exposes `diagnostic_fields`. The older pipeline uses
  the combined `prepare()` API. The grid-alignment and historical predictor
  helpers used by the SEAS5 modules are present in both versions, but the
  newer pipeline's staged preparation must be preserved.
- **Other newer material:** the newer copy has a `settings/` directory with
  example configurations and a `cluster_level/` workflow, including its own
  run script, settings, test, and result artifacts. These have no equivalent
  in the older folder.
- The newer README describes the diagnostics and Hyperopt workflows. The
  older README has local edits documenting staged tuning; it should not
  replace the newer README wholesale.

### Differences in shared files

The following shared files differ and require selective integration rather
than wholesale replacement:

| Shared file | Integration concern |
|---|---|
| `README.md` | Newer copy documents diagnostics and Hyperopt. Older copy has local staged-search edits. Add SEAS5 usage/output documentation to the newer README without dropping its newer sections. |
| `exec/experiment.py` | Newer copy includes `SEARCH_METHOD` in settings snapshots/fingerprints and handles diagnostic settings. Preserve these while making sure forecast settings are represented consistently when forecasting is enabled. |
| `exec/model/trainer.py` | Newer copy has Hyperopt behavior absent from the older working copy. Keep the newer trainer unchanged for the forecast integration. |
| `exec/preprocessing/preprocessor.py` | Newer copy adds diagnostic and split-preparation APIs. Preserve them; confirm forecast execution uses the newer preparation lifecycle. |
| `exec/run_pipeline.py` | Newer copy adds data diagnostics and uses split preprocessing. Add the optional forecast hook in a way that retains those stages and passes the trained model, `feature_cols`, and annual totals. |
| `settings.py` | Shared scientific/model settings differ in additions and organization. Add only the needed optional forecast configuration after reviewing its paths and values; retain newer diagnostics and search options. |

### File-tree differences

- Older-only source/configuration items: `exec/forecast/`,
  `exec/visualization/forecast_plotter.py`, root-level
  `settings_baseline.py` and `settings_sib4.py`, and `.gitignore`.
- Newer-only source/configuration items: `exec/visualization/visualizer.py`,
  `settings/`, and `cluster_level/`.
- The newer copy also contains `outputs/` experiment artifacts. These are
  generated results, not candidate source files for this feature merge.
- `exec/visualization/summary.py` exists in both working trees; in the older
  Git repository it is untracked. Keep the newer copy unless a later focused
  comparison shows a required forecast-specific change.

### Risks and checks identified for a later merge step

1. **Do not copy the older `exec/run_pipeline.py`, `settings.py`,
   `exec/model/trainer.py`, `exec/experiment.py`, or README over the newer
   versions.** These contain overlapping code and would lose newer behavior.
2. The forecast modules depend on the trained model's feature names/order,
   the preprocessor's grid and historical fields, cache support, and
   initialization-specific input paths. Integrate and validate these against
   the newer `prepare_fields` / `prepare_tables` flow.
3. Keep the SEAS5 stage explicitly optional. It should not run during ordinary
   training unless enabled in settings.
4. The older forecast code has no dedicated forecast tests in the inspected
   tree. A later implementation step should add focused checks for the
   integration and avoid running full data/model analyses just to test the
   hook.
5. Before using the older SEAS5 defaults, review all forecast-year, ensemble,
   climatology, lead-time, file-pattern, unit-factor, and filesystem-path
   values with the project owner. No values have been endorsed or altered in
   this comparison.
6. Preserve the contents of both source folders; this Step 1 comparison did
   not modify either project folder's application code.

### Step 2 integration boundary

The 2026-12-17 copy remains the base. The SEAS5 implementation modules,
optional forecast configuration, pipeline hook, model-fingerprint handling,
and README documentation were integrated without replacing the newer trainer,
diagnostic flow, visualizer, cluster-level workflow, or existing outputs.
Review the configured scientific and filesystem settings before enabling a
forecast.

**Step 1 result:** comparison documented. No merge or application-code changes
were made as part of Step 1; Step 2 implementation is recorded below.

## Step 2 — Add SEAS5 functionality to the newer copy

**Status:** Implemented. Testing has not been run, as requested; validation is
deferred to Step 3.

### Changes implemented

- Copied `exec/forecast/forecaster.py` and
  `exec/forecast/seas5_reader.py` from the 2026-11-30 folder into the
  2026-12-17 folder.
- Copied `exec/visualization/forecast_plotter.py` into the 2026-12-17 folder.
- Added `exec/forecast/__init__.py` so the forecast implementation is an
  explicit package.
- Added the optional SEAS5 configuration to the newer `settings.py`, preserving
  the older file's forecast year, ensemble list, initialization mappings, file
  patterns, variables, and unit factors. `RUN_SEAS5_FORECAST` remains `False`
  by default.
- Set `FORECAST_CLIM_YEARS` to 2001–2024, excluding forecast year 2025, as
  explicitly confirmed by the project owner.
- Added an optional forecast call after the existing model, evaluation,
  plotting, and SHAP stages in `exec/run_pipeline.py`. It passes the trained
  model, its feature order, and the annual totals to `SeasonalForecaster`;
  existing diagnostics, staged preprocessing, and model training remain in
  place.
- Updated `exec/experiment.py` so forecast-only settings remain in
  `settings_snapshot.json` but are excluded from the trained-model
  compatibility fingerprint. This avoids requiring a model retrain merely to
  enable or alter the separate forecast stage.
- Updated `README.md` with the optional forecast behavior, settings to review,
  and output locations.
- The 2026-11-30 source folder has not been modified.

### Resolved configuration question

In the older `settings.py`, the climatology setting was
`FORECAST_CLIM_YEARS = list(range(2001, 2026))`, which includes 2025 because
the range's upper bound is exclusive. Its adjacent comment says “2025 left
out on purpose.” Since `FORECAST_YEAR` is also set to 2025, these statements
conflicted. The project owner confirmed that 2025 must be excluded. The newer
settings therefore use `list(range(2001, 2025))`, yielding 2001–2024.

### Step 2 outcome

The SEAS5 forecast feature is integrated into the 2026-12-17 copy and remains
opt-in. Newer tuning, diagnostics, preprocessing, visualization, and
cluster-level functionality have been retained. No tests, imports, or
forecast/model execution were run; perform validation in Step 3.

## Step 3 — Testing progress and remaining plan

**Status:** SEAS5-disabled parity reported as passed by the project owner.
SEAS5-enabled validation remains. Ownership of remaining tests is to be agreed;
Copilot has not run the tests below.

On 2026-12-17, the project owner reported that the integrated version with
`RUN_SEAS5_FORECAST = False` produced bitwise-identical results to the original
`Fire-Forecasting-modular` version. This satisfies the reported parity check;
the exact files, settings, comparison method, and any excluded metadata were
not specified. No independent verification or broader coverage is implied.
An audit of older saved outputs is no longer a priority.

### Reference and comparison context

- Compare the complete current folders:
  `Fire-Forecasting-modular` is the reference and
  `Fire-Forecasting_v20261217` is the integrated copy. The current working
  folder contents are the reference; commit status does not limit the
  comparison.
- In the inspected folders, `exec/model/trainer.py`,
  `exec/preprocessing/preprocessor.py`, and `exec/evaluation/evaluator.py`
  are byte-identical. `exec/run_pipeline.py`, `exec/experiment.py`, and
  `settings.py` differ as expected from the SEAS5 integration.
- Both folders had an `era5_default_forward/cluster_0` output directory when
  first inspected. Their stored model fingerprints were both `c37ca6b4f2`.
  The earlier inspection did not establish artifact equality; the owner's
  subsequent parity result is recorded above.
- The reference's root `settings.py` does not define a forecast climatology.
  It defines `YEARS_TARGET = list(range(2001, 2026))`, which includes
  2001–2025. The project owner reports having a climatology covering
  2001–2026. This is recorded as distinct context, not silently mapped to a
  setting.
- For the requested **SEAS5-disabled** parity run, forecast climatology is
  unused because the optional forecaster is not called. The integrated
  settings currently use `FORECAST_CLIM_YEARS = list(range(2001, 2025))`
  (2001–2024) for `FORECAST_YEAR = 2025`, per the explicit Step 2 decision.
  Before any SEAS5-enabled test, clarify whether the stated 2001–2026 range is
  the observed climatology to use and which forecast year must be excluded.

### SEAS5 testing precautions

- `settings_seas_test.py` enables SEAS5 and SiB4 for 2025, with February and
  June initializations and members `00`–`50`. Forecast SiB4 paths use `EU/`;
  verify the paths and units against the data.
- The configured 2001–2024 climatology excludes 2025. Confirm whether the
  owner's separately mentioned 2001–2026 climatology is intended instead,
  still excluding 2025. The code does not automatically exclude that year.
- `OVERWRITE_MODEL = TRUE` retrains and can overwrite an existing experiment.
  Use isolated outputs or a distinct manual name and appropriate cache
  locations when testing.
- Step 4 resolved the February sourcing concern: the forecast configuration
  now uses SEAS5 leads 1–7 for February–August and forecast-driven SiB4 for
  April–May. The configured files were confirmed available for ensemble `00`
  and the expected member range.

**Next:** Agree who performs each remaining test and the subset to run first.

### Experiment-name automation added

After the Step 3 plan was recorded, automatic experiment naming was added to
all five Python settings files in the 2026-12-17 folder. The generated format
is `<driver>[_sib4]_<search_method>_<fold>_<metric>_<total_candidate_count>`.
`RUN_SEAS5_FORECAST` selects the `seas5` label; otherwise the label is `era5`.
`USE_SIB4` adds `_sib4`; `yearly_forward` maps to `forward`; annual R²/RMSE map
to `r2`/`rmse`; the count multiplies `N_PARAMETER_CANDIDATES` by
`N_OPTIMIZATIONS`. `MANUAL_EXPERIMENT_NAME` overrides the generated value when
non-`None`.

Added `tests/test_experiment_naming.py` and listed it as test 3.10 above. It
was run with the Step 4 targeted suite and passed.

## Step 4 — Forecast visualization

**Status:** Implemented. Targeted unit tests passed; the end-to-end forecast
pipeline and climate-data calculations were not run.

### Confirmed scope

- Use the 2001–2024 climatology, excluding forecast year 2025.
- Plot all configured ERA5 and SiB4 predictors over February–August.
- Driver maps cover Iberia and outline the modeled cluster; driver time series
  summarize the modeled cluster.
- Burned-area maps show only the modeled cluster. They compare observed
  climatology, observed 2025, the ERA5-driven model prediction, and the
  SEAS5 ensemble mean. Burned-area predictions remain JJA totals.
- The February initialization must not substitute historical values for
  post-initialization drivers. April–May SEAS5 and forecast-driven SiB4 inputs
  are used instead.

### Implemented

- Added monthly predictor extraction for historical ERA5/SiB4 fields and
  monthly forecast-field readers for SEAS5 meteorology and SEAS5-driven SiB4.
- Added per-predictor monthly time-series and map figures. Map panels share
  predictor-specific scales and show climatology, ERA5 2025, forecast mean,
  and forecast ensemble standard deviation. Labels include units, configured
  aggregation/months, initialization, lead, and available member count.
- Added a cluster-only burned-area comparison map. Existing annual-total
  spaghetti, violin, percentile-bin, and spatial-mean figures remain.
- February settings now map February–August to leads 1–7 and use
  forecast-driven SiB4 for the April–May predictors. The relevant SEAS5 files
  and SiB4 monthly files were confirmed present for the configured members.
  The June initialization continues to use pre-initialization historical
  values and June–August forecast inputs.
- Updated the README and added `tests/test_forecast_visualization.py`.

### Validation

`python -m pytest -q tests` passed (10 tests). These cover monthly aggregation,
monthly field alignment, February predictor-source planning, pre-initialization
values, burned-area map inputs, and generated figure files. A read-only
February-initialization smoke test read all 14 configured predictors for
ensemble `00` across February–August. The full model/forecast pipeline and
historical climatology extraction were not run.

## Step 5 — Predictor-selection integration

**Status:** Implemented for normal ERA5/SiB4 training; targeted unit tests pass.
The full climate-data pipeline and forecast-enabled selected-predictor workflow
have not been run. SEAS5 is deliberately blocked for selected daily and legacy
candidate pools until matching forecast inputs are available.

### How Step 5 works

Step 5 extends the existing modular pipeline with an optional, training-only
forward predictor selection stage. It does not replace the model trainer:
selection uses the trainer repeatedly to tune and compare candidate feature
sets, while the normal pipeline remains responsible for the final fit,
evaluation, refit, and figures.

The workflow is:

1. The preprocessor prepares the existing monthly ERA5 fields and SiB4 fields,
   plus an optional set of ERA5 features derived from hourly files. It builds
   training, test, and evaluation tables, and may write per-feature missingness
   coverage for the training period.
2. If `VARIABLE_SELECTOR` is enabled, the pipeline creates a
   `PredictorSelector`. Candidate meteorological predictors are considered
   first, then SiB4 predictors are considered on top of the selected
   meteorology.
3. For each eligible candidate, the selector creates a temporary feature set
   by appending that candidate to the current selection. It calls the existing
   trainer once for that complete feature set, using the configured search
   method, annual-RMSE metric, validation folds, parameter distribution, and
   training-period data only.
4. Candidates that have absolute Pearson correlation greater than `0.9` with
   an already selected predictor are skipped. The remaining candidates are
   ranked by their tuned validation RMSE.
5. The first meteorological candidate is the one with the lowest validation
   RMSE. Each later candidate is retained only if it improves the current
   validation RMSE by at least 1%. Relative improvement is
   `(current_rmse - candidate_rmse) / current_rmse`. A stage stops when no
   eligible candidate passes the threshold or the stage reaches eight predictors.
6. A completed selection is saved with its ordered feature names, tuned
   parameters, selection path, attempted-candidate scores, and sample coverage.
   Reusing the saved selection requires a compatible experiment fingerprint;
   an interrupted or incompatible selection produces an explicit error.
7. The final selected feature set and its winning tuning result are passed to
   the existing training, test prediction, evaluation, and final-refit stages.
   Test-year and 2025 observations do not influence predictor choice or
   hyperparameter selection.

In short: **prepare fields -> tune every eligible feature set -> rank by
training-validation RMSE -> retain improving, non-correlated features -> train
and evaluate the final selected model**.

`VARIABLE_SELECTOR=False` does not delete or overwrite a compatible saved
selection. It may reuse that selection, but an experiment that has no saved
selection continues with the normal configured predictors. A fresh selection
should use a new experiment name rather than `OVERWRITE_MODEL`, which only
controls the existing model and hyperparameter overwrite behavior.

Step 5 currently does not support SEAS5 forecasts together with predictor
selection. Matching forecast fields and common-case validity masks for selected
monthly, daily-derived, and SiB4 predictors are not yet implemented.

### Implementation added

- Added `exec/model/predictor_selector.py` for training-only forward selection.
  It tunes each eligible feature set with the existing trainer, filters
  correlated candidates using absolute Pearson correlation greater than `0.9`,
  applies the 1% relative-RMSE improvement rule, and stops each stage at the
  configured predictor limit.
- Integrated optional selection into `exec/run_pipeline.py` through
  `VARIABLE_SELECTOR`. Selection can run before final model training and can
  reuse a compatible completed selection. The switch does not change the
  experiment name or trained-model fingerprint.
- Added `exec/preprocessing/daily_era5_predictors.py` for hourly ERA5-derived
  seasonal features. It supports the 17 configured daily features, precipitation
  unit conversion, daily resampling, and explicit incomplete-season errors.
- Updated `exec/preprocessing/preprocessor.py` to prepare monthly ERA5 fields,
  daily-derived ERA5 fields, and SiB4 fields together, while keeping the fixed
  cluster map and existing preprocessing flow.
- Added common-complete-case filtering and `selection_coverage.csv` reporting.
  Coverage includes cluster rows, missing rows, and common complete rows for
  each feature and year.
- Added `predictor_selection.json`, `selection_path.csv`, and
  `selection_all_candidates.csv` experiment outputs, plus an interruption marker
  for selections that stop before completion.
- Added `settings_selector.py` as a forward-selection example. It imports the
  SEAS5 test settings, disables the forecast stage, enables
  `VARIABLE_SELECTOR`, configures daily ERA5 candidates and legacy cluster-0
  SiB4 candidates, and appends `_selector` to the generated experiment name.
- Updated `exec/experiment.py` so selection controls are included in settings
  snapshots and do not make ordinary model runs incompatible.
- Added `tests/test_predictor_selection.py` for candidate tuning, relative-RMSE
  improvement, correlation filtering, interrupted reuse, candidate-pool
  compatibility, daily feature thresholds, precipitation units, missing SiB4
  PFT values, and common-case coverage.

### Complete-cluster and PFT fix implemented

A real-data diagnosis showed that predictor selection was shrinking every
training and test table to only two cluster-0 pixels. This was not caused by the
fire-regime clustering: cluster 0 still contains 39 pixels, and the cluster map
is unchanged. The reduction came from applying candidate-wide `dropna()` to the
full prepared table before selection.

The implementation now separates full-cluster data from candidate comparison:

- `_build_pixel_table()` preserves every valid burned-area row in the modeled
  cluster and no longer drops rows because unrelated predictors are missing.
- `PredictorSelector.select()` tests each candidate with a temporary complete
  frame containing only rows complete for the current selected features plus
  that candidate.
- Correlation filtering uses the same candidate-specific complete frame as
  tuning.
- Candidate tuning, correlation checks and common-case coverage now use the
  same sample.
- Hyperparameter tuning receives only the candidate feature set, while the
  normal final model uses the selected feature list independently.
- `selection_all_candidates.csv` records candidate-specific complete row counts
  and complete rows by year.

### SiB4 absent-PFT interpretation

Source and cached-file checks confirmed that missing PFT entries represented
absent PFT coverage, not invalid modeled SiB4 data. The PFT builder now applies
this rule:

- If the target PFT is absent from a cell, the predictor value is `0.0`.
- If the PFT is present but the requested variable is genuinely unavailable,
  the result remains `NaN`.
- `require_valid=True` remains available for validity-masked analyses and
  explicitly keeps absent PFT cells as `NaN` in that mode.
- Normal and selector SiB4 fields use `require_valid=False`, so absent PFTs
  become valid zero predictors.

A source-level read of the selector PFT candidates confirmed that this encoding
restores all 39 cluster-0 pixels for the tested PFT fields. For example:

- `cwt_stem_enf`: 39 finite pixels, 4 zeros where the PFT is absent;
- `capacc_liq_dbf`: 39 finite pixels, 35 zeros;
- `cwt_stem_shb`: 39 finite pixels, 6 zeros;
- `capacc_liq_c3c`: 39 finite pixels, 39 zeros;
- `cwt_brwn_enf`: 39 finite pixels, 4 zeros.

These are the expected physical PFT-zero semantics, not missing-data removal.

### Validation after the fix

The implementation passes the existing targeted suite:

```text
15 passed in 8.18s
```

Validation coverage added to the suite:

- absent PFT with `require_valid=False` is zero;
- absent PFT with `require_valid=True` remains NaN;
- candidate-specific complete-case filtering retains complete rows only for the
  actual candidate feature set;
- normal full-cluster table assembly no longer depends on candidate-wide
  missingness.

A new real-data rerun is still required to verify, from generated files, that:

- selector training tables contain 39 rows per training year;
- selector test and evaluation tables retain the complete cluster;
- annual selector burned-area totals match the normal experiment;
- `selection_coverage.csv` and
  `selection_all_candidates.csv` distinguish PFT-zero values from genuine
  missing values;
- no cache variant created with the old `require_valid=True` PFT semantics is
  silently reused.

The normal training run and existing fire clustering remain unchanged. The
selector now evaluates candidate feature sets on complete cases for those sets,
without reducing the underlying model cluster to the intersection of every
candidate. This addresses the observed 2-pixel table and should remove that
source of apparent severe overfitting before hyperparameter conservativeness is
interpreted from a rerun.

## Step 6 — Copy-ready selected predictors and SEAS5 daily-feature support

**Status:** Copy-ready export and SEAS5 daily-reader foundation implemented;
focused tests and a February ensemble-00 smoke test pass. Fixed-subset end-to-end
ERA5/SEAS5 runs and June initialization testing remain.

### Implementation progress

- Added `DAILY_ERA5_FEATURES` subset support to
  `DailyEra5Predictors.fields()`. When absent, all 17 features remain candidates;
  when present, only the named fixed subset is prepared.
- Added `DAILY_ERA5_FEATURES` validation and candidate-pool handling to
  `exec/run_pipeline.py`.
- Added copy-ready fields to completed `predictor_selection.json`:
  `ERA5_PREDICTORS`, `DAILY_ERA5_FEATURES`, `DAILY_ERA5_SETTINGS`,
  `SIB4_PREDICTORS_BY_CLUSTER`, and `BEST_PARAMETERS`.
- Added `Seas5Reader.daily_fields()` to derive historical-style daily features
  from hourly SEAS5 land-point fields.
- Added `Seas5Reader.historical_daily_fields()` support for historical May ERA5
  antecedent periods in the June initialization.
- Added `era5_daily` forecast source planning and `seas5_daily` member routing
  in `SeasonalForecaster`.
- February initialization daily fields read May–August forecast data; June
  initialization uses historical May ERA5 plus June–August SEAS5 data.
- A focused February ensemble-00 smoke test derived `tmax_mean` and `dry_days`
  successfully from configured SEAS5 hourly files.

Important limitation: the fixed settings workflow still requires a settings
module to copy the exported dictionaries and choose `VARIABLE_SELECTOR=False`.
Automatic settings-file generation and import are not implemented.

### Task description

Make the predictor selector’s result directly reusable in ordinary ERA5/SiB4
settings and SEAS5 forecast settings. The goal is a manual, copy/paste workflow:

1. Run predictor selection with all candidate meteorological and SiB4 features.
2. Read `predictor_selection.json` after selection completes.
3. Copy the exact selected feature definitions into a settings module.
4. Run the fixed feature set in a normal ERA5/SiB4 experiment.
5. Run the same fixed feature set with SEAS5 and matching forecast-driven SiB4
   inputs when the feature definitions and initialization plan are compatible.

The initial predictor-selection pool must continue to prepare all 17
hourly-derived ERA5 features so that no candidate is silently excluded because
of subset handling. The exact selected subset will only become known after
selection. It must therefore be possible to export all 17 definitions and to
configure only a selected subset in a follow-up fixed-model settings file.

### SEAS5 input investigation

A read-only inspection of the configured 2025 SEAS5 files confirmed that daily
forecast derivation is possible for all 17 existing daily ERA5 features.

Representative inspection findings:

- SEAS5 file layout: `{month:02d}/lt{lead}/det_EQM/`.
- February ensemble 00 file: `672` hourly steps, 28 days × 24 hours.
- March file: `744` hourly steps.
- April file: `720` hourly steps.
- May file: `744` hourly steps.
- June file: `720` hourly steps.
- July file: `744` hourly steps.
- August file: `744` hourly steps.
- February–August files use land-point dimension `nsib` with `latsib/lonsib`.
- Ensemble members 00 and 50 both contain the required variables in the June
  initialization lead-1 file.
- The representative files contain:
  - `tm`: 2 m temperature in K;
  - `sh`: specific humidity in kg/kg;
  - `ps`: surface pressure in mb;
  - `spdm`: 10 m wind speed in m/s;
  - `lspr_scaled` and `cupr_scaled`: precipitation in mm/s;
  - `day`, `hour`, `month`, `year`, and `doy`: calendar arrays.

These variables are sufficient to derive the complete daily ERA5 feature set:

- `tmax_mean` and `tmax_max`;
- temperature-threshold counts for 30°C, 35°C, and 40°C;
- JJA precipitation sum;
- dry days and maximum dry spell;
- hot-dry days;
- VPD mean, VPD maximum, and VPD threshold count;
- wind mean and wind maximum;
- antecedent 30-day precipitation sum;
- antecedent 30-day mean temperature;
- dry spell at the start of JJA.

The February initialization files have consistent hourly structure for leads
1–7. The June initialization files have consistent hourly structure for lead 1.
This confirms that daily-variable compatibility is a code-integration task,
not a missing-input-data task for the inspected setup.

### Required implementation todos

#### 1. Export copy-ready settings from selection

- Add copy-ready `ERA5_PREDICTORS` definitions to
  `predictor_selection.json`.
- Include copy-ready definitions for selected daily ERA5 features, including
  their feature name and JJA/antecedent settings.
- Add copy-ready `SIB4_PREDICTORS_BY_CLUSTER` definitions for selected
  SiB4 predictors.
- Include ordered selected feature names and selected hyperparameters for
  provenance.
- Preserve the existing output fields for path, candidate scores, coverage,
  fingerprint, parameters, and tuning result.
- Ensure candidate names and settings remain compatible with
  `Preprocessor.prepare_fields()` and `SeasonalForecaster` feature lookup.

#### 2. Preserve the all-17 selection behavior

- Keep `settings_selector.py` and other selection runs able to expose all 17
  hourly-derived ERA5 candidate names.
- Do not use the follow-up fixed-subset setting to remove candidates during
  the original selection stage.
- If a subset setting is added, distinguish it clearly from selection candidate
  preparation:
  - selection mode: prepare all 17 plus configured monthly ERA5 and SiB4
    candidates;
  - fixed-model mode: prepare and use only the copied selected subset.
- Do not change the existing 1% improvement rule, 0.9 correlation threshold,
  eight-predictor stage limits, training years, or common-complete-case policy.

#### 3. Support a configurable daily-feature subset

- Add an explicit uppercase setting that limits the prepared daily ERA5 feature
  subset, if needed for fixed settings files.
- Default behavior must remain all 17 features for existing selector runs.
- A follow-up settings file must be able to copy only selected daily names and
  avoid preparing unused daily variables.
- Invalid or unknown feature names must raise an explicit error.
- The setting snapshot and compatibility fingerprint should reflect whether the
  candidate pool or fixed subset is genuinely different.

#### 4. Add matching daily ERA5 feature derivation to SEAS5

- Extend `Seas5Reader` or an isolated forecast-daily component to open the
  same monthly SEAS5 ensemble files in hourly form.
- Convert 2 m temperature to the ERA5 historical unit convention.
- Derive dewpoint/VPD from `sh`, `ps`, and temperature using the same formula
  as historical ERA5 preprocessing.
- Derive JJA daily maximum temperature from hourly `tm`.
- Convert precipitation by adding large-scale and convective precipitation and
  applying the existing unit/factor convention. Verify `lspr_scaled` and
  `cupr_scaled` sampling and accumulation semantics against the historical
  ERA5 treatment.
- Resample hourly fields to daily fields before computing thresholds, dry
  spells, hot-dry days, antecedent sums, and start-of-JJA state.
- Align derived daily fields to the 0.5° burned-area grid.
- Aggregate forecast fields in exactly the same way as historical daily ERA5,
  including missing-value and incomplete-calendar behavior.

#### 5. Define antecedent-period sourcing

- Match the existing historical 30-day antecedent period in the 17 daily features.
- For February initialization, establish whether the antecedent period uses
  forecast February data, historical February data, or a split combination.
- For June initialization, establish whether the JJA dry-spell-at-start field
  uses forecast or historical May/June data and document that choice.
- Ensure SEAS5 and ERA5 feature definitions do not differ by hidden calendar or
  initialization assumptions.

#### 6. Extend the forecast predictor definitions

- Extend `SeasonalForecaster._predictor_specs()` to represent daily-derived
  feature names and their required base variables.
- Prevent daily features from being mistaken for monthly `ERA5_PREDICTORS`.
- Keep monthly ERA5, daily ERA5, and SiB4 predictor lookup distinct.
- Resolve whether a daily feature is fully forecast-driven or uses the approved
  historical pre-initialization/antecedent source.
- Retain explicit source, lead, initialization and member information in forecast
  consistency tables and plots.

#### 7. Remove or narrow the current SEAS5 block only after integration

- The current block rejects `VARIABLE_SELECTOR` together with
  `RUN_SEAS5_FORECAST` because matching daily forecast fields were absent.
- It may remain while selection is actually running.
- Once a fixed copied selected subset is used with `VARIABLE_SELECTOR=False`,
  ordinary ERA5 and SEAS5 runs must no longer infer the mode from the presence
  of a saved selection unless that file belongs to the same fixed experiment.
- If a saved selection is reused, compatibility must check its feature order,
  candidate pool, daily subset, hyperparameters and model before allowing a
  fixed or forecast run.

#### 8. Hyperparameter handoff

- Make `predictor_selection.json` include copy-ready hyperparameter parameters
  only for inspection/provenance initially.
- A fixed follow-up settings file should be able to use the selected parameters
  explicitly.
- Do not silently copy parameters into a run with a different feature set,
  feature order, training years or tuning configuration.
- Retain fresh tuning as an option if the user wants independently retuned
  parameters for the fixed selected set.

### Tests to add

- Verify `predictor_selection.json` contains copy-ready monthly, daily and SiB4
  setting dictionaries.
- Verify all 17 daily candidate names remain present during selector mode.
- Verify fixed mode with a single selected daily feature prepares only that
  feature and no unused candidate fields.
- Verify invalid daily feature names raise explicit errors.
- Test February and June SEAS5 representative files for ensemble 00 and 50.
- Test hourly-to-daily resampling and daily-calendar completeness.
- Test temperature thresholds, dry-spell length, precipitation units and VPD
  against historical ERA5 derivation for matching periods.
- Test antecedent precipitation and temperature for each initialization.
- Test missing SEAS5 files, incomplete days and missing required variables.
- Test feature lookup for selected monthly, daily and SiB4 predictors.
- Test the fixed selected feature set in ERA5 and SEAS5 modes.
- Confirm that selection activation plus SEAS5 is still rejected until the
  matching selected-predictor forecast workflow is complete.

### Scientific decisions requiring approval before implementation

- Whether the antecedent 30-day daily feature uses forecast-only data or a
  mixed historical/forecast period for each initialization.
- Whether precipitation should use `lspr_scaled + cupr_scaled`, unscaled fields,
  or the configured SEAS5 precipitation factor and variable mapping.
- Whether VPD and wind are derived hourly and resampled daily exactly as the
  historical hourly ERA5 implementation.
- Whether selected daily features may use observed/historical post-initialization
  values in an operational forecast, and whether source warnings are sufficient
  or that combination must be rejected.
- Whether the follow-up fixed model should reuse selected hyperparameters or
  rerun tuning for the selected feature set.

### Practical validation sequence

1. Implement copy-ready selection dictionaries and subset behavior while
   preserving all-17 selector mode.
2. Add and unit-test daily ERA5 derivation in isolation.
3. Add matching daily SEAS5 derivation for ensemble 00 and run February/June
   smoke tests.
4. Add fixed selected monthly/daily/SiB4 ERA5 settings support.
5. Add fixed selected-predictor SEAS5 support and source-plan checks.
6. Run focused tests and existing tests before any full real-data pipeline run.
7. Do not run a full forecast ensemble or expensive hyperparameter search until
   the source, unit, missingness and initialization policies are confirmed.
