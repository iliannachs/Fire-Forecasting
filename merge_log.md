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
- `OVERWRITE_MODEL = True` retrains and can overwrite an existing experiment.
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
