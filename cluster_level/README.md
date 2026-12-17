# Cluster-total experiment

This standalone experiment reads the completed `era5_baseline_forward/cluster_0`
pixel tables without modifying them or the original pipeline. It sums observed
burned area and takes an unweighted spatial mean of each predictor for each
year. It stops if the years, cluster, valid pixels or target observations do
not match. The existing pixel tables already exclude rows with missing values;
this experiment cannot recover missing pixels from the raw data.

The source experiment's saved settings supply the predictor list, the 40
candidate search space, the random seed and the forward-validation years. The
candidate count and source and output locations are in `settings.json`. For
each candidate, one annual cluster-total model is fitted per forward fold and
ranked using pooled annual R2. The selected parameters are fitted on
2001–2019 for training and held-out 2020–2024 comparisons, then refitted on
2001–2024 for the 2025 prediction. Predictions are clipped to zero, as in the
pixel pipeline.

Run from the project root in the usual Python environment:

```bash
python cluster_level/run.py
```

Or submit the included job from the project root:

```bash
sbatch cluster_level/submit
```

Outputs are written under `cluster_level/results/`: annual aggregated data,
forward-fold predictions of the winner, all candidate scores, annual
predictions from both models, period metrics, trained models, a comparison
figure and provenance including input hashes. To prevent accidental overwrites,
the program stops if the output folder already exists. Change the output
location in `settings.json` to run a separate experiment.

The training curves are in-sample; the test period is held out from fitting and
tuning, but its results have already been inspected for the pixel model.
Forward scores select the winner on those same years and are not an independent
estimate of its performance. 2025 is a single target-year evaluation, so annual
R2 is not defined for it. Cluster-level predictions cannot be interpreted as
pixel forecasts. Both approaches use the original same-season JJA predictors,
and therefore this is a reconstruction rather than a pre-season forecast.
The comparison figure's overall R2 combines training, test and target years,
including the final-refit 2025 predictions; it is not an independent skill
estimate and differs from the original pipeline's overall R2, which uses the
training-period pixel model for 2025.
