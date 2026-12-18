"""Training-only forward selection with a separate search for every feature set."""
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd


def _json_default(value):
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(f"Cannot serialize {type(value).__name__}.")


class PredictorSelector:
    def __init__(self, settings, experiment, trainer):
        self.s = settings
        self.exp = experiment
        self.trainer = trainer
        self.result_path = Path(experiment.path("predictor_selection.json"))
        self.running_path = Path(experiment.path("predictor_selection_running.json"))
        if trainer.metric != "annual_rmse":
            raise ValueError("Predictor selection requires TUNING_METRIC='annual_rmse'.")

    def load(self, candidates):
        if not self.result_path.exists():
            if self.running_path.exists():
                raise RuntimeError(
                    "Predictor selection was interrupted. Inspect its outputs and use a "
                    "new experiment name to restart."
                )
            return None
        with self.result_path.open() as f:
            result = json.load(f)
        if result["fingerprint"] != self.exp.fingerprint:
            raise ValueError("Saved predictor selection has incompatible experiment settings.")
        if result["candidates"] != candidates:
            raise ValueError("Saved predictor selection has a different candidate pool or order.")
        features = result["features"]
        if not features or len(set(features)) != len(features) or not set(features) <= set(candidates):
            raise ValueError("Saved predictor selection has invalid features.")
        if result["best_result"]["tuning_metric"] != "annual_rmse":
            raise ValueError("Saved predictor selection does not use annual RMSE.")
        return result

    def select(self, df_train, meteo, sib4):
        candidates = meteo + sib4
        if not meteo or len(set(candidates)) != len(candidates):
            raise ValueError("Predictor selection needs a nonempty, unique meteorology pool.")
        if set(df_train["year"]) != set(self.s.TRAIN_YEARS):
            raise ValueError("Selection training table does not contain exactly TRAIN_YEARS.")
        if self.result_path.exists() or self.running_path.exists():
            raise RuntimeError("Selection outputs already exist; use a new experiment to restart.")

        with self.running_path.open("x") as f:
            json.dump({"fingerprint": self.exp.fingerprint}, f)

        chosen = []
        current = None
        best_result = None
        path, attempted = [], []
        for stage, pool, limit in (
            ("meteorology", meteo, self.s.SELECTOR_MAX_METEO),
            ("SiB4", sib4, self.s.SELECTOR_MAX_SIB),
        ):
            for step in range(1, limit + 1):
                if current == 0:
                    break
                scored = []
                for candidate in pool:
                    if candidate in chosen:
                        continue
                    feature_set = chosen + [candidate]
                    candidate_frame = self._complete_cases(df_train, feature_set)
                    if candidate_frame.empty:
                        attempted.append({
                            "stage": stage, "step": step, "candidate": candidate,
                            "status": "no_complete_cases",
                        })
                        continue
                    duplicate = self._duplicate(candidate_frame, candidate, chosen)
                    if duplicate is not None:
                        attempted.append({
                            "stage": stage, "step": step, "candidate": candidate,
                            "status": "correlated", "duplicate_of": duplicate,
                        })
                        continue
                    result = self.trainer.tune(candidate_frame, feature_set, save=False)
                    score = float(result["best_selection_score"])
                    if not np.isfinite(score) or score < 0:
                        raise ValueError(f"Invalid annual RMSE for {candidate}: {score}")
                    coverage_rows, coverage_by_year = self._coverage(candidate_frame, feature_set)
                    attempted.append({
                        "stage": stage, "step": step, "candidate": candidate,
                        "status": "scored", "validation_rmse": score,
                        "common_complete_rows": coverage_rows,
                        "common_complete_by_year": json.dumps(coverage_by_year, sort_keys=True),
                        "params": json.dumps(result["params"], default=_json_default, sort_keys=True),
                    })
                    scored.append((score, candidate, result))
                if not scored:
                    break
                score, candidate, result = min(scored, key=lambda item: item[0])
                relative_gain = None if current is None else (current - score) / current
                if current is not None and score > current * (1 - self.s.SELECTOR_MIN_IMPROVEMENT):
                    break
                chosen.append(candidate)
                current, best_result = score, result
                path.append({
                    "stage": stage, "step": step, "added": candidate,
                    "validation_rmse": score, "relative_improvement": relative_gain,
                })

        if not chosen or best_result is None:
            raise ValueError("Predictor selection did not choose a meteorological predictor.")
        pd.DataFrame(path).to_csv(self.exp.path("selection_path.csv"), index=False)
        pd.DataFrame(attempted).to_csv(self.exp.path("selection_all_candidates.csv"), index=False)

        daily_names = set()
        if hasattr(self.s, "DAILY_ERA5_SETTINGS"):
            from exec.preprocessing.daily_era5_predictors import feature_names
            daily_names = set(feature_names(self.s.DAILY_ERA5_SETTINGS))

        era5_predictors = {
            name: dict(spec)
            for name, spec in getattr(self.s, "ERA5_PREDICTORS", {}).items()
            if name in chosen
        }
        daily_features = [name for name in chosen if name in daily_names]
        sib4_predictors = {}
        if getattr(self.s, "USE_SIB4", False):
            sib_specs = getattr(self.s, "SIB4_PREDICTORS_BY_CLUSTER", {}).get(
                self.s.CLUSTER_TO_MODEL, {}
            )
            sib4_predictors = {
                name: dict(spec)
                for name, spec in sib_specs.items()
                if name in chosen
            }

        result = {
            "fingerprint": self.exp.fingerprint,
            "candidates": candidates,
            "features": chosen,
            "best_result": best_result,
            "ERA5_PREDICTORS": era5_predictors,
            "DAILY_ERA5_FEATURES": daily_features,
            "DAILY_ERA5_SETTINGS": dict(
                getattr(self.s, "DAILY_ERA5_SETTINGS", {})
            ),
            "SIB4_PREDICTORS_BY_CLUSTER": (
                {str(self.s.CLUSTER_TO_MODEL): sib4_predictors}
                if sib4_predictors else {}
            ),
            "BEST_PARAMETERS": dict(best_result["params"]),
        }
        tmp = self.result_path.with_suffix(".tmp")
        with tmp.open("w") as f:
            json.dump(result, f, indent=2, default=_json_default)
        os.replace(tmp, self.result_path)
        self.running_path.unlink()
        return result

    def _duplicate(self, frame, candidate, chosen):
        for feature in chosen:
            left = frame[candidate].to_numpy(dtype=float)
            right = frame[feature].to_numpy(dtype=float)
            if np.std(left) == 0 or np.std(right) == 0:
                continue
            correlation = float(np.corrcoef(left, right)[0, 1])
            if abs(correlation) > self.s.SELECTOR_DUP_R:
                return feature
        return None

    def _complete_cases(self, frame, features):
        """Return rows complete for the burned-area target and current feature set."""
        columns = ["burned_area"] + list(dict.fromkeys(features))
        missing = [column for column in columns if column not in frame]
        if missing:
            raise ValueError(f"Candidate comparison is missing columns: {missing}")
        frame = frame.replace([np.inf, -np.inf], np.nan)
        return frame.dropna(subset=columns).copy()

    def _coverage(self, frame, features):
        complete = self._complete_cases(frame, features)
        by_year = {
            int(year): int(part.shape[0])
            for year, part in complete.groupby("year")
        }
        return complete.shape[0], by_year
