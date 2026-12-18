"""XGBoost hyperparameter search on annual totals and final model training."""
import json
import os
from math import ceil, floor, prod
from numbers import Integral, Real

import numpy as np
import pandas as pd
from sklearn.metrics import r2_score
from sklearn.model_selection import ParameterSampler
from xgboost import XGBRegressor


def refined_distributions(distributions, best_results):
    """Build discrete neighborhoods of the best parameter combinations."""
    integer_params = {"n_estimators", "max_depth"}
    positive_params = {"n_estimators", "max_depth", "learning_rate",
                       "subsample", "colsample_bytree"}
    nonnegative_params = {"min_child_weight", "gamma", "reg_alpha", "reg_lambda"}
    bounded_params = {"learning_rate", "subsample", "colsample_bytree"}
    supported = integer_params | positive_params | nonnegative_params
    unknown = set(distributions) - supported
    if unknown:
        raise ValueError(f"Staged tuning does not support parameters: {sorted(unknown)}")

    refined = {}
    for name, values in distributions.items():
        if not values or any(not isinstance(value, Real) for value in values):
            raise ValueError(f"Staged tuning requires non-empty numeric values for {name}.")
        grid = sorted(set(values))
        if name in integer_params and any(not isinstance(value, Integral) for value in grid):
            raise ValueError(f"Staged tuning requires integer values for {name}.")
        selected = set()

        def add(value):
            if name in integer_params:
                options = (floor(value), ceil(value))
            else:
                options = (float(f"{value:.12g}"),)
            for option in options:
                if name in positive_params and option <= 0:
                    continue
                if name in nonnegative_params and option < 0:
                    continue
                if name in bounded_params and option > 1:
                    continue
                selected.add(option)

        for result in best_results:
            value = result["params"][name]
            index = grid.index(value)
            add(value)
            neighbors = []
            if index:
                neighbors.append(grid[index - 1])
            elif len(grid) > 1:
                neighbors.append(value - (grid[1] - value))
            if index + 1 < len(grid):
                neighbors.append(grid[index + 1])
            elif len(grid) > 1:
                neighbors.append(value + (value - grid[-2]))
            for neighbor in neighbors:
                add(neighbor)
                add((value + neighbor) / 2)

        if not selected:
            raise ValueError(f"No valid refined values for {name}.")
        refined[name] = sorted(selected)
    return refined


def sample_rows_by_year(frame, max_rows, seed):
    """Subsample to at most max_rows, with an equal quota of rows per year."""
    if len(frame) <= max_rows:
        return frame

    years = np.sort(frame["year"].unique())
    quota = max(1, max_rows // len(years))
    parts = []

    for year in years:
        part = frame[frame["year"] == year]
        n = min(len(part), quota)
        parts.append(part.sample(n=n, random_state=seed))

    sampled = pd.concat(parts, ignore_index=True)
    if len(sampled) > max_rows:
        sampled = sampled.sample(n=max_rows, random_state=seed)
    return sampled


class ModelTrainer:
    """
    Tunes and trains the XGBoost model. Results are stored in the experiment
    folder and reused on the next run unless OVERWRITE_MODEL = True:
        xgboost_hyperparameter_search.csv, best_xgboost_parameters.csv,
        best_params.json, xgb_model.json
    """

    def __init__(self, settings, experiment):
        self.s = settings
        self.exp = experiment
        # getattr keeps settings files that predate these options working.
        self.scheme = getattr(settings, "TUNING_SCHEME", "original")
        self.metric = getattr(settings, "TUNING_METRIC", "annual_r2")
        self.search_method = getattr(settings, "SEARCH_METHOD", "random")
        self.n_optimizations = getattr(settings, "N_OPTIMIZATIONS", 1)
        if self.scheme not in ("original", "pooled", "yearly_forward", "leave_one_year_out"):
            raise ValueError(f"Unknown TUNING_SCHEME: {self.scheme}")
        if self.metric not in ("annual_r2", "annual_rmse"):
            raise ValueError(f"Unknown TUNING_METRIC: {self.metric}")
        if self.search_method not in ("random", "hyperopt"):
            raise ValueError(f"Unknown SEARCH_METHOD: {self.search_method}")
        if (isinstance(self.n_optimizations, bool)
                or not isinstance(self.n_optimizations, Integral)
                or self.n_optimizations < 1):
            raise ValueError("N_OPTIMIZATIONS must be a positive integer.")
        if self.search_method == "hyperopt" and self.n_optimizations != 1:
            raise ValueError("Hyperopt does not support N_OPTIMIZATIONS > 1.")

    def make_xgb(self, params):
        return XGBRegressor(
            objective="reg:squarederror",
            eval_metric="rmse",
            tree_method="hist",
            random_state=self.s.RANDOM_STATE,
            n_jobs=1,
            verbosity=0,
            **params,
        )

    # ------------------------------------------------------------
    # hyperparameter search
    # ------------------------------------------------------------
    def _validation_folds(self, df_train):
        """
        (fit years, validation years) pairs for the chosen TUNING_SCHEME:
          original, pooled : VALIDATION_FOLDS from settings.py
          yearly_forward   : train on all years before Y, validate on Y, for
                             every Y from TUNING_FIRST_VALIDATION_YEAR onwards
          leave_one_year_out : validate on each training year Y, fit on all other
                             years except the TUNING_BUFFER_YEARS neighbours on
                             either side of Y (limits leakage via year-to-year memory)
        """
        s = self.s
        if self.scheme in ("original", "pooled"):
            return [(list(f), list(v)) for f, v in s.VALIDATION_FOLDS]

        years = sorted(df_train["year"].unique())
        if self.scheme == "leave_one_year_out":
            buf = s.TUNING_BUFFER_YEARS
            return [
                ([y for y in years if abs(y - year) > buf], [year])
                for year in years
            ]

        return [
            ([y for y in years if y < year], [year])
            for year in years
            if year >= s.TUNING_FIRST_VALIDATION_YEAR
        ]

    def tune(self, df_train, feature_cols, save=True):
        """
        Search PARAM_DISTRIBUTIONS, ranking candidates by the configured
        annual regional validation score.
        """
        folds = self._validation_folds(df_train)
        print(
            f"Search method: {self.search_method}, tuning scheme: {self.scheme}, "
            f"metric: {self.metric}, {len(folds)} folds"
        )

        distribution_history = []
        if self.search_method == "hyperopt":
            search_results, best_result = self._hyperopt_search(df_train, feature_cols, folds)
        else:
            search_results, distribution_history = self._random_search(
                df_train, feature_cols, folds
            )
            best_result = search_results[0]

        print("\n============================================")
        print(f"BEST XGBOOST HYPERPARAMETERS (BY {self.metric.upper()}, {self.scheme})")
        print("============================================")
        print(best_result["params"])
        print("Selection score:", best_result["selection_score"])
        print("Mean validation annual R2:", best_result["mean_validation_annual_r2"])
        print("Validation fold standard deviation:", best_result["std_validation_annual_r2"])

        best = {
            "params": best_result["params"],
            "best_mean_validation_annual_r2": best_result["mean_validation_annual_r2"],
            "validation_annual_r2_std": best_result["std_validation_annual_r2"],
            "tuning_scheme": self.scheme,
            "tuning_metric": self.metric,
            "search_method": self.search_method,
            "best_selection_score": best_result["selection_score"],
            "best_validation_annual_rmse": best_result["validation_annual_rmse"],
            "best_pooled_validation_skill_vs_mean": best_result["pooled_validation_skill_vs_mean"],
        }
        if save:
            self._save_search(search_results, best)
        if save and self.n_optimizations > 1:
            with open(self.exp.path("tuning_distributions.json"), "w") as f:
                json.dump(distribution_history, f, indent=2)
        return best

    def _random_search(self, df_train, feature_cols, folds):
        s = self.s
        search_results = []
        distributions = s.PARAM_DISTRIBUTIONS
        if any(isinstance(values, dict) for values in distributions.values()):
            raise ValueError("Continuous parameter distributions require SEARCH_METHOD='hyperopt'.")
        distribution_history = []
        seen = set()
        for iteration in range(1, self.n_optimizations + 1):
            distribution_history.append({"iteration": iteration, "distributions": distributions})
            if iteration == 1:
                candidates = list(ParameterSampler(
                    distributions, n_iter=s.N_PARAMETER_CANDIDATES,
                    random_state=s.RANDOM_STATE,
                ))
                if self.n_optimizations > 1 and len(candidates) != s.N_PARAMETER_CANDIDATES:
                    raise ValueError("Initial distribution has too few parameter combinations.")
            else:
                total = prod(len(values) for values in distributions.values())
                seen_in_grid = sum(
                    all(value in distributions[name] for name, value in params)
                    for params in seen
                )
                if total - seen_in_grid < s.N_PARAMETER_CANDIDATES:
                    raise ValueError(
                        f"Iteration {iteration} has fewer than {s.N_PARAMETER_CANDIDATES} "
                        "unevaluated parameter combinations."
                    )
                sampled = ParameterSampler(
                    distributions,
                    n_iter=min(total, s.N_PARAMETER_CANDIDATES + seen_in_grid),
                    random_state=s.RANDOM_STATE + iteration - 1,
                )
                candidates = [
                    params for params in sampled
                    if tuple(sorted(params.items())) not in seen
                ][:s.N_PARAMETER_CANDIDATES]
            print(f"\nOptimization iteration {iteration}/{self.n_optimizations}")
            for params in candidates:
                candidate_idx = len(search_results) + 1
                result = self._evaluate_candidate(
                    df_train, feature_cols, folds, params, candidate_idx,
                    self.n_optimizations * s.N_PARAMETER_CANDIDATES,
                )
                if self.n_optimizations > 1:
                    result["iteration"] = iteration
                search_results.append(result)
                seen.add(tuple(sorted(params.items())))
            search_results.sort(
                key=lambda x: x["selection_score"], reverse=(self.metric == "annual_r2")
            )
            if iteration < self.n_optimizations:
                distributions = refined_distributions(distributions, search_results[:5])

        return search_results, distribution_history

    def _hyperopt_search(self, df_train, feature_cols, folds):
        try:
            from hyperopt import STATUS_OK, fmin, hp, space_eval, tpe
            from hyperopt.pyll import scope
        except ModuleNotFoundError as exc:
            if exc.name != "hyperopt":
                raise
            raise ModuleNotFoundError(
                "SEARCH_METHOD='hyperopt' requires the hyperopt package."
            ) from exc

        s = self.s
        if (isinstance(s.N_PARAMETER_CANDIDATES, bool)
                or not isinstance(s.N_PARAMETER_CANDIDATES, Integral)
                or s.N_PARAMETER_CANDIDATES < 1):
            raise ValueError("N_PARAMETER_CANDIDATES must be a positive integer for Hyperopt.")
        space = {}
        for name, values in s.PARAM_DISTRIBUTIONS.items():
            if not isinstance(values, dict):
                space[name] = hp.choice(name, values)
                continue
            if set(values) != {"type", "low", "high"}:
                raise ValueError(f"Invalid Hyperopt distribution for {name}: {values}")
            kind, low, high = values["type"], values["low"], values["high"]
            if (kind not in ("uniform", "integer")
                    or isinstance(low, bool) or isinstance(high, bool)
                    or not isinstance(low, Real) or not isinstance(high, Real)
                    or not np.isfinite(low) or not np.isfinite(high) or low >= high):
                raise ValueError(f"Invalid Hyperopt distribution for {name}: {values}")
            if kind == "integer":
                if not isinstance(low, Integral) or not isinstance(high, Integral):
                    raise ValueError(f"Integer bounds required for {name}: {values}")
                space[name] = scope.int(hp.quniform(name, low, high, 1))
            else:
                space[name] = hp.uniform(name, low, high)
        results = []

        def objective(params):
            result = self._evaluate_candidate(
                df_train, feature_cols, folds, params, len(results) + 1,
                s.N_PARAMETER_CANDIDATES,
            )
            score = result["selection_score"]
            if not np.isfinite(score):
                raise ValueError(f"Non-finite Hyperopt selection score for parameters {params}.")
            results.append(result)
            loss = -score if self.metric == "annual_r2" else score
            return {"loss": loss, "status": STATUS_OK}

        choices = fmin(
            fn=objective, space=space, algo=tpe.suggest, max_evals=s.N_PARAMETER_CANDIDATES,
            rstate=np.random.default_rng(s.RANDOM_STATE), show_progressbar=False,
        )
        selected_params = space_eval(space, choices)
        results.sort(key=lambda result: result["selection_score"],
                     reverse=(self.metric == "annual_r2"))
        best_result = next(result for result in results if result["params"] == selected_params)
        return results, best_result

    def _evaluate_candidate(self, df_train, feature_cols, folds, params, candidate_idx, total):
        s = self.s
        fold_r2, fold_rmse = [], []
        all_obs, all_pred, all_base = [], [], []
        print(f"\nCandidate {candidate_idx}/{total}: {params}")

        for fold_idx, (fit_years, valid_years) in enumerate(folds, start=1):
            fit_df = df_train[df_train["year"].isin(fit_years)]
            valid_df = df_train[df_train["year"].isin(valid_years)].copy()

            if fit_df.empty or valid_df.empty:
                raise ValueError(f"Empty data in validation fold {fold_idx}.")

            fit_sample = sample_rows_by_year(
                fit_df, s.MAX_ROWS_PER_FOLD, s.RANDOM_STATE + fold_idx
            )

            model = self.make_xgb(params)
            model.fit(fit_sample[feature_cols], fit_sample["burned_area"], verbose=False)

            valid_df["pred"] = np.clip(model.predict(valid_df[feature_cols]), 0, None)
            annual_obs = valid_df.groupby("year")["burned_area"].sum()
            annual_pred = valid_df.groupby("year")["pred"].sum()

            # Single-year folds contribute to pooled scores, not fold R2.
            r2 = r2_score(annual_obs, annual_pred) if len(annual_obs) > 1 else np.nan
            fold_r2.append(r2)
            fold_rmse.append(float(np.sqrt(np.mean((annual_obs - annual_pred) ** 2))))
            all_obs.append(annual_obs.values)
            all_pred.append(annual_pred.values)
            base = fit_df.groupby("year")["burned_area"].sum().mean()
            all_base.append(np.full(len(annual_obs), base))

            print(
                f"   Fold {fold_idx}: fit {fit_years[0]}-{fit_years[-1]}, validation years "
                f"{valid_years[0]}-{valid_years[-1]}, Annual R2={r2:.5f}"
            )

        obs, pred, base = map(np.concatenate, (all_obs, all_pred, all_base))
        pooled_r2 = float(r2_score(obs, pred))
        pooled_rmse = float(np.sqrt(np.mean((obs - pred) ** 2)))
        pooled_skill = float(1 - np.sum((obs - pred) ** 2) / np.sum((obs - base) ** 2))

        if self.scheme == "original":
            mean_r2 = float(np.mean(fold_r2))
            std_r2 = float(np.std(fold_r2))
            mean_rmse = float(np.mean(fold_rmse))
            selection_score = mean_r2 if self.metric == "annual_r2" else mean_rmse
        else:
            mean_r2 = pooled_r2
            std_r2 = float(np.nanstd(fold_r2)) if not np.all(np.isnan(fold_r2)) else np.nan
            selection_score = pooled_r2 if self.metric == "annual_r2" else pooled_rmse

        print(
            f"   {self.metric} (selection) = {selection_score:.5f} | "
            f"annual R2 = {mean_r2:.5f}, pooled skill vs mean = {pooled_skill:.5f}"
        )
        return {
            "candidate": candidate_idx,
            "mean_validation_annual_r2": mean_r2,
            "std_validation_annual_r2": std_r2,
            "validation_annual_rmse": mean_rmse if self.scheme == "original" else pooled_rmse,
            "pooled_validation_annual_r2": pooled_r2,
            "pooled_validation_skill_vs_mean": pooled_skill,
            "selection_score": float(selection_score),
            "fold_annual_r2": fold_r2,
            "params": params,
        }

    def _save_search(self, search_results, best):
        pd.DataFrame([
            {
                "candidate": r["candidate"],
                "search_method": self.search_method,
                **({"iteration": r["iteration"]} if "iteration" in r else {}),
                "mean_validation_annual_r2": r["mean_validation_annual_r2"],
                "std_validation_annual_r2": r["std_validation_annual_r2"],
                "validation_annual_rmse": r["validation_annual_rmse"],
                "pooled_validation_annual_r2": r["pooled_validation_annual_r2"],
                "pooled_validation_skill_vs_mean": r["pooled_validation_skill_vs_mean"],
                "selection_score": r["selection_score"],
                **r["params"],
            }
            for r in search_results
        ]).to_csv(self.exp.path("xgboost_hyperparameter_search.csv"), index=False)

        pd.DataFrame([{
            **best["params"],
            **{k: v for k, v in best.items() if k != "params"},
        }]).to_csv(self.exp.path("best_xgboost_parameters.csv"), index=False)

        with open(self.exp.path("best_params.json"), "w") as f:
            json.dump(
                best, f, indent=2,
                default=lambda o: o.item() if hasattr(o, "item") else str(o),
            )

    def _load_best(self):
        with open(self.exp.path("best_params.json")) as f:
            return json.load(f)

    # ------------------------------------------------------------
    # final model
    # ------------------------------------------------------------
    def train(self, df_train, feature_cols, selected_result=None):
        """
        Returns (model, best_result). Loads the stored model when present
        (and OVERWRITE_MODEL is False), otherwise tunes and fits on all
        training years and stores it.
        """
        model_path = self.exp.path("xgb_model.json")
        params_path = self.exp.path("best_params.json")

        if os.path.exists(model_path) and os.path.exists(params_path) and not self.s.OVERWRITE_MODEL:
            print(f"[model] loading stored model {model_path}")
            model = XGBRegressor()
            model.load_model(model_path)
            if selected_result is not None:
                if model.get_booster().feature_names != list(feature_cols):
                    raise ValueError("Stored model feature order does not match predictor selection.")
                if self._load_best()["params"] != selected_result["params"]:
                    raise ValueError("Stored model parameters do not match predictor selection.")
            return model, self._load_best()

        if selected_result is not None:
            best_result = selected_result
            with open(params_path, "w") as f:
                json.dump(best_result, f, indent=2)
        elif os.path.exists(params_path) and not self.s.OVERWRITE_MODEL:
            print("[model] reusing stored hyperparameters")
            best_result = self._load_best()
        else:
            best_result = self.tune(df_train, feature_cols)

        # Fit the model used for the independent test period.
        model = self.make_xgb(best_result["params"])
        model.fit(df_train[feature_cols], df_train["burned_area"], verbose=False)
        model.save_model(model_path)
        return model, best_result

    def final_refit(self, df_train, df_test, feature_cols, best_result):
        """Fit selected parameters on the training and test years for evaluation."""
        train_years, test_years = set(self.s.TRAIN_YEARS), set(self.s.TEST_YEARS)
        if train_years & test_years:
            raise ValueError("Training and test years must not overlap for the final refit.")
        if any(year >= self.s.EVALUATION_YEAR for year in train_years | test_years):
            raise ValueError("Final refit years must precede the evaluation year.")
        for label, frame, expected in (
            ("training", df_train, train_years),
            ("test", df_test, test_years),
        ):
            actual = set(frame["year"].tolist())
            if actual != expected:
                raise ValueError(
                    f"Final refit {label} years do not match settings: "
                    f"missing {sorted(expected - actual)}, unexpected {sorted(actual - expected)}."
                )

        refit_data = pd.concat([df_train, df_test], ignore_index=True)
        model = self.make_xgb(best_result["params"])
        model.fit(refit_data[feature_cols], refit_data["burned_area"], verbose=False)
        model.save_model(self.exp.path("final_refit_model.json"))
        return model
