"""Helpers for deriving experiment names from model settings."""
from numbers import Integral
from typing import Mapping


def _positive_int(name: str, value: object) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral) or value < 1:
        raise ValueError(f"{name} must be a positive integer.")
    return int(value)


def build_experiment_name(settings: Mapping[str, object]) -> str:
    """Build a reproducible name, unless a manual name was supplied."""
    manual_name = settings.get("MANUAL_EXPERIMENT_NAME")
    if manual_name is not None:
        if not isinstance(manual_name, str) or not manual_name.strip():
            raise ValueError("MANUAL_EXPERIMENT_NAME must be a non-empty string or None.")
        return manual_name

    run_seas5 = settings.get("RUN_SEAS5_FORECAST", False)
    if not isinstance(run_seas5, bool):
        raise ValueError("RUN_SEAS5_FORECAST must be a boolean.")
    driver = "seas5" if run_seas5 else "era5"

    use_sib4 = settings.get("USE_SIB4", False)
    if not isinstance(use_sib4, bool):
        raise ValueError("USE_SIB4 must be a boolean.")

    search_method = settings.get("SEARCH_METHOD", "random")
    if not isinstance(search_method, str) or search_method not in (
        "random", "hyperopt"
    ):
        raise ValueError(f"Unknown SEARCH_METHOD: {search_method}")

    tuning_scheme = settings.get("TUNING_SCHEME", "original")
    if not isinstance(tuning_scheme, str):
        raise ValueError("TUNING_SCHEME must be a string.")
    fold = {"yearly_forward": "forward"}.get(tuning_scheme, tuning_scheme)

    metric_labels = {"annual_r2": "r2", "annual_rmse": "rmse"}
    tuning_metric = settings.get("TUNING_METRIC", "annual_r2")
    if not isinstance(tuning_metric, str) or tuning_metric not in metric_labels:
        raise ValueError(f"Unknown TUNING_METRIC: {tuning_metric}")

    candidates = _positive_int(
        "N_PARAMETER_CANDIDATES", settings.get("N_PARAMETER_CANDIDATES")
    )
    optimizations = _positive_int("N_OPTIMIZATIONS", settings.get("N_OPTIMIZATIONS", 1))

    parts = [driver]
    if use_sib4:
        parts.append("sib4")
    parts.extend((
        str(search_method),
        fold,
        metric_labels[tuning_metric],
        str(candidates * optimizations),
    ))
    return "_".join(parts)
