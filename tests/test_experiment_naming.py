from exec.naming import build_experiment_name


def base_settings(**overrides):
    settings = {
        "MANUAL_EXPERIMENT_NAME": None,
        "RUN_SEAS5_FORECAST": False,
        "USE_SIB4": False,
        "SEARCH_METHOD": "random",
        "TUNING_SCHEME": "yearly_forward",
        "TUNING_METRIC": "annual_r2",
        "N_PARAMETER_CANDIDATES": 40,
        "N_OPTIMIZATIONS": 1,
    }
    settings.update(overrides)
    return settings


def test_generates_name_from_model_settings():
    settings = base_settings(
        USE_SIB4=True,
        SEARCH_METHOD="hyperopt",
        TUNING_METRIC="annual_rmse",
        N_PARAMETER_CANDIDATES=10,
    )

    assert build_experiment_name(settings) == "era5_sib4_hyperopt_forward_rmse_10"


def test_omits_sib4_from_era5_name_when_disabled():
    assert build_experiment_name(base_settings()) == "era5_random_forward_r2_40"


def test_omits_sib4_and_uses_seas5_when_forecast_is_enabled():
    settings = base_settings(RUN_SEAS5_FORECAST=True, N_OPTIMIZATIONS=2)

    assert build_experiment_name(settings) == "seas5_random_forward_r2_80"


def test_manual_name_overrides_generated_name():
    settings = base_settings(
        MANUAL_EXPERIMENT_NAME="my_custom_run",
        RUN_SEAS5_FORECAST=True,
    )

    assert build_experiment_name(settings) == "my_custom_run"
