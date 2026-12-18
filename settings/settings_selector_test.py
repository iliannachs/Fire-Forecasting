"""Forward-selection experiment based on the SEAS5 test configuration.

Run: python exec/run_pipeline.py settings_selector
"""
from settings_seas_test import *  # noqa: F403

VARIABLE_SELECTOR = True
# Daily-derived forecast inputs and matching common-case masks are not yet supported.
RUN_SEAS5_FORECAST = False
SELECTOR_MIN_IMPROVEMENT = 0.01
SELECTOR_DUP_R = 0.9
SELECTOR_MAX_METEO = 8
SELECTOR_MAX_SIB = 8
SELECTOR_COMMON_CASES = True

HOURLY_ERA5_DIR = Path("/projects/0/ctdas/NRT/data/ERA")  # noqa: F405
HOURLY_ERA5_PATTERN = "era5_0.5deg_{year}{month:02d}.nc"
DAILY_ERA5_SETTINGS = {
    "tmax_thresholds_c": [30, 35, 40],
    "dry_day_mm": 1.0,
    "hot_day_c": 30,
    "vpd_high_kpa": 3.0,
    "antecedent_days": 30,
}

ERA5_PREDICTORS = {
    name: {"months": JJA, "agg": "sum" if name == "tp" else "mean"}  # noqa: F405
    for name in ("t2m", "d2m", "tmax", "tp", "windspeed", "vpd")
}
_SIB_CANDIDATES = {
    "vegetation": [
        "cwt_stem_enf", "capacc_liq_dbf", "cwt_stem_shb", "capacc_liq_c3c",
        "cwt_brwn_enf", "wetfracc_dbf", "capacc_liq_c3g", "wetfracc_enf",
        "capacc_liq_shb", "lai_dbf",
    ],
    "soil dryness": [
        "rhsoil_dbg", "rsoil_dbg", "rhsoil_shb", "rsoil_shb", "rhsoil_enf",
        "rsoil_enf", "www_liq_l01_shb", "www_liq_l02_dbg", "rsoil_dbf",
        "www_liq_l02_shb",
    ],
    "plant water": [
        "vol_liq_l01_dbg", "vol_liq_l01_shb", "vol_liq_l02_dbg", "vol_liq_l02_shb",
        "pawfrw_dbg", "vol_liq_l06_enf", "vol_liq_l01_c3c", "pawftop_enf",
        "vol_liq_l01_dbf", "vol_liq_l02_c3g",
    ],
    "fluxes": [
        "ecmass_dbg", "egsmax_dbg", "egsmax_shb", "egs_shb", "egs_dbg",
        "egs_c3g", "egsmax_c3c", "egsmax_dbf", "egs_enf", "egsmax_wwt",
    ],
}
SIB4_PREDICTORS_BY_CLUSTER = {
    0: {
        name: {"months": [4, 5] if category == "vegetation" else JJA, "agg": "mean"}  # noqa: F405
        for category, names in _SIB_CANDIDATES.items() for name in names
    }
}

# Keep the experiment name unchanged when VARIABLE_SELECTOR is toggled.
EXPERIMENT_NAME = build_experiment_name(globals()) + "_selector"  # noqa: F405
