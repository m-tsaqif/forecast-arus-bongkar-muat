"""Project configuration, paths, and target-exogenous mappings."""

from pathlib import Path

# Base directories
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "datasets" / "dataset.csv"
MODELS_DIR = BASE_DIR / "models"
OUTPUT_DIR = BASE_DIR / "output"

# Subdirectories for outputs
EDA_DIR = OUTPUT_DIR / "eda"
STATIONARITY_DIR = OUTPUT_DIR / "stationarity"
SEASONALITY_DIR = OUTPUT_DIR / "seasonality"
ACF_PACF_DIR = OUTPUT_DIR / "acf_pacf"
EXOG_OUT_DIR = OUTPUT_DIR / "exogenous"
DIAGNOSTICS_DIR = OUTPUT_DIR / "diagnostics"
FORECASTS_OUT_DIR = OUTPUT_DIR / "forecasts"
SUMMARY_DIR = OUTPUT_DIR / "summary"

# Subdirectories for saved models
EXOG_MODELS_DIR = MODELS_DIR / "exogenous"
AUTO_ARIMAX_MODELS_DIR = MODELS_DIR / "auto_arimax"
SUBSET_ARIMAX_MODELS_DIR = MODELS_DIR / "subset_arimax"
AUTO_SARIMAX_MODELS_DIR = MODELS_DIR / "auto_sarimax"
SUBSET_SARIMAX_MODELS_DIR = MODELS_DIR / "subset_sarimax"

# Target to exogenous variable mapping (12 separate ARIMAX models)
# Note: TPR-D-B belongs to the TPR group and is paired with PDRB-TPR.
TARGET_EXOG_MAP = {
    # TE Group -> PDRB-TE
    "TE-D-B": "PDRB-TE",
    "TE-D-M": "PDRB-TE",
    "TE-L-E": "PDRB-TE",
    "TE-L-I": "PDRB-TE",
    # TPE Group -> PDRB-TPE
    "TPE-D-B": "PDRB-TPE",
    "TPE-D-M": "PDRB-TPE",
    "TPE-L-E": "PDRB-TPE",
    "TPE-L-I": "PDRB-TPE",
    # TPR Group -> PDRB-TPR
    "TPR-D-B": "PDRB-TPR",
    "TPR-D-M": "PDRB-TPR",
    "TPR-L-E": "PDRB-TPR",
    "TPR-L-I": "PDRB-TPR",
}

TARGET_COLS = list(TARGET_EXOG_MAP.keys())
EXOG_COLS = ["PDRB-TE", "PDRB-TPE", "PDRB-TPR"]

# Statistical & Forecasting parameters
ALPHA = 0.05               # Significance level (95% CI)
FORECAST_HORIZON = 240     # 240 monthly steps (20 years: 2026-01 to 2045-12)
HOLDOUT_PERIODS = 12       # 12-month out-of-sample backtest window (2025)
ACF_PACF_NLAGS = 24        # Max lags for ACF/PACF plots (N=60 -> <= 24)
SUBSET_MAX_LAG = 12        # Max lag considered for Subset ARIMAX to preserve df (N=60)
SEASONAL_PERIOD = 12       # Monthly seasonality
BOXCOX_BOUNDS = (0.0, 1.5) # Safe domain bounds for 240-step Box-Cox inverse stability


def ensure_directories() -> None:
    """Create all output and model directories if they do not exist."""
    for d in [
        MODELS_DIR,
        OUTPUT_DIR,
        EDA_DIR,
        STATIONARITY_DIR,
        SEASONALITY_DIR,
        ACF_PACF_DIR,
        EXOG_OUT_DIR,
        DIAGNOSTICS_DIR,
        FORECASTS_OUT_DIR,
        SUMMARY_DIR,
        EXOG_MODELS_DIR,
        AUTO_ARIMAX_MODELS_DIR,
        SUBSET_ARIMAX_MODELS_DIR,
        AUTO_SARIMAX_MODELS_DIR,
        SUBSET_SARIMAX_MODELS_DIR,
    ]:
        d.mkdir(parents=True, exist_ok=True)
