"""ACF/PACF lag identification, residual diagnostics, and accuracy metrics."""

from dataclasses import dataclass, asdict
from typing import Dict, List, Tuple
import warnings

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.diagnostic import acorr_ljungbox, het_arch
from statsmodels.stats.stattools import durbin_watson
from statsmodels.tsa.stattools import acf, pacf

from utils.config import ACF_PACF_NLAGS, ALPHA, SUBSET_MAX_LAG


@dataclass
class AcfPacfResult:
    """Computed ACF/PACF values, 95% confidence bounds, and significant lags."""

    series_name: str
    n_obs: int
    nlags: int
    crit_value: float
    acf_vals: np.ndarray
    acf_confint: np.ndarray
    pacf_vals: np.ndarray
    pacf_confint: np.ndarray
    sig_acf_all: List[int]
    sig_pacf_all: List[int]
    sig_acf_model: List[int]   # Filtered to <= SUBSET_MAX_LAG
    sig_pacf_model: List[int]  # Filtered to <= SUBSET_MAX_LAG

    def summary_dict(self) -> Dict:
        return {
            "Series": self.series_name,
            "N_Stationary": self.n_obs,
            "Crit_95_Band": round(self.crit_value, 4),
            "Sig_ACF_Lags_All": str(self.sig_acf_all),
            "Sig_PACF_Lags_All": str(self.sig_pacf_all),
            "Sig_MA_Lags_Model_Le12": str(self.sig_acf_model),
            "Sig_AR_Lags_Model_Le12": str(self.sig_pacf_model),
        }


def analyze_acf_pacf(
    stationary_series: pd.Series,
    nlags: int = ACF_PACF_NLAGS,
    max_model_lag: int = SUBSET_MAX_LAG,
    alpha: float = ALPHA,
) -> AcfPacfResult:
    """Compute ACF & PACF and identify statistically significant lags.

    Uses standard white-noise 95% threshold (+/- z_{1-alpha/2} / sqrt(n)) and
    computes Bartlett standard errors for plotting.
    """
    arr = np.asarray(stationary_series.dropna().values, dtype=float)
    n = len(arr)
    eff_nlags = min(nlags, (n // 2) - 1)
    z_crit = stats.norm.ppf(1.0 - alpha / 2.0)
    crit_val = float(z_crit / np.sqrt(n))

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        acf_vals, acf_ci = acf(arr, nlags=eff_nlags, alpha=alpha, fft=False)
        pacf_vals, pacf_ci = pacf(arr, nlags=eff_nlags, alpha=alpha, method="ywm")

    # Significant lags outside +/- 1.96/sqrt(n) (standard Box-Jenkins identification band)
    sig_acf_all = [k for k in range(1, eff_nlags + 1) if abs(acf_vals[k]) > crit_val]
    sig_pacf_all = [k for k in range(1, eff_nlags + 1) if abs(pacf_vals[k]) > crit_val]

    sig_acf_model = [k for k in sig_acf_all if k <= max_model_lag]
    sig_pacf_model = [k for k in sig_pacf_all if k <= max_model_lag]

    return AcfPacfResult(
        series_name=str(stationary_series.name),
        n_obs=n,
        nlags=eff_nlags,
        crit_value=crit_val,
        acf_vals=acf_vals,
        acf_confint=acf_ci,
        pacf_vals=pacf_vals,
        pacf_confint=pacf_ci,
        sig_acf_all=sig_acf_all,
        sig_pacf_all=sig_pacf_all,
        sig_acf_model=sig_acf_model,
        sig_pacf_model=sig_pacf_model,
    )


def compute_aicc(aic: float, n_obs: int, n_params: int) -> float:
    """Small-sample corrected Akaike Information Criterion (AICc)."""
    denom = n_obs - n_params - 1
    if denom <= 0:
        return float(aic + 1e4)
    return float(aic + (2.0 * n_params * (n_params + 1.0)) / denom)


def compute_residual_diagnostics(
    residuals: np.ndarray,
    n_arma_params: int = 0,
    alpha: float = ALPHA,
) -> Dict:
    """Run white-noise, normality, and homoscedasticity checks on model residuals."""
    res = np.asarray(residuals, dtype=float)
    res = res[np.isfinite(res)]
    n = len(res)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        # Ljung-Box at lag 12 (adjusting df for ARMA params where valid)
        lag_lb = min(12, max(2, n // 4))
        model_df = min(n_arma_params, lag_lb - 1) if lag_lb > n_arma_params else 0
        lb_df = acorr_ljungbox(res, lags=[lag_lb], model_df=model_df, return_df=True)
        lb_stat = float(lb_df["lb_stat"].iloc[0])
        lb_p = float(lb_df["lb_pvalue"].iloc[0])

        # Also check lag 6 for short-term autocorrelation
        lag_lb6 = min(6, max(2, n // 5))
        df6 = min(n_arma_params, lag_lb6 - 1) if lag_lb6 > n_arma_params else 0
        lb6_p = float(
            acorr_ljungbox(res, lags=[lag_lb6], model_df=df6, return_df=True)[
                "lb_pvalue"
            ].iloc[0]
        )

        # Normality: Shapiro-Wilk & Jarque-Bera
        sw_stat, sw_p = stats.shapiro(res)
        jb_stat, jb_p = stats.jarque_bera(res)

        # Homoscedasticity: Engle's ARCH-LM test
        arch_lag = min(6, max(1, n // 8))
        arch_stat, arch_p, _, _ = het_arch(res, nlags=arch_lag)

        dw = float(durbin_watson(res))

    return {
        "LB_Lag12_Stat": round(lb_stat, 4),
        "LB_Lag12_p": round(lb_p, 4),
        "LB_Lag6_p": round(lb6_p, 4),
        "White_Noise_Pass": bool(lb_p >= alpha),
        "Shapiro_Stat": round(float(sw_stat), 4),
        "Shapiro_p": round(float(sw_p), 4),
        "JB_Stat": round(float(jb_stat), 4),
        "JB_p": round(float(jb_p), 4),
        "Normality_Pass": bool(sw_p >= alpha or jb_p >= alpha),
        "ARCH_LM_Stat": round(float(arch_stat), 4),
        "ARCH_LM_p": round(float(arch_p), 4),
        "Homoscedastic_Pass": bool(arch_p >= alpha),
        "Durbin_Watson": round(dw, 4),
    }


def compute_accuracy_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    """Compute standard forecasting accuracy metrics on the original data scale."""
    yt = np.asarray(y_true, dtype=float)
    yp = np.asarray(y_pred, dtype=float)
    mask = np.isfinite(yt) & np.isfinite(yp)
    yt, yp = yt[mask], yp[mask]

    err = yt - yp
    rmse = float(np.sqrt(np.mean(err ** 2)))
    mae = float(np.mean(np.abs(err)))
    mape = float(np.mean(np.abs(err) / np.maximum(np.abs(yt), 1e-12)) * 100.0)
    smape = float(
        np.mean(2.0 * np.abs(err) / np.maximum(np.abs(yt) + np.abs(yp), 1e-12)) * 100.0
    )
    ss_res = np.sum(err ** 2)
    ss_tot = np.sum((yt - np.mean(yt)) ** 2)
    r2 = float(1.0 - ss_res / ss_tot) if ss_tot > 0 else np.nan
    bias = float(np.mean(yp - yt))

    return {
        "RMSE": round(rmse, 2),
        "MAE": round(mae, 2),
        "MAPE_Pct": round(mape, 2),
        "sMAPE_Pct": round(smape, 2),
        "R2": round(r2, 4),
        "Bias": round(bias, 2),
    }
