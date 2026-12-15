"""Stationarity diagnostics for variance (Box-Cox) and mean (differencing).

Implements:
- Variance stationarity testing via detrended Levene's test and Breusch-Pagan test.
- Guerrero (1993) time-series Box-Cox lambda estimator for variance stabilization.
- Mean stationarity testing via Augmented Dickey-Fuller (ADF) and KPSS tests.
- Exact forward and inverse Box-Cox transformations (preserving monotonicity for 95% CIs).
"""

from dataclasses import dataclass, asdict
from typing import Dict, Optional, Tuple
import warnings

import numpy as np
import pandas as pd
from scipy import optimize, special, stats
import statsmodels.api as sm
from statsmodels.stats.diagnostic import het_breuschpagan
from statsmodels.tsa.stattools import adfuller, kpss

from utils.config import ALPHA, BOXCOX_BOUNDS, SEASONAL_PERIOD


@dataclass
class StationarityReport:
    """Comprehensive variance & mean stationarity report for a single series."""

    series_name: str
    n_obs: int
    # Variance diagnostics (raw)
    levene_stat_raw: float
    levene_p_raw: float
    bp_stat_raw: float
    bp_p_raw: float
    is_variance_stationary_raw: bool
    # Box-Cox transformation
    boxcox_applied: bool
    boxcox_lambda: float
    levene_p_post_bc: float
    bp_p_post_bc: float
    is_variance_stationary_post: bool
    # Mean diagnostics at d=0 (on variance-stabilized series)
    adf_stat_d0: float
    adf_p_d0: float
    kpss_stat_d0: float
    kpss_p_d0: float
    is_mean_stationary_d0: bool
    # Mean diagnostics after differencing (d)
    d: int
    adf_stat_final: float
    adf_p_final: float
    kpss_stat_final: float
    kpss_p_final: float
    is_mean_stationary_final: bool

    def to_dict(self) -> Dict:
        return asdict(self)


def guerrero_boxcox_lambda(
    x: np.ndarray,
    period: int = SEASONAL_PERIOD,
    bounds: Tuple[float, float] = BOXCOX_BOUNDS,
) -> float:
    """Estimate variance-stabilizing Box-Cox lambda using Guerrero's (1993) method.

    Minimizes the coefficient of variation of (s_i / m_i^(1 - lambda)) across
    non-overlapping seasonal blocks of length `period`.
    """
    arr = np.asarray(x, dtype=float)
    if np.any(arr <= 0):
        raise ValueError("Box-Cox transformation requires strictly positive data.")

    n = len(arr)
    n_blocks = n // period
    if n_blocks < 2:
        period = max(4, n // 3)
        n_blocks = n // period

    trimmed = arr[n - n_blocks * period :].reshape(n_blocks, period)
    means = trimmed.mean(axis=1)
    stds = trimmed.std(axis=1, ddof=1)

    # Guard against degenerate zero-std blocks
    valid = stds > 1e-12
    means = means[valid]
    stds = stds[valid]
    if len(means) < 2:
        return 1.0

    def cv_objective(lam: float) -> float:
        ratios = stds / (means ** (1.0 - lam))
        mean_r = np.mean(ratios)
        if mean_r <= 0:
            return 1e12
        return float(np.std(ratios, ddof=1) / mean_r)

    result = optimize.minimize_scalar(cv_objective, bounds=bounds, method="bounded")
    lam = float(result.x)

    # Snap near-boundary log (0) or identity (1) values for clean interpretability
    if abs(lam) < 0.05:
        lam = 0.0
    elif abs(lam - 1.0) < 0.05:
        lam = 1.0
    return round(lam, 4)


def apply_boxcox(series: pd.Series, lmbda: float, applied: bool = True) -> pd.Series:
    """Apply Box-Cox transformation to a pandas Series."""
    if not applied or abs(lmbda - 1.0) < 1e-9:
        return series.copy()
    arr = np.asarray(series.values, dtype=float)
    if np.any(arr <= 0):
        raise ValueError("Cannot apply Box-Cox to non-positive values.")
    if abs(lmbda) < 1e-9:
        transformed = np.log(arr)
    else:
        transformed = (np.power(arr, lmbda) - 1.0) / lmbda
    return pd.Series(transformed, index=series.index, name=series.name)


def inverse_boxcox(
    values: np.ndarray, lmbda: float, applied: bool = True
) -> np.ndarray:
    """Apply exact inverse Box-Cox transformation.

    Because Box-Cox is strictly monotonically increasing on its domain, applying
    this inverse to transformed point forecasts yields exact conditional median
    forecasts and applying it to transformed 95% CI bounds preserves exact 95%
    coverage on the original scale.
    """
    arr = np.asarray(values, dtype=float)
    if not applied or abs(lmbda - 1.0) < 1e-9:
        return arr.copy()
    if abs(lmbda) < 1e-9:
        return np.exp(arr)
    inner = lmbda * arr + 1.0
    # Guard against invalid negative base for non-integer powers on extreme lower CI
    inner = np.maximum(inner, 1e-12)
    return np.power(inner, 1.0 / lmbda)


def _test_variance_stationarity(
    arr: np.ndarray, period: int = SEASONAL_PERIOD
) -> Tuple[float, float, float, float]:
    """Run detrended Levene's test across seasonal blocks and Breusch-Pagan test."""
    n = len(arr)
    t = np.arange(n, dtype=float)
    X_t = sm.add_constant(t)
    ols_res = sm.OLS(arr, X_t).fit()
    resid = ols_res.resid

    bp_stat, bp_p, _, _ = het_breuschpagan(resid, X_t)

    n_blocks = n // period
    if n_blocks >= 2:
        blocks = [resid[i * period : (i + 1) * period] for i in range(n_blocks)]
    else:
        blocks = np.array_split(resid, 3)

    lev_stat, lev_p = stats.levene(*blocks, center="median")
    return float(lev_stat), float(lev_p), float(bp_stat), float(bp_p)


def _test_mean_stationarity(arr: np.ndarray) -> Tuple[float, float, float, float]:
    """Run ADF (H0: unit root) and KPSS (H0: level stationary) tests."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        adf_res = adfuller(arr, autolag="AIC")
        kpss_res = kpss(arr, regression="c", nlags="auto")
    return float(adf_res[0]), float(adf_res[1]), float(kpss_res[0]), float(kpss_res[1])


def diagnose_and_stabilize(
    series: pd.Series,
    alpha: float = ALPHA,
    max_d: int = 2,
) -> Tuple[StationarityReport, pd.Series, pd.Series]:
    """Perform full variance & mean stationarity diagnosis and transformations.

    Workflow:
    1. Test variance stationarity on raw series (Levene & Breusch-Pagan).
    2. If non-stationary in variance (either p < alpha), estimate Guerrero
       Box-Cox lambda, transform the series, and re-verify homoscedasticity.
    3. Test mean stationarity on variance-stabilized series (ADF & KPSS).
    4. If non-stationary in mean (ADF p >= alpha or KPSS p < alpha), apply
       differencing iteratively up to max_d until stationary.

    Returns
    -------
    report : StationarityReport
        Full statistical test diagnostics.
    y_var_stable : pd.Series
        Series after variance stabilization (Box-Cox if applied, else original).
        This is passed into ARIMAX / ARIMA (with differencing order `d`).
    y_fully_stationary : pd.Series
        Series after both variance stabilization and `d`-th differencing.
        Used for ACF/PACF lag identification.
    """
    arr_raw = np.asarray(series.values, dtype=float)
    lev_stat_raw, lev_p_raw, bp_stat_raw, bp_p_raw = _test_variance_stationarity(arr_raw)
    is_var_stat_raw = (lev_p_raw >= alpha) and (bp_p_raw >= alpha)

    if not is_var_stat_raw:
        lam = guerrero_boxcox_lambda(arr_raw)
        # Only apply Box-Cox if lambda meaningfully differs from 1.0
        boxcox_applied = abs(lam - 1.0) >= 0.05
    else:
        lam = 1.0
        boxcox_applied = False

    y_var_stable = apply_boxcox(series, lam, applied=boxcox_applied)

    if boxcox_applied:
        _, lev_p_post, _, bp_p_post = _test_variance_stationarity(y_var_stable.values)
    else:
        lev_p_post, bp_p_post = lev_p_raw, bp_p_raw
    is_var_stat_post = (lev_p_post >= alpha) and (bp_p_post >= alpha)

    # Mean stationarity testing (d = 0, 1, ..., max_d)
    adf_stat_0, adf_p_0, kpss_stat_0, kpss_p_0 = _test_mean_stationarity(
        y_var_stable.values
    )
    is_mean_stat_0 = (adf_p_0 < alpha) and (kpss_p_0 >= alpha)

    d = 0
    y_stat = y_var_stable.copy()
    adf_stat_cur, adf_p_cur = adf_stat_0, adf_p_0
    kpss_stat_cur, kpss_p_cur = kpss_stat_0, kpss_p_0
    is_mean_stat_cur = is_mean_stat_0

    while (not is_mean_stat_cur) and (d < max_d):
        d += 1
        y_stat = y_var_stable.diff(1) if d == 1 else y_stat.diff(1)
        y_stat = y_stat.dropna()
        adf_stat_cur, adf_p_cur, kpss_stat_cur, kpss_p_cur = _test_mean_stationarity(
            y_stat.values
        )
        is_mean_stat_cur = (adf_p_cur < alpha) and (kpss_p_cur >= alpha)

    report = StationarityReport(
        series_name=str(series.name),
        n_obs=len(series),
        levene_stat_raw=round(lev_stat_raw, 4),
        levene_p_raw=round(lev_p_raw, 4),
        bp_stat_raw=round(bp_stat_raw, 4),
        bp_p_raw=round(bp_p_raw, 4),
        is_variance_stationary_raw=is_var_stat_raw,
        boxcox_applied=boxcox_applied,
        boxcox_lambda=round(lam, 4),
        levene_p_post_bc=round(lev_p_post, 4),
        bp_p_post_bc=round(bp_p_post, 4),
        is_variance_stationary_post=is_var_stat_post,
        adf_stat_d0=round(adf_stat_0, 4),
        adf_p_d0=round(adf_p_0, 4),
        kpss_stat_d0=round(kpss_stat_0, 4),
        kpss_p_d0=round(kpss_p_0, 4),
        is_mean_stationary_d0=is_mean_stat_0,
        d=d,
        adf_stat_final=round(adf_stat_cur, 4),
        adf_p_final=round(adf_p_cur, 4),
        kpss_stat_final=round(kpss_stat_cur, 4),
        kpss_p_final=round(kpss_p_cur, 4),
        is_mean_stationary_final=is_mean_stat_cur,
    )

    return report, y_var_stable, y_stat
