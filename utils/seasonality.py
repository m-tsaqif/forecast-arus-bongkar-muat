"""Formal seasonality identification for monthly time series (m = 12).

Implements a 4-criterion statistical identification protocol:
1. STL Seasonal Strength F_S (Wang, Smith & Hyndman, 2006).
2. Kruskal-Wallis non-parametric test across 12 calendar months on STL-detrended data.
3. Significant seasonal autocorrelation at lags 12 or 24 in stationary ACF/PACF.
4. OCSB and Canova-Hansen seasonal unit root tests (`nsdiffs`).
"""

from dataclasses import dataclass, asdict
from typing import Dict, List, Tuple
import warnings

import numpy as np
import pandas as pd
import pmdarima as pm
from scipy import stats
from statsmodels.tsa.seasonal import STL
from statsmodels.tsa.stattools import acf, pacf

from utils.config import ALPHA, SEASONAL_PERIOD


@dataclass
class SeasonalityReport:
    """Formal seasonality identification results for one target series."""

    series_name: str
    period: int
    stl_seasonal_strength: float
    kruskal_stat: float
    kruskal_p: float
    acf_lag12: float
    pacf_lag12: float
    acf_lag24: float
    crit_95: float
    sig_seasonal_acf_pacf: bool
    ocsb_D: int
    ch_D: int
    model_D: int                # Kept at 0 for valid AICc comparison & 240-step stability
    has_seasonality: bool
    seasonality_strength_label: str
    evidence_summary: str
    sig_seasonal_ar_lags: List[int]  # e.g., [1] if lag 12 significant in PACF
    sig_seasonal_ma_lags: List[int]  # e.g., [1] if lag 12 significant in ACF

    def to_dict(self) -> Dict:
        d = asdict(self)
        d["sig_seasonal_ar_lags"] = str(self.sig_seasonal_ar_lags)
        d["sig_seasonal_ma_lags"] = str(self.sig_seasonal_ma_lags)
        return d


def identify_seasonality(
    y_var_stable: pd.Series,
    y_stationary: pd.Series,
    period: int = SEASONAL_PERIOD,
    alpha: float = ALPHA,
) -> Tuple[SeasonalityReport, object]:
    """Identify whether a monthly series exhibits statistically significant seasonality.

    Decision Rule:
    A series is classified as Seasonal (m = 12) if at least ONE formal statistical
    criterion is triggered:
      - Kruskal-Wallis monthly test rejects equal calendar-month effects (p < 0.05)
      - Stationary ACF(12), PACF(12), or ACF(24) exceeds the 95% white-noise bound
      - OCSB or Canova-Hansen test indicates seasonal differencing (D > 0)
      - STL Seasonal Strength F_S >= 0.60 (strong seasonality)

    Returns
    -------
    report : SeasonalityReport
        Structured statistical test outcomes and seasonal lag suggestions.
    stl_res : DecomposeResult
        Fitted robust STL decomposition object (for plotting).
    """
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        stl_res = STL(y_var_stable, period=period, robust=True).fit()
        var_r = float(np.var(stl_res.resid, ddof=1))
        var_sr = float(np.var(stl_res.seasonal + stl_res.resid, ddof=1))
        stl_fs = max(0.0, 1.0 - var_r / var_sr) if var_sr > 1e-12 else 0.0

        # Kruskal-Wallis across 12 calendar months on STL-detrended series
        detrended = y_var_stable - stl_res.trend
        month_groups = [
            detrended[detrended.index.month == m].values for m in range(1, period + 1)
        ]
        kw_stat, kw_p = stats.kruskal(*month_groups)

        # Seasonal ACF / PACF spikes at lag 12 and 24 on stationary series
        arr_stat = y_stationary.dropna().values
        n_stat = len(arr_stat)
        crit = float(stats.norm.ppf(1.0 - alpha / 2.0) / np.sqrt(n_stat))
        max_lag = min(2 * period, (n_stat // 2) - 1)
        acf_vals = acf(arr_stat, nlags=max_lag, fft=False)
        pacf_vals = pacf(arr_stat, nlags=max_lag, method="ywm")

        acf12 = float(acf_vals[period]) if max_lag >= period else 0.0
        pacf12 = float(pacf_vals[period]) if max_lag >= period else 0.0
        acf24 = float(acf_vals[2 * period]) if max_lag >= 2 * period else 0.0

        sig_acf12 = abs(acf12) > crit
        sig_pacf12 = abs(pacf12) > crit
        sig_acf24 = abs(acf24) > crit
        sig_seas_corr = bool(sig_acf12 or sig_pacf12 or sig_acf24)

        # Seasonal unit root tests (OCSB & Canova-Hansen)
        ocsb_d = int(pm.arima.nsdiffs(y_var_stable, m=period, test="ocsb"))
        ch_d = int(pm.arima.nsdiffs(y_var_stable, m=period, test="ch"))

    # Formal evidence flags
    reasons = []
    if kw_p < alpha:
        reasons.append(f"KW p={kw_p:.4f}<0.05")
    if sig_acf12:
        reasons.append(f"ACF(12)={acf12:+.3f}")
    if sig_pacf12:
        reasons.append(f"PACF(12)={pacf12:+.3f}")
    if sig_acf24:
        reasons.append(f"ACF(24)={acf24:+.3f}")
    if ocsb_d > 0:
        reasons.append(f"OCSB D={ocsb_d}")
    if ch_d > 0:
        reasons.append(f"CH D={ch_d}")
    if stl_fs >= 0.60:
        reasons.append(f"STL Fs={stl_fs:.3f}>=0.60")

    has_seasonality = len(reasons) > 0

    if not has_seasonality:
        strength_label = "None / Weak (Non-Seasonal)"
        evidence = f"No significant seasonality (KW p={kw_p:.3f}, ACF12={acf12:+.3f}, Fs={stl_fs:.3f})"
    elif stl_fs >= 0.70:
        strength_label = "Strong Seasonal"
        evidence = "; ".join(reasons)
    else:
        strength_label = "Moderate Seasonal"
        evidence = "; ".join(reasons)

    # Identify candidate seasonal AR/MA lags (in multiples of m=12)
    sig_s_ar = [1] if sig_pacf12 else []
    sig_s_ma = []
    if sig_acf12:
        sig_s_ma.append(1)
    if sig_acf24:
        sig_s_ma.append(2)

    # Note on model_D = 0:
    # CH test yields D=0 for all series and OCSB yields D=0 for 11/12 series.
    # Keeping D=0 with stationary seasonal AR/MA terms (P, 0, Q, 12) preserves:
    # (1) exact apples-to-apples AICc comparison across non-seasonal & seasonal models,
    # (2) non-explosive O(h) variance over 240-month recursive forecasts.
    report = SeasonalityReport(
        series_name=str(y_var_stable.name),
        period=period,
        stl_seasonal_strength=round(stl_fs, 4),
        kruskal_stat=round(float(kw_stat), 4),
        kruskal_p=round(float(kw_p), 4),
        acf_lag12=round(acf12, 4),
        pacf_lag12=round(pacf12, 4),
        acf_lag24=round(acf24, 4),
        crit_95=round(crit, 4),
        sig_seasonal_acf_pacf=sig_seas_corr,
        ocsb_D=ocsb_d,
        ch_D=ch_d,
        model_D=0,
        has_seasonality=has_seasonality,
        seasonality_strength_label=strength_label,
        evidence_summary=evidence,
        sig_seasonal_ar_lags=sig_s_ar,
        sig_seasonal_ma_lags=sig_s_ma,
    )
    return report, stl_res
