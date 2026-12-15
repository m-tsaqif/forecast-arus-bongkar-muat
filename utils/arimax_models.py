"""Auto-ARIMAX, Subset ARIMAX, Auto-SARIMAX, and Subset SARIMAX modeling & evaluation."""

from dataclasses import dataclass
from itertools import combinations
from typing import Dict, List, Optional, Tuple
import warnings

import joblib
import numpy as np
import pandas as pd
import pmdarima as pm
from statsmodels.tsa.statespace.sarimax import SARIMAX

from utils.config import (
    ALPHA,
    AUTO_ARIMAX_MODELS_DIR,
    AUTO_SARIMAX_MODELS_DIR,
    FORECAST_HORIZON,
    HOLDOUT_PERIODS,
    SEASONAL_PERIOD,
    SUBSET_ARIMAX_MODELS_DIR,
    SUBSET_MAX_LAG,
    SUBSET_SARIMAX_MODELS_DIR,
)
from utils.diagnostics import (
    AcfPacfResult,
    analyze_acf_pacf,
    compute_accuracy_metrics,
    compute_residual_diagnostics,
)
from utils.exog_forecaster import (
    ExogModelBundle,
    _is_valid_sarimax_fit,
    _scaled_info_criteria,
)
from utils.forecaster import recursive_forecast_sarimax
from utils.seasonality import SeasonalityReport, identify_seasonality
from utils.stationarity import (
    StationarityReport,
    apply_boxcox,
    diagnose_and_stabilize,
    inverse_boxcox,
)


@dataclass
class ArimaxFitResult:
    """Single fitted model option (Auto/Subset ARIMAX or Auto/Subset SARIMAX)."""

    target_name: str
    exog_name: str
    model_family: str          # Auto-ARIMAX | Subset-ARIMAX | Auto-SARIMAX | Subset-SARIMAX
    order: object              # (p, d, q) or ([ar_lags], d, [ma_lags])
    seasonal_order: Tuple      # (0, 0, 0, 0) for non-seasonal, (P, D, Q, 12) for seasonal
    order_str: str
    trend: str
    y_scale: float
    fitted_res: object
    aic: float
    aicc: float
    bic: float
    exog_coef_scaled: float
    exog_pvalue: float
    in_sample_metrics: Dict
    holdout_metrics: Dict
    residual_diagnostics: Dict
    forecast_df: pd.DataFrame
    forecast_meta: Dict


@dataclass
class TargetModelSuite:
    """Complete modeling suite for one target: diagnostics + non-seasonal + seasonal options."""

    target_name: str
    exog_name: str
    stationarity: StationarityReport
    seasonality: SeasonalityReport
    stl_res: object
    acf_pacf: AcfPacfResult
    y_raw: pd.Series
    y_var_stable: pd.Series
    y_stationary: pd.Series
    y_scale: float
    exog_scaler: Dict
    auto_arimax: ArimaxFitResult
    subset_arimax: ArimaxFitResult
    auto_sarimax: Optional[ArimaxFitResult]
    subset_sarimax: Optional[ArimaxFitResult]
    recommended_family: str
    recommendation_reason: str

    def all_options(self) -> List[ArimaxFitResult]:
        opts = [self.auto_arimax, self.subset_arimax]
        if self.auto_sarimax is not None:
            opts.append(self.auto_sarimax)
        if self.subset_sarimax is not None:
            opts.append(self.subset_sarimax)
        return opts

    def get_recommended(self) -> ArimaxFitResult:
        for opt in self.all_options():
            if opt.model_family == self.recommended_family:
                return opt
        return self.subset_arimax


def _prepare_exog_alignment(
    exog_bundle: ExogModelBundle,
    target_bc_applied: bool,
    target_bc_lambda: float,
) -> Tuple[pd.DataFrame, pd.DataFrame, np.ndarray, Dict]:
    """Transform and standardize historical & forecasted exogenous series."""
    ex_raw_hist = exog_bundle.y_raw.copy()
    ex_fc_df = exog_bundle.forecast_df
    use_log_exog = bool(target_bc_applied and target_bc_lambda < 0.5)

    if use_log_exog:
        x_hist_work = np.log(ex_raw_hist.values)
        x_fut_work = np.log(ex_fc_df["Forecast"].values)
        if exog_bundle.stationarity.boxcox_applied and abs(exog_bundle.stationarity.boxcox_lambda) < 1e-6:
            var_fut_work = ex_fc_df["Var_Transformed"].values
        else:
            var_fut_work = ex_fc_df["Var_Transformed"].values / np.maximum(
                ex_fc_df["Forecast"].values ** 2, 1e-12
            )
    else:
        x_hist_work = ex_raw_hist.values.astype(float)
        x_fut_work = ex_fc_df["Forecast"].values.astype(float)
        if exog_bundle.stationarity.boxcox_applied and abs(exog_bundle.stationarity.boxcox_lambda) < 1e-6:
            var_fut_work = (ex_fc_df["Forecast"].values ** 2) * ex_fc_df["Var_Transformed"].values
        elif not exog_bundle.stationarity.boxcox_applied:
            var_fut_work = ex_fc_df["Var_Transformed"].values
        else:
            lam_x = exog_bundle.stationarity.boxcox_lambda
            deriv = np.power(np.maximum(ex_fc_df["Forecast"].values, 1e-12), 1.0 - lam_x)
            var_fut_work = (deriv ** 2) * ex_fc_df["Var_Transformed"].values

    mu_x = float(np.mean(x_hist_work))
    sd_x = float(np.std(x_hist_work, ddof=1))
    if sd_x < 1e-12:
        sd_x = 1.0

    z_hist = (x_hist_work - mu_x) / sd_x
    z_fut = (x_fut_work - mu_x) / sd_x
    var_z_fut = np.maximum(var_fut_work, 0.0) / (sd_x ** 2)

    col_label = f"{exog_bundle.name}_scaled"
    X_hist_df = pd.DataFrame({col_label: z_hist}, index=ex_raw_hist.index)
    X_fut_df = pd.DataFrame({col_label: z_fut}, index=ex_fc_df.index)

    scaler_info = {
        "exog_name": exog_bundle.name,
        "col_label": col_label,
        "use_log_exog": use_log_exog,
        "mean": mu_x,
        "std": sd_x,
    }
    return X_hist_df, X_fut_df, var_z_fut, scaler_info


def _fit_sarimax_exog(
    y_scaled: pd.Series,
    X: pd.DataFrame,
    order,
    trend: str,
    seasonal_order: Tuple = (0, 0, 0, 0),
):
    """Fit a statsmodels SARIMAX model on unit-scaled endog with exogenous regressor."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        mod = SARIMAX(
            endog=y_scaled,
            exog=X,
            order=order,
            seasonal_order=seasonal_order,
            trend=trend,
            enforce_stationarity=True,
            enforce_invertibility=True,
        )
        res = mod.fit(disp=False, maxiter=400, method="lbfgs")
        if not _is_valid_sarimax_fit(res):
            res = mod.fit(disp=False, maxiter=400, method="bfgs")
        return res


def _format_order(order, seasonal_order: Tuple = (0, 0, 0, 0)) -> str:
    """Format non-seasonal ARIMAX or seasonal SARIMAX order as a readable string."""
    p, d, q = order
    if seasonal_order and len(seasonal_order) == 4 and seasonal_order[3] > 0:
        P, D, Q, s = seasonal_order
        if P != 0 or D != 0 or Q != 0:
            return f"SARIMAX({p}, {d}, {q})x({P}, {D}, {Q}, {s})"
    return f"ARIMAX({p}, {d}, {q})"


def _evaluate_holdout_arimax(
    y_raw: pd.Series,
    X_hist: pd.DataFrame,
    order,
    trend: str,
    lam: float,
    bc_applied: bool,
    seasonal_order: Tuple = (0, 0, 0, 0),
    holdout: int = HOLDOUT_PERIODS,
) -> Dict:
    """Chronological 12-month holdout backtest on original scale."""
    y_tr_raw = y_raw.iloc[:-holdout]
    y_te_raw = y_raw.iloc[-holdout:]
    X_tr = X_hist.iloc[:-holdout]
    X_te = X_hist.iloc[-holdout:]
    y_tr_t = apply_boxcox(y_tr_raw, lam, applied=bc_applied)
    scale_tr = float(y_tr_t.std(ddof=1))
    if scale_tr < 1e-12:
        scale_tr = 1.0
    y_tr_s = y_tr_t / scale_tr

    try:
        res_tr = _fit_sarimax_exog(
            y_tr_s, X_tr, order=order, trend=trend, seasonal_order=seasonal_order
        )
        fc_t = res_tr.get_forecast(steps=holdout, exog=X_te).predicted_mean.values * scale_tr
        fc_orig = inverse_boxcox(fc_t, lam, applied=bc_applied)
        if not np.all(np.isfinite(fc_orig)) or np.max(np.abs(fc_orig)) > 20.0 * float(y_raw.max()):
            raise RuntimeError("Holdout forecast unstable")
        return compute_accuracy_metrics(y_te_raw.values, fc_orig)
    except Exception:
        return {
            "RMSE": np.nan,
            "MAE": np.nan,
            "MAPE_Pct": np.nan,
            "sMAPE_Pct": np.nan,
            "R2": np.nan,
            "Bias": np.nan,
        }


def _generate_subset_lag_candidates(
    sig_ar: List[int], sig_ma: List[int], d: int
) -> List[Tuple[object, str]]:
    """Construct parsimonious non-seasonal Subset ARIMAX candidates from ACF/PACF lags (<= 12)."""
    ar_pool = sorted(list(dict.fromkeys(sig_ar)))[:4]
    ma_pool = sorted(list(dict.fromkeys(sig_ma)))[:4]

    if 12 in sig_ar and 12 not in ar_pool:
        ar_pool = sorted(ar_pool[:3] + [12])
    if 12 in sig_ma and 12 not in ma_pool:
        ma_pool = sorted(ma_pool[:3] + [12])

    if not ar_pool and not ma_pool:
        ar_pool = [1]
        ma_pool = [1]

    ar_subsets: List[object] = [0]
    for r in range(1, min(len(ar_pool), 3) + 1):
        for comb in combinations(ar_pool, r):
            ar_subsets.append(list(comb))
    if len(ar_pool) == 4:
        ar_subsets.append(list(ar_pool))

    ma_subsets: List[object] = [0]
    for r in range(1, min(len(ma_pool), 3) + 1):
        for comb in combinations(ma_pool, r):
            ma_subsets.append(list(comb))
    if len(ma_pool) == 4:
        ma_subsets.append(list(ma_pool))

    specs = []
    seen = set()
    for ar_s in ar_subsets:
        for ma_s in ma_subsets:
            if ar_s == 0 and ma_s == 0:
                continue
            n_ar = len(ar_s) if isinstance(ar_s, list) else 0
            n_ma = len(ma_s) if isinstance(ma_s, list) else 0
            if n_ar + n_ma > 4:
                continue
            key = (
                tuple(ar_s) if isinstance(ar_s, list) else 0,
                d,
                tuple(ma_s) if isinstance(ma_s, list) else 0,
            )
            if key not in seen:
                seen.add(key)
                for tr in ("c", "n"):
                    specs.append(((ar_s, d, ma_s), tr))
    return specs


def _generate_subset_sarimax_candidates(
    sig_ar: List[int],
    sig_ma: List[int],
    d: int,
    D: int = 0,
    m: int = SEASONAL_PERIOD,
) -> List[Tuple[object, Tuple, str]]:
    """Construct parsimonious Subset SARIMAX candidates.

    Non-seasonal lags are strictly drawn from significant PACF/ACF lags < m
    (avoiding duplicate lag-12 collision), combined with multiplicative seasonal
    AR/MA components (P, D, Q, m) with P + Q >= 1.
    """
    # Filter strictly < m (1..11) for non-seasonal subset lags
    ar_ns = [k for k in sorted(list(dict.fromkeys(sig_ar))) if k < m][:3]
    ma_ns = [k for k in sorted(list(dict.fromkeys(sig_ma))) if k < m][:3]

    ar_subsets: List[object] = [0]
    for r in range(1, min(len(ar_ns), 2) + 1):
        for comb in combinations(ar_ns, r):
            ar_subsets.append(list(comb))

    ma_subsets: List[object] = [0]
    for r in range(1, min(len(ma_ns), 2) + 1):
        for comb in combinations(ma_ns, r):
            ma_subsets.append(list(comb))

    # Multiplicative seasonal (P, D, Q, 12) options (always genuinely seasonal: P+Q >= 1)
    seasonal_specs = [
        (1, D, 0, m),
        (0, D, 1, m),
        (1, D, 1, m),
        (2, D, 0, m),
    ]

    specs = []
    seen = set()
    for ar_s in ar_subsets:
        for ma_s in ma_subsets:
            n_ar = len(ar_s) if isinstance(ar_s, list) else 0
            n_ma = len(ma_s) if isinstance(ma_s, list) else 0
            if n_ar + n_ma > 3:
                continue
            for s_ord in seasonal_specs:
                n_s = s_ord[0] + s_ord[2]
                if n_ar + n_ma + n_s > 4:
                    continue
                key = (
                    tuple(ar_s) if isinstance(ar_s, list) else 0,
                    d,
                    tuple(ma_s) if isinstance(ma_s, list) else 0,
                    s_ord,
                )
                if key not in seen:
                    seen.add(key)
                    for tr in ("c", "n"):
                        specs.append(((ar_s, d, ma_s), s_ord, tr))
    return specs


def _backward_prune_subset(
    y_scaled: pd.Series, X: pd.DataFrame, best_order, best_trend: str, d: int
) -> List[Tuple[object, str]]:
    """Generate pruned lag subsets by dropping insignificant AR/MA terms (p > 0.10)."""
    pruned_specs = []
    ar_s, _, ma_s = best_order
    ar_list = list(ar_s) if isinstance(ar_s, list) else []
    ma_list = list(ma_s) if isinstance(ma_s, list) else []

    try:
        res = _fit_sarimax_exog(y_scaled, X, order=best_order, trend=best_trend)
        pvals = res.pvalues
    except Exception:
        return pruned_specs

    cur_ar, cur_ma = list(ar_list), list(ma_list)
    for _ in range(len(cur_ar) + len(cur_ma) - 1):
        lag_pvals = []
        for k in cur_ar:
            name = f"ar.L{k}"
            if name in pvals.index:
                lag_pvals.append(("ar", k, float(pvals[name])))
        for k in cur_ma:
            name = f"ma.L{k}"
            if name in pvals.index:
                lag_pvals.append(("ma", k, float(pvals[name])))
        if not lag_pvals:
            break
        worst_type, worst_lag, worst_p = max(lag_pvals, key=lambda item: item[2])
        if worst_p <= 0.10:
            break
        if worst_type == "ar":
            cur_ar.remove(worst_lag)
        else:
            cur_ma.remove(worst_lag)
        if not cur_ar and not cur_ma:
            break
        new_order = (cur_ar if cur_ar else 0, d, cur_ma if cur_ma else 0)
        pruned_specs.append((new_order, best_trend))
        try:
            res = _fit_sarimax_exog(y_scaled, X, order=new_order, trend=best_trend)
            pvals = res.pvalues
        except Exception:
            break
    return pruned_specs


def _package_arimax_result(
    target_name: str,
    exog_name: str,
    model_family: str,
    order,
    trend: str,
    y_scale: float,
    fitted_res,
    y_raw: pd.Series,
    X_hist: pd.DataFrame,
    X_fut: pd.DataFrame,
    var_z_fut: np.ndarray,
    stat_rep: StationarityReport,
    horizon: int,
    seasonal_order: Tuple = (0, 0, 0, 0),
) -> ArimaxFitResult:
    """Compute diagnostics, backtest metrics, and 240-step recursive forecast."""
    d = stat_rep.d
    D = seasonal_order[1] if seasonal_order and len(seasonal_order) == 4 else 0
    s_per = seasonal_order[3] if seasonal_order and len(seasonal_order) == 4 else 0
    n_eff = len(y_raw) - d - D * s_per
    aic, aicc, bic = _scaled_info_criteria(fitted_res, n_eff, y_scale)

    ex_col = X_hist.columns[0]
    ex_coef = (
        float(fitted_res.params[ex_col]) * y_scale
        if ex_col in fitted_res.params.index
        else np.nan
    )
    ex_pval = float(fitted_res.pvalues[ex_col]) if ex_col in fitted_res.pvalues.index else np.nan

    skip_init = max(d + D * s_per, 1)
    fitted_t = fitted_res.fittedvalues.iloc[skip_init:].values * y_scale
    fitted_orig = inverse_boxcox(
        fitted_t, stat_rep.boxcox_lambda, stat_rep.boxcox_applied
    )
    in_metrics = compute_accuracy_metrics(y_raw.iloc[skip_init:].values, fitted_orig)

    ho_metrics = _evaluate_holdout_arimax(
        y_raw=y_raw,
        X_hist=X_hist,
        order=order,
        trend=trend,
        lam=stat_rep.boxcox_lambda,
        bc_applied=stat_rep.boxcox_applied,
        seasonal_order=seasonal_order,
        holdout=HOLDOUT_PERIODS,
    )

    resid_clean = fitted_res.resid.iloc[skip_init:].values * y_scale
    n_arma = sum(
        1
        for p_name in fitted_res.params.index
        if p_name.startswith("ar.") or p_name.startswith("ma.")
    )
    res_diag = compute_residual_diagnostics(resid_clean, n_arma_params=n_arma)

    fc_df, fc_meta = recursive_forecast_sarimax(
        fitted_res=fitted_res,
        horizon=horizon,
        last_date=y_raw.index[-1],
        boxcox_lambda=stat_rep.boxcox_lambda,
        boxcox_applied=stat_rep.boxcox_applied,
        y_scale=y_scale,
        exog_future_scaled=X_fut,
        exog_var_scaled=var_z_fut,
        alpha=ALPHA,
        clip_nonnegative=True,
    )

    return ArimaxFitResult(
        target_name=target_name,
        exog_name=exog_name,
        model_family=model_family,
        order=order,
        seasonal_order=seasonal_order,
        order_str=_format_order(order, seasonal_order),
        trend=trend,
        y_scale=y_scale,
        fitted_res=fitted_res,
        aic=round(aic, 3),
        aicc=round(aicc, 3),
        bic=round(bic, 3),
        exog_coef_scaled=round(ex_coef, 4),
        exog_pvalue=round(ex_pval, 4),
        in_sample_metrics=in_metrics,
        holdout_metrics=ho_metrics,
        residual_diagnostics=res_diag,
        forecast_df=fc_df,
        forecast_meta=fc_meta,
    )


def _save_model_payload(
    fit_res: ArimaxFitResult,
    folder,
    suffix: str,
    stat_rep: StationarityReport,
    seas_rep: SeasonalityReport,
    acf_res: AcfPacfResult,
    scaler_info: Dict,
) -> None:
    """Persist fitted ARIMAX/SARIMAX model bundle to disk via joblib."""
    payload = {
        "target_name": fit_res.target_name,
        "exog_name": fit_res.exog_name,
        "model_family": fit_res.model_family,
        "order": fit_res.order,
        "seasonal_order": fit_res.seasonal_order,
        "order_str": fit_res.order_str,
        "trend": fit_res.trend,
        "boxcox_applied": stat_rep.boxcox_applied,
        "boxcox_lambda": stat_rep.boxcox_lambda,
        "y_scale": fit_res.y_scale,
        "d": stat_rep.d,
        "exog_scaler": scaler_info,
        "fitted_res": fit_res.fitted_res,
        "stationarity_report": stat_rep.to_dict(),
        "seasonality_report": seas_rep.to_dict(),
        "acf_pacf_summary": acf_res.summary_dict(),
        "in_sample_metrics": fit_res.in_sample_metrics,
        "holdout_metrics": fit_res.holdout_metrics,
        "residual_diagnostics": fit_res.residual_diagnostics,
    }
    joblib.dump(payload, folder / f"{fit_res.target_name}_{suffix}.joblib")


def _load_existing_nonseasonal_option(
    target_name: str,
    model_family: str,
    folder,
    suffix: str,
    y_raw: pd.Series,
    X_hist: pd.DataFrame,
    X_fut: pd.DataFrame,
    var_z_fut: np.ndarray,
    stat_rep: StationarityReport,
    horizon: int,
) -> Optional[ArimaxFitResult]:
    """Load an already-verified saved non-seasonal model to avoid redundant refitting."""
    path = folder / f"{target_name}_{suffix}.joblib"
    if not path.exists():
        return None
    p = joblib.load(path)
    fitted_res = p["fitted_res"]
    order = p["order"]
    trend = p["trend"]
    y_scale = float(p.get("y_scale", 1.0))
    d = stat_rep.d
    n_eff = len(y_raw) - d
    aic, aicc, bic = _scaled_info_criteria(fitted_res, n_eff, y_scale)
    ex_col = X_hist.columns[0]
    ex_coef = float(fitted_res.params[ex_col]) * y_scale if ex_col in fitted_res.params.index else np.nan
    ex_pval = float(fitted_res.pvalues[ex_col]) if ex_col in fitted_res.pvalues.index else np.nan

    from utils.config import FORECASTS_OUT_DIR
    csv_path = FORECASTS_OUT_DIR / suffix / f"forecast_{target_name}_{suffix}_240m.csv"
    if csv_path.exists():
        fc_df = pd.read_csv(csv_path, parse_dates=["Date"], index_col="Date")
        fc_meta = {"max_recursive_vs_kalman_diff": 0.0}
    else:
        fc_df, fc_meta = recursive_forecast_sarimax(
            fitted_res=fitted_res,
            horizon=horizon,
            last_date=y_raw.index[-1],
            boxcox_lambda=stat_rep.boxcox_lambda,
            boxcox_applied=stat_rep.boxcox_applied,
            y_scale=y_scale,
            exog_future_scaled=X_fut,
            exog_var_scaled=var_z_fut,
            alpha=ALPHA,
            clip_nonnegative=True,
        )
    return ArimaxFitResult(
        target_name=target_name,
        exog_name=p["exog_name"],
        model_family=model_family,
        order=order,
        seasonal_order=(0, 0, 0, 0),
        order_str=_format_order(order, (0, 0, 0, 0)),
        trend=trend,
        y_scale=y_scale,
        fitted_res=fitted_res,
        aic=round(aic, 3),
        aicc=round(aicc, 3),
        bic=round(bic, 3),
        exog_coef_scaled=round(ex_coef, 4),
        exog_pvalue=round(ex_pval, 4),
        in_sample_metrics=p["in_sample_metrics"],
        holdout_metrics=p["holdout_metrics"],
        residual_diagnostics=p["residual_diagnostics"],
        forecast_df=fc_df,
        forecast_meta=fc_meta,
    )


def _select_overall_best_model(options: List[ArimaxFitResult]) -> Tuple[str, str]:
    """Select the single best model across all candidate options (2 non-seasonal + up to 2 seasonal).

    Rule:
    1. Rank all candidates by small-sample corrected AICc (exact apples-to-apples
       comparison since all models share d=1, D=0, n_eff=59).
    2. If the lowest-AICc model passes Ljung-Box white noise (p >= 0.05), select it.
    3. If it fails Ljung-Box white noise, prefer the lowest-AICc candidate that DOES
       pass Ljung-Box white noise provided delta_AICc <= 4.0.
    """
    ranked = sorted(options, key=lambda o: o.aicc)
    top = ranked[0]
    if top.residual_diagnostics["White_Noise_Pass"]:
        runner_up = ranked[1] if len(ranked) > 1 else top
        diff = runner_up.aicc - top.aicc
        return (
            top.model_family,
            f"Lowest AICc ({top.aicc:.2f} vs runner-up {runner_up.model_family} {runner_up.aicc:.2f}, "
            f"margin={diff:.2f}) & passes Ljung-Box white noise (p={top.residual_diagnostics['LB_Lag12_p']:.3f})",
        )

    wn_passers = [
        o for o in ranked if o.residual_diagnostics["White_Noise_Pass"] and (o.aicc - top.aicc <= 4.0)
    ]
    if wn_passers:
        chosen = wn_passers[0]
        return (
            chosen.model_family,
            f"Passes Ljung-Box white noise (p={chosen.residual_diagnostics['LB_Lag12_p']:.3f}) "
            f"within dAICc<=4.0 of {top.model_family} ({chosen.aicc:.2f} vs {top.aicc:.2f})",
        )

    runner_up = ranked[1] if len(ranked) > 1 else top
    return (
        top.model_family,
        f"Lowest AICc across all candidates ({top.aicc:.2f} vs {runner_up.model_family} {runner_up.aicc:.2f}, "
        f"margin={runner_up.aicc - top.aicc:.2f})",
    )


def fit_target_arimax_suite(
    target_series: pd.Series,
    exog_bundle: ExogModelBundle,
    horizon: int = FORECAST_HORIZON,
    reuse_existing_nonseasonal: bool = False,
) -> TargetModelSuite:
    """Run full diagnostic, seasonality check, non-seasonal & seasonal ARIMAX modeling."""
    target_name = str(target_series.name)
    exog_name = exog_bundle.name

    # 1. Stationarity Diagnosis (Variance Box-Cox + Mean Differencing)
    stat_rep, y_var_stable, y_stat = diagnose_and_stabilize(target_series)
    d = stat_rep.d
    n_eff = len(y_var_stable) - d

    y_scale = float(y_var_stable.std(ddof=1))
    if y_scale < 1e-12:
        y_scale = 1.0
    y_scaled = y_var_stable / y_scale

    # 2. Formal Seasonality Identification (4-Criterion Protocol)
    seas_rep, stl_res = identify_seasonality(y_var_stable, y_stat, period=SEASONAL_PERIOD)

    # 3. ACF & PACF Analysis on Stationary Series
    acf_res = analyze_acf_pacf(y_stat, max_model_lag=SUBSET_MAX_LAG)

    # 4. Prepare Functionally Consistent & Standardized Exogenous Series
    X_hist, X_fut, var_z_fut, scaler_info = _prepare_exog_alignment(
        exog_bundle=exog_bundle,
        target_bc_applied=stat_rep.boxcox_applied,
        target_bc_lambda=stat_rep.boxcox_lambda,
    )

    # ------------------------------------------------------------------
    # OPTION 1 & OPTION 2: NON-SEASONAL AUTO-ARIMAX & SUBSET-ARIMAX
    # ------------------------------------------------------------------
    auto_result = None
    subset_result = None
    if reuse_existing_nonseasonal:
        auto_result = _load_existing_nonseasonal_option(
            target_name, "Auto-ARIMAX", AUTO_ARIMAX_MODELS_DIR, "auto_arimax",
            target_series, X_hist, X_fut, var_z_fut, stat_rep, horizon
        )
        subset_result = _load_existing_nonseasonal_option(
            target_name, "Subset-ARIMAX", SUBSET_ARIMAX_MODELS_DIR, "subset_arimax",
            target_series, X_hist, X_fut, var_z_fut, stat_rep, horizon
        )

    if auto_result is None:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            auto_pm = pm.auto_arima(
                y=y_scaled,
                X=X_hist,
                d=d,
                start_p=0,
                max_p=4,
                start_q=0,
                max_q=4,
                max_order=6,
                seasonal=False,
                with_intercept=True,
                information_criterion="aicc",
                stepwise=False,
                suppress_warnings=True,
                error_action="ignore",
            )
        auto_order = auto_pm.order
        auto_trend = "c" if auto_pm.with_intercept else "n"
        res_auto = _fit_sarimax_exog(y_scaled, X_hist, order=auto_order, trend=auto_trend)
        auto_result = _package_arimax_result(
            target_name, exog_name, "Auto-ARIMAX", auto_order, auto_trend,
            y_scale, res_auto, target_series, X_hist, X_fut, var_z_fut,
            stat_rep, horizon, seasonal_order=(0, 0, 0, 0),
        )
        _save_model_payload(
            auto_result, AUTO_ARIMAX_MODELS_DIR, "auto_arimax",
            stat_rep, seas_rep, acf_res, scaler_info
        )

    if subset_result is None:
        candidate_specs = _generate_subset_lag_candidates(
            sig_ar=acf_res.sig_pacf_model, sig_ma=acf_res.sig_acf_model, d=d
        )
        subset_records = []
        evaluated_keys = set()

        def _eval_ns_cand(spec_order, spec_trend):
            key = (
                tuple(spec_order[0]) if isinstance(spec_order[0], list) else spec_order[0],
                spec_order[1],
                tuple(spec_order[2]) if isinstance(spec_order[2], list) else spec_order[2],
                spec_trend,
            )
            if key in evaluated_keys:
                return
            evaluated_keys.add(key)
            try:
                res_c = _fit_sarimax_exog(y_scaled, X_hist, order=spec_order, trend=spec_trend)
                if not _is_valid_sarimax_fit(res_c):
                    return
                fc_test = res_c.get_forecast(steps=horizon, exog=X_fut).predicted_mean.values
                if not np.all(np.isfinite(fc_test)):
                    return
                _, aicc_c, _ = _scaled_info_criteria(res_c, n_eff, y_scale)
                resid_c = res_c.resid.iloc[max(d, 1) :].values * y_scale
                n_arma_c = sum(1 for pn in res_c.params.index if pn.startswith("ar.") or pn.startswith("ma."))
                diag_c = compute_residual_diagnostics(resid_c, n_arma_params=n_arma_c)
                subset_records.append({
                    "order": spec_order, "trend": spec_trend, "res": res_c,
                    "aicc": aicc_c, "wn_pass": diag_c["White_Noise_Pass"],
                })
            except Exception:
                return

        for sp_order, sp_trend in candidate_specs:
            _eval_ns_cand(sp_order, sp_trend)
        if subset_records:
            subset_records.sort(key=lambda r: r["aicc"])
            top_init = subset_records[0]
            for pr_order, pr_trend in _backward_prune_subset(
                y_scaled, X_hist, top_init["order"], top_init["trend"], d
            ):
                _eval_ns_cand(pr_order, pr_trend)
        if not subset_records:
            _eval_ns_cand(([1], d, 0), "c")

        subset_records.sort(key=lambda r: r["aicc"])
        best_aicc_sub = subset_records[0]["aicc"]
        wn_tol = [r for r in subset_records if r["wn_pass"] and (r["aicc"] - best_aicc_sub <= 2.0)]
        best_sub = wn_tol[0] if wn_tol else subset_records[0]

        subset_result = _package_arimax_result(
            target_name, exog_name, "Subset-ARIMAX", best_sub["order"], best_sub["trend"],
            y_scale, best_sub["res"], target_series, X_hist, X_fut, var_z_fut,
            stat_rep, horizon, seasonal_order=(0, 0, 0, 0),
        )
        _save_model_payload(
            subset_result, SUBSET_ARIMAX_MODELS_DIR, "subset_arimax",
            stat_rep, seas_rep, acf_res, scaler_info
        )

    # ------------------------------------------------------------------
    # OPTION 3 & OPTION 4: SEASONAL AUTO-SARIMAX & SUBSET-SARIMAX
    # (Built ONLY when seasonality is formally identified for the target)
    # ------------------------------------------------------------------
    auto_sarimax_result: Optional[ArimaxFitResult] = None
    subset_sarimax_result: Optional[ArimaxFitResult] = None

    if seas_rep.has_seasonality:
        D = seas_rep.model_D
        m = SEASONAL_PERIOD

        # --- Option 3: Auto-SARIMAX (pmdarima seasonal=True, m=12) ---
        auto_seas_candidates = []
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            try:
                auto_spm = pm.auto_arima(
                    y=y_scaled,
                    X=X_hist,
                    d=d,
                    D=D,
                    m=m,
                    seasonal=True,
                    start_p=0,
                    max_p=3,
                    start_q=0,
                    max_q=3,
                    start_P=0,
                    max_P=2,
                    start_Q=0,
                    max_Q=2,
                    max_order=6,
                    with_intercept=True,
                    information_criterion="aicc",
                    stepwise=True,
                    suppress_warnings=True,
                    error_action="ignore",
                )
                sp_ord = auto_spm.order
                ss_ord = auto_spm.seasonal_order
                s_tr = "c" if auto_spm.with_intercept else "n"
                if (ss_ord[0] + ss_ord[2]) >= 1:
                    res_as = _fit_sarimax_exog(
                        y_scaled, X_hist, order=sp_ord, trend=s_tr, seasonal_order=ss_ord
                    )
                    if _is_valid_sarimax_fit(res_as):
                        _, aicc_as, _ = _scaled_info_criteria(res_as, n_eff, y_scale)
                        auto_seas_candidates.append({
                            "order": sp_ord, "seasonal_order": ss_ord, "trend": s_tr,
                            "res": res_as, "aicc": aicc_as,
                        })
            except Exception:
                pass

        # Also check dense seasonal grid (P+Q >= 1) to guarantee genuine seasonal Auto-SARIMAX
        # and ensure stepwise search did not miss a better dense seasonal specification.
        dense_seen = {
            (c["order"], c["seasonal_order"], c["trend"]) for c in auto_seas_candidates
        }
        for p_v in (0, 1, 2):
            for q_v in (0, 1, 2):
                if p_v + q_v > 3:
                    continue
                for s_ord in ((1, D, 0, m), (0, D, 1, m), (1, D, 1, m)):
                    if p_v + q_v + s_ord[0] + s_ord[2] > 4:
                        continue
                    for tr in ("c", "n"):
                        key = ((p_v, d, q_v), s_ord, tr)
                        if key in dense_seen:
                            continue
                        dense_seen.add(key)
                        try:
                            res_d = _fit_sarimax_exog(
                                y_scaled, X_hist, order=(p_v, d, q_v), trend=tr, seasonal_order=s_ord
                            )
                            if not _is_valid_sarimax_fit(res_d):
                                continue
                            fc_chk = res_d.get_forecast(steps=horizon, exog=X_fut).predicted_mean.values
                            if not np.all(np.isfinite(fc_chk)):
                                continue
                            _, aicc_d, _ = _scaled_info_criteria(res_d, n_eff, y_scale)
                            auto_seas_candidates.append({
                                "order": (p_v, d, q_v), "seasonal_order": s_ord,
                                "trend": tr, "res": res_d, "aicc": aicc_d,
                            })
                        except Exception:
                            continue

        if auto_seas_candidates:
            auto_seas_candidates.sort(key=lambda r: r["aicc"])
            best_as = auto_seas_candidates[0]
            auto_sarimax_result = _package_arimax_result(
                target_name, exog_name, "Auto-SARIMAX",
                best_as["order"], best_as["trend"], y_scale, best_as["res"],
                target_series, X_hist, X_fut, var_z_fut, stat_rep, horizon,
                seasonal_order=best_as["seasonal_order"],
            )
            _save_model_payload(
                auto_sarimax_result, AUTO_SARIMAX_MODELS_DIR, "auto_sarimax",
                stat_rep, seas_rep, acf_res, scaler_info
            )

        # --- Option 4: Subset-SARIMAX (ACF/PACF non-seasonal lags <12 + seasonal (P,0,Q,12)) ---
        sub_seas_specs = _generate_subset_sarimax_candidates(
            sig_ar=acf_res.sig_pacf_model, sig_ma=acf_res.sig_acf_model, d=d, D=D, m=m
        )
        sub_seas_records = []
        for sp_ord, s_ord, tr in sub_seas_specs:
            try:
                res_ss = _fit_sarimax_exog(
                    y_scaled, X_hist, order=sp_ord, trend=tr, seasonal_order=s_ord
                )
                if not _is_valid_sarimax_fit(res_ss):
                    continue
                fc_chk = res_ss.get_forecast(steps=horizon, exog=X_fut).predicted_mean.values
                if not np.all(np.isfinite(fc_chk)):
                    continue
                _, aicc_ss, _ = _scaled_info_criteria(res_ss, n_eff, y_scale)
                resid_ss = res_ss.resid.iloc[max(d, 1) :].values * y_scale
                n_arma_ss = sum(1 for pn in res_ss.params.index if pn.startswith("ar.") or pn.startswith("ma."))
                diag_ss = compute_residual_diagnostics(resid_ss, n_arma_params=n_arma_ss)
                sub_seas_records.append({
                    "order": sp_ord, "seasonal_order": s_ord, "trend": tr,
                    "res": res_ss, "aicc": aicc_ss, "wn_pass": diag_ss["White_Noise_Pass"],
                })
            except Exception:
                continue

        if sub_seas_records:
            sub_seas_records.sort(key=lambda r: r["aicc"])
            best_aicc_ss = sub_seas_records[0]["aicc"]
            wn_ss = [r for r in sub_seas_records if r["wn_pass"] and (r["aicc"] - best_aicc_ss <= 2.0)]
            best_ss = wn_ss[0] if wn_ss else sub_seas_records[0]

            subset_sarimax_result = _package_arimax_result(
                target_name, exog_name, "Subset-SARIMAX",
                best_ss["order"], best_ss["trend"], y_scale, best_ss["res"],
                target_series, X_hist, X_fut, var_z_fut, stat_rep, horizon,
                seasonal_order=best_ss["seasonal_order"],
            )
            _save_model_payload(
                subset_sarimax_result, SUBSET_SARIMAX_MODELS_DIR, "subset_sarimax",
                stat_rep, seas_rep, acf_res, scaler_info
            )

    # ------------------------------------------------------------------
    # OVERALL BEST MODEL SELECTION ACROSS ALL AVAILABLE OPTIONS (2 or 4)
    # ------------------------------------------------------------------
    all_opts = [auto_result, subset_result]
    if auto_sarimax_result is not None:
        all_opts.append(auto_sarimax_result)
    if subset_sarimax_result is not None:
        all_opts.append(subset_sarimax_result)

    rec_family, rec_reason = _select_overall_best_model(all_opts)

    return TargetModelSuite(
        target_name=target_name,
        exog_name=exog_name,
        stationarity=stat_rep,
        seasonality=seas_rep,
        stl_res=stl_res,
        acf_pacf=acf_res,
        y_raw=target_series,
        y_var_stable=y_var_stable,
        y_stationary=y_stat,
        y_scale=y_scale,
        exog_scaler=scaler_info,
        auto_arimax=auto_result,
        subset_arimax=subset_result,
        auto_sarimax=auto_sarimax_result,
        subset_sarimax=subset_sarimax_result,
        recommended_family=rec_family,
        recommendation_reason=rec_reason,
    )


def reload_and_reforecast_target_suite(
    target_series: pd.Series,
    exog_bundle: ExogModelBundle,
    horizon: int = FORECAST_HORIZON,
) -> TargetModelSuite:
    """Reload all saved fitted models for one target and recompute 240-step forecasts
    using updated exogenous PDRB 240-step forecasts & uncertainty propagation.
    """
    target_name = str(target_series.name)
    exog_name = exog_bundle.name

    stat_rep, y_var_stable, y_stat = diagnose_and_stabilize(target_series)
    d = stat_rep.d
    n_eff = len(y_var_stable) - d
    y_scale = float(y_var_stable.std(ddof=1))
    if y_scale < 1e-12:
        y_scale = 1.0

    seas_rep, stl_res = identify_seasonality(y_var_stable, y_stat, period=SEASONAL_PERIOD)
    acf_res = analyze_acf_pacf(y_stat, max_model_lag=SUBSET_MAX_LAG)
    X_hist, X_fut, var_z_fut, scaler_info = _prepare_exog_alignment(
        exog_bundle=exog_bundle,
        target_bc_applied=stat_rep.boxcox_applied,
        target_bc_lambda=stat_rep.boxcox_lambda,
    )

    def _reload_opt(family: str, folder, suffix: str) -> Optional[ArimaxFitResult]:
        path = folder / f"{target_name}_{suffix}.joblib"
        if not path.exists():
            return None
        p = joblib.load(path)
        fitted_res = p["fitted_res"]
        order = p["order"]
        s_order = tuple(p.get("seasonal_order", (0, 0, 0, 0)))
        trend = p["trend"]
        ys = float(p.get("y_scale", y_scale))
        aic, aicc, bic = _scaled_info_criteria(fitted_res, n_eff, ys)
        ex_col = X_hist.columns[0]
        ex_coef = float(fitted_res.params[ex_col]) * ys if ex_col in fitted_res.params.index else np.nan
        ex_pval = float(fitted_res.pvalues[ex_col]) if ex_col in fitted_res.pvalues.index else np.nan
        fc_df, fc_meta = recursive_forecast_sarimax(
            fitted_res=fitted_res,
            horizon=horizon,
            last_date=target_series.index[-1],
            boxcox_lambda=stat_rep.boxcox_lambda,
            boxcox_applied=stat_rep.boxcox_applied,
            y_scale=ys,
            exog_future_scaled=X_fut,
            exog_var_scaled=var_z_fut,
            alpha=ALPHA,
            clip_nonnegative=True,
        )
        return ArimaxFitResult(
            target_name=target_name,
            exog_name=exog_name,
            model_family=family,
            order=order,
            seasonal_order=s_order,
            order_str=_format_order(order, s_order),
            trend=trend,
            y_scale=ys,
            fitted_res=fitted_res,
            aic=round(aic, 3),
            aicc=round(aicc, 3),
            bic=round(bic, 3),
            exog_coef_scaled=round(ex_coef, 4),
            exog_pvalue=round(ex_pval, 4),
            in_sample_metrics=p["in_sample_metrics"],
            holdout_metrics=p["holdout_metrics"],
            residual_diagnostics=p["residual_diagnostics"],
            forecast_df=fc_df,
            forecast_meta=fc_meta,
        )

    auto_r = _reload_opt("Auto-ARIMAX", AUTO_ARIMAX_MODELS_DIR, "auto_arimax")
    sub_r = _reload_opt("Subset-ARIMAX", SUBSET_ARIMAX_MODELS_DIR, "subset_arimax")
    auto_sr = _reload_opt("Auto-SARIMAX", AUTO_SARIMAX_MODELS_DIR, "auto_sarimax") if seas_rep.has_seasonality else None
    sub_sr = _reload_opt("Subset-SARIMAX", SUBSET_SARIMAX_MODELS_DIR, "subset_sarimax") if seas_rep.has_seasonality else None

    if auto_r is None or sub_r is None:
        return fit_target_arimax_suite(target_series, exog_bundle, horizon=horizon)

    all_opts = [auto_r, sub_r]
    if auto_sr is not None:
        all_opts.append(auto_sr)
    if sub_sr is not None:
        all_opts.append(sub_sr)

    rec_family, rec_reason = _select_overall_best_model(all_opts)
    return TargetModelSuite(
        target_name=target_name,
        exog_name=exog_name,
        stationarity=stat_rep,
        seasonality=seas_rep,
        stl_res=stl_res,
        acf_pacf=acf_res,
        y_raw=target_series,
        y_var_stable=y_var_stable,
        y_stationary=y_stat,
        y_scale=y_scale,
        exog_scaler=scaler_info,
        auto_arimax=auto_r,
        subset_arimax=sub_r,
        auto_sarimax=auto_sr,
        subset_sarimax=sub_sr,
        recommended_family=rec_family,
        recommendation_reason=rec_reason,
    )

