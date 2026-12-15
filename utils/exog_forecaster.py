"""Exogenous variable (PDRB) modeling (non-seasonal & seasonal) and 240-horizon recursive forecasting."""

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
    EXOG_COLS,
    EXOG_MODELS_DIR,
    FORECAST_HORIZON,
    HOLDOUT_PERIODS,
    SEASONAL_PERIOD,
    SUBSET_MAX_LAG,
)
from utils.diagnostics import (
    AcfPacfResult,
    analyze_acf_pacf,
    compute_accuracy_metrics,
    compute_aicc,
    compute_residual_diagnostics,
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
class ExogOptionResult:
    """Single fitted exogenous PDRB model option (Auto/Subset ARIMA or Auto/Subset SARIMA)."""

    name: str
    model_family: str          # Auto-ARIMA | Subset-ARIMA | Auto-SARIMA | Subset-SARIMA
    order: object
    seasonal_order: Tuple
    order_str: str
    trend: str
    fitted_res: object
    aic: float
    aicc: float
    bic: float
    in_sample_metrics: Dict
    holdout_metrics: Dict
    residual_diagnostics: Dict
    forecast_df: pd.DataFrame
    forecast_meta: Dict


@dataclass
class ExogModelBundle:
    """Container for a modeled and forecasted exogenous PDRB variable (with all 4 options)."""

    name: str
    stationarity: StationarityReport
    seasonality: SeasonalityReport
    stl_res: object
    acf_pacf: AcfPacfResult
    y_raw: pd.Series
    y_var_stable: pd.Series
    y_stationary: pd.Series
    y_scale: float
    selected_model_type: str
    order_str: str
    trend: str
    fitted_res: object
    aic: float
    aicc: float
    bic: float
    in_sample_metrics: Dict
    holdout_metrics: Dict
    residual_diagnostics: Dict
    forecast_df: pd.DataFrame
    forecast_meta: Dict
    options: Dict[str, ExogOptionResult]
    selection_reason: str


def _is_valid_sarimax_fit(res) -> bool:
    """Verify MLE convergence, finite variance, and strict stationarity/invertibility."""
    if not res.mle_retvals.get("converged", False):
        return False
    if not np.isfinite(res.llf) or not np.isfinite(res.aic):
        return False
    sigma2 = float(res.params.get("sigma2", 0.0))
    if not np.isfinite(sigma2) or sigma2 <= 1e-10:
        return False
    if len(res.arroots) > 0 and not np.all(np.abs(res.arroots) > 1.001):
        return False
    if len(res.maroots) > 0 and not np.all(np.abs(res.maroots) > 1.001):
        return False
    return True


def _scaled_info_criteria(res, n_eff: int, y_scale: float) -> Tuple[float, float, float]:
    """Compute exact Jacobian-adjusted AIC, AICc, and BIC on variance-stabilized scale."""
    k = len(res.params)
    llf_orig = float(res.llf) - n_eff * float(np.log(y_scale))
    aic = -2.0 * llf_orig + 2.0 * k
    bic = -2.0 * llf_orig + float(np.log(n_eff)) * k
    aicc = compute_aicc(aic, n_eff, k)
    return float(aic), float(aicc), float(bic)


def _format_exog_order(order, seasonal_order: Tuple = (0, 0, 0, 0)) -> str:
    p, d, q = order
    if seasonal_order and len(seasonal_order) == 4 and seasonal_order[3] > 0:
        P, D, Q, s = seasonal_order
        if P != 0 or D != 0 or Q != 0:
            return f"SARIMA({p}, {d}, {q})x({P}, {D}, {Q}, {s})"
    return f"ARIMA({p}, {d}, {q})"


def _fit_sarimax_univariate(
    y_scaled: pd.Series, order, trend: str, seasonal_order: Tuple = (0, 0, 0, 0)
):
    """Safely fit a univariate ARIMA/SARIMA model with stationarity & invertibility."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        mod = SARIMAX(
            y_scaled,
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


def _build_subset_candidates_univariate(
    sig_ar: List[int], sig_ma: List[int], d: int
) -> List[Tuple[object, str]]:
    """Build parsimonious non-seasonal Subset-ARIMA candidates from ACF/PACF lags (<= 12)."""
    ar_top = sig_ar[:3]
    ma_top = sig_ma[:3]
    trends = ["c"] if d == 1 else ["c", "n"]

    lag_specs = []
    if ar_top:
        lag_specs.append((ar_top, d, 0))
        if len(ar_top) > 1:
            lag_specs.append(([ar_top[0]], d, 0))
    if ma_top:
        lag_specs.append((0, d, ma_top))
        if len(ma_top) > 1:
            lag_specs.append((0, d, [ma_top[0]]))
    if ar_top and ma_top:
        lag_specs.append((ar_top, d, ma_top))
        lag_specs.append(([ar_top[0]], d, [ma_top[0]]))
        if 12 in sig_ma and 12 not in ma_top:
            lag_specs.append((0, d, [ma_top[0], 12]))
            lag_specs.append(([ar_top[0]], d, [12]))
    if 12 in sig_ma:
        lag_specs.append((0, d, [12]))
    if 12 in sig_ar:
        lag_specs.append(([12], d, 0))

    seen = set()
    candidates = []
    for spec in lag_specs:
        key = (
            tuple(spec[0]) if isinstance(spec[0], list) else spec[0],
            spec[1],
            tuple(spec[2]) if isinstance(spec[2], list) else spec[2],
        )
        if key not in seen:
            seen.add(key)
            for tr in trends:
                candidates.append((spec, tr))
    return candidates


def _build_subset_sarima_candidates_univariate(
    sig_ar: List[int], sig_ma: List[int], d: int, D: int = 0, m: int = SEASONAL_PERIOD
) -> List[Tuple[object, Tuple, str]]:
    """Build parsimonious Subset-SARIMA candidates (non-seasonal lags < m + seasonal (P,D,Q,m))."""
    ar_ns = [k for k in sorted(list(dict.fromkeys(sig_ar))) if k < m][:3]
    ma_ns = [k for k in sorted(list(dict.fromkeys(sig_ma))) if k < m][:3]

    ar_subsets: List[object] = [0]
    for r in range(1, min(len(ar_ns), 3) + 1):
        for comb in combinations(ar_ns, r):
            ar_subsets.append(list(comb))

    ma_subsets: List[object] = [0]
    for r in range(1, min(len(ma_ns), 2) + 1):
        for comb in combinations(ma_ns, r):
            ma_subsets.append(list(comb))

    seasonal_specs = [
        (1, D, 0, m),
        (0, D, 1, m),
        (1, D, 1, m),
        (2, D, 0, m),
    ]
    trends = ["c"] if d == 1 else ["c", "n"]

    specs = []
    seen = set()
    for ar_s in ar_subsets:
        for ma_s in ma_subsets:
            n_ar = len(ar_s) if isinstance(ar_s, list) else 0
            n_ma = len(ma_s) if isinstance(ma_s, list) else 0
            if n_ar + n_ma > 3:
                continue
            for s_ord in seasonal_specs:
                if n_ar + n_ma + s_ord[0] + s_ord[2] > 4:
                    continue
                key = (
                    tuple(ar_s) if isinstance(ar_s, list) else 0,
                    d,
                    tuple(ma_s) if isinstance(ma_s, list) else 0,
                    s_ord,
                )
                if key not in seen:
                    seen.add(key)
                    for tr in trends:
                        specs.append(((ar_s, d, ma_s), s_ord, tr))
    return specs


def _evaluate_holdout_univariate(
    y_raw: pd.Series,
    order,
    trend: str,
    lam: float,
    bc_applied: bool,
    seasonal_order: Tuple = (0, 0, 0, 0),
    holdout: int = HOLDOUT_PERIODS,
) -> Dict:
    """Evaluate 12-month chronological holdout accuracy on original scale."""
    y_train_raw = y_raw.iloc[:-holdout]
    y_test_raw = y_raw.iloc[-holdout:]
    y_train_t = apply_boxcox(y_train_raw, lam, applied=bc_applied)
    scale_tr = float(y_train_t.std(ddof=1))
    if scale_tr < 1e-12:
        scale_tr = 1.0
    y_train_s = y_train_t / scale_tr

    try:
        res_tr = _fit_sarimax_univariate(
            y_train_s, order=order, trend=trend, seasonal_order=seasonal_order
        )
        fc_t = res_tr.get_forecast(steps=holdout).predicted_mean.values * scale_tr
        fc_orig = inverse_boxcox(fc_t, lam, applied=bc_applied)
        if not np.all(np.isfinite(fc_orig)):
            raise RuntimeError("Non-finite holdout forecast")
        return compute_accuracy_metrics(y_test_raw.values, fc_orig)
    except Exception:
        return {
            "RMSE": np.nan,
            "MAE": np.nan,
            "MAPE_Pct": np.nan,
            "sMAPE_Pct": np.nan,
            "R2": np.nan,
            "Bias": np.nan,
        }


def _package_exog_option(
    col: str,
    model_family: str,
    order,
    seasonal_order: Tuple,
    trend: str,
    fitted_res,
    y_raw: pd.Series,
    y_scale: float,
    stat_rep: StationarityReport,
    horizon: int,
) -> ExogOptionResult:
    d = stat_rep.d
    n_eff = len(y_raw) - d
    aic, aicc, bic = _scaled_info_criteria(fitted_res, n_eff, y_scale)

    fitted_t = fitted_res.fittedvalues.iloc[d:].values * y_scale
    fitted_orig = inverse_boxcox(
        fitted_t, stat_rep.boxcox_lambda, stat_rep.boxcox_applied
    )
    in_metrics = compute_accuracy_metrics(y_raw.iloc[d:].values, fitted_orig)
    ho_metrics = _evaluate_holdout_univariate(
        y_raw=y_raw,
        order=order,
        trend=trend,
        lam=stat_rep.boxcox_lambda,
        bc_applied=stat_rep.boxcox_applied,
        seasonal_order=seasonal_order,
    )

    resid_clean = fitted_res.resid.iloc[max(d, 1) :].values * y_scale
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
        exog_future_scaled=None,
        exog_var_scaled=None,
        alpha=ALPHA,
        clip_nonnegative=True,
    )

    return ExogOptionResult(
        name=col,
        model_family=model_family,
        order=order,
        seasonal_order=seasonal_order,
        order_str=_format_exog_order(order, seasonal_order),
        trend=trend,
        fitted_res=fitted_res,
        aic=round(aic, 3),
        aicc=round(aicc, 3),
        bic=round(bic, 3),
        in_sample_metrics=in_metrics,
        holdout_metrics=ho_metrics,
        residual_diagnostics=res_diag,
        forecast_df=fc_df,
        forecast_meta=fc_meta,
    )


def _select_best_exog_option(
    options: List[ExogOptionResult],
) -> Tuple[ExogOptionResult, str]:
    ranked = sorted(options, key=lambda o: o.aicc)
    top = ranked[0]
    if top.residual_diagnostics["White_Noise_Pass"]:
        runner = ranked[1] if len(ranked) > 1 else top
        return (
            top,
            f"Lowest AICc ({top.aicc:.2f} vs runner-up {runner.model_family} {runner.aicc:.2f}, "
            f"margin={runner.aicc - top.aicc:.2f}) & passes Ljung-Box white noise "
            f"(p={top.residual_diagnostics['LB_Lag12_p']:.3f})",
        )
    wn_passers = [
        o for o in ranked if o.residual_diagnostics["White_Noise_Pass"] and (o.aicc - top.aicc <= 4.0)
    ]
    if wn_passers:
        chosen = wn_passers[0]
        return (
            chosen,
            f"Passes Ljung-Box white noise (p={chosen.residual_diagnostics['LB_Lag12_p']:.3f}) "
            f"within dAICc<=4.0 of {top.model_family} ({chosen.aicc:.2f} vs {top.aicc:.2f})",
        )
    runner = ranked[1] if len(ranked) > 1 else top
    return (
        top,
        f"Lowest AICc ({top.aicc:.2f} vs {runner.model_family} {runner.aicc:.2f})",
    )


def model_and_forecast_exogenous(
    df: pd.DataFrame,
    exog_cols: List[str] = EXOG_COLS,
    horizon: int = FORECAST_HORIZON,
) -> Tuple[Dict[str, ExogModelBundle], pd.DataFrame, pd.DataFrame]:
    """Diagnose stationarity & seasonality, fit Auto/Subset ARIMA & SARIMA, and forecast 240 steps."""
    bundles: Dict[str, ExogModelBundle] = {}
    summary_rows = []
    comparison_4opt_rows = []

    for col in exog_cols:
        y_raw = df[col].copy()
        stat_rep, y_var_stable, y_stat = diagnose_and_stabilize(y_raw)
        seas_rep, stl_res = identify_seasonality(y_var_stable, y_stat, period=SEASONAL_PERIOD)
        acf_res = analyze_acf_pacf(y_stat, max_model_lag=SUBSET_MAX_LAG)
        d = stat_rep.d
        n_eff = len(y_var_stable) - d

        y_scale = float(y_var_stable.std(ddof=1))
        if y_scale < 1e-12:
            y_scale = 1.0
        y_scaled = y_var_stable / y_scale

        options_dict: Dict[str, ExogOptionResult] = {}

        # --- Option 1: Non-Seasonal Auto-ARIMA ---
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            auto_mod = pm.auto_arima(
                y_scaled,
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
        auto_order = auto_mod.order
        auto_trend = "c" if auto_mod.with_intercept else "n"
        res_auto = _fit_sarimax_univariate(y_scaled, order=auto_order, trend=auto_trend)
        opt_auto = _package_exog_option(
            col, "Auto-ARIMA", auto_order, (0, 0, 0, 0), auto_trend,
            res_auto, y_raw, y_scale, stat_rep, horizon,
        )
        options_dict["Auto-ARIMA"] = opt_auto

        # --- Option 2: Non-Seasonal Subset-ARIMA (ACF/PACF lags <= 12) ---
        sub_ns_records = []
        for spec, tr in _build_subset_candidates_univariate(
            acf_res.sig_pacf_model, acf_res.sig_acf_model, d
        ):
            try:
                res_sub = _fit_sarimax_univariate(y_scaled, order=spec, trend=tr)
                if not _is_valid_sarimax_fit(res_sub):
                    continue
                fc_chk = res_sub.get_forecast(steps=horizon).predicted_mean.values
                if not np.all(np.isfinite(fc_chk)):
                    continue
                _, aicc_sub, _ = _scaled_info_criteria(res_sub, n_eff, y_scale)
                sub_ns_records.append({"order": spec, "trend": tr, "res": res_sub, "aicc": aicc_sub})
            except Exception:
                continue

        if sub_ns_records:
            sub_ns_records.sort(key=lambda r: r["aicc"])
            best_sn = sub_ns_records[0]
            opt_sub = _package_exog_option(
                col, "Subset-ARIMA", best_sn["order"], (0, 0, 0, 0), best_sn["trend"],
                best_sn["res"], y_raw, y_scale, stat_rep, horizon,
            )
            options_dict["Subset-ARIMA"] = opt_sub

        # --- Option 3 & 4: Seasonal Auto-SARIMA & Subset-SARIMA (if seasonal) ---
        if seas_rep.has_seasonality:
            D = seas_rep.model_D
            m = SEASONAL_PERIOD

            # Option 3: Auto-SARIMA
            as_records = []
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                try:
                    auto_smod = pm.auto_arima(
                        y_scaled,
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
                    sp_ord = auto_smod.order
                    ss_ord = auto_smod.seasonal_order
                    s_tr = "c" if auto_smod.with_intercept else "n"
                    if (ss_ord[0] + ss_ord[2]) >= 1:
                        res_as = _fit_sarimax_univariate(
                            y_scaled, order=sp_ord, trend=s_tr, seasonal_order=ss_ord
                        )
                        if _is_valid_sarimax_fit(res_as):
                            _, aicc_as, _ = _scaled_info_criteria(res_as, n_eff, y_scale)
                            as_records.append({
                                "order": sp_ord, "seasonal_order": ss_ord,
                                "trend": s_tr, "res": res_as, "aicc": aicc_as,
                            })
                except Exception:
                    pass

            seen_as = {(r["order"], r["seasonal_order"], r["trend"]) for r in as_records}
            for p_v in (0, 1, 2, 3):
                for q_v in (0, 1, 2):
                    if p_v + q_v > 3:
                        continue
                    for s_ord in ((1, D, 0, m), (0, D, 1, m), (1, D, 1, m), (2, D, 0, m)):
                        if p_v + q_v + s_ord[0] + s_ord[2] > 4:
                            continue
                        key = ((p_v, d, q_v), s_ord, "c")
                        if key in seen_as:
                            continue
                        seen_as.add(key)
                        try:
                            res_d = _fit_sarimax_univariate(
                                y_scaled, order=(p_v, d, q_v), trend="c", seasonal_order=s_ord
                            )
                            if not _is_valid_sarimax_fit(res_d):
                                continue
                            fc_chk = res_d.get_forecast(steps=horizon).predicted_mean.values
                            if not np.all(np.isfinite(fc_chk)):
                                continue
                            _, aicc_d, _ = _scaled_info_criteria(res_d, n_eff, y_scale)
                            as_records.append({
                                "order": (p_v, d, q_v), "seasonal_order": s_ord,
                                "trend": "c", "res": res_d, "aicc": aicc_d,
                            })
                        except Exception:
                            continue

            if as_records:
                as_records.sort(key=lambda r: r["aicc"])
                best_as = as_records[0]
                options_dict["Auto-SARIMA"] = _package_exog_option(
                    col, "Auto-SARIMA", best_as["order"], best_as["seasonal_order"],
                    best_as["trend"], best_as["res"], y_raw, y_scale, stat_rep, horizon,
                )

            # Option 4: Subset-SARIMA (ACF/PACF lags < 12 + seasonal (P,0,Q,12))
            ss_records = []
            for sp_ord, s_ord, tr in _build_subset_sarima_candidates_univariate(
                acf_res.sig_pacf_model, acf_res.sig_acf_model, d=d, D=D, m=m
            ):
                try:
                    res_ss = _fit_sarimax_univariate(
                        y_scaled, order=sp_ord, trend=tr, seasonal_order=s_ord
                    )
                    if not _is_valid_sarimax_fit(res_ss):
                        continue
                    fc_chk = res_ss.get_forecast(steps=horizon).predicted_mean.values
                    if not np.all(np.isfinite(fc_chk)):
                        continue
                    _, aicc_ss, _ = _scaled_info_criteria(res_ss, n_eff, y_scale)
                    resid_ss = res_ss.resid.iloc[max(d, 1) :].values * y_scale
                    n_arma_ss = sum(1 for pn in res_ss.params.index if pn.startswith("ar.") or pn.startswith("ma."))
                    diag_ss = compute_residual_diagnostics(resid_ss, n_arma_params=n_arma_ss)
                    ss_records.append({
                        "order": sp_ord, "seasonal_order": s_ord, "trend": tr,
                        "res": res_ss, "aicc": aicc_ss, "wn_pass": diag_ss["White_Noise_Pass"],
                    })
                except Exception:
                    continue

            if ss_records:
                ss_records.sort(key=lambda r: r["aicc"])
                top_aicc = ss_records[0]["aicc"]
                wn_ss = [r for r in ss_records if r["wn_pass"] and (r["aicc"] - top_aicc <= 2.0)]
                best_ss = wn_ss[0] if wn_ss else ss_records[0]
                options_dict["Subset-SARIMA"] = _package_exog_option(
                    col, "Subset-SARIMA", best_ss["order"], best_ss["seasonal_order"],
                    best_ss["trend"], best_ss["res"], y_raw, y_scale, stat_rep, horizon,
                )

        # Select Overall Best Exogenous Model across all available options (up to 4)
        best_opt, sel_reason = _select_best_exog_option(list(options_dict.values()))

        bundle = ExogModelBundle(
            name=col,
            stationarity=stat_rep,
            seasonality=seas_rep,
            stl_res=stl_res,
            acf_pacf=acf_res,
            y_raw=y_raw,
            y_var_stable=y_var_stable,
            y_stationary=y_stat,
            y_scale=y_scale,
            selected_model_type=best_opt.model_family,
            order_str=best_opt.order_str,
            trend=best_opt.trend,
            fitted_res=best_opt.fitted_res,
            aic=best_opt.aic,
            aicc=best_opt.aicc,
            bic=best_opt.bic,
            in_sample_metrics=best_opt.in_sample_metrics,
            holdout_metrics=best_opt.holdout_metrics,
            residual_diagnostics=best_opt.residual_diagnostics,
            forecast_df=best_opt.forecast_df,
            forecast_meta=best_opt.forecast_meta,
            options=options_dict,
            selection_reason=sel_reason,
        )
        bundles[col] = bundle

        # Persist best exogenous model + all 4 individual options
        def _dump_exog(opt: ExogOptionResult, filename: str):
            payload = {
                "name": col,
                "model_type": opt.model_family,
                "order": opt.order,
                "seasonal_order": opt.seasonal_order,
                "order_str": opt.order_str,
                "trend": opt.trend,
                "boxcox_applied": stat_rep.boxcox_applied,
                "boxcox_lambda": stat_rep.boxcox_lambda,
                "y_scale": y_scale,
                "d": d,
                "fitted_res": opt.fitted_res,
                "stationarity_report": stat_rep.to_dict(),
                "seasonality_report": seas_rep.to_dict(),
                "in_sample_metrics": opt.in_sample_metrics,
                "holdout_metrics": opt.holdout_metrics,
                "residual_diagnostics": opt.residual_diagnostics,
            }
            joblib.dump(payload, EXOG_MODELS_DIR / filename)

        _dump_exog(best_opt, f"{col}_model.joblib")
        for fam, opt in options_dict.items():
            safe_fam = fam.lower().replace("-", "_")
            _dump_exog(opt, f"{col}_{safe_fam}.joblib")

        summary_rows.append(
            {
                "Exogenous": col,
                "BoxCox_Applied": stat_rep.boxcox_applied,
                "BoxCox_Lambda": stat_rep.boxcox_lambda,
                "Diff_d": d,
                "Has_Seasonality": seas_rep.has_seasonality,
                "STL_Seasonal_Strength": seas_rep.stl_seasonal_strength,
                "Best_Model_Type": best_opt.model_family,
                "Specification": best_opt.order_str,
                "Trend": best_opt.trend,
                "AIC": round(best_opt.aic, 2),
                "AICc": round(best_opt.aicc, 2),
                "BIC": round(best_opt.bic, 2),
                "InSample_MAPE_Pct": best_opt.in_sample_metrics["MAPE_Pct"],
                "Holdout12_MAPE_Pct": best_opt.holdout_metrics["MAPE_Pct"],
                "LB_Lag12_p": best_opt.residual_diagnostics["LB_Lag12_p"],
                "White_Noise_Pass": best_opt.residual_diagnostics["White_Noise_Pass"],
                "Selection_Reason": sel_reason,
                "Last_Actual_2025_12": round(float(y_raw.iloc[-1]), 2),
                "Forecast_2035_12_h120": round(float(best_opt.forecast_df["Forecast"].iloc[119]), 2),
                "Forecast_2045_12_h240": round(float(best_opt.forecast_df["Forecast"].iloc[-1]), 2),
                "Lower95_h240": round(float(best_opt.forecast_df["Lower_95"].iloc[-1]), 2),
                "Upper95_h240": round(float(best_opt.forecast_df["Upper_95"].iloc[-1]), 2),
                "Recursive_Kalman_MaxDiff": f"{best_opt.forecast_meta['max_recursive_vs_kalman_diff']:.2e}",
            }
        )

        for fam, opt in options_dict.items():
            comparison_4opt_rows.append(
                {
                    "Exogenous": col,
                    "Model_Family": fam,
                    "Is_Seasonal": "SARIMA" in fam,
                    "Selected_Best": fam == best_opt.model_family,
                    "Specification": opt.order_str,
                    "Trend": opt.trend,
                    "AIC": round(opt.aic, 2),
                    "AICc": round(opt.aicc, 2),
                    "BIC": round(opt.bic, 2),
                    "InSample_MAPE_Pct": opt.in_sample_metrics["MAPE_Pct"],
                    "Holdout12_MAPE_Pct": opt.holdout_metrics["MAPE_Pct"],
                    "LB_Lag12_p": opt.residual_diagnostics["LB_Lag12_p"],
                    "White_Noise_Pass": opt.residual_diagnostics["White_Noise_Pass"],
                    "Forecast_2035_12": round(float(opt.forecast_df["Forecast"].iloc[119]), 2),
                    "Forecast_2045_12": round(float(opt.forecast_df["Forecast"].iloc[-1]), 2),
                    "Lower95_2045_12": round(float(opt.forecast_df["Lower_95"].iloc[-1]), 2),
                    "Upper95_2045_12": round(float(opt.forecast_df["Upper_95"].iloc[-1]), 2),
                }
            )

    return bundles, pd.DataFrame(summary_rows), pd.DataFrame(comparison_4opt_rows)
