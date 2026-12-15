"""240-step recursive forecasting engine with 95% confidence intervals & inverse Box-Cox."""

from typing import Dict, Optional, Tuple
import warnings

import numpy as np
import pandas as pd
from scipy import stats

from utils.config import ALPHA
from utils.data_loader import build_future_index
from utils.stationarity import inverse_boxcox


def recursive_forecast_sarimax(
    fitted_res,
    horizon: int,
    last_date: pd.Timestamp,
    boxcox_lambda: float = 1.0,
    boxcox_applied: bool = False,
    y_scale: float = 1.0,
    exog_future_scaled: Optional[pd.DataFrame] = None,
    exog_var_scaled: Optional[np.ndarray] = None,
    alpha: float = ALPHA,
    clip_nonnegative: bool = True,
) -> Tuple[pd.DataFrame, Dict]:
    """Perform h-step-ahead recursive forecasting with 95% confidence intervals.

    Methodology:
    1. Explicit step-by-step recursive loop (t = 1..horizon): at each step,
       predict 1 step ahead using the current Kalman state and future exogenous
       value, then extend the state-space filter by 1 step (`extend()`) with
       the predicted value so step t+1 conditions recursively on y_hat_t.
    2. Cross-check recursive point predictions against analytical multi-step
       Kalman recursion (`get_forecast`) to verify numerical equivalence.
    3. Compute exact horizon-growing multi-step forecast error variance from
       the infinite-MA Kalman recursion (avoiding non-widening 1-step CIs).
    4. When exogenous forecast variance (`exog_var_scaled`) is supplied,
       propagate exogenous uncertainty via Law of Total Variance:
           Var_total(h) = Var(Y_h | X_hat) + beta_X^2 * Var(X_hat_h)
       while also recording conditional 95% CI columns for full transparency.
    5. Rescale by `y_scale` back to variance-stabilized space, then apply exact
       monotonic inverse Box-Cox transformation to return forecasts and 95% CIs
       on the original data scale.
    """
    future_index = build_future_index(last_date, horizon)
    z_crit = float(stats.norm.ppf(1.0 - alpha / 2.0))

    # --- 1. Explicit Step-by-Step Recursive Forecasting (via O(1) extend) ---
    recursive_preds_s = np.empty(horizon, dtype=float)
    state_res = fitted_res
    endog_name = getattr(fitted_res.model.data.orig_endog, "name", None)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for h in range(horizon):
            dt = future_index[h]
            dt_idx = pd.DatetimeIndex([dt], freq="MS")
            if exog_future_scaled is not None:
                ex_step = exog_future_scaled.iloc[[h]].copy()
                ex_step.index = dt_idx
                step_fc = state_res.get_forecast(steps=1, exog=ex_step)
                y_hat_s = float(step_fc.predicted_mean.iloc[0])
                recursive_preds_s[h] = y_hat_s
                new_y = pd.Series([y_hat_s], index=dt_idx, name=endog_name)
                state_res = state_res.extend(endog=new_y, exog=ex_step)
            else:
                step_fc = state_res.get_forecast(steps=1)
                y_hat_s = float(step_fc.predicted_mean.iloc[0])
                recursive_preds_s[h] = y_hat_s
                new_y = pd.Series([y_hat_s], index=dt_idx, name=endog_name)
                state_res = state_res.extend(endog=new_y)

        # --- 2. Analytical Multi-Step Kalman Recursion for Exact Horizon Variance ---
        if exog_future_scaled is not None:
            ex_all = exog_future_scaled.copy()
            ex_all.index = future_index
            multi_fc = fitted_res.get_forecast(steps=horizon, exog=ex_all)
        else:
            multi_fc = fitted_res.get_forecast(steps=horizon)

        kalman_preds_s = np.asarray(multi_fc.predicted_mean.values, dtype=float)
        cond_var_s = np.asarray(multi_fc.var_pred_mean.values, dtype=float)
        cond_var_s = np.maximum(cond_var_s, 1e-12)

    # Rescale back to variance-stabilized space (Box-Cox or original scale)
    recursive_preds_t = recursive_preds_s * y_scale
    kalman_preds_t = kalman_preds_s * y_scale
    cond_var_t = cond_var_s * (y_scale ** 2)
    max_diff = float(np.max(np.abs(recursive_preds_t - kalman_preds_t)))

    # --- 3. Propagate Exogenous Forecast Uncertainty (if ARIMAX) ---
    exog_beta_t = 0.0
    exog_var_propagated = False
    total_var_t = cond_var_t.copy()

    if exog_future_scaled is not None and exog_var_scaled is not None:
        exog_col_name = exog_future_scaled.columns[0]
        if exog_col_name in fitted_res.params.index:
            exog_beta_t = float(fitted_res.params[exog_col_name]) * y_scale
            ex_var_arr = np.asarray(exog_var_scaled, dtype=float)
            total_var_t = cond_var_t + (exog_beta_t ** 2) * np.maximum(ex_var_arr, 0.0)
            exog_var_propagated = True

    cond_se_t = np.sqrt(cond_var_t)
    total_se_t = np.sqrt(total_var_t)

    # 95% CI in variance-stabilized space
    lower_t = recursive_preds_t - z_crit * total_se_t
    upper_t = recursive_preds_t + z_crit * total_se_t
    cond_lower_t = recursive_preds_t - z_crit * cond_se_t
    cond_upper_t = recursive_preds_t + z_crit * cond_se_t

    # --- 4. Exact Inverse Box-Cox Transformation to Original Scale ---
    point_orig = inverse_boxcox(recursive_preds_t, boxcox_lambda, boxcox_applied)
    lower_orig = inverse_boxcox(lower_t, boxcox_lambda, boxcox_applied)
    upper_orig = inverse_boxcox(upper_t, boxcox_lambda, boxcox_applied)
    cond_lower_orig = inverse_boxcox(cond_lower_t, boxcox_lambda, boxcox_applied)
    cond_upper_orig = inverse_boxcox(cond_upper_t, boxcox_lambda, boxcox_applied)

    if clip_nonnegative and not boxcox_applied:
        point_orig = np.maximum(point_orig, 0.0)
        lower_orig = np.maximum(lower_orig, 0.0)
        cond_lower_orig = np.maximum(cond_lower_orig, 0.0)

    fc_df = pd.DataFrame(
        {
            "Horizon": np.arange(1, horizon + 1, dtype=int),
            "Forecast": point_orig,
            "Lower_95": lower_orig,
            "Upper_95": upper_orig,
            "Cond_Lower_95": cond_lower_orig,
            "Cond_Upper_95": cond_upper_orig,
            "Forecast_Transformed": recursive_preds_t,
            "SE_Transformed": total_se_t,
            "Var_Transformed": total_var_t,
        },
        index=future_index,
    )
    fc_df.index.name = "Date"

    meta = {
        "max_recursive_vs_kalman_diff": max_diff,
        "exog_beta_transformed_per_sd": exog_beta_t,
        "exog_var_propagated": exog_var_propagated,
        "boxcox_applied": boxcox_applied,
        "boxcox_lambda": boxcox_lambda,
        "y_scale": y_scale,
    }
    return fc_df, meta
