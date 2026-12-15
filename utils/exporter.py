"""Export tables, CSV forecasts, seasonality summaries, and consolidated Excel workbook."""

from typing import Dict

import numpy as np
import pandas as pd

from utils.arimax_models import TargetModelSuite
from utils.config import (
    ACF_PACF_DIR,
    EDA_DIR,
    EXOG_COLS,
    EXOG_OUT_DIR,
    FORECASTS_OUT_DIR,
    SEASONALITY_DIR,
    STATIONARITY_DIR,
    SUMMARY_DIR,
    TARGET_COLS,
)
from utils.exog_forecaster import ExogModelBundle


def export_all_results(
    desc_stats_df: pd.DataFrame,
    exog_bundles: Dict[str, ExogModelBundle],
    exog_summary_df: pd.DataFrame,
    target_suites: Dict[str, TargetModelSuite],
    exog_4opt_df: pd.DataFrame = None,
) -> Dict[str, pd.DataFrame]:
    """Save all tabular outputs to CSV and a consolidated multi-sheet Excel report."""
    # 1. EDA descriptive stats
    desc_stats_df.to_csv(EDA_DIR / "descriptive_statistics.csv", index=False)

    # 2. Stationarity, Seasonality, and ACF/PACF reports
    stat_rows = []
    acf_rows = []
    seas_rows = []
    seas_all_rows = []
    for col in EXOG_COLS:
        b = exog_bundles[col]
        stat_rows.append({"Role": "Exogenous", **b.stationarity.to_dict()})
        acf_rows.append({"Role": "Exogenous", **b.acf_pacf.summary_dict()})
        seas_all_rows.append({"Role": "Exogenous", **b.seasonality.to_dict()})
    for col in TARGET_COLS:
        s = target_suites[col]
        stat_rows.append({"Role": "Target", **s.stationarity.to_dict()})
        acf_rows.append({"Role": "Target", **s.acf_pacf.summary_dict()})
        seas_rows.append(s.seasonality.to_dict())
        seas_all_rows.append({"Role": "Target", **s.seasonality.to_dict()})

    stationarity_df = pd.DataFrame(stat_rows)
    acf_pacf_df = pd.DataFrame(acf_rows)
    seasonality_df = pd.DataFrame(seas_rows)
    seasonality_all_df = pd.DataFrame(seas_all_rows)

    stationarity_df.to_csv(STATIONARITY_DIR / "stationarity_summary_all_15_series.csv", index=False)
    acf_pacf_df.to_csv(ACF_PACF_DIR / "acf_pacf_significant_lags.csv", index=False)
    seasonality_df.to_csv(SEASONALITY_DIR / "seasonality_identification_12_targets.csv", index=False)
    seasonality_all_df.to_csv(SEASONALITY_DIR / "seasonality_identification_all_15_series.csv", index=False)

    # 3. Exogenous summaries & 240-month forecasts
    exog_summary_df.to_csv(EXOG_OUT_DIR / "exogenous_models_summary.csv", index=False)
    if exog_4opt_df is not None:
        exog_4opt_df.to_csv(EXOG_OUT_DIR / "exogenous_models_4option_comparison.csv", index=False)
    exog_wide = {}
    for col in EXOG_COLS:
        fc = exog_bundles[col].forecast_df
        fc.to_csv(EXOG_OUT_DIR / f"forecast_{col}_240m.csv")
        exog_wide[f"{col}_Forecast"] = fc["Forecast"]
        exog_wide[f"{col}_Lower95"] = fc["Lower_95"]
        exog_wide[f"{col}_Upper95"] = fc["Upper_95"]
    exog_wide_df = pd.DataFrame(exog_wide)
    exog_wide_df.index.name = "Date"
    exog_wide_df.to_csv(EXOG_OUT_DIR / "exogenous_forecasts_240m_wide.csv")

    # 4. Target forecasts across ALL 4 families (Auto/Subset ARIMAX + Auto/Subset SARIMAX)
    auto_dir = FORECASTS_OUT_DIR / "auto_arimax"
    sub_dir = FORECASTS_OUT_DIR / "subset_arimax"
    auto_s_dir = FORECASTS_OUT_DIR / "auto_sarimax"
    sub_s_dir = FORECASTS_OUT_DIR / "subset_sarimax"
    for d_out in (auto_dir, sub_dir, auto_s_dir, sub_s_dir):
        d_out.mkdir(parents=True, exist_ok=True)

    rec_wide = {}
    auto_wide = {}
    sub_wide = {}
    auto_s_wide = {}
    sub_s_wide = {}
    comparison_rows = []
    detailed_rows = []

    for tgt in TARGET_COLS:
        s = target_suites[tgt]
        a = s.auto_arimax
        sub = s.subset_arimax
        as_m = s.auto_sarimax
        ss_m = s.subset_sarimax
        rec = s.get_recommended()

        a.forecast_df.to_csv(auto_dir / f"forecast_{tgt}_auto_arimax_240m.csv")
        sub.forecast_df.to_csv(sub_dir / f"forecast_{tgt}_subset_arimax_240m.csv")

        rec_wide[f"{tgt}_Forecast"] = rec.forecast_df["Forecast"]
        rec_wide[f"{tgt}_Lower95"] = rec.forecast_df["Lower_95"]
        rec_wide[f"{tgt}_Upper95"] = rec.forecast_df["Upper_95"]

        auto_wide[f"{tgt}_Forecast"] = a.forecast_df["Forecast"]
        auto_wide[f"{tgt}_Lower95"] = a.forecast_df["Lower_95"]
        auto_wide[f"{tgt}_Upper95"] = a.forecast_df["Upper_95"]

        sub_wide[f"{tgt}_Forecast"] = sub.forecast_df["Forecast"]
        sub_wide[f"{tgt}_Lower95"] = sub.forecast_df["Lower_95"]
        sub_wide[f"{tgt}_Upper95"] = sub.forecast_df["Upper_95"]

        if as_m is not None:
            as_m.forecast_df.to_csv(auto_s_dir / f"forecast_{tgt}_auto_sarimax_240m.csv")
            auto_s_wide[f"{tgt}_Forecast"] = as_m.forecast_df["Forecast"]
            auto_s_wide[f"{tgt}_Lower95"] = as_m.forecast_df["Lower_95"]
            auto_s_wide[f"{tgt}_Upper95"] = as_m.forecast_df["Upper_95"]

        if ss_m is not None:
            ss_m.forecast_df.to_csv(sub_s_dir / f"forecast_{tgt}_subset_sarimax_240m.csv")
            sub_s_wide[f"{tgt}_Forecast"] = ss_m.forecast_df["Forecast"]
            sub_s_wide[f"{tgt}_Lower95"] = ss_m.forecast_df["Lower_95"]
            sub_s_wide[f"{tgt}_Upper95"] = ss_m.forecast_df["Upper_95"]

        comparison_rows.append(
            {
                "Target": tgt,
                "Exogenous": s.exog_name,
                "BoxCox_Applied": s.stationarity.boxcox_applied,
                "BoxCox_Lambda": s.stationarity.boxcox_lambda,
                "Diff_d": s.stationarity.d,
                "Has_Seasonality": s.seasonality.has_seasonality,
                "STL_Seasonal_Strength": s.seasonality.stl_seasonal_strength,
                "Kruskal_p": s.seasonality.kruskal_p,
                "ACF_Lag12": s.seasonality.acf_lag12,
                "Sig_PACF_Lags": str(s.acf_pacf.sig_pacf_model),
                "Sig_ACF_Lags": str(s.acf_pacf.sig_acf_model),
                # Option 1: Auto-ARIMAX
                "Auto_ARIMAX_Order": a.order_str,
                "Auto_ARIMAX_AICc": a.aicc,
                "Auto_ARIMAX_Holdout12_MAPE_Pct": a.holdout_metrics["MAPE_Pct"],
                "Auto_ARIMAX_LB12_p": a.residual_diagnostics["LB_Lag12_p"],
                # Option 2: Subset-ARIMAX
                "Subset_ARIMAX_Order": sub.order_str,
                "Subset_ARIMAX_AICc": sub.aicc,
                "Subset_ARIMAX_Holdout12_MAPE_Pct": sub.holdout_metrics["MAPE_Pct"],
                "Subset_ARIMAX_LB12_p": sub.residual_diagnostics["LB_Lag12_p"],
                # Option 3: Auto-SARIMAX
                "Auto_SARIMAX_Order": as_m.order_str if as_m else "N/A (Non-Seasonal)",
                "Auto_SARIMAX_AICc": as_m.aicc if as_m else np.nan,
                "Auto_SARIMAX_Holdout12_MAPE_Pct": as_m.holdout_metrics["MAPE_Pct"] if as_m else np.nan,
                "Auto_SARIMAX_LB12_p": as_m.residual_diagnostics["LB_Lag12_p"] if as_m else np.nan,
                # Option 4: Subset-SARIMAX
                "Subset_SARIMAX_Order": ss_m.order_str if ss_m else "N/A (Non-Seasonal)",
                "Subset_SARIMAX_AICc": ss_m.aicc if ss_m else np.nan,
                "Subset_SARIMAX_Holdout12_MAPE_Pct": ss_m.holdout_metrics["MAPE_Pct"] if ss_m else np.nan,
                "Subset_SARIMAX_LB12_p": ss_m.residual_diagnostics["LB_Lag12_p"] if ss_m else np.nan,
                # Overall Best Model
                "Best_Model_Family": s.recommended_family,
                "Best_Model_Order": rec.order_str,
                "Best_Model_AICc": rec.aicc,
                "Best_Model_Holdout12_MAPE_Pct": rec.holdout_metrics["MAPE_Pct"],
                "Selection_Reason": s.recommendation_reason,
                "Best_Forecast_2035_12": round(float(rec.forecast_df["Forecast"].iloc[119]), 2),
                "Best_Forecast_2045_12": round(float(rec.forecast_df["Forecast"].iloc[-1]), 2),
                "Best_Lower95_2045_12": round(float(rec.forecast_df["Lower_95"].iloc[-1]), 2),
                "Best_Upper95_2045_12": round(float(rec.forecast_df["Upper_95"].iloc[-1]), 2),
            }
        )

        for opt in s.all_options():
            detailed_rows.append(
                {
                    "Target": tgt,
                    "Exogenous": s.exog_name,
                    "Model_Family": opt.model_family,
                    "Is_Seasonal_Model": "SARIMAX" in opt.model_family,
                    "Recommended_Best": opt.model_family == s.recommended_family,
                    "Order": opt.order_str,
                    "Trend": opt.trend,
                    "BoxCox_Applied": s.stationarity.boxcox_applied,
                    "BoxCox_Lambda": s.stationarity.boxcox_lambda,
                    "Exog_Log_Scaled": s.exog_scaler["use_log_exog"],
                    "Exog_Beta_Scaled": opt.exog_coef_scaled,
                    "Exog_p_value": opt.exog_pvalue,
                    "AIC": opt.aic,
                    "AICc": opt.aicc,
                    "BIC": opt.bic,
                    "InSample_RMSE": opt.in_sample_metrics["RMSE"],
                    "InSample_MAE": opt.in_sample_metrics["MAE"],
                    "InSample_MAPE_Pct": opt.in_sample_metrics["MAPE_Pct"],
                    "Holdout12_RMSE": opt.holdout_metrics["RMSE"],
                    "Holdout12_MAE": opt.holdout_metrics["MAE"],
                    "Holdout12_MAPE_Pct": opt.holdout_metrics["MAPE_Pct"],
                    "LB_Lag12_p": opt.residual_diagnostics["LB_Lag12_p"],
                    "White_Noise_Pass": opt.residual_diagnostics["White_Noise_Pass"],
                    "Shapiro_p": opt.residual_diagnostics["Shapiro_p"],
                    "JB_p": opt.residual_diagnostics["JB_p"],
                    "ARCH_LM_p": opt.residual_diagnostics["ARCH_LM_p"],
                    "Durbin_Watson": opt.residual_diagnostics["Durbin_Watson"],
                    "Last_Actual_2025_12": round(float(s.y_raw.iloc[-1]), 2),
                    "Forecast_h1_2026_01": round(float(opt.forecast_df["Forecast"].iloc[0]), 2),
                    "Forecast_h120_2035_12": round(float(opt.forecast_df["Forecast"].iloc[119]), 2),
                    "Forecast_h240_2045_12": round(float(opt.forecast_df["Forecast"].iloc[-1]), 2),
                    "Lower95_h240": round(float(opt.forecast_df["Lower_95"].iloc[-1]), 2),
                    "Upper95_h240": round(float(opt.forecast_df["Upper_95"].iloc[-1]), 2),
                    "Recursive_Kalman_MaxDiff": f"{opt.forecast_meta['max_recursive_vs_kalman_diff']:.2e}",
                }
            )

    rec_wide_df = pd.DataFrame(rec_wide)
    rec_wide_df.index.name = "Date"
    rec_wide_df.to_csv(FORECASTS_OUT_DIR / "recommended_forecasts_240m_wide.csv")

    auto_wide_df = pd.DataFrame(auto_wide)
    auto_wide_df.index.name = "Date"
    auto_wide_df.to_csv(FORECASTS_OUT_DIR / "auto_arimax_forecasts_240m_wide.csv")

    sub_wide_df = pd.DataFrame(sub_wide)
    sub_wide_df.index.name = "Date"
    sub_wide_df.to_csv(FORECASTS_OUT_DIR / "subset_arimax_forecasts_240m_wide.csv")

    auto_s_wide_df = pd.DataFrame(auto_s_wide)
    auto_s_wide_df.index.name = "Date"
    auto_s_wide_df.to_csv(FORECASTS_OUT_DIR / "auto_sarimax_forecasts_240m_wide.csv")

    sub_s_wide_df = pd.DataFrame(sub_s_wide)
    sub_s_wide_df.index.name = "Date"
    sub_s_wide_df.to_csv(FORECASTS_OUT_DIR / "subset_sarimax_forecasts_240m_wide.csv")

    comparison_df = pd.DataFrame(comparison_rows)
    detailed_df = pd.DataFrame(detailed_rows)
    comparison_df.to_csv(SUMMARY_DIR / "arimax_models_comparison.csv", index=False)
    detailed_df.to_csv(SUMMARY_DIR / "arimax_models_detailed_diagnostics.csv", index=False)

    # 5. Consolidated Multi-Sheet Excel Workbook
    excel_path = SUMMARY_DIR / "arimax_forecast_report.xlsx"
    with pd.ExcelWriter(excel_path, engine="openpyxl") as writer:
        comparison_df.to_excel(writer, sheet_name="Model_Comparison_4Opt", index=False)
        detailed_df.to_excel(writer, sheet_name="Detailed_Diagnostics", index=False)
        seasonality_all_df.to_excel(writer, sheet_name="Seasonality_All_15", index=False)
        stationarity_df.to_excel(writer, sheet_name="Stationarity_Tests", index=False)
        acf_pacf_df.to_excel(writer, sheet_name="ACF_PACF_Lags", index=False)
        exog_summary_df.to_excel(writer, sheet_name="Exogenous_Best", index=False)
        if exog_4opt_df is not None:
            exog_4opt_df.to_excel(writer, sheet_name="Exogenous_4Opt_Comp", index=False)
        exog_wide_df.reset_index().to_excel(writer, sheet_name="Exog_Forecast_240m", index=False)
        rec_wide_df.reset_index().to_excel(writer, sheet_name="Best_Forecast_240m", index=False)
        auto_wide_df.reset_index().to_excel(writer, sheet_name="Auto_ARIMAX_240m", index=False)
        sub_wide_df.reset_index().to_excel(writer, sheet_name="Subset_ARIMAX_240m", index=False)
        auto_s_wide_df.reset_index().to_excel(writer, sheet_name="Auto_SARIMAX_240m", index=False)
        sub_s_wide_df.reset_index().to_excel(writer, sheet_name="Subset_SARIMAX_240m", index=False)
        desc_stats_df.to_excel(writer, sheet_name="Descriptive_Stats", index=False)

    return {
        "stationarity": stationarity_df,
        "seasonality": seasonality_df,
        "acf_pacf": acf_pacf_df,
        "comparison": comparison_df,
        "detailed": detailed_df,
        "rec_wide": rec_wide_df,
    }
