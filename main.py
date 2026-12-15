"""Main entry point for modular ARIMAX & SARIMAX modeling and 240-horizon recursive forecasting.

Pipeline stages:
1. Load & clean monthly container throughput and regional PDRB dataset.
2. Generate exploratory plots and descriptive statistics.
3. Diagnose variance (Box-Cox), mean (differencing), and seasonality (STL/KW/ACF12/OCSB),
   plot ACF/PACF, fit all 4 options (Auto-ARIMA, Subset-ARIMA, Auto-SARIMA, Subset-SARIMA),
   select the best exogenous model, and recursively forecast all 3 PDRB variables for 240 months.
4. For each of the 12 target series:
   a. Diagnose variance (Levene/BP + Guerrero Box-Cox) & mean (ADF/KPSS + diff).
   b. Formally identify seasonality (STL F_S, Kruskal-Wallis, ACF/PACF lag 12/24, OCSB/CH).
   c. Plot ACF & PACF of stationary series to identify statistically significant lags.
   d. Fit Non-Seasonal Option 1: Auto-ARIMAX & Option 2: Subset-ARIMAX.
   e. If seasonality is identified, ALSO fit Seasonal Option 3: Auto-SARIMAX &
      Option 4: Subset-SARIMAX without removing existing non-seasonal models.
   f. Perform 12-month chronological holdout backtest & residual diagnostics.
   g. Execute 240-step recursive forecasting with 95% CI & inverse Box-Cox transform.
   h. Select the overall best model per target, save models in `models/`, and
      export all plots, CSVs, and Excel workbook to `output/`.
"""

import argparse
import time
import warnings

from utils.arimax_models import (
    fit_target_arimax_suite,
    reload_and_reforecast_target_suite,
)
from utils.config import (
    EXOG_COLS,
    FORECAST_HORIZON,
    TARGET_COLS,
    TARGET_EXOG_MAP,
    ensure_directories,
)
from utils.data_loader import compute_descriptive_stats, load_dataset
from utils.exog_forecaster import model_and_forecast_exogenous
from utils.exporter import export_all_results
from utils.plotting import (
    plot_acf_pacf,
    plot_eda_overview,
    plot_exog_forecasts,
    plot_master_forecast_dashboard,
    plot_model_comparison_summary,
    plot_residual_diagnostics,
    plot_seasonality_diagnostics,
    plot_seasonality_summary,
    plot_stationarity_diagnostics,
    plot_target_forecast_comparison,
)


def run_pipeline(refresh_from_exog: bool = False) -> None:
    """Execute the complete end-to-end ARIMAX & SARIMAX forecasting pipeline."""
    t0 = time.time()
    warnings.filterwarnings("ignore")
    ensure_directories()

    print("=" * 92)
    print("ARIMAX & SARIMAX MODELING + 240-HORIZON RECURSIVE FORECASTING PIPELINE (EXOG + 12 TARGETS)")
    if refresh_from_exog:
        print("(Mode: full 4-option seasonal+nonseasonal PDRB modeling + refresh all 46 target forecasts)")
    print("=" * 92)

    # 1. Load & Explore Data
    print("\n[1/5] Loading and cleaning dataset...")
    df = load_dataset()
    desc_stats = compute_descriptive_stats(df)
    if not refresh_from_exog:
        plot_eda_overview(df)
    print(
        f"      Loaded {len(df)} monthly observations "
        f"({df.index.min().strftime('%Y-%m')} to {df.index.max().strftime('%Y-%m')}) "
        f"with {len(TARGET_COLS)} targets and {len(EXOG_COLS)} exogenous PDRB variables."
    )

    # 2. Exogenous Modeling (4 options: Auto/Subset ARIMA + Auto/Subset SARIMA) & 240-Step Forecast
    print(f"\n[2/5] Modeling 3 exogenous PDRB variables (Non-Seasonal + Seasonal, {FORECAST_HORIZON} steps recursively)...")
    exog_bundles, exog_summary, exog_4opt = model_and_forecast_exogenous(
        df=df, exog_cols=EXOG_COLS, horizon=FORECAST_HORIZON
    )
    for col in EXOG_COLS:
        b = exog_bundles[col]
        plot_seasonality_diagnostics(b.seasonality, b.stl_res, b.y_var_stable)
        if not refresh_from_exog:
            plot_stationarity_diagnostics(b.stationarity, b.y_raw, b.y_var_stable, b.y_stationary)
            plot_acf_pacf(
                b.acf_pacf, d=b.stationarity.d,
                bc_applied=b.stationarity.boxcox_applied, lam=b.stationarity.boxcox_lambda,
            )
        opt_summary = " | ".join(
            f"{fam}: {opt.order_str} (AICc={opt.aicc:.1f}, MAPE={opt.holdout_metrics['MAPE_Pct']:.2f}%)"
            for fam, opt in b.options.items()
        )
        print(f"      - {col} [Seas={b.seasonality.has_seasonality}, Fs={b.seasonality.stl_seasonal_strength:.2f}]")
        print(f"        Options : {opt_summary}")
        print(
            f"        BEST    : {b.selected_model_type} {b.order_str} (tr='{b.trend}') | "
            f"AICc={b.aicc:.2f} | Holdout12 MAPE={b.holdout_metrics['MAPE_Pct']:.2f}% | "
            f"LB12 p={b.residual_diagnostics['LB_Lag12_p']:.3f} | "
            f"2035-12={b.forecast_df['Forecast'].iloc[119]:,.1f} | 2045-12={b.forecast_df['Forecast'].iloc[-1]:,.1f}"
        )
    plot_exog_forecasts(exog_bundles)

    # 3. Target Modeling / Forecast Propagation (all 12 targets x up to 4 options)
    print(f"\n[3/5] Processing all 12 target suites with updated exogenous PDRB 240-step forecasts...")
    target_suites = {}
    for idx, tgt in enumerate(TARGET_COLS, start=1):
        ex_name = TARGET_EXOG_MAP[tgt]
        if refresh_from_exog:
            suite = reload_and_reforecast_target_suite(
                target_series=df[tgt],
                exog_bundle=exog_bundles[ex_name],
                horizon=FORECAST_HORIZON,
            )
        else:
            suite = fit_target_arimax_suite(
                target_series=df[tgt],
                exog_bundle=exog_bundles[ex_name],
                horizon=FORECAST_HORIZON,
            )
            plot_stationarity_diagnostics(
                suite.stationarity, suite.y_raw, suite.y_var_stable, suite.y_stationary
            )
            plot_seasonality_diagnostics(suite.seasonality, suite.stl_res, suite.y_var_stable)
            plot_acf_pacf(
                suite.acf_pacf, d=suite.stationarity.d,
                bc_applied=suite.stationarity.boxcox_applied, lam=suite.stationarity.boxcox_lambda,
            )
            for opt in suite.all_options():
                plot_residual_diagnostics(opt, d=suite.stationarity.d)

        target_suites[tgt] = suite
        plot_target_forecast_comparison(suite)

        rec = suite.get_recommended()
        print(
            f"      [{idx:02d}/12] {tgt:<8} | BEST: {rec.model_family:<14} {rec.order_str:<28} | "
            f"2035-12={rec.forecast_df['Forecast'].iloc[119]:>10,.1f} | "
            f"2045-12={rec.forecast_df['Forecast'].iloc[-1]:>10,.1f} "
            f"(CI: {rec.forecast_df['Lower_95'].iloc[-1]:,.0f} .. {rec.forecast_df['Upper_95'].iloc[-1]:,.0f})"
        )

    # 4. Export Tables, CSVs & Consolidated Excel Workbook
    print("\n[4/5] Exporting CSV tables, 240-month forecasts (exog + 4 target options), and Excel report...")
    exported = export_all_results(
        desc_stats_df=desc_stats,
        exog_bundles=exog_bundles,
        exog_summary_df=exog_summary,
        target_suites=target_suites,
        exog_4opt_df=exog_4opt,
    )

    # 5. Generate Master Dashboard, Seasonality Summary & 4-Option Comparison Charts
    print("\n[5/5] Generating seasonality summary, master dashboard, and 4-option comparison plots...")
    plot_seasonality_summary(exported["seasonality"])
    plot_master_forecast_dashboard(target_suites)
    plot_model_comparison_summary(exported["comparison"])

    elapsed = time.time() - t0
    print("\n" + "=" * 92)
    print(f"PIPELINE COMPLETED SUCCESSFULLY IN {elapsed:.1f} SECONDS!")
    print("Outputs saved to: output/")
    print("Models saved to : models/ (exogenous, auto_arimax, subset_arimax, auto_sarimax, subset_sarimax)")
    print("=" * 92)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="ARIMAX & SARIMAX 240-Horizon Forecasting Pipeline")
    parser.add_argument(
        "--refresh-from-exog",
        action="store_true",
        help="Fit all 4 seasonal/non-seasonal exogenous PDRB models and propagate updated 240m forecasts to saved target models.",
    )
    args = parser.parse_args()
    run_pipeline(refresh_from_exog=args.refresh_from_exog)
