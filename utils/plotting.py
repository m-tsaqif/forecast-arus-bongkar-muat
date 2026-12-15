"""Publication-grade visualization suite for ARIMAX & SARIMAX diagnostics and 240-step forecasts."""

from typing import Dict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.tsa.stattools import acf

from utils.arimax_models import ArimaxFitResult, TargetModelSuite
from utils.config import (
    ACF_PACF_DIR,
    DIAGNOSTICS_DIR,
    EDA_DIR,
    EXOG_COLS,
    EXOG_OUT_DIR,
    FORECASTS_OUT_DIR,
    SEASONALITY_DIR,
    STATIONARITY_DIR,
    SUMMARY_DIR,
    TARGET_COLS,
    TARGET_EXOG_MAP,
)
from utils.diagnostics import AcfPacfResult
from utils.exog_forecaster import ExogModelBundle
from utils.seasonality import SeasonalityReport
from utils.stationarity import StationarityReport

# Global clean publication theme
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.5,
        "axes.edgecolor": "#CCCCCC",
        "axes.linewidth": 0.8,
        "grid.color": "#E5E7EB",
        "grid.linestyle": "--",
        "grid.linewidth": 0.6,
        "legend.frameon": True,
        "legend.facecolor": "white",
        "legend.edgecolor": "#DDDDDD",
        "figure.facecolor": "white",
        "savefig.dpi": 180,
        "savefig.bbox": "tight",
    }
)

COLORS = {
    "actual": "#1F2937",
    "Auto-ARIMAX": "#2563EB",
    "Auto-ARIMAX_ci": "#BFDBFE",
    "Subset-ARIMAX": "#0F766E",
    "Subset-ARIMAX_ci": "#99F6E4",
    "Auto-SARIMAX": "#7C3AED",
    "Auto-SARIMAX_ci": "#DDD6FE",
    "Subset-SARIMAX": "#C2410C",
    "Subset-SARIMAX_ci": "#FED7AA",
    "exog": "#7C3AED",
    "exog_ci": "#DDD6FE",
    "sig": "#DC2626",
    "nonsig": "#64748B",
}


def _fmt_thousands(x, _pos):
    if abs(x) >= 1e6:
        return f"{x/1e6:.1f}M"
    if abs(x) >= 1e3:
        return f"{x/1e3:.0f}k"
    return f"{x:.0f}"


def plot_eda_overview(df: pd.DataFrame) -> None:
    """Plot historical overview of all 12 targets and 3 exogenous series."""
    fig, axes = plt.subplots(3, 4, figsize=(18, 10.5), sharex=True)
    group_colors = ["#1D4ED8", "#0F766E", "#B45309"]
    for idx, col in enumerate(TARGET_COLS):
        r, c = divmod(idx, 4)
        ax = axes[r, c]
        s = df[col]
        ax.plot(s.index, s.values, color=group_colors[r], lw=1.8, label="Actual")
        x_num = np.arange(len(s))
        coef = np.polyfit(x_num, s.values, 1)
        ax.plot(s.index, np.polyval(coef, x_num), color="#DC2626", ls="--", lw=1.1, alpha=0.8)
        cagr = ((s.iloc[-1] / s.iloc[0]) ** (12.0 / (len(s) - 1)) - 1.0) * 100.0
        ax.set_title(f"{col}  (Exog: {TARGET_EXOG_MAP[col]})")
        ax.text(
            0.03, 0.90, f"CAGR: {cagr:+.1f}%/yr", transform=ax.transAxes, fontsize=8.5,
            bbox=dict(boxstyle="round,pad=0.25", fc="#F9FAFB", ec="#D1D5DB"),
        )
        ax.yaxis.set_major_formatter(mticker.FuncFormatter(_fmt_thousands))
        ax.grid(True)
    fig.suptitle(
        "Historical Monthly Container Throughput (2021-01 to 2025-12) — 12 Target Series",
        fontsize=14, fontweight="bold", y=1.01,
    )
    plt.tight_layout()
    fig.savefig(EDA_DIR / "eda_targets_overview.png")
    plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    for ax, col in zip(axes, EXOG_COLS):
        s = df[col]
        cagr = ((s.iloc[-1] / s.iloc[0]) ** (12.0 / (len(s) - 1)) - 1.0) * 100.0
        ax.plot(s.index, s.values, color=COLORS["exog"], lw=2.0, marker="o", ms=2.5)
        ax.fill_between(s.index, s.min() * 0.95, s.values, color=COLORS["exog_ci"], alpha=0.25)
        ax.set_title(f"{col}  (CAGR: {cagr:+.2f}%/yr)")
        ax.set_ylabel("PDRB Value")
        ax.yaxis.set_major_formatter(mticker.FuncFormatter(_fmt_thousands))
        ax.grid(True)
    fig.suptitle(
        "Historical Monthly Regional PDRB Exogenous Variables (2021-01 to 2025-12)",
        fontsize=13, fontweight="bold", y=1.03,
    )
    plt.tight_layout()
    fig.savefig(EDA_DIR / "eda_exogenous_overview.png")
    plt.close(fig)

    corrs = []
    for tgt, ex in TARGET_EXOG_MAP.items():
        r_lvl, p_lvl = stats.pearsonr(df[tgt], df[ex])
        corrs.append({"Target": tgt, "Exog": ex, "r": r_lvl, "p": p_lvl})
    cdf = pd.DataFrame(corrs)
    fig, ax = plt.subplots(figsize=(10, 5.2))
    bar_colors = [
        "#1D4ED8" if ex == "PDRB-TE" else ("#0F766E" if ex == "PDRB-TPE" else "#B45309")
        for ex in cdf["Exog"]
    ]
    bars = ax.barh(cdf["Target"], cdf["r"], color=bar_colors, edgecolor="white", height=0.68)
    ax.invert_yaxis()
    ax.set_xlim(0, 1.0)
    ax.set_xlabel("Pearson Correlation (r) with Paired PDRB Exogenous Variable")
    ax.set_title("Historical Level Correlation Between Target Throughput and Regional PDRB")
    ax.grid(True, axis="x")
    for bar, row in zip(bars, cdf.itertuples()):
        ax.text(row.r + 0.015, bar.get_y() + bar.get_height() / 2, f"r = {row.r:.3f} ({row.Exog})", va="center", fontsize=8.5)
    plt.tight_layout()
    fig.savefig(EDA_DIR / "eda_target_exog_correlation.png")
    plt.close(fig)


def plot_stationarity_diagnostics(
    report: StationarityReport,
    y_raw: pd.Series,
    y_var_stable: pd.Series,
    y_stationary: pd.Series,
) -> None:
    """Plot 3-panel before/after variance (Box-Cox) & mean (differencing) stationarity."""
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.2))
    name = report.series_name

    axes[0].plot(y_raw.index, y_raw.values, color=COLORS["actual"], lw=1.6)
    axes[0].set_title(f"{name}: Raw Series")
    axes[0].text(
        0.03, 0.84,
        f"Levene p={report.levene_p_raw:.4f}\nBP p={report.bp_p_raw:.4f}\n"
        f"Var Stat: {'YES' if report.is_variance_stationary_raw else 'NO -> Box-Cox'}",
        transform=axes[0].transAxes, fontsize=8,
        bbox=dict(boxstyle="round,pad=0.3", fc="#FFFBEB", ec="#F59E0B"),
    )
    axes[0].yaxis.set_major_formatter(mticker.FuncFormatter(_fmt_thousands))
    axes[0].grid(True)

    bc_label = (
        f"Box-Cox (lambda={report.boxcox_lambda:.2f})"
        if report.boxcox_applied
        else "Unchanged (lambda=1.00)"
    )
    axes[1].plot(y_var_stable.index, y_var_stable.values, color=COLORS["Auto-ARIMAX"], lw=1.6)
    axes[1].set_title(f"Variance-Stabilized: {bc_label}")
    axes[1].text(
        0.03, 0.80,
        f"Post-BC Levene p={report.levene_p_post_bc:.4f}\nPost-BC BP p={report.bp_p_post_bc:.4f}\n"
        f"ADF(d=0) p={report.adf_p_d0:.4f}\nKPSS(d=0) p={report.kpss_p_d0:.4f}",
        transform=axes[1].transAxes, fontsize=8,
        bbox=dict(boxstyle="round,pad=0.3", fc="#EFF6FF", ec="#3B82F6"),
    )
    axes[1].grid(True)

    axes[2].plot(y_stationary.index, y_stationary.values, color=COLORS["Subset-ARIMAX"], lw=1.5)
    axes[2].axhline(y_stationary.mean(), color="#DC2626", ls="--", lw=1.0)
    axes[2].set_title(f"Stationary Series (d = {report.d})")
    axes[2].text(
        0.03, 0.82,
        f"ADF(d={report.d}) p={report.adf_p_final:.4f}\nKPSS(d={report.d}) p={report.kpss_p_final:.4f}\n"
        f"Mean Stat: {'PASS' if report.is_mean_stationary_final else 'CHECK'}",
        transform=axes[2].transAxes, fontsize=8,
        bbox=dict(boxstyle="round,pad=0.3", fc="#ECFDF5", ec="#10B981"),
    )
    axes[2].grid(True)

    fig.suptitle(f"Stationarity Diagnosis & Transformation — {name}", fontsize=12.5, fontweight="bold", y=1.03)
    plt.tight_layout()
    fig.savefig(STATIONARITY_DIR / f"stationarity_{name}.png")
    plt.close(fig)


def plot_seasonality_diagnostics(
    seas_rep: SeasonalityReport,
    stl_res,
    y_var_stable: pd.Series,
) -> None:
    """Plot STL seasonal component & monthly calendar boxplot with 4-criterion test box."""
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 4.5))
    name = seas_rep.series_name

    # Panel 1: STL Seasonal component over time
    axes[0].plot(stl_res.seasonal.index, stl_res.seasonal.values, color=COLORS["Auto-SARIMAX"], lw=1.8)
    axes[0].axhline(0, color="#111827", lw=0.8, ls="--")
    axes[0].set_title(f"{name}: STL Seasonal Component (m=12)")
    axes[0].set_ylabel("Seasonal Effect (Variance-Stabilized Scale)")
    axes[0].grid(True)
    badge_bg = "#ECFDF5" if seas_rep.has_seasonality else "#FEF2F2"
    badge_ec = "#10B981" if seas_rep.has_seasonality else "#EF4444"
    axes[0].text(
        0.02, 0.04,
        f"Decision: {'SEASONAL (m=12)' if seas_rep.has_seasonality else 'NON-SEASONAL'}\n"
        f"STL Strength F_S = {seas_rep.stl_seasonal_strength:.3f}\n"
        f"Kruskal-Wallis p = {seas_rep.kruskal_p:.4f}\n"
        f"ACF(12) = {seas_rep.acf_lag12:+.3f} (crit=+/-{seas_rep.crit_95:.3f})\n"
        f"OCSB D={seas_rep.ocsb_D}, CH D={seas_rep.ch_D}",
        transform=axes[0].transAxes, fontsize=8.0,
        bbox=dict(boxstyle="round,pad=0.32", fc=badge_bg, ec=badge_ec, alpha=0.92),
    )

    # Panel 2: Monthly seasonal profile (detrended boxplot across Jan..Dec)
    detr = y_var_stable - stl_res.trend
    month_data = [detr[detr.index.month == m].values for m in range(1, 13)]
    bp = axes[1].boxplot(month_data, patch_artist=True, tick_labels=["Jan","Feb","Mar","Apr","May","Jun","Jul","Aug","Sep","Oct","Nov","Dec"])
    for box in bp["boxes"]:
        box.set_facecolor("#DDD6FE" if seas_rep.has_seasonality else "#E5E7EB")
        box.set_edgecolor("#5B21B6" if seas_rep.has_seasonality else "#4B5563")
    axes[1].axhline(0, color="#DC2626", ls="--", lw=0.9)
    axes[1].set_title(f"{name}: Detrended Monthly Profile (Calendar-Month Effect)")
    axes[1].set_xlabel("Calendar Month")
    axes[1].set_ylabel("Detrended Deviation")
    axes[1].grid(True, axis="y")

    fig.suptitle(
        f"Seasonality Identification — {name} ({seas_rep.seasonality_strength_label})",
        fontsize=12.5, fontweight="bold", y=1.02,
    )
    plt.tight_layout()
    fig.savefig(SEASONALITY_DIR / f"seasonality_{name}.png")
    plt.close(fig)


def plot_seasonality_summary(seasonality_df: pd.DataFrame) -> None:
    """Plot summary chart of STL Seasonal Strength and ACF(12) across all 12 targets."""
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.2))
    y_pos = np.arange(len(seasonality_df))
    cols_bar = [
        COLORS["Auto-SARIMAX"] if flag else "#9CA3AF"
        for flag in seasonality_df["has_seasonality"]
    ]

    # 1. STL Seasonal Strength
    axes[0].barh(y_pos, seasonality_df["stl_seasonal_strength"], color=cols_bar, height=0.65)
    axes[0].axvline(0.60, color="#DC2626", ls="--", lw=1.1, label="Strong Seasonality (F_S=0.60)")
    axes[0].set_yticks(y_pos)
    axes[0].set_yticklabels(seasonality_df["series_name"])
    axes[0].invert_yaxis()
    axes[0].set_xlim(0, 1.05)
    axes[0].set_xlabel("STL Seasonal Strength (F_S)")
    axes[0].set_title("STL Seasonal Strength Across 12 Targets")
    axes[0].grid(True, axis="x")
    axes[0].legend(loc="lower right", fontsize=8)
    for i, r in enumerate(seasonality_df.itertuples()):
        lbl = f"{r.stl_seasonal_strength:.2f} (KW p={r.kruskal_p:.3f})"
        axes[0].text(r.stl_seasonal_strength + 0.015, i, lbl, va="center", fontsize=7.8)

    # 2. ACF(12) on Stationary Series
    crit = float(seasonality_df["crit_95"].iloc[0])
    axes[1].barh(y_pos, seasonality_df["acf_lag12"], color=cols_bar, height=0.65)
    axes[1].axvline(crit, color="#2563EB", ls="--", lw=1.1, label=f"95% White-Noise Bound (+{crit:.3f})")
    axes[1].axvline(0, color="#111827", lw=0.8)
    axes[1].set_yticks(y_pos)
    axes[1].set_yticklabels(seasonality_df["series_name"])
    axes[1].invert_yaxis()
    axes[1].set_xlim(-0.05, 0.72)
    axes[1].set_xlabel("Stationary ACF at Seasonal Lag 12")
    axes[1].set_title("Seasonal Autocorrelation ACF(12) — Purple = Seasonal Detected")
    axes[1].grid(True, axis="x")
    axes[1].legend(loc="lower right", fontsize=8)
    for i, r in enumerate(seasonality_df.itertuples()):
        status = "SEASONAL" if r.has_seasonality else "NON-SEASONAL"
        axes[1].text(r.acf_lag12 + 0.012, i, f"{r.acf_lag12:+.3f} [{status}]", va="center", fontsize=7.8, fontweight="bold")

    fig.suptitle("Formal Seasonality Identification Summary (m = 12) Across All 12 Targets", fontsize=13.5, fontweight="bold", y=1.02)
    plt.tight_layout()
    fig.savefig(SEASONALITY_DIR / "seasonality_summary_12_targets.png")
    plt.close(fig)


def plot_acf_pacf(acf_res: AcfPacfResult, d: int, bc_applied: bool, lam: float) -> None:
    """Plot publication-grade ACF & PACF with highlighted significant lags."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.6))
    lags = np.arange(1, acf_res.nlags + 1)
    crit = acf_res.crit_value

    panels = [
        (axes[0], acf_res.acf_vals[1:], acf_res.sig_acf_all, "ACF (MA Lag Identification)", acf_res.sig_acf_model),
        (axes[1], acf_res.pacf_vals[1:], acf_res.sig_pacf_all, "PACF (AR Lag Identification)", acf_res.sig_pacf_model),
    ]

    for ax, vals, sig_all, title, sig_mod in panels:
        colors = [COLORS["sig"] if k in sig_all else COLORS["nonsig"] for k in lags]
        ax.axhline(0, color="#111827", lw=0.9)
        ax.axhspan(-crit, crit, color="#DBEAFE", alpha=0.45, label=f"95% White Noise Band (+/-{crit:.3f})")
        ax.axhline(crit, color="#2563EB", ls="--", lw=1.0)
        ax.axhline(-crit, color="#2563EB", ls="--", lw=1.0)

        for k, v, col in zip(lags, vals, colors):
            ax.vlines(k, 0, v, color=col, lw=2.2)
            ax.plot(k, v, "o", color=col, ms=5.5)
            if k in sig_all:
                offset = 0.055 if v >= 0 else -0.08
                ax.text(k, v + offset, f"L{k}", ha="center", va="center", fontsize=7.8, fontweight="bold", color=COLORS["sig"])

        ax.set_title(title)
        ax.set_xlabel("Lag (Months)")
        ax.set_ylabel("Correlation")
        ax.set_xticks(lags)
        ax.set_ylim(-1.05, 1.05)
        ax.grid(True, axis="y")
        ax.legend(loc="upper right", fontsize=8)
        ax.text(
            0.02, 0.04, f"Sig Lags (all): {sig_all}\nSig Lags (<=12 for Subset): {sig_mod}",
            transform=ax.transAxes, fontsize=8,
            bbox=dict(boxstyle="round,pad=0.3", fc="#FEF2F2", ec="#FCA5A5"),
        )

    bc_txt = f"Box-Cox(lam={lam:.2f})" if bc_applied else "Original Scale"
    fig.suptitle(
        f"ACF & PACF Plots (Stationary Series: {acf_res.series_name} | {bc_txt}, d={d})",
        fontsize=12.5, fontweight="bold", y=1.02,
    )
    plt.tight_layout()
    fig.savefig(ACF_PACF_DIR / f"acf_pacf_{acf_res.series_name}.png")
    plt.close(fig)


def plot_exog_forecasts(exog_bundles: Dict[str, ExogModelBundle]) -> None:
    """Plot individual and combined 240-horizon recursive forecasts for PDRB exogenous series."""
    for name, b in exog_bundles.items():
        fc = b.forecast_df
        fig, ax = plt.subplots(figsize=(12, 4.8))
        ax.plot(b.y_raw.index, b.y_raw.values, color=COLORS["actual"], lw=2.0, label="Historical Actual (2021-2025)")
        ax.plot(fc.index, fc["Forecast"].values, color=COLORS["exog"], lw=2.0, label=f"240-Step Recursive Forecast ({b.order_str})")
        ax.fill_between(fc.index, fc["Lower_95"].values, fc["Upper_95"].values, color=COLORS["exog_ci"], alpha=0.45, label="95% Confidence Interval")
        ax.axvline(b.y_raw.index[-1], color="#6B7280", ls=":", lw=1.2)
        for idx_pt in [119, 239]:
            dt = fc.index[idx_pt]
            val = fc["Forecast"].iloc[idx_pt]
            ax.scatter([dt], [val], color=COLORS["exog"], s=35, zorder=5)
            ax.annotate(
                f"{dt.strftime('%Y-%m')}\n{val:,.0f}", xy=(dt, val), xytext=(0, 14),
                textcoords="offset points", ha="center", fontsize=8, fontweight="bold",
                color="#4C1D95", bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="#C4B5FD"),
            )
        bc_note = f"Box-Cox lam={b.stationarity.boxcox_lambda:.2f} (Inverse Applied)" if b.stationarity.boxcox_applied else "No Box-Cox"
        ax.set_title(f"Exogenous Variable Forecast: {name} | {b.selected_model_type} {b.order_str} (trend='{b.trend}') | {bc_note}")
        ax.set_xlabel("Date (Monthly)")
        ax.set_ylabel(f"{name} Value")
        ax.yaxis.set_major_formatter(mticker.FuncFormatter(_fmt_thousands))
        ax.grid(True)
        ax.legend(loc="upper left")
        plt.tight_layout()
        fig.savefig(EXOG_OUT_DIR / f"exog_forecast_{name}.png")
        plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(17, 4.6))
    for ax, name in zip(axes, EXOG_COLS):
        b = exog_bundles[name]
        fc = b.forecast_df
        ax.plot(b.y_raw.index, b.y_raw.values, color=COLORS["actual"], lw=1.8, label="Actual")
        ax.plot(fc.index, fc["Forecast"].values, color=COLORS["exog"], lw=1.8, label="Forecast (240m)")
        ax.fill_between(fc.index, fc["Lower_95"], fc["Upper_95"], color=COLORS["exog_ci"], alpha=0.45, label="95% CI")
        ax.axvline(b.y_raw.index[-1], color="#6B7280", ls=":", lw=1.0)
        ax.set_title(f"{name} — {b.order_str}")
        ax.yaxis.set_major_formatter(mticker.FuncFormatter(_fmt_thousands))
        ax.grid(True)
        ax.legend(loc="upper left", fontsize=8)
    fig.suptitle("Exogenous PDRB 240-Month Recursive Forecasts with 95% Confidence Intervals (2026-2045)", fontsize=13, fontweight="bold", y=1.03)
    plt.tight_layout()
    fig.savefig(EXOG_OUT_DIR / "exog_forecasts_combined.png")
    plt.close(fig)

    # 4-option comparison plots (Auto/Subset ARIMA + Auto/Subset SARIMA) per PDRB
    exog_palette = {
        "Auto-ARIMA": ("#2563EB", "#BFDBFE"),
        "Subset-ARIMA": ("#0F766E", "#99F6E4"),
        "Auto-SARIMA": ("#7C3AED", "#DDD6FE"),
        "Subset-SARIMA": ("#C2410C", "#FED7AA"),
    }
    for name, b in exog_bundles.items():
        if not getattr(b, "options", None):
            continue
        opts = list(b.options.values())
        fig, axes_arr = plt.subplots(2, 2, figsize=(17.5, 9.6), sharex=True)
        for ax, opt in zip(axes_arr.flat, opts):
            fc = opt.forecast_df
            col_l, col_c = exog_palette.get(opt.model_family, ("#2563EB", "#BFDBFE"))
            is_best = opt.model_family == b.selected_model_type
            badge = "  [BEST MODEL]" if is_best else ""
            ax.plot(b.y_raw.index, b.y_raw.values, color=COLORS["actual"], lw=1.7, label="Actual (2021-2025)")
            ax.plot(fc.index, fc["Forecast"].values, color=col_l, lw=1.9, label=opt.model_family)
            ax.fill_between(fc.index, fc["Lower_95"].values, fc["Upper_95"].values, color=col_c, alpha=0.45, label="95% CI")
            ax.axvline(b.y_raw.index[-1], color="#6B7280", ls="--", lw=1.0)
            for idx_pt in [119, 239]:
                dt = fc.index[idx_pt]
                val = fc["Forecast"].iloc[idx_pt]
                ax.scatter([dt], [val], color=col_l, s=28, zorder=5)
                ax.annotate(
                    f"{dt.strftime('%Y-%m')}: {val:,.0f}", xy=(dt, val), xytext=(0, 9),
                    textcoords="offset points", ha="center", fontsize=7.6, fontweight="bold",
                    bbox=dict(boxstyle="round,pad=0.18", fc="white", ec=col_l, alpha=0.9),
                )
            if is_best:
                for sp in ax.spines.values():
                    sp.set_edgecolor(col_l)
                    sp.set_linewidth(2.0)
            ax.set_title(
                f"{opt.model_family}{badge}: {opt.order_str} (tr='{opt.trend}')\n"
                f"AICc={opt.aicc:.2f} | Holdout12 MAPE={opt.holdout_metrics['MAPE_Pct']:.2f}% | LB12 p={opt.residual_diagnostics['LB_Lag12_p']:.3f}",
                fontsize=9.5,
            )
            ax.set_ylabel(name)
            ax.yaxis.set_major_formatter(mticker.FuncFormatter(_fmt_thousands))
            ax.grid(True)
            ax.legend(loc="upper left", fontsize=7.8)
        bc_note = f"Box-Cox lam={b.stationarity.boxcox_lambda:.2f}" if b.stationarity.boxcox_applied else "No Box-Cox"
        fig.suptitle(
            f"Exogenous 4-Option Forecast Comparison — {name} ({bc_note} | Seasonal m=12, Fs={b.seasonality.stl_seasonal_strength:.2f})",
            fontsize=13.2, fontweight="bold", y=1.01,
        )
        plt.tight_layout()
        fig.savefig(EXOG_OUT_DIR / f"exog_forecast_{name}_4options.png")
        plt.close(fig)


def plot_residual_diagnostics(fit_res: ArimaxFitResult, d: int) -> None:
    """Generate 4-panel residual diagnostics plot for any fitted ARIMAX/SARIMAX model."""
    resid = fit_res.fitted_res.resid.iloc[max(d, 1) :]
    std_resid = (resid - resid.mean()) / max(resid.std(ddof=1), 1e-12)
    diag = fit_res.residual_diagnostics
    line_col = COLORS.get(fit_res.model_family, "#2563EB")

    fig, axes = plt.subplots(2, 2, figsize=(12.5, 8.0))
    axes[0, 0].plot(std_resid.index, std_resid.values, color=line_col, lw=1.4, marker="o", ms=3)
    axes[0, 0].axhline(0, color="#111827", lw=0.9)
    axes[0, 0].axhline(1.96, color="#DC2626", ls="--", lw=0.9)
    axes[0, 0].axhline(-1.96, color="#DC2626", ls="--", lw=0.9)
    axes[0, 0].set_title("Standardized Residuals Over Time")
    axes[0, 0].set_ylabel("Std. Residual")
    axes[0, 0].grid(True)

    axes[0, 1].hist(std_resid.values, bins=14, density=True, color="#93C5FD", edgecolor="white", alpha=0.85)
    x_grid = np.linspace(min(-3.5, std_resid.min()), max(3.5, std_resid.max()), 200)
    axes[0, 1].plot(x_grid, stats.norm.pdf(x_grid), color="#DC2626", lw=2.0, label="N(0, 1)")
    axes[0, 1].set_title(f"Residual Distribution (Shapiro p={diag['Shapiro_p']:.3f}, JB p={diag['JB_p']:.3f})")
    axes[0, 1].legend()
    axes[0, 1].grid(True)

    (osm, osr), (slope, intercept, _) = stats.probplot(std_resid.values, dist="norm")
    axes[1, 0].scatter(osm, osr, color=line_col, s=24, alpha=0.85)
    axes[1, 0].plot(osm, slope * osm + intercept, color="#DC2626", lw=1.6)
    axes[1, 0].set_title("Normal Q-Q Plot")
    axes[1, 0].set_xlabel("Theoretical Quantiles")
    axes[1, 0].set_ylabel("Sample Quantiles")
    axes[1, 0].grid(True)

    nlags = min(18, len(std_resid) // 2 - 1)
    r_acf = acf(std_resid.values, nlags=nlags, fft=False)
    lags = np.arange(1, nlags + 1)
    crit = 1.96 / np.sqrt(len(std_resid))
    axes[1, 1].axhline(0, color="#111827", lw=0.9)
    axes[1, 1].axhspan(-crit, crit, color="#DBEAFE", alpha=0.45)
    axes[1, 1].axhline(crit, color="#2563EB", ls="--", lw=0.9)
    axes[1, 1].axhline(-crit, color="#2563EB", ls="--", lw=0.9)
    for k, v in zip(lags, r_acf[1:]):
        col = COLORS["sig"] if abs(v) > crit else COLORS["nonsig"]
        axes[1, 1].vlines(k, 0, v, color=col, lw=2.0)
        axes[1, 1].plot(k, v, "o", color=col, ms=4.5)
    axes[1, 1].set_title(f"Residual ACF (Ljung-Box L12 p={diag['LB_Lag12_p']:.3f} | ARCH-LM p={diag['ARCH_LM_p']:.3f})")
    axes[1, 1].set_xlabel("Lag")
    axes[1, 1].set_ylim(-0.75, 0.75)
    axes[1, 1].grid(True, axis="y")

    safe_fam = fit_res.model_family.lower().replace("-", "_")
    fig.suptitle(
        f"Residual Diagnostics — {fit_res.target_name} | {fit_res.model_family} {fit_res.order_str} (Exog: {fit_res.exog_name})",
        fontsize=12.5, fontweight="bold", y=1.01,
    )
    plt.tight_layout()
    fig.savefig(DIAGNOSTICS_DIR / f"residuals_{fit_res.target_name}_{safe_fam}.png")
    plt.close(fig)


def plot_target_forecast_comparison(suite: TargetModelSuite) -> None:
    """Plot 2-panel (non-seasonal) or 2x2 4-panel (with seasonal) 240-step forecast comparison."""
    options = suite.all_options()
    n_opts = len(options)
    if n_opts <= 2:
        fig, axes_arr = plt.subplots(2, 1, figsize=(13.5, 8.8), sharex=True)
        axes_list = list(axes_arr)
    else:
        fig, axes_arr = plt.subplots(2, 2, figsize=(18.5, 10.2), sharex=True)
        axes_list = list(axes_arr.flat)

    y_raw = suite.y_raw
    bc_txt = (
        f"Box-Cox lam={suite.stationarity.boxcox_lambda:.2f} (Inverse Applied)"
        if suite.stationarity.boxcox_applied
        else "No Box-Cox"
    )
    seas_txt = f"Seasonal (m=12, Fs={suite.seasonality.stl_seasonal_strength:.2f})" if suite.seasonality.has_seasonality else "Non-Seasonal"

    for ax, res in zip(axes_list, options):
        fc = res.forecast_df
        col_line = COLORS[res.model_family]
        col_ci = COLORS[f"{res.model_family}_ci"]
        is_rec = res.model_family == suite.recommended_family
        badge = "  [BEST MODEL]" if is_rec else ""

        ax.plot(y_raw.index, y_raw.values, color=COLORS["actual"], lw=1.7, label="Actual (2021-2025)")
        ax.plot(fc.index, fc["Forecast"].values, color=col_line, lw=1.9, label=f"Forecast ({res.model_family})")
        ax.fill_between(fc.index, fc["Lower_95"].values, fc["Upper_95"].values, color=col_ci, alpha=0.45, label="95% CI (Total)")
        ax.plot(fc.index, fc["Cond_Lower_95"].values, color=col_line, ls=":", lw=0.85, alpha=0.6)
        ax.plot(fc.index, fc["Cond_Upper_95"].values, color=col_line, ls=":", lw=0.85, alpha=0.6)
        ax.axvline(y_raw.index[-1], color="#6B7280", ls="--", lw=1.0)

        for idx_pt in [119, 239]:
            dt = fc.index[idx_pt]
            val = fc["Forecast"].iloc[idx_pt]
            ax.scatter([dt], [val], color=col_line, s=28, zorder=5)
            ax.annotate(
                f"{dt.strftime('%Y-%m')}: {val:,.0f}", xy=(dt, val), xytext=(0, 9),
                textcoords="offset points", ha="center", fontsize=7.6, fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.18", fc="white", ec=col_line, alpha=0.9),
            )

        if is_rec:
            for sp in ax.spines.values():
                sp.set_edgecolor(col_line)
                sp.set_linewidth(2.0)

        mape_val = res.holdout_metrics.get("MAPE_Pct", np.nan)
        mape_str = f"{mape_val:.2f}%" if np.isfinite(mape_val) else "N/A"
        ax.set_title(
            f"{res.model_family}{badge}: {res.order_str} (tr='{res.trend}')\n"
            f"AICc={res.aicc:.2f} | Holdout12 MAPE={mape_str} | LB12 p={res.residual_diagnostics['LB_Lag12_p']:.3f}",
            fontsize=9.5,
        )
        ax.set_ylabel(f"{suite.target_name}")
        ax.yaxis.set_major_formatter(mticker.FuncFormatter(_fmt_thousands))
        ax.grid(True)
        ax.legend(loc="upper left", fontsize=7.8)

    fig.suptitle(
        f"240-Month Recursive Forecast Comparison — {suite.target_name} "
        f"(Exog: {suite.exog_name} | {bc_txt} | {seas_txt})",
        fontsize=13.5, fontweight="bold", y=1.01,
    )
    plt.tight_layout()
    fig.savefig(FORECASTS_OUT_DIR / f"forecast_{suite.target_name}_comparison.png")
    plt.close(fig)


def plot_master_forecast_dashboard(suites: Dict[str, TargetModelSuite]) -> None:
    """Create a 3x4 master dashboard showing the OVERALL BEST model per target (2026-2045)."""
    fig, axes = plt.subplots(3, 4, figsize=(20.5, 12.8), sharex=True)
    for idx, tgt in enumerate(TARGET_COLS):
        r, c = divmod(idx, 4)
        ax = axes[r, c]
        s = suites[tgt]
        rec = s.get_recommended()
        col_rec = COLORS[rec.model_family]
        col_ci = COLORS[f"{rec.model_family}_ci"]

        ax.plot(s.y_raw.index, s.y_raw.values, color=COLORS["actual"], lw=1.4, label="Actual")
        ax.fill_between(
            rec.forecast_df.index, rec.forecast_df["Lower_95"], rec.forecast_df["Upper_95"],
            color=col_ci, alpha=0.45, label="95% CI",
        )
        ax.plot(rec.forecast_df.index, rec.forecast_df["Forecast"], color=col_rec, lw=1.8, label=rec.model_family)

        # Overlay best non-seasonal alternative if seasonal won (or vice versa)
        best_alt = sorted([o for o in s.all_options() if o.model_family != rec.model_family], key=lambda o: o.aicc)[0]
        ax.plot(
            best_alt.forecast_df.index, best_alt.forecast_df["Forecast"],
            color="#6B7280", ls="--", lw=1.0, alpha=0.8, label=f"2nd: {best_alt.model_family}",
        )
        ax.axvline(s.y_raw.index[-1], color="#6B7280", ls=":", lw=0.9)
        ax.set_title(f"{tgt} — BEST: {rec.model_family}\n{rec.order_str} | Exog: {s.exog_name}", fontsize=9.2)
        ax.yaxis.set_major_formatter(mticker.FuncFormatter(_fmt_thousands))
        ax.grid(True)
        ax.legend(loc="upper left", fontsize=7.0)

    fig.suptitle(
        "Master Dashboard: Best-Model 240-Month Recursive Forecasts & 95% CI Across All 12 Targets (Non-Seasonal + Seasonal Comparison)",
        fontsize=14.2, fontweight="bold", y=1.01,
    )
    plt.tight_layout()
    fig.savefig(FORECASTS_OUT_DIR / "forecast_master_dashboard_12_targets.png")
    plt.close(fig)


def plot_model_comparison_summary(comparison_df: pd.DataFrame) -> None:
    """Compare ALL 4 model families (Auto/Subset ARIMAX & Auto/Subset SARIMAX) on Delta AICc & Holdout MAPE."""
    fig, axes = plt.subplots(1, 2, figsize=(17.5, 7.0))
    y = np.arange(len(comparison_df))
    h = 0.20

    # Panel 1: Delta AICc relative to Non-Seasonal Auto-ARIMAX baseline (more negative = better!)
    d_sub = comparison_df["Subset_ARIMAX_AICc"] - comparison_df["Auto_ARIMAX_AICc"]
    d_asar = comparison_df["Auto_SARIMAX_AICc"] - comparison_df["Auto_ARIMAX_AICc"]
    d_ssar = comparison_df["Subset_SARIMAX_AICc"] - comparison_df["Auto_ARIMAX_AICc"]

    axes[0].barh(y - h, d_sub, height=h, color=COLORS["Subset-ARIMAX"], label="Subset-ARIMAX")
    axes[0].barh(y, d_asar, height=h, color=COLORS["Auto-SARIMAX"], label="Auto-SARIMAX (Seasonal)")
    axes[0].barh(y + h, d_ssar, height=h, color=COLORS["Subset-SARIMAX"], label="Subset-SARIMAX (Seasonal)")
    axes[0].axvline(0, color="#111827", lw=1.0, label="Baseline: Auto-ARIMAX (0)")
    axes[0].set_yticks(y)
    axes[0].set_yticklabels(comparison_df["Target"])
    axes[0].invert_yaxis()
    axes[0].set_xlabel("Delta AICc vs. Auto-ARIMAX Baseline (More Negative = Stronger Improvement)")
    axes[0].set_title("Model Fit Improvement Across Non-Seasonal & Seasonal Options")
    axes[0].grid(True, axis="x")
    axes[0].legend(loc="lower left", fontsize=8.2)

    # Panel 2: 12-Month Holdout MAPE (%) across all 4 options
    axes[1].barh(y - 1.5 * h, comparison_df["Auto_ARIMAX_Holdout12_MAPE_Pct"], height=h, color=COLORS["Auto-ARIMAX"], label="Auto-ARIMAX")
    axes[1].barh(y - 0.5 * h, comparison_df["Subset_ARIMAX_Holdout12_MAPE_Pct"], height=h, color=COLORS["Subset-ARIMAX"], label="Subset-ARIMAX")
    axes[1].barh(y + 0.5 * h, comparison_df["Auto_SARIMAX_Holdout12_MAPE_Pct"], height=h, color=COLORS["Auto-SARIMAX"], label="Auto-SARIMAX")
    axes[1].barh(y + 1.5 * h, comparison_df["Subset_SARIMAX_Holdout12_MAPE_Pct"], height=h, color=COLORS["Subset-SARIMAX"], label="Subset-SARIMAX")
    axes[1].set_yticks(y)
    axes[1].set_yticklabels(comparison_df["Target"])
    axes[1].invert_yaxis()
    axes[1].set_xlabel("12-Month Out-of-Sample Holdout MAPE (%) — Lower is Better")
    axes[1].set_title("Out-of-Sample Backtest Accuracy (2025 Holdout)")
    axes[1].grid(True, axis="x")
    axes[1].legend(loc="lower right", fontsize=8.2)

    fig.suptitle(
        "4-Option Model Benchmark: Auto-ARIMAX vs. Subset-ARIMAX vs. Auto-SARIMAX vs. Subset-SARIMAX",
        fontsize=13.8, fontweight="bold", y=1.02,
    )
    plt.tight_layout()
    fig.savefig(SUMMARY_DIR / "model_comparison_aicc_mape.png")
    plt.close(fig)
