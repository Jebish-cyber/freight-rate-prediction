"""Phase 1: Dataset Understanding & Exploratory Data Analysis (EDA).

This script inspects all CSV datasets in ``data/`` without modifying any
source files, computes summary statistics, checks data quality and schema
compatibility, and saves publication-quality Matplotlib charts under
``reports/eda/``.
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd

# Project paths (resolved relative to repository root)
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
OUTPUT_DIR = PROJECT_ROOT / "reports" / "eda"

# Expected numerical and categorical feature columns in development/validation data
NUMERICAL_FEATURES = [
    "distance",
    "weight",
    "pickup_lat",
    "pickup_lon",
    "delivery_lat",
    "delivery_lon",
    "market_index",
    "quote_signal",
]
CATEGORICAL_FEATURES = ["pickup", "delivery", "equipment"]
TARGET_COL = "posted_rate"

# Consistent color palette across all charts
PALETTE = {
    "primary": "#1f4e78",
    "secondary": "#2e8b57",
    "accent": "#d95f02",
    "highlight": "#7570b3",
    "danger": "#c0392b",
    "muted": "#7f8c8d",
    "Dry Van": "#1f77b4",
    "Reefer": "#2ca02c",
    "Flatbed": "#ff7f0e",
}


def resolve_data_path(data_dir: Path, candidates: Iterable[str]) -> Path:
    """Return the first existing file path among candidate filenames."""
    for name in candidates:
        candidate = data_dir / name
        if candidate.exists():
            return candidate
    raise FileNotFoundError(
        f"None of {list(candidates)} found in {data_dir}"
    )


def load_datasets(data_dir: Path = DATA_DIR) -> dict[str, pd.DataFrame]:
    """Load all raw CSV datasets read-only without mutating source files."""
    paths = {
        "train_test": resolve_data_path(data_dir, ["train_test.csv", "train-test.csv"]),
        "validation": resolve_data_path(data_dir, ["validation.csv"]),
        "template": resolve_data_path(
            data_dir,
            ["validation_predictions_template.csv", "validation-predictions-template.csv"],
        ),
        "december": resolve_data_path(
            data_dir,
            ["december_chart_inputs.csv", "december-chart-inputs.csv"],
        ),
    }
    return {name: pd.read_csv(path) for name, path in paths.items()}


def haversine_miles(
    lat1: pd.Series, lon1: pd.Series, lat2: pd.Series, lon2: pd.Series
) -> pd.Series:
    """Compute great-circle distance in statute miles between lat/lon pairs."""
    earth_radius_miles = 3958.8
    lat1_r, lon1_r, lat2_r, lon2_r = map(np.radians, [lat1, lon1, lat2, lon2])
    dlat = lat2_r - lat1_r
    dlon = lon2_r - lon1_r
    a = np.sin(dlat / 2.0) ** 2 + np.cos(lat1_r) * np.cos(lat2_r) * np.sin(dlon / 2.0) ** 2
    return 2.0 * earth_radius_miles * np.arcsin(np.sqrt(a))


def inspect_datasets(datasets: dict[str, pd.DataFrame]) -> None:
    """Print schema, missingness, duplicate, and summary statistics per CSV."""
    print("=" * 80)
    print("1. DATASET SCHEMA & QUALITY OVERVIEW")
    print("=" * 80)
    for name, df in datasets.items():
        print(f"\n--- {name} ---")
        print(f"Shape: {df.shape[0]:,} rows x {df.shape[1]} columns")
        print(f"Columns: {list(df.columns)}")
        print("Dtypes:")
        for col, dtype in df.dtypes.items():
            print(f"  {col}: {dtype}")

        miss = df.isna().sum()
        miss_pct = df.isna().mean() * 100.0
        miss_df = pd.DataFrame({"missing": miss, "missing_pct": miss_pct})
        print("Missing values:")
        print(miss_df[miss_df["missing"] > 0].to_string() if (miss > 0).any() else "  None")

        print(f"Exact duplicate rows: {df.duplicated().sum()}")
        if "load_id" in df.columns:
            print(f"Duplicate load_id: {df['load_id'].duplicated().sum()}")
            non_id_dups = df.drop(columns=["load_id"]).duplicated().sum()
            print(f"Duplicate rows (excluding load_id): {non_id_dups}")

        print("First 5 rows:")
        print(df.head(5).to_string())
        print("Last 5 rows:")
        print(df.tail(5).to_string())

    # Schema compatibility check across datasets
    tr_cols = set(datasets["train_test"].columns)
    va_cols = set(datasets["validation"].columns)
    dc_cols = set(datasets["december"].columns)
    print("\n--- Schema Compatibility ---")
    print("train_test - validation:", sorted(tr_cols - va_cols))
    print("validation - train_test:", sorted(va_cols - tr_cols))
    print("validation - december:", sorted(va_cols - dc_cols))
    print("december - validation:", sorted(dc_cols - va_cols))
    print(
        "template load_id exact order match with validation:",
        bool((datasets["validation"]["load_id"] == datasets["template"]["load_id"]).all()),
    )


def analyze_target_and_features(
    train_df: pd.DataFrame, val_df: pd.DataFrame, dec_df: pd.DataFrame
) -> pd.DataFrame:
    """Compute target stats, numeric/categorical summaries, date & quality checks."""
    # Work on copies so raw DataFrames remain untouched
    tr = train_df.copy()
    va = val_df.copy()

    tr["date_dt"] = pd.to_datetime(tr["date"])
    va["date_dt"] = pd.to_datetime(va["date"])
    tr["rate_per_mile"] = tr[TARGET_COL] / tr["distance"]

    print("\n" + "=" * 80)
    print("2. TARGET VARIABLE ANALYSIS (posted_rate)")
    print("=" * 80)
    target = tr[TARGET_COL]
    q1, med, q3 = target.quantile([0.25, 0.50, 0.75])
    iqr = q3 - q1
    upper_fence = q3 + 1.5 * iqr
    lower_fence = q1 - 1.5 * iqr
    target_stats = {
        "count": int(target.count()),
        "mean": float(target.mean()),
        "median": float(med),
        "std": float(target.std()),
        "min": float(target.min()),
        "p25": float(q1),
        "p50": float(med),
        "p75": float(q3),
        "p95": float(target.quantile(0.95)),
        "p99": float(target.quantile(0.99)),
        "max": float(target.max()),
        "skewness": float(target.skew()),
        "kurtosis_excess": float(target.kurt()),
        "iqr_upper_fence": float(upper_fence),
        "n_above_upper_fence": int((target > upper_fence).sum()),
        "pct_above_upper_fence": float((target > upper_fence).mean() * 100.0),
    }
    for k, v in target_stats.items():
        print(f"  {k}: {v:.4f}" if isinstance(v, float) else f"  {k}: {v}")

    print("\n" + "=" * 80)
    print("3. NUMERICAL FEATURE DESCRIPTIVE STATISTICS (train_test)")
    print("=" * 80)
    num_summary = tr[NUMERICAL_FEATURES + [TARGET_COL, "rate_per_mile"]].describe(
        percentiles=[0.01, 0.25, 0.5, 0.75, 0.99]
    ).T
    num_summary["skew"] = tr[NUMERICAL_FEATURES + [TARGET_COL, "rate_per_mile"]].skew()
    num_summary["kurt"] = tr[NUMERICAL_FEATURES + [TARGET_COL, "rate_per_mile"]].kurt()
    print(num_summary.to_string())

    print("\n" + "=" * 80)
    print("4. CATEGORICAL & GEOGRAPHIC COVERAGE")
    print("=" * 80)
    for col in CATEGORICAL_FEATURES:
        tr_u = set(tr[col].dropna())
        va_u = set(va[col].dropna())
        dc_u = set(dec_df[col].dropna())
        print(
            f"  {col}: train_unique={len(tr_u)}, val_unique={len(va_u)}, "
            f"unseen_in_val={sorted(va_u - tr_u)}, unseen_in_dec={sorted(dc_u - tr_u)}"
        )

    print("\nEquipment breakdown (train_test):")
    eq_stats = tr.groupby("equipment").agg(
        count=("load_id", "count"),
        share_pct=("load_id", lambda s: len(s) / len(tr) * 100.0),
        rate_mean=(TARGET_COL, "mean"),
        rate_median=(TARGET_COL, "median"),
        rpm_mean=("rate_per_mile", "mean"),
        rpm_median=("rate_per_mile", "median"),
    )
    print(eq_stats.to_string())

    print("\n" + "=" * 80)
    print("5. DATA QUALITY & ANOMALY CHECKS")
    print("=" * 80)
    print(f"  train_test negative weights: {(tr['weight'] < 0).sum()} ({(tr['weight'] < 0).mean()*100:.2f}%)")
    print(f"  validation negative weights: {(va['weight'] < 0).sum()} ({(va['weight'] < 0).mean()*100:.2f}%)")
    print(f"  train_test weight == 47500: {(tr['weight'] == 47500).sum()}")
    print(f"  validation weight == 47500: {(va['weight'] == 47500).sum()}")

    tr_hav = haversine_miles(tr["pickup_lat"], tr["pickup_lon"], tr["delivery_lat"], tr["delivery_lon"])
    va_hav = haversine_miles(va["pickup_lat"], va["pickup_lon"], va["delivery_lat"], va["delivery_lon"])
    print(f"  train_test distance/haversine max ratio: {(tr['distance'] / tr_hav).max():.2f}")
    print(f"  validation distance/haversine max ratio: {(va['distance'] / va_hav).max():.2f}")

    return tr


def configure_plot_style() -> None:
    """Apply clean, readable Matplotlib defaults across all figures."""
    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "#fafafa",
            "axes.edgecolor": "#cccccc",
            "axes.grid": True,
            "grid.alpha": 0.35,
            "grid.linestyle": "--",
            "font.size": 10,
            "axes.titlesize": 12,
            "axes.titleweight": "bold",
            "axes.labelsize": 10,
        }
    )


def save_fig(fig: plt.Figure, filename: str, output_dir: Path = OUTPUT_DIR) -> Path:
    """Save figure safely to output_dir and close it to free memory."""
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / filename
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_target_distribution(tr: pd.DataFrame) -> Path:
    """Chart 1: Histogram of posted_rate (linear scale and rate-per-mile)."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.2))

    rate = tr[TARGET_COL]
    mean_v, med_v = rate.mean(), rate.median()

    axes[0].hist(rate, bins=70, color=PALETTE["primary"], edgecolor="white", alpha=0.88)
    axes[0].axvline(mean_v, color=PALETTE["danger"], linestyle="--", linewidth=1.8, label=f"Mean: ${mean_v:,.0f}")
    axes[0].axvline(med_v, color=PALETTE["secondary"], linestyle="-", linewidth=1.8, label=f"Median: ${med_v:,.0f}")
    axes[0].set_title("Distribution of Posted Freight Rate")
    axes[0].set_xlabel("Posted Rate (USD)")
    axes[0].set_ylabel("Number of Loads")
    axes[0].xaxis.set_major_formatter(mticker.StrMethodFormatter("${x:,.0f}"))
    axes[0].legend()

    rpm = tr["rate_per_mile"]
    axes[1].hist(rpm, bins=80, color=PALETTE["secondary"], edgecolor="white", alpha=0.88)
    axes[1].axvline(rpm.mean(), color=PALETTE["danger"], linestyle="--", linewidth=1.8, label=f"Mean: ${rpm.mean():.2f}/mi")
    axes[1].axvline(rpm.median(), color=PALETTE["primary"], linestyle="-", linewidth=1.8, label=f"Median: ${rpm.median():.2f}/mi")
    axes[1].set_title("Distribution of Rate per Mile (posted_rate / distance)")
    axes[1].set_xlabel("Rate per Mile (USD / mile)")
    axes[1].set_ylabel("Number of Loads")
    axes[1].legend()

    fig.suptitle("Target Variable Analysis: Posted Rate & Rate per Mile (n = 48,000)", fontsize=13, fontweight="bold", y=1.02)
    fig.tight_layout()
    return save_fig(fig, "01_target_distribution.png")


def plot_target_boxplot(tr: pd.DataFrame) -> Path:
    """Chart 2: Boxplot of posted_rate showing IQR and upper-tail outliers."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    rate = tr[TARGET_COL]
    q1, med, q3 = rate.quantile([0.25, 0.50, 0.75])
    upper_fence = q3 + 1.5 * (q3 - q1)

    axes[0].boxplot(
        rate,
        orientation="vertical",
        patch_artist=True,
        boxprops={"facecolor": PALETTE["primary"], "alpha": 0.65},
        medianprops={"color": PALETTE["danger"], "linewidth": 2},
        flierprops={"marker": "o", "markersize": 3, "alpha": 0.35, "markerfacecolor": PALETTE["accent"]},
    )
    axes[0].axhline(upper_fence, color=PALETTE["danger"], linestyle="--", linewidth=1.2, label=f"1.5x IQR Upper Fence (${upper_fence:,.0f})")
    axes[0].set_title("Posted Rate Boxplot (Full Scale)")
    axes[0].set_ylabel("Posted Rate (USD)")
    axes[0].set_xticks([1])
    axes[0].set_xticklabels(["All Loads"])
    axes[0].yaxis.set_major_formatter(mticker.StrMethodFormatter("${x:,.0f}"))
    axes[0].legend(loc="upper right")

    rpm = tr["rate_per_mile"]
    axes[1].boxplot(
        rpm,
        orientation="vertical",
        patch_artist=True,
        boxprops={"facecolor": PALETTE["secondary"], "alpha": 0.65},
        medianprops={"color": PALETTE["danger"], "linewidth": 2},
        flierprops={"marker": "o", "markersize": 3, "alpha": 0.35, "markerfacecolor": PALETTE["accent"]},
    )
    axes[1].set_title("Rate per Mile Boxplot (High & Low Tail Regimes)")
    axes[1].set_ylabel("Rate per Mile (USD / mile)")
    axes[1].set_xticks([1])
    axes[1].set_xticklabels(["All Loads"])

    fig.suptitle("Target Outlier Inspection: Posted Rate & Rate per Mile", fontsize=13, fontweight="bold", y=1.02)
    fig.tight_layout()
    return save_fig(fig, "02_target_boxplot.png")


def plot_numerical_distributions(tr: pd.DataFrame, va: pd.DataFrame) -> Path:
    """Chart 3: Distributions of all 8 numerical features (train_test vs validation)."""
    fig, axes = plt.subplots(2, 4, figsize=(17, 8.5))
    axes_flat = axes.ravel()

    for ax, col in zip(axes_flat, NUMERICAL_FEATURES):
        tr_vals = tr[col].dropna()
        va_vals = va[col].dropna()
        ax.hist(tr_vals, bins=40, density=True, alpha=0.55, color=PALETTE["primary"], label="train_test")
        ax.hist(va_vals, bins=40, density=True, alpha=0.45, color=PALETTE["accent"], label="validation")
        ax.set_title(col)
        ax.set_ylabel("Density")
        if col == "weight":
            ax.axvline(0, color=PALETTE["danger"], linestyle="--", linewidth=1.2, label="0 lbs")
        ax.legend(fontsize=8)

    fig.suptitle("Numerical Feature Distributions: Development (Jan-Oct) vs Validation (Nov-Dec)", fontsize=14, fontweight="bold", y=1.01)
    fig.tight_layout()
    return save_fig(fig, "03_numerical_distributions.png")


def plot_correlation_heatmap(tr: pd.DataFrame) -> Path:
    """Chart 4: Annotated Pearson correlation matrix of numerical variables."""
    cols = NUMERICAL_FEATURES + [TARGET_COL]
    corr = tr[cols].corr(method="pearson")

    fig, ax = plt.subplots(figsize=(10.5, 8.5))
    im = ax.imshow(corr.values, cmap="RdBu_r", vmin=-1.0, vmax=1.0, aspect="auto")
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Pearson Correlation (r)")

    ax.set_xticks(range(len(cols)))
    ax.set_yticks(range(len(cols)))
    ax.set_xticklabels(cols, rotation=35, ha="right")
    ax.set_yticklabels(cols)

    for i in range(len(cols)):
        for j in range(len(cols)):
            val = corr.values[i, j]
            text_color = "white" if abs(val) > 0.55 else "#1a1a1a"
            ax.text(j, i, f"{val:.2f}", ha="center", va="center", color=text_color, fontsize=9)

    ax.set_title("Pearson Correlation Matrix (train_test.csv)")
    fig.tight_layout()
    return save_fig(fig, "04_correlation_heatmap.png")


def plot_distance_vs_rate(tr: pd.DataFrame) -> Path:
    """Chart 5: Distance vs posted_rate scatter by equipment with binned trend."""
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.8))

    # Plot by equipment with light alpha to show dense core + outliers
    for eq in ["Dry Van", "Flatbed", "Reefer"]:
        sub = tr[tr["equipment"] == eq]
        axes[0].scatter(
            sub["distance"],
            sub[TARGET_COL],
            s=8,
            alpha=0.22,
            color=PALETTE[eq],
            label=eq,
            rasterized=True,
        )

    # Binned median curve across all loads
    bins = np.linspace(tr["distance"].min(), tr["distance"].max(), 25)
    tr_binned = tr.assign(d_bin=pd.cut(tr["distance"], bins=bins))
    trend = tr_binned.groupby("d_bin", observed=False)[["distance", TARGET_COL, "rate_per_mile"]].median().dropna()
    axes[0].plot(trend["distance"], trend[TARGET_COL], color="black", linewidth=2.2, label="Binned Median")
    axes[0].set_title("Distance vs Posted Rate (by Equipment)")
    axes[0].set_xlabel("Distance (miles)")
    axes[0].set_ylabel("Posted Rate (USD)")
    axes[0].yaxis.set_major_formatter(mticker.StrMethodFormatter("${x:,.0f}"))
    axes[0].legend(markerscale=2.5)

    # Right panel: rate per mile vs distance showing nonlinear taper
    axes[1].scatter(tr["distance"], tr["rate_per_mile"], s=6, alpha=0.15, color=PALETTE["primary"], rasterized=True, label="Loads")
    axes[1].plot(trend["distance"], trend["rate_per_mile"], color=PALETTE["danger"], linewidth=2.4, label="Binned Median $/mi")
    axes[1].set_ylim(0, 8.5)
    axes[1].set_title("Nonlinear Taper: Rate per Mile vs Distance (zoomed 0–$8.50/mi)")
    axes[1].set_xlabel("Distance (miles)")
    axes[1].set_ylabel("Rate per Mile (USD / mile)")
    axes[1].legend()

    fig.suptitle("Distance Relationship with Freight Rate & Rate per Mile", fontsize=13, fontweight="bold", y=1.02)
    fig.tight_layout()
    return save_fig(fig, "05_distance_vs_posted_rate.png")


def plot_weight_vs_rate(tr: pd.DataFrame) -> Path:
    """Chart 6: Weight vs posted_rate scatter highlighting negative-weight anomalies."""
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.5))

    pos = tr[tr["weight"] >= 0]
    neg = tr[tr["weight"] < 0]

    axes[0].scatter(pos["weight"], pos[TARGET_COL], s=7, alpha=0.15, color=PALETTE["primary"], rasterized=True, label="Valid Weight (>= 0)")
    axes[0].scatter(neg["weight"], neg[TARGET_COL], s=14, alpha=0.65, color=PALETTE["danger"], rasterized=True, label=f"Negative Weight Anomaly (n={len(neg)})")
    axes[0].axvline(0, color="black", linestyle="--", linewidth=1)
    axes[0].set_title("Weight vs Posted Rate (Showing Negative-Weight Anomalies)")
    axes[0].set_xlabel("Weight (lbs)")
    axes[0].set_ylabel("Posted Rate (USD)")
    axes[0].yaxis.set_major_formatter(mticker.StrMethodFormatter("${x:,.0f}"))
    axes[0].legend(markerscale=1.8)

    # Right panel: binned median rate per mile for positive weights
    pos_bins = pd.qcut(pos["weight"], 12)
    w_trend = pos.groupby(pos_bins, observed=False)[["weight", "rate_per_mile"]].median()
    axes[1].plot(w_trend["weight"], w_trend["rate_per_mile"], marker="o", color=PALETTE["secondary"], linewidth=2.2)
    axes[1].set_title("Median Rate per Mile across Positive Weight Quantiles")
    axes[1].set_xlabel("Weight (lbs)")
    axes[1].set_ylabel("Median Rate per Mile (USD / mile)")

    fig.suptitle("Weight Relationship & Sign-Flip Anomaly Inspection", fontsize=13, fontweight="bold", y=1.02)
    fig.tight_layout()
    return save_fig(fig, "06_weight_vs_posted_rate.png")


def plot_monthly_trends(tr: pd.DataFrame, va: pd.DataFrame) -> Path:
    """Chart 7: Monthly freight rate, rate-per-mile, and market_index trends."""
    tr_m = tr.groupby(tr["date_dt"].dt.to_period("M")).agg(
        rate_mean=(TARGET_COL, "mean"),
        rate_med=(TARGET_COL, "median"),
        rpm_mean=("rate_per_mile", "mean"),
        mkt_mean=("market_index", "mean"),
        n_loads=("load_id", "count"),
    )
    va_m = va.groupby(va["date_dt"].dt.to_period("M")).agg(
        mkt_mean=("market_index", "mean"),
        n_loads=("load_id", "count"),
    )

    tr_labels = [str(p) for p in tr_m.index]
    va_labels = [str(p) for p in va_m.index]
    all_labels = tr_labels + va_labels

    fig, axes = plt.subplots(2, 1, figsize=(13, 8.2), sharex=True)

    x_tr = np.arange(len(tr_labels))
    axes[0].plot(x_tr, tr_m["rate_mean"], marker="o", linewidth=2.2, color=PALETTE["primary"], label="Mean Posted Rate (USD)")
    axes[0].plot(x_tr, tr_m["rate_med"], marker="s", linewidth=2.0, linestyle="--", color=PALETTE["secondary"], label="Median Posted Rate (USD)")
    axes[0].set_title("Monthly Freight Rate Trends (Jan–Oct 2025 Development Period)")
    axes[0].set_ylabel("Posted Rate (USD)")
    axes[0].yaxis.set_major_formatter(mticker.StrMethodFormatter("${x:,.0f}"))
    axes[0].legend(loc="upper left")

    ax0_r = axes[0].twinx()
    ax0_r.plot(x_tr, tr_m["rpm_mean"], marker="^", linewidth=1.8, linestyle=":", color=PALETTE["accent"], label="Mean Rate/Mile")
    ax0_r.set_ylabel("Mean Rate per Mile (USD/mi)", color=PALETTE["accent"])
    ax0_r.legend(loc="upper right")

    # Bottom panel: market_index & monthly volume across Jan-Dec 2025
    x_all = np.arange(len(all_labels))
    mkt_all = list(tr_m["mkt_mean"]) + list(va_m["mkt_mean"])
    vol_all = list(tr_m["n_loads"]) + list(va_m["n_loads"])

    axes[1].bar(x_all, vol_all, color=["#b0c4de"] * len(tr_labels) + ["#f5cba7"] * len(va_labels), alpha=0.75, label="Monthly Load Count")
    axes[1].set_ylabel("Number of Loads")
    axes[1].set_title("Market Index Regime Shift & Monthly Load Volume (Jan–Dec 2025)")

    ax1_r = axes[1].twinx()
    ax1_r.plot(x_all[: len(tr_labels)], mkt_all[: len(tr_labels)], marker="o", linewidth=2.4, color=PALETTE["primary"], label="Market Index (Train/Test)")
    ax1_r.plot(x_all[len(tr_labels) - 1 :], mkt_all[len(tr_labels) - 1 :], marker="o", linewidth=2.4, linestyle="--", color=PALETTE["danger"], label="Market Index (Validation)")
    ax1_r.set_ylabel("Mean Market Index", color=PALETTE["primary"])

    axes[1].set_xticks(x_all)
    axes[1].set_xticklabels(all_labels, rotation=30)
    axes[1].legend(loc="upper left")
    ax1_r.legend(loc="upper right")

    fig.tight_layout()
    return save_fig(fig, "07_monthly_freight_rate_trends.png")


def plot_equipment_comparison(tr: pd.DataFrame) -> Path:
    """Chart 8: Equipment comparison for posted_rate and rate_per_mile."""
    order = ["Dry Van", "Flatbed", "Reefer"]
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.5))

    rate_groups = [tr.loc[tr["equipment"] == eq, TARGET_COL].values for eq in order]
    bp1 = axes[0].boxplot(rate_groups, tick_labels=order, patch_artist=True, showfliers=False)
    for patch, eq in zip(bp1["boxes"], order):
        patch.set_facecolor(PALETTE[eq])
        patch.set_alpha(0.72)
    axes[0].set_title("Posted Rate by Equipment (Outliers Hidden for Clarity)")
    axes[0].set_ylabel("Posted Rate (USD)")
    axes[0].yaxis.set_major_formatter(mticker.StrMethodFormatter("${x:,.0f}"))

    rpm_groups = [tr.loc[tr["equipment"] == eq, "rate_per_mile"].values for eq in order]
    bp2 = axes[1].boxplot(rpm_groups, tick_labels=order, patch_artist=True, showfliers=False)
    for patch, eq in zip(bp2["boxes"], order):
        patch.set_facecolor(PALETTE[eq])
        patch.set_alpha(0.72)
    axes[1].set_title("Rate per Mile by Equipment (Outliers Hidden for Clarity)")
    axes[1].set_ylabel("Rate per Mile (USD / mile)")

    fig.suptitle("Freight Rate Comparison Across Equipment Types", fontsize=13, fontweight="bold", y=1.02)
    fig.tight_layout()
    return save_fig(fig, "08_equipment_vs_freight_rate.png")


def plot_missing_values(tr: pd.DataFrame, va: pd.DataFrame, dec: pd.DataFrame) -> Path:
    """Chart 9: Missing-value percentage across train_test, validation, and december inputs."""
    cols = [
        "load_id", "pickup", "delivery", "pickup_lat", "pickup_lon",
        "delivery_lat", "delivery_lon", "distance", "equipment", "weight",
        "date", "market_index", "quote_signal", "posted_rate",
    ]
    tr_pct = [tr[c].isna().mean() * 100.0 if c in tr.columns else 100.0 for c in cols]
    va_pct = [va[c].isna().mean() * 100.0 if c in va.columns else np.nan for c in cols]
    # For December chart inputs, missing columns are shown explicitly as 100% absent (schema gap)
    dc_pct = [dec[c].isna().mean() * 100.0 if c in dec.columns else 100.0 for c in cols]

    fig, axes = plt.subplots(1, 2, figsize=(16.5, 5.5))

    # Left: Actual NaN percentages in shared feature columns
    shared_cols = ["weight", "market_index"]
    x = np.arange(len(shared_cols))
    w = 0.35
    tr_nan = [tr[c].isna().mean() * 100.0 for c in shared_cols]
    va_nan = [va[c].isna().mean() * 100.0 for c in shared_cols]
    b1 = axes[0].bar(x - w / 2, tr_nan, width=w, color=PALETTE["primary"], label="train_test (n=48,000)")
    b2 = axes[0].bar(x + w / 2, va_nan, width=w, color=PALETTE["accent"], label="validation (n=12,000)")
    axes[0].bar_label(b1, fmt="%.2f%%", padding=3)
    axes[0].bar_label(b2, fmt="%.2f%%", padding=3)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(shared_cols)
    axes[0].set_ylim(0, max(va_nan) * 1.25)
    axes[0].set_ylabel("Missing Values (%)")
    axes[0].set_title("Feature Missingness in train_test vs validation")
    axes[0].legend()

    # Right: Feature availability comparison across datasets (presence vs schema absence)
    feature_cols = [c for c in cols if c != "posted_rate"]
    matrix = np.zeros((3, len(feature_cols)))
    for r_idx, df in enumerate([tr, va, dec]):
        for c_idx, col in enumerate(feature_cols):
            if col not in df.columns:
                matrix[r_idx, c_idx] = 100.0
            else:
                matrix[r_idx, c_idx] = df[col].isna().mean() * 100.0

    im = axes[1].imshow(matrix, cmap="YlOrRd", vmin=0, vmax=100, aspect="auto")
    axes[1].set_xticks(range(len(feature_cols)))
    axes[1].set_xticklabels(feature_cols, rotation=40, ha="right")
    axes[1].set_yticks([0, 1, 2])
    axes[1].set_yticklabels(["train_test", "validation", "december_inputs"])
    for i in range(3):
        for j in range(len(feature_cols)):
            val = matrix[i, j]
            txt = "N/A" if val == 100.0 else f"{val:.1f}%"
            axes[1].text(j, i, txt, ha="center", va="center", fontsize=7.5, color="white" if val > 50 else "black")
    fig.colorbar(im, ax=axes[1], fraction=0.046, pad=0.04, label="% Missing (N/A = Column Absent)")
    axes[1].set_title("Schema & Missingness Matrix Across Datasets")

    fig.suptitle("Missing Values & Schema Compatibility Audit", fontsize=13, fontweight="bold", y=1.02)
    fig.tight_layout()
    return save_fig(fig, "09_missing_values.png")


def plot_additional_relationships(tr: pd.DataFrame) -> Path:
    """Chart 10: Market index, quote_signal, and day-of-week relationships."""
    fig, axes = plt.subplots(1, 3, figsize=(17, 5.2))

    # 1. Market Index deciles vs Rate/Mile
    mkt_valid = tr.dropna(subset=["market_index"]).copy()
    mkt_bins = pd.qcut(mkt_valid["market_index"], 10)
    mkt_grp = mkt_valid.groupby(mkt_bins, observed=False)[["market_index", "rate_per_mile"]].mean()
    axes[0].plot(mkt_grp["market_index"], mkt_grp["rate_per_mile"], marker="o", linewidth=2.2, color=PALETTE["primary"])
    axes[0].set_title("Market Index Deciles vs Mean Rate/Mile")
    axes[0].set_xlabel("Market Index")
    axes[0].set_ylabel("Mean Rate per Mile (USD/mi)")

    # 2. Quote Signal deciles vs Posted Rate (nonlinear U/inverted-U due to distance variance)
    qs_bins = pd.qcut(tr["quote_signal"], 10)
    qs_grp = tr.groupby(qs_bins, observed=False)[["quote_signal", TARGET_COL, "distance"]].mean()
    l1 = axes[1].plot(qs_grp["quote_signal"], qs_grp[TARGET_COL], marker="s", linewidth=2.2, color=PALETTE["accent"], label="Mean Posted Rate")
    axes[1].set_title("Quote Signal Deciles vs Posted Rate & Distance")
    axes[1].set_xlabel("Quote Signal")
    axes[1].set_ylabel("Mean Posted Rate (USD)", color=PALETTE["accent"])
    axes[1].yaxis.set_major_formatter(mticker.StrMethodFormatter("${x:,.0f}"))
    ax1_r = axes[1].twinx()
    l2 = ax1_r.plot(qs_grp["quote_signal"], qs_grp["distance"], marker="^", linestyle="--", color=PALETTE["highlight"], label="Mean Distance")
    ax1_r.set_ylabel("Mean Distance (miles)", color=PALETTE["highlight"])
    lines_1 = l1 + l2
    axes[1].legend(lines_1, [l.get_label() for l in lines_1], loc="lower center", fontsize=8)

    # 3. Day-of-week pattern
    dow_order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
    tr_dow = tr.assign(dow=tr["date_dt"].dt.day_name()).groupby("dow")[["rate_per_mile", "market_index"]].mean().reindex(dow_order)
    x = np.arange(len(dow_order))
    l3 = axes[2].plot(x, tr_dow["rate_per_mile"], marker="o", linewidth=2.2, color=PALETTE["secondary"], label="Mean Rate/Mile")
    axes[2].set_xticks(x)
    axes[2].set_xticklabels([d[:3] for d in dow_order])
    axes[2].set_title("Day-of-Week Rate/Mile & Market Index")
    axes[2].set_ylabel("Mean Rate per Mile (USD/mi)", color=PALETTE["secondary"])
    ax2_r = axes[2].twinx()
    l4 = ax2_r.plot(x, tr_dow["market_index"], marker="d", linestyle="--", color=PALETTE["primary"], label="Mean Market Index")
    ax2_r.set_ylabel("Mean Market Index", color=PALETTE["primary"])
    lines_2 = l3 + l4
    axes[2].legend(lines_2, [l.get_label() for l in lines_2], loc="lower center", fontsize=8)

    fig.suptitle("Additional Signal & Temporal Relationships (train_test.csv)", fontsize=13, fontweight="bold", y=1.02)
    fig.tight_layout()
    return save_fig(fig, "10_market_quote_and_dow_trends.png")


def generate_all_charts(tr: pd.DataFrame, va: pd.DataFrame, dec: pd.DataFrame) -> list[Path]:
    """Create all Phase 1 EDA charts and return their file paths."""
    configure_plot_style()
    va_copy = va.copy()
    va_copy["date_dt"] = pd.to_datetime(va_copy["date"])

    return [
        plot_target_distribution(tr),
        plot_target_boxplot(tr),
        plot_numerical_distributions(tr, va_copy),
        plot_correlation_heatmap(tr),
        plot_distance_vs_rate(tr),
        plot_weight_vs_rate(tr),
        plot_monthly_trends(tr, va_copy),
        plot_equipment_comparison(tr),
        plot_missing_values(tr, va_copy, dec),
        plot_additional_relationships(tr),
    ]


def main() -> None:
    datasets = load_datasets(DATA_DIR)
    inspect_datasets(datasets)
    tr_enriched = analyze_target_and_features(
        datasets["train_test"],
        datasets["validation"],
        datasets["december"],
    )
    charts = generate_all_charts(
        tr_enriched,
        datasets["validation"],
        datasets["december"],
    )
    print("\nGenerated charts:")
    for chart_path in charts:
        print(f"  - {chart_path}")


if __name__ == "__main__":
    main()
