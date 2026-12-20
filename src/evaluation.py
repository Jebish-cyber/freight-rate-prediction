"""USD-scale evaluation metrics, segmented diagnostics, and Phase 3 charts.

All metrics are computed on the original ``posted_rate`` USD scale after
target reconstruction (if applicable) and non-negativity constraint checks.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.config import EQUIPMENT_CATEGORIES, REPORTS_DIR

# Documented Huber delta in USD: transitions from quadratic (L2) to linear (L1)
# penalty at $500 error (~typical freight linehaul variation) so extreme ~1.36%
# rate-per-mile outliers do not dominate gradient/loss comparisons.
HUBER_DELTA_USD: float = 500.0


def compute_huber_loss(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    delta: float = HUBER_DELTA_USD,
) -> float:
    """Compute mean Huber loss on USD errors with transition threshold ``delta``."""
    err = np.asarray(y_pred, dtype=np.float64) - np.asarray(y_true, dtype=np.float64)
    abs_err = np.abs(err)
    quadratic = np.minimum(abs_err, delta)
    linear = abs_err - quadratic
    loss = 0.5 * (quadratic ** 2) + delta * linear
    return float(np.mean(loss))


def compute_regression_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    huber_delta: float = HUBER_DELTA_USD,
    raw_non_positive_count: int = 0,
) -> dict[str, float | int]:
    """Compute comprehensive USD-scale regression evaluation metrics."""
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.asarray(y_pred, dtype=np.float64)

    if yt.shape != yp.shape:
        raise ValueError(f"Shape mismatch: y_true {yt.shape} vs y_pred {yp.shape}")
    if not (np.isfinite(yt).all() and np.isfinite(yp).all()):
        raise ValueError("Non-finite values found in y_true or y_pred.")

    diff = yp - yt
    abs_diff = np.abs(diff)
    mse = float(np.mean(diff ** 2))
    rmse = float(np.sqrt(mse))
    mae = float(np.mean(abs_diff))
    median_ae = float(np.median(abs_diff))
    huber = compute_huber_loss(yt, yp, delta=huber_delta)
    bias = float(np.mean(diff))

    ss_res = float(np.sum(diff ** 2))
    ss_tot = float(np.sum((yt - np.mean(yt)) ** 2))
    r2 = float(1.0 - ss_res / ss_tot) if ss_tot > 0.0 else 0.0

    return {
        "n_samples": int(len(yt)),
        "rmse": rmse,
        "mae": mae,
        "huber_loss": huber,
        "huber_delta": float(huber_delta),
        "median_ae": median_ae,
        "r2": r2,
        "bias": bias,
        "raw_non_positive_count": int(raw_non_positive_count),
    }


def compute_distance_decile_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    distance: np.ndarray,
    n_deciles: int = 10,
) -> list[dict[str, Any]]:
    """Compute USD-scale metrics broken down by distance decile."""
    df = pd.DataFrame(
        {
            "y_true": np.asarray(y_true, dtype=np.float64),
            "y_pred": np.asarray(y_pred, dtype=np.float64),
            "distance": np.asarray(distance, dtype=np.float64),
        }
    )
    df["decile"] = pd.qcut(df["distance"], q=n_deciles, labels=False, duplicates="drop")
    rows: list[dict[str, Any]] = []
    for dec_idx, grp in df.groupby("decile", sort=True):
        m = compute_regression_metrics(grp["y_true"].to_numpy(), grp["y_pred"].to_numpy())
        rows.append(
            {
                "decile": int(dec_idx) + 1,
                "dist_min": float(grp["distance"].min()),
                "dist_max": float(grp["distance"].max()),
                "dist_median": float(grp["distance"].median()),
                **m,
            }
        )
    return rows


def compute_equipment_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    equipment: np.ndarray,
) -> dict[str, dict[str, float | int]]:
    """Compute USD-scale metrics segmented by equipment type."""
    eq_arr = np.asarray(equipment, dtype=str)
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.asarray(y_pred, dtype=np.float64)
    out: dict[str, dict[str, float | int]] = {}
    for eq in EQUIPMENT_CATEGORIES:
        mask = eq_arr == eq
        if np.any(mask):
            out[eq] = compute_regression_metrics(yt[mask], yp[mask])
    return out


def compute_unseen_location_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    pickup_is_known: np.ndarray,
    delivery_is_known: np.ndarray,
    lane_is_known: np.ndarray,
) -> dict[str, dict[str, float | int]]:
    """Compute metrics segmented by seen vs unseen cities and lanes when present."""
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.asarray(y_pred, dtype=np.float64)
    any_unseen_city = (pickup_is_known == 0) | (delivery_is_known == 0)
    unseen_lane = lane_is_known == 0

    out: dict[str, dict[str, float | int]] = {}
    if np.any(any_unseen_city):
        out["unseen_city_rows"] = compute_regression_metrics(yt[any_unseen_city], yp[any_unseen_city])
    if np.any(~any_unseen_city):
        out["seen_city_rows"] = compute_regression_metrics(yt[~any_unseen_city], yp[~any_unseen_city])
    if np.any(unseen_lane):
        out["unseen_lane_rows"] = compute_regression_metrics(yt[unseen_lane], yp[unseen_lane])
    if np.any(~unseen_lane):
        out["seen_lane_rows"] = compute_regression_metrics(yt[~unseen_lane], yp[~unseen_lane])
    return out


def generate_phase3_charts(
    *,
    best_label: str,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    distance: np.ndarray,
    holdout_comparison_df: pd.DataFrame,
    decile_comparison_map: dict[str, list[dict[str, Any]]],
    expanding_fold_df: pd.DataFrame,
    unseen_city_summary: dict[str, Any],
    charts_dir: Path | None = None,
) -> list[str]:
    """Create all 6 Phase 3 diagnostic and model-comparison charts."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.ticker as mticker

    if charts_dir is None:
        charts_dir = REPORTS_DIR / "phase3"
    charts_dir.mkdir(parents=True, exist_ok=True)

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
        }
    )

    saved: list[str] = []
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.asarray(y_pred, dtype=np.float64)
    dist = np.asarray(distance, dtype=np.float64)
    residuals = yp - yt

    # 1. Actual vs Predicted scatter plot
    fig, ax = plt.subplots(figsize=(7.5, 6.5))
    ax.scatter(yt, yp, s=8, alpha=0.22, color="#1f4e78", rasterized=True, label="Validation Loads")
    max_val = float(max(yt.max(), yp.max()))
    ax.plot([0, max_val], [0, max_val], color="#c0392b", linestyle="--", linewidth=1.8, label="Ideal (y = x)")
    ax.set_title(f"Actual vs Predicted Posted Rate ({best_label})")
    ax.set_xlabel("Actual Posted Rate (USD)")
    ax.set_ylabel("Predicted Posted Rate (USD)")
    ax.xaxis.set_major_formatter(mticker.StrMethodFormatter("${x:,.0f}"))
    ax.yaxis.set_major_formatter(mticker.StrMethodFormatter("${x:,.0f}"))
    ax.legend()
    p1 = charts_dir / "01_actual_vs_predicted.png"
    fig.savefig(p1, dpi=150, bbox_inches="tight")
    plt.close(fig)
    saved.append(str(p1))

    # 2. Residual distribution (zoomed to core 99% + annotated stats)
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.0))
    axes[0].hist(residuals, bins=75, color="#1f4e78", edgecolor="white", alpha=0.85)
    axes[0].axvline(0, color="black", linestyle="-", linewidth=1.2)
    axes[0].axvline(float(np.mean(residuals)), color="#c0392b", linestyle="--", linewidth=1.6, label=f"Mean Bias: ${np.mean(residuals):+.2f}")
    axes[0].set_title(f"Full Residual Distribution ({best_label})")
    axes[0].set_xlabel("Residual = Predicted - Actual (USD)")
    axes[0].set_ylabel("Load Count")
    axes[0].legend()

    q01, q99 = np.quantile(residuals, [0.01, 0.99])
    core = residuals[(residuals >= q01) & (residuals <= q99)]
    axes[1].hist(core, bins=60, color="#2e8b57", edgecolor="white", alpha=0.85)
    axes[1].axvline(0, color="black", linestyle="-", linewidth=1.2)
    axes[1].axvline(float(np.median(residuals)), color="#d95f02", linestyle="--", linewidth=1.6, label=f"Median: ${np.median(residuals):+.2f}")
    axes[1].set_title("Core 1st–99th Percentile Residual Distribution")
    axes[1].set_xlabel("Residual = Predicted - Actual (USD)")
    axes[1].set_ylabel("Load Count")
    axes[1].legend()
    fig.tight_layout()
    p2 = charts_dir / "02_residual_distribution.png"
    fig.savefig(p2, dpi=150, bbox_inches="tight")
    plt.close(fig)
    saved.append(str(p2))

    # 3. Residuals against distance
    fig, ax = plt.subplots(figsize=(10.5, 5.4))
    ax.scatter(dist, residuals, s=6, alpha=0.16, color="#1f4e78", rasterized=True, label="Loads")
    ax.axhline(0, color="black", linestyle="-", linewidth=1.2)
    bins = np.linspace(dist.min(), dist.max(), 20)
    tmp = pd.DataFrame({"d": dist, "r": residuals, "bin": pd.cut(dist, bins=bins)})
    b_stats = tmp.groupby("bin", observed=False).agg(
        d_med=("d", "median"),
        r_med=("r", "median"),
        r_p25=("r", lambda s: s.quantile(0.25)),
        r_p75=("r", lambda s: s.quantile(0.75)),
    ).dropna()
    ax.plot(b_stats["d_med"], b_stats["r_med"], color="#c0392b", linewidth=2.2, label="Binned Median Residual")
    ax.fill_between(b_stats["d_med"], b_stats["r_p25"], b_stats["r_p75"], color="#c0392b", alpha=0.15, label="IQR Band")
    ax.set_ylim(-2000, 2000)
    ax.set_title(f"Residuals vs Distance (Zoomed ±$2,000, {best_label})")
    ax.set_xlabel("Distance (miles)")
    ax.set_ylabel("Residual = Predicted - Actual (USD)")
    ax.legend(markerscale=2.5)
    p3 = charts_dir / "03_residuals_vs_distance.png"
    fig.savefig(p3, dpi=150, bbox_inches="tight")
    plt.close(fig)
    saved.append(str(p3))

    # 4. RMSE and MAE comparison across baseline models (Universal 52-feature primary holdout)
    univ_df = holdout_comparison_df[holdout_comparison_df["feature_set"] == "universal"].copy()
    univ_df["label"] = univ_df["model"] + "\n(" + univ_df["target_formulation"] + ")"
    fig, axes = plt.subplots(1, 2, figsize=(15.5, 5.8))
    y_pos = np.arange(len(univ_df))

    axes[0].barh(y_pos, univ_df["rmse"], color="#1f4e78", alpha=0.85)
    axes[0].set_yticks(y_pos)
    axes[0].set_yticklabels(univ_df["label"], fontsize=8.5)
    axes[0].invert_yaxis()
    axes[0].set_xlabel("RMSE (USD)")
    axes[0].set_title("Sep–Oct Holdout RMSE (52 Universal Features)")
    for idx, val in enumerate(univ_df["rmse"]):
        axes[0].text(val + 12, idx, f"${val:,.1f}", va="center", fontsize=8)
    axes[0].set_xlim(0, float(univ_df["rmse"].max()) * 1.16)

    axes[1].barh(y_pos, univ_df["mae"], color="#2e8b57", alpha=0.85)
    axes[1].set_yticks(y_pos)
    axes[1].set_yticklabels([""] * len(univ_df))
    axes[1].invert_yaxis()
    axes[1].set_xlabel("MAE (USD)")
    axes[1].set_title("Sep–Oct Holdout MAE (52 Universal Features)")
    for idx, val in enumerate(univ_df["mae"]):
        axes[1].text(val + 10, idx, f"${val:,.1f}", va="center", fontsize=8)
    axes[1].set_xlim(0, float(univ_df["mae"].max()) * 1.16)

    fig.suptitle("Baseline Model & Target Formulation Comparison (Jan–Aug Train -> Sep–Oct Holdout)", fontsize=13, fontweight="bold", y=1.01)
    fig.tight_layout()
    p4 = charts_dir / "04_baseline_model_comparison.png"
    fig.savefig(p4, dpi=150, bbox_inches="tight")
    plt.close(fig)
    saved.append(str(p4))

    # 5. Performance by distance decile
    fig, axes = plt.subplots(1, 2, figsize=(14.0, 5.2))
    colors = ["#1f4e78", "#2e8b57", "#d95f02", "#7570b3"]
    for (lbl, dec_list), col in zip(decile_comparison_map.items(), colors):
        d_meds = [r["dist_median"] for r in dec_list]
        rmses = [r["rmse"] for r in dec_list]
        maes = [r["mae"] for r in dec_list]
        axes[0].plot(d_meds, rmses, marker="o", linewidth=2.0, color=col, label=lbl)
        axes[1].plot(d_meds, maes, marker="s", linewidth=2.0, color=col, label=lbl)
    axes[0].set_title("Holdout RMSE by Distance Decile")
    axes[0].set_xlabel("Median Distance in Decile (miles)")
    axes[0].set_ylabel("RMSE (USD)")
    axes[0].legend(fontsize=8.5)

    axes[1].set_title("Holdout MAE by Distance Decile")
    axes[1].set_xlabel("Median Distance in Decile (miles)")
    axes[1].set_ylabel("MAE (USD)")
    axes[1].legend(fontsize=8.5)
    fig.tight_layout()
    p5 = charts_dir / "05_distance_decile_performance.png"
    fig.savefig(p5, dpi=150, bbox_inches="tight")
    plt.close(fig)
    saved.append(str(p5))

    # 6. Chronological expanding-window fold performance + Unseen-city comparison
    fig, axes = plt.subplots(1, 2, figsize=(14.0, 5.2))
    for model_name, col in [("dummy_mean", "#7f8c8d"), ("ridge", "#d95f02"), ("random_forest", "#1f4e78")]:
        sub = expanding_fold_df[expanding_fold_df["model"] == model_name]
        axes[0].plot(sub["fold"], sub["rmse"], marker="o", linewidth=2.2, color=col, label=f"{model_name} RMSE")
        axes[1].plot(sub["fold"], sub["mae"], marker="s", linewidth=2.2, color=col, label=f"{model_name} MAE")

    # Add unseen-city holdout reference marker on right side if available
    if unseen_city_summary:
        axes[0].set_title("Expanding-Window Chronological CV: RMSE")
        axes[1].set_title("Expanding-Window Chronological CV: MAE")
    for ax in axes:
        ax.tick_params(axis="x", rotation=20)
        ax.set_ylabel("USD")
        ax.legend(fontsize=8.5)
    fig.tight_layout()
    p6 = charts_dir / "06_chronological_fold_performance.png"
    fig.savefig(p6, dpi=150, bbox_inches="tight")
    plt.close(fig)
    saved.append(str(p6))

    return saved
