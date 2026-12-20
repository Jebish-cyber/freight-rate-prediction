"""Leakage-free feature engineering and target-formulation utilities.

Implements modular feature builders for:
- Distance features (log, inverse, squared, distance-to-weight ratios)
- Geospatial features (Haversine distance, lat/lon deltas, bearing, circuity)
- Temporal features (calendar & cyclical signals from parsed dates)
- Weight features (cleaned, flags, log transform, tons, max-cap indicator)
- Market features (preserving missingness & avoiding December fabrication)
- Categorical encoding (unseen-city safe, frequency/knownness only; zero target encoding)
- End-to-end ``FreightFeaturePipeline`` combining preprocessing + feature engineering
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd

from src.config import (
    ALT_TARGET_COL,
    CIRCUITY_ANOMALY_THRESHOLD,
    DATA_DIR,
    EARTH_RADIUS_MILES,
    EQUIPMENT_CATEGORIES,
    EQUIPMENT_SLUG_MAP,
    FULL_MODEL_FEATURES,
    LBS_PER_TON,
    MAX_CIRCUITY_RATIO,
    MAX_WEIGHT_CAP_LBS,
    MIN_DISTANCE_MILES,
    MIN_HAVERSINE_MILES,
    MIN_WEIGHT_LBS,
    OUTPUTS_DIR,
    PARSED_DATE_COL,
    REPORTS_DIR,
    TARGET_COL,
    TARGET_DERIVED_FORBIDDEN_COLS,
    UNIVERSAL_MODEL_FEATURES,
)
from src.preprocessing import (
    FreightPreprocessor,
    analyze_weight_distributions,
    load_raw_dataset,
    to_finite_numeric,
)


def compute_haversine_distance(
    lat1: pd.Series | np.ndarray | float,
    lon1: pd.Series | np.ndarray | float,
    lat2: pd.Series | np.ndarray | float,
    lon2: pd.Series | np.ndarray | float,
    earth_radius_miles: float = EARTH_RADIUS_MILES,
) -> pd.Series | np.ndarray:
    """Compute great-circle Haversine distance in statute miles.

    Safely handles identical coordinates (a clamped to [0, 1]) and propagates
    NaNs without raising domain errors.
    """
    lat1_r = np.radians(lat1)
    lon1_r = np.radians(lon1)
    lat2_r = np.radians(lat2)
    lon2_r = np.radians(lon2)

    dlat = lat2_r - lat1_r
    dlon = lon2_r - lon1_r

    a = np.sin(dlat / 2.0) ** 2 + np.cos(lat1_r) * np.cos(lat2_r) * np.sin(dlon / 2.0) ** 2
    a_clipped = np.clip(a, 0.0, 1.0)
    return 2.0 * earth_radius_miles * np.arcsin(np.sqrt(a_clipped))


def compute_bearing(
    lat1: pd.Series | np.ndarray | float,
    lon1: pd.Series | np.ndarray | float,
    lat2: pd.Series | np.ndarray | float,
    lon2: pd.Series | np.ndarray | float,
) -> pd.Series | np.ndarray:
    """Compute forward azimuth bearing in degrees [0, 360) from origin to destination."""
    lat1_r = np.radians(lat1)
    lat2_r = np.radians(lat2)
    dlon_r = np.radians(lon2 - lon1)

    y = np.sin(dlon_r) * np.cos(lat2_r)
    x = np.cos(lat1_r) * np.sin(lat2_r) - np.sin(lat1_r) * np.cos(lat2_r) * np.cos(dlon_r)
    bearing_deg = (np.degrees(np.arctan2(y, x)) + 360.0) % 360.0
    return bearing_deg


def build_distance_features(df: pd.DataFrame) -> pd.DataFrame:
    """Engineer protected distance features and weight-distance ratios."""
    out = pd.DataFrame(index=df.index)
    dist = np.maximum(df["distance_clean"].astype("float64"), MIN_DISTANCE_MILES)
    weight = np.maximum(df["weight_clean"].astype("float64"), MIN_WEIGHT_LBS)

    out["distance_clean"] = dist
    out["log_distance"] = np.log1p(dist)
    out["inverse_distance"] = 1.0 / dist
    out["distance_squared"] = dist ** 2
    out["distance_per_weight"] = dist / weight
    out["weight_per_distance"] = weight / dist
    return out


def build_weight_features(df: pd.DataFrame) -> pd.DataFrame:
    """Engineer cleaned weight features and domain indicators."""
    out = pd.DataFrame(index=df.index)
    weight = np.maximum(df["weight_clean"].astype("float64"), MIN_WEIGHT_LBS)

    out["weight_clean"] = weight
    out["weight_missing"] = df["weight_missing"].astype("int8")
    out["weight_was_negative"] = df["weight_was_negative"].astype("int8")
    out["log_weight"] = np.log1p(weight)
    out["weight_per_ton"] = weight / LBS_PER_TON
    out["weight_at_max_cap"] = (weight >= MAX_WEIGHT_CAP_LBS).astype("int8")
    return out


def build_geospatial_features(df: pd.DataFrame) -> pd.DataFrame:
    """Engineer Haversine, coordinate delta, bearing, and circuity features.

    Preserves NaNs gracefully whenever coordinates could not be resolved
    (``coords_missing == 1``) so no fake coordinate data is fabricated.
    """
    out = pd.DataFrame(index=df.index)
    p_lat = df["pickup_lat_clean"].astype("float64")
    p_lon = df["pickup_lon_clean"].astype("float64")
    d_lat = df["delivery_lat_clean"].astype("float64")
    d_lon = df["delivery_lon_clean"].astype("float64")
    dist = np.maximum(df["distance_clean"].astype("float64"), MIN_DISTANCE_MILES)

    out["pickup_lat_clean"] = p_lat
    out["pickup_lon_clean"] = p_lon
    out["delivery_lat_clean"] = d_lat
    out["delivery_lon_clean"] = d_lon
    out["coords_missing"] = df["coords_missing"].astype("int8")
    out["coords_from_lookup"] = df["coords_from_lookup"].astype("int8")

    valid_coords = p_lat.notna() & p_lon.notna() & d_lat.notna() & d_lon.notna()

    hav = compute_haversine_distance(p_lat, p_lon, d_lat, d_lon)
    lat_diff = d_lat - p_lat
    lon_diff = d_lon - p_lon
    bearing = compute_bearing(p_lat, p_lon, d_lat, d_lon)

    out["haversine_distance"] = pd.Series(hav, index=df.index, dtype="float64").where(valid_coords, np.nan)
    out["latitude_difference"] = lat_diff.where(valid_coords, np.nan)
    out["longitude_difference"] = lon_diff.where(valid_coords, np.nan)
    out["abs_latitude_difference"] = lat_diff.abs().where(valid_coords, np.nan)
    out["abs_longitude_difference"] = lon_diff.abs().where(valid_coords, np.nan)

    bearing_s = pd.Series(bearing, index=df.index, dtype="float64").where(valid_coords, np.nan)
    out["pickup_delivery_bearing"] = bearing_s
    out["bearing_sin"] = np.sin(np.radians(bearing_s)).where(valid_coords, np.nan)
    out["bearing_cos"] = np.cos(np.radians(bearing_s)).where(valid_coords, np.nan)

    # Safe circuity metrics (protect against near-zero Haversine distances)
    hav_safe_floor = np.maximum(out["haversine_distance"], MIN_HAVERSINE_MILES)
    raw_ratio_safe = dist / np.maximum(out["haversine_distance"], 1e-6)
    clipped_ratio = np.clip(dist / hav_safe_floor, 0.0, MAX_CIRCUITY_RATIO)

    out["distance_to_haversine_ratio"] = clipped_ratio.where(valid_coords, np.nan)
    out["circuity_excess"] = (dist - out["haversine_distance"]).where(valid_coords, np.nan)
    out["circuity_anomaly_flag"] = (
        valid_coords & (raw_ratio_safe > CIRCUITY_ANOMALY_THRESHOLD)
    ).astype("int8")
    return out


def build_temporal_features(df: pd.DataFrame) -> pd.DataFrame:
    """Extract consistent calendar and cyclical temporal features from ``date_dt``."""
    out = pd.DataFrame(index=df.index)
    dt = pd.to_datetime(df[PARSED_DATE_COL])

    out["year"] = dt.dt.year.astype("int32")
    out["month"] = dt.dt.month.astype("int8")
    out["day"] = dt.dt.day.astype("int8")
    out["day_of_week"] = dt.dt.day_of_week.astype("int8")
    out["week_of_year"] = dt.dt.isocalendar().week.astype("int16")
    out["is_weekend"] = (out["day_of_week"] >= 5).astype("int8")
    out["day_of_month"] = out["day"]
    out["day_of_year"] = dt.dt.day_of_year.astype("int16")
    out["is_midweek"] = out["day_of_week"].isin([1, 2, 3]).astype("int8")

    # Cyclical encodings preserve continuity at year/week boundaries
    out["month_sin"] = np.sin(2.0 * np.pi * out["month"] / 12.0)
    out["month_cos"] = np.cos(2.0 * np.pi * out["month"] / 12.0)
    out["dow_sin"] = np.sin(2.0 * np.pi * out["day_of_week"] / 7.0)
    out["dow_cos"] = np.cos(2.0 * np.pi * out["day_of_week"] / 7.0)
    return out


def build_market_features(df: pd.DataFrame) -> pd.DataFrame:
    """Assemble market features while preserving missingness for December inputs."""
    out = pd.DataFrame(index=df.index)
    mkt = df["market_index_clean"].astype("float64")
    qs = df["quote_signal_clean"].astype("float64")
    dist = df["distance_clean"].astype("float64")

    out["market_index_clean"] = mkt
    out["market_index_missing"] = df["market_index_missing"].astype("int8")
    out["quote_signal_clean"] = qs
    out["quote_signal_missing"] = df["quote_signal_missing"].astype("int8")
    out["distance_x_market_index"] = np.where(mkt.notna(), dist * mkt, np.nan)
    return out


@dataclass
class CategoricalFeatureEncoder:
    """Target-free categorical encoder resilient to unseen cities and lanes.

    Fits strictly on training records without touching any target values:
    - Known vocabulary & normalized frequencies for ``pickup``, ``delivery``, ``lane``.
    - Binary ``*_is_known`` flags (unseen cities get ``is_known = 0`` and ``freq = 0.0``).
    - Deterministic one-hot indicators for ``equipment`` with an ``eq_unknown`` fallback.
    """

    pickup_freq_map_: dict[str, float] = field(default_factory=dict)
    delivery_freq_map_: dict[str, float] = field(default_factory=dict)
    lane_freq_map_: dict[str, float] = field(default_factory=dict)
    is_fitted_: bool = False

    def fit(self, preprocessed_df: pd.DataFrame) -> "CategoricalFeatureEncoder":
        """Fit frequency tables from preprocessed training data only."""
        n_rows = len(preprocessed_df)
        if n_rows == 0:
            raise ValueError("Cannot fit CategoricalFeatureEncoder on an empty DataFrame.")

        self.pickup_freq_map_ = (
            preprocessed_df["pickup_clean"].value_counts(normalize=True).to_dict()
        )
        self.delivery_freq_map_ = (
            preprocessed_df["delivery_clean"].value_counts(normalize=True).to_dict()
        )
        self.lane_freq_map_ = (
            preprocessed_df["lane_clean"].value_counts(normalize=True).to_dict()
        )
        self.is_fitted_ = True
        return self

    def transform(self, preprocessed_df: pd.DataFrame) -> pd.DataFrame:
        """Transform normalized categoricals into leakage-free numeric encodings."""
        if not self.is_fitted_:
            raise RuntimeError("CategoricalFeatureEncoder must be fitted before transform().")

        out = pd.DataFrame(index=preprocessed_df.index)
        pickup = preprocessed_df["pickup_clean"]
        delivery = preprocessed_df["delivery_clean"]
        lane = preprocessed_df["lane_clean"]
        equipment = preprocessed_df["equipment_clean"]

        out["pickup_is_known"] = pickup.isin(self.pickup_freq_map_).astype("int8")
        out["delivery_is_known"] = delivery.isin(self.delivery_freq_map_).astype("int8")
        out["lane_is_known"] = lane.isin(self.lane_freq_map_).astype("int8")

        out["pickup_freq"] = pickup.map(self.pickup_freq_map_).fillna(0.0).astype("float64")
        out["delivery_freq"] = delivery.map(self.delivery_freq_map_).fillna(0.0).astype("float64")
        out["lane_freq"] = lane.map(self.lane_freq_map_).fillna(0.0).astype("float64")

        for eq_name, col_name in EQUIPMENT_SLUG_MAP.items():
            out[col_name] = (equipment == eq_name).astype("int8")
        out["eq_unknown"] = (~equipment.isin(EQUIPMENT_CATEGORIES)).astype("int8")
        return out


@dataclass
class FreightFeaturePipeline:
    """Unified, leakage-free preprocessing and feature engineering pipeline.

    Usage:
        pipeline = FreightFeaturePipeline().fit(train_df)
        train_features = pipeline.transform(train_df)
        val_features = pipeline.transform(val_df)
        dec_features = pipeline.transform(dec_df)
    """

    preprocessor: FreightPreprocessor = field(default_factory=FreightPreprocessor)
    categorical_encoder: CategoricalFeatureEncoder = field(
        default_factory=CategoricalFeatureEncoder
    )
    is_fitted_: bool = False

    def fit(self, train_df: pd.DataFrame) -> "FreightFeaturePipeline":
        """Fit preprocessing and categorical encoding strictly on training data."""
        preprocessed_train = self.preprocessor.fit_transform(train_df)
        self.categorical_encoder.fit(preprocessed_train)
        self.is_fitted_ = True
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Transform any supported dataset using fitted training state."""
        if not self.is_fitted_:
            raise RuntimeError("FreightFeaturePipeline must be fitted before transform().")

        cleaned = self.preprocessor.transform(df)

        feature_blocks = [
            build_distance_features(cleaned),
            build_weight_features(cleaned),
            build_geospatial_features(cleaned),
            build_temporal_features(cleaned),
            self.categorical_encoder.transform(cleaned),
            build_market_features(cleaned),
        ]
        engineered = pd.concat(feature_blocks, axis=1)

        # Preserve non-target metadata columns needed for traceability/debugging
        meta_cols = [c for c in ("load_id", "date", "pickup_clean", "delivery_clean", "equipment_clean", "lane_clean") if c in cleaned.columns]
        result = pd.concat([cleaned[meta_cols], engineered], axis=1)

        # Safety check: guarantee zero target-derived columns inside model features
        forbidden_present = set(FULL_MODEL_FEATURES) & set(TARGET_DERIVED_FORBIDDEN_COLS)
        if forbidden_present:
            raise AssertionError(f"Leakage detected in feature schema: {forbidden_present}")

        return result

    def fit_transform(self, train_df: pd.DataFrame) -> pd.DataFrame:
        """Fit on training data and return engineered training features."""
        return self.fit(train_df).transform(train_df)

    @staticmethod
    def select_feature_matrix(
        transformed_df: pd.DataFrame,
        feature_set: Literal["universal", "full"] = "universal",
    ) -> pd.DataFrame:
        """Return strictly ordered model input columns with leakage checks.

        - ``universal``: features present across train, validation, and December.
        - ``full``: includes ``market_index`` and ``quote_signal`` features.
        """
        cols = (
            list(UNIVERSAL_MODEL_FEATURES)
            if feature_set == "universal"
            else list(FULL_MODEL_FEATURES)
        )
        missing_cols = [c for c in cols if c not in transformed_df.columns]
        if missing_cols:
            raise KeyError(f"Missing expected engineered columns: {missing_cols}")

        forbidden = set(cols) & set(TARGET_DERIVED_FORBIDDEN_COLS)
        if forbidden:
            raise AssertionError(f"Target-derived columns found in feature matrix: {forbidden}")

        return transformed_df[cols].copy()


def compute_target_formulations(df: pd.DataFrame) -> pd.DataFrame:
    """Compute Approach A (posted_rate) and Approach B (rate_per_mile) on labeled data.

    Only for offline target analysis/training label construction; never passed into
    model feature matrices.
    """
    if TARGET_COL not in df.columns:
        raise KeyError(f"Labeled DataFrame must contain {TARGET_COL!r}.")
    if "distance" not in df.columns:
        raise KeyError("DataFrame must contain 'distance' to compute rate_per_mile.")

    posted_rate = to_finite_numeric(df[TARGET_COL])
    distance = np.maximum(to_finite_numeric(df["distance"]), MIN_DISTANCE_MILES)
    rate_per_mile = posted_rate / distance

    return pd.DataFrame(
        {
            TARGET_COL: posted_rate,
            ALT_TARGET_COL: rate_per_mile,
            "log_posted_rate": np.log1p(np.maximum(posted_rate, 0.0)),
        },
        index=df.index,
    )


def reconstruct_rate_from_rpm(
    predicted_rpm: pd.Series | np.ndarray,
    distance: pd.Series | np.ndarray,
) -> np.ndarray:
    """Convert Approach B (rate_per_mile) predictions back into total posted_rate USD."""
    rpm_arr = np.asarray(predicted_rpm, dtype="float64")
    dist_arr = np.asarray(distance, dtype="float64")
    return rpm_arr * dist_arr


def _generate_phase2_diagnostic_charts(
    train_raw: pd.DataFrame,
    train_feat: pd.DataFrame,
    out_dir: Path,
) -> list[str]:
    """Create Phase 2 diagnostic visualizations without model training."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "#fafafa",
            "axes.edgecolor": "#cccccc",
            "axes.grid": True,
            "grid.alpha": 0.35,
            "grid.linestyle": "--",
            "font.size": 10,
            "axes.titlesize": 11.5,
            "axes.titleweight": "bold",
        }
    )
    saved: list[str] = []

    # 1. Negative weight vs positive weight distribution verification
    w_raw = to_finite_numeric(train_raw["weight"])
    pos_w = w_raw[w_raw > 0]
    abs_neg_w = w_raw[w_raw < 0].abs()
    rate = to_finite_numeric(train_raw[TARGET_COL])

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.8))
    axes[0].hist(pos_w, bins=35, density=True, alpha=0.55, color="#1f4e78", label=f"Positive weight (n={len(pos_w):,})")
    axes[0].hist(abs_neg_w, bins=25, density=True, alpha=0.55, color="#d95f02", label=f"|Negative weight| (n={len(abs_neg_w):,})")
    axes[0].axvline(pos_w.median(), color="#1f4e78", linestyle="--", linewidth=1.6, label=f"Pos median: {pos_w.median():,.0f} lb")
    axes[0].axvline(abs_neg_w.median(), color="#d95f02", linestyle=":", linewidth=1.8, label=f"|Neg| median: {abs_neg_w.median():,.0f} lb")
    axes[0].set_title("Weight Magnitude: Positive vs |Negative| Records")
    axes[0].set_xlabel("Weight (lbs)")
    axes[0].set_ylabel("Density")
    axes[0].legend(fontsize=8.5)

    groups = [
        rate[w_raw > 0].dropna().values,
        rate[w_raw < 0].dropna().values,
        rate[w_raw.isna()].dropna().values,
    ]
    bp = axes[1].boxplot(
        groups,
        tick_labels=["Positive\nWeight", "Negative\nWeight", "Missing\nWeight"],
        patch_artist=True,
        showfliers=False,
    )
    for patch, color in zip(bp["boxes"], ["#1f4e78", "#d95f02", "#7f8c8d"]):
        patch.set_facecolor(color)
        patch.set_alpha(0.65)
    axes[1].set_title("Posted Rate by Weight Validity Group (Outliers Hidden)")
    axes[1].set_ylabel("Posted Rate (USD)")
    fig.tight_layout()
    p1 = out_dir / "01_negative_weight_distribution.png"
    fig.savefig(p1, dpi=150, bbox_inches="tight")
    plt.close(fig)
    saved.append(str(p1))

    # 2. Causal market_index imputation accuracy benchmark on observed training rows
    tr_dt = pd.to_datetime(train_raw["date"]).dt.normalize()
    mkt_obs = pd.DataFrame({"date_dt": tr_dt, "mkt": to_finite_numeric(train_raw["market_index"])}).dropna()
    daily_med = mkt_obs.groupby("date_dt")["mkt"].median().sort_index()
    prior_1d = daily_med.shift(1).ffill()
    prior_7d = daily_med.shift(1).rolling(7, min_periods=1).median()
    global_med = float(mkt_obs["mkt"].median())

    eval_df = mkt_obs.assign(
        prior_1d=mkt_obs["date_dt"].map(prior_1d),
        prior_7d=mkt_obs["date_dt"].map(prior_7d),
        global_med=global_med,
    ).dropna()

    methods = ["Causal Prior-Day\nMedian (Selected)", "Causal 7-Day\nRolling Median", "Global Training\nMedian"]
    maes = [
        float(np.abs(eval_df["mkt"] - eval_df["prior_1d"]).mean()),
        float(np.abs(eval_df["mkt"] - eval_df["prior_7d"]).mean()),
        float(np.abs(eval_df["mkt"] - eval_df["global_med"]).mean()),
    ]
    rmses = [
        float(np.sqrt(((eval_df["mkt"] - eval_df["prior_1d"]) ** 2).mean())),
        float(np.sqrt(((eval_df["mkt"] - eval_df["prior_7d"]) ** 2).mean())),
        float(np.sqrt(((eval_df["mkt"] - eval_df["global_med"]) ** 2).mean())),
    ]

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.8))
    x = np.arange(len(methods))
    w = 0.35
    b1 = axes[0].bar(x - w / 2, maes, width=w, color="#1f4e78", label="MAE")
    b2 = axes[0].bar(x + w / 2, rmses, width=w, color="#2e8b57", label="RMSE")
    axes[0].bar_label(b1, fmt="%.4f", padding=3, fontsize=8.5)
    axes[0].bar_label(b2, fmt="%.4f", padding=3, fontsize=8.5)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(methods)
    axes[0].set_ylim(0, max(rmses) * 1.25)
    axes[0].set_ylabel("Imputation Error (market_index units)")
    axes[0].set_title("Causal Market Index Imputation Error Comparison")
    axes[0].legend()

    axes[1].plot(daily_med.index, daily_med.values, color="#1f4e78", linewidth=1.6, label="Observed Daily Median")
    axes[1].plot(prior_1d.index, prior_1d.values, color="#d95f02", linewidth=1.2, alpha=0.85, linestyle="--", label="Causal Prior-Day Estimate")
    axes[1].axhline(global_med, color="#7f8c8d", linestyle=":", linewidth=1.5, label=f"Global Median ({global_med:.3f})")
    axes[1].set_title("Daily Market Index Trajectory vs Causal Prior-Day Estimate")
    axes[1].set_ylabel("market_index")
    axes[1].tick_params(axis="x", rotation=30)
    axes[1].legend(fontsize=8.5)
    fig.tight_layout()
    p2 = out_dir / "02_market_imputation_comparison.png"
    fig.savefig(p2, dpi=150, bbox_inches="tight")
    plt.close(fig)
    saved.append(str(p2))

    # 3. Target formulation comparison: posted_rate vs rate_per_mile across distance deciles
    targets = compute_target_formulations(train_raw)
    comp = pd.DataFrame(
        {
            "distance": train_feat["distance_clean"],
            "posted_rate": targets[TARGET_COL],
            "rate_per_mile": targets[ALT_TARGET_COL],
        }
    )
    comp["dist_decile"] = pd.qcut(comp["distance"], 10)
    dec_stats = comp.groupby("dist_decile", observed=False).agg(
        dist_med=("distance", "median"),
        rate_std=("posted_rate", "std"),
        rpm_std=("rate_per_mile", "std"),
        rpm_med=("rate_per_mile", "median"),
    )

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.8))
    ax0_r = axes[0].twinx()
    l1 = axes[0].plot(dec_stats["dist_med"], dec_stats["rate_std"], marker="o", color="#c0392b", linewidth=2.2, label="Std(posted_rate) [USD]")
    l2 = ax0_r.plot(dec_stats["dist_med"], dec_stats["rpm_std"], marker="s", color="#2e8b57", linewidth=2.2, label="Std(rate_per_mile) [USD/mi]")
    axes[0].set_title("Target Heteroskedasticity Across Distance Deciles")
    axes[0].set_xlabel("Median Distance in Decile (miles)")
    axes[0].set_ylabel("Std of posted_rate (USD)", color="#c0392b")
    ax0_r.set_ylabel("Std of rate_per_mile (USD/mi)", color="#2e8b57")
    lines = l1 + l2
    axes[0].legend(lines, [l.get_label() for l in lines], loc="center right", fontsize=8.5)

    axes[1].plot(dec_stats["dist_med"], dec_stats["rpm_med"], marker="o", color="#1f4e78", linewidth=2.2)
    axes[1].set_title("Economies of Scale: Median Rate per Mile vs Distance")
    axes[1].set_xlabel("Median Distance in Decile (miles)")
    axes[1].set_ylabel("Median Rate per Mile (USD/mi)")
    fig.tight_layout()
    p3 = out_dir / "03_target_formulation_comparison.png"
    fig.savefig(p3, dpi=150, bbox_inches="tight")
    plt.close(fig)
    saved.append(str(p3))

    return saved


def run_phase2_verification(
    data_dir: Path = DATA_DIR,
    outputs_dir: Path = OUTPUTS_DIR,
    charts_dir: Path | None = None,
) -> dict[str, Any]:
    """Execute the Phase 2 pipeline on train, validation, and December datasets.

    Fits strictly on ``train_test`` and transforms ``train_test``, ``validation``,
    and ``december`` without training any machine learning models.
    """
    if charts_dir is None:
        charts_dir = REPORTS_DIR / "phase2"

    train_raw = load_raw_dataset("train_test", data_dir=data_dir)
    val_raw = load_raw_dataset("validation", data_dir=data_dir)
    dec_raw = load_raw_dataset("december", data_dir=data_dir)

    pipeline = FreightFeaturePipeline().fit(train_raw)
    train_feat = pipeline.transform(train_raw)
    val_feat = pipeline.transform(val_raw)
    dec_feat = pipeline.transform(dec_raw)

    summary: dict[str, Any] = {
        "universal_feature_count": len(UNIVERSAL_MODEL_FEATURES),
        "full_feature_count": len(FULL_MODEL_FEATURES),
        "known_cities_count": len(pipeline.preprocessor.city_coordinates_),
        "datasets": {},
        "weight_analysis_train": analyze_weight_distributions(train_raw),
        "weight_analysis_validation": analyze_weight_distributions(val_raw),
        "december_coordinate_resolution": {
            "rows": int(len(dec_feat)),
            "coords_from_lookup_count": int(dec_feat["coords_from_lookup"].sum()),
            "coords_missing_count": int(dec_feat["coords_missing"].sum()),
            "haversine_distance_miles": float(dec_feat["haversine_distance"].iloc[0]),
            "supplied_distance_miles": float(dec_feat["distance_clean"].iloc[0]),
            "circuity_ratio": float(dec_feat["distance_to_haversine_ratio"].iloc[0]),
        },
        "charts": _generate_phase2_diagnostic_charts(train_raw, train_feat, charts_dir),
    }

    for name, feat_df in [
        ("train_test", train_feat),
        ("validation", val_feat),
        ("december", dec_feat),
    ]:
        x_univ = pipeline.select_feature_matrix(feat_df, feature_set="universal")
        x_full = pipeline.select_feature_matrix(feat_df, feature_set="full")

        univ_nans = int(x_univ.isna().sum().sum())
        univ_infs = int((~np.isfinite(x_univ.to_numpy(dtype="float64"))).sum())
        full_nan_cols = {
            col: int(cnt)
            for col, cnt in x_full.isna().sum().items()
            if cnt > 0
        }

        summary["datasets"][name] = {
            "rows": int(len(feat_df)),
            "universal_shape": list(x_univ.shape),
            "full_shape": list(x_full.shape),
            "universal_nan_count": univ_nans,
            "universal_inf_count": univ_infs,
            "full_nan_columns": full_nan_cols,
            "unseen_pickup_rows": int((feat_df["pickup_is_known"] == 0).sum()),
            "unseen_delivery_rows": int((feat_df["delivery_is_known"] == 0).sum()),
            "unseen_lane_rows": int((feat_df["lane_is_known"] == 0).sum()),
            "circuity_anomaly_rows": int((feat_df["circuity_anomaly_flag"] == 1).sum()),
        }

    outputs_dir.mkdir(parents=True, exist_ok=True)
    summary_path = outputs_dir / "phase2_verification_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    summary["summary_path"] = str(summary_path)
    return summary


def main() -> None:
    summary = run_phase2_verification()
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

