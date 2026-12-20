"""Reusable, leakage-free data cleaning and preprocessing for freight rate data.

Responsibilities:
- Read-only CSV loading across train_test, validation, and December schemas.
- Safe data type conversion (dates, numericals, normalized categoricals).
- Missing-value handling with explicit missingness indicator flags.
- Strictly causal chronological imputation for ``market_index`` (no future leakage).
- Equipment-aware median imputation for ``weight`` fitted on training data only.
- Negative ``weight`` sign-flip correction (preserving raw ``weight`` untouched)
  plus distribution comparison utilities to verify the sign-flip hypothesis.
- Historical city-coordinate lookup fitted on training data only for December
  compatibility without fabricating unavailable market/quote columns.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import re
from typing import Any

import numpy as np
import pandas as pd

from src.config import (
    DATA_DIR,
    DATE_COL,
    DECEMBER_REQUIRED_COLS,
    EQUIPMENT_CANONICAL_MAP,
    ID_COL,
    MIN_DISTANCE_MILES,
    MIN_WEIGHT_LBS,
    PARSED_DATE_COL,
    RAW_CATEGORICAL_COLS,
    RAW_COORDINATE_COLS,
    RAW_MARKET_COLS,
    TRAIN_REQUIRED_COLS,
    UNKNOWN_CATEGORY_TOKEN,
    VALIDATION_REQUIRED_COLS,
    resolve_data_path,
)

_WHITESPACE_RE = re.compile(r"\s+")


def load_raw_dataset(
    dataset_key: str,
    data_dir: Path = DATA_DIR,
) -> pd.DataFrame:
    """Load a raw CSV dataset read-only without mutating the source file."""
    path = resolve_data_path(dataset_key, data_dir=data_dir)
    return pd.read_csv(path)


def detect_schema_mode(df: pd.DataFrame) -> str:
    """Infer dataset schema mode ('train', 'validation', or 'december')."""
    cols = set(df.columns)
    if set(TRAIN_REQUIRED_COLS).issubset(cols):
        return "train"
    if set(VALIDATION_REQUIRED_COLS).issubset(cols):
        return "validation"
    if set(DECEMBER_REQUIRED_COLS).issubset(cols):
        return "december"
    missing_dec = sorted(set(DECEMBER_REQUIRED_COLS) - cols)
    raise ValueError(
        f"Input DataFrame does not match any supported schema. "
        f"Missing core columns: {missing_dec}"
    )


def normalize_text_series(
    series: pd.Series,
    fallback: str = UNKNOWN_CATEGORY_TOKEN,
) -> pd.Series:
    """Normalize string categories cleanly without mutating the input Series."""
    cleaned = series.astype("string").str.strip()
    cleaned = cleaned.str.replace(_WHITESPACE_RE, " ", regex=True)
    cleaned = cleaned.replace({"": pd.NA, "nan": pd.NA, "None": pd.NA, "NULL": pd.NA, "null": pd.NA})
    return cleaned.fillna(fallback).astype(str)


def normalize_equipment_series(series: pd.Series) -> pd.Series:
    """Normalize equipment strings into canonical labels while preserving unknowns."""
    base = normalize_text_series(series, fallback=UNKNOWN_CATEGORY_TOKEN)
    lowered = base.str.lower()
    mapped = lowered.map(EQUIPMENT_CANONICAL_MAP)
    return mapped.where(mapped.notna(), base).astype(str)


def to_finite_numeric(series: pd.Series) -> pd.Series:
    """Convert Series to float64, coercing invalid strings and +/-inf to NaN."""
    numeric = pd.to_numeric(series, errors="coerce").astype("float64")
    return numeric.where(np.isfinite(numeric), np.nan)


def parse_date_column(series: pd.Series) -> pd.Series:
    """Parse date column to datetime64[ns], failing clearly on unparseable rows."""
    parsed = pd.to_datetime(series, errors="coerce")
    if parsed.isna().any():
        bad_count = int(parsed.isna().sum())
        raise ValueError(f"Found {bad_count} invalid or missing '{DATE_COL}' values.")
    return parsed


def analyze_weight_distributions(df: pd.DataFrame) -> dict[str, Any]:
    """Compare positive weights against abs(negative weights) and missing weights.

    Does not mutate ``df``. Useful for validating whether negative weights represent
    sign-flip data entry errors rather than a distinct physical shipment population.
    """
    if "weight" not in df.columns:
        raise KeyError("DataFrame must contain raw 'weight' column.")

    w = to_finite_numeric(df["weight"])
    pos_mask = w > 0
    neg_mask = w < 0
    zero_mask = w == 0
    miss_mask = w.isna()

    def _summary(values: pd.Series) -> dict[str, float | int | None]:
        if values.empty:
            return {
                "count": 0,
                "mean": None,
                "std": None,
                "median": None,
                "p25": None,
                "p75": None,
                "min": None,
                "max": None,
            }
        return {
            "count": int(values.shape[0]),
            "mean": float(values.mean()),
            "std": float(values.std(ddof=1)) if len(values) > 1 else 0.0,
            "median": float(values.median()),
            "p25": float(values.quantile(0.25)),
            "p75": float(values.quantile(0.75)),
            "min": float(values.min()),
            "max": float(values.max()),
        }

    result: dict[str, Any] = {
        "positive": _summary(w[pos_mask]),
        "abs_negative": _summary(w[neg_mask].abs()),
        "zero_count": int(zero_mask.sum()),
        "missing_count": int(miss_mask.sum()),
    }

    if "posted_rate" in df.columns:
        rates = to_finite_numeric(df["posted_rate"])
        result["posted_rate_positive"] = _summary(rates[pos_mask].dropna())
        result["posted_rate_negative"] = _summary(rates[neg_mask].dropna())
        result["posted_rate_missing"] = _summary(rates[miss_mask].dropna())

    return result


@dataclass
class FreightPreprocessor:
    """Leakage-free preprocessor fitted strictly on a training partition.

    Attributes fitted from training data only:
    - ``weight_median_by_equipment_``: Median cleaned positive weight per equipment.
    - ``global_weight_median_``: Fallback global median cleaned positive weight.
    - ``global_distance_median_``: Fallback median distance for invalid/missing inputs.
    - ``train_daily_market_median_``: Chronological daily median ``market_index`` series.
    - ``earliest_train_market_median_``: Fallback for missing rows on the first train day.
    - ``last_train_market_median_``: Last observed daily median from training.
    - ``global_market_median_``: Global training ``market_index`` median fallback.
    - ``global_quote_signal_median_``: Global training ``quote_signal`` median fallback.
    - ``city_coordinates_``: Mapping ``city -> (lat, lon)`` from training observations.
    """

    weight_median_by_equipment_: dict[str, float] = field(default_factory=dict)
    global_weight_median_: float = 31_500.0
    global_distance_median_: float = 950.0
    train_daily_market_median_: pd.Series = field(
        default_factory=lambda: pd.Series(dtype="float64")
    )
    train_max_date_: pd.Timestamp | None = None
    earliest_train_market_median_: float = 1.0
    last_train_market_median_: float = 1.0
    global_market_median_: float = 1.0
    global_quote_signal_median_: float = 2.0
    city_coordinates_: dict[str, tuple[float, float]] = field(default_factory=dict)
    is_fitted_: bool = False

    def fit(self, train_df: pd.DataFrame) -> "FreightPreprocessor":
        """Learn imputation statistics and city coordinates from training data only."""
        detect_schema_mode(train_df)
        work = train_df.copy()

        # Parse dates and normalize equipment strings
        date_dt = parse_date_column(work[DATE_COL])
        equipment_clean = normalize_equipment_series(work["equipment"])

        # 1. Weight statistics (computed after sign-flip correction on non-missing rows)
        raw_weight = to_finite_numeric(work["weight"])
        valid_weight = raw_weight.abs()
        valid_weight = valid_weight.where(valid_weight > 0, np.nan)
        self.global_weight_median_ = float(valid_weight.median())
        if not np.isfinite(self.global_weight_median_):
            raise ValueError("Training data has no valid weight observations.")

        weight_frame = pd.DataFrame(
            {"equipment": equipment_clean, "weight_abs": valid_weight}
        )
        eq_medians = weight_frame.groupby("equipment")["weight_abs"].median().dropna()
        self.weight_median_by_equipment_ = {
            str(k): float(v) for k, v in eq_medians.items()
        }

        # 2. Distance fallback statistic
        raw_distance = to_finite_numeric(work["distance"])
        valid_distance = raw_distance.where(raw_distance > 0, np.nan)
        self.global_distance_median_ = float(valid_distance.median())
        if not np.isfinite(self.global_distance_median_):
            raise ValueError("Training data has no valid positive distance observations.")

        # 3. Market index chronological statistics (training only)
        if "market_index" in work.columns:
            mkt = to_finite_numeric(work["market_index"])
            mkt_df = pd.DataFrame({"date_dt": date_dt.dt.normalize(), "market_index": mkt})
            daily_med = (
                mkt_df.groupby("date_dt", sort=True)["market_index"]
                .median()
                .dropna()
                .sort_index()
            )
            self.train_daily_market_median_ = daily_med
            self.train_max_date_ = pd.Timestamp(date_dt.dt.normalize().max())
            self.global_market_median_ = float(mkt.median()) if mkt.notna().any() else 1.0
            if not daily_med.empty:
                self.earliest_train_market_median_ = float(daily_med.iloc[0])
                self.last_train_market_median_ = float(daily_med.iloc[-1])
            else:
                self.earliest_train_market_median_ = self.global_market_median_
                self.last_train_market_median_ = self.global_market_median_

        # 4. Quote signal fallback statistic (training only)
        if "quote_signal" in work.columns:
            qs = to_finite_numeric(work["quote_signal"])
            if qs.notna().any():
                self.global_quote_signal_median_ = float(qs.median())

        # 5. Deterministic historical city -> (lat, lon) lookup (training only)
        self.city_coordinates_ = self._fit_city_coordinates(work)
        self.is_fitted_ = True
        return self

    @staticmethod
    def _fit_city_coordinates(df: pd.DataFrame) -> dict[str, tuple[float, float]]:
        """Extract unique city -> (lat, lon) pairs from training pickup & delivery."""
        if not set(RAW_COORDINATE_COLS).issubset(df.columns):
            return {}

        pickup_df = pd.DataFrame(
            {
                "city": normalize_text_series(df["pickup"]),
                "lat": to_finite_numeric(df["pickup_lat"]),
                "lon": to_finite_numeric(df["pickup_lon"]),
            }
        )
        delivery_df = pd.DataFrame(
            {
                "city": normalize_text_series(df["delivery"]),
                "lat": to_finite_numeric(df["delivery_lat"]),
                "lon": to_finite_numeric(df["delivery_lon"]),
            }
        )
        combined = pd.concat([pickup_df, delivery_df], ignore_index=True)
        combined = combined[combined["city"] != UNKNOWN_CATEGORY_TOKEN].dropna(
            subset=["lat", "lon"]
        )
        if combined.empty:
            return {}

        grouped = combined.groupby("city")[["lat", "lon"]].median()
        return {
            str(city): (float(row["lat"]), float(row["lon"]))
            for city, row in grouped.iterrows()
        }

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Apply cleaning, type conversion, and leakage-free imputation to a copy of df."""
        if not self.is_fitted_:
            raise RuntimeError("FreightPreprocessor must be fitted before calling transform().")

        detect_schema_mode(df)
        out = df.copy()

        # Preserve row index & original columns untouched; add cleaned columns alongside
        out[PARSED_DATE_COL] = parse_date_column(out[DATE_COL])

        # Normalize categoricals safely
        out["pickup_clean"] = normalize_text_series(out["pickup"])
        out["delivery_clean"] = normalize_text_series(out["delivery"])
        out["equipment_clean"] = normalize_equipment_series(out["equipment"])
        out["lane_clean"] = out["pickup_clean"] + " -> " + out["delivery_clean"]

        # Clean distance safely (preserve raw 'distance')
        dist_num = to_finite_numeric(out["distance"])
        dist_invalid = dist_num.isna() | (dist_num <= 0)
        out["distance_clean"] = dist_num.where(~dist_invalid, self.global_distance_median_)
        out["distance_clean"] = np.maximum(out["distance_clean"], MIN_DISTANCE_MILES)

        # Clean weight: flag missing & negative, apply abs(), impute with train medians
        raw_weight = to_finite_numeric(out["weight"])
        out["weight_missing"] = raw_weight.isna().astype("int8")
        out["weight_was_negative"] = (raw_weight.notna() & (raw_weight < 0)).astype("int8")

        weight_abs = raw_weight.abs()
        # Treat unexpected zero weight as missing/invalid for imputation safety
        zero_or_missing = weight_abs.isna() | (weight_abs <= 0)
        eq_fill = (
            out["equipment_clean"]
            .map(self.weight_median_by_equipment_)
            .fillna(self.global_weight_median_)
        )
        out["weight_clean"] = weight_abs.where(~zero_or_missing, eq_fill)
        out["weight_clean"] = np.maximum(out["weight_clean"], MIN_WEIGHT_LBS)

        # Resolve coordinates (preserve raw coordinates if present; lookup if missing/absent)
        out = self._resolve_coordinates(out)

        # Handle market_index & quote_signal without fabricating December values
        out = self._handle_market_columns(out)

        return out

    def fit_transform(self, train_df: pd.DataFrame) -> pd.DataFrame:
        """Fit on training data and transform it."""
        return self.fit(train_df).transform(train_df)

    def _resolve_coordinates(self, out: pd.DataFrame) -> pd.DataFrame:
        """Resolve pickup/delivery coordinates using observed values or train lookup."""
        has_coord_cols = set(RAW_COORDINATE_COLS).issubset(out.columns)

        if has_coord_cols:
            p_lat = to_finite_numeric(out["pickup_lat"])
            p_lon = to_finite_numeric(out["pickup_lon"])
            d_lat = to_finite_numeric(out["delivery_lat"])
            d_lon = to_finite_numeric(out["delivery_lon"])
        else:
            p_lat = pd.Series(np.nan, index=out.index, dtype="float64")
            p_lon = pd.Series(np.nan, index=out.index, dtype="float64")
            d_lat = pd.Series(np.nan, index=out.index, dtype="float64")
            d_lon = pd.Series(np.nan, index=out.index, dtype="float64")

        lookup_p_lat = out["pickup_clean"].map(
            lambda c: self.city_coordinates_[c][0] if c in self.city_coordinates_ else np.nan
        )
        lookup_p_lon = out["pickup_clean"].map(
            lambda c: self.city_coordinates_[c][1] if c in self.city_coordinates_ else np.nan
        )
        lookup_d_lat = out["delivery_clean"].map(
            lambda c: self.city_coordinates_[c][0] if c in self.city_coordinates_ else np.nan
        )
        lookup_d_lon = out["delivery_clean"].map(
            lambda c: self.city_coordinates_[c][1] if c in self.city_coordinates_ else np.nan
        )

        p_need = p_lat.isna() | p_lon.isna()
        d_need = d_lat.isna() | d_lon.isna()

        p_lat_final = p_lat.where(~p_need, lookup_p_lat)
        p_lon_final = p_lon.where(~p_need, lookup_p_lon)
        d_lat_final = d_lat.where(~d_need, lookup_d_lat)
        d_lon_final = d_lon.where(~d_need, lookup_d_lon)

        p_resolved_from_lookup = p_need & p_lat_final.notna() & p_lon_final.notna()
        d_resolved_from_lookup = d_need & d_lat_final.notna() & d_lon_final.notna()

        out["pickup_lat_clean"] = p_lat_final.astype("float64")
        out["pickup_lon_clean"] = p_lon_final.astype("float64")
        out["delivery_lat_clean"] = d_lat_final.astype("float64")
        out["delivery_lon_clean"] = d_lon_final.astype("float64")
        out["coords_from_lookup"] = (
            p_resolved_from_lookup | d_resolved_from_lookup
        ).astype("int8")
        out["coords_missing"] = (
            out["pickup_lat_clean"].isna()
            | out["pickup_lon_clean"].isna()
            | out["delivery_lat_clean"].isna()
            | out["delivery_lon_clean"].isna()
        ).astype("int8")
        return out

    def _handle_market_columns(self, out: pd.DataFrame) -> pd.DataFrame:
        """Handle market_index (causal imputation) and quote_signal without fabrication."""
        # --- market_index ---
        if "market_index" not in out.columns:
            # December inputs omit market_index: preserve missingness, do NOT invent values
            out["market_index_missing"] = np.int8(1)
            out["market_index_clean"] = np.nan
        else:
            raw_mkt = to_finite_numeric(out["market_index"])
            out["market_index_missing"] = raw_mkt.isna().astype("int8")
            imputed_by_date = self._causal_prior_day_market_impute(
                out[PARSED_DATE_COL].dt.normalize(),
                raw_mkt,
            )
            out["market_index_clean"] = raw_mkt.where(raw_mkt.notna(), imputed_by_date)

        # --- quote_signal ---
        if "quote_signal" not in out.columns:
            # December inputs omit quote_signal: preserve missingness, do NOT invent values
            out["quote_signal_missing"] = np.int8(1)
            out["quote_signal_clean"] = np.nan
        else:
            raw_qs = to_finite_numeric(out["quote_signal"])
            out["quote_signal_missing"] = raw_qs.isna().astype("int8")
            out["quote_signal_clean"] = raw_qs.fillna(self.global_quote_signal_median_)

        return out

    def _causal_prior_day_market_impute(
        self,
        dates_norm: pd.Series,
        raw_mkt: pd.Series,
    ) -> pd.Series:
        """Impute missing market_index using strictly prior observed dates (< t).

        For any date t:
        1. Look up the most recent strictly prior date (< t) in the input batch
           that has at least one observed market_index value.
        2. If no prior date in the batch exists (e.g., first date of training or a
           single-row inference call), fall back to the fitted training daily median
           strictly before t (for dates within/before the training window) or
           ``last_train_market_median_`` (for dates after the training window).
        3. Only on the earliest training date with no prior history does it fall
           back to ``earliest_train_market_median_`` (observed same-day training
           median, never future months).
        """
        tmp = pd.DataFrame({"date": dates_norm, "mkt": raw_mkt})
        batch_daily = (
            tmp.groupby("date", sort=True)["mkt"]
            .median()
            .sort_index()
        )
        # Strictly causal shift(1) then forward-fill across sorted calendar dates
        batch_prior = batch_daily.shift(1).ffill()

        unique_dates = pd.DatetimeIndex(dates_norm.unique()).sort_values()
        date_fill_map: dict[pd.Timestamp, float] = {}

        for dt in unique_dates:
            val = batch_prior.get(dt, np.nan)
            if pd.notna(val) and np.isfinite(val):
                date_fill_map[dt] = float(val)
                continue

            # Fallback using training history strictly before dt (no future leakage)
            if not self.train_daily_market_median_.empty:
                prior_train = self.train_daily_market_median_[
                    self.train_daily_market_median_.index < dt
                ]
                if not prior_train.empty:
                    date_fill_map[dt] = float(prior_train.iloc[-1])
                    continue
                if self.train_max_date_ is not None and dt > self.train_max_date_:
                    date_fill_map[dt] = self.last_train_market_median_
                    continue

            date_fill_map[dt] = self.earliest_train_market_median_

        return dates_norm.map(date_fill_map).astype("float64")
