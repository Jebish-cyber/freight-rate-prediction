"""Centralized configuration for the Freight Rate Prediction pipeline.

Defines project paths, dataset filename resolution (supporting both underscored
and hyphenated CSV names on disk), schema contracts across training, validation,
and December datasets, numerical safety constants, and canonical feature groups.
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

# ---------------------------------------------------------------------------
# Project Directory Paths (Windows-safe via pathlib.Path)
# ---------------------------------------------------------------------------
PROJECT_ROOT: Path = Path(__file__).resolve().parents[1]
DATA_DIR: Path = PROJECT_ROOT / "data"
SRC_DIR: Path = PROJECT_ROOT / "src"
MODELS_DIR: Path = PROJECT_ROOT / "models"
OUTPUTS_DIR: Path = PROJECT_ROOT / "outputs"
REPORTS_DIR: Path = PROJECT_ROOT / "reports"
EDA_REPORTS_DIR: Path = REPORTS_DIR / "eda"
PHASE2_REPORT_PATH: Path = REPORTS_DIR / "phase2_preprocessing_report.md"

DATA_FILE_CANDIDATES: dict[str, tuple[str, ...]] = {
    "train_test": ("train_test.csv", "train-test.csv"),
    "validation": ("validation.csv",),
    "template": (
        "validation_predictions_template.csv",
        "validation-predictions-template.csv",
    ),
    "december": ("december_chart_inputs.csv", "december-chart-inputs.csv"),
}


def resolve_data_path(
    dataset_key: str,
    data_dir: Path = DATA_DIR,
) -> Path:
    """Resolve an existing CSV path for a dataset key without modifying source files."""
    if dataset_key not in DATA_FILE_CANDIDATES:
        raise KeyError(f"Unknown dataset key: {dataset_key!r}")
    candidates = DATA_FILE_CANDIDATES[dataset_key]
    for filename in candidates:
        candidate_path = data_dir / filename
        if candidate_path.is_file():
            return candidate_path
    raise FileNotFoundError(
        f"None of {candidates} found in {data_dir}"
    )


def resolve_candidate_path(data_dir: Path, candidates: Iterable[str]) -> Path:
    """Return the first existing file path among explicit candidate filenames."""
    candidate_list = tuple(candidates)
    for filename in candidate_list:
        candidate_path = data_dir / filename
        if candidate_path.is_file():
            return candidate_path
    raise FileNotFoundError(f"None of {candidate_list} found in {data_dir}")


# ---------------------------------------------------------------------------
# Core Schema & Column Definitions
# ---------------------------------------------------------------------------
ID_COL: str = "load_id"
DATE_COL: str = "date"
PARSED_DATE_COL: str = "date_dt"
TARGET_COL: str = "posted_rate"
ALT_TARGET_COL: str = "rate_per_mile"
PREDICTION_COL: str = "predicted_rate"

RAW_CATEGORICAL_COLS: tuple[str, ...] = ("pickup", "delivery", "equipment")
RAW_COORDINATE_COLS: tuple[str, ...] = (
    "pickup_lat",
    "pickup_lon",
    "delivery_lat",
    "delivery_lon",
)
RAW_MARKET_COLS: tuple[str, ...] = ("market_index", "quote_signal")
RAW_CORE_NUMERICAL_COLS: tuple[str, ...] = ("distance", "weight")

TRAIN_REQUIRED_COLS: tuple[str, ...] = (
    ID_COL,
    "pickup",
    "delivery",
    *RAW_COORDINATE_COLS,
    "distance",
    "equipment",
    "weight",
    DATE_COL,
    *RAW_MARKET_COLS,
    TARGET_COL,
)

VALIDATION_REQUIRED_COLS: tuple[str, ...] = (
    ID_COL,
    "pickup",
    "delivery",
    *RAW_COORDINATE_COLS,
    "distance",
    "equipment",
    "weight",
    DATE_COL,
    *RAW_MARKET_COLS,
)

DECEMBER_REQUIRED_COLS: tuple[str, ...] = (
    "pickup",
    "delivery",
    "distance",
    "equipment",
    "weight",
    DATE_COL,
)

EQUIPMENT_CATEGORIES: tuple[str, ...] = ("Dry Van", "Flatbed", "Reefer")
EQUIPMENT_SLUG_MAP: dict[str, str] = {
    "Dry Van": "eq_dry_van",
    "Flatbed": "eq_flatbed",
    "Reefer": "eq_reefer",
}
EQUIPMENT_CANONICAL_MAP: dict[str, str] = {
    "dry van": "Dry Van",
    "dry_van": "Dry Van",
    "dry-van": "Dry Van",
    "dryvan": "Dry Van",
    "flatbed": "Flatbed",
    "flat bed": "Flatbed",
    "flat-bed": "Flatbed",
    "reefer": "Reefer",
    "refrigerated": "Reefer",
}
UNKNOWN_CATEGORY_TOKEN: str = "UNKNOWN"

# ---------------------------------------------------------------------------
# Numerical Safety & Domain Constants
# ---------------------------------------------------------------------------
EARTH_RADIUS_MILES: float = 3958.8
MIN_DISTANCE_MILES: float = 1e-6
MIN_WEIGHT_LBS: float = 1e-6
MIN_HAVERSINE_MILES: float = 1.0
MAX_CIRCUITY_RATIO: float = 10.0
CIRCUITY_ANOMALY_THRESHOLD: float = 2.0
MAX_WEIGHT_CAP_LBS: float = 47_500.0
LBS_PER_TON: float = 2_000.0
DEFAULT_CIRCUITY_FALLBACK: float = 1.18

# ---------------------------------------------------------------------------
# Engineered Feature Groups (Strict Ordering for Train/Inference Alignment)
# ---------------------------------------------------------------------------
WEIGHT_FEATURE_COLS: tuple[str, ...] = (
    "weight_clean",
    "weight_missing",
    "weight_was_negative",
    "log_weight",
    "weight_per_ton",
    "weight_at_max_cap",
)

DISTANCE_FEATURE_COLS: tuple[str, ...] = (
    "distance_clean",
    "log_distance",
    "inverse_distance",
    "distance_squared",
    "distance_per_weight",
    "weight_per_distance",
)

GEOSPATIAL_FEATURE_COLS: tuple[str, ...] = (
    "pickup_lat_clean",
    "pickup_lon_clean",
    "delivery_lat_clean",
    "delivery_lon_clean",
    "coords_missing",
    "coords_from_lookup",
    "haversine_distance",
    "latitude_difference",
    "longitude_difference",
    "abs_latitude_difference",
    "abs_longitude_difference",
    "pickup_delivery_bearing",
    "bearing_sin",
    "bearing_cos",
    "distance_to_haversine_ratio",
    "circuity_excess",
    "circuity_anomaly_flag",
)

TEMPORAL_FEATURE_COLS: tuple[str, ...] = (
    "year",
    "month",
    "day",
    "day_of_week",
    "week_of_year",
    "is_weekend",
    "day_of_month",
    "day_of_year",
    "is_midweek",
    "month_sin",
    "month_cos",
    "dow_sin",
    "dow_cos",
)

MARKET_FEATURE_COLS: tuple[str, ...] = (
    "market_index_clean",
    "market_index_missing",
    "quote_signal_clean",
    "quote_signal_missing",
    "distance_x_market_index",
)

CATEGORICAL_PREPARED_COLS: tuple[str, ...] = (
    "pickup_clean",
    "delivery_clean",
    "equipment_clean",
    "lane_clean",
)

CATEGORICAL_ENCODED_COLS: tuple[str, ...] = (
    "pickup_is_known",
    "delivery_is_known",
    "lane_is_known",
    "pickup_freq",
    "delivery_freq",
    "lane_freq",
    "eq_dry_van",
    "eq_flatbed",
    "eq_reefer",
    "eq_unknown",
)

# Features guaranteed available & finite across train_test, validation, and
# December inputs (when cities resolve via historical lookup or fallback).
UNIVERSAL_MODEL_FEATURES: tuple[str, ...] = (
    *DISTANCE_FEATURE_COLS,
    *WEIGHT_FEATURE_COLS,
    *GEOSPATIAL_FEATURE_COLS,
    *TEMPORAL_FEATURE_COLS,
    *CATEGORICAL_ENCODED_COLS,
)

# Full feature set including market_index & quote_signal (available in train_test
# and validation; market columns carry *_missing=1 and NaN in December so no
# market values are fabricated).
FULL_MODEL_FEATURES: tuple[str, ...] = (
    *UNIVERSAL_MODEL_FEATURES,
    *MARKET_FEATURE_COLS,
)

# Columns that must NEVER appear in model input feature matrices
TARGET_DERIVED_FORBIDDEN_COLS: tuple[str, ...] = (
    TARGET_COL,
    ALT_TARGET_COL,
    PREDICTION_COL,
    "log_posted_rate",
    "log_rate_per_mile",
)
