"""Chronological, expanding-window, and unseen-city validation splitters.

Reuses ``FreightFeaturePipeline`` from Phase 2 without duplicating preprocessing
logic. Ensures:
- Deterministic chronological sorting (no random row shuffling).
- Strict temporal boundaries (no future observations in training).
- Fresh preprocessing fitted inside every fold using only that fold's training rows.
- Dedicated unseen-city holdout split isolating geographic generalization.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

import numpy as np
import pandas as pd

from src.config import DATE_COL, ID_COL, TARGET_COL, TARGET_DERIVED_FORBIDDEN_COLS
from src.feature_engineering import FreightFeaturePipeline


@dataclass
class ValidationFold:
    """Container describing a single train/validation split."""

    name: str
    split_type: Literal["chronological_holdout", "expanding_window", "unseen_city"]
    train_start: str
    train_end: str
    val_start: str
    val_end: str
    train_df: pd.DataFrame
    val_df: pd.DataFrame
    holdout_cities: tuple[str, ...] = field(default_factory=tuple)

    @property
    def summary(self) -> dict[str, object]:
        return {
            "name": self.name,
            "split_type": self.split_type,
            "train_start": self.train_start,
            "train_end": self.train_end,
            "val_start": self.val_start,
            "val_end": self.val_end,
            "train_rows": int(len(self.train_df)),
            "val_rows": int(len(self.val_df)),
            "holdout_cities": list(self.holdout_cities),
        }


@dataclass
class PreparedFoldData:
    """Leakage-free engineered matrices and targets prepared for a single fold."""

    fold: ValidationFold
    feature_set: Literal["universal", "full"]
    feature_names: tuple[str, ...]
    X_train: np.ndarray
    y_train: np.ndarray
    distance_train: np.ndarray
    X_val: np.ndarray
    y_val: np.ndarray
    distance_val: np.ndarray
    val_load_ids: np.ndarray
    val_equipment: np.ndarray
    val_pickup_is_known: np.ndarray
    val_delivery_is_known: np.ndarray
    val_lane_is_known: np.ndarray
    pipeline: FreightFeaturePipeline


def sort_chronologically(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy sorted strictly by parsed date ascending (deterministic tie-break)."""
    work = df.copy()
    work["_sort_dt"] = pd.to_datetime(work[DATE_COL], errors="raise")
    sort_cols = ["_sort_dt", ID_COL] if ID_COL in work.columns else ["_sort_dt"]
    work = work.sort_values(sort_cols, kind="mergesort").drop(columns=["_sort_dt"])
    return work.reset_index(drop=True)


def create_chronological_holdout(
    df: pd.DataFrame,
    train_end: str = "2025-08-31",
    val_start: str = "2025-09-01",
    name: str = "holdout_jan_aug_to_sep_oct",
) -> ValidationFold:
    """Create the primary chronological split (Jan-Aug train, Sep-Oct holdout)."""
    ordered = sort_chronologically(df)
    dates = pd.to_datetime(ordered[DATE_COL])
    train_end_dt = pd.Timestamp(train_end)
    val_start_dt = pd.Timestamp(val_start)
    if val_start_dt <= train_end_dt:
        raise ValueError("val_start must be strictly after train_end to prevent temporal overlap.")

    train_mask = dates <= train_end_dt
    val_mask = dates >= val_start_dt
    train_df = ordered.loc[train_mask].reset_index(drop=True)
    val_df = ordered.loc[val_mask].reset_index(drop=True)

    if train_df.empty or val_df.empty:
        raise ValueError("Chronological split produced an empty train or validation partition.")

    return ValidationFold(
        name=name,
        split_type="chronological_holdout",
        train_start=str(train_df[DATE_COL].min()),
        train_end=str(train_df[DATE_COL].max()),
        val_start=str(val_df[DATE_COL].min()),
        val_end=str(val_df[DATE_COL].max()),
        train_df=train_df,
        val_df=val_df,
    )


def create_expanding_window_folds(df: pd.DataFrame) -> list[ValidationFold]:
    """Create 4 non-overlapping 2-month expanding-window chronological folds across 2025."""
    ordered = sort_chronologically(df)
    dates = pd.to_datetime(ordered[DATE_COL])

    fold_specs = [
        ("fold_1_mar_apr", "2025-02-28", "2025-03-01", "2025-04-30"),
        ("fold_2_may_jun", "2025-04-30", "2025-05-01", "2025-06-30"),
        ("fold_3_jul_aug", "2025-06-30", "2025-07-01", "2025-08-31"),
        ("fold_4_sep_oct", "2025-08-31", "2025-09-01", "2025-10-31"),
    ]

    folds: list[ValidationFold] = []
    for name, tr_end, va_start, va_end in fold_specs:
        tr_end_dt = pd.Timestamp(tr_end)
        va_start_dt = pd.Timestamp(va_start)
        va_end_dt = pd.Timestamp(va_end)

        tr_mask = dates <= tr_end_dt
        va_mask = (dates >= va_start_dt) & (dates <= va_end_dt)

        tr_sub = ordered.loc[tr_mask].reset_index(drop=True)
        va_sub = ordered.loc[va_mask].reset_index(drop=True)
        if tr_sub.empty or va_sub.empty:
            continue

        folds.append(
            ValidationFold(
                name=name,
                split_type="expanding_window",
                train_start=str(tr_sub[DATE_COL].min()),
                train_end=str(tr_sub[DATE_COL].max()),
                val_start=str(va_sub[DATE_COL].min()),
                val_end=str(va_sub[DATE_COL].max()),
                train_df=tr_sub,
                val_df=va_sub,
            )
        )

    if not folds:
        raise ValueError("No valid expanding-window folds could be constructed.")
    return folds


def create_unseen_city_split(
    df: pd.DataFrame,
    n_holdout_cities: int = 8,
    seed: int = 42,
    train_end: str = "2025-08-31",
    val_start: str = "2025-09-01",
    name: str = "unseen_city_chronological_holdout_8_cities",
) -> ValidationFold:
    """Create a strictly causal geographic holdout isolating unseen pickup/delivery cities.

    Selects ``n_holdout_cities`` deterministically from sorted unique cities and
    enforces a strict chronological boundary (``train_end < val_start``) so no
    future observations ever predict earlier dates:
    - Training: rows on/before ``train_end`` where NEITHER pickup NOR delivery is
      in ``holdout_cities``.
    - Validation: rows on/after ``val_start`` where pickup OR delivery is in
      ``holdout_cities``.
    """
    ordered = sort_chronologically(df)
    dates = pd.to_datetime(ordered[DATE_COL])
    train_end_dt = pd.Timestamp(train_end)
    val_start_dt = pd.Timestamp(val_start)
    if val_start_dt <= train_end_dt:
        raise ValueError("val_start must be strictly after train_end to prevent temporal leakage.")

    all_cities = sorted(
        set(ordered["pickup"].astype(str).str.strip())
        | set(ordered["delivery"].astype(str).str.strip())
    )
    if n_holdout_cities <= 0 or n_holdout_cities >= len(all_cities):
        raise ValueError(f"n_holdout_cities must be between 1 and {len(all_cities) - 1}.")

    rng = np.random.default_rng(seed)
    chosen = tuple(sorted(str(c) for c in rng.choice(all_cities, size=n_holdout_cities, replace=False)))
    chosen_set = set(chosen)

    p_clean = ordered["pickup"].astype(str).str.strip()
    d_clean = ordered["delivery"].astype(str).str.strip()
    touches_holdout = p_clean.isin(chosen_set) | d_clean.isin(chosen_set)

    train_df = ordered.loc[(dates <= train_end_dt) & (~touches_holdout)].reset_index(drop=True)
    val_df = ordered.loc[(dates >= val_start_dt) & touches_holdout].reset_index(drop=True)

    if train_df.empty or val_df.empty:
        raise ValueError("Chronological unseen-city split produced an empty train or validation set.")

    # Strict city and temporal disjointness checks
    assert set(train_df["pickup"].astype(str).str.strip()).isdisjoint(chosen_set)
    assert set(train_df["delivery"].astype(str).str.strip()).isdisjoint(chosen_set)
    assert pd.to_datetime(train_df[DATE_COL]).max() < pd.to_datetime(val_df[DATE_COL]).min()

    return ValidationFold(
        name=name,
        split_type="unseen_city",
        train_start=str(train_df[DATE_COL].min()),
        train_end=str(train_df[DATE_COL].max()),
        val_start=str(val_df[DATE_COL].min()),
        val_end=str(val_df[DATE_COL].max()),
        train_df=train_df,
        val_df=val_df,
        holdout_cities=chosen,
    )


def prepare_fold_data(
    fold: ValidationFold,
    feature_set: Literal["universal", "full"] = "universal",
) -> PreparedFoldData:
    """Fit a fresh Phase 2 FreightFeaturePipeline on fold.train_df and transform both splits."""
    pipeline = FreightFeaturePipeline().fit(fold.train_df)
    train_feat = pipeline.transform(fold.train_df)
    val_feat = pipeline.transform(fold.val_df)

    x_tr_df = pipeline.select_feature_matrix(train_feat, feature_set=feature_set)
    x_va_df = pipeline.select_feature_matrix(val_feat, feature_set=feature_set)

    # Enforce strict feature alignment & zero leakage
    if list(x_tr_df.columns) != list(x_va_df.columns):
        raise AssertionError("Training and validation feature columns do not match.")
    forbidden = set(x_tr_df.columns) & set(TARGET_DERIVED_FORBIDDEN_COLS)
    if forbidden:
        raise AssertionError(f"Target leakage detected in feature columns: {forbidden}")

    X_train = x_tr_df.to_numpy(dtype=np.float64)
    X_val = x_va_df.to_numpy(dtype=np.float64)

    if not np.isfinite(X_train).all() or not np.isfinite(X_val).all():
        raise ValueError(f"Non-finite feature values found in fold {fold.name} ({feature_set}).")

    val_ids = (
        val_feat[ID_COL].to_numpy()
        if ID_COL in val_feat.columns
        else np.arange(len(val_feat))
    )

    return PreparedFoldData(
        fold=fold,
        feature_set=feature_set,
        feature_names=tuple(x_tr_df.columns),
        X_train=X_train,
        y_train=fold.train_df[TARGET_COL].to_numpy(dtype=np.float64),
        distance_train=train_feat["distance_clean"].to_numpy(dtype=np.float64),
        X_val=X_val,
        y_val=fold.val_df[TARGET_COL].to_numpy(dtype=np.float64),
        distance_val=val_feat["distance_clean"].to_numpy(dtype=np.float64),
        val_load_ids=val_ids,
        val_equipment=val_feat["equipment_clean"].to_numpy(dtype=str),
        val_pickup_is_known=val_feat["pickup_is_known"].to_numpy(dtype=np.int8),
        val_delivery_is_known=val_feat["delivery_is_known"].to_numpy(dtype=np.int8),
        val_lane_is_known=val_feat["lane_is_known"].to_numpy(dtype=np.int8),
        pipeline=pipeline,
    )
