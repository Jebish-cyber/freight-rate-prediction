"""Phase 5 final model refitting and reproducible prediction generation.

Refits the Phase 4 validated Path B (Full 57-feature ``oof_weighted_ensemble``)
and Path A (Universal 52-feature ``gbdt_huber_d6_120``) models on all 48,000
labelled rows (January-October 2025) of ``train-test.csv``, persists the final
model bundles and metadata under ``models/``, and reproduces:
- ``validation_predictions.csv`` (12,000 rows: ``load_id,predicted_rate``)
- ``december_predictions.csv`` (31 rows: ``pickup,delivery,distance,equipment,weight,date,predicted_rate``)
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import time
from typing import Any

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from src.advanced_models import (
    ModelBundle,
    WeightedUSDEnsemble,
    instantiate_candidate,
    load_model_bundle,
    reconstruct_usd_predictions,
    save_model_bundle,
)
from src.baseline_models import TargetFormulation
from src.config import (
    DATA_DIR,
    DATE_COL,
    FULL_MODEL_FEATURES,
    ID_COL,
    MIN_DISTANCE_MILES,
    MODELS_DIR,
    OUTPUTS_DIR,
    PREDICTION_COL,
    PROJECT_ROOT,
    TARGET_COL,
    UNIVERSAL_MODEL_FEATURES,
    resolve_data_path,
)
from src.feature_engineering import FreightFeaturePipeline
from src.preprocessing import load_raw_dataset
from src.validation import sort_chronologically

RANDOM_SEED: int = 42

# Validated Phase 4 Path B configuration (Full 57 features -> validation.csv)
FULL_ENSEMBLE_SPEC: dict[str, Any] = {
    "model_name": "oof_weighted_ensemble",
    "model_architecture": (
        "WeightedUSDEnsemble (0.65 * GradientBoostedTreesRegressor[Huber, depth=4] "
        "+ 0.35 * RidgeRegressionBaseline[alpha=100.0])"
    ),
    "feature_set": "full",
    "target_formulation": "ensemble_usd",
    "components": [
        {
            "candidate_id": "gbdt_huber_d4_120",
            "family": "gbdt",
            "target_formulation": "direct",
            "params": {
                "n_estimators": 120,
                "learning_rate": 0.07,
                "max_depth": 4,
                "min_samples_leaf": 20,
                "reg_lambda": 10.0,
                "subsample": 0.85,
                "colsample_bytree": 0.75,
                "n_bins": 128,
                "loss": "huber",
                "random_state": RANDOM_SEED,
            },
            "weight": 0.65,
        },
        {
            "candidate_id": "rf_phase3_baseline",
            "family": "random_forest",
            "target_formulation": "log1p",
            "params": {
                "n_estimators": 30,
                "max_depth": 10,
                "min_samples_leaf": 10,
                "max_features_ratio": 0.34,
                "n_bins": 64,
                "random_state": RANDOM_SEED,
            },
            "weight": 0.0,
        },
        {
            "candidate_id": "ridge_alpha_100",
            "family": "ridge",
            "target_formulation": "direct",
            "params": {
                "alpha": 100.0,
            },
            "weight": 0.35,
        },
    ],
    "accepted_on_cv": True,
}

# Validated Phase 4 Path A configuration (Universal 52 features -> december-chart-inputs.csv)
UNIVERSAL_MODEL_SPEC: dict[str, Any] = {
    "candidate_id": "gbdt_huber_d6_120",
    "model_architecture": "GradientBoostedTreesRegressor (pure-NumPy histogram GBDT, Huber loss)",
    "family": "gbdt",
    "feature_set": "universal",
    "target_formulation": "direct",
    "params": {
        "n_estimators": 120,
        "learning_rate": 0.06,
        "max_depth": 6,
        "min_samples_leaf": 20,
        "reg_lambda": 15.0,
        "subsample": 0.8,
        "colsample_bytree": 0.65,
        "n_bins": 128,
        "loss": "huber",
        "random_state": RANDOM_SEED,
    },
}

FULL_FINAL_STEM = "full_final_model"
UNIVERSAL_FINAL_STEM = "universal_final_model"

SHARED_LIMITATIONS: list[str] = [
    (
        "Irreducible extreme-RPM outlier floor (~1.36% of training loads >= $5/mi or < $1.20/mi) "
        "imposes a ~$635-$645 RMSE floor without unobserved dispatch or accessorial signals."
    ),
    (
        "GradientBoostedTreesRegressor uses fixed quantile bin edges computed once at fit time "
        "and first-order Huber gradient clipping with unit hessian weight rather than exact "
        "per-node sorting or per-leaf median refinement."
    ),
    (
        "Training horizon ends on 2025-10-31 (48,000 rows, Jan-Oct); November-December macro "
        "regime shifts beyond observed features cannot be directly observed in training targets."
    ),
]


def _load_phase4_reference(outputs_dir: Path) -> dict[str, Any]:
    """Load Phase 4 CV and holdout reference metrics if available."""
    p4_path = outputs_dir / "phase4_model_metrics.json"
    if not p4_path.is_file():
        return {}
    try:
        return json.loads(p4_path.read_text(encoding="utf-8"))
    except Exception:
        return {}


def _build_preprocessing_metadata(pipeline: FreightFeaturePipeline, train_rows: int) -> dict[str, Any]:
    """Summarize fitted preprocessing configuration without exposing training targets."""
    prep = pipeline.preprocessor
    return {
        "pipeline_class": "FreightFeaturePipeline",
        "fitted_on_rows": int(train_rows),
        "fit_uses_targets": False,
        "negative_weight_handling": "sign-flip abs() with explicit weight_was_negative flag",
        "missing_weight_imputation": "equipment-aware training median with global median fallback",
        "market_index_imputation": (
            "strictly causal prior-day median (< t) with training daily-median history fallback; "
            "omitted/NaN preserved when market_index column absent (December)"
        ),
        "quote_signal_imputation": (
            "global training median when column present; omitted/NaN preserved when absent (December)"
        ),
        "coordinate_resolution": (
            f"deterministic training city->(lat, lon) median lookup ({len(prep.city_coordinates_)} cities)"
        ),
        "categorical_encoding": (
            f"target-free known-vocabulary flags & frequencies "
            f"(pickup={len(pipeline.categorical_encoder.pickup_freq_map_)}, "
            f"delivery={len(pipeline.categorical_encoder.delivery_freq_map_)}, "
            f"lane={len(pipeline.categorical_encoder.lane_freq_map_)})"
        ),
        "global_weight_median_lbs": float(prep.global_weight_median_),
        "global_distance_median_miles": float(prep.global_distance_median_),
        "last_train_market_median": float(prep.last_train_market_median_),
        "global_quote_signal_median": float(prep.global_quote_signal_median_),
        "train_max_date": str(prep.train_max_date_.date()) if prep.train_max_date_ is not None else None,
    }


def _fit_target(
    estimator: Any,
    X_train: np.ndarray,
    y_train: np.ndarray,
    distance_train: np.ndarray,
    formulation: TargetFormulation,
) -> Any:
    """Fit an unfitted estimator under the specified target formulation."""
    dist_safe = np.maximum(distance_train, MIN_DISTANCE_MILES)
    if formulation == "direct":
        return estimator.fit(X_train, y_train)
    if formulation == "rate_per_mile":
        return estimator.fit(X_train, y_train / dist_safe)
    if formulation == "rate_per_mile_weighted":
        return estimator.fit(X_train, y_train / dist_safe, sample_weight=dist_safe)
    if formulation == "log1p":
        return estimator.fit(X_train, np.log1p(np.maximum(y_train, 0.0)))
    raise ValueError(f"Unsupported target formulation: {formulation!r}")


def _distribution_summary(values: np.ndarray) -> dict[str, float | int]:
    """Compute summary statistics for a 1D finite numeric prediction vector."""
    arr = np.asarray(values, dtype=np.float64)
    return {
        "count": int(arr.size),
        "min": float(np.min(arr)),
        "p05": float(np.quantile(arr, 0.05)),
        "p25": float(np.quantile(arr, 0.25)),
        "median": float(np.median(arr)),
        "mean": float(np.mean(arr)),
        "p75": float(np.quantile(arr, 0.75)),
        "p95": float(np.quantile(arr, 0.95)),
        "max": float(np.max(arr)),
        "std": float(np.std(arr, ddof=1)) if arr.size > 1 else 0.0,
    }


def refit_final_models(
    data_dir: Path = DATA_DIR,
    models_dir: Path = MODELS_DIR,
    outputs_dir: Path = OUTPUTS_DIR,
) -> dict[str, Any]:
    """Refit Path B (57-feature ensemble) and Path A (52-feature GBDT) on all 48,000 rows."""
    raw_train = load_raw_dataset("train_test", data_dir=data_dir)
    ordered_train = sort_chronologically(raw_train)
    n_train = len(ordered_train)
    if n_train == 0:
        raise ValueError("Training dataset is empty.")

    train_min_date = str(pd.to_datetime(ordered_train[DATE_COL]).min().date())
    train_max_date = str(pd.to_datetime(ordered_train[DATE_COL]).max().date())

    # Fit shared leakage-free preprocessing & feature engineering pipeline strictly on train_test
    t_pipe_start = time.perf_counter()
    pipeline = FreightFeaturePipeline().fit(ordered_train)
    train_feat = pipeline.transform(ordered_train)
    pipe_seconds = time.perf_counter() - t_pipe_start

    x_full_df = pipeline.select_feature_matrix(train_feat, feature_set="full")
    x_univ_df = pipeline.select_feature_matrix(train_feat, feature_set="universal")
    if list(x_full_df.columns) != list(FULL_MODEL_FEATURES):
        raise AssertionError("Full feature schema mismatch during Phase 5 refit.")
    if list(x_univ_df.columns) != list(UNIVERSAL_MODEL_FEATURES):
        raise AssertionError("Universal feature schema mismatch during Phase 5 refit.")

    X_full = x_full_df.to_numpy(dtype=np.float64)
    X_univ = x_univ_df.to_numpy(dtype=np.float64)
    if not np.isfinite(X_full).all() or not np.isfinite(X_univ).all():
        raise ValueError("Non-finite feature values encountered in full training matrix.")

    y_train = ordered_train[TARGET_COL].to_numpy(dtype=np.float64)
    dist_train = train_feat["distance_clean"].to_numpy(dtype=np.float64)

    p4_ref = _load_phase4_reference(outputs_dir)
    p4_full_summary = p4_ref.get("path_b_full", {}).get("selected_summary", {})
    p4_univ_summary = p4_ref.get("path_a_universal", {}).get("selected_summary", {})
    prep_meta = _build_preprocessing_metadata(pipeline, n_train)

    # --- Path B: Full 57-feature oof_weighted_ensemble ---
    t_full_start = time.perf_counter()
    fitted_components: list[tuple[str, Any, TargetFormulation, float]] = []
    for comp in FULL_ENSEMBLE_SPEC["components"]:
        w = float(comp["weight"])
        if w <= 0.0:
            continue
        est = instantiate_candidate(comp["family"], comp["params"])
        _fit_target(est, X_full, y_train, dist_train, comp["target_formulation"])
        fitted_components.append((comp["candidate_id"], est, comp["target_formulation"], w))
    full_ensemble = WeightedUSDEnsemble(components=fitted_components)
    full_fit_seconds = time.perf_counter() - t_full_start

    full_bundle = ModelBundle(
        model_name=FULL_ENSEMBLE_SPEC["model_name"],
        feature_set="full",
        feature_names=FULL_MODEL_FEATURES,
        target_formulation="ensemble_usd",
        model_config={
            "components": FULL_ENSEMBLE_SPEC["components"],
            "accepted_on_cv": FULL_ENSEMBLE_SPEC["accepted_on_cv"],
        },
        pipeline=pipeline,
        estimator=full_ensemble,
        cv_summary={
            "mean_cv_rmse": p4_full_summary.get("cv_mean_rmse"),
            "mean_cv_mae": p4_full_summary.get("cv_mean_mae"),
            "mean_cv_huber_loss": p4_full_summary.get("cv_mean_huber_loss"),
        },
        holdout_metrics=p4_full_summary.get("holdout_metrics", {}),
    )
    full_extra = {
        "phase": "Phase 5 (Final Refit on Complete Labelled Development Set)",
        "model_architecture": FULL_ENSEMBLE_SPEC["model_architecture"],
        "training_dataset_size": int(n_train),
        "training_date_range": f"{train_min_date} to {train_max_date}",
        "preprocessing_configuration": prep_meta,
        "random_seed": RANDOM_SEED,
        "refit_seconds": float(full_fit_seconds),
        "pipeline_fit_seconds": float(pipe_seconds),
        "prediction_timestamp_utc": None,
        "limitations": [
            *SHARED_LIMITATIONS,
            "Requires observed market_index and quote_signal columns; cannot be used directly on December inputs without inventing market signals.",
        ],
    }
    full_pkl, full_meta = save_model_bundle(
        full_bundle, models_dir, FULL_FINAL_STEM, extra_metadata=full_extra
    )

    # --- Path A: Universal 52-feature gbdt_huber_d6_120 ---
    t_univ_start = time.perf_counter()
    univ_est = instantiate_candidate(
        UNIVERSAL_MODEL_SPEC["family"], UNIVERSAL_MODEL_SPEC["params"]
    )
    _fit_target(
        univ_est, X_univ, y_train, dist_train, UNIVERSAL_MODEL_SPEC["target_formulation"]
    )
    univ_fit_seconds = time.perf_counter() - t_univ_start

    univ_bundle = ModelBundle(
        model_name=UNIVERSAL_MODEL_SPEC["candidate_id"],
        feature_set="universal",
        feature_names=UNIVERSAL_MODEL_FEATURES,
        target_formulation=UNIVERSAL_MODEL_SPEC["target_formulation"],
        model_config=UNIVERSAL_MODEL_SPEC["params"],
        pipeline=pipeline,
        estimator=univ_est,
        cv_summary={
            "mean_cv_rmse": p4_univ_summary.get("cv_mean_rmse"),
            "mean_cv_mae": p4_univ_summary.get("cv_mean_mae"),
            "mean_cv_huber_loss": p4_univ_summary.get("cv_mean_huber_loss"),
        },
        holdout_metrics=p4_univ_summary.get("holdout_metrics", {}),
    )
    univ_extra = {
        "phase": "Phase 5 (Final Refit on Complete Labelled Development Set)",
        "model_architecture": UNIVERSAL_MODEL_SPEC["model_architecture"],
        "training_dataset_size": int(n_train),
        "training_date_range": f"{train_min_date} to {train_max_date}",
        "preprocessing_configuration": prep_meta,
        "random_seed": RANDOM_SEED,
        "refit_seconds": float(univ_fit_seconds),
        "pipeline_fit_seconds": float(pipe_seconds),
        "prediction_timestamp_utc": None,
        "limitations": [
            *SHARED_LIMITATIONS,
            "Universal 52-feature model excludes market_index and quote_signal; cannot observe December macro market tightening/loosening (Phase 4 Sep-Oct holdout bias -$28.55 overall, -$209.63 on Reefer).",
        ],
    }
    univ_pkl, univ_meta = save_model_bundle(
        univ_bundle, models_dir, UNIVERSAL_FINAL_STEM, extra_metadata=univ_extra
    )

    return {
        "training_rows": int(n_train),
        "training_date_range": f"{train_min_date} to {train_max_date}",
        "pipeline_fit_seconds": float(pipe_seconds),
        "full_model": {
            "pkl": str(full_pkl),
            "meta": str(full_meta),
            "refit_seconds": float(full_fit_seconds),
        },
        "universal_model": {
            "pkl": str(univ_pkl),
            "meta": str(univ_meta),
            "refit_seconds": float(univ_fit_seconds),
        },
    }


def _update_meta_prediction_timestamp(meta_path: Path, timestamp_utc: str) -> None:
    """Update prediction_timestamp_utc in an existing .meta.json artifact."""
    if not meta_path.is_file():
        return
    payload = json.loads(meta_path.read_text(encoding="utf-8"))
    payload["prediction_timestamp_utc"] = timestamp_utc
    meta_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def _predict_bundle_with_diagnostics(
    bundle: ModelBundle,
    raw_df: pd.DataFrame,
) -> tuple[np.ndarray, pd.DataFrame, int]:
    """Run bundle inference and return (predictions, transformed_features, raw_non_positive_count)."""
    feat_df = bundle.pipeline.transform(raw_df)
    X_df = bundle.pipeline.select_feature_matrix(feat_df, feature_set=bundle.feature_set)
    if list(X_df.columns) != list(bundle.feature_names):
        raise AssertionError(
            f"Feature schema mismatch for {bundle.model_name}: "
            f"expected {len(bundle.feature_names)}, got {len(X_df.columns)}"
        )
    X = X_df.to_numpy(dtype=np.float64)
    if not np.isfinite(X).all():
        raise ValueError(f"Non-finite input features encountered during {bundle.model_name} inference.")
    dist = feat_df["distance_clean"].to_numpy(dtype=np.float64)

    if isinstance(bundle.estimator, WeightedUSDEnsemble):
        preds, raw_non_pos = bundle.estimator.predict_usd(X, dist)
    else:
        raw_t = bundle.estimator.predict(X)
        preds, raw_non_pos = reconstruct_usd_predictions(
            raw_t, dist, bundle.target_formulation  # type: ignore[arg-type]
        )

    if not np.isfinite(preds).all():
        raise ValueError(f"Non-finite predictions returned by {bundle.model_name}.")
    if (preds <= 0.0).any():
        bad = int((preds <= 0.0).sum())
        raise ValueError(
            f"{bundle.model_name} produced {bad} non-positive predictions; "
            "all predictions must be strictly positive."
        )
    return preds, feat_df, int(raw_non_pos)


def generate_predictions_from_bundles(
    *,
    data_dir: Path = DATA_DIR,
    models_dir: Path = MODELS_DIR,
    outputs_dir: Path = OUTPUTS_DIR,
    validation_out: Path = PROJECT_ROOT / "validation_predictions.csv",
    december_out: Path = PROJECT_ROOT / "december_predictions.csv",
    summary_out: Path | None = None,
    update_model_meta: bool = True,
) -> dict[str, Any]:
    """Load saved Phase 5 bundles and generate validation & December prediction CSVs."""
    full_pkl = models_dir / f"{FULL_FINAL_STEM}.pkl"
    full_meta = models_dir / f"{FULL_FINAL_STEM}.meta.json"
    univ_pkl = models_dir / f"{UNIVERSAL_FINAL_STEM}.pkl"
    univ_meta = models_dir / f"{UNIVERSAL_FINAL_STEM}.meta.json"

    for p in (full_pkl, univ_pkl):
        if not p.is_file():
            raise FileNotFoundError(
                f"Saved model bundle not found: {p}. Run with --refit first to train and save final models."
            )

    full_bundle = load_model_bundle(full_pkl)
    univ_bundle = load_model_bundle(univ_pkl)

    if full_bundle.feature_set != "full" or full_bundle.feature_names != FULL_MODEL_FEATURES:
        raise ValueError("Loaded full_final_model bundle does not match the 57-feature schema.")
    if univ_bundle.feature_set != "universal" or univ_bundle.feature_names != UNIVERSAL_MODEL_FEATURES:
        raise ValueError("Loaded universal_final_model bundle does not match the 52-feature schema.")

    val_raw = load_raw_dataset("validation", data_dir=data_dir)
    tmpl_raw = load_raw_dataset("template", data_dir=data_dir)
    dec_raw = load_raw_dataset("december", data_dir=data_dir)

    # Verify validation ID alignment with template before predicting
    if not np.array_equal(val_raw[ID_COL].to_numpy(), tmpl_raw[ID_COL].to_numpy()):
        raise AssertionError("validation.csv load_id order does not match validation-predictions-template.csv.")

    # Predict Path B (validation)
    t_val_start = time.perf_counter()
    val_preds, val_feat, val_raw_non_pos = _predict_bundle_with_diagnostics(full_bundle, val_raw)
    val_pred_seconds = time.perf_counter() - t_val_start

    val_out_df = pd.DataFrame(
        {
            ID_COL: val_raw[ID_COL].astype(str),
            PREDICTION_COL: val_preds.astype(np.float64),
        }
    )
    if list(val_out_df.columns) != [ID_COL, PREDICTION_COL]:
        raise AssertionError("Unexpected columns in validation output DataFrame.")
    if len(val_out_df) != len(val_raw):
        raise AssertionError("Row count mismatch in validation output DataFrame.")

    validation_out.parent.mkdir(parents=True, exist_ok=True)
    val_out_df.to_csv(validation_out, index=False)

    # Predict Path A (December) — explicitly verify no market values are fabricated
    dec_full_check = full_bundle.pipeline.transform(dec_raw)
    if not (
        dec_full_check["market_index_missing"].eq(1).all()
        and dec_full_check["quote_signal_missing"].eq(1).all()
        and dec_full_check["market_index_clean"].isna().all()
        and dec_full_check["quote_signal_clean"].isna().all()
    ):
        raise AssertionError("December preprocessing unexpectedly fabricated market/quote signals.")

    t_dec_start = time.perf_counter()
    dec_preds, dec_feat, dec_raw_non_pos = _predict_bundle_with_diagnostics(univ_bundle, dec_raw)
    dec_pred_seconds = time.perf_counter() - t_dec_start

    expected_dec_cols = ["pickup", "delivery", "distance", "equipment", "weight", "date", "predicted_rate"]
    if list(dec_raw.columns) != expected_dec_cols:
        raise AssertionError(f"Unexpected columns in raw December inputs: {list(dec_raw.columns)}")

    dec_out_df = dec_raw.copy()
    dec_out_df[PREDICTION_COL] = dec_preds.astype(np.float64)
    dec_out_df = dec_out_df[expected_dec_cols]
    if len(dec_out_df) != 31:
        raise AssertionError(f"Expected 31 December rows, got {len(dec_out_df)}.")

    december_out.parent.mkdir(parents=True, exist_ok=True)
    dec_out_df.to_csv(december_out, index=False)

    prediction_ts = datetime.now(timezone.utc).isoformat()
    if update_model_meta:
        _update_meta_prediction_timestamp(full_meta, prediction_ts)
        _update_meta_prediction_timestamp(univ_meta, prediction_ts)

    # Build segmented validation & December diagnostics for summary JSON/report
    val_by_eq: dict[str, dict[str, float | int]] = {}
    for eq_name, grp_idx in val_feat.groupby("equipment_clean").groups.items():
        idx_arr = np.asarray(list(grp_idx), dtype=np.int64)
        val_by_eq[str(eq_name)] = _distribution_summary(val_preds[idx_arr])

    # Historical Lexington -> Fort Wayne (360 mi, Dry Van) Jan-Oct reference from train_test
    train_raw = load_raw_dataset("train_test", data_dir=data_dir)
    lane_mask = (
        (train_raw["pickup"].astype(str).str.strip() == "Lexington")
        & (train_raw["delivery"].astype(str).str.strip() == "Fort Wayne")
        & (train_raw["equipment"].astype(str).str.strip() == "Dry Van")
    )
    hist_lane_rates = train_raw.loc[lane_mask, TARGET_COL].to_numpy(dtype=np.float64)

    dec_is_weekend = dec_feat["is_weekend"].to_numpy() == 1
    dec_daily_records = [
        {
            "date": str(row["date"]),
            "day_of_week": int(dec_feat["day_of_week"].iloc[i]),
            "is_weekend": bool(dec_feat["is_weekend"].iloc[i] == 1),
            "predicted_rate": float(row[PREDICTION_COL]),
        }
        for i, row in dec_out_df.reset_index(drop=True).iterrows()
    ]

    full_meta_payload = json.loads(full_meta.read_text(encoding="utf-8")) if full_meta.is_file() else {}
    univ_meta_payload = json.loads(univ_meta.read_text(encoding="utf-8")) if univ_meta.is_file() else {}

    summary: dict[str, Any] = {
        "phase": "Phase 5: Final Model Refit, Prediction Generation & Official Scoring",
        "prediction_timestamp_utc": prediction_ts,
        "random_seed": RANDOM_SEED,
        "training_dataset": {
            "path": str(resolve_data_path("train_test", data_dir=data_dir)),
            "rows": int(len(train_raw)),
            "date_range": full_meta_payload.get("training_date_range", "2025-01-01 to 2025-10-31"),
        },
        "models": {
            "path_b_validation": {
                "model_name": full_bundle.model_name,
                "model_architecture": full_meta_payload.get(
                    "model_architecture", FULL_ENSEMBLE_SPEC["model_architecture"]
                ),
                "feature_set": full_bundle.feature_set,
                "n_features": len(full_bundle.feature_names),
                "target_formulation": full_bundle.target_formulation,
                "model_config": full_bundle.model_config,
                "artifact_pkl": str(full_pkl),
                "artifact_meta": str(full_meta),
                "refit_seconds": full_meta_payload.get("refit_seconds"),
                "predict_seconds": float(val_pred_seconds),
            },
            "path_a_december": {
                "model_name": univ_bundle.model_name,
                "model_architecture": univ_meta_payload.get(
                    "model_architecture", UNIVERSAL_MODEL_SPEC["model_architecture"]
                ),
                "feature_set": univ_bundle.feature_set,
                "n_features": len(univ_bundle.feature_names),
                "target_formulation": univ_bundle.target_formulation,
                "model_config": univ_bundle.model_config,
                "artifact_pkl": str(univ_pkl),
                "artifact_meta": str(univ_meta),
                "refit_seconds": univ_meta_payload.get("refit_seconds"),
                "predict_seconds": float(dec_pred_seconds),
            },
        },
        "outputs": {
            "validation_predictions": {
                "path": str(validation_out),
                "rows": int(len(val_out_df)),
                "columns": list(val_out_df.columns),
                "exact_load_id_order_match": True,
                "finite_all": True,
                "strictly_positive_all": True,
                "raw_non_positive_count": val_raw_non_pos,
                "distribution": _distribution_summary(val_preds),
                "distribution_by_equipment": val_by_eq,
                "unseen_pickup_rows": int((val_feat["pickup_is_known"] == 0).sum()),
                "unseen_delivery_rows": int((val_feat["delivery_is_known"] == 0).sum()),
                "unseen_lane_rows": int((val_feat["lane_is_known"] == 0).sum()),
            },
            "december_predictions": {
                "path": str(december_out),
                "rows": int(len(dec_out_df)),
                "columns": list(dec_out_df.columns),
                "date_range": f"{dec_out_df['date'].iloc[0]} to {dec_out_df['date'].iloc[-1]}",
                "finite_all": True,
                "strictly_positive_all": True,
                "raw_non_positive_count": dec_raw_non_pos,
                "market_features_fabricated": False,
                "coords_from_lookup_rows": int(dec_feat["coords_from_lookup"].sum()),
                "coords_missing_rows": int(dec_feat["coords_missing"].sum()),
                "distribution": _distribution_summary(dec_preds),
                "weekday_mean_usd": float(np.mean(dec_preds[~dec_is_weekend])),
                "weekend_mean_usd": float(np.mean(dec_preds[dec_is_weekend])),
                "historical_lane_reference_jan_oct": (
                    _distribution_summary(hist_lane_rates) if len(hist_lane_rates) > 0 else None
                ),
                "daily_predictions": dec_daily_records,
            },
        },
    }

    target_summary_path = summary_out or (outputs_dir / "phase5_prediction_summary.json")
    target_summary_path.parent.mkdir(parents=True, exist_ok=True)
    target_summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    summary["summary_path"] = str(target_summary_path)
    return summary


def run_phase5_pipeline(
    *,
    refit: bool = False,
    data_dir: Path = DATA_DIR,
    models_dir: Path = MODELS_DIR,
    outputs_dir: Path = OUTPUTS_DIR,
    validation_out: Path = PROJECT_ROOT / "validation_predictions.csv",
    december_out: Path = PROJECT_ROOT / "december_predictions.csv",
    summary_out: Path | None = None,
) -> dict[str, Any]:
    """Optionally refit final models on 48,000 rows, then generate prediction files."""
    refit_info: dict[str, Any] | None = None
    if refit:
        refit_info = refit_final_models(
            data_dir=data_dir,
            models_dir=models_dir,
            outputs_dir=outputs_dir,
        )

    pred_summary = generate_predictions_from_bundles(
        data_dir=data_dir,
        models_dir=models_dir,
        outputs_dir=outputs_dir,
        validation_out=validation_out,
        december_out=december_out,
        summary_out=summary_out,
    )
    if refit_info is not None:
        pred_summary["refit_info"] = refit_info
    return pred_summary


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Reproduce validation_predictions.csv and december_predictions.csv "
            "from saved Phase 5 model artifacts (or refit on all 48,000 rows with --refit)."
        )
    )
    parser.add_argument(
        "--refit",
        action="store_true",
        help="Refit both final models on all 48,000 rows of train-test.csv and save under models/.",
    )
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--models-dir", type=Path, default=MODELS_DIR)
    parser.add_argument("--outputs-dir", type=Path, default=OUTPUTS_DIR)
    parser.add_argument(
        "--validation-out",
        type=Path,
        default=PROJECT_ROOT / "validation_predictions.csv",
    )
    parser.add_argument(
        "--december-out",
        type=Path,
        default=PROJECT_ROOT / "december_predictions.csv",
    )
    parser.add_argument("--summary-out", type=Path, default=None)
    args = parser.parse_args()

    result = run_phase5_pipeline(
        refit=args.refit,
        data_dir=args.data_dir,
        models_dir=args.models_dir,
        outputs_dir=args.outputs_dir,
        validation_out=args.validation_out,
        december_out=args.december_out,
        summary_out=args.summary_out,
    )
    val_dist = result["outputs"]["validation_predictions"]["distribution"]
    dec_dist = result["outputs"]["december_predictions"]["distribution"]
    print(f"Wrote validation predictions ({val_dist['count']:,} rows) to: {args.validation_out}")
    print(f"  min=${val_dist['min']:.2f}, median=${val_dist['median']:.2f}, mean=${val_dist['mean']:.2f}, max=${val_dist['max']:.2f}")
    print(f"Wrote December predictions ({dec_dist['count']} rows) to: {args.december_out}")
    print(f"  min=${dec_dist['min']:.2f}, median=${dec_dist['median']:.2f}, mean=${dec_dist['mean']:.2f}, max=${dec_dist['max']:.2f}")
    print(f"Saved Phase 5 summary to: {result['summary_path']}")


if __name__ == "__main__":
    main()
