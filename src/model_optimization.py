"""Chronological CV target screening, hyperparameter tuning, and OOF ensemble selection.

Strictly uses Expanding-Window CV Folds 1-3 (Mar-Apr, May-Jun, Jul-Aug) for
all tuning, target selection, and ensemble weight fitting. The Sep-Oct holdout
is never accessed inside this module.
"""

from __future__ import annotations

import time
from typing import Any, Literal

import numpy as np
import pandas as pd

from src.advanced_models import instantiate_candidate, reconstruct_usd_predictions
from src.baseline_models import TARGET_FORMULATIONS, TargetFormulation
from src.config import MIN_DISTANCE_MILES
from src.evaluation import HUBER_DELTA_USD, compute_regression_metrics
from src.validation import PreparedFoldData, create_expanding_window_folds, prepare_fold_data


def fit_predict_candidate(
    family: str,
    params: dict[str, Any],
    fold_data: PreparedFoldData,
    formulation: TargetFormulation,
) -> tuple[Any, np.ndarray, dict[str, Any]]:
    """Fit an unfitted candidate on ``fold_data`` and return (estimator, usd_pred, metrics)."""
    estimator = instantiate_candidate(family, params)
    dist_tr = np.maximum(fold_data.distance_train, MIN_DISTANCE_MILES)
    dist_va = np.maximum(fold_data.distance_val, MIN_DISTANCE_MILES)
    y_tr = fold_data.y_train

    t_fit_start = time.perf_counter()
    if formulation == "direct":
        estimator.fit(fold_data.X_train, y_tr)
    elif formulation == "rate_per_mile":
        estimator.fit(fold_data.X_train, y_tr / dist_tr)
    elif formulation == "rate_per_mile_weighted":
        estimator.fit(fold_data.X_train, y_tr / dist_tr, sample_weight=dist_tr)
    elif formulation == "log1p":
        estimator.fit(fold_data.X_train, np.log1p(np.maximum(y_tr, 0.0)))
    else:
        raise ValueError(f"Unsupported formulation: {formulation!r}")
    train_seconds = time.perf_counter() - t_fit_start

    t_pred_start = time.perf_counter()
    raw_t = estimator.predict(fold_data.X_val)
    usd_pred, raw_non_pos = reconstruct_usd_predictions(raw_t, dist_va, formulation)
    predict_seconds = time.perf_counter() - t_pred_start

    metrics = compute_regression_metrics(
        fold_data.y_val,
        usd_pred,
        huber_delta=HUBER_DELTA_USD,
        raw_non_positive_count=raw_non_pos,
    )
    metrics["train_seconds"] = float(train_seconds)
    metrics["predict_seconds"] = float(predict_seconds)
    return estimator, usd_pred, metrics


def evaluate_candidate_across_cv(
    *,
    candidate_id: str,
    family: str,
    params: dict[str, Any],
    formulation: TargetFormulation,
    cv_folds: list[PreparedFoldData],
) -> dict[str, Any]:
    """Evaluate a single candidate across all tuning CV folds (Folds 1-3)."""
    fold_records: list[dict[str, Any]] = []
    oof_preds: list[np.ndarray] = []
    oof_targets: list[np.ndarray] = []

    for prep in cv_folds:
        _est, y_pred, m = fit_predict_candidate(family, params, prep, formulation)
        fold_records.append(
            {
                "fold": prep.fold.name,
                "train_rows": int(len(prep.y_train)),
                "val_rows": int(len(prep.y_val)),
                **m,
            }
        )
        oof_preds.append(y_pred)
        oof_targets.append(prep.y_val)

    oof_pred_all = np.concatenate(oof_preds)
    oof_true_all = np.concatenate(oof_targets)
    oof_overall = compute_regression_metrics(
        oof_true_all, oof_pred_all, huber_delta=HUBER_DELTA_USD
    )

    rmses = [r["rmse"] for r in fold_records]
    maes = [r["mae"] for r in fold_records]
    hubers = [r["huber_loss"] for r in fold_records]
    med_aes = [r["median_ae"] for r in fold_records]
    r2s = [r["r2"] for r in fold_records]
    biases = [r["bias"] for r in fold_records]
    train_times = [r["train_seconds"] for r in fold_records]
    pred_times = [r["predict_seconds"] for r in fold_records]

    return {
        "candidate_id": candidate_id,
        "family": family,
        "params": params,
        "target_formulation": formulation,
        "fold_results": fold_records,
        "mean_cv_rmse": float(np.mean(rmses)),
        "std_cv_rmse": float(np.std(rmses)),
        "mean_cv_mae": float(np.mean(maes)),
        "std_cv_mae": float(np.std(maes)),
        "mean_cv_huber_loss": float(np.mean(hubers)),
        "mean_cv_median_ae": float(np.mean(med_aes)),
        "mean_cv_r2": float(np.mean(r2s)),
        "mean_cv_bias": float(np.mean(biases)),
        "total_train_seconds": float(np.sum(train_times)),
        "total_predict_seconds": float(np.sum(pred_times)),
        "oof_overall": oof_overall,
        "oof_predictions": oof_pred_all,
    }


def _candidate_search_space(winning_formulation: TargetFormulation) -> list[tuple[str, str, dict[str, Any], TargetFormulation]]:
    """Return the focused, documented Phase 4 hyperparameter search configurations."""
    configs: list[tuple[str, str, dict[str, Any], TargetFormulation]] = [
        # Phase 3 baseline reference (for direct CV comparison)
        (
            "rf_phase3_baseline",
            "random_forest",
            {
                "n_estimators": 30,
                "max_depth": 10,
                "min_samples_leaf": 10,
                "max_features_ratio": 0.34,
                "n_bins": 64,
                "random_state": 42,
            },
            "log1p",
        ),
        # Ridge regularization sweep (mitigates linear temporal extrapolation)
        ("ridge_alpha_1", "ridge", {"alpha": 1.0}, winning_formulation),
        ("ridge_alpha_10", "ridge", {"alpha": 10.0}, winning_formulation),
        ("ridge_alpha_100", "ridge", {"alpha": 100.0}, winning_formulation),
        # Tuned Random Forest configs (higher bin resolution + deeper trees)
        (
            "rf_tuned_d12_b128",
            "random_forest",
            {
                "n_estimators": 45,
                "max_depth": 12,
                "min_samples_leaf": 6,
                "max_features_ratio": 0.45,
                "n_bins": 128,
                "random_state": 42,
            },
            winning_formulation,
        ),
        (
            "rf_tuned_d14_b128",
            "random_forest",
            {
                "n_estimators": 45,
                "max_depth": 14,
                "min_samples_leaf": 8,
                "max_features_ratio": 0.34,
                "n_bins": 128,
                "random_state": 42,
            },
            winning_formulation,
        ),
        # Focused GBDT configs (varying depth, lr, estimators, regularization, loss)
        (
            "gbdt_huber_d4_120",
            "gbdt",
            {
                "n_estimators": 120,
                "learning_rate": 0.07,
                "max_depth": 4,
                "min_samples_leaf": 20,
                "reg_lambda": 10.0,
                "subsample": 0.85,
                "colsample_bytree": 0.75,
                "n_bins": 128,
                "loss": "huber",
                "random_state": 42,
            },
            winning_formulation,
        ),
        (
            "gbdt_huber_d5_150",
            "gbdt",
            {
                "n_estimators": 150,
                "learning_rate": 0.06,
                "max_depth": 5,
                "min_samples_leaf": 15,
                "reg_lambda": 10.0,
                "subsample": 0.85,
                "colsample_bytree": 0.75,
                "n_bins": 128,
                "loss": "huber",
                "random_state": 42,
            },
            winning_formulation,
        ),
        (
            "gbdt_huber_d6_120",
            "gbdt",
            {
                "n_estimators": 120,
                "learning_rate": 0.06,
                "max_depth": 6,
                "min_samples_leaf": 20,
                "reg_lambda": 15.0,
                "subsample": 0.80,
                "colsample_bytree": 0.65,
                "n_bins": 128,
                "loss": "huber",
                "random_state": 42,
            },
            winning_formulation,
        ),
        (
            "gbdt_l2_d4_120",
            "gbdt",
            {
                "n_estimators": 120,
                "learning_rate": 0.07,
                "max_depth": 4,
                "min_samples_leaf": 20,
                "reg_lambda": 10.0,
                "subsample": 0.85,
                "colsample_bytree": 0.75,
                "n_bins": 128,
                "loss": "squared_error",
                "random_state": 42,
            },
            winning_formulation,
        ),
        (
            "gbdt_l2_d5_150",
            "gbdt",
            {
                "n_estimators": 150,
                "learning_rate": 0.06,
                "max_depth": 5,
                "min_samples_leaf": 15,
                "reg_lambda": 15.0,
                "subsample": 0.80,
                "colsample_bytree": 0.65,
                "n_bins": 128,
                "loss": "squared_error",
                "random_state": 42,
            },
            winning_formulation,
        ),
        # Regularized Ridge + GBDT residual hybrid
        (
            "ridge_plus_gbdt_huber",
            "ridge_plus_gbdt",
            {
                "ridge_alpha": 100.0,
                "n_estimators": 120,
                "learning_rate": 0.07,
                "max_depth": 4,
                "min_samples_leaf": 20,
                "reg_lambda": 10.0,
                "subsample": 0.85,
                "colsample_bytree": 0.75,
                "n_bins": 128,
                "loss": "huber",
                "random_state": 42,
            },
            winning_formulation,
        ),
        (
            "ridge_plus_gbdt_l2",
            "ridge_plus_gbdt",
            {
                "ridge_alpha": 100.0,
                "n_estimators": 120,
                "learning_rate": 0.07,
                "max_depth": 4,
                "min_samples_leaf": 20,
                "reg_lambda": 10.0,
                "subsample": 0.85,
                "colsample_bytree": 0.75,
                "n_bins": 128,
                "loss": "squared_error",
                "random_state": 42,
            },
            winning_formulation,
        ),
    ]
    return configs


def select_oof_ensemble(
    *,
    candidates: list[dict[str, Any]],
    cv_folds: list[PreparedFoldData],
) -> dict[str, Any]:
    """Select ensemble weights strictly on Folds 1-3 OOF predictions.

    Tests pairwise and 3-way convex blends among the best single candidate from
    each family (``ridge``, ``random_forest``, ``gbdt``, ``ridge_plus_gbdt``).
    Rejects the ensemble unless it improves BOTH mean CV RMSE and mean CV Huber
    loss over the single best model.
    """
    best_by_family: dict[str, dict[str, Any]] = {}
    for cand in candidates:
        fam = cand["family"]
        if fam not in best_by_family or cand["mean_cv_rmse"] < best_by_family[fam]["mean_cv_rmse"]:
            best_by_family[fam] = cand

    # Rank single candidates by composite rank of CV RMSE + CV Huber + CV MAE
    single_sorted = sorted(candidates, key=lambda c: (c["mean_cv_rmse"], c["mean_cv_huber_loss"]))
    best_single = single_sorted[0]

    oof_true = np.concatenate([p.y_val for p in cv_folds])
    fold_slices: list[tuple[int, int]] = []
    cursor = 0
    for p in cv_folds:
        n = len(p.y_val)
        fold_slices.append((cursor, cursor + n))
        cursor += n

    # Pick top 3 distinct families for clean simplex search
    pool_families = [f for f in ("random_forest", "gbdt", "ridge", "ridge_plus_gbdt") if f in best_by_family]
    pool_cands = sorted([best_by_family[f] for f in pool_families], key=lambda c: c["mean_cv_rmse"])[:3]

    best_blend: dict[str, Any] | None = None
    step = 0.05
    grid = [round(i * step, 2) for i in range(21)]

    if len(pool_cands) == 3:
        c0, c1, c2 = pool_cands
        p0, p1, p2 = c0["oof_predictions"], c1["oof_predictions"], c2["oof_predictions"]
        for w0 in grid:
            for w1 in grid:
                w2 = round(1.0 - w0 - w1, 2)
                if w2 < -1e-9 or w2 > 1.0 + 1e-9:
                    continue
                w2 = max(0.0, w2)
                # Require at least two active models for an actual ensemble
                active_count = sum(w > 0.0 for w in (w0, w1, w2))
                if active_count < 2:
                    continue
                blend_oof = w0 * p0 + w1 * p1 + w2 * p2
                fold_metrics = []
                for idx_f, (s, e) in enumerate(fold_slices):
                    m = compute_regression_metrics(
                        oof_true[s:e], blend_oof[s:e], huber_delta=HUBER_DELTA_USD
                    )
                    m["fold"] = cv_folds[idx_f].fold.name
                    fold_metrics.append(m)
                mean_rmse = float(np.mean([m["rmse"] for m in fold_metrics]))
                mean_mae = float(np.mean([m["mae"] for m in fold_metrics]))
                mean_huber = float(np.mean([m["huber_loss"] for m in fold_metrics]))
                mean_med_ae = float(np.mean([m["median_ae"] for m in fold_metrics]))
                mean_r2 = float(np.mean([m["r2"] for m in fold_metrics]))
                mean_bias = float(np.mean([m["bias"] for m in fold_metrics]))

                # Composite selection objective on OOF CV: normalized RMSE + Huber
                if best_blend is None or (mean_rmse < best_blend["mean_cv_rmse"]):
                    best_blend = {
                        "components": [
                            {"candidate_id": c0["candidate_id"], "family": c0["family"], "target_formulation": c0["target_formulation"], "params": c0["params"], "weight": w0},
                            {"candidate_id": c1["candidate_id"], "family": c1["family"], "target_formulation": c1["target_formulation"], "params": c1["params"], "weight": w1},
                            {"candidate_id": c2["candidate_id"], "family": c2["family"], "target_formulation": c2["target_formulation"], "params": c2["params"], "weight": w2},
                        ],
                        "fold_results": fold_metrics,
                        "mean_cv_rmse": mean_rmse,
                        "std_cv_rmse": float(np.std([m["rmse"] for m in fold_metrics])),
                        "mean_cv_mae": mean_mae,
                        "std_cv_mae": float(np.std([m["mae"] for m in fold_metrics])),
                        "mean_cv_huber_loss": mean_huber,
                        "mean_cv_median_ae": mean_med_ae,
                        "mean_cv_r2": mean_r2,
                        "mean_cv_bias": mean_bias,
                        "oof_overall": compute_regression_metrics(
                            oof_true, blend_oof, huber_delta=HUBER_DELTA_USD
                        ),
                    }

    assert best_blend is not None
    improves_rmse = best_blend["mean_cv_rmse"] < best_single["mean_cv_rmse"] - 1e-6
    improves_huber = best_blend["mean_cv_huber_loss"] < best_single["mean_cv_huber_loss"] - 1e-6
    # Check per-fold consistency: improves RMSE or Huber on at least 2 of 3 folds
    fold_wins = sum(
        bf["rmse"] < sf["rmse"]
        for bf, sf in zip(best_blend["fold_results"], best_single["fold_results"])
    )
    accepted = bool(improves_rmse and improves_huber and fold_wins >= 2)
    best_blend["accepted"] = accepted
    best_blend["best_single_candidate_id"] = best_single["candidate_id"]
    best_blend["rejection_reason"] = (
        None
        if accepted
        else (
            f"Rejected: did not consistently improve both mean CV RMSE ({best_blend['mean_cv_rmse']:.2f} vs "
            f"{best_single['mean_cv_rmse']:.2f}) and Huber ({best_blend['mean_cv_huber_loss']:.1f} vs "
            f"{best_single['mean_cv_huber_loss']:.1f}) across folds (fold_wins={fold_wins}/3)."
        )
    )
    return best_blend


def optimize_feature_path(
    raw_train_test: pd.DataFrame,
    feature_set: Literal["universal", "full"],
) -> dict[str, Any]:
    """Run target formulation screen, hyperparameter tuning, and OOF ensemble selection on Folds 1-3."""
    all_expanding = create_expanding_window_folds(raw_train_test)
    # Strictly use Folds 1-3 (Mar-Apr, May-Jun, Jul-Aug); Fold 4 (Sep-Oct) is held out!
    tuning_folds_raw = [f for f in all_expanding if f.name != "fold_4_sep_oct"]
    cv_folds = [prepare_fold_data(f, feature_set=feature_set) for f in tuning_folds_raw]

    # Step 1: Target Formulation Screen (Folds 1-3 CV)
    target_screen_rows: list[dict[str, Any]] = []
    ref_gbdt_params = {
        "n_estimators": 100,
        "learning_rate": 0.08,
        "max_depth": 4,
        "min_samples_leaf": 20,
        "reg_lambda": 10.0,
        "subsample": 0.85,
        "colsample_bytree": 0.75,
        "n_bins": 128,
        "loss": "huber",
        "random_state": 42,
    }
    for formulation in TARGET_FORMULATIONS:
        for fam, params in [("ridge", {"alpha": 10.0}), ("gbdt", ref_gbdt_params)]:
            res = evaluate_candidate_across_cv(
                candidate_id=f"screen_{fam}_{formulation}",
                family=fam,
                params=params,
                formulation=formulation,
                cv_folds=cv_folds,
            )
            res_clean = {k: v for k, v in res.items() if k != "oof_predictions"}
            target_screen_rows.append(res_clean)

    # Pick winning target formulation based on best GBDT mean CV RMSE (tie-break Huber)
    gbdt_screen = [r for r in target_screen_rows if r["family"] == "gbdt"]
    winning_formulation = min(
        gbdt_screen, key=lambda r: (r["mean_cv_rmse"], r["mean_cv_huber_loss"])
    )["target_formulation"]

    # Step 2: Focused Hyperparameter Search on winning formulation (+ Phase 3 baseline ref)
    search_specs = _candidate_search_space(winning_formulation)
    candidate_results: list[dict[str, Any]] = []
    for cid, fam, params, form in search_specs:
        res = evaluate_candidate_across_cv(
            candidate_id=cid,
            family=fam,
            params=params,
            formulation=form,
            cv_folds=cv_folds,
        )
        candidate_results.append(res)

    # Step 3: Out-of-Fold Ensemble Weight Optimization on Folds 1-3
    ensemble_result = select_oof_ensemble(candidates=candidate_results, cv_folds=cv_folds)

    # Strip large OOF prediction arrays before returning JSON-ready optimization summary
    candidates_clean = [
        {k: v for k, v in c.items() if k != "oof_predictions"}
        for c in candidate_results
    ]
    candidates_ranked = sorted(
        candidates_clean, key=lambda c: (c["mean_cv_rmse"], c["mean_cv_huber_loss"])
    )

    return {
        "feature_set": feature_set,
        "n_features": len(cv_folds[0].feature_names),
        "tuning_folds": [p.fold.summary for p in cv_folds],
        "target_formulation_screen": target_screen_rows,
        "selected_target_formulation": winning_formulation,
        "candidates_ranked": candidates_ranked,
        "best_single_candidate": candidates_ranked[0],
        "oof_ensemble": ensemble_result,
    }
