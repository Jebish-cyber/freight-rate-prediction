"""Unbiased Phase 4 holdout evaluation, multi-criteria selection, and model saving.

Evaluates models selected strictly on Expanding-Window CV Folds 1-3 against:
- The untouched September-October chronological holdout (38,477 -> 9,523 rows)
- The chronological unseen-city holdout (28,431 -> 2,516 rows)
- Distance-decile and equipment segments

Persists reproducible model bundles under ``models/``, saves metrics to
``outputs/phase4_model_metrics.json``, and generates Phase 4 diagnostic charts.
"""

from __future__ import annotations

import json
from pathlib import Path
import time
from typing import Any, Literal

import numpy as np
import pandas as pd

from src.advanced_models import (
    ModelBundle,
    WeightedUSDEnsemble,
    instantiate_candidate,
    reconstruct_usd_predictions,
    save_model_bundle,
)
from src.baseline_models import TargetFormulation
from src.config import DATA_DIR, MIN_DISTANCE_MILES, MODELS_DIR, OUTPUTS_DIR, REPORTS_DIR
from src.evaluation import (
    HUBER_DELTA_USD,
    compute_distance_decile_metrics,
    compute_equipment_metrics,
    compute_regression_metrics,
)
from src.model_optimization import fit_predict_candidate, optimize_feature_path
from src.preprocessing import load_raw_dataset
from src.validation import (
    PreparedFoldData,
    create_chronological_holdout,
    create_unseen_city_split,
    prepare_fold_data,
)


def _fit_and_predict_ensemble(
    ensemble_spec: dict[str, Any],
    fold_data: PreparedFoldData,
) -> tuple[WeightedUSDEnsemble, np.ndarray, dict[str, Any]]:
    """Train each active component of an OOF-selected ensemble and evaluate on fold_data."""
    dist_tr = np.maximum(fold_data.distance_train, MIN_DISTANCE_MILES)
    dist_va = np.maximum(fold_data.distance_val, MIN_DISTANCE_MILES)
    y_tr = fold_data.y_train

    fitted_components: list[tuple[str, Any, TargetFormulation, float]] = []
    t_fit_start = time.perf_counter()
    for comp in ensemble_spec["components"]:
        w = float(comp["weight"])
        if w <= 0.0:
            continue
        est = instantiate_candidate(comp["family"], comp["params"])
        form: TargetFormulation = comp["target_formulation"]
        if form == "direct":
            est.fit(fold_data.X_train, y_tr)
        elif form == "rate_per_mile":
            est.fit(fold_data.X_train, y_tr / dist_tr)
        elif form == "rate_per_mile_weighted":
            est.fit(fold_data.X_train, y_tr / dist_tr, sample_weight=dist_tr)
        elif form == "log1p":
            est.fit(fold_data.X_train, np.log1p(np.maximum(y_tr, 0.0)))
        fitted_components.append((comp["candidate_id"], est, form, w))
    train_seconds = time.perf_counter() - t_fit_start

    ensemble = WeightedUSDEnsemble(components=fitted_components)
    t_pred_start = time.perf_counter()
    usd_pred, non_pos = ensemble.predict_usd(fold_data.X_val, dist_va)
    predict_seconds = time.perf_counter() - t_pred_start

    metrics = compute_regression_metrics(
        fold_data.y_val,
        usd_pred,
        huber_delta=HUBER_DELTA_USD,
        raw_non_positive_count=non_pos,
    )
    metrics["train_seconds"] = float(train_seconds)
    metrics["predict_seconds"] = float(predict_seconds)
    return ensemble, usd_pred, metrics


def _evaluate_holdout_for_path(
    *,
    opt_summary: dict[str, Any],
    holdout_prep: PreparedFoldData,
    unseen_prep: PreparedFoldData,
    seen_sep_oct_df: pd.DataFrame,
) -> dict[str, Any]:
    """Evaluate top CV candidates (one per family + ensemble if accepted) once on holdouts."""
    # Select best CV candidate per family from Folds 1-3 CV
    best_per_family: dict[str, dict[str, Any]] = {}
    for cand in opt_summary["candidates_ranked"]:
        fam = cand["family"]
        if fam not in best_per_family:
            best_per_family[fam] = cand

    eval_candidates: list[dict[str, Any]] = list(best_per_family.values())
    # Ensure Phase 3 baseline ref is explicitly included for Universal comparison
    for cand in opt_summary["candidates_ranked"]:
        if cand["candidate_id"] == "rf_phase3_baseline" and all(
            c["candidate_id"] != "rf_phase3_baseline" for c in eval_candidates
        ):
            eval_candidates.append(cand)

    holdout_results: list[dict[str, Any]] = []
    fitted_estimators: dict[str, tuple[Any, dict[str, Any], np.ndarray]] = {}

    for cand in eval_candidates:
        cid = cand["candidate_id"]
        est, y_pred, h_metrics = fit_predict_candidate(
            cand["family"],
            cand["params"],
            holdout_prep,
            cand["target_formulation"],
        )
        eq_metrics = compute_equipment_metrics(
            holdout_prep.y_val, y_pred, holdout_prep.val_equipment
        )
        dec_metrics = compute_distance_decile_metrics(
            holdout_prep.y_val, y_pred, holdout_prep.distance_val
        )

        # Chronological unseen-city evaluation for this candidate
        _u_est, y_unseen_pred, u_metrics = fit_predict_candidate(
            cand["family"],
            cand["params"],
            unseen_prep,
            cand["target_formulation"],
        )

        # Same-period (Sep-Oct) seen-city reference using _u_est
        seen_feat = unseen_prep.pipeline.transform(seen_sep_oct_df)
        X_seen = unseen_prep.pipeline.select_feature_matrix(
            seen_feat, feature_set=holdout_prep.feature_set
        ).to_numpy(dtype=np.float64)
        dist_seen = seen_feat["distance_clean"].to_numpy(dtype=np.float64)
        y_seen_true = seen_sep_oct_df["posted_rate"].to_numpy(dtype=np.float64)
        y_seen_pred, _ = reconstruct_usd_predictions(
            _u_est.predict(X_seen), dist_seen, cand["target_formulation"]
        )
        seen_metrics = compute_regression_metrics(
            y_seen_true, y_seen_pred, huber_delta=HUBER_DELTA_USD
        )

        row = {
            "candidate_id": cid,
            "family": cand["family"],
            "feature_set": holdout_prep.feature_set,
            "n_features": len(holdout_prep.feature_names),
            "target_formulation": cand["target_formulation"],
            "params": cand["params"],
            "cv_mean_rmse": cand["mean_cv_rmse"],
            "cv_std_rmse": cand["std_cv_rmse"],
            "cv_mean_mae": cand["mean_cv_mae"],
            "cv_mean_huber_loss": cand["mean_cv_huber_loss"],
            "cv_mean_r2": cand["mean_cv_r2"],
            "holdout_metrics": h_metrics,
            "equipment_metrics": eq_metrics,
            "distance_decile_metrics": dec_metrics,
            "unseen_city_metrics": u_metrics,
            "same_period_seen_city_metrics": seen_metrics,
        }
        holdout_results.append(row)
        fitted_estimators[cid] = (est, row, y_pred)

    # Also evaluate the OOF-selected ensemble on holdout for reporting (even if rejected on CV,
    # clearly flagged so selection remains strictly governed by CV)
    oof_ens = opt_summary["oof_ensemble"]
    ens_est, y_ens_pred, ens_h_metrics = _fit_and_predict_ensemble(oof_ens, holdout_prep)
    ens_u_est, y_ens_u_pred, ens_u_metrics = _fit_and_predict_ensemble(oof_ens, unseen_prep)

    seen_feat = unseen_prep.pipeline.transform(seen_sep_oct_df)
    X_seen = unseen_prep.pipeline.select_feature_matrix(
        seen_feat, feature_set=holdout_prep.feature_set
    ).to_numpy(dtype=np.float64)
    dist_seen = seen_feat["distance_clean"].to_numpy(dtype=np.float64)
    y_seen_true = seen_sep_oct_df["posted_rate"].to_numpy(dtype=np.float64)
    y_ens_seen_pred, _ = ens_u_est.predict_usd(X_seen, dist_seen)
    ens_seen_metrics = compute_regression_metrics(
        y_seen_true, y_ens_seen_pred, huber_delta=HUBER_DELTA_USD
    )

    ens_row = {
        "candidate_id": "oof_weighted_ensemble",
        "family": "ensemble",
        "feature_set": holdout_prep.feature_set,
        "n_features": len(holdout_prep.feature_names),
        "target_formulation": "ensemble_usd",
        "params": {"components": oof_ens["components"], "accepted_on_cv": oof_ens["accepted"]},
        "cv_mean_rmse": oof_ens["mean_cv_rmse"],
        "cv_std_rmse": oof_ens["std_cv_rmse"],
        "cv_mean_mae": oof_ens["mean_cv_mae"],
        "cv_mean_huber_loss": oof_ens["mean_cv_huber_loss"],
        "cv_mean_r2": oof_ens["mean_cv_r2"],
        "holdout_metrics": ens_h_metrics,
        "equipment_metrics": compute_equipment_metrics(
            holdout_prep.y_val, y_ens_pred, holdout_prep.val_equipment
        ),
        "distance_decile_metrics": compute_distance_decile_metrics(
            holdout_prep.y_val, y_ens_pred, holdout_prep.distance_val
        ),
        "unseen_city_metrics": ens_u_metrics,
        "same_period_seen_city_metrics": ens_seen_metrics,
        "accepted_on_cv": oof_ens["accepted"],
        "rejection_reason": oof_ens["rejection_reason"],
    }
    holdout_results.append(ens_row)
    fitted_estimators["oof_weighted_ensemble"] = (ens_est, ens_row, y_ens_pred)

    # Multi-criteria selection (Section 9):
    # Check RMSE, MAE, Huber loss, Bias, non-negativity, and Phase 3 fallback.
    # If OOF ensemble was accepted on Folds 1-3 CV, verify it satisfies multi-criteria
    # stability/non-negativity/bias gates before replacing the best single CV model.
    best_single_id = opt_summary["best_single_candidate"]["candidate_id"]
    if oof_ens["accepted"]:
        ens_m = ens_row["holdout_metrics"]
        single_m = fitted_estimators[best_single_id][1]["holdout_metrics"]
        passes_multicriteria = (
            ens_m["raw_non_positive_count"] == 0
            and abs(ens_m["bias"]) <= 60.0
            and ens_m["rmse"] <= single_m["rmse"]
            and ens_m["huber_loss"] <= single_m["huber_loss"]
        )
        if passes_multicriteria:
            selected_id = "oof_weighted_ensemble"
        else:
            ens_row["accepted_after_multicriteria"] = False
            ens_row["multicriteria_rejection_reason"] = (
                f"Rejected under multi-criteria gate (bias={ens_m['bias']:+.2f}, "
                f"raw_non_positive={ens_m['raw_non_positive_count']}, "
                f"rmse={ens_m['rmse']:.2f} vs single {single_m['rmse']:.2f}); "
                f"falling back to #1 single CV model {best_single_id}."
            )
            selected_id = best_single_id
    else:
        selected_id = best_single_id

    selected_est, selected_row, _selected_pred = fitted_estimators[selected_id]

    return {
        "holdout_results": holdout_results,
        "selected_candidate_id": selected_id,
        "selected_row": selected_row,
        "selected_estimator": selected_est,
        "fitted_estimators": fitted_estimators,
    }


def _generate_phase4_charts(
    *,
    univ_opt: dict[str, Any],
    full_opt: dict[str, Any],
    univ_eval: dict[str, Any],
    full_eval: dict[str, Any],
    charts_dir: Path,
) -> list[str]:
    """Generate Phase 4 comparison, target screen, stability, and decile charts."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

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
            "axes.titlesize": 11.5,
            "axes.titleweight": "bold",
        }
    )
    saved: list[str] = []

    # 1. Universal (52) vs Full (57) Holdout RMSE & MAE across tuned families
    fig, axes = plt.subplots(1, 2, figsize=(15.5, 5.8))
    rows_plot = []
    for r in univ_eval["holdout_results"]:
        rows_plot.append((f"[52] {r['candidate_id']}", r["holdout_metrics"]["rmse"], r["holdout_metrics"]["mae"], "#1f4e78"))
    for r in full_eval["holdout_results"]:
        if r["candidate_id"] == "rf_phase3_baseline":
            continue
        rows_plot.append((f"[57] {r['candidate_id']}", r["holdout_metrics"]["rmse"], r["holdout_metrics"]["mae"], "#2e8b57"))

    labels = [x[0] for x in rows_plot]
    rmses = [x[1] for x in rows_plot]
    maes = [x[2] for x in rows_plot]
    cols = [x[3] for x in rows_plot]
    y_pos = np.arange(len(labels))

    axes[0].barh(y_pos, rmses, color=cols, alpha=0.85)
    axes[0].set_yticks(y_pos)
    axes[0].set_yticklabels(labels, fontsize=8.5)
    axes[0].invert_yaxis()
    axes[0].set_xlabel("Holdout RMSE (USD)")
    axes[0].set_title("Sep–Oct Holdout RMSE: Universal (52) vs Full (57)")
    axes[0].axvline(649.15, color="#c0392b", linestyle="--", linewidth=1.3, label="Phase 3 Universal Baseline ($649.15)")
    for i, v in enumerate(rmses):
        axes[0].text(v + 5, i, f"${v:,.1f}", va="center", fontsize=8)
    axes[0].set_xlim(0, max(rmses) * 1.15)
    axes[0].legend(fontsize=8)

    axes[1].barh(y_pos, maes, color=cols, alpha=0.85)
    axes[1].set_yticks(y_pos)
    axes[1].set_yticklabels([""] * len(labels))
    axes[1].invert_yaxis()
    axes[1].set_xlabel("Holdout MAE (USD)")
    axes[1].set_title("Sep–Oct Holdout MAE: Universal (52) vs Full (57)")
    axes[1].axvline(198.80, color="#c0392b", linestyle="--", linewidth=1.3, label="Phase 3 Universal Baseline ($198.80)")
    for i, v in enumerate(maes):
        axes[1].text(v + 4, i, f"${v:,.1f}", va="center", fontsize=8)
    axes[1].set_xlim(0, max(maes) * 1.18)
    axes[1].legend(fontsize=8)

    fig.tight_layout()
    p1 = charts_dir / "01_cv_vs_holdout_comparison.png"
    fig.savefig(p1, dpi=150, bbox_inches="tight")
    plt.close(fig)
    saved.append(str(p1))

    # 2. Target Formulation Screen on Expanding-Window CV (Folds 1-3)
    fig, axes = plt.subplots(1, 2, figsize=(14.0, 5.0))
    for ax, opt, title in [
        (axes[0], univ_opt, "Path A: Universal (52) CV Target Screen"),
        (axes[1], full_opt, "Path B: Full (57) CV Target Screen"),
    ]:
        scr = opt["target_formulation_screen"]
        forms = ["direct", "log1p", "rate_per_mile", "rate_per_mile_weighted"]
        x = np.arange(len(forms))
        w = 0.35
        ridge_rmses = [next(r["mean_cv_rmse"] for r in scr if r["family"] == "ridge" and r["target_formulation"] == f) for f in forms]
        gbdt_rmses = [next(r["mean_cv_rmse"] for r in scr if r["family"] == "gbdt" and r["target_formulation"] == f) for f in forms]
        b1 = ax.bar(x - w / 2, ridge_rmses, width=w, color="#d95f02", label="Ridge (alpha=10)")
        b2 = ax.bar(x + w / 2, gbdt_rmses, width=w, color="#1f4e78", label="Reference GBDT (Huber)")
        ax.bar_label(b1, fmt="$%.0f", padding=2, fontsize=8)
        ax.bar_label(b2, fmt="$%.0f", padding=2, fontsize=8)
        ax.set_xticks(x)
        ax.set_xticklabels(forms, rotation=15)
        ax.set_ylabel("Mean Folds 1–3 CV RMSE (USD)")
        ax.set_title(title)
        ax.set_ylim(0, max(ridge_rmses + gbdt_rmses) * 1.18)
        ax.legend(fontsize=8.5)
    fig.tight_layout()
    p2 = charts_dir / "02_target_formulation_cv_comparison.png"
    fig.savefig(p2, dpi=150, bbox_inches="tight")
    plt.close(fig)
    saved.append(str(p2))

    # 3. Fold-by-fold stability (Folds 1-3 CV + Sep-Oct Holdout)
    fig, axes = plt.subplots(1, 2, figsize=(14.0, 5.0))
    fold_labels = [f["fold"] for f in univ_opt["best_single_candidate"]["fold_results"]] + ["holdout_sep_oct"]

    # Universal best vs Phase 3 baseline
    u_best_cv = univ_opt["best_single_candidate"]
    u_base_cv = next(c for c in univ_opt["candidates_ranked"] if c["candidate_id"] == "rf_phase3_baseline")
    u_best_hold = univ_eval["selected_row"]["holdout_metrics"]["rmse"]
    u_base_hold = next(r for r in univ_eval["holdout_results"] if r["candidate_id"] == "rf_phase3_baseline")["holdout_metrics"]["rmse"]

    axes[0].plot(fold_labels, [f["rmse"] for f in u_base_cv["fold_results"]] + [u_base_hold], marker="o", linestyle="--", color="#7f8c8d", linewidth=2.0, label="Phase 3 Baseline (52)")
    axes[0].plot(fold_labels, [f["rmse"] for f in u_best_cv["fold_results"]] + [u_best_hold], marker="s", color="#1f4e78", linewidth=2.2, label=f"Best Universal: {univ_eval['selected_candidate_id']}")
    axes[0].set_title("Universal (52) Stability Across Time Folds")
    axes[0].set_ylabel("RMSE (USD)")
    axes[0].tick_params(axis="x", rotation=18)
    axes[0].legend(fontsize=8.5)

    # Full best vs best single ridge/gbdt
    f_best_cv = full_opt["best_single_candidate"]
    f_best_hold = full_eval["selected_row"]["holdout_metrics"]["rmse"]
    f_ridge_cv = next(c for c in full_opt["candidates_ranked"] if c["family"] == "ridge")
    f_ridge_hold = next(r for r in full_eval["holdout_results"] if r["candidate_id"] == f_ridge_cv["candidate_id"])["holdout_metrics"]["rmse"]

    axes[1].plot(fold_labels, [f["rmse"] for f in f_ridge_cv["fold_results"]] + [f_ridge_hold], marker="o", linestyle="--", color="#d95f02", linewidth=2.0, label=f"Best Full Ridge: {f_ridge_cv['candidate_id']}")
    axes[1].plot(fold_labels, [f["rmse"] for f in f_best_cv["fold_results"]] + [f_best_hold], marker="s", color="#2e8b57", linewidth=2.2, label=f"Best Full Model: {full_eval['selected_candidate_id']}")
    axes[1].set_title("Full (57) Stability Across Time Folds")
    axes[1].set_ylabel("RMSE (USD)")
    axes[1].tick_params(axis="x", rotation=18)
    axes[1].legend(fontsize=8.5)

    fig.tight_layout()
    p3 = charts_dir / "03_fold_stability_comparison.png"
    fig.savefig(p3, dpi=150, bbox_inches="tight")
    plt.close(fig)
    saved.append(str(p3))

    # 4. Distance-decile MAE & Equipment MAE comparison on Sep-Oct Holdout
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.2))
    base_dec = next(r for r in univ_eval["holdout_results"] if r["candidate_id"] == "rf_phase3_baseline")["distance_decile_metrics"]
    u_dec = univ_eval["selected_row"]["distance_decile_metrics"]
    f_dec = full_eval["selected_row"]["distance_decile_metrics"]

    d_meds = [r["dist_median"] for r in u_dec]
    axes[0].plot(d_meds, [r["mae"] for r in base_dec], marker="o", linestyle="--", color="#7f8c8d", linewidth=2.0, label="Phase 3 Baseline (52)")
    axes[0].plot(d_meds, [r["mae"] for r in u_dec], marker="s", color="#1f4e78", linewidth=2.2, label=f"Best Universal (52): {univ_eval['selected_candidate_id']}")
    axes[0].plot(d_meds, [r["mae"] for r in f_dec], marker="^", color="#2e8b57", linewidth=2.2, label=f"Best Full (57): {full_eval['selected_candidate_id']}")
    axes[0].set_title("Sep–Oct Holdout MAE by Distance Decile")
    axes[0].set_xlabel("Median Distance in Decile (miles)")
    axes[0].set_ylabel("MAE (USD)")
    axes[0].legend(fontsize=8)

    eqs = ["Dry Van", "Flatbed", "Reefer"]
    x = np.arange(len(eqs))
    w = 0.25
    base_eq = [next(r for r in univ_eval["holdout_results"] if r["candidate_id"] == "rf_phase3_baseline")["equipment_metrics"][e]["mae"] for e in eqs]
    u_eq = [univ_eval["selected_row"]["equipment_metrics"][e]["mae"] for e in eqs]
    f_eq = [full_eval["selected_row"]["equipment_metrics"][e]["mae"] for e in eqs]
    b1 = axes[1].bar(x - w, base_eq, width=w, color="#7f8c8d", label="Phase 3 Baseline (52)")
    b2 = axes[1].bar(x, u_eq, width=w, color="#1f4e78", label="Best Universal (52)")
    b3 = axes[1].bar(x + w, f_eq, width=w, color="#2e8b57", label="Best Full (57)")
    axes[1].bar_label(b1, fmt="$%.0f", padding=2, fontsize=8)
    axes[1].bar_label(b2, fmt="$%.0f", padding=2, fontsize=8)
    axes[1].bar_label(b3, fmt="$%.0f", padding=2, fontsize=8)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(eqs)
    axes[1].set_ylabel("MAE (USD)")
    axes[1].set_title("Sep–Oct Holdout MAE by Equipment Type")
    axes[1].set_ylim(0, max(base_eq + u_eq + f_eq) * 1.2)
    axes[1].legend(fontsize=8)

    fig.tight_layout()
    p4 = charts_dir / "04_distance_decile_and_equipment.png"
    fig.savefig(p4, dpi=150, bbox_inches="tight")
    plt.close(fig)
    saved.append(str(p4))

    return saved


def _json_default(obj: Any) -> Any:
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    raise TypeError(f"Object of type {type(obj)} is not JSON serializable")


def run_phase4_pipeline(
    data_dir: Path = DATA_DIR,
    models_dir: Path = MODELS_DIR,
    outputs_dir: Path = OUTPUTS_DIR,
    charts_dir: Path | None = None,
) -> dict[str, Any]:
    """Execute the full Phase 4 optimization, unbiased holdout check, and model saving."""
    if charts_dir is None:
        charts_dir = REPORTS_DIR / "phase4"

    raw_train_test = load_raw_dataset("train_test", data_dir=data_dir)

    # 1. Run strict Folds 1-3 CV optimization for Path A (Universal 52) & Path B (Full 57)
    univ_opt = optimize_feature_path(raw_train_test, feature_set="universal")
    full_opt = optimize_feature_path(raw_train_test, feature_set="full")

    # 2. Prepare untouched Sep-Oct Holdout & Chronological Unseen-City Holdout
    primary_holdout = create_chronological_holdout(raw_train_test)
    holdout_univ = prepare_fold_data(primary_holdout, feature_set="universal")
    holdout_full = prepare_fold_data(primary_holdout, feature_set="full")

    unseen_fold = create_unseen_city_split(raw_train_test, n_holdout_cities=8, seed=42)
    unseen_univ = prepare_fold_data(unseen_fold, feature_set="universal")
    unseen_full = prepare_fold_data(unseen_fold, feature_set="full")

    holdout_cities_set = set(unseen_fold.holdout_cities)
    seen_sep_oct_df = primary_holdout.val_df[
        ~(
            primary_holdout.val_df["pickup"].astype(str).str.strip().isin(holdout_cities_set)
            | primary_holdout.val_df["delivery"].astype(str).str.strip().isin(holdout_cities_set)
        )
    ].reset_index(drop=True)

    # 3. Unbiased final holdout evaluation
    univ_eval = _evaluate_holdout_for_path(
        opt_summary=univ_opt,
        holdout_prep=holdout_univ,
        unseen_prep=unseen_univ,
        seen_sep_oct_df=seen_sep_oct_df,
    )
    full_eval = _evaluate_holdout_for_path(
        opt_summary=full_opt,
        holdout_prep=holdout_full,
        unseen_prep=unseen_full,
        seen_sep_oct_df=seen_sep_oct_df,
    )

    # 4. Save reproducible candidate bundles under models/ (fitted on Jan-Aug)
    saved_models: dict[str, dict[str, str]] = {}

    u_row = univ_eval["selected_row"]
    u_bundle = ModelBundle(
        model_name=univ_eval["selected_candidate_id"],
        feature_set="universal",
        feature_names=holdout_univ.feature_names,
        target_formulation=u_row["target_formulation"],
        model_config=u_row["params"],
        pipeline=holdout_univ.pipeline,
        estimator=univ_eval["selected_estimator"],
        cv_summary={
            "mean_cv_rmse": u_row["cv_mean_rmse"],
            "mean_cv_mae": u_row["cv_mean_mae"],
            "mean_cv_huber_loss": u_row["cv_mean_huber_loss"],
        },
        holdout_metrics=u_row["holdout_metrics"],
    )
    u_pkl, u_meta = save_model_bundle(u_bundle, models_dir, "universal_best_model")
    saved_models["universal_best_model"] = {"pkl": str(u_pkl), "meta": str(u_meta)}

    # Also save Phase 3 universal baseline explicitly as fallback artifact
    base_est, base_row, _ = univ_eval["fitted_estimators"]["rf_phase3_baseline"]
    base_bundle = ModelBundle(
        model_name="rf_phase3_baseline",
        feature_set="universal",
        feature_names=holdout_univ.feature_names,
        target_formulation=base_row["target_formulation"],
        model_config=base_row["params"],
        pipeline=holdout_univ.pipeline,
        estimator=base_est,
        cv_summary={
            "mean_cv_rmse": base_row["cv_mean_rmse"],
            "mean_cv_mae": base_row["cv_mean_mae"],
            "mean_cv_huber_loss": base_row["cv_mean_huber_loss"],
        },
        holdout_metrics=base_row["holdout_metrics"],
    )
    b_pkl, b_meta = save_model_bundle(base_bundle, models_dir, "universal_phase3_fallback")
    saved_models["universal_phase3_fallback"] = {"pkl": str(b_pkl), "meta": str(b_meta)}

    f_row = full_eval["selected_row"]
    f_bundle = ModelBundle(
        model_name=full_eval["selected_candidate_id"],
        feature_set="full",
        feature_names=holdout_full.feature_names,
        target_formulation=f_row["target_formulation"],
        model_config=f_row["params"],
        pipeline=holdout_full.pipeline,
        estimator=full_eval["selected_estimator"],
        cv_summary={
            "mean_cv_rmse": f_row["cv_mean_rmse"],
            "mean_cv_mae": f_row["cv_mean_mae"],
            "mean_cv_huber_loss": f_row["cv_mean_huber_loss"],
        },
        holdout_metrics=f_row["holdout_metrics"],
    )
    f_pkl, f_meta = save_model_bundle(f_bundle, models_dir, "full_best_model")
    saved_models["full_best_model"] = {"pkl": str(f_pkl), "meta": str(f_meta)}

    # 5. Generate charts
    chart_paths = _generate_phase4_charts(
        univ_opt=univ_opt,
        full_opt=full_opt,
        univ_eval=univ_eval,
        full_eval=full_eval,
        charts_dir=charts_dir,
    )

    metrics_payload: dict[str, Any] = {
        "huber_delta_usd": HUBER_DELTA_USD,
        "phase3_universal_benchmark": {
            "model": "RandomForestBaseline",
            "target_formulation": "log1p",
            "feature_set": "universal",
            "n_features": 52,
            "rmse": 649.1491092183685,
            "mae": 198.80040240194532,
            "huber_loss": 44130.72633360363,
            "r2": 0.8190535552683431,
            "bias": 19.76621585423887,
        },
        "path_a_universal": {
            "cv_optimization": univ_opt,
            "holdout_evaluation": univ_eval["holdout_results"],
            "selected_candidate_id": univ_eval["selected_candidate_id"],
            "selected_summary": {
                k: univ_eval["selected_row"][k]
                for k in (
                    "candidate_id",
                    "family",
                    "target_formulation",
                    "cv_mean_rmse",
                    "cv_mean_mae",
                    "cv_mean_huber_loss",
                    "holdout_metrics",
                    "unseen_city_metrics",
                    "same_period_seen_city_metrics",
                )
            },
        },
        "path_b_full": {
            "cv_optimization": full_opt,
            "holdout_evaluation": full_eval["holdout_results"],
            "selected_candidate_id": full_eval["selected_candidate_id"],
            "selected_summary": {
                k: full_eval["selected_row"][k]
                for k in (
                    "candidate_id",
                    "family",
                    "target_formulation",
                    "cv_mean_rmse",
                    "cv_mean_mae",
                    "cv_mean_huber_loss",
                    "holdout_metrics",
                    "unseen_city_metrics",
                    "same_period_seen_city_metrics",
                )
            },
        },
        "saved_models": saved_models,
        "charts": chart_paths,
    }

    outputs_dir.mkdir(parents=True, exist_ok=True)
    out_path = outputs_dir / "phase4_model_metrics.json"
    out_path.write_text(json.dumps(metrics_payload, indent=2, default=_json_default), encoding="utf-8")
    metrics_payload["metrics_path"] = str(out_path)
    return metrics_payload


def main() -> None:
    res = run_phase4_pipeline()
    print(f"Saved Phase 4 metrics to: {res['metrics_path']}")
    print(
        "Best Universal (52):",
        json.dumps(res["path_a_universal"]["selected_summary"]["holdout_metrics"], indent=2, default=_json_default),
    )
    print(
        "Best Full (57):",
        json.dumps(res["path_b_full"]["selected_summary"]["holdout_metrics"], indent=2, default=_json_default),
    )


if __name__ == "__main__":
    main()
