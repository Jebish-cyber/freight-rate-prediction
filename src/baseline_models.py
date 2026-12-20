"""Baseline regression models, target formulation wrappers, and Phase 3 runner.

Implements lightweight, deterministic baseline regressors using NumPy and Pandas
(no external dependencies beyond ``requirements.txt``):
- ``DummyRegressorBaseline`` (mean/median constant baseline)
- ``RidgeRegressionBaseline`` (standardized L2-regularized linear regression)
- ``RandomForestBaseline`` (bootstrap-aggregated histogram CART trees)

All models support ``sample_weight`` for comparing unweighted vs distance-weighted
``rate_per_mile`` training alongside direct ``posted_rate`` and ``log1p(posted_rate)``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd

from src.config import DATA_DIR, MIN_DISTANCE_MILES, OUTPUTS_DIR, REPORTS_DIR
from src.evaluation import (
    HUBER_DELTA_USD,
    compute_distance_decile_metrics,
    compute_equipment_metrics,
    compute_regression_metrics,
    compute_unseen_location_metrics,
    generate_phase3_charts,
)
from src.feature_engineering import reconstruct_rate_from_rpm
from src.preprocessing import load_raw_dataset
from src.validation import (
    PreparedFoldData,
    create_chronological_holdout,
    create_expanding_window_folds,
    create_unseen_city_split,
    prepare_fold_data,
)

TargetFormulation = Literal[
    "direct",
    "rate_per_mile",
    "rate_per_mile_weighted",
    "log1p",
]
TARGET_FORMULATIONS: tuple[TargetFormulation, ...] = (
    "direct",
    "rate_per_mile",
    "rate_per_mile_weighted",
    "log1p",
)


@dataclass
class DummyRegressorBaseline:
    """Constant baseline predicting the (optionally weighted) training mean or median."""

    strategy: Literal["mean", "median"] = "mean"
    constant_: float = 0.0
    is_fitted_: bool = False

    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        sample_weight: np.ndarray | None = None,
    ) -> "DummyRegressorBaseline":
        y_arr = np.asarray(y, dtype=np.float64)
        if self.strategy == "median":
            self.constant_ = float(np.median(y_arr))
        elif sample_weight is not None:
            w = np.asarray(sample_weight, dtype=np.float64)
            self.constant_ = float(np.average(y_arr, weights=w))
        else:
            self.constant_ = float(np.mean(y_arr))
        self.is_fitted_ = True
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        if not self.is_fitted_:
            raise RuntimeError("DummyRegressorBaseline must be fitted before predict().")
        return np.full(len(X), self.constant_, dtype=np.float64)


@dataclass
class RidgeRegressionBaseline:
    """Standardized L2-regularized linear regression solved analytically in closed form."""

    alpha: float = 1.0
    mean_: np.ndarray = field(default_factory=lambda: np.empty(0))
    scale_: np.ndarray = field(default_factory=lambda: np.empty(0))
    intercept_: float = 0.0
    coef_: np.ndarray = field(default_factory=lambda: np.empty(0))
    is_fitted_: bool = False

    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        sample_weight: np.ndarray | None = None,
    ) -> "RidgeRegressionBaseline":
        X_arr = np.asarray(X, dtype=np.float64)
        y_arr = np.asarray(y, dtype=np.float64)
        n_samples, n_features = X_arr.shape

        if sample_weight is not None:
            w = np.asarray(sample_weight, dtype=np.float64)
            w_norm = w / np.mean(w)
        else:
            w_norm = np.ones(n_samples, dtype=np.float64)

        self.mean_ = np.mean(X_arr, axis=0)
        std = np.std(X_arr, axis=0)
        self.scale_ = np.where(std > 1e-12, std, 1.0)

        Xs = (X_arr - self.mean_) / self.scale_
        X_aug = np.hstack([np.ones((n_samples, 1), dtype=np.float64), Xs])

        # Weighted normal equations with unpenalized intercept
        Xw = X_aug * w_norm[:, None]
        xtx = Xw.T @ X_aug
        reg_diag = np.zeros(n_features + 1, dtype=np.float64)
        reg_diag[1:] = self.alpha
        xtx += np.diag(reg_diag)
        xty = Xw.T @ y_arr

        beta = np.linalg.solve(xtx, xty)
        self.intercept_ = float(beta[0])
        self.coef_ = beta[1:].copy()
        self.is_fitted_ = True
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        if not self.is_fitted_:
            raise RuntimeError("RidgeRegressionBaseline must be fitted before predict().")
        X_arr = np.asarray(X, dtype=np.float64)
        Xs = (X_arr - self.mean_) / self.scale_
        return self.intercept_ + Xs @ self.coef_


@dataclass
class _FlatTree:
    features: np.ndarray
    thresholds: np.ndarray
    left_children: np.ndarray
    right_children: np.ndarray
    values: np.ndarray

    def predict(self, X: np.ndarray) -> np.ndarray:
        cur = np.zeros(len(X), dtype=np.int32)
        while True:
            f = self.features[cur]
            active = f >= 0
            if not np.any(active):
                break
            c_act = cur[active]
            go_left = X[active, f[active]] <= self.thresholds[c_act]
            cur[active] = np.where(go_left, self.left_children[c_act], self.right_children[c_act])
        return self.values[cur]


@dataclass
class RandomForestBaseline:
    """Conservative histogram-binned CART Random Forest regressor in pure NumPy."""

    n_estimators: int = 30
    max_depth: int = 10
    min_samples_leaf: int = 10
    max_features_ratio: float = 0.34
    n_bins: int = 64
    random_state: int = 42
    trees_: list[_FlatTree] = field(default_factory=list)
    is_fitted_: bool = False

    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        sample_weight: np.ndarray | None = None,
    ) -> "RandomForestBaseline":
        X_arr = np.asarray(X, dtype=np.float64)
        y_arr = np.asarray(y, dtype=np.float64)
        n_samples, n_features = X_arr.shape
        w_arr = (
            np.asarray(sample_weight, dtype=np.float64)
            if sample_weight is not None
            else np.ones(n_samples, dtype=np.float64)
        )

        # Precompute quantile split thresholds once across training features
        q_grid = np.linspace(0.0, 1.0, self.n_bins + 1)[1:-1]
        edges: list[np.ndarray] = []
        X_bin = np.empty((n_samples, n_features), dtype=np.int32)
        active_features: list[int] = []

        for j in range(n_features):
            col = X_arr[:, j]
            qs = np.unique(np.quantile(col, q_grid))
            edges.append(qs)
            X_bin[:, j] = np.searchsorted(qs, col, side="right")
            if len(qs) > 0:
                active_features.append(j)

        active_arr = np.array(active_features, dtype=np.int32)
        mtry = max(1, min(len(active_arr), int(np.ceil(n_features * self.max_features_ratio))))

        rng = np.random.default_rng(self.random_state)
        self.trees_ = []
        for _ in range(self.n_estimators):
            boot_idx = rng.integers(0, n_samples, size=n_samples)
            tree = self._build_single_tree(
                X_bin=X_bin,
                y=y_arr,
                w=w_arr,
                edges=edges,
                active_features=active_arr,
                mtry=mtry,
                boot_idx=boot_idx,
                rng=rng,
            )
            self.trees_.append(tree)

        self.is_fitted_ = True
        return self

    def _build_single_tree(
        self,
        *,
        X_bin: np.ndarray,
        y: np.ndarray,
        w: np.ndarray,
        edges: list[np.ndarray],
        active_features: np.ndarray,
        mtry: int,
        boot_idx: np.ndarray,
        rng: np.random.Generator,
    ) -> _FlatTree:
        nodes: list[tuple[int, float, int, int, float] | None] = []
        max_depth = self.max_depth
        min_leaf = self.min_samples_leaf

        def _build(node_idx: np.ndarray, depth: int) -> int:
            nid = len(nodes)
            nodes.append(None)

            wn = w[node_idx]
            yn = y[node_idx]
            w_sum = float(wn.sum())
            wy_n = wn * yn
            wy_sum = float(wy_n.sum())
            val = wy_sum / w_sum if w_sum > 0 else float(np.mean(yn))

            if (
                depth >= max_depth
                or len(node_idx) < 2 * min_leaf
                or len(active_features) == 0
                or np.all(yn == yn[0])
            ):
                nodes[nid] = (-1, 0.0, -1, -1, float(val))
                return nid

            feats = rng.choice(active_features, size=mtry, replace=False)
            best_gain = 0.0
            best_f = -1
            best_b = -1
            base_score = (wy_sum * wy_sum) / max(w_sum, 1e-12)
            n_node = len(node_idx)

            for f in feats:
                f_int = int(f)
                nb = len(edges[f_int]) + 1
                if nb <= 1:
                    continue
                bf = X_bin[node_idx, f_int]
                cnt = np.bincount(bf, minlength=nb)
                bw = np.bincount(bf, weights=wn, minlength=nb)
                bwy = np.bincount(bf, weights=wy_n, minlength=nb)

                lc = np.cumsum(cnt)[:-1]
                rc = n_node - lc
                lw = np.cumsum(bw)[:-1]
                rw = w_sum - lw
                lwy = np.cumsum(bwy)[:-1]
                rwy = wy_sum - lwy

                valid = (lc >= min_leaf) & (rc >= min_leaf) & (lw > 1e-12) & (rw > 1e-12)
                if not np.any(valid):
                    continue

                score = np.where(
                    valid,
                    (lwy * lwy) / np.maximum(lw, 1e-12)
                    + (rwy * rwy) / np.maximum(rw, 1e-12)
                    - base_score,
                    -1.0,
                )
                b_idx = int(np.argmax(score))
                if score[b_idx] > best_gain:
                    best_gain = float(score[b_idx])
                    best_f = f_int
                    best_b = b_idx

            if best_f < 0 or best_gain <= 1e-9:
                nodes[nid] = (-1, 0.0, -1, -1, float(val))
                return nid

            mask = X_bin[node_idx, best_f] <= best_b
            left_id = _build(node_idx[mask], depth + 1)
            right_id = _build(node_idx[~mask], depth + 1)
            nodes[nid] = (best_f, float(edges[best_f][best_b]), left_id, right_id, float(val))
            return nid

        _build(boot_idx, 0)
        return _FlatTree(
            features=np.array([n[0] for n in nodes], dtype=np.int32),
            thresholds=np.array([n[1] for n in nodes], dtype=np.float64),
            left_children=np.array([n[2] for n in nodes], dtype=np.int32),
            right_children=np.array([n[3] for n in nodes], dtype=np.int32),
            values=np.array([n[4] for n in nodes], dtype=np.float64),
        )

    def predict(self, X: np.ndarray) -> np.ndarray:
        if not self.is_fitted_:
            raise RuntimeError("RandomForestBaseline must be fitted before predict().")
        X_arr = np.asarray(X, dtype=np.float64)
        preds = np.zeros(len(X_arr), dtype=np.float64)
        for tree in self.trees_:
            preds += tree.predict(X_arr)
        return preds / float(len(self.trees_))


def build_baseline_models(random_state: int = 42) -> dict[str, Any]:
    """Instantiate the three conservative baseline regressors for Phase 3."""
    return {
        "dummy_mean": DummyRegressorBaseline(strategy="mean"),
        "ridge": RidgeRegressionBaseline(alpha=1.0),
        "random_forest": RandomForestBaseline(
            n_estimators=30,
            max_depth=10,
            min_samples_leaf=10,
            max_features_ratio=0.34,
            n_bins=64,
            random_state=random_state,
        ),
    }


def fit_and_predict_formulation(
    model: Any,
    fold_data: PreparedFoldData,
    formulation: TargetFormulation,
) -> tuple[np.ndarray, int]:
    """Fit ``model`` on ``fold_data`` under a target formulation and return USD predictions.

    Returns ``(y_pred_usd_clipped, raw_non_positive_count)``.
    """
    dist_tr = np.maximum(fold_data.distance_train, MIN_DISTANCE_MILES)
    dist_va = np.maximum(fold_data.distance_val, MIN_DISTANCE_MILES)
    y_tr = fold_data.y_train

    if formulation == "direct":
        model.fit(fold_data.X_train, y_tr)
        raw_pred = model.predict(fold_data.X_val)
    elif formulation == "rate_per_mile":
        y_rpm = y_tr / dist_tr
        model.fit(fold_data.X_train, y_rpm)
        rpm_pred = model.predict(fold_data.X_val)
        raw_pred = reconstruct_rate_from_rpm(rpm_pred, dist_va)
    elif formulation == "rate_per_mile_weighted":
        y_rpm = y_tr / dist_tr
        model.fit(fold_data.X_train, y_rpm, sample_weight=dist_tr)
        rpm_pred = model.predict(fold_data.X_val)
        raw_pred = reconstruct_rate_from_rpm(rpm_pred, dist_va)
    elif formulation == "log1p":
        y_log = np.log1p(np.maximum(y_tr, 0.0))
        model.fit(fold_data.X_train, y_log)
        log_pred = np.clip(model.predict(fold_data.X_val), a_min=-10.0, a_max=15.0)
        raw_pred = np.expm1(log_pred)
    else:
        raise ValueError(f"Unsupported target formulation: {formulation!r}")

    if not np.isfinite(raw_pred).all():
        raise ValueError(f"Non-finite reconstructed predictions under {formulation}.")

    raw_non_positive_count = int((raw_pred <= 0.0).sum())
    # Apply documented non-negativity constraint on reconstructed USD freight rates
    clipped_pred = np.maximum(raw_pred, 0.0)
    return clipped_pred, raw_non_positive_count


def run_phase3_experiments(
    data_dir: Path = DATA_DIR,
    outputs_dir: Path = OUTPUTS_DIR,
    charts_dir: Path | None = None,
) -> dict[str, Any]:
    """Run all Phase 3 validation benchmarks without hyperparameter optimization."""
    if charts_dir is None:
        charts_dir = REPORTS_DIR / "phase3"

    raw_train_test = load_raw_dataset("train_test", data_dir=data_dir)

    # 1. Primary Chronological Holdout (Jan-Aug train -> Sep-Oct holdout)
    primary_fold = create_chronological_holdout(raw_train_test)
    prep_univ = prepare_fold_data(primary_fold, feature_set="universal")
    prep_full = prepare_fold_data(primary_fold, feature_set="full")

    holdout_rows: list[dict[str, Any]] = []
    holdout_preds: dict[tuple[str, str, str], np.ndarray] = {}

    for feature_set, prep in [("universal", prep_univ), ("full", prep_full)]:
        for formulation in TARGET_FORMULATIONS:
            models = build_baseline_models(random_state=42)
            for model_name, model in models.items():
                y_pred, raw_non_pos = fit_and_predict_formulation(model, prep, formulation)
                metrics = compute_regression_metrics(
                    prep.y_val,
                    y_pred,
                    huber_delta=HUBER_DELTA_USD,
                    raw_non_positive_count=raw_non_pos,
                )
                row = {
                    "model": model_name,
                    "feature_set": feature_set,
                    "n_features": len(prep.feature_names),
                    "target_formulation": formulation,
                    **metrics,
                }
                holdout_rows.append(row)
                holdout_preds[(feature_set, formulation, model_name)] = y_pred

    holdout_df = pd.DataFrame(holdout_rows)

    # Identify best universal (52-feature) baseline by RMSE on primary chronological holdout
    univ_only = holdout_df[holdout_df["feature_set"] == "universal"].sort_values("rmse")
    best_row = univ_only.iloc[0]
    best_model_name = str(best_row["model"])
    best_formulation = str(best_row["target_formulation"])
    best_pred = holdout_preds[("universal", best_formulation, best_model_name)]
    best_label = f"{best_model_name} ({best_formulation}, 52 features)"

    # Segmented diagnostics on primary holdout (best model + comparison baselines)
    decile_comparison = {
        f"ridge ({best_formulation})": compute_distance_decile_metrics(
            prep_univ.y_val,
            holdout_preds[("universal", best_formulation, "ridge")],
            prep_univ.distance_val,
        ),
        "random_forest (direct)": compute_distance_decile_metrics(
            prep_univ.y_val,
            holdout_preds[("universal", "direct", "random_forest")],
            prep_univ.distance_val,
        ),
        "random_forest (rate_per_mile)": compute_distance_decile_metrics(
            prep_univ.y_val,
            holdout_preds[("universal", "rate_per_mile", "random_forest")],
            prep_univ.distance_val,
        ),
        "random_forest (rpm_weighted)": compute_distance_decile_metrics(
            prep_univ.y_val,
            holdout_preds[("universal", "rate_per_mile_weighted", "random_forest")],
            prep_univ.distance_val,
        ),
    }
    best_equipment_metrics = compute_equipment_metrics(
        prep_univ.y_val, best_pred, prep_univ.val_equipment
    )

    # 2. Controlled Feature-Set Comparison & Ablation (52 vs +market_index vs +quote_signal vs 57)
    paired_deltas: list[dict[str, Any]] = []
    by_key = {
        (r["model"], r["target_formulation"], r["feature_set"]): r
        for r in holdout_rows
    }
    for model_name in ("ridge", "random_forest"):
        for formulation in TARGET_FORMULATIONS:
            u = by_key[(model_name, formulation, "universal")]
            f57 = by_key[(model_name, formulation, "full")]
            paired_deltas.append(
                {
                    "model": model_name,
                    "target_formulation": formulation,
                    "universal_rmse": u["rmse"],
                    "full_rmse": f57["rmse"],
                    "delta_rmse": f57["rmse"] - u["rmse"],
                    "universal_mae": u["mae"],
                    "full_mae": f57["mae"],
                    "delta_mae": f57["mae"] - u["mae"],
                    "universal_huber_loss": u["huber_loss"],
                    "full_huber_loss": f57["huber_loss"],
                    "delta_huber_loss": f57["huber_loss"] - u["huber_loss"],
                    "universal_median_ae": u["median_ae"],
                    "full_median_ae": f57["median_ae"],
                    "delta_median_ae": f57["median_ae"] - u["median_ae"],
                    "universal_r2": u["r2"],
                    "full_r2": f57["r2"],
                    "delta_r2": f57["r2"] - u["r2"],
                }
            )

    full_idx_map = {col: idx for idx, col in enumerate(prep_full.feature_names)}
    univ_cols = list(prep_univ.feature_names)
    mkt_only_cols = univ_cols + ["market_index_clean", "market_index_missing", "distance_x_market_index"]
    qs_only_cols = univ_cols + ["quote_signal_clean", "quote_signal_missing"]

    ablation_specs = [
        ("universal_52", univ_cols),
        ("plus_market_index_55", mkt_only_cols),
        ("plus_quote_signal_54", qs_only_cols),
        ("full_57", list(prep_full.feature_names)),
    ]
    ablation_rows: list[dict[str, Any]] = []
    for variant_name, col_list in ablation_specs:
        col_indices = [full_idx_map[c] for c in col_list]
        prep_sub = PreparedFoldData(
            fold=prep_full.fold,
            feature_set=prep_full.feature_set,
            feature_names=tuple(col_list),
            X_train=prep_full.X_train[:, col_indices],
            y_train=prep_full.y_train,
            distance_train=prep_full.distance_train,
            X_val=prep_full.X_val[:, col_indices],
            y_val=prep_full.y_val,
            distance_val=prep_full.distance_val,
            val_load_ids=prep_full.val_load_ids,
            val_equipment=prep_full.val_equipment,
            val_pickup_is_known=prep_full.val_pickup_is_known,
            val_delivery_is_known=prep_full.val_delivery_is_known,
            val_lane_is_known=prep_full.val_lane_is_known,
            pipeline=prep_full.pipeline,
        )
        for formulation in ("log1p", "rate_per_mile"):
            models = build_baseline_models(random_state=42)
            for model_name in ("ridge", "random_forest"):
                y_pred, raw_non_pos = fit_and_predict_formulation(
                    models[model_name], prep_sub, formulation
                )
                m = compute_regression_metrics(
                    prep_sub.y_val,
                    y_pred,
                    huber_delta=HUBER_DELTA_USD,
                    raw_non_positive_count=raw_non_pos,
                )
                ablation_rows.append(
                    {
                        "variant": variant_name,
                        "n_features": len(col_list),
                        "model": model_name,
                        "target_formulation": formulation,
                        **m,
                    }
                )

    # 3. Expanding-Window Chronological CV (4 folds, primary universal 52-feature set)
    expanding_folds = create_expanding_window_folds(raw_train_test)
    expanding_rows: list[dict[str, Any]] = []
    expanding_fold_summaries: list[dict[str, Any]] = []

    for fold in expanding_folds:
        expanding_fold_summaries.append(fold.summary)
        prep_f = prepare_fold_data(fold, feature_set="universal")
        models = build_baseline_models(random_state=42)
        for model_name, model in models.items():
            # Evaluate each baseline under the winning formulation (plus direct for RF/Ridge)
            y_pred, raw_non_pos = fit_and_predict_formulation(model, prep_f, best_formulation)
            m = compute_regression_metrics(
                prep_f.y_val,
                y_pred,
                huber_delta=HUBER_DELTA_USD,
                raw_non_positive_count=raw_non_pos,
            )
            expanding_rows.append(
                {
                    "fold": fold.name,
                    "train_rows": int(len(fold.train_df)),
                    "val_rows": int(len(fold.val_df)),
                    "model": model_name,
                    "target_formulation": best_formulation,
                    **m,
                }
            )
    expanding_df = pd.DataFrame(expanding_rows)

    # 4. Chronological Unseen-City Geographic Holdout (Jan-Aug 56 cities -> Sep-Oct 8 unseen cities)
    unseen_fold = create_unseen_city_split(raw_train_test, n_holdout_cities=8, seed=42)
    prep_unseen = prepare_fold_data(unseen_fold, feature_set="universal")

    # Same-period (Sep-Oct) seen-city rows transformed by the same 56-city fitted pipeline
    seen_sep_oct_df = primary_fold.val_df[
        ~(
            primary_fold.val_df["pickup"].astype(str).str.strip().isin(set(unseen_fold.holdout_cities))
            | primary_fold.val_df["delivery"].astype(str).str.strip().isin(set(unseen_fold.holdout_cities))
        )
    ].reset_index(drop=True)
    seen_sep_oct_feat = prep_unseen.pipeline.transform(seen_sep_oct_df)
    X_seen_sep_oct = prep_unseen.pipeline.select_feature_matrix(
        seen_sep_oct_feat, feature_set="universal"
    ).to_numpy(dtype=np.float64)
    y_seen_sep_oct = seen_sep_oct_df["posted_rate"].to_numpy(dtype=np.float64)
    dist_seen_sep_oct = seen_sep_oct_feat["distance_clean"].to_numpy(dtype=np.float64)

    unseen_rows: list[dict[str, Any]] = []
    for model_name, model in build_baseline_models(random_state=42).items():
        y_pred, raw_non_pos = fit_and_predict_formulation(model, prep_unseen, best_formulation)
        m = compute_regression_metrics(
            prep_unseen.y_val,
            y_pred,
            huber_delta=HUBER_DELTA_USD,
            raw_non_positive_count=raw_non_pos,
        )
        loc_seg = compute_unseen_location_metrics(
            prep_unseen.y_val,
            y_pred,
            prep_unseen.val_pickup_is_known,
            prep_unseen.val_delivery_is_known,
            prep_unseen.val_lane_is_known,
        )

        # Evaluate the already-fitted model on Sep-Oct seen-city rows (exact geographic comparison)
        raw_seen_pred = model.predict(X_seen_sep_oct)
        if best_formulation in ("rate_per_mile", "rate_per_mile_weighted"):
            seen_pred = np.maximum(reconstruct_rate_from_rpm(raw_seen_pred, dist_seen_sep_oct), 0.0)
        elif best_formulation == "log1p":
            seen_pred = np.maximum(np.expm1(np.clip(raw_seen_pred, -10.0, 15.0)), 0.0)
        else:
            seen_pred = np.maximum(raw_seen_pred, 0.0)
        seen_metrics = compute_regression_metrics(
            y_seen_sep_oct, seen_pred, huber_delta=HUBER_DELTA_USD
        )

        unseen_rows.append(
            {
                "model": model_name,
                "target_formulation": best_formulation,
                **m,
                "location_segments": loc_seg,
                "same_period_seen_cities_metrics": seen_metrics,
            }
        )

    unseen_summary = {
        "fold_info": unseen_fold.summary,
        "results": unseen_rows,
    }

    # 5. Generate all 6 Phase 3 visualizations
    chart_paths = generate_phase3_charts(
        best_label=best_label,
        y_true=prep_univ.y_val,
        y_pred=best_pred,
        distance=prep_univ.distance_val,
        holdout_comparison_df=holdout_df,
        decile_comparison_map=decile_comparison,
        expanding_fold_df=expanding_df,
        unseen_city_summary=unseen_summary,
        charts_dir=charts_dir,
    )

    summary: dict[str, Any] = {
        "huber_delta_usd": HUBER_DELTA_USD,
        "primary_holdout_split": primary_fold.summary,
        "expanding_window_folds": expanding_fold_summaries,
        "primary_holdout_results": holdout_rows,
        "feature_set_comparison": {
            "paired_universal_vs_full_deltas": paired_deltas,
            "individual_market_signal_ablation": ablation_rows,
        },
        "best_universal_baseline": {
            "model": best_model_name,
            "target_formulation": best_formulation,
            "feature_set": "universal",
            "n_features": len(prep_univ.feature_names),
            "metrics": {k: best_row[k] for k in ("rmse", "mae", "huber_loss", "median_ae", "r2", "bias", "raw_non_positive_count")},
            "equipment_metrics": best_equipment_metrics,
            "distance_decile_metrics": decile_comparison.get(
                f"random_forest ({best_formulation})",
                compute_distance_decile_metrics(prep_univ.y_val, best_pred, prep_univ.distance_val),
            ),
        },
        "distance_decile_comparisons": decile_comparison,
        "expanding_window_results": expanding_rows,
        "unseen_city_evaluation": unseen_summary,
        "charts": chart_paths,
    }

    outputs_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = outputs_dir / "phase3_metrics.json"
    metrics_path.write_text(json.dumps(summary, indent=2, default=_json_default), encoding="utf-8")
    summary["metrics_path"] = str(metrics_path)
    return summary


def _json_default(obj: Any) -> Any:
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    raise TypeError(f"Object of type {type(obj)} is not JSON serializable")


def main() -> None:
    summary = run_phase3_experiments()
    print(f"Saved metrics to: {summary['metrics_path']}")
    print(
        "Best universal baseline:",
        json.dumps(summary["best_universal_baseline"]["metrics"], indent=2, default=_json_default),
    )


if __name__ == "__main__":
    main()
