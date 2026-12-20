"""Advanced pure-NumPy regression models and artifact persistence for Phase 4.

Models implemented using strictly the existing NumPy/Pandas stack (no blocked
compiled extensions):
- ``GradientBoostedTreesRegressor``: Histogram-binned stochastic GBDT supporting
  ``squared_error`` and ``huber`` objectives with L2 leaf regularization.
- ``TunedRandomForestRegressor``: Configurable high-resolution Random Forest
  built on ``RandomForestBaseline`` (up to 128 quantile bins).
- ``RidgePlusGBDTRegressor``: Regularized linear Ridge backbone combined with
  a GBDT residual corrector.
- ``ModelBundle`` + ``save_model_bundle`` / ``load_model_bundle`` for
  reproducible model serialization under ``models/`` with explicit feature schema
  and target formulation metadata.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
import json
from pathlib import Path
import pickle
from typing import Any, Literal

import numpy as np

from src.baseline_models import (
    RandomForestBaseline,
    RidgeRegressionBaseline,
    TargetFormulation,
)
from src.config import MIN_DISTANCE_MILES
from src.feature_engineering import FreightFeaturePipeline, reconstruct_rate_from_rpm


@dataclass
class _BoostedTree:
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
class GradientBoostedTreesRegressor:
    """Pure-NumPy histogram-binned Gradient Boosted Regression Trees.

    Algorithm:
    - Pre-bins continuous features into ``n_bins`` quantile bins once on train.
    - Initializes predictions to the weighted mean (``squared_error``) or
      weighted median (``huber``).
    - Iteratively fits shallow CART trees to negative gradients using exact
      L2-regularized gain ``0.5 * (G_L^2/(H_L+lambda) + G_R^2/(H_R+lambda) - G^2/(H+lambda))``
      and scales leaf updates by ``learning_rate``.

    Disclosed limitations:
    - Uses fixed quantile bin edges computed once at fit time rather than exact
      per-node sorting.
    - Huber boosting uses gradient clipping with unit hessian weight ``w`` rather
      than exact per-leaf median refinement, trading slight convergence speed
      for deterministic O(n_bins) node computation in pure NumPy.
    """

    n_estimators: int = 120
    learning_rate: float = 0.08
    max_depth: int = 5
    min_samples_leaf: int = 15
    reg_lambda: float = 5.0
    subsample: float = 0.85
    colsample_bytree: float = 0.80
    n_bins: int = 128
    loss: Literal["squared_error", "huber"] = "squared_error"
    huber_delta: float | None = None
    random_state: int = 42

    init_value_: float = 0.0
    effective_delta_: float = 1.0
    trees_: list[_BoostedTree] = field(default_factory=list)
    is_fitted_: bool = False

    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        sample_weight: np.ndarray | None = None,
    ) -> "GradientBoostedTreesRegressor":
        X_arr = np.asarray(X, dtype=np.float64)
        y_arr = np.asarray(y, dtype=np.float64)
        n_samples, n_features = X_arr.shape
        w_arr = (
            np.asarray(sample_weight, dtype=np.float64)
            if sample_weight is not None
            else np.ones(n_samples, dtype=np.float64)
        )

        # Normalize weights to mean 1.0 so reg_lambda behaves consistently
        w_mean = float(np.mean(w_arr))
        w_norm = w_arr / max(w_mean, 1e-12)

        q_grid = np.linspace(0.0, 1.0, self.n_bins + 1)[1:-1]
        edges: list[np.ndarray] = []
        X_bin = np.empty((n_samples, n_features), dtype=np.int32)
        active_features: list[int] = []
        for j in range(n_features):
            qs = np.unique(np.quantile(X_arr[:, j], q_grid))
            edges.append(qs)
            X_bin[:, j] = np.searchsorted(qs, X_arr[:, j], side="right")
            if len(qs) > 0:
                active_features.append(j)
        active_arr = np.array(active_features, dtype=np.int32)

        if self.loss == "huber":
            self.init_value_ = float(np.median(y_arr))
            if self.huber_delta is not None:
                self.effective_delta_ = float(self.huber_delta)
            else:
                # Robust scale estimate (~IQR/2) in current target space
                q75, q25 = np.quantile(y_arr, [0.75, 0.25])
                self.effective_delta_ = float(max((q75 - q25) * 0.5, 1e-3))
        else:
            self.init_value_ = float(np.average(y_arr, weights=w_norm))
            self.effective_delta_ = 0.0

        pred = np.full(n_samples, self.init_value_, dtype=np.float64)
        rng = np.random.default_rng(self.random_state)
        self.trees_ = []

        m_sub = max(1, min(n_samples, int(round(n_samples * self.subsample))))
        m_col = max(1, min(len(active_arr), int(np.ceil(len(active_arr) * self.colsample_bytree))))

        for _ in range(self.n_estimators):
            err = pred - y_arr
            if self.loss == "huber":
                g = w_norm * np.clip(err, -self.effective_delta_, self.effective_delta_)
            else:
                g = w_norm * err
            h = w_norm

            row_idx = (
                rng.choice(n_samples, size=m_sub, replace=False)
                if m_sub < n_samples
                else np.arange(n_samples, dtype=np.int32)
            )
            col_sub = (
                rng.choice(active_arr, size=m_col, replace=False)
                if m_col < len(active_arr)
                else active_arr
            )

            tree = self._build_tree(
                X_bin=X_bin,
                g=g,
                h=h,
                edges=edges,
                row_idx=row_idx,
                col_sub=col_sub,
            )
            self.trees_.append(tree)
            pred += tree.predict(X_arr)

        self.is_fitted_ = True
        return self

    def _build_tree(
        self,
        *,
        X_bin: np.ndarray,
        g: np.ndarray,
        h: np.ndarray,
        edges: list[np.ndarray],
        row_idx: np.ndarray,
        col_sub: np.ndarray,
    ) -> _BoostedTree:
        nodes: list[tuple[int, float, int, int, float] | None] = []
        max_depth = self.max_depth
        min_leaf = self.min_samples_leaf
        reg_lambda = self.reg_lambda
        lr = self.learning_rate

        def _build(idx: np.ndarray, depth: int) -> int:
            nid = len(nodes)
            nodes.append(None)

            G = float(g[idx].sum())
            H = float(h[idx].sum())
            leaf_val = (-G / (H + reg_lambda)) * lr

            if depth >= max_depth or len(idx) < 2 * min_leaf or len(col_sub) == 0:
                nodes[nid] = (-1, 0.0, -1, -1, float(leaf_val))
                return nid

            best_gain = 0.0
            best_f = -1
            best_b = -1
            base_score = (G * G) / (H + reg_lambda)
            gn = g[idx]
            hn = h[idx]
            n_node = len(idx)

            for f in col_sub:
                fi = int(f)
                nb = len(edges[fi]) + 1
                if nb <= 1:
                    continue
                bf = X_bin[idx, fi]
                cnt = np.bincount(bf, minlength=nb)
                bg = np.bincount(bf, weights=gn, minlength=nb)
                bh = np.bincount(bf, weights=hn, minlength=nb)

                lc = np.cumsum(cnt)[:-1]
                rc = n_node - lc
                GL = np.cumsum(bg)[:-1]
                GR = G - GL
                HL = np.cumsum(bh)[:-1]
                HR = H - HL

                valid = (lc >= min_leaf) & (rc >= min_leaf) & (HL > 1e-12) & (HR > 1e-12)
                if not np.any(valid):
                    continue

                gain = np.where(
                    valid,
                    (GL * GL) / (HL + reg_lambda)
                    + (GR * GR) / (HR + reg_lambda)
                    - base_score,
                    -1.0,
                )
                bi = int(np.argmax(gain))
                if gain[bi] > best_gain:
                    best_gain = float(gain[bi])
                    best_f = fi
                    best_b = bi

            if best_f < 0 or best_gain <= 1e-9:
                nodes[nid] = (-1, 0.0, -1, -1, float(leaf_val))
                return nid

            mask = X_bin[idx, best_f] <= best_b
            left_id = _build(idx[mask], depth + 1)
            right_id = _build(idx[~mask], depth + 1)
            nodes[nid] = (best_f, float(edges[best_f][best_b]), left_id, right_id, float(leaf_val))
            return nid

        _build(row_idx, 0)
        return _BoostedTree(
            features=np.array([n[0] for n in nodes], dtype=np.int32),
            thresholds=np.array([n[1] for n in nodes], dtype=np.float64),
            left_children=np.array([n[2] for n in nodes], dtype=np.int32),
            right_children=np.array([n[3] for n in nodes], dtype=np.int32),
            values=np.array([n[4] for n in nodes], dtype=np.float64),
        )

    def predict(self, X: np.ndarray) -> np.ndarray:
        if not self.is_fitted_:
            raise RuntimeError("GradientBoostedTreesRegressor must be fitted before predict().")
        X_arr = np.asarray(X, dtype=np.float64)
        out = np.full(len(X_arr), self.init_value_, dtype=np.float64)
        for tree in self.trees_:
            out += tree.predict(X_arr)
        return out


@dataclass
class RidgePlusGBDTRegressor:
    """Two-stage hybrid: regularized Ridge linear backbone + GBDT residual learner."""

    ridge_alpha: float = 100.0
    n_estimators: int = 120
    learning_rate: float = 0.08
    max_depth: int = 4
    min_samples_leaf: int = 20
    reg_lambda: float = 10.0
    subsample: float = 0.85
    colsample_bytree: float = 0.80
    n_bins: int = 128
    loss: Literal["squared_error", "huber"] = "huber"
    huber_delta: float | None = None
    random_state: int = 42

    ridge_: RidgeRegressionBaseline | None = None
    gbdt_: GradientBoostedTreesRegressor | None = None
    is_fitted_: bool = False

    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        sample_weight: np.ndarray | None = None,
    ) -> "RidgePlusGBDTRegressor":
        X_arr = np.asarray(X, dtype=np.float64)
        y_arr = np.asarray(y, dtype=np.float64)

        self.ridge_ = RidgeRegressionBaseline(alpha=self.ridge_alpha).fit(
            X_arr, y_arr, sample_weight=sample_weight
        )
        residuals = y_arr - self.ridge_.predict(X_arr)

        self.gbdt_ = GradientBoostedTreesRegressor(
            n_estimators=self.n_estimators,
            learning_rate=self.learning_rate,
            max_depth=self.max_depth,
            min_samples_leaf=self.min_samples_leaf,
            reg_lambda=self.reg_lambda,
            subsample=self.subsample,
            colsample_bytree=self.colsample_bytree,
            n_bins=self.n_bins,
            loss=self.loss,
            huber_delta=self.huber_delta,
            random_state=self.random_state,
        ).fit(X_arr, residuals, sample_weight=sample_weight)

        self.is_fitted_ = True
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        if not self.is_fitted_ or self.ridge_ is None or self.gbdt_ is None:
            raise RuntimeError("RidgePlusGBDTRegressor must be fitted before predict().")
        X_arr = np.asarray(X, dtype=np.float64)
        return self.ridge_.predict(X_arr) + self.gbdt_.predict(X_arr)


def reconstruct_usd_predictions(
    raw_target_pred: np.ndarray,
    distance: np.ndarray,
    formulation: TargetFormulation,
) -> tuple[np.ndarray, int]:
    """Invert target transform into non-negative USD freight rates."""
    if formulation == "direct":
        raw_usd = np.asarray(raw_target_pred, dtype=np.float64)
    elif formulation in ("rate_per_mile", "rate_per_mile_weighted"):
        dist_safe = np.maximum(np.asarray(distance, dtype=np.float64), MIN_DISTANCE_MILES)
        raw_usd = reconstruct_rate_from_rpm(raw_target_pred, dist_safe)
    elif formulation == "log1p":
        clipped_log = np.clip(np.asarray(raw_target_pred, dtype=np.float64), a_min=-10.0, a_max=15.0)
        raw_usd = np.expm1(clipped_log)
    else:
        raise ValueError(f"Unsupported target formulation: {formulation!r}")

    if not np.isfinite(raw_usd).all():
        raise ValueError(f"Non-finite reconstructed predictions under {formulation!r}.")

    raw_non_positive_count = int((raw_usd <= 0.0).sum())
    return np.maximum(raw_usd, 0.0), raw_non_positive_count


@dataclass
class WeightedUSDEnsemble:
    """Convex combination of fitted component models on the USD prediction scale.

    Each component carries its own fitted estimator, target formulation, and
    aligned feature-set specification (must match the bundle's feature set).
    """

    components: list[tuple[str, Any, TargetFormulation, float]]
    is_fitted_: bool = True

    def predict_usd(self, X: np.ndarray, distance: np.ndarray) -> tuple[np.ndarray, int]:
        total = np.zeros(len(X), dtype=np.float64)
        total_non_pos = 0
        for _name, estimator, formulation, weight in self.components:
            if weight <= 0.0:
                continue
            raw_t = estimator.predict(X)
            usd_pred, non_pos = reconstruct_usd_predictions(raw_t, distance, formulation)
            total += weight * usd_pred
            total_non_pos += non_pos
        return np.maximum(total, 0.0), total_non_pos


@dataclass
class ModelBundle:
    """Self-contained model + fitted preprocessing pipeline + metadata for inference."""

    model_name: str
    feature_set: Literal["universal", "full"]
    feature_names: tuple[str, ...]
    target_formulation: TargetFormulation | Literal["ensemble_usd"]
    model_config: dict[str, Any]
    pipeline: FreightFeaturePipeline
    estimator: Any
    cv_summary: dict[str, Any] = field(default_factory=dict)
    holdout_metrics: dict[str, Any] = field(default_factory=dict)

    def predict_dataframe(self, raw_df: Any) -> np.ndarray:
        """Transform raw input DataFrame with fitted pipeline and predict USD rates."""
        feat_df = self.pipeline.transform(raw_df)
        X = self.pipeline.select_feature_matrix(
            feat_df, feature_set=self.feature_set
        ).to_numpy(dtype=np.float64)
        dist = feat_df["distance_clean"].to_numpy(dtype=np.float64)

        if isinstance(self.estimator, WeightedUSDEnsemble):
            usd_pred, _ = self.estimator.predict_usd(X, dist)
            return usd_pred

        if self.target_formulation == "ensemble_usd":
            raise TypeError("Expected WeightedUSDEnsemble for target_formulation='ensemble_usd'.")

        raw_t = self.estimator.predict(X)
        usd_pred, _ = reconstruct_usd_predictions(raw_t, dist, self.target_formulation)
        return usd_pred


def save_model_bundle(
    bundle: ModelBundle,
    output_dir: Path,
    filename_stem: str,
    extra_metadata: dict[str, Any] | None = None,
) -> tuple[Path, Path]:
    """Persist pickled ``ModelBundle`` and companion human-readable JSON metadata."""
    output_dir.mkdir(parents=True, exist_ok=True)
    pkl_path = output_dir / f"{filename_stem}.pkl"
    meta_path = output_dir / f"{filename_stem}.meta.json"

    with open(pkl_path, "wb") as f:
        pickle.dump(bundle, f, protocol=pickle.HIGHEST_PROTOCOL)

    metadata: dict[str, Any] = {
        "model_name": bundle.model_name,
        "feature_set": bundle.feature_set,
        "n_features": len(bundle.feature_names),
        "feature_names": list(bundle.feature_names),
        "target_formulation": bundle.target_formulation,
        "model_config": bundle.model_config,
        "cv_summary": bundle.cv_summary,
        "holdout_metrics": bundle.holdout_metrics,
        "saved_at_utc": datetime.now(timezone.utc).isoformat(),
        "artifact_path": str(pkl_path),
    }
    if extra_metadata:
        metadata.update(extra_metadata)
    meta_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return pkl_path, meta_path


def load_model_bundle(pkl_path: Path) -> ModelBundle:
    """Load a persisted ``ModelBundle``."""
    with open(pkl_path, "rb") as f:
        bundle = pickle.load(f)
    if not isinstance(bundle, ModelBundle):
        raise TypeError(f"Expected ModelBundle in {pkl_path}, got {type(bundle)}")
    return bundle


def instantiate_candidate(family: str, params: dict[str, Any]) -> Any:
    """Factory creating a fresh unfitted estimator from family name and config dict."""
    if family == "ridge":
        return RidgeRegressionBaseline(**params)
    if family == "random_forest":
        return RandomForestBaseline(**params)
    if family == "gbdt":
        return GradientBoostedTreesRegressor(**params)
    if family == "ridge_plus_gbdt":
        return RidgePlusGBDTRegressor(**params)
    raise ValueError(f"Unknown model family: {family!r}")
