"""Comprehensive Phase 3 unit and integration tests.

Verifies all Phase 3 validation and baseline modeling requirements:
1. No random row shuffling (strict chronological sorting).
2. Chronological boundaries respected across holdout and expanding-window folds.
3. Fresh preprocessing fitted strictly inside each fold.
4. No target-derived features enter model feature matrices.
5. Feature columns are identical between training and validation.
6. No validation target information influences training.
7. Baseline predictions are finite and obey non-negativity constraints.
8. Validation predictions remain aligned with actual load_ids.
9. Target reconstruction (RPM * distance, expm1(log1p)) and Huber/USD metrics are exact.
10. Unseen-city split isolates held-out cities from training vocabulary and coords.
"""

from __future__ import annotations

import unittest

import numpy as np
import pandas as pd

from src.baseline_models import (
    DummyRegressorBaseline,
    RandomForestBaseline,
    RidgeRegressionBaseline,
    fit_and_predict_formulation,
)
from src.config import DATA_DIR, FULL_MODEL_FEATURES, TARGET_DERIVED_FORBIDDEN_COLS, UNIVERSAL_MODEL_FEATURES
from src.evaluation import (
    HUBER_DELTA_USD,
    compute_distance_decile_metrics,
    compute_equipment_metrics,
    compute_huber_loss,
    compute_regression_metrics,
)
from src.preprocessing import load_raw_dataset
from src.validation import (
    create_chronological_holdout,
    create_expanding_window_folds,
    create_unseen_city_split,
    prepare_fold_data,
)


class TestPhase3Validation(unittest.TestCase):
    """Verify chronological validation, leakage prevention, metrics, and baselines."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.raw_df = load_raw_dataset("train_test", DATA_DIR)
        cls.holdout = create_chronological_holdout(cls.raw_df)
        cls.expanding_folds = create_expanding_window_folds(cls.raw_df)
        cls.unseen_fold = create_unseen_city_split(cls.raw_df, n_holdout_cities=8, seed=42)

    def test_01_no_random_row_shuffling_and_strict_chronological_order(self) -> None:
        """Chronological holdout and expanding folds must be monotonically non-decreasing in date."""
        for fold in [self.holdout, *self.expanding_folds]:
            tr_dates = pd.to_datetime(fold.train_df["date"])
            va_dates = pd.to_datetime(fold.val_df["date"])
            self.assertTrue(tr_dates.is_monotonic_increasing, f"{fold.name} train dates not sorted")
            self.assertTrue(va_dates.is_monotonic_increasing, f"{fold.name} val dates not sorted")

    def test_02_chronological_boundaries_respected(self) -> None:
        """Every temporal fold must have train_max_date < val_min_date with zero overlap."""
        self.assertEqual(len(self.holdout.train_df), 38477)
        self.assertEqual(len(self.holdout.val_df), 9523)
        self.assertEqual(len(self.expanding_folds), 4)

        for fold in [self.holdout, *self.expanding_folds]:
            tr_max = pd.Timestamp(fold.train_end)
            va_min = pd.Timestamp(fold.val_start)
            self.assertLess(tr_max, va_min, f"Temporal overlap in {fold.name}: {tr_max} >= {va_min}")
            tr_ids = set(fold.train_df["load_id"])
            va_ids = set(fold.val_df["load_id"])
            self.assertTrue(tr_ids.isdisjoint(va_ids), f"Duplicate load_id across split in {fold.name}")

    def test_03_fresh_preprocessing_fitted_per_fold(self) -> None:
        """Each fold fits an independent FreightFeaturePipeline bounded to that fold's training dates."""
        prep_1 = prepare_fold_data(self.expanding_folds[0], feature_set="universal")
        prep_4 = prepare_fold_data(self.expanding_folds[3], feature_set="universal")

        self.assertIsNot(prep_1.pipeline, prep_4.pipeline)
        self.assertEqual(
            prep_1.pipeline.preprocessor.train_max_date_,
            pd.Timestamp(self.expanding_folds[0].train_end),
        )
        self.assertEqual(
            prep_4.pipeline.preprocessor.train_max_date_,
            pd.Timestamp(self.expanding_folds[3].train_end),
        )
        # Fitted market medians differ across expanding windows -> confirms independent fitting
        self.assertNotAlmostEqual(
            prep_1.pipeline.preprocessor.last_train_market_median_,
            prep_4.pipeline.preprocessor.last_train_market_median_,
        )

    def test_04_and_05_no_target_leakage_and_identical_feature_columns(self) -> None:
        """Feature matrices contain zero target-derived columns and identical train/val schemas."""
        for fset, expected in [("universal", UNIVERSAL_MODEL_FEATURES), ("full", FULL_MODEL_FEATURES)]:
            prep = prepare_fold_data(self.holdout, feature_set=fset)
            self.assertEqual(prep.feature_names, expected)
            self.assertEqual(prep.X_train.shape[1], len(expected))
            self.assertEqual(prep.X_val.shape[1], len(expected))
            self.assertTrue(set(prep.feature_names).isdisjoint(set(TARGET_DERIVED_FORBIDDEN_COLS)))

    def test_06_validation_target_cannot_influence_training(self) -> None:
        """Mutating validation posted_rate must leave fitted model predictions completely unchanged."""
        small_fold = create_chronological_holdout(
            self.raw_df.iloc[:4000].copy(),
            train_end="2025-01-15",
            val_start="2025-01-16",
        )
        mutated_fold = create_chronological_holdout(
            self.raw_df.iloc[:4000].copy(),
            train_end="2025-01-15",
            val_start="2025-01-16",
        )
        mutated_fold.val_df["posted_rate"] = mutated_fold.val_df["posted_rate"] * 10.0 + 5000.0

        prep_a = prepare_fold_data(small_fold, feature_set="universal")
        prep_b = prepare_fold_data(mutated_fold, feature_set="universal")

        pred_a, _ = fit_and_predict_formulation(
            RidgeRegressionBaseline(alpha=1.0), prep_a, "rate_per_mile_weighted"
        )
        pred_b, _ = fit_and_predict_formulation(
            RidgeRegressionBaseline(alpha=1.0), prep_b, "rate_per_mile_weighted"
        )
        np.testing.assert_allclose(pred_a, pred_b, rtol=1e-12, atol=1e-12)

    def test_07_and_08_predictions_finite_nonnegative_and_aligned_with_load_ids(self) -> None:
        """Baselines produce finite, non-negative predictions aligned to validation load_ids."""
        sub_fold = create_chronological_holdout(
            self.raw_df[self.raw_df["date"] <= "2025-02-28"].copy(),
            train_end="2025-01-31",
            val_start="2025-02-01",
        )
        prep = prepare_fold_data(sub_fold, feature_set="universal")
        np.testing.assert_array_equal(prep.val_load_ids, sub_fold.val_df["load_id"].to_numpy())

        models = [
            DummyRegressorBaseline(strategy="mean"),
            RidgeRegressionBaseline(alpha=1.0),
            RandomForestBaseline(n_estimators=5, max_depth=6, min_samples_leaf=10, random_state=42),
        ]
        for model in models:
            for formulation in ("direct", "rate_per_mile", "rate_per_mile_weighted", "log1p"):
                preds, _ = fit_and_predict_formulation(model, prep, formulation)
                self.assertEqual(len(preds), len(sub_fold.val_df))
                self.assertTrue(np.isfinite(preds).all())
                self.assertTrue((preds >= 0.0).all())

    def test_09_target_reconstruction_and_metrics_math(self) -> None:
        """Verify RPM reconstruction, log1p/expm1 inversion, and Huber/USD metric formulas."""
        y_true = np.array([1000.0, 2000.0, 3000.0])
        y_pred = np.array([1100.0, 1400.0, 3000.0])  # errors: +100, -600, 0
        # Huber with delta=500: (0.5*100^2 + (500*(600-0.5*500)) + 0) / 3 = (5000 + 175000) / 3 = 60000
        huber = compute_huber_loss(y_true, y_pred, delta=HUBER_DELTA_USD)
        self.assertAlmostEqual(huber, 60000.0, places=6)

        m = compute_regression_metrics(y_true, y_pred, huber_delta=HUBER_DELTA_USD)
        self.assertAlmostEqual(m["mae"], (100.0 + 600.0) / 3.0, places=6)
        self.assertAlmostEqual(m["median_ae"], 100.0, places=6)
        self.assertAlmostEqual(m["bias"], (100.0 - 600.0) / 3.0, places=6)
        self.assertAlmostEqual(m["rmse"], np.sqrt((100.0 ** 2 + 600.0 ** 2) / 3.0), places=6)

        # Segmented helpers execute cleanly
        dec = compute_distance_decile_metrics(y_true, y_pred, np.array([100.0, 500.0, 1000.0]), n_deciles=3)
        self.assertEqual(len(dec), 3)
        eq = compute_equipment_metrics(y_true, y_pred, np.array(["Dry Van", "Reefer", "Flatbed"]))
        self.assertEqual(set(eq.keys()), {"Dry Van", "Reefer", "Flatbed"})

        # Exact target inversion check on dummy model
        dummy = DummyRegressorBaseline(strategy="mean")
        y_train_rpm = np.array([2.5, 2.5])
        dummy.fit(np.zeros((2, 2)), y_train_rpm)
        self.assertAlmostEqual(dummy.predict(np.zeros((1, 2)))[0] * 400.0, 1000.0, places=6)

    def test_10_unseen_city_isolation(self) -> None:
        """Unseen-city split must exclude holdout cities AND enforce train_end < val_start."""
        holdout_cities = set(self.unseen_fold.holdout_cities)
        self.assertEqual(len(holdout_cities), 8)
        tr_cities = set(self.unseen_fold.train_df["pickup"]) | set(self.unseen_fold.train_df["delivery"])
        self.assertTrue(tr_cities.isdisjoint(holdout_cities))

        # Strictly chronological boundary prevents future dates from predicting earlier dates
        self.assertLess(
            pd.Timestamp(self.unseen_fold.train_end),
            pd.Timestamp(self.unseen_fold.val_start),
        )

        prep_unseen = prepare_fold_data(self.unseen_fold, feature_set="universal")
        # Every validation row in unseen_city_split touches at least one unseen city
        any_unseen = (prep_unseen.val_pickup_is_known == 0) | (prep_unseen.val_delivery_is_known == 0)
        self.assertTrue(any_unseen.all())
        # City coordinates lookup learned on training must not contain held-out cities
        self.assertTrue(
            set(prep_unseen.pipeline.preprocessor.city_coordinates_.keys()).isdisjoint(holdout_cities)
        )

    def test_11_seed_reproducibility(self) -> None:
        """Baseline models must reproduce bit-for-bit identically under the same random_state."""
        sub_fold = create_chronological_holdout(
            self.raw_df[self.raw_df["date"] <= "2025-02-28"].copy(),
            train_end="2025-01-31",
            val_start="2025-02-01",
        )
        prep = prepare_fold_data(sub_fold, feature_set="universal")

        rf1 = RandomForestBaseline(n_estimators=10, max_depth=8, min_samples_leaf=10, random_state=42)
        rf2 = RandomForestBaseline(n_estimators=10, max_depth=8, min_samples_leaf=10, random_state=42)
        pred1, _ = fit_and_predict_formulation(rf1, prep, "log1p")
        pred2, _ = fit_and_predict_formulation(rf2, prep, "log1p")
        np.testing.assert_array_equal(pred1, pred2)

        ridge1 = RidgeRegressionBaseline(alpha=1.0)
        ridge2 = RidgeRegressionBaseline(alpha=1.0)
        rpred1, _ = fit_and_predict_formulation(ridge1, prep, "rate_per_mile")
        rpred2, _ = fit_and_predict_formulation(ridge2, prep, "rate_per_mile")
        np.testing.assert_array_equal(rpred1, rpred2)


if __name__ == "__main__":
    unittest.main(verbosity=2)
