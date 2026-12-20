"""Unit and integration tests for Phase 4 advanced models and optimization.

Verifies:
1. No temporal leakage: Sep-Oct holdout never influences Folds 1-3 CV optimization.
2. Fresh preprocessing within each fold.
3. No target-derived features enter model inputs.
4. Reproducible training under fixed random_state for GBDT and Ridge+GBDT.
5. Correct USD target reconstruction and non-negative prediction constraints.
6. Consistent feature schemas and universal (52) vs full (57) model separation.
7. ModelBundle serialization and inference round-trip without NaN/inf.
"""

from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

import numpy as np

from src.advanced_models import (
    GradientBoostedTreesRegressor,
    ModelBundle,
    RidgePlusGBDTRegressor,
    WeightedUSDEnsemble,
    load_model_bundle,
    reconstruct_usd_predictions,
    save_model_bundle,
)
from src.config import DATA_DIR, FULL_MODEL_FEATURES, TARGET_DERIVED_FORBIDDEN_COLS, UNIVERSAL_MODEL_FEATURES
from src.model_optimization import fit_predict_candidate
from src.preprocessing import load_raw_dataset
from src.validation import create_chronological_holdout, create_expanding_window_folds, prepare_fold_data


class TestPhase4Models(unittest.TestCase):
    """Phase 4 unit and integration tests."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.raw_df = load_raw_dataset("train_test", DATA_DIR)
        cls.dec_df = load_raw_dataset("december", DATA_DIR)
        cls.small_fold = create_chronological_holdout(
            cls.raw_df[cls.raw_df["date"] <= "2025-02-28"].copy(),
            train_end="2025-01-31",
            val_start="2025-02-01",
        )
        cls.prep_univ = prepare_fold_data(cls.small_fold, feature_set="universal")
        cls.prep_full = prepare_fold_data(cls.small_fold, feature_set="full")

    def test_01_tuning_folds_exclude_sep_oct_holdout(self) -> None:
        """Tuning folds 1-3 must never overlap with Sep-Oct final holdout."""
        expanding = create_expanding_window_folds(self.raw_df)
        tuning = [f for f in expanding if f.name != "fold_4_sep_oct"]
        self.assertEqual(len(tuning), 3)
        for fold in tuning:
            self.assertLess(fold.val_end, "2025-09-01")
            self.assertLess(fold.train_end, fold.val_start)

    def test_02_no_target_derived_features_and_schema_consistency(self) -> None:
        """Universal (52) and Full (57) feature matrices never include target columns."""
        self.assertEqual(self.prep_univ.feature_names, UNIVERSAL_MODEL_FEATURES)
        self.assertEqual(self.prep_full.feature_names, FULL_MODEL_FEATURES)
        self.assertEqual(self.prep_univ.X_train.shape[1], 52)
        self.assertEqual(self.prep_full.X_train.shape[1], 57)
        self.assertTrue(set(self.prep_full.feature_names).isdisjoint(set(TARGET_DERIVED_FORBIDDEN_COLS)))

    def test_03_reproducible_gbdt_and_ridge_plus_gbdt_training(self) -> None:
        """GBDT and Ridge+GBDT reproduce bit-for-bit identically with the same random_state."""
        gbdt_params = {
            "n_estimators": 15,
            "learning_rate": 0.1,
            "max_depth": 3,
            "min_samples_leaf": 15,
            "reg_lambda": 5.0,
            "subsample": 0.85,
            "colsample_bytree": 0.80,
            "n_bins": 64,
            "loss": "huber",
            "random_state": 42,
        }
        _, pred_a, _ = fit_predict_candidate("gbdt", gbdt_params, self.prep_univ, "log1p")
        _, pred_b, _ = fit_predict_candidate("gbdt", gbdt_params, self.prep_univ, "log1p")
        np.testing.assert_array_equal(pred_a, pred_b)

        hybrid_params = {"ridge_alpha": 100.0, **gbdt_params}
        _, hpred_a, _ = fit_predict_candidate("ridge_plus_gbdt", hybrid_params, self.prep_full, "rate_per_mile")
        _, hpred_b, _ = fit_predict_candidate("ridge_plus_gbdt", hybrid_params, self.prep_full, "rate_per_mile")
        np.testing.assert_array_equal(hpred_a, hpred_b)

    def test_04_target_reconstruction_and_non_negativity_constraints(self) -> None:
        """Verify mathematical reconstruction and non-negative finite clipping across targets."""
        dist = np.array([100.0, 360.0, 1000.0])
        # Direct with negative raw value gets clipped to 0
        usd_dir, non_pos = reconstruct_usd_predictions(np.array([-50.0, 800.0, 2200.0]), dist, "direct")
        self.assertEqual(non_pos, 1)
        np.testing.assert_allclose(usd_dir, [0.0, 800.0, 2200.0])

        # RPM reconstruction
        usd_rpm, non_pos_rpm = reconstruct_usd_predictions(np.array([2.5, 2.0, 1.9]), dist, "rate_per_mile")
        self.assertEqual(non_pos_rpm, 0)
        np.testing.assert_allclose(usd_rpm, [250.0, 720.0, 1900.0])

        # log1p reconstruction
        usd_log, _ = reconstruct_usd_predictions(np.log1p(np.array([500.0, 1000.0, 2000.0])), dist, "log1p")
        np.testing.assert_allclose(usd_log, [500.0, 1000.0, 2000.0], rtol=1e-9)

    def test_05_gbdt_losses_and_weighted_ensemble_finite_predictions(self) -> None:
        """Both squared_error and huber GBDT and WeightedUSDEnsemble return finite >=0 USD."""
        for loss in ("squared_error", "huber"):
            est, pred, m = fit_predict_candidate(
                "gbdt",
                {
                    "n_estimators": 15,
                    "learning_rate": 0.1,
                    "max_depth": 3,
                    "min_samples_leaf": 15,
                    "reg_lambda": 5.0,
                    "n_bins": 64,
                    "loss": loss,
                    "random_state": 42,
                },
                self.prep_univ,
                "log1p",
            )
            self.assertTrue(np.isfinite(pred).all())
            self.assertTrue((pred >= 0.0).all())
            self.assertGreater(m["r2"], 0.5)

        est_r, _, _ = fit_predict_candidate("ridge", {"alpha": 10.0}, self.prep_univ, "log1p")
        ens = WeightedUSDEnsemble(
            components=[
                ("gbdt", est, "log1p", 0.7),
                ("ridge", est_r, "log1p", 0.3),
            ]
        )
        ens_pred, _ = ens.predict_usd(self.prep_univ.X_val, self.prep_univ.distance_val)
        self.assertTrue(np.isfinite(ens_pred).all())
        self.assertTrue((ens_pred >= 0.0).all())

    def test_06_universal_vs_full_separation_and_bundle_persistence(self) -> None:
        """Universal bundle predicts December schema cleanly; full bundle does not fabricate market cols."""
        est_u = GradientBoostedTreesRegressor(
            n_estimators=12, max_depth=3, min_samples_leaf=15, n_bins=64, loss="huber", random_state=42
        ).fit(self.prep_univ.X_train, np.log1p(self.prep_univ.y_train))

        bundle_u = ModelBundle(
            model_name="test_gbdt_universal",
            feature_set="universal",
            feature_names=self.prep_univ.feature_names,
            target_formulation="log1p",
            model_config={"n_estimators": 12},
            pipeline=self.prep_univ.pipeline,
            estimator=est_u,
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            pkl_p, meta_p = save_model_bundle(bundle_u, Path(tmpdir), "univ_test")
            self.assertTrue(pkl_p.is_file())
            self.assertTrue(meta_p.is_file())

            loaded = load_model_bundle(pkl_p)
            # Note: predicting on dec_df in unit test purely validates schema compatibility in memory;
            # no files or final deliverables are written.
            dec_preds = loaded.predict_dataframe(self.dec_df)
            self.assertEqual(len(dec_preds), 31)
            self.assertTrue(np.isfinite(dec_preds).all())
            self.assertTrue((dec_preds > 0.0).all())

            # Full-feature pipeline preserves NaN for missing December market columns (never fabricates)
            dec_full_feat = self.prep_full.pipeline.transform(self.dec_df)
            self.assertTrue(dec_full_feat["market_index_clean"].isna().all())
            self.assertTrue(dec_full_feat["quote_signal_clean"].isna().all())


if __name__ == "__main__":
    unittest.main(verbosity=2)
