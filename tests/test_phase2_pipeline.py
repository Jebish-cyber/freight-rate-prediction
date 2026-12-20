"""Comprehensive Phase 2 test suite for preprocessing and feature engineering.

Verifies all 10 Phase 2 testing requirements without modifying source datasets
or training final models:
1. Original datasets remain unchanged (SHA-256 integrity).
2. Negative weights are handled correctly (sign-flip preserved & flagged).
3. Missing-value indicators work across weight, market_index, quote_signal, coords.
4. Haversine and bearing calculations are mathematically accurate.
5. Date / temporal features are accurate and consistent across datasets.
6. Unseen cities and unseen equipment values do not crash preprocessing.
7. December inputs are accepted despite missing columns without inventing market values.
8. No unexpected NaN or infinite values remain in required numerical features.
9. Training and inference transformations use identical feature definitions.
10. No target, validation, or future chronological leakage occurs.
"""

from __future__ import annotations

import hashlib
import unittest

import numpy as np
import pandas as pd

from src.config import (
    DATA_DIR,
    FULL_MODEL_FEATURES,
    TARGET_DERIVED_FORBIDDEN_COLS,
    UNIVERSAL_MODEL_FEATURES,
    resolve_data_path,
)
from src.feature_engineering import (
    FreightFeaturePipeline,
    compute_bearing,
    compute_haversine_distance,
    compute_target_formulations,
    reconstruct_rate_from_rpm,
)
from src.preprocessing import (
    FreightPreprocessor,
    analyze_weight_distributions,
    load_raw_dataset,
)


def _sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


class TestPhase2Pipeline(unittest.TestCase):
    """Unit and integration tests for Phase 2 preprocessing & feature engineering."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.data_paths = {
            k: resolve_data_path(k, DATA_DIR)
            for k in ("train_test", "validation", "template", "december")
        }
        cls.initial_hashes = {k: _sha256_file(p) for k, p in cls.data_paths.items()}

        cls.train_df = load_raw_dataset("train_test", DATA_DIR)
        cls.val_df = load_raw_dataset("validation", DATA_DIR)
        cls.dec_df = load_raw_dataset("december", DATA_DIR)

        cls.pipeline = FreightFeaturePipeline().fit(cls.train_df)
        cls.train_feat = cls.pipeline.transform(cls.train_df)
        cls.val_feat = cls.pipeline.transform(cls.val_df)
        cls.dec_feat = cls.pipeline.transform(cls.dec_df)

    def test_01_original_datasets_unchanged(self) -> None:
        """Requirement 1: Original CSV files on disk are never mutated."""
        for key, path in self.data_paths.items():
            self.assertEqual(
                _sha256_file(path),
                self.initial_hashes[key],
                f"Source dataset {key} ({path}) was modified!",
            )

    def test_02_negative_weights_handled_correctly(self) -> None:
        """Requirement 2: Negative weights are flagged, abs-corrected, and raw weight preserved."""
        raw_neg_mask = self.train_df["weight"] < 0
        self.assertEqual(int(raw_neg_mask.sum()), 292)
        self.assertTrue((self.train_feat.loc[raw_neg_mask, "weight_was_negative"] == 1).all())
        self.assertTrue((self.train_feat.loc[~raw_neg_mask, "weight_was_negative"] == 0).all())
        np.testing.assert_allclose(
            self.train_feat.loc[raw_neg_mask, "weight_clean"],
            self.train_df.loc[raw_neg_mask, "weight"].abs(),
        )
        # Raw DataFrame weight column remains untouched
        self.assertTrue((self.train_df.loc[raw_neg_mask, "weight"] < 0).all())

        # Validation negative weights also handled identically
        val_neg_mask = self.val_df["weight"] < 0
        self.assertEqual(int(val_neg_mask.sum()), 145)
        self.assertTrue((self.val_feat.loc[val_neg_mask, "weight_was_negative"] == 1).all())
        np.testing.assert_allclose(
            self.val_feat.loc[val_neg_mask, "weight_clean"],
            self.val_df.loc[val_neg_mask, "weight"].abs(),
        )

        # Weight distribution analysis helper executes cleanly
        summary = analyze_weight_distributions(self.train_df)
        self.assertEqual(summary["positive"]["count"], 47408)
        self.assertEqual(summary["abs_negative"]["count"], 292)

    def test_03_missing_value_indicators_work(self) -> None:
        """Requirement 3: Missingness flags match raw NaNs and December schema absences."""
        tr_w_na = self.train_df["weight"].isna()
        tr_m_na = self.train_df["market_index"].isna()
        self.assertEqual(int(self.train_feat["weight_missing"].sum()), int(tr_w_na.sum()))
        self.assertEqual(int(self.train_feat["market_index_missing"].sum()), int(tr_m_na.sum()))
        self.assertEqual(int(self.train_feat["quote_signal_missing"].sum()), 0)

        va_w_na = self.val_df["weight"].isna()
        va_m_na = self.val_df["market_index"].isna()
        self.assertEqual(int(self.val_feat["weight_missing"].sum()), int(va_w_na.sum()))
        self.assertEqual(int(self.val_feat["market_index_missing"].sum()), int(va_m_na.sum()))

        # December omits market_index and quote_signal -> flags = 1, values remain NaN
        self.assertTrue((self.dec_feat["market_index_missing"] == 1).all())
        self.assertTrue((self.dec_feat["quote_signal_missing"] == 1).all())
        self.assertTrue(self.dec_feat["market_index_clean"].isna().all())
        self.assertTrue(self.dec_feat["quote_signal_clean"].isna().all())

    def test_04_haversine_and_bearing_calculations_correct(self) -> None:
        """Requirement 4: Haversine distance and bearing match known analytical values."""
        # Zero distance for identical points
        self.assertAlmostEqual(float(compute_haversine_distance(40.0, -85.0, 40.0, -85.0)), 0.0, places=7)

        # 1 degree latitude along a meridian is ~69.09 miles (3958.8 * pi / 180)
        expected_1deg = 3958.8 * np.pi / 180.0
        self.assertAlmostEqual(
            float(compute_haversine_distance(35.0, -90.0, 36.0, -90.0)),
            expected_1deg,
            places=4,
        )

        # Due North = 0 deg, Due East = 90 deg, Due South = 180 deg, Due West = 270 deg
        self.assertAlmostEqual(float(compute_bearing(35.0, -90.0, 36.0, -90.0)), 0.0, places=4)
        self.assertAlmostEqual(float(compute_bearing(0.0, 0.0, 0.0, 1.0)), 90.0, places=4)
        self.assertAlmostEqual(float(compute_bearing(36.0, -90.0, 35.0, -90.0)), 180.0, places=4)
        self.assertAlmostEqual(float(compute_bearing(0.0, 1.0, 0.0, 0.0)), 270.0, places=4)

        # Circuity anomaly flag triggers on Allentown -> New York in validation (ratio ~78.5)
        allentown_rows = self.val_df["pickup"] == "Allentown"
        self.assertTrue((self.val_feat.loc[allentown_rows, "circuity_anomaly_flag"] == 1).any())
        self.assertTrue((self.val_feat["distance_to_haversine_ratio"] <= 10.0).all())

    def test_05_temporal_features_correct(self) -> None:
        """Requirement 5: Calendar & cyclical temporal features match exact dates."""
        # 2025-12-06 is Saturday (day_of_week = 5, is_weekend = 1, week_of_year = 49)
        dec_row = self.dec_feat.loc[self.dec_feat["date"] == "2025-12-06"].iloc[0]
        self.assertEqual(int(dec_row["year"]), 2025)
        self.assertEqual(int(dec_row["month"]), 12)
        self.assertEqual(int(dec_row["day"]), 6)
        self.assertEqual(int(dec_row["day_of_month"]), 6)
        self.assertEqual(int(dec_row["day_of_week"]), 5)
        self.assertEqual(int(dec_row["week_of_year"]), 49)
        self.assertEqual(int(dec_row["is_weekend"]), 1)
        self.assertEqual(int(dec_row["is_midweek"]), 0)

        # 2025-12-03 is Wednesday (day_of_week = 2, is_weekend = 0, is_midweek = 1)
        wed_row = self.dec_feat.loc[self.dec_feat["date"] == "2025-12-03"].iloc[0]
        self.assertEqual(int(wed_row["day_of_week"]), 2)
        self.assertEqual(int(wed_row["is_weekend"]), 0)
        self.assertEqual(int(wed_row["is_midweek"]), 1)

    def test_06_unseen_cities_and_categories_do_not_crash(self) -> None:
        """Requirement 6: Unseen cities in validation & synthetic inputs transform safely."""
        unseen_mask = self.val_df["pickup"] == "Allentown"
        self.assertGreater(int(unseen_mask.sum()), 0)
        self.assertTrue((self.val_feat.loc[unseen_mask, "pickup_is_known"] == 0).all())
        self.assertTrue((self.val_feat.loc[unseen_mask, "pickup_freq"] == 0.0).all())
        self.assertTrue((self.val_feat.loc[unseen_mask, "lane_is_known"] == 0).all())

        # Synthetic unseen city + unseen equipment + whitespace in December-like schema
        synthetic_dec = pd.DataFrame(
            {
                "pickup": ["  Atlantis  "],
                "delivery": ["Fort Wayne"],
                "distance": [450.0],
                "equipment": ["Step Deck"],
                "weight": [np.nan],
                "date": ["2025-12-15"],
            }
        )
        syn_feat = self.pipeline.transform(synthetic_dec)
        self.assertEqual(int(syn_feat["pickup_is_known"].iloc[0]), 0)
        self.assertEqual(int(syn_feat["delivery_is_known"].iloc[0]), 1)
        self.assertEqual(int(syn_feat["eq_unknown"].iloc[0]), 1)
        self.assertEqual(int(syn_feat["coords_missing"].iloc[0]), 1)
        self.assertEqual(int(syn_feat["weight_missing"].iloc[0]), 1)
        self.assertTrue(np.isfinite(syn_feat["weight_clean"].iloc[0]))

    def test_07_december_schema_compatibility(self) -> None:
        """Requirement 7: December inputs transform cleanly & resolve Lexington/Fort Wayne coords."""
        self.assertEqual(len(self.dec_feat), 31)
        self.assertTrue((self.dec_feat["coords_from_lookup"] == 1).all())
        self.assertTrue((self.dec_feat["coords_missing"] == 0).all())
        self.assertAlmostEqual(float(self.dec_feat["haversine_distance"].iloc[0]), 299.4016, places=2)
        self.assertAlmostEqual(float(self.dec_feat["distance_clean"].iloc[0]), 360.0, places=4)

    def test_08_no_unexpected_nan_or_infinite_values(self) -> None:
        """Requirement 8: Required numerical features contain zero NaN and zero +/-inf."""
        for name, feat_df in [
            ("train_test", self.train_feat),
            ("validation", self.val_feat),
            ("december", self.dec_feat),
        ]:
            x_univ = self.pipeline.select_feature_matrix(feat_df, feature_set="universal")
            self.assertFalse(
                x_univ.isna().any().any(),
                f"Unexpected NaNs in universal features for {name}: {x_univ.columns[x_univ.isna().any()].tolist()}",
            )
            self.assertTrue(
                np.isfinite(x_univ.to_numpy(dtype="float64")).all(),
                f"Non-finite values in universal features for {name}",
            )

        # Full feature set (including market_index & quote_signal) must also be finite on train & val
        for name, feat_df in [("train_test", self.train_feat), ("validation", self.val_feat)]:
            x_full = self.pipeline.select_feature_matrix(feat_df, feature_set="full")
            self.assertFalse(
                x_full.isna().any().any(),
                f"Unexpected NaNs in full features for {name}: {x_full.columns[x_full.isna().any()].tolist()}",
            )
            self.assertTrue(
                np.isfinite(x_full.to_numpy(dtype="float64")).all(),
                f"Non-finite values in full features for {name}",
            )

    def test_09_consistent_feature_definitions_across_splits(self) -> None:
        """Requirement 9: Train, validation, and December share identical ordered columns."""
        x_tr = self.pipeline.select_feature_matrix(self.train_feat, feature_set="universal")
        x_va = self.pipeline.select_feature_matrix(self.val_feat, feature_set="universal")
        x_dc = self.pipeline.select_feature_matrix(self.dec_feat, feature_set="universal")

        self.assertEqual(list(x_tr.columns), list(UNIVERSAL_MODEL_FEATURES))
        self.assertEqual(list(x_va.columns), list(UNIVERSAL_MODEL_FEATURES))
        self.assertEqual(list(x_dc.columns), list(UNIVERSAL_MODEL_FEATURES))
        self.assertEqual(len(self.val_feat), len(self.val_df))
        self.assertTrue((self.val_feat["load_id"].values == self.val_df["load_id"].values).all())

        # Full matrix ordering check
        x_tr_full = self.pipeline.select_feature_matrix(self.train_feat, feature_set="full")
        x_va_full = self.pipeline.select_feature_matrix(self.val_feat, feature_set="full")
        self.assertEqual(list(x_tr_full.columns), list(FULL_MODEL_FEATURES))
        self.assertEqual(list(x_va_full.columns), list(FULL_MODEL_FEATURES))

    def test_10_no_target_or_future_leakage(self) -> None:
        """Requirement 10: No target-derived features, validation leakage, or future imputation leakage."""
        # 1. No target-derived columns in model feature matrices
        for col in TARGET_DERIVED_FORBIDDEN_COLS:
            self.assertNotIn(col, UNIVERSAL_MODEL_FEATURES)
            self.assertNotIn(col, FULL_MODEL_FEATURES)

        # 2. Altering posted_rate in training does not alter any fitted feature output
        mutated_train = self.train_df.copy()
        mutated_train["posted_rate"] = mutated_train["posted_rate"] * 100.0 + 999.0
        mutated_pipe = FreightFeaturePipeline().fit(mutated_train)
        mutated_val_feat = mutated_pipe.transform(self.val_df)
        x_orig = self.pipeline.select_feature_matrix(self.val_feat, feature_set="full")
        x_mut = mutated_pipe.select_feature_matrix(mutated_val_feat, feature_set="full")
        pd.testing.assert_frame_equal(x_orig, x_mut)

        # 3. Future market_index values do NOT leak into historical imputation
        toy = pd.DataFrame(
            {
                "load_id": ["L1", "L2", "L3", "L4", "L5"],
                "pickup": ["Lexington"] * 5,
                "delivery": ["Fort Wayne"] * 5,
                "pickup_lat": [37.0] * 5,
                "pickup_lon": [-85.0] * 5,
                "delivery_lat": [41.3] * 5,
                "delivery_lon": [-85.3] * 5,
                "distance": [360.0] * 5,
                "equipment": ["Dry Van"] * 5,
                "weight": [30000.0] * 5,
                "date": ["2025-01-01", "2025-01-01", "2025-01-02", "2025-01-03", "2025-01-04"],
                "market_index": [0.90, np.nan, np.nan, 1.40, 1.50],
                "quote_signal": [2.0] * 5,
                "posted_rate": [800.0] * 5,
            }
        )
        toy_future_mutated = toy.copy()
        toy_future_mutated.loc[toy_future_mutated["date"] >= "2025-01-03", "market_index"] = 99.0

        prep_a = FreightPreprocessor().fit_transform(toy)
        prep_b = FreightPreprocessor().fit_transform(toy_future_mutated)
        # Rows on 2025-01-01 and 2025-01-02 must be identical regardless of future 2025-01-03+ values
        pd.testing.assert_series_equal(
            prep_a.loc[:2, "market_index_clean"],
            prep_b.loc[:2, "market_index_clean"],
        )

        # 4. Target formulation helper check
        targets = compute_target_formulations(self.train_df)
        reconstructed = reconstruct_rate_from_rpm(targets["rate_per_mile"], self.train_df["distance"])
        np.testing.assert_allclose(reconstructed, self.train_df["posted_rate"], rtol=1e-9)


if __name__ == "__main__":
    unittest.main(verbosity=2)
