"""Phase 5 verification tests for final model artifacts, predictions, and scorer output.

Verifies:
1. Saved Phase 5 model artifacts and metadata under models/ record all required fields.
2. validation_predictions.csv matches validation.csv and template IDs, order, row count, and positivity.
3. december_predictions.csv preserves december-chart-inputs.csv values, dates, order, and positivity.
4. Prediction generation reproduces outputs deterministically from saved model artifacts.
5. No market_index or quote_signal values are fabricated for December predictions.
6. Official scorer chart scorer_results/candidate_december.png exists and is non-empty.
"""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd

from src.advanced_models import load_model_bundle
from src.config import (
    DATA_DIR,
    FULL_MODEL_FEATURES,
    MODELS_DIR,
    PROJECT_ROOT,
    UNIVERSAL_MODEL_FEATURES,
)
from src.generate_predictions import (
    FULL_FINAL_STEM,
    UNIVERSAL_FINAL_STEM,
    generate_predictions_from_bundles,
)
from src.preprocessing import load_raw_dataset


class TestPhase5Predictions(unittest.TestCase):
    """Verify Phase 5 saved model artifacts and generated prediction deliverables."""

    def test_01_saved_model_artifacts_and_metadata(self) -> None:
        """Final Phase 5 bundles and metadata exist and record all required fields."""
        required_meta_keys = {
            "model_name",
            "model_architecture",
            "model_config",
            "feature_names",
            "n_features",
            "training_dataset_size",
            "target_formulation",
            "preprocessing_configuration",
            "prediction_timestamp_utc",
            "random_seed",
            "limitations",
        }
        specs = [
            (FULL_FINAL_STEM, "full", FULL_MODEL_FEATURES, 57, "ensemble_usd"),
            (UNIVERSAL_FINAL_STEM, "universal", UNIVERSAL_MODEL_FEATURES, 52, "direct"),
        ]
        for stem, fset, expected_cols, n_feats, formulation in specs:
            pkl_path = MODELS_DIR / f"{stem}.pkl"
            meta_path = MODELS_DIR / f"{stem}.meta.json"
            self.assertTrue(pkl_path.is_file(), f"Missing {pkl_path}")
            self.assertTrue(meta_path.is_file(), f"Missing {meta_path}")

            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            self.assertTrue(required_meta_keys.issubset(meta.keys()))
            self.assertEqual(meta["feature_set"], fset)
            self.assertEqual(meta["n_features"], n_feats)
            self.assertEqual(tuple(meta["feature_names"]), expected_cols)
            self.assertEqual(meta["training_dataset_size"], 48_000)
            self.assertEqual(meta["target_formulation"], formulation)
            self.assertEqual(meta["random_seed"], 42)
            self.assertTrue(meta["prediction_timestamp_utc"])
            self.assertIsInstance(meta["limitations"], list)
            self.assertGreater(len(meta["limitations"]), 0)

            bundle = load_model_bundle(pkl_path)
            self.assertEqual(bundle.feature_names, expected_cols)

    def test_02_validation_predictions_schema_and_values(self) -> None:
        """validation_predictions.csv has exact schema, IDs, order, and strictly positive rates."""
        val_pred_path = PROJECT_ROOT / "validation_predictions.csv"
        self.assertTrue(val_pred_path.is_file())

        pred_df = pd.read_csv(val_pred_path)
        val_raw = load_raw_dataset("validation", DATA_DIR)
        tmpl_raw = load_raw_dataset("template", DATA_DIR)

        self.assertEqual(list(pred_df.columns), ["load_id", "predicted_rate"])
        self.assertEqual(len(pred_df), 12_000)
        np.testing.assert_array_equal(pred_df["load_id"].to_numpy(), val_raw["load_id"].to_numpy())
        np.testing.assert_array_equal(pred_df["load_id"].to_numpy(), tmpl_raw["load_id"].to_numpy())

        rates = pd.to_numeric(pred_df["predicted_rate"], errors="raise").to_numpy(dtype=np.float64)
        self.assertTrue(np.isfinite(rates).all())
        self.assertTrue((rates > 0.0).all())

    def test_03_december_predictions_schema_values_and_no_market_fabrication(self) -> None:
        """december_predictions.csv preserves raw inputs, dates 1..31, and strictly positive rates."""
        dec_pred_path = PROJECT_ROOT / "december_predictions.csv"
        self.assertTrue(dec_pred_path.is_file())

        dec_pred = pd.read_csv(dec_pred_path)
        dec_raw = load_raw_dataset("december", DATA_DIR)

        expected_cols = ["pickup", "delivery", "distance", "equipment", "weight", "date", "predicted_rate"]
        self.assertEqual(list(dec_pred.columns), expected_cols)
        self.assertEqual(len(dec_pred), 31)

        # Original december-chart-inputs.csv remains unmodified (predicted_rate still NaN)
        self.assertTrue(dec_raw["predicted_rate"].isna().all())

        for col in ["pickup", "delivery", "distance", "equipment", "weight", "date"]:
            np.testing.assert_array_equal(dec_pred[col].to_numpy(), dec_raw[col].to_numpy())

        expected_dates = [f"2025-12-{day:02d}" for day in range(1, 32)]
        self.assertEqual(list(dec_pred["date"]), expected_dates)

        rates = pd.to_numeric(dec_pred["predicted_rate"], errors="raise").to_numpy(dtype=np.float64)
        self.assertTrue(np.isfinite(rates).all())
        self.assertTrue((rates > 0.0).all())

        # Universal bundle must not fabricate market signals
        univ_bundle = load_model_bundle(MODELS_DIR / f"{UNIVERSAL_FINAL_STEM}.pkl")
        dec_feat = univ_bundle.pipeline.transform(dec_raw)
        self.assertTrue((dec_feat["market_index_missing"] == 1).all())
        self.assertTrue((dec_feat["quote_signal_missing"] == 1).all())
        self.assertTrue(dec_feat["market_index_clean"].isna().all())
        self.assertTrue(dec_feat["quote_signal_clean"].isna().all())

    def test_04_reproducible_inference_from_saved_bundles(self) -> None:
        """generate_predictions_from_bundles reproduces exact predictions into temp outputs."""
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            val_tmp = tmp / "val.csv"
            dec_tmp = tmp / "dec.csv"
            sum_tmp = tmp / "summary.json"
            generate_predictions_from_bundles(
                data_dir=DATA_DIR,
                models_dir=MODELS_DIR,
                validation_out=val_tmp,
                december_out=dec_tmp,
                summary_out=sum_tmp,
                update_model_meta=False,
            )

            val_orig = pd.read_csv(PROJECT_ROOT / "validation_predictions.csv")
            val_repro = pd.read_csv(val_tmp)
            pd.testing.assert_frame_equal(val_orig, val_repro)

            dec_orig = pd.read_csv(PROJECT_ROOT / "december_predictions.csv")
            dec_repro = pd.read_csv(dec_tmp)
            pd.testing.assert_frame_equal(dec_orig, dec_repro)

    def test_05_scorer_chart_generated(self) -> None:
        """Official scorer chart exists and is non-empty."""
        chart_path = PROJECT_ROOT / "scorer_results" / "candidate_december.png"
        self.assertTrue(chart_path.is_file(), f"Missing scorer chart: {chart_path}")
        self.assertGreater(chart_path.stat().st_size, 10_000)


if __name__ == "__main__":
    unittest.main(verbosity=2)
