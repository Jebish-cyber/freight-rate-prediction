# Phase 3 Final Audit Report

**Status:** Audited & Verified (No Phase 4 modeling or final predictions performed)  
**Verified Files:** [validation.py](../src/validation.py), [evaluation.py](../src/evaluation.py), [baseline_models.py](../src/baseline_models.py), [test_phase3_validation.py](../tests/test_phase3_validation.py), [phase3_metrics.json](phase3_metrics.json), [phase3_validation_report.md](../reports/phase3_validation_report.md)

---

## 1. Fair Feature-Set Comparison Audit (`UNIVERSAL_MODEL_FEATURES` 52 vs `FULL_MODEL_FEATURES` 57)

### Controlled Experimental Design
Every comparison below uses the exact same:
- **Split:** `Jan–Aug` training (`2025-01-01` to `2025-08-31`, `38,477` rows) → `Sep–Oct` holdout (`2025-09-01` to `2025-10-31`, `9,523` rows).
- **Model Configurations:** `RidgeRegressionBaseline(alpha=1.0)` and `RandomForestBaseline(n_estimators=30, max_depth=10, min_samples_leaf=10, max_features_ratio=0.34, n_bins=64, random_state=42)`.
- **Metrics:** Original USD-scale `RMSE`, `MAE`, `Huber loss` ($\delta = \$500.00$, mean), `MedianAE`, `R²`, and `Bias`.

### Paired Comparison (`52` Universal vs `57` Full, `Sep–Oct` Holdout)

| Model | Target Formulation | RMSE (52 → 57) | $\Delta$ RMSE | MAE (52 → 57) | $\Delta$ MAE | Huber (52 → 57) | $\Delta$ Huber |
| :--- | :--- | :---: | ---: | :---: | ---: | :---: | ---: |
| `ridge` | `direct` | \$675.28 → \$647.45 | -\$27.83 | \$248.51 → \$156.59 | -\$91.92 | 51,278.6 → 36,080.0 | -15,198.6 |
| `ridge` | `rate_per_mile` | \$684.93 → \$640.22 | -\$44.71 | \$237.56 → \$129.76 | -\$107.79 | 54,650.7 → 31,762.2 | -22,888.6 |
| `ridge` | `rate_per_mile_weighted` | \$688.88 → \$644.21 | -\$44.67 | \$246.11 → \$143.03 | -\$103.08 | 57,064.0 → 33,575.5 | -23,488.5 |
| `ridge` | `log1p` | \$679.75 → \$643.29 | -\$36.45 | \$236.97 → \$141.53 | -\$95.44 | 52,094.4 → 33,112.4 | -18,982.0 |
| `random_forest` | `direct` | \$656.85 → \$649.85 | -\$7.00 | \$219.07 → \$197.79 | -\$21.29 | 49,935.9 → 44,673.2 | -5,262.6 |
| `random_forest` | `rate_per_mile` | \$652.76 → \$648.85 | -\$3.92 | \$211.49 → \$197.45 | -\$14.05 | 47,241.8 → 44,118.4 | -3,123.5 |
| `random_forest` | `rate_per_mile_weighted` | \$651.23 → \$650.07 | -\$1.16 | \$206.43 → \$199.04 | -\$7.39 | 45,433.9 → 44,489.7 | -944.2 |
| `random_forest` | `log1p` | \$649.15 → \$646.56 | -\$2.58 | \$198.80 → \$181.91 | -\$16.89 | 44,130.7 → 40,682.0 | -3,448.7 |

### Individual Contribution of `market_index` vs `quote_signal`
Ablating the 3 `market_index` columns (`market_index_clean`, `market_index_missing`, `distance_x_market_index`) separately from the 2 `quote_signal` columns (`quote_signal_clean`, `quote_signal_missing`):
- **For `ridge` (`rate_per_mile`):**
  - `universal_52`: RMSE `\$684.93`, MAE `\$237.56`, MedianAE `\$140.57`
  - `+ quote_signal` (`54` cols): RMSE `\$683.64` (`-$1.29`), MAE `\$236.07` (`-$1.49`), MedianAE `\$141.31`
  - `+ market_index` (`55` cols): RMSE `\$643.44` (`-$41.49`), MAE `\$138.21` (`-$99.35`), MedianAE `\$60.10` (`-$80.47`)
  - `full_57` (both): RMSE `\$640.22` (`-$44.71`), MAE `\$129.76` (`-$107.79`), MedianAE `\$55.33`
  - **Finding:** `market_index` explains ~`92%` of Ridge's MAE improvement because it captures the seasonal demand shift (`1.30` summer peak → `0.90–0.96` autumn) linearly without calendar-feature extrapolation bias.
- **For `random_forest` (`log1p`):**
  - `universal_52`: RMSE `\$649.15`, MAE `\$198.80`, MedianAE `\$110.73`
  - `+ quote_signal` (`54` cols): RMSE `\$645.91` (`-$3.24`), MAE `\$188.99` (`-$9.81`), MedianAE `\$98.99`
  - `+ market_index` (`55` cols): RMSE `\$649.53` (`+$0.38`), MAE `\$191.28` (`-$7.52`), MedianAE `\$103.01`
  - `full_57` (both): RMSE `\$646.56` (`-$2.58`), MAE `\$181.91` (`-$16.89`), MedianAE `\$97.20`
  - **Finding:** Shallow `max_depth=10`, `64`-bin trees under-utilize `market_index`'s smooth linear slope relative to Ridge, confirming why Phase 4 needs boosted/residual or deeper tree architectures.

---

## 2. Unseen-City Validation Audit (`create_unseen_city_split`)

### Issue Found & Corrected During Audit
- **Original Issue:** The initial implementation of `create_unseen_city_split()` split only by city (`2025-01-01`–`2025-10-31` in both train and validation), allowing models trained on later months (e.g., Sep–Oct) to predict held-out city loads from earlier months (e.g., Jan–Aug).
- **Correction Applied:** Updated `create_unseen_city_split()` in [validation.py](../src/validation.py) to enforce **both** strict city exclusion **and** a strict chronological boundary (`train_end = "2025-08-31"` < `val_start = "2025-09-01"`):
  - **Training (`28,431` rows, `2025-01-01`–`2025-08-31`):** `56` training cities only; held-out cities (`Bakersfield`, `Hartford`, `Memphis`, `New York`, `San Antonio`, `Toledo`, `Tulsa`, `Washington`) have `0` rows in `train_df`, `0` entries in `city_coordinates_`, and `0.0` frequency / `is_known = 0` in `CategoricalFeatureEncoder`.
  - **Unseen-City Validation (`2,516` rows, `2025-09-01`–`2025-10-31`):** Future Sep–Oct loads touching at least one held-out city (`100%` unseen cities/lanes).
  - **Same-Period Seen-City Reference (`7,007` rows, `2025-09-01`–`2025-10-31`):** Evaluated using the same 56-city fitted model to isolate the pure geographic generalization gap inside the same future period (`RandomForestBaseline` `log1p`: unseen cities RMSE `\$684.08` / MAE `\$217.86` vs seen cities RMSE `\$640.01` / MAE `\$200.14`, pure geographic delta `+44.07` RMSE / `+17.72` MAE).
- **Chronological Priority Preserved:** The primary benchmark remains the full `Jan–Aug` (`38,477`) → `Sep–Oct` (`9,523`) chronological holdout and 4 expanding-window folds.

---

## 3. Random Forest Implementation Audit (`RandomForestBaseline`)

Inspection of `RandomForestBaseline` in [baseline_models.py](../src/baseline_models.py):

1. **Bootstrap Sampling:** Exact uniform sampling with replacement of size $N$ (`boot_idx = rng.integers(0, n_samples, size=n_samples)`).
2. **Random Feature Selection:** At every internal split node, `mtry = ceil(n_features * 0.34)` features (`18` of `52`; `20` of `57`) are sampled without replacement (`rng.choice(active_features, size=mtry, replace=False)`). Constant features with zero distinct split edges are excluded upfront via `active_features` so `mtry` is not wasted on invariant columns.
3. **Tree Construction & Split Selection:**
   - **Disclosed Histogram Approximation:** Continuous features are pre-binned once prior to tree building into up to `n_bins = 64` quantile thresholds (`np.quantile` + `np.searchsorted`). Unlike exact CART (`sklearn`) which scans every unique value per node, 64-bin quantile splitting introduces mild quantization error on smooth predictors (`distance`, `market_index`).
   - **Split Criterion:** Exact weighted variance (SSE) reduction: $\Delta = \frac{(\sum_{L} w_i y_i)^2}{\sum_{L} w_i} + \frac{(\sum_{R} w_i y_i)^2}{\sum_{R} w_i} - \frac{(\sum w_i y_i)^2}{\sum w_i}$.
   - **Stopping Rules & Leaf Size:** Stops when `depth >= max_depth (10)`, `len(node_idx) < 2 * min_samples_leaf (20)`, target is constant, or `best_gain <= 1e-9`. Enforces unweighted `min_samples_leaf = 10` on both child nodes (`lc >= 10` and `rc >= 10`) plus positive total child weights (`lw > 1e-12`, `rw > 1e-12`).
4. **Ensemble Prediction Averaging:** Arithmetic mean across all `n_estimators = 30` trees (`preds / len(self.trees_)`).
5. **Random Seed Reproducibility:** Driven deterministically by a single `np.random.default_rng(self.random_state)` (`42`), verified bit-for-bit in `test_11_seed_reproducibility`.
6. **Additional Disclosed Differences vs `scikit-learn`:** No out-of-bag (`oob_score`) calculation; single-threaded pure-NumPy implementation required because Windows Application Control blocked `scikit-learn` `.pyd` DLLs.

---

## 4. Huber Metric Audit

Inspection of `compute_huber_loss` and `compute_regression_metrics` in [evaluation.py](../src/evaluation.py):
- **Delta:** `HUBER_DELTA_USD = 500.0` (`$500` USD).
- **Scale:** Computed strictly on original `posted_rate` USD errors (`y_pred - y_true`) after reconstructing `rate_per_mile * distance` or `expm1(log1p)` and applying the non-negativity floor `max(pred, 0.0)`.
- **Aggregation Convention:** **Mean** (`float(np.mean(loss))`), explicitly not sum, across all `n_samples` in the evaluated set.
- **Consistency:** Every experiment (primary holdout, feature ablation, expanding-window CV, chronological unseen-city holdout, and segmented decile/equipment diagnostics) calls the single shared `compute_regression_metrics(..., huber_delta=HUBER_DELTA_USD)` function.

---

## 5. Reproducibility & Test Verification

- **Full Test Suite:** `.venv\Scripts\python.exe -m unittest discover -s tests -v` — **19/19 tests passed in `6.926s`** (`10` Phase 2 tests + `9` Phase 3 tests including `test_10_unseen_city_isolation` chronological check and `test_11_seed_reproducibility`).
- **Baseline Experiment Reproduction:** `.venv\Scripts\python.exe -m src.baseline_models` exited with code `0`, reproducing exact `Best universal baseline` metrics (`RMSE = $649.1491`, `MAE = $198.8004`, `Huber = 44,130.7263`, `MedianAE = $110.7324`, `R² = 0.819054`, `Bias = +$19.7662`).

---

## 6. Final Recommendations Before Phase 4 Approval

1. **Adopt Dual-Schema Modeling in Phase 4:** Because `market_index` cuts Ridge MAE by `-$99.35` (`~42%`) when available (`validation.csv`), train a **57-feature** pipeline/model for `validation.csv` and a **52-feature universal** pipeline/model for `december-chart-inputs.csv` (which lacks `market_index` and `quote_signal` and must never fabricate them).
2. **Upgrade Beyond Shallow 64-Bin Trees:** Implement higher-resolution (`256`-bin or exact-split) Gradient Boosted Regression Trees and/or a **Ridge + GBDT residual hybrid** so the model preserves Ridge's smooth linear extrapolation on `distance` and `market_index` while capturing nonlinear equipment, seasonal, and spatial effects.
3. **Evaluate Robust Objectives:** Pair `rate_per_mile` (weighted/unweighted) and `log1p(posted_rate)` with Huber/L1-aware boosting in Phase 4 to limit distortion from the `~1.36%` extreme rate-per-mile tail.
