# Phase 2: Data Preprocessing & Feature Engineering Report

**Project:** Spotter Machine Learning Engineer Assessment – Freight Rate Prediction  
**Phase:** Phase 2 – Data Preprocessing, Feature Engineering & Leakage Prevention (No model training or final predictions performed)

---

## 1. Executive Summary & Deliverables

Phase 2 implements a modular, reusable, leakage-free preprocessing and feature engineering architecture across:

- [config.py](../src/config.py): Centralized paths (Windows-safe via `pathlib.Path`, supporting both underscored and hyphenated CSV filenames on disk), dataset schemas, numerical safety guards, and canonical feature groups (`52` universal features, `57` full features).
- [preprocessing.py](../src/preprocessing.py): Read-only dataset loading, schema validation, data type coercion, categorical normalization, negative-weight correction with distribution verification, strictly causal chronological `market_index` imputation, and training-only city coordinate lookup.
- [feature_engineering.py](../src/feature_engineering.py): Modular builders for distance, weight, geospatial, temporal, categorical, and market features, the unified `FreightFeaturePipeline`, and offline target-formulation helpers (`posted_rate` vs `rate_per_mile`).
- [test_phase2_pipeline.py](../tests/test_phase2_pipeline.py): Automated `unittest` suite verifying all 10 Phase 2 requirements.
- [phase2_verification_summary.json](../outputs/phase2_verification_summary.json): Reproducible verification summary across `train-test.csv` (`48,000` rows), `validation.csv` (`12,000` rows), and `december-chart-inputs.csv` (`31` rows).

All original CSVs in `data/` and official assessment files ([README.md](../README.md), [requirements.txt](../requirements.txt), [score.py](../score.py)) remain completely untouched.

---

## 2. Preprocessing Decisions & Type Handling

1. **Read-Only Non-Destructive Processing:** `load_raw_dataset()` reads CSVs into memory, and `FreightPreprocessor.transform()` operates strictly on `.copy()`, preserving raw columns (`weight`, `distance`, `date`, `pickup`, `delivery`, `equipment`, `load_id`) alongside cleaned columns (`*_clean`).
2. **Row-Order Preservation:** Transformations preserve the exact input row index and ordering so `validation.csv` maintains strict 1-to-1 `load_id` alignment with `validation-predictions-template.csv`.
3. **Type Conversion & Safety:**
   - `date` is parsed to `datetime64[ns]` (`date_dt`), raising a clear `ValueError` if any unparseable dates appear.
   - Numeric columns (`distance`, `weight`, coordinates, `market_index`, `quote_signal`) are converted via `pd.to_numeric(..., errors="coerce")` with `+/-inf` coerced to `NaN` (`to_finite_numeric`).
   - Categorical strings (`pickup`, `delivery`, `equipment`) undergo whitespace stripping, repeated-space collapsing, and null-token handling (`UNKNOWN` fallback). `equipment` is canonicalized via `EQUIPMENT_CANONICAL_MAP` (`Dry Van`, `Flatbed`, `Reefer`) while preserving unexpected labels cleanly rather than raising errors.

---

## 3. Missing-Value Strategy

### A. `weight` Missingness (`300` rows / `0.625%` in `train-test`; `165` rows / `1.375%` in `validation`)
- **Strategy:** Preserve missingness with a binary indicator `weight_missing` (`int8`), then impute missing or non-positive weights using the **median cleaned positive weight grouped by `equipment_clean`** fitted exclusively on the training partition (`Dry Van`: `31,442.5` lbs, `Flatbed`: `31,525.0` lbs, `Reefer`: `31,576.5` lbs), with a fallback to the global training median (`31,493.5` lbs) for unseen equipment types.
- **Rationale:** Preserves all `300` training records and `165` validation records without dropping rows, works identically across `train-test`, `validation`, and `december`, and introduces zero target or validation leakage.

### B. `market_index` Chronological Imputation (`374` rows / `0.779%` in `train-test`; `249` rows / `2.075%` in `validation`)
- **Empirical Justification:** Within-day `market_index` standard deviation across `304` training days is tiny (`mean = 0.0249`, `min = 0.0205`, `max = 0.0295`), whereas the macro series swings sharply across seasons (`0.676` to `1.468` in `train-test`, dropping to `0.927` mean in `validation`) with strong day-of-week periodicity.
- **Selected Approach (`_causal_prior_day_market_impute`):**
  1. Preserve `market_index_missing` (`int8`).
  2. When `market_index` is present in the schema (`train-test` and `validation`), compute daily observed medians sorted chronologically and apply a **strictly causal prior-date shift (`shift(1).ffill()`)** so a missing value on date $t$ is imputed using the most recent strictly earlier date $< t$.
  3. If no earlier date exists in the input batch (e.g., on `2025-01-01` or single-row inference), fall back to the fitted training daily median strictly before $t$, `last_train_market_median_` for out-of-time dates, or `earliest_train_market_median_` (first training day's observed median) so **no future dates $> t$ ever influence historical imputation**.
- **Benchmark on Observed `train-test` Records:** Visualized in [02_market_imputation_comparison.png](phase2/02_market_imputation_comparison.png).

| Imputation Method | MAE | RMSE | Notes |
| :--- | ---: | ---: | :--- |
| **Causal Prior-Day Median (Selected)** | **0.05863** | **0.06817** | Strictly causal (`< t`); 2.4x lower MAE than global median |
| Causal 7-Day Rolling Median | 0.07025 | 0.08193 | Smooths out day-of-week cycle |
| Global Training Median (`1.0558`) | 0.14278 | 0.17051 | Fails to track seasonal regime shifts; leaks future months if fit on full train |

- **Limitations:** On a single missing row on `2025-01-01` (the very first date), no prior day exists, so the imputation falls back to the earliest day's observed median. Additionally, because `market_index` is absent from `december-chart-inputs.csv`, this imputation is **not** applied to December inputs (see Section 8).

---

## 4. Negative-Weight Investigation & Correction

Phase 1 identified `292` negative-weight rows (`0.61%`) in `train-test.csv` and `145` (`1.21%`) in `validation.csv`. Using `analyze_weight_distributions()` (visualized in [01_negative_weight_distribution.png](phase2/01_negative_weight_distribution.png)):

| Group (`train-test.csv`) | Count | Mean Weight (lbs) | Std Weight (lbs) | Median Weight (lbs) | P25 – P75 Weight (lbs) | Mean `posted_rate` (USD) | Median `posted_rate` (USD) |
| :--- | ---: | ---: | ---: | ---: | :---: | ---: | ---: |
| **Positive Weights (`> 0`)** | 47,408 | 31,415.36 | 7,994.90 | 31,493.5 | 25,922.0 – 37,063.0 | \$2,374.03 | \$2,031.44 |
| **Abs(Negative Weights) (`< 0`)** | 292 | 31,724.20 | 8,262.54 | 31,821.5 | 25,928.5 – 37,284.3 | \$2,389.79 | \$1,994.96 |
| **Missing Weights (`NaN`)** | 300 | — | — | — | — | \$2,350.67 | \$1,985.00 |

- **Conclusion:** Taking `abs(weight)` produces a nearly identical mean (`31,724` vs `31,415` lbs), standard deviation (`8,263` vs `7,995` lbs), IQR (`25.9k–37.3k` vs `25.9k–37.1k` lbs), range (`5,000–47,500` lbs), and `posted_rate` distribution (`$2,389.79` vs `$2,374.03`). The same pattern holds in `validation.csv` (`positive` mean `31,278.01` vs `|negative|` mean `31,681.82` lbs).
- **Implementation:** Raw `weight` is preserved untouched; `weight_was_negative` (`int8`) records the sign-flip anomaly, and `weight_clean = abs(weight)` (before missingness imputation) corrects the magnitude without discarding any records.

---

## 5. Feature Engineering Explanations

### A. Distance Features (`6` features)
- `distance_clean`: Finite positive miles (`>= 1e-6`, raw `distance` preserved untouched).
- `log_distance = log1p(distance_clean)`: Captures diminishing marginal rate per mile over `[70, 3440]` miles.
- `inverse_distance = 1 / distance_clean`: Captures fixed linehaul/accessorial overhead amortized per mile.
- `distance_squared = distance_clean ** 2`: Allows linear/additive models to represent quadratic curvature.
- `distance_per_weight = distance_clean / weight_clean` and `weight_per_distance = weight_clean / distance_clean`: Captures haul-length-to-load-density interactions, protected against zero division via `MIN_WEIGHT_LBS` and `MIN_DISTANCE_MILES`.

### B. Weight Features (`6` features)
- `weight_clean`, `weight_was_negative`, `weight_missing`.
- `log_weight = log1p(weight_clean)`: Smooths heavy-tail leverage.
- `weight_per_ton = weight_clean / 2000.0`: Expresses shipment load in short tons.
- `weight_at_max_cap = (weight_clean >= 47500).astype(int8)`: Flags legal truckload cap shipments (`1,204` rows in `train-test` with higher mean rate-per-mile of `$2.294/mi` vs `$2.214/mi` below `47,500` lbs).

### C. Geospatial Features (`17` features)
Using spherical Earth radius $R = 3958.8$ statute miles and coordinates (`pickup_lat_clean`, `pickup_lon_clean`, `delivery_lat_clean`, `delivery_lon_clean`):
- `haversine_distance`: Great-circle distance with $a = \sin^2(\Delta\phi/2) + \cos(\phi_1)\cos(\phi_2)\sin^2(\Delta\lambda/2)$ clamped to $[0, 1]$ before $2 R \arcsin(\sqrt{a})$ to prevent floating-point domain errors.
- `latitude_difference = delivery_lat - pickup_lat`, `longitude_difference = delivery_lon - pickup_lon`, plus `abs_latitude_difference` and `abs_longitude_difference`.
- `pickup_delivery_bearing`: Forward azimuth in $[0^\circ, 360^\circ)$ via `atan2`, accompanied by `bearing_sin` and `bearing_cos` to avoid wrap-around discontinuity at $0^\circ / 360^\circ$.
- **Circuity & Anomaly Handling:** Supplied `distance` has a `70.0`-mile minimum floor and occasional geocoding proximity anomalies (`New Orleans <-> Shreveport` Haversine `7.27` mi -> ratio `9.63x`; `Allentown <-> New York` in validation Haversine `0.89` mi -> ratio `78.50x`, impacting `22` rows in `train-test` and `16` rows in `validation`). Accordingly:
  - Raw `distance` is **never** replaced by `haversine_distance`.
  - `distance_to_haversine_ratio` divides by `max(haversine_distance, 1.0)` and clips to `[0.0, 10.0]` to bound extreme ratios.
  - `circuity_excess = distance_clean - haversine_distance` and `circuity_anomaly_flag` (`raw_ratio > 2.0`) preserve anomaly visibility cleanly.

### D. Temporal Features (`13` features)
Extracted identically across `train-test`, `validation`, and `december` from `date_dt`:
- `year`, `month`, `day`, `day_of_week` (`0=Mon`..`6=Sun`), `week_of_year` (ISO week), `is_weekend`, `day_of_month`, `day_of_year`, `is_midweek` (`Tue–Thu`).
- Cyclical harmonics `month_sin`, `month_cos`, `dow_sin`, `dow_cos` to preserve circular continuity.

### E. Market Features (`5` features)
- `market_index_clean`, `market_index_missing`, `quote_signal_clean`, `quote_signal_missing`, and `distance_x_market_index`.
- In `train-test` and `validation`, all 5 features are finite (`market_index_clean` causally imputed; `quote_signal` has `0` missing in raw data with training-median fallback if ever missing).
- In `december`, `market_index` and `quote_signal` are absent from the schema, so `market_index_missing = 1`, `quote_signal_missing = 1`, and `market_index_clean`, `quote_signal_clean`, and `distance_x_market_index` remain `NaN` rather than inventing values.

---

## 6. Categorical Encoding Strategy

`validation.csv` introduces `8` unseen cities affecting `725` pickup rows, `722` delivery rows, and `1,461` unseen `(pickup, delivery)` lanes (`12.17%`). To prevent unseen-category crashes and target leakage:
- `CategoricalFeatureEncoder` fits **strictly on training features without touching `posted_rate`** (zero target encoding).
- Computes normalized training frequencies (`pickup_freq`, `delivery_freq`, `lane_freq`) where unseen cities/lanes map cleanly to `0.0`, paired with explicit binary indicators (`pickup_is_known`, `delivery_is_known`, `lane_is_known`).
- Applies deterministic one-hot encoding for `equipment_clean` (`eq_dry_van`, `eq_flatbed`, `eq_reefer`, `eq_unknown`).

---

## 7. December Schema Compatibility

`december-chart-inputs.csv` contains `31` daily rows (`2025-12-01` to `2025-12-31`) for a fixed lane (`Lexington -> Fort Wayne`, `360` miles, `Dry Van`, `32,000` lbs) and lacks `load_id`, coordinates, `market_index`, and `quote_signal`.

1. **Coordinate Resolution:** Investigation of `train-test.csv` confirmed a deterministic 1-to-1 `(lat, lon)` coordinate pair for all `64` training cities, including `Lexington` (`36.99152, -84.99876`) and `Fort Wayne` (`41.31561, -85.36206`), matching `validation.csv` identically. `FreightPreprocessor` fits this lookup on training data only and resolves all `31` December rows (`coords_from_lookup = 1`, `coords_missing = 0`, `haversine_distance = 299.40` miles, circuity ratio `1.2024`).
2. **Fallback for Unresolvable Cities:** If an unseen city without coordinates appears in a December-schema input, `coords_missing` is set to `1` and coordinates/geospatial derivatives remain `NaN` without fabricating coordinates or crashing.
3. **No Market Fabrication:** `market_index` and `quote_signal` are never invented for December. `UNIVERSAL_MODEL_FEATURES` (`52` columns) defines the exact shared feature schema guaranteed finite across `train-test`, `validation`, and `december`, while `FULL_MODEL_FEATURES` (`57` columns) adds the `5` market features for models/paths where market signals are available.

---

## 8. Leakage Prevention Guarantees

- **Zero Target-Derived Inputs:** `TARGET_DERIVED_FORBIDDEN_COLS` (`posted_rate`, `rate_per_mile`, `predicted_rate`, `log_posted_rate`, `log_rate_per_mile`) are explicitly blocked in `select_feature_matrix()`. Verified by mutating `posted_rate` in `train-test.csv` and confirming bit-for-bit identical transformed validation features.
- **Fit/Transform Separation:** `FreightFeaturePipeline.fit()` operates strictly on the training partition; `validation.csv` and `december-chart-inputs.csv` never influence medians, coordinate lookups, or category frequencies.
- **Causal Imputation:** Chronological `market_index` imputation on day $t$ depends exclusively on observed dates $< t$ (verified by mutating future dates and asserting historical outputs remain unchanged).
- **Chronological Evaluation Integrity:** No random row shuffling or cross-time aggregations are performed inside preprocessing.

---

## 9. Target Formulation Comparison (No Modeling Performed)

Observed across `train-test.csv` (`n = 48,000`), visualized in [03_target_formulation_comparison.png](phase2/03_target_formulation_comparison.png):

| Metric / Property | Approach A: `posted_rate` (USD) | Approach B: `rate_per_mile = posted_rate / distance` | `log1p(posted_rate)` (Reference) |
| :--- | ---: | ---: | ---: |
| Mean / Median | \$2,373.98 / \$2,030.76 | \$2.2153/mi / \$2.1453/mi | 7.5732 / 7.6167 |
| Standard Deviation | \$1,486.49 | \$0.5839/mi | 0.6665 |
| Skewness / Excess Kurtosis | 1.9024 / 13.2834 | 8.7203 / 113.6885 | -0.4889 / 0.1369 |
| Shortest vs Longest Distance Decile Std | \$240.98 -> \$1,192.04 (**4.95x growth**) | \$0.7506/mi -> \$0.4195/mi (**bounded/decreasing**) | — |

### Approach A: Predict `posted_rate` Directly
- **Advantages:** Optimizes the exact evaluation target scale (USD); aligns naturally with standard RMSE/MAE in dollar terms without re-weighting errors by distance.
- **Disadvantages:** Strong heteroskedasticity (`std` grows ~`5x` from shortest to longest distance decile), causing squared-error losses to be dominated by long-haul variance; tree models must learn linear `distance` scaling across `[70, 3440]` miles and can struggle to extrapolate linearly if distance shifts.

### Approach B: Predict `rate_per_mile` and Reconstruct `pred_rpm * distance`
- **Advantages:** Eliminates primary linear distance scaling and dramatically stabilizes target dispersion across hauls (`$0.42–$0.75/mi`); exposes clean economic relationships (economies-of-scale taper from `$2.65/mi` median on short hauls to `$1.89/mi` on long hauls, and positive correlation with `weight`, `market_index`, and `quote_signal`); generalizes smoothly across distances.
- **Disadvantages & Limitations:** Higher raw skewness (`8.72`) and kurtosis (`113.69`) due to short-haul rate-per-mile spikes (`~0.66%` high-RPM loads); unweighted MSE on `rate_per_mile` penalizes a `$0.10/mi` error equally on a `70`-mile load (`$7` USD error) and a `3,000`-mile load (`$300` USD error), unless distance sample weighting or robust losses (Huber/MAE) are evaluated during Phase 3.

---

## 10. Known Limitations & Recommendations for Phase 3

### Known Limitations
1. **Market Features Unavailable in December:** Because `december-chart-inputs.csv` omits `market_index` and `quote_signal`, a single model trained exclusively on `FULL_MODEL_FEATURES` would face `100%` missing market inputs on December inference unless it handles NaNs natively, uses `UNIVERSAL_MODEL_FEATURES` (`52` columns), or uses a dedicated December-compatible fallback path.
2. **Unseen Cities Lack Historical Coordinate Lookup Without Input Coords:** In `validation.csv`, unseen cities (`Allentown`, `Charlotte`, etc.) include `pickup_lat/lon` and `delivery_lat/lon`, so geospatial features are `100%` populated. If a future December-style schema input omitted coordinates for an unseen city, `coords_missing` would equal `1`.
3. **Geocoding/Floor Circuity Anomalies:** `distance_to_haversine_ratio` is clipped at `10.0` to handle synthetic/floor distance pairs (`Allentown <-> New York`, `New Orleans <-> Shreveport`), which still leave `circuity_anomaly_flag = 1`.
4. **Extreme Rate-per-Mile Tail (`~1.36%`):** Phase 1 confirmed `317` high-RPM (`>= $5/mi`) and `335` low-RPM (`< $1.20/mi`) loads indistinguishable by observed features; preprocessing retains them intentionally.

### Recommendations for Phase 3 (Modeling & Validation)
1. **Validation Design:** Use chronological holdout (e.g., Jan–Aug train, Sep–Oct validation) + expanding-window temporal CV + an unseen-city group holdout fold mirroring the `12.06%` unseen-city shift in `validation.csv`.
2. **Dual-Schema / Fallback Strategy for December:** Train and benchmark models using `UNIVERSAL_MODEL_FEATURES` (`52` features, zero NaNs on all 3 datasets, ideal for `december-chart-inputs.csv`) alongside `FULL_MODEL_FEATURES` (`57` features) to quantify the exact validation lift from `market_index` and `quote_signal` without fabricating December inputs.
3. **Target & Loss Benchmarking:** Compare Approach A (`posted_rate`), Approach B (`rate_per_mile` with optional `distance` sample weighting), and `log1p(posted_rate)` under RMSE, MAE, and Huber objectives on the chronological validation split.
4. **Zero-Leakage CV Rule:** Always instantiate and `.fit()` a fresh `FreightFeaturePipeline()` inside each training fold before transforming that fold's validation split.
