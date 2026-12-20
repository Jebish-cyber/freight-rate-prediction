# Phase 5: Final Model Refit, Prediction Generation & Official Scoring Report

**Project:** Spotter Machine Learning Engineer Assessment – Freight Rate Prediction  
**Phase:** Phase 5 – Final Model Refit, Prediction Generation & Official Scoring  
**Prediction Timestamp (UTC):** `2026-12-17T17:35:38.500618+00:00`  
**Random Seed:** `42`

---

## 1. Selected Models & Validated Configurations

No Phase 4 validated model architectures or hyperparameters were altered. Both models preserve their exact Phase 4 configurations and feature schemas:

### Path B — Validation Predictions (`validation.csv`, 57 Full Features)
- **Model Name:** `oof_weighted_ensemble`
- **Architecture:** `WeightedUSDEnsemble` (`0.65 * gbdt_huber_d4_120 + 0.35 * ridge_alpha_100`)
- **Feature Schema:** `FULL_MODEL_FEATURES` (`57` features: 52 universal + `market_index_clean`, `market_index_missing`, `quote_signal_clean`, `quote_signal_missing`, `distance_x_market_index`)
- **Target Formulation:** `ensemble_usd` (each active component trained directly on `posted_rate` USD)
- **Validated Component Hyperparameters:**
  - `gbdt_huber_d4_120` (`weight = 0.65`): `GradientBoostedTreesRegressor(n_estimators=120, learning_rate=0.07, max_depth=4, min_samples_leaf=20, reg_lambda=10.0, subsample=0.85, colsample_bytree=0.75, n_bins=128, loss="huber", random_state=42)`
  - `ridge_alpha_100` (`weight = 0.35`): `RidgeRegressionBaseline(alpha=100.0)`
  - `rf_phase3_baseline` (`weight = 0.00`, inactive)
- **Phase 4 Benchmark Reference (Pre-Refit, Jan–Aug → Sep–Oct Holdout):** `CV RMSE = $612.28`, `Holdout RMSE = $639.62`, `Holdout MAE = $145.29`, `Holdout Huber = 34,619.63`, `MedianAE = $60.56`, `R² = 0.8243`
- **Saved Artifacts:**
  - [full_final_model.pkl](../models/full_final_model.pkl)
  - [full_final_model.meta.json](../models/full_final_model.meta.json)

### Path A — December Chart Predictions (`december-chart-inputs.csv`, 52 Universal Features)
- **Model Name:** `gbdt_huber_d6_120`
- **Architecture:** `GradientBoostedTreesRegressor` (pure-NumPy histogram GBDT with Huber loss)
- **Feature Schema:** `UNIVERSAL_MODEL_FEATURES` (`52` features: distance, weight, geospatial/circuity, temporal, and target-free categorical encodings; zero market/quote features)
- **Target Formulation:** `direct` (`posted_rate` USD)
- **Validated Hyperparameters:** `n_estimators=120, learning_rate=0.06, max_depth=6, min_samples_leaf=20, reg_lambda=15.0, subsample=0.8, colsample_bytree=0.65, n_bins=128, loss="huber", random_state=42`
- **Phase 4 Benchmark Reference (Pre-Refit, Jan–Aug → Sep–Oct Holdout):** `CV RMSE = $619.10`, `Holdout RMSE = $647.13`, `Holdout MAE = $183.29`, `Holdout Huber = 39,987.94`, `MedianAE = $100.29`, `R² = 0.8202`
- **Saved Artifacts:**
  - [universal_final_model.pkl](../models/universal_final_model.pkl)
  - [universal_final_model.meta.json](../models/universal_final_model.meta.json)

---

## 2. Training & Refitting Procedure

Executed via [generate_predictions.py](../src/generate_predictions.py) (`--refit`):

1. **Complete Development Dataset:** Loaded all **48,000** labelled rows (`2025-01-01` to `2025-10-31`) from `train-test.csv` read-only and verified deterministic chronological sorting via `sort_chronologically`.
2. **Leakage-Free Preprocessing Fit (`1.56s`):** Fitted `FreightFeaturePipeline` strictly on the 48,000 training rows without touching any target (`posted_rate`) or validation/December values:
   - Negative `weight` sign-flip correction (`abs()`) with explicit `weight_was_negative` and `weight_missing` flags; equipment-aware training median imputation (`global_weight_median_lbs = 31,496.0`).
   - Strictly causal prior-day median imputation for `market_index` (`last_train_market_median = 0.9888` as of `train_max_date = 2025-10-31`); missingness preserved (`*_missing = 1`, cleaned value `NaN`) when `market_index` or `quote_signal` is absent in December inputs—no market values are fabricated.
   - Deterministic training city coordinate lookup (`64` cities) resolving `31/31` December rows (`coords_from_lookup = 31`, `coords_missing = 0`).
   - Target-free known-vocabulary and frequency categorical encodings (`pickup=64`, `delivery=64`, `lane=4,014`).
3. **Final Model Refitting:**
   - Refitted Path B `oof_weighted_ensemble` (`22.50s`) on the `(48000, 57)` training matrix.
   - Refitted Path A `gbdt_huber_d6_120` (`32.71s`) on the `(48000, 52)` training matrix.
4. **Artifact Serialization:** Saved both `ModelBundle` objects and full metadata (architecture, config, ordered feature names, training size `48,000`, target formulation, preprocessing config, prediction timestamp, random seed `42`, and limitations) under `models/`.

---

## 3. Output File Schemas & Row Counts

| Deliverable | Path | Rows | Exact Columns (in order) | Alignment & Integrity Checks |
| :--- | :--- | :---: | :--- | :--- |
| **Validation Predictions** | [validation_predictions.csv](../validation_predictions.csv) | `12,000` | `load_id,predicted_rate` | Exact `load_id` & order match (`TE-000001`..`TE-012000`) to `validation.csv` and template; finite; all `> 0`; `0` raw non-positive predictions |
| **December Predictions** | [december_predictions.csv](../december_predictions.csv) | `31` | `pickup,delivery,distance,equipment,weight,date,predicted_rate` | Preserves all raw inputs & row order from `december-chart-inputs.csv`; covers `2025-12-01`..`2025-12-31`; finite; all `> 0`; `0` raw non-positive predictions |
| **Summary JSON** | [phase5_prediction_summary.json](../outputs/phase5_prediction_summary.json) | — | JSON | Full metadata, distribution stats, equipment breakdown, and daily December predictions |

Original CSV files under `data/` (`train-test.csv`, `validation.csv`, `validation-predictions-template.csv`, `december-chart-inputs.csv`) and [score.py](../score.py) were never modified.

---

## 4. Prediction Distribution Summaries

### A. Validation Predictions (`n = 12,000`, Nov–Dec 2025)
- **Overall (`predicted_rate`, USD):**
  - `min`: **\$282.02** | `p05`: **\$652.93** | `p25`: **\$1,328.31** | `median`: **\$2,106.34** | `mean`: **\$2,424.07** | `p75`: **\$3,466.43** | `p95`: **\$5,023.51** | `max`: **\$6,255.22** | `std`: **\$1,364.13**
  - Raw non-positive count: `0`
- **By Equipment Type:**
  - `Dry Van` (`n = 6,780`): `median = $2,069.30`, `mean = $2,380.97`, range `[$282.02, $6,210.50]`
  - `Flatbed` (`n = 2,169`): `median = $2,120.82`, `mean = $2,440.50`, range `[$376.91, $6,240.79]`
  - `Reefer` (`n = 3,051`): `median = $2,172.63`, `mean = $2,508.16`, range `[$415.36, $6,255.22]`
- **Unseen Geography Coverage:** `725` rows with unseen pickup, `722` rows with unseen delivery, `1,461` rows with unseen lane (handled cleanly via `is_known = 0`, `freq = 0.0`, and observed coordinates).

### B. December Chart Predictions (`n = 31`, Dec 1–31, 2025 — `Lexington -> Fort Wayne`, 360 mi, Dry Van, 32,000 lb)
- **Overall (`predicted_rate`, USD):**
  - `min`: **\$902.82** (`2025-12-30`) | `p25`: **\$908.32** | `median`: **\$908.58** | `mean`: **\$909.37** | `p75`: **\$912.15** | `max`: **\$912.21** (`2025-12-18`–`2025-12-21`, `2025-12-25`–`2025-12-28`) | `std`: **\$2.76**
  - Weekday mean: **\$909.02** | Weekend mean: **\$910.39**
  - Raw non-positive count: `0`
- **Historical Lane Sanity Check (`train-test.csv` Jan–Oct `Lexington -> Fort Wayne`, Dry Van, `n = 21`):**
  - Historical `mean = $823.31`, `median = $807.89`, `p75 = $849.17`, `p95 = $896.63`, `max = $934.37`. December predictions (`$902.82`–`$912.21`) sit smoothly within the upper Q4 seasonal range observed in historical data.

---

## 5. Official Scorer Results & Generated Chart

Executed exact scorer command:
```powershell
.venv\Scripts\python.exe score.py --predictions validation_predictions.csv --december-predictions december_predictions.csv
```

**Scorer Output:**
- `Validated 12,000 final predictions.`
- `Validated 31 fixed December predictions.`
- `Created chart: scorer_results\candidate_december.png`
- `Final validation metrics are calculated by Spotter after submission.`

**Generated Chart Location:** [candidate_december.png](../scorer_results/candidate_december.png)

*(Note: `score.py` validates output schemas, ID alignment, date coverage, finite/positive constraints, and generates `candidate_december.png`; it does not compute validation accuracy, which is evaluated by Spotter after submission.)*

---

## 6. Known Limitations

1. **Irreducible Outlier Floor:** Approximately `1.36%` of historical loads exhibit extreme rates per mile (`>= $5/mi` or `< $1.20/mi`), imposing a `~$635–$645` RMSE floor without unobserved dispatch or accessorial features.
2. **December Macro Blindness (Path A):** Because `december-chart-inputs.csv` omits `market_index` and `quote_signal` and values are never fabricated, the 52-feature December model relies on calendar/cyclical seasonal patterns learned from `Jan–Oct 2025` rather than live December spot-market tightness.
3. **Pure-NumPy GBDT Implementation:** Uses fixed quantile bin edges computed once at fit time and first-order Huber gradient clipping with unit hessian weight.

---

## 7. Reproduction Instructions

1. **Reproduce both prediction files from saved model artifacts (`models/`):**
   ```powershell
   .venv\Scripts\python.exe src/generate_predictions.py
   ```
2. **Refit both models from scratch on `data/train-test.csv` (48,000 rows) and generate predictions:**
   ```powershell
   .venv\Scripts\python.exe -m src.generate_predictions --refit
   ```
3. **Run official format scorer & generate December chart:**
   ```powershell
   .venv\Scripts\python.exe score.py --predictions validation_predictions.csv --december-predictions december_predictions.csv
   ```
4. **Run the complete automated test suite:**
   ```powershell
   .venv\Scripts\python.exe -m unittest discover -s tests -v
   ```
