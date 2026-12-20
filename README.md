# Freight Rate Prediction (Spotter ML Engineer Assessment)

## 1. Project Title & Problem Statement

**Freight Rate Prediction** is an end-to-end, leakage-free machine learning pipeline that predicts spot truckload freight rates (`posted_rate` in USD) across U.S. shipping lanes using shipment attributes, geospatial coordinates, calendar seasonality, and market tightness signals.

The task requires predicting freight rates for:
1. **12,000 unseen validation shipments** (`data/validation.csv`, spanning November–December 2025) delivered in `validation_predictions.csv` (`load_id,predicted_rate`).
2. **31 fixed-lane daily shipments** across December 1–31, 2025 (`data/december-chart-inputs.csv`, `Lexington -> Fort Wayne`, `360` miles, `Dry Van`, `32,000` lbs) delivered in `december_predictions.csv` and visualized by the official scorer (`score.py`) in `scorer_results/candidate_december.png`.

---

## 2. Business Objective

Accurate spot-market freight rate pricing helps freight brokers, shippers, and carrier networks price loads competitively, protect margins during seasonal demand swings, and generalize reliably to newly onboarded lanes and cities without relying on fragile manual heuristics or leaked future market data.

---

## 3. Dataset Description, Availability & Local Setup

> **Dataset Availability Notice:** The original Spotter assessment datasets under `data/` and the assessment instructions PDF are **not included in this public repository**. Predictions **cannot** be regenerated (and the `tests/` suite cannot be executed) unless an authorized reviewer supplies the original input CSV files locally under `data/`.

Expected local directory structure and filenames (all CSVs are read-only inputs and must remain unmodified):

```text
data/
├── train-test.csv                      # (or train_test.csv)
├── validation.csv
├── validation-predictions-template.csv # (or validation_predictions_template.csv)
└── december-chart-inputs.csv           # (or december_chart_inputs.csv)
```

| Dataset | Rows | Columns | Date Coverage | Schema Notes |
| :--- | ---: | ---: | :--- | :--- |
| `data/train-test.csv` | `48,000` | `14` | `2025-01-01` to `2025-10-31` (`304` days) | Labelled development data (`posted_rate` target, `TR-000001`–`TR-048000`) |
| `data/validation.csv` | `12,000` | `13` | `2025-11-01` to `2025-12-31` (`61` days) | Unlabelled evaluation loads (`TE-000001`–`TE-012000`; `8` unseen cities) |
| `data/validation-predictions-template.csv` | `12,000` | `2` | — | Output ID template (`load_id,predicted_rate`) matching `validation.csv` order |
| `data/december-chart-inputs.csv` | `31` | `7` | `2025-12-01` to `2025-12-31` (`31` days) | Fixed lane inputs only; omits coordinates, `load_id`, `market_index`, `quote_signal` |

*(Note: `src/config.py` resolves both hyphenated and underscored dataset filenames seamlessly.)*

---

## 4. Exploratory Data Analysis Findings

EDA on `data/train-test.csv` (`48,000` rows) revealed the following key characteristics:

- **Target Distribution (`posted_rate`):** Mean `$2,373.98`, median `$2,030.76`, std `$1,486.49`, range `$57.22` to `$25,533.00`, right-skewed (`skewness = 1.9024`, `excess kurtosis = 13.2834`). Normalized by distance, `rate_per_mile` has mean `$2.22/mi`, median `$2.15/mi`, and std `$0.58/mi`.
- **Primary Driver (`distance`):** Strongly correlated with `posted_rate` (Pearson `r = +0.9085`, Spearman `ρ = +0.9760`), with nonlinear economies of scale—median `rate_per_mile` tapers from `$2.65/mi` in the shortest distance decile (`70–328` mi) to `$1.89/mi` above `2,216` mi.
- **Equipment Pricing Premiums:** `Dry Van` (`56.67%` of dev rows, median `$2.05/mi`), `Flatbed` (`18.24%`, median `$2.22/mi`, `+8.5%`), and `Reefer` (`25.09%`, median `$2.31/mi`, `+13.0%`).
- **Temporal & Market Regime Shift:** `market_index` follows a pronounced seasonal curve (`0.927` Jan → `1.301` May peak → `0.893` Sep → `0.958` Oct in dev) and shifts lower in `validation.csv` (`mean = 0.927`, `std = 0.074` vs dev `mean = 1.083`, `std = 0.168`), alongside higher daily volume (`196.7` vs `157.9` loads/day) and mid-week rate premiums (Wed–Thu `$2.25/mi` vs Sun–Mon `$2.19/mi`).
- **Quote Signal Heteroskedasticity:** Raw `quote_signal` dispersion is `3.2x` wider on short hauls (`distance <= 476` mi), creating an apparent inverted-U with `posted_rate` that largely disappears after controlling for `distance`.
- **Extreme Rate-per-Mile Tail (`~1.36%`):** `317` loads (`0.66%`) have `rpm >= $5.00/mi` (up to `$14.13/mi`) and `335` loads (`0.70%`) have `rpm < $1.20/mi` (down to `$0.33/mi`), evenly spread across months and indistinguishable by observed features—motivating Huber-loss training (`δ = $500`) rather than outlier deletion.

---

## 5. Data-Quality Issues & Handling Decisions

| Issue | Observed Scope | Handling Decision (`src/preprocessing.py`) |
| :--- | :--- | :--- |
| **Negative `weight` values** | `292` rows (`0.61%`) in dev; `145` rows (`1.21%`) in val | Verified `abs(negative)` matches positive weight & rate distributions (`31,724` vs `31,415` lbs mean). Preserved raw `weight`, added binary `weight_was_negative` flag, applied `abs()`. |
| **Missing `weight`** | `300` rows (`0.625%`) in dev; `165` rows (`1.375%`) in val | Added `weight_missing` flag; imputed using **equipment-aware training median** (`Dry Van` `31,442.5`, `Flatbed` `31,525.0`, `Reefer` `31,576.5` lbs) with global median fallback. |
| **Missing `market_index`** | `374` rows (`0.779%`) in dev; `249` rows (`2.075%`) in val | Added `market_index_missing` flag; imputed via **strictly causal prior-day median (`< t`)** (`MAE 0.0586` vs `0.1428` global median), never leaking future dates. |
| **Unseen cities & lanes** | `8` unseen cities in `validation.csv` (`1,447` unseen-city rows; `1,461` unseen lanes / `12.17%`) | Target-free frequency & known-vocabulary flags (`*_is_known = 0`, `*_freq = 0.0`) + continuous coordinate/Haversine features; zero target encoding. |
| **Geocoding / circuity anomalies** | `22` dev rows (`New Orleans <-> Shreveport` `7.27` mi Haversine vs `70` mi); `16` val rows (`Allentown <-> New York` `0.89` mi Haversine vs `70` mi) | Never replaced supplied `distance`; floored Haversine denominator at `1.0` mi, clipped `distance_to_haversine_ratio` at `10.0`, added `circuity_anomaly_flag`. |
| **December schema gap** | `december-chart-inputs.csv` lacks coordinates, `market_index`, `quote_signal` | Resolved `Lexington` & `Fort Wayne` coordinates via deterministic training-only lookup (`31/31` rows); preserved `market_index`/`quote_signal` as absent (`NaN`) for Path A (`52` features) without fabrication. |

---

## 6. Feature Engineering Methodology

Implemented in `src/feature_engineering.py` (`FreightFeaturePipeline`), producing two strictly ordered, leakage-free feature schemas (`src/config.py`):

- **`UNIVERSAL_MODEL_FEATURES` (`52` features — guaranteed finite across dev, validation, and December):**
  - **Distance (`6`):** `distance_clean`, `log_distance`, `inverse_distance`, `distance_squared`, `distance_per_weight`, `weight_per_distance`.
  - **Weight (`6`):** `weight_clean`, `weight_missing`, `weight_was_negative`, `log_weight`, `weight_per_ton`, `weight_at_max_cap` (`>= 47,500` lbs).
  - **Geospatial (`17`):** cleaned lat/lon, `coords_missing`, `coords_from_lookup`, `haversine_distance`, lat/lon signed & absolute deltas, `pickup_delivery_bearing`, `bearing_sin`, `bearing_cos`, `distance_to_haversine_ratio`, `circuity_excess`, `circuity_anomaly_flag`.
  - **Temporal (`13`):** `year`, `month`, `day`, `day_of_week`, `week_of_year`, `is_weekend`, `day_of_month`, `day_of_year`, `is_midweek`, `month_sin`, `month_cos`, `dow_sin`, `dow_cos`.
  - **Categorical (`10`):** `pickup_is_known`, `delivery_is_known`, `lane_is_known`, `pickup_freq`, `delivery_freq`, `lane_freq`, `eq_dry_van`, `eq_flatbed`, `eq_reefer`, `eq_unknown`.
- **`FULL_MODEL_FEATURES` (`57` features — adds `5` market features for `train-test` & `validation`):**
  - **Market (`5`):** `market_index_clean`, `market_index_missing`, `quote_signal_clean`, `quote_signal_missing`, `distance_x_market_index`.

---

## 7. Validation Strategy & Leakage Prevention

Implemented in `src/validation.py` without random row shuffling:

1. **Primary Chronological Holdout:** Train `2025-01-01`–`2025-08-31` (`38,477` rows, `80.16%`) → Holdout `2025-09-01`–`2025-10-31` (`9,523` rows, `19.84%`), mirroring the 2-month out-of-time horizon of `validation.csv`. **Kept strictly untouched during all Phase 4 tuning and ensemble selection.**
2. **Expanding-Window CV (`4` Folds, Folds 1–3 used for Phase 4 tuning):**
   - Fold 1: `Jan–Feb` (`9,255`) → `Mar–Apr` (`9,855`)
   - Fold 2: `Jan–Apr` (`19,110`) → `May–Jun` (`9,696`)
   - Fold 3: `Jan–Jun` (`28,806`) → `Jul–Aug` (`9,671`)
   - Fold 4 (final holdout): `Jan–Aug` (`38,477`) → `Sep–Oct` (`9,523`)
3. **Chronological Unseen-City Holdout:** Train on `Jan–Aug` across `56` cities (`28,431` rows) → Evaluate on `Sep–Oct` loads touching `8` held-out cities (`2,516` rows, `100%` unseen city/lane) vs same-period seen-city baseline (`7,007` rows).
4. **Leakage Guarantees:** Fresh `FreightFeaturePipeline` fitted inside each fold on training rows only; `TARGET_DERIVED_FORBIDDEN_COLS` blocked from feature matrices; strictly causal `< t` `market_index` imputation; all verified by automated unit tests (`tests/`).

---

## 8. Baseline & Advanced Model Comparisons

Because Windows Application Control blocked compiled third-party `.pyd` extensions in this environment, all models run deterministically in pure NumPy on the official `requirements.txt` stack (`numpy`, `pandas`, `matplotlib`).

### Phase 3 Baselines vs Phase 4 Optimized Models (`Sep–Oct` Holdout, `n = 9,523`, Trained on `Jan–Aug`)

| Path | Phase / Candidate | Target | Holdout RMSE | Holdout MAE | Huber ($\delta=500$) | MedianAE | $R^2$ | Bias | Unseen-City RMSE / MAE |
| :---: | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| **52** | `dummy_mean` (Phase 3) | `direct` | \$1,526.23 | \$1,178.80 | 474,270.2 | \$1,072.80 | -0.0002 | -\$23.04 | — |
| **52** | `ridge` ($\alpha=1.0$, Phase 3) | `direct` | \$675.28 | \$248.51 | 51,278.6 | \$189.69 | 0.8042 | -\$221.61 | — |
| **52** | `rf_phase3_baseline` (Phase 3 Best 52) | `log1p` | \$649.15 | \$198.80 | 44,130.7 | \$110.73 | 0.8191 | +\$19.77 | \$684.08 / \$217.86 |
| **52** | `ridge_alpha_100` (Phase 4) | `direct` | \$672.20 | \$239.17 | 49,382.6 | \$178.90 | 0.8060 | -\$211.02 | \$699.37 / \$233.93 |
| **52** | `ridge_plus_gbdt_huber` (Phase 4) | `direct` | \$685.69 | \$278.12 | 57,314.5 | \$222.95 | 0.7981 | -\$253.22 | \$712.99 / \$278.15 |
| **52** | **`gbdt_huber_d6_120` (Phase 4 Selected Path A)** | **`direct`** | **\$647.13** | **\$183.29** | **39,987.9** | **\$100.29** | **0.8202** | **-\$28.55** | **\$682.71 / \$188.60** |
| **57** | `ridge` ($\alpha=1.0$, Phase 3 Best 57) | `rate_per_mile` | \$640.22 | \$129.76 | 31,762.2 | \$55.33 | 0.8240 | -\$98.56 | — |
| **57** | `gbdt_huber_d4_120` (Phase 4) | `direct` | \$644.55 | \$183.66 | 39,584.0 | \$104.75 | 0.8216 | -\$2.47 | \$676.60 / \$190.16 |
| **57** | `rf_phase3_baseline` (Phase 4) | `log1p` | \$646.56 | \$181.91 | 40,682.0 | \$97.20 | 0.8205 | -\$21.26 | \$680.01 / \$197.61 |
| **57** | `ridge_alpha_100` (Phase 4) | `direct` | \$646.95 | \$153.90 | 35,785.7 | \$74.67 | 0.8203 | -\$104.46 | \$679.31 / \$160.24 |
| **57** | **`oof_weighted_ensemble` (Phase 4 Selected Path B)** | **`ensemble_usd`** | **\$639.62** | **\$145.29** | **34,619.6** | **\$60.56** | **0.8243** | **-\$38.17** | **\$672.22 / \$154.07** |

---

## 9. Final Model Selection Rationale

- **Path B — Validation Predictions (`oof_weighted_ensemble`, 57 features):** Convex blend `0.65 * gbdt_huber_d4_120 + 0.35 * ridge_alpha_100` (weights selected strictly on Folds 1–3 OOF CV: `CV RMSE = $612.28`, `CV Huber = 38,219.3`). Combining Huber-loss GBDT's nonlinear distance/equipment interactions with Ridge's smooth linear response to `market_index` achieves the best overall Sep–Oct holdout (`RMSE = $639.62`, `MAE = $145.29`, `MedianAE = $60.56`, `R² = 0.8243`, `0` raw non-positive predictions) and strongest unseen-city generalization (`RMSE = $672.22`, `MAE = $154.07`).
- **Path A — December Chart Predictions (`gbdt_huber_d6_120`, 52 universal features):** Selected over the 52-feature OOF ensemble because without `market_index`, linear Ridge components extrapolated calendar terms negatively (`Bias = -$253.22` for `ridge_plus_gbdt_huber`), failing the multi-criteria holdout gate (`$651.15` vs `$649.15` fallback). `gbdt_huber_d6_120` improved on the Phase 3 baseline across every metric (`-$2.02` RMSE, `-$15.51` MAE, `-9.4%` Huber loss, `-$29.26` unseen-city MAE, `0` non-positive predictions) without fabricating unavailable December market signals.
- **Phase 5 Final Refit:** Both selected configurations were refitted on all **48,000** labelled rows (`Jan–Oct 2025`, `random_seed = 42`) and saved under `models/`.

---

## 10. Prediction Generation Instructions

> **Prerequisite:** Regenerating predictions requires the original assessment CSV files placed locally under `data/` (see Section 3). They are excluded from this repository, so prediction files cannot be regenerated without supplying those original input datasets first.

### Reproduce from Saved Model Artifacts (`models/`)

Once an authorized reviewer has placed the original CSVs under `data/`:

```powershell
.venv\Scripts\python.exe src/generate_predictions.py
```

*(Also runnable as `.venv\Scripts\python.exe -m src.generate_predictions`.)*

This loads `models/full_final_model.pkl` and `models/universal_final_model.pkl`, reads the locally provided files in `data/`, and regenerates:
- `validation_predictions.csv` (`12,000` rows: `load_id,predicted_rate`)
- `december_predictions.csv` (`31` rows: `pickup,delivery,distance,equipment,weight,date,predicted_rate`)
- `outputs/phase5_prediction_summary.json`

### Refit from Scratch on All 48,000 Training Rows

With `data/train-test.csv` and the other input datasets present locally:

```powershell
.venv\Scripts\python.exe -m src.generate_predictions --refit
```

---

## 11. Official Scoring & Test Verification Instructions

Run the official scorer to validate output schemas, ID alignment, December date coverage, finite/positive constraints, and generate `scorer_results/candidate_december.png`:

```powershell
.venv\Scripts\python.exe score.py --predictions validation_predictions.csv --december-predictions december_predictions.csv
```

*(Note: `score.py` validates the committed prediction CSVs directly without requiring `data/` and generates `scorer_results/candidate_december.png`; final validation accuracy is evaluated by Spotter after submission.)*

Run the full automated unit and integration test suite (`30` tests across Phases 2–5 — **requires** the original CSV datasets placed locally under `data/`):

```powershell
.venv\Scripts\python.exe -m unittest discover -s tests -v
```

---

## 12. Project Folder Structure

```text
.
├── data/                                   # NOT in repo — provide locally (read-only)
│   ├── train-test.csv                      # 48,000 labelled dev loads (Jan-Oct 2025)
│   ├── validation.csv                      # 12,000 evaluation loads (Nov-Dec 2025)
│   ├── validation-predictions-template.csv # Required ID order template
│   └── december-chart-inputs.csv           # 31 fixed-lane December inputs
├── models/
│   ├── full_final_model.pkl                # Phase 5 refitted Path B 57-feature ensemble
│   ├── full_final_model.meta.json          # Full schema, config, preprocessing & audit metadata
│   ├── universal_final_model.pkl           # Phase 5 refitted Path A 52-feature Huber GBDT
│   └── universal_final_model.meta.json     # Full schema, config, preprocessing & audit metadata
├── outputs/
│   ├── phase2_verification_summary.json    # Feature schema & missingness verification
│   ├── phase3_metrics.json                 # Phase 3 chronological holdout & CV metrics
│   ├── phase4_model_metrics.json           # Phase 4 CV optimization & holdout metrics
│   ├── phase5_prediction_summary.json      # Phase 5 refit & prediction distribution summary
│   └── phase6_submission_summary.json      # Phase 6 submission audit summary
├── reports/
│   ├── eda/                                # Phase 1 EDA diagnostic plots (10 PNGs)
│   ├── phase2/                             # Phase 2 preprocessing diagnostic plots (3 PNGs)
│   ├── phase3/                             # Phase 3 validation diagnostic plots (6 PNGs)
│   ├── phase4/                             # Phase 4 model comparison plots (4 PNGs)
│   ├── freight_rate_prediction_report.pdf  # Final technical PDF report (with December chart)
│   └── phase*_report.md                    # Phase-by-phase engineering & audit reports
├── scorer_results/
│   └── candidate_december.png              # Official December 2025 prediction chart
├── src/
│   ├── config.py                           # Paths, schema contracts, feature definitions
│   ├── eda.py                              # Exploratory data analysis & chart generator
│   ├── preprocessing.py                    # Leakage-free cleaning, imputation & city lookup
│   ├── feature_engineering.py              # Modular 52/57 feature builders & FreightFeaturePipeline
│   ├── validation.py                       # Chronological, expanding-window & unseen-city splits
│   ├── evaluation.py                       # USD/Huber/segmented metrics & Phase 3 charts
│   ├── baseline_models.py                  # Pure-NumPy Dummy, Ridge & Random Forest baselines
│   ├── advanced_models.py                  # Pure-NumPy GBDT, Ridge+GBDT, Ensemble & ModelBundle
│   ├── model_optimization.py               # Folds 1-3 CV screening, tuning & OOF blending
│   ├── model_comparison.py                 # Unbiased holdout evaluation & bundle saving
│   └── generate_predictions.py             # Phase 5 refit & reproducible inference CLI
├── tests/
│   ├── test_phase2_pipeline.py             # Preprocessing, schema & leakage tests
│   ├── test_phase3_validation.py           # Chronological split & baseline tests
│   ├── test_phase4_models.py               # GBDT, ensemble & serialization tests
│   └── test_phase5_predictions.py          # Final artifact, CSV & reproducibility tests
├── december_predictions.csv                # Completed 31-row December prediction file
├── validation_predictions.csv              # Completed 12,000-row validation predictions
├── requirements.txt                        # Official Python dependencies
├── score.py                                # Official format validator & chart generator
└── README.md
```

---

## 13. Dependencies & Setup Instructions

Requirements (`requirements.txt`):
- `matplotlib>=3.8,<4`
- `numpy>=1.26,<3`
- `pandas>=2.0,<3`

Setup:

```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
```

---

## 14. Limitations & Future Improvements

1. **Irreducible Outlier Floor:** The `~1.36%` extreme rate-per-mile loads (`>= $5/mi` or `< $1.20/mi`) lack distinguishing observed features, imposing a `~$635–$645` RMSE floor unless accessorial, urgency/team-driver, or equipment-sub-type signals are captured.
2. **December Macro Blindness (Path A):** Because `december-chart-inputs.csv` excludes `market_index` and `quote_signal` and no market inputs are fabricated, Path A relies on calendar seasonality learned from `Jan–Oct 2025` (`-$28.55` overall bias, `-$209.63` on `Reefer` in `Sep–Oct` holdout).
3. **Pure-NumPy GBDT Trade-offs:** Uses fixed quantile bin edges computed once at fit time and first-order Huber gradient clipping rather than exact per-node sorting or per-leaf median refinement; migrating to LightGBM/XGBoost in unrestricted Linux/container environments would speed up training and allow higher-resolution splits.
4. **Post-October Regime Shifts:** Training labels end on `2025-10-31`; incorporating November–December spot-market labels or rolling online retraining would further improve late-Q4 calibration.
