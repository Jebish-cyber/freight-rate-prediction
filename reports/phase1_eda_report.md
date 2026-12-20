# Phase 1: Dataset Understanding & Exploratory Data Analysis (EDA) Report

**Project:** Spotter Machine Learning Engineer Assessment – Freight Rate Prediction  
**Phase:** Phase 1 – Dataset Understanding & Exploratory Data Analysis (No modeling or predictions performed)

---

## 1. Dataset Overview

Inspection of the project workspace and `data/` directory confirmed the following files (note: the files present on disk use hyphenated names rather than underscores):

| File | Role | Rows | Columns | Date Range | Notes |
| :--- | :--- | ---: | ---: | :--- | :--- |
| `train-test.csv` | Labelled development dataset | 48,000 | 14 | 2025-01-01 to 2025-10-31 (304 unique days) | Contains target `posted_rate`; `load_id` `TR-000001`–`TR-048000` |
| `validation.csv` | Unseen loads requiring final predictions | 12,000 | 13 | 2025-11-01 to 2025-12-31 (61 unique days) | Same feature schema as `train-test.csv` minus `posted_rate`; `TE-000001`–`TE-012000` |
| `validation-predictions-template.csv` | Required prediction output template | 12,000 | 2 | N/A | Exact `load_id` order match with `validation.csv`; `predicted_rate` 100% empty (`NaN`) |
| `december-chart-inputs.csv` | Daily December prediction inputs | 31 | 7 | 2025-12-01 to 2025-12-31 (31 unique days) | Fixed lane (`Lexington` -> `Fort Wayne`, `distance=360`, `Dry Van`, `weight=32000`); lacks lat/lon, `market_index`, `quote_signal`, `load_id` |
| `freight-rate-ml-assessment-1-.pdf` | Assessment instructions PDF | — | — | — | 1-page specification for submission deliverables |

> **Unavailable optional files:** `README.md`, `requirements.txt`, and `score.py` are not present in the workspace. Because `score.py` is not available yet, its exact chart-generation contract for `december-chart-inputs.csv` cannot be inspected directly and remains an open dependency for Phase 2/3.

### Schema Compatibility Check
- **`train-test.csv` vs `validation.csv`:** Fully compatible feature schema (`13` shared input columns); `posted_rate` is the sole column unique to `train-test.csv`.
- **`validation.csv` vs `validation-predictions-template.csv`:** Exact 1-to-1 `load_id` alignment in identical row order (`(va["load_id"] == tp["load_id"]).all() == True`).
- **`december-chart-inputs.csv` vs `validation.csv`:** **Incompatible without feature enrichment/fallback.** `december-chart-inputs.csv` contains only `pickup`, `delivery`, `distance`, `equipment`, `weight`, `date`, and `predicted_rate`. It omits `load_id`, `pickup_lat`, `pickup_lon`, `delivery_lat`, `delivery_lon`, `market_index`, and `quote_signal`.

---

## 2. Column Descriptions

| Column | Dtype (`train-test.csv`) | Description & Observed Range | Availability |
| :--- | :--- | :--- | :--- |
| `load_id` | `str` | Unique shipment identifier (`TR-000001`–`TR-048000`, `TE-000001`–`TE-012000`) | `train-test`, `validation`, `template` |
| `pickup` | `str` | Origin city name (`64` unique in `train-test`, `72` in `validation`) | `train-test`, `validation`, `december` |
| `delivery` | `str` | Destination city name (`64` unique in `train-test`, `72` in `validation`) | `train-test`, `validation`, `december` |
| `pickup_lat` | `float64` | Origin latitude (`28.36`–`44.30` in `train-test`; `25.50`–`44.30` in `validation`) | `train-test`, `validation` |
| `pickup_lon` | `float64` | Origin longitude (`-121.70` to `-69.50`) | `train-test`, `validation` |
| `delivery_lat` | `float64` | Destination latitude (`28.36`–`44.30` in `train-test`; `25.50`–`44.30` in `validation`) | `train-test`, `validation` |
| `delivery_lon` | `float64` | Destination longitude (`-121.70` to `-69.50`) | `train-test`, `validation` |
| `distance` | `float64` (`int64` in `december`) | Haul distance in miles (`70.0`–`3,439.8` in `train-test`; `70.0`–`3,325.7` in `validation`) | `train-test`, `validation`, `december` |
| `equipment` | `str` | Trailer type (`Dry Van`, `Reefer`, `Flatbed`) | `train-test`, `validation`, `december` |
| `weight` | `float64` (`int64` in `december`) | Shipment weight in lbs (`-47,500` to `47,500`) | `train-test`, `validation`, `december` |
| `date` | `str` (parsed to `datetime64`) | Load date (`YYYY-MM-DD`, Jan–Oct 2025 dev, Nov–Dec 2025 val) | `train-test`, `validation`, `december` |
| `market_index` | `float64` | Market freight tightness index (`0.676`–`1.468` dev; `0.724`–`1.099` val) | `train-test`, `validation` |
| `quote_signal` | `float64` | Auxiliary quote-level rate signal (`0.692`–`3.610` dev; `1.235`–`2.896` val) | `train-test`, `validation` |
| `posted_rate` | `float64` | **Target variable:** Freight rate in USD (`$57.22`–`$25,533.00`) | `train-test` only |
| `predicted_rate` | `float64` | Output column to populate during inference | `template`, `december` |

---

## 3. Data-Quality Findings

1. **No Duplicate Rows or Duplicate IDs:** Both `train-test.csv` and `validation.csv` have `0` exact duplicate rows, `0` duplicate `load_id` values, and `0` duplicate feature rows when ignoring `load_id`.
2. **Negative `weight` Values (Sign-Flip Corruption):**
   - `train-test.csv`: **292 rows (`0.61%`)** have `weight < 0` (down to `-47,500.0` lbs).
   - `validation.csv`: **145 rows (`1.21%`)** have `weight < 0` — roughly double the rate in `train-test.csv`.
   - `weight == 0` occurs `0` times, while `weight == 47,500.0` occurs `1,191` times (`2.48%`) in `train-test.csv` and `297` times (`2.48%`) in `validation.csv`, with `-47,500.0` occurring `13` and `4` times respectively. Negative weights have a median absolute weight (`31,821.5` lbs) and mean `posted_rate` (`$2,389.79`) virtually identical to positive-weight loads (`$2,373.88`), indicating a **sign-flip data error** rather than distinct load physics.
3. **City Coordinate Mapping & Road/Haversine Discrepancies:**
   - Within each dataset, every `pickup` and `delivery` city maps deterministically (1-to-1) to a single `(lat, lon)` coordinate pair.
   - However, a few city coordinates appear geocoded inaccurately: `New Orleans` (`32.53273, -92.19519`, near Monroe, LA) is only `7.27` Haversine miles from `Shreveport` (`32.54628, -92.31888`) despite `distance = 70.0` (`ratio = 9.63x`). In `validation.csv`, unseen city `Allentown` (`40.01684, -73.80889`) is placed `0.89` Haversine miles from `New York` (`40.00674, -73.79840`) with `distance = 70.0` (`ratio = 78.50x`). Meanwhile, `distance` has a hard floor at `70.0` miles in both datasets.
4. **Unseen Cities and Lanes in `validation.csv`:**
   - `train-test.csv` covers `64` unique cities; `validation.csv` introduces **8 unseen cities**: `Allentown`, `Charlotte`, `Chicago`, `Jackson`, `Knoxville`, `Laredo`, `Norfolk`, and `San Diego`.
   - **1,447 rows (`12.06%`)** in `validation.csv` involve an unseen pickup (`725`) or delivery (`722`) city, and **1,461 rows (`12.17%`)** represent unseen `(pickup, delivery)` lanes.
   - Categorical strings are clean (no whitespace or casing inconsistencies).
5. **Temporal Regime & Missingness Shift Between `train-test.csv` and `validation.csv`:**
   - `market_index` averages `1.083` (`std=0.168`) in `train-test.csv` (Jan–Oct) vs `0.927` (`std=0.074`) in `validation.csv` (Nov–Dec).
   - Daily load volume increases from `157.9` loads/day in `train-test.csv` to `196.7` loads/day in `validation.csv`, and missingness rates more than double in `validation.csv`.

---

## 4. Missing-Value Analysis

Visualized in [09_missing_values.png](eda/09_missing_values.png).

| Dataset | Feature | Missing Count | Missing % | Pattern Notes |
| :--- | :--- | ---: | ---: | :--- |
| `train-test.csv` | `weight` | 300 | 0.625% | Uniformly scattered across months (`20`–`36`/month) |
| `train-test.csv` | `market_index` | 374 | 0.779% | Uniformly scattered across months (`31`–`44`/month) |
| `validation.csv` | `weight` | 165 | 1.375% | `82` in Nov, `83` in Dec (~2.2x dev rate) |
| `validation.csv` | `market_index` | 249 | 2.075% | `115` in Nov, `134` in Dec (~2.7x dev rate) |
| `validation-predictions-template.csv` | `predicted_rate` | 12,000 | 100.000% | Empty output template column |
| `december-chart-inputs.csv` | `predicted_rate` | 31 | 100.000% | Empty output column; 6 input features also absent from schema |

All remaining columns (`load_id`, `pickup`, `delivery`, coordinates, `distance`, `equipment`, `date`, `quote_signal`, `posted_rate`) have `0` missing values.

---

## 5. Outlier Analysis

Visualized in [02_target_boxplot.png](eda/02_target_boxplot.png) and [05_distance_vs_posted_rate.png](eda/05_distance_vs_posted_rate.png).

- **IQR Fence on `posted_rate`:** `Q1 = $1,251.56`, `Q3 = $3,330.75`, `IQR = $2,079.20`, `1.5 × IQR` upper fence = `$6,449.54`. Exactly **260 rows (`0.54%`)** exceed `$6,449.54`, reaching `$25,533.00`.
- **Three Distinct Rate-per-Mile (`rpm = posted_rate / distance`) Regimes:**
  - **Core band (`rpm` in `[1.60, 3.50)`):** **47,313 rows (`98.57%`)** follow a tight, smooth curve around `$2.15/mi`.
  - **High-rate tail (`rpm >= 5.00`):** **317 rows (`0.66%`)** span `$5.01/mi` to `$14.13/mi` (median `$7.68/mi`, mean `posted_rate = $7,767.74`). Only `25` rows (`0.05%`) sit in the transition gap `[3.50, 5.00)`.
  - **Low-rate tail (`rpm < 1.20`):** **335 rows (`0.70%`)** span `$0.33/mi` to `$1.18/mi` (`213` below `$0.70/mi`, mean `posted_rate = $616.70`). Only `10` rows (`0.02%`) sit in `[1.20, 1.60)`.
- **Are These Legitimate Freight Transactions?**
  - In real spot freight markets, ultra-high rates (`3x–6x` normal) can occur for expedited/team/emergency capacity, while ultra-low rates (`0.25x–0.5x`) can represent empty-repositioning backhauls or partial loads.
  - However, these extreme `rpm` records occur evenly across all 10 months (`25`–`38` high-RPM loads/month) and across all three equipment types (`Dry Van`, `Reefer`, `Flatbed`), and **no observed feature** (`weight`, `market_index`, `quote_signal`, `distance`) separates them from normal loads (`quote_signal` averages `2.07` for high-RPM, `2.04` for low-RPM, and `2.06` for normal loads).
  - **Decision:** Do **not** remove these rows in Phase 1. In Phase 2, retain them in validation benchmarks while evaluating whether robust training objectives (e.g., Huber or MAE loss) prevent the ~1.36% extreme-tail observations from distorting predictions on the 98.6% core distribution.

---

## 6. Target Variable Analysis (`posted_rate`)

Verified from `train-test.csv` (`n = 48,000`, `0` missing). Visualized in [01_target_distribution.png](eda/01_target_distribution.png) and [02_target_boxplot.png](eda/02_target_boxplot.png).

| Statistic | `posted_rate` (USD) | `rate_per_mile` (USD/mi) |
| :--- | ---: | ---: |
| Mean | `$2,373.98` | `$2.22` (`2.2153`) |
| Median (50th pct) | `$2,030.76` | `$2.15` (`2.1453`) |
| Standard Deviation | `$1,486.49` | `$0.58` (`0.5839`) |
| Minimum | `$57.22` | `$0.33` (`0.3337`) |
| 25th Percentile | `$1,251.56` | `$1.99` (`1.9870`) |
| 75th Percentile | `$3,330.75` | `$2.34` (`2.3427`) |
| 95th Percentile | `$4,953.77` | `$2.74` (`2.7359`) |
| 99th Percentile | `$5,972.83` | `$3.18` (`3.1769`) |
| Maximum | `$25,533.00` | `$14.13` (`14.1253`) |
| Skewness | `1.9024` | `8.7203` |
| Excess Kurtosis | `13.2834` | `113.6885` |

The target is strongly right-skewed (`skewness = 1.90`) because `distance` is right-skewed (`skewness = 0.77`) and `posted_rate` scales roughly linearly with `distance`, amplified by the `0.66%` upper-tail `rpm` spikes (`kurtosis = 13.28`).

---

## 7. Numerical and Categorical Feature Analysis

Visualized in [03_numerical_distributions.png](eda/03_numerical_distributions.png), [04_correlation_heatmap.png](eda/04_correlation_heatmap.png), and [08_equipment_vs_freight_rate.png](eda/08_equipment_vs_freight_rate.png).

### Numerical Features (`train-test.csv`)
| Feature | Mean | Std | Min | Median | Max | Pearson `r` vs `posted_rate` | Spearman `ρ` vs `posted_rate` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `distance` | `1,135.86` | `728.56` | `70.00` | `953.30` | `3,439.80` | **+0.9085** | **+0.9760** |
| `weight` | `31,028.84` | `9,391.44` | `-47,500.00` | `31,436.50` | `47,500.00` | `+0.0348` | `+0.0417` |
| `pickup_lat` | `35.65` | `4.32` | `28.36` | `35.29` | `44.30` | `-0.0909` | `-0.1121` |
| `pickup_lon` | `-90.93` | `13.48` | `-121.70` | `-88.09` | `-69.50` | `-0.2551` | `-0.1965` |
| `delivery_lat` | `35.64` | `4.32` | `28.36` | `35.29` | `44.30` | `-0.0920` | `-0.1149` |
| `delivery_lon` | `-90.86` | `13.48` | `-121.70` | `-87.53` | `-69.50` | `-0.2571` | `-0.1993` |
| `market_index` | `1.0834` | `0.1681` | `0.6764` | `1.0558` | `1.4678` | `+0.0342` | `+0.0315` |
| `quote_signal` | `2.0625` | `0.2914` | `0.6923` | `2.0558` | `3.6104` | `-0.0399` | `-0.0399` |

- **Strongest predictor:** `distance` (`r = 0.909`, `ρ = 0.976`).
- **Longitude effect (`-0.255` / `-0.257`):** Western longitudes (`lon ~ -120`) correspond to longer transcontinental hauls, creating an indirect negative correlation with `posted_rate` and positive correlation with `distance` (`r ≈ -0.27`).

### Categorical Features
- **`equipment` (3 categories, balanced across dev and val):**
  - `Dry Van`: `27,202` (`56.67%` dev, `56.50%` val) — median rate `$1,953.04`, median `$2.05/mi`
  - `Reefer`: `12,045` (`25.09%` dev, `25.43%` val) — median rate `$2,196.67`, median `$2.31/mi` (**+13.0%** per-mile premium over Dry Van)
  - `Flatbed`: `8,753` (`18.24%` dev, `18.08%` val) — median rate `$2,076.81`, median `$2.22/mi` (**+8.5%** per-mile premium over Dry Van)
- **`pickup` and `delivery` (`64` cities dev, `72` cities val):**
  - Load counts are strongly concentrated in top hubs: `Oklahoma City` (`1,242` pickups), `Lexington` (`1,209`), `Bakersfield` (`1,193`), `Fort Wayne` (`1,170`), `Hartford` (`1,150`) vs low-volume markets like `Dallas` (`276`), `Las Vegas` (`277`), `St. Louis` (`318`).
  - Southeast/Midwest origins (`Dallas` `$2.43/mi`, `Chattanooga` `$2.38/mi`, `Nashville` `$2.35/mi`, `Atlanta` `$2.34/mi`, `Lexington` `$2.33/mi`) command higher average rates per mile than West Coast origins (`Reno` `$1.98/mi`, `San Francisco` `$2.01/mi`, `Fresno` `$2.05/mi`), largely reflecting haul-length mix and regional demand.

---

## 8. Time-Based Analysis

Visualized in [07_monthly_freight_rate_trends.png](eda/07_monthly_freight_rate_trends.png) and [10_market_quote_and_dow_trends.png](eda/10_market_quote_and_dow_trends.png).

- **Date Coverage:** `train-test.csv` spans **every calendar day** from `2025-01-01` to `2025-10-31` (`304` unique dates; `115`–`198` loads/day, mean `157.9`). `validation.csv` spans **every calendar day** from `2025-11-01` to `2025-12-31` (`61` unique dates; `163`–`227` loads/day, mean `196.7`). `december-chart-inputs.csv` spans `2025-12-01` to `2025-12-31` (`31` days, 1 row/day).
- **Monthly Freight Rate & Market Index Trajectory:**
  - Mean `posted_rate` rises from `$2,255.97` (`$2.10/mi`) in Jan 2025 to a peak of **`$2,497.03` (`$2.33/mi`)** in June 2025, dips in August (`$2,338.41`, `$2.19/mi`), and ends Oct at `$2,379.05` (`$2.24/mi`), even as mean `distance` remains flat (`1,126`–`1,145` mi/month).
  - `market_index` tracks a strong seasonal wave: `0.927` (Jan) -> `1.301` (May) -> `0.893` (Sep) -> `0.958` (Oct) -> `0.919` (Nov) -> `0.935` (Dec).
  - Meanwhile, `quote_signal` monthly means fluctuate independently (`1.91`–`2.30`), uncorrelated with the `market_index` peak.
- **Weekly (Day-of-Week) Pattern:**
  - Mid-week loads (Wednesday–Thursday) exhibit higher mean rates per mile (`$2.248/mi` Wed, `$2.245/mi` Thu) and higher `market_index` (`1.153`–`1.179`) than Sunday–Monday (`$2.192`–`$2.196/mi`, `market_index` `0.989`–`1.000`).
- **Appropriateness of Chronological Validation:**
  - **Essential.** Because `validation.csv` is strictly out-of-time (`2025-11` to `2025-12`, immediately following `2025-01`–`2025-10`), exhibits higher daily volume, lower `market_index`, and introduces `8` unseen cities (`12.17%` unseen lanes), random K-fold CV would leak future market regimes and overstate generalization. A chronological split (e.g., training on Jan–Aug / validating on Sep–Oct, plus expanding-window temporal CV and a simulated unseen-city group holdout) is strongly recommended.

---

## 9. Important Feature Relationships

Visualized in [05_distance_vs_posted_rate.png](eda/05_distance_vs_posted_rate.png), [06_weight_vs_posted_rate.png](eda/06_weight_vs_posted_rate.png), and [10_market_quote_and_dow_trends.png](eda/10_market_quote_and_dow_trends.png).

1. **Distance vs Freight Rate (Nonlinear Economies of Scale):** Total `posted_rate` grows strongly with `distance`, but **rate per mile tapers nonlinearly** from median `$2.65/mi` in the shortest decile (`70`–`328` mi) down to `$2.11/mi` near `1,000` mi and `$1.89/mi` above `2,216` mi. This indicates a fixed linehaul/accessorial base component plus diminishing marginal cost per mile.
2. **Weight vs Freight Rate:** Among valid positive weights (`5,000`–`47,500` lbs), median `rate_per_mile` rises monotonically from `$2.06/mi` (bottom decile, `<21,090` lbs) to `$2.21/mi` (top decile, `>41,907` lbs) (`Spearman ρ = +0.196` with `rpm`). Negative weights must be corrected/abs-valued or flagged before modeling so this monotonic relationship holds cleanly.
3. **Market Index vs Freight Rate:** Mean `rate_per_mile` increases monotonically across `market_index` deciles from `$2.16/mi` (`market_index ≈ 0.83`) to `$2.31/mi` (`market_index ≈ 1.37`) (`Spearman ρ = +0.180` with `rpm`).
4. **Quote Signal vs Freight Rate (Apparent Nonlinearity Explained by Heteroskedasticity):** Across `quote_signal` deciles, `posted_rate` displays a sharp inverted-U (`$1,474` in lowest decile, `$2,640`–`$2,679` in middle deciles, `$1,263` in highest decile). However, plotting `mean(distance)` across the same deciles matches this curve almost identically (`640` mi -> `1,300` mi -> `530` mi): `quote_signal` dispersion is `3.2x` wider on short hauls (`std = 0.51` for `distance <= 476` vs `0.16` for `1,151–1,837` mi). Controlling for `distance`, `quote_signal` correlation with `posted_rate` is near zero (`-0.02` to `+0.05`).
5. **Equipment & Location Interactions:** `Reefer` and `Flatbed` earn consistent per-mile premiums over `Dry Van`, while `Lexington -> Fort Wayne` (`n = 32` in `train-test.csv`) averages `363.7` miles and `$856.59` (`$2.36/mi`), providing an exact historical benchmark for `december-chart-inputs.csv` (`distance = 360`).

---

## 10. Potential Data Leakage Risks

1. **Temporal Leakage via Random CV or Future Statistics:** Using random K-fold splits mixes future months (e.g., Sep–Oct) into training for earlier dates, leaking daily/monthly macro `market_index` and rate levels. Any target encoding, lag features, or daily market aggregations must be strictly **causal** (computed using past/current dates only, inside each CV fold).
2. **Target Encoding Leakage on High-Cardinality Cities/Lanes:** Fitting city or lane target encoders on the full `train-test.csv` before splitting leaks target information and fails to mimic the `12.17%` unseen-lane shift in `validation.csv`.
3. **Imputation Leakage:** Imputing missing `weight` or `market_index` using full-dataset (or train+val combined) statistics would leak future distribution shifts (especially given `market_index` drops from `1.083` to `0.927`). Note that `market_index` is strongly time-dependent, so imputing missing `market_index` via same-day or recent-window median (computed causally) is far more faithful than a global mean.
4. **`quote_signal` Availability & Definition Risk:** While `quote_signal` is present in `validation.csv` and shows weak conditional signal, it is **absent** in `december-chart-inputs.csv`. Depending on how `score.py` generates December chart predictions, relying heavily on `quote_signal` (or `market_index`) could cause schema mismatch or degraded chart predictions if those columns must be imputed/omitted for December.
5. **Duplicate `load_id` / Split Overlap:** Verified zero `load_id` overlap (`TR-*` vs `TE-*`) and zero feature-row duplicates between `train-test.csv` and `validation.csv`.

---

## 11. Recommendations for Phase 2 (Modeling & Validation Plan)

1. **Validation Strategy (Mirroring the Evaluation Regime):**
   - Primary split: **Chronological holdout** (e.g., Jan–Aug 2025 train, Sep–Oct 2025 validation, matching the 2-month horizon of Nov–Dec `validation.csv`), supplemented by **expanding-window time-series CV**.
   - **Unseen-city robustness check:** Hold out ~8 cities as a spatial/group fold during CV to directly verify generalization to the `12.06%` unseen-city rows in `validation.csv` (relying on `pickup_lat/lon`, `delivery_lat/lon`, Haversine distance, regional clusters, and `distance` rather than memorized city IDs).
2. **Data Cleaning & Imputation Pipeline (Fit Inside CV Folds):**
   - Fix negative `weight` values by taking `abs(weight)` and adding a binary `weight_was_negative` indicator flag.
   - Add missingness indicator flags (`weight_is_missing`, `market_index_is_missing`).
   - Impute `market_index` using same-date (or nearest prior date) median rather than global mean to respect the temporal trend; impute `weight` by `equipment` median.
   - Do **not** drop target outliers from evaluation metrics; compare MSE/RMSE vs Huber/MAE training objectives to check sensitivity to the `1.36%` extreme-RPM tail.
3. **Feature Engineering:**
   - **Target framing:** Test predicting `rate_per_mile = posted_rate / distance` (reconstructing `posted_rate = pred_rpm * distance`) or `log(posted_rate)` alongside direct `posted_rate` regression — predicting `rate_per_mile` naturally stabilizes variance across `[70, 3440]` miles and captures economies of scale via `distance`, `log(distance)`, and `1 / distance`.
   - **Geospatial features:** `pickup_lat`, `pickup_lon`, `delivery_lat`, `delivery_lon`, `delta_lat`, `delta_lon`, `bearing`, Haversine distance, and `circuity = distance / haversine` (capped/handled cleanly for anomalous pairs like `Allentown -> New York`).
   - **Temporal features:** `month`, `day_of_week`, `is_midweek`, cyclical `day_of_year` (`sin`/`cos`), and day-level `market_index` summary features (strictly causal).
   - **Interactions:** `distance * market_index`, `equipment × distance`, `weight × distance`.
4. **Handling `december-chart-inputs.csv` Compatibility:**
   - Because `december-chart-inputs.csv` lacks `lat/lon`, `market_index`, and `quote_signal`, look up `Lexington` and `Fort Wayne` coordinates from `train-test.csv`, estimate daily `market_index` from `validation.csv` December 2025 daily averages (if permitted by `score.py`), and clarify/verify `score.py` expectations once provided—or maintain a fallback model / imputation path that works cleanly when `quote_signal` is absent.

---

## Appendix: Generated Visualizations (`reports/eda/`)

1. [01_target_distribution.png](eda/01_target_distribution.png) – Posted rate and rate-per-mile distributions
2. [02_target_boxplot.png](eda/02_target_boxplot.png) – Target & rate-per-mile boxplots and IQR fence
3. [03_numerical_distributions.png](eda/03_numerical_distributions.png) – Numerical feature distributions (`train_test` vs `validation`)
4. [04_correlation_heatmap.png](eda/04_correlation_heatmap.png) – Pearson correlation matrix
5. [05_distance_vs_posted_rate.png](eda/05_distance_vs_posted_rate.png) – Distance vs `posted_rate` & nonlinear rate-per-mile taper
6. [06_weight_vs_posted_rate.png](eda/06_weight_vs_posted_rate.png) – Weight vs `posted_rate` & negative-weight anomalies
7. [07_monthly_freight_rate_trends.png](eda/07_monthly_freight_rate_trends.png) – Monthly freight rate, volume, and `market_index` regime shift
8. [08_equipment_vs_freight_rate.png](eda/08_equipment_vs_freight_rate.png) – Equipment comparison (`posted_rate` & `rate_per_mile`)
9. [09_missing_values.png](eda/09_missing_values.png) – Missing-value percentages and dataset schema availability matrix
10. [10_market_quote_and_dow_trends.png](eda/10_market_quote_and_dow_trends.png) – Market index, quote signal heteroskedasticity, and day-of-week patterns
