# Phase 3: Chronological Validation Strategy & Baseline Models Report

**Project:** Spotter Machine Learning Engineer Assessment – Freight Rate Prediction  
**Phase:** Phase 3 – Validation Framework, Target Formulation & Baseline Benchmarking (No hyperparameter tuning, no final `validation.csv` or December predictions)

---

## 1. Executive Summary & Deliverables

Phase 3 establishes a strictly causal chronological validation framework, an unseen-city geographic holdout benchmark, and conservative baseline regression models evaluated on the original USD (`posted_rate`) scale:

- [validation.py](../src/validation.py): Deterministic chronological sorting (`sort_chronologically`), primary Jan–Aug → Sep–Oct holdout (`create_chronological_holdout`), 4 expanding-window folds (`create_expanding_window_folds`), 8-city unseen-location holdout (`create_unseen_city_split`), and per-fold `FreightFeaturePipeline` fitting (`prepare_fold_data`).
- [evaluation.py](../src/evaluation.py): USD-scale metrics (`RMSE`, `MAE`, `Huber loss` with documented $\delta = \$500.00$, `MedianAE`, `R²`, `Bias`), segmented metrics by distance decile, equipment, and unseen locations, plus 6 diagnostic charts under `reports/phase3/`.
- [baseline_models.py](../src/baseline_models.py): Pure-NumPy implementations of `DummyRegressorBaseline`, `RidgeRegressionBaseline`, and `RandomForestBaseline` (relying strictly on the official `requirements.txt` stack: `numpy`, `pandas`, `matplotlib`, because Windows Application Control blocked newly downloaded `scikit-learn` `.pyd` binaries), target formulation wrappers (`direct`, `rate_per_mile`, `rate_per_mile_weighted`, `log1p`), and experiment runner.
- [test_phase3_validation.py](../tests/test_phase3_validation.py): Automated verification tests for Phase 3.
- [phase3_metrics.json](../outputs/phase3_metrics.json): Machine-readable experiment outputs.

All original datasets and official files ([README.md](../README.md), [requirements.txt](../requirements.txt), [score.py](../score.py)) remain untouched.

---

## 2. Validation Design

### A. Primary Chronological Holdout (`train-test.csv`, `n = 48,000`)
All rows are sorted deterministically by `(date, load_id)` without random shuffling:

| Partition | Date Range | Row Count | Share |
| :--- | :--- | ---: | ---: |
| **Training** | `2025-01-01` to `2025-08-31` | 38,477 | 80.16% |
| **Holdout Validation** | `2025-09-01` to `2025-10-31` | 9,523 | 19.84% |

This mirrors the 2-month out-of-time horizon of `validation.csv` (`2025-11-01` to `2025-12-31`).

### B. Expanding-Window Chronological Cross-Validation (`4` Folds)
Each fold fits a fresh `FreightFeaturePipeline` strictly on its training window before transforming the subsequent 2-month validation window:

| Fold Name | Train Date Range | Train Rows | Validation Date Range | Val Rows |
| :--- | :--- | ---: | :--- | ---: |
| `fold_1_mar_apr` | `2025-01-01` to `2025-02-28` | 9,255 | `2025-03-01` to `2025-04-30` | 9,855 |
| `fold_2_may_jun` | `2025-01-01` to `2025-04-30` | 19,110 | `2025-05-01` to `2025-06-30` | 9,696 |
| `fold_3_jul_aug` | `2025-01-01` to `2025-06-30` | 28,806 | `2025-07-01` to `2025-08-31` | 9,671 |
| `fold_4_sep_oct` | `2025-01-01` to `2025-08-31` | 38,477 | `2025-09-01` to `2025-10-31` | 9,523 |

### C. Unseen-City Geographic Holdout (`8` Held-Out Cities, Strictly Chronological)
- **Held-out cities (`seed=42`):** `Bakersfield`, `Hartford`, `Memphis`, `New York`, `San Antonio`, `Toledo`, `Tulsa`, `Washington`.
- **Training (`28,431` rows, `2025-01-01` to `2025-08-31`):** Only Jan–Aug loads where neither `pickup` nor `delivery` is in the 8 held-out cities (`56` remaining cities).
- **Unseen-City Evaluation (`2,516` rows, `2025-09-01` to `2025-10-31`):** Only future Sep–Oct loads touching at least one held-out city (`100%` unseen city/lane rows), plus a same-period seen-city comparison (`7,007` Sep–Oct rows touching only the `56` training cities).
- **Temporal vs. Geographic Generalization:** Enforcing `train_end ("2025-08-31") < val_start ("2025-09-01")` inside `create_unseen_city_split()` guarantees **zero future observations predict earlier dates**. Temporal evaluation remains the primary benchmark because seasonal/`market_index` shifts dominate unseen-city coordinate errors.

---

## 3. Baseline Model Configurations (No Hyperparameter Tuning)

1. **`dummy_mean` (`DummyRegressorBaseline(strategy="mean")`):** Predicts training target mean (or distance-weighted mean under `rate_per_mile_weighted`).
2. **`ridge` (`RidgeRegressionBaseline(alpha=1.0)`):** Z-score standardizes training features and solves weighted/unweighted L2-regularized normal equations with an unpenalized intercept.
3. **`random_forest` (`RandomForestBaseline`):** Conservative histogram-binned CART ensemble (`n_estimators=30`, `max_depth=10`, `min_samples_leaf=10`, `max_features_ratio=0.34`, `n_bins=64`, `random_state=42`) supporting `sample_weight`.

All predictions are evaluated on the original USD scale with **Huber $\delta = \$500.00$** (`HUBER_DELTA_USD = 500.0`, chosen near typical freight linehaul residual scale so the ~`1.36%` extreme rate-per-mile tail transitions from quadratic to linear loss) and a documented non-negative floor (`max(pred, 0.0)`).

---

## 4. Primary Holdout Results: Feature Sets & Target Formulations (`Sep–Oct`, `n = 9,523`)

Visualized in [04_baseline_model_comparison.png](phase3/04_baseline_model_comparison.png).

### A. Universal Feature Set (`52` Features — Primary Candidate for December Compatibility)

| Model | Target Formulation | RMSE (USD) | MAE (USD) | Huber ($\delta=500$) | MedianAE (USD) | $R^2$ | Bias (USD) | Raw $\le 0$ |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `dummy_mean` | `direct` | \$1,526.23 | \$1,178.80 | 474,270.23 | \$1,072.80 | -0.0002 | -\$23.04 | 0 |
| `dummy_mean` | `rate_per_mile` | \$709.45 | \$290.60 | 79,359.20 | \$140.25 | 0.7839 | +\$117.03 | 0 |
| `dummy_mean` | `rate_per_mile_weighted` | \$672.91 | \$242.37 | 56,800.96 | \$143.91 | 0.8056 | -\$24.64 | 0 |
| `dummy_mean` | `log1p` | \$1,590.90 | \$1,152.05 | 463,491.27 | \$895.43 | -0.0868 | -\$449.60 | 0 |
| `ridge` | `direct` | \$675.28 | \$248.51 | 51,278.63 | \$189.69 | 0.8042 | -\$221.61 | 50 |
| `ridge` | `rate_per_mile` | \$684.93 | \$237.56 | 54,650.74 | \$140.57 | 0.7986 | -\$216.51 | 0 |
| `ridge` | `rate_per_mile_weighted` | \$688.88 | \$246.11 | 57,064.01 | \$146.54 | 0.7962 | -\$225.34 | 0 |
| `ridge` | `log1p` | \$679.75 | \$236.97 | 52,094.44 | \$148.06 | 0.8016 | -\$216.36 | 0 |
| `random_forest` | `direct` | \$656.85 | \$219.07 | 49,935.87 | \$125.97 | 0.8147 | +\$69.56 | 0 |
| `random_forest` | `rate_per_mile` | \$652.76 | \$211.49 | 47,241.84 | \$120.55 | 0.8170 | +\$64.43 | 0 |
| `random_forest` | `rate_per_mile_weighted` | \$651.23 | \$206.43 | 45,433.89 | \$121.39 | 0.8179 | +\$47.03 | 0 |
| **`random_forest`** | **`log1p` (Best 52-feat)** | **\$649.15** | **\$198.80** | **44,130.73** | **\$110.73** | **0.8191** | **+\$19.77** | **0** |

### B. Full Feature Set (`57` Features — Comparison Experiment Only, Adds `market_index` & `quote_signal`)

| Model | Target Formulation | RMSE (USD) | MAE (USD) | Huber ($\delta=500$) | MedianAE (USD) | $R^2$ | Bias (USD) | Raw $\le 0$ |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `ridge` | `direct` | \$647.45 | \$156.59 | 36,080.04 | \$79.12 | 0.8200 | -\$111.05 | 0 |
| **`ridge`** | **`rate_per_mile`** | **\$640.22** | **\$129.76** | **31,762.18** | **\$55.33** | **0.8240** | -\$98.56 | **0** |
| `ridge` | `rate_per_mile_weighted` | \$644.21 | \$143.03 | 33,575.52 | \$64.37 | 0.8218 | -\$116.70 | 0 |
| `ridge` | `log1p` | \$643.29 | \$141.53 | 33,112.43 | \$66.59 | 0.8223 | -\$116.18 | 0 |
| `random_forest` | `direct` | \$649.85 | \$197.79 | 44,673.24 | \$106.21 | 0.8187 | +\$32.01 | 0 |
| `random_forest` | `rate_per_mile` | \$648.85 | \$197.45 | 44,118.37 | \$109.12 | 0.8192 | +\$44.99 | 0 |
| `random_forest` | `rate_per_mile_weighted` | \$650.07 | \$199.04 | 44,489.66 | \$109.67 | 0.8185 | +\$39.77 | 0 |
| `random_forest` | `log1p` | \$646.56 | \$181.91 | 40,682.03 | \$97.20 | 0.8205 | -\$21.26 | 0 |

### C. Individual Signal Ablation (`52` vs `+market_index` vs `+quote_signal` vs `57` on `Sep–Oct` Holdout)

| Model | Target Formulation | Variant | # Features | RMSE (USD) | MAE (USD) | Huber ($\delta=500$) | MedianAE (USD) | $R^2$ |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `ridge` | `rate_per_mile` | `universal_52` | 52 | \$684.93 | \$237.56 | 54,650.7 | \$140.57 | 0.7986 |
| `ridge` | `rate_per_mile` | `plus_quote_signal_54` | 54 | \$683.64 | \$236.07 | 54,018.8 | \$141.31 | 0.7993 |
| `ridge` | `rate_per_mile` | `plus_market_index_55` | 55 | \$643.44 | \$138.21 | 33,212.8 | \$60.10 | 0.8222 |
| `ridge` | `rate_per_mile` | `full_57` | 57 | \$640.22 | \$129.76 | 31,762.2 | \$55.33 | 0.8240 |
| `random_forest` | `log1p` | `universal_52` | 52 | \$649.15 | \$198.80 | 44,130.7 | \$110.73 | 0.8191 |
| `random_forest` | `log1p` | `plus_quote_signal_54` | 54 | \$645.91 | \$188.99 | 42,171.0 | \$98.99 | 0.8209 |
| `random_forest` | `log1p` | `plus_market_index_55` | 55 | \$649.53 | \$191.28 | 42,869.4 | \$103.01 | 0.8188 |
| `random_forest` | `log1p` | `full_57` | 57 | \$646.56 | \$181.91 | 40,682.0 | \$97.20 | 0.8205 |

### Key Findings from Feature-Set & Target Comparisons
1. **Target Formulation:** Across `random_forest` (both 52 and 57 features), `log1p` and `rate_per_mile_weighted` / `rate_per_mile` consistently outperform `direct` `posted_rate` across RMSE, MAE, Huber loss, MedianAE, and $R^2$. Only `ridge` under `direct` produced negative raw predictions (`50` rows), whereas `rate_per_mile` and `log1p` naturally enforced positive USD predictions (`0` raw $\le 0$). Distance weighting (`sample_weight = distance`) improved `random_forest` RPM over unweighted RPM (`MAE $206.43` vs `$211.49`, `RMSE $651.23` vs `$652.76`).
2. **Individual Contribution of `market_index` vs `quote_signal`:** Under `ridge` (`rate_per_mile`), `market_index` alone cuts MAE by **`-$99.35`** (`$237.56` → `$138.21`) and RMSE by `-$41.49` (`$684.93` → `$643.44`), whereas `quote_signal` alone contributes `-$1.49` MAE (`-$8.45` MAE when combined with `market_index`). Under `random_forest` (`log1p`), `quote_signal` reduces MAE by `-$9.81` and `market_index` by `-$7.52` (`-$16.89` combined) because shallow 64-bin trees quantize smooth linear `market_index` effects. Because `december-chart-inputs.csv` lacks both columns, the 52-feature model remains the primary universal candidate.
3. **Residual Structure & RMSE Floor:** Visualized in [01_actual_vs_predicted.png](phase3/01_actual_vs_predicted.png), [02_residual_distribution.png](phase3/02_residual_distribution.png), and [03_residuals_vs_distance.png](phase3/03_residuals_vs_distance.png). Roughly `98.6%` of loads track `y = x` tightly (`MedianAE = $110.73` for 52-feature RF; `$55.33` for 57-feature Ridge), while the `~1.36%` extreme high/low rate-per-mile outliers create an irreducible RMSE floor around `~$640–$650`.

---

## 5. Segmented Diagnostics (`random_forest` + `log1p`, 52 Universal Features)

### A. Performance by Distance Decile
Visualized in [05_distance_decile_performance.png](phase3/05_distance_decile_performance.png):

| Decile | Distance Range (mi) | Count | RMSE (USD) | MAE (USD) | MedianAE (USD) | Bias (USD) |
| ---: | :---: | ---: | ---: | ---: | ---: | ---: |
| 1 | `70.0` – `327.0` | 954 | \$175.11 | \$58.21 | \$36.33 | +\$9.29 |
| 2 | `327.2` – `470.1` | 952 | \$289.47 | \$88.80 | \$55.54 | -\$1.59 |
| 3 | `470.5` – `622.5` | 951 | \$301.52 | \$109.50 | \$77.08 | +\$20.79 |
| 4 | `622.7` – `783.6` | 952 | \$253.73 | \$113.15 | \$87.64 | +\$5.92 |
| 5 | `783.7` – `945.8` | 953 | \$505.77 | \$162.97 | \$109.32 | -\$12.55 |
| 6 | `945.9` – `1148.7` | 952 | \$503.68 | \$189.21 | \$143.26 | +\$56.44 |
| 7 | `1148.9` – `1443.3` | 953 | \$701.28 | \$244.09 | \$180.79 | +\$78.37 |
| 8 | `1443.5` – `1833.0` | 951 | \$1,045.31 | \$310.14 | \$193.29 | -\$34.14 |
| 9 | `1833.2` – `2238.8` | 953 | \$934.86 | \$327.50 | \$234.02 | +\$31.13 |
| 10 | `2239.7` – `3396.6` | 952 | \$988.48 | \$384.61 | \$288.47 | +\$43.94 |

### B. Performance by Equipment (`Sep–Oct`, `52` Features)

| Equipment | Count | RMSE (USD) | MAE (USD) | Huber ($\delta=500$) | MedianAE (USD) | $R^2$ | Bias (USD) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `Dry Van` | 5,360 | \$671.83 | \$226.28 | 50,577.53 | \$135.56 | 0.7918 | +\$123.76 |
| `Flatbed` | 1,770 | \$508.86 | \$122.41 | 25,542.85 | \$57.67 | 0.8874 | -\$49.95 |
| `Reefer` | 2,393 | \$688.81 | \$193.76 | 43,439.41 | \$105.95 | 0.8200 | -\$161.61 |

---

## 6. Expanding-Window CV & Unseen-City Evaluation (`log1p`, 52 Universal Features)

Visualized in [06_chronological_fold_performance.png](phase3/06_chronological_fold_performance.png).

| Benchmark / Fold | Model | RMSE (USD) | MAE (USD) | MedianAE (USD) | $R^2$ | Bias (USD) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| `fold_1_mar_apr` | `ridge` | \$536.36 | \$106.70 | \$41.31 | 0.8655 | -\$65.37 |
| `fold_1_mar_apr` | `random_forest` | \$567.19 | \$179.03 | \$95.11 | 0.8496 | -\$75.51 |
| `fold_2_may_jun` | `ridge` | \$751.98 | \$343.41 | \$220.53 | 0.7637 | -\$323.97 |
| `fold_2_may_jun` | `random_forest` | \$656.17 | \$189.42 | \$97.09 | 0.8201 | -\$59.62 |
| `fold_3_jul_aug` | `ridge` | \$734.90 | \$393.69 | \$275.56 | 0.7569 | +\$314.64 |
| `fold_3_jul_aug` | `random_forest` | \$669.87 | \$260.48 | \$150.01 | 0.7980 | +\$156.61 |
| `fold_4_sep_oct` | `ridge` | \$679.75 | \$236.97 | \$148.06 | 0.8016 | -\$216.36 |
| `fold_4_sep_oct` | `random_forest` | \$649.15 | \$198.80 | \$110.73 | 0.8191 | +\$19.77 |
| **Chronological Unseen-City (`n=2,516`)** | `dummy_mean` | \$1,666.06 | \$1,194.70 | \$936.51 | -0.1208 | -\$546.90 |
| **Chronological Unseen-City (`n=2,516`)** | `ridge` | \$709.69 | \$235.62 | \$144.00 | 0.7966 | -\$211.69 |
| **Chronological Unseen-City (`n=2,516`)** | **`random_forest`** | **\$684.08** | **\$217.86** | **\$122.78** | **0.8111** | **+\$48.57** |
| *Same-Period Seen-City Ref (`n=7,007`)* | `ridge` | \$665.09 | \$229.53 | \$143.08 | 0.8054 | -\$210.00 |
| *Same-Period Seen-City Ref (`n=7,007`)* | `random_forest` | \$640.01 | \$200.14 | \$110.29 | 0.8198 | +\$33.39 |

**Interpretation:** Under strict chronological + unseen-city isolation (`Jan–Aug` 56 cities → `Sep–Oct` 8 unseen cities), `random_forest` achieves `RMSE $684.08` (`MAE $217.86`, `MedianAE $122.78`) vs `RMSE $640.01` (`MAE $200.14`, `MedianAE $110.29`) on same-period seen cities (`+$44.07` RMSE / `+$17.72` MAE pure unseen-city gap). Similarly, `ridge` exhibits `+$6.09` MAE unseen-city gap (`$235.62` vs `$229.53`), while its `-$210` to `-$212` bias on both segments reflects the missing `market_index` temporal shift. Across expanding-window CV (`fold_1`–`fold_4`), `random_forest` stays bounded (`$567–$670` RMSE, `$179–$260` MAE) across all 4 temporal regimes.

---

## 7. Known Limitations & Recommendations for Phase 4

### Best Phase 3 Baseline
- **Primary Universal Candidate (52 features):** `RandomForestBaseline` with `log1p(posted_rate)` (`RMSE = $649.15`, `MAE = $198.80`, `Huber = 44,130.73`, `MedianAE = $110.73`, `R² = 0.8191`, `Bias = +$19.77`), closely followed by `rate_per_mile_weighted` (`RMSE = $651.23`, `MAE = $206.43`).
- **Comparison Candidate (57 features, when `market_index` is available):** `RidgeRegressionBaseline` with `rate_per_mile` (`RMSE = $640.22`, `MAE = $129.76`, `Huber = 31,762.18`, `MedianAE = $55.33`, `R² = 0.8240`).

### Known Limitations
1. **Histogram Quantization in Shallow Baseline RF:** Using `64` bins and `max_depth=10` quantizes continuous `distance` and `market_index` steps, explaining why 57-feature `ridge` (`MAE = $129.76`) beat shallow 57-feature `random_forest` (`MAE = $181.91`).
2. **Environment Package Constraint:** Windows Application Control blocked newly installed `scikit-learn` `.pyd` binaries, so Phase 3 baselines run in pure NumPy on the official `requirements.txt` stack (`numpy`, `pandas`, `matplotlib`).
3. **Equipment Bias in 52-Feature RF:** `random_forest` (`log1p`) showed `+$123.76` bias on `Dry Van` and `-$161.61` on `Reefer`, indicating deeper/boosted trees or equipment interaction terms are needed.

### Recommendations for Phase 4 (Model Development & Tuning)
1. **Dual-Schema Production Architecture:** Train a primary `57`-feature model for `validation.csv` (leveraging `market_index` and `quote_signal`, which cut MAE by ~`35%`) and a `52`-feature universal model for `december-chart-inputs.csv` (never fabricating unavailable December market features).
2. **Model Families to Implement in Phase 4:** Pure-NumPy/allowed **Gradient Boosted Regression Trees (GBDT)** (fitting residual trees with shrinkage, higher bin resolution `256`, and Huber/L2 objectives) plus a **Ridge + GBDT residual hybrid** (combining Ridge's exact smooth linear extrapolation on `distance`, `log_distance`, and `market_index` with GBDT's nonlinear equipment/seasonal/spatial adjustments!).
3. **Target & Loss Refinement:** Prioritize `rate_per_mile` (weighted/unweighted) and `log1p(posted_rate)` with Huber/MAE-aware training to guard against the `1.36%` extreme-RPM outliers.
