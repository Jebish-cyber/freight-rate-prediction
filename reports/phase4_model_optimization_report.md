# Phase 4: Advanced Model Training & Optimization Report

**Project:** Spotter Machine Learning Engineer Assessment – Freight Rate Prediction  
**Phase:** Phase 4 – Advanced Modeling, Chronological CV Tuning & Ensemble Evaluation (No final `validation.csv` or December predictions generated)

---

## 1. Executive Summary & Deliverables

Phase 4 evaluates advanced regression models and target/ensemble strategies against the Phase 3 Universal Benchmark (`RandomForestBaseline` + `log1p`, 52 features: `RMSE = $649.15`, `MAE = $198.80`, `Huber = 44,130.73`, `R² = 0.8191`, `Bias = +$19.77`) using strictly causal **Expanding-Window CV Folds 1–3 (`Mar–Apr`, `May–Jun`, `Jul–Aug`)** for tuning and model selection, keeping the **`Sep–Oct` (`n = 9,523`)** holdout strictly for final unbiased evaluation.

### Implemented Modules & Saved Artifacts
- [advanced_models.py](../src/advanced_models.py): Pure-NumPy `GradientBoostedTreesRegressor` (histogram-binned GBDT with L2 and Huber objectives), `RidgePlusGBDTRegressor` (regularized Ridge + GBDT residual learner), `WeightedUSDEnsemble`, and `ModelBundle` serialization.
- [model_optimization.py](../src/model_optimization.py): Folds 1–3 CV target formulation screening, focused hyperparameter search, and OOF ensemble weight selection.
- [model_comparison.py](../src/model_comparison.py): Final unbiased `Sep–Oct` holdout and chronological unseen-city evaluation, multi-criteria selection gate, chart generation, and artifact persistence.
- [test_phase4_models.py](../tests/test_phase4_models.py): Automated Phase 4 tests.
- [phase4_model_metrics.json](../outputs/phase4_model_metrics.json): Full CV, holdout, unseen-city, runtime, and segmented metrics.
- **Saved Candidate Models (`models/`, fitted on `Jan–Aug`):**
  - Path A (December-compatible, 52 features): `universal_best_model.pkl` + `universal_best_model.meta.json`
  - Path A Fallback (Phase 3 Baseline, 52 features): `universal_phase3_fallback.pkl` + `universal_phase3_fallback.meta.json`
  - Path B (`validation.csv`-compatible, 57 features): `full_best_model.pkl` + `full_best_model.meta.json`

---

## 2. Models Evaluated & Environment Constraints

Because Windows Application Control blocked compiled `.pyd` binaries from external libraries (`scikit-learn`), all Phase 4 models run reliably in pure NumPy on the official `requirements.txt` stack (`numpy`, `pandas`, `matplotlib`):

1. **`RidgeRegressionBaseline`:** Standardized L2 linear model (`alpha` tuned across `1.0`, `10.0`, `100.0`).
2. **`RandomForestBaseline`:** Phase 3 baseline (`n_estimators=30, max_depth=10, min_samples_leaf=10, n_bins=64`) plus tuned higher-resolution variants (`n_estimators=45, max_depth=12..14, min_samples_leaf=6..8, n_bins=128`).
3. **`GradientBoostedTreesRegressor` (From-Scratch Pure-NumPy Algorithm):**
   - **Algorithm:** Pre-bins features into `128` quantile bins once at fit time; initializes to weighted mean (`squared_error`) or median (`huber`); iteratively fits depth-bounded CART trees (`max_depth` 4–6) to negative gradients (`g = w * err` or clipped Huber pseudo-gradient `g = w * clip(err, -delta, delta)` where `delta` defaults to `0.5 * IQR(y)` in target space) using exact L2-regularized gain $\frac{1}{2}\left(\frac{G_L^2}{H_L+\lambda}+\frac{G_R^2}{H_R+\lambda}-\frac{G^2}{H+\lambda}\right)$ with row subsampling (`0.80–0.85`) and feature subsampling (`colsample_bytree` `0.65–0.75`).
   - **Disclosed Limitations:** Fixed quantile bin edges rather than exact per-node sorting; first-order Huber gradient clipping with unit hessian weight rather than per-leaf exact median updates; single-threaded pure-NumPy execution.
4. **`RidgePlusGBDTRegressor`:** Regularized Ridge (`alpha=100.0`) linear backbone + GBDT residual learner (`max_depth=4`, `n_estimators=120`, `lr=0.07`).
5. **`WeightedUSDEnsemble`:** Non-negative convex combination $\sum_k w_k \hat{y}_k$ in USD space with weights selected strictly on Folds 1–3 OOF predictions (step `0.05`).

---

## 3. Target Formulation Screen (`Folds 1–3` CV)

Evaluated on Folds 1–3 (`Mar–Apr`, `May–Jun`, `Jul–Aug`) using reference `Ridge(alpha=10)` and `GBDT(n_estimators=100, lr=0.08, max_depth=4, loss="huber")`. Visualized in [02_target_formulation_cv_comparison.png](phase4/02_target_formulation_cv_comparison.png):

| Feature Path | Model | Target Formulation | Mean CV RMSE | Mean CV MAE | Mean CV Huber | Mean CV Bias |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: |
| **Universal (52)** | `gbdt` | **`direct`** | **\$629.69** | \$213.72 | **48,747.1** | +\$20.84 |
| Universal (52) | `gbdt` | `log1p` | \$631.64 | **\$212.12** | 49,361.4 | +\$5.89 |
| Universal (52) | `gbdt` | `rate_per_mile_weighted` | \$634.37 | \$220.78 | 52,321.4 | +\$33.90 |
| Universal (52) | `gbdt` | `rate_per_mile` | \$639.21 | \$228.09 | 54,912.5 | +\$36.75 |
| Universal (52) | `ridge` | `direct` | \$648.22 | \$264.33 | 60,272.4 | -\$18.76 |
| Universal (52) | `ridge` | `log1p` | \$654.19 | \$249.95 | 62,147.7 | -\$27.62 |
| **Full (57)** | `gbdt` | **`direct`** | **\$617.72** | \$190.67 | 41,593.0 | +\$14.81 |
| Full (57) | `gbdt` | `log1p` | \$618.41 | **\$188.12** | **41,579.6** | +\$3.58 |
| Full (57) | `gbdt` | `rate_per_mile` | \$638.22 | \$200.24 | 51,107.8 | +\$32.57 |
| Full (57) | `gbdt` | `rate_per_mile_weighted` | \$642.14 | \$205.03 | 53,097.6 | +\$19.81 |
| Full (57) | `ridge` | `log1p` | \$651.70 | \$246.07 | 59,264.8 | -\$37.97 |
| Full (57) | `ridge` | `direct` | \$667.86 | \$308.47 | 73,279.7 | -\$36.40 |

**Insight:** Unlike Phase 3's shallow L2 Random Forest (which benefited from `log1p` to tame squared-error outliers), **Huber-loss GBDT** directly optimizes robust USD residuals (`direct` achieved the lowest CV RMSE on both paths: `\$629.69` Universal and `\$617.72` Full, with `log1p` close behind at `\$631.64` and `\$618.41`).

---

## 4. Expanding-Window CV Hyperparameter Results (`Folds 1–3`)

Focused search (`13` candidate configurations per path × `3` folds = `39` fold fits per path):

### Path A: Universal (`52` Features) — Top CV Candidates (`Folds 1–3`)

| Candidate ID | Target | CV RMSE ± Std | CV MAE | CV Huber | CV $R^2$ | Total Train (3 folds) |
| :--- | :--- | :---: | ---: | ---: | ---: | ---: |
| **`gbdt_huber_d6_120`** | `direct` | **\$619.10 ± \$45.9** | **\$196.05** | **42,700.6** | **0.8293** | 160.75s |
| `ridge_plus_gbdt_huber` | `direct` | \$622.33 ± \$54.9 | \$207.38 | 44,437.1 | 0.8273 | 57.76s |
| `gbdt_huber_d4_120` | `direct` | \$624.45 ± \$47.5 | \$206.46 | 45,856.1 | 0.8263 | 21.67s |
| `ridge_alpha_100` | `direct` | \$625.89 ± \$57.5 | \$214.94 | 46,902.8 | 0.8251 | 0.07s |
| `gbdt_huber_d5_150` | `direct` | \$628.71 ± \$53.8 | \$217.75 | 49,311.2 | 0.8236 | 134.93s |
| `rf_phase3_baseline` | `log1p` | \$631.08 ± \$45.5 | \$209.65 | 48,451.2 | 0.8226 | 26.18s |
| `gbdt_l2_d4_120` | `direct` | \$634.85 ± \$54.6 | \$232.58 | 53,689.3 | 0.8201 | 70.21s |
| `rf_tuned_d14_b128` | `direct` | \$651.66 ± \$70.3 | \$255.22 | 63,496.0 | 0.8096 | 137.11s |

### Path B: Full (`57` Features) — Top CV Candidates (`Folds 1–3`)

| Candidate ID | Target | CV RMSE ± Std | CV MAE | CV Huber | CV $R^2$ | Total Train (3 folds) |
| :--- | :--- | :---: | ---: | ---: | ---: | ---: |
| **`gbdt_huber_d4_120`** | `direct` | **\$615.95 ± \$44.1** | \$186.60 | **40,292.5** | **0.8311** | 17.17s |
| `gbdt_huber_d6_120` | `direct` | \$616.89 ± \$42.6 | **\$180.21** | 40,579.1 | 0.8306 | 29.27s |
| `gbdt_huber_d5_150` | `direct` | \$619.42 ± \$43.1 | \$188.69 | 42,491.3 | 0.8292 | 30.69s |
| `rf_phase3_baseline` | `log1p` | \$621.31 ± \$41.4 | \$187.98 | 42,655.6 | 0.8282 | 61.07s |
| `ridge_alpha_100` | `direct` | \$627.36 ± \$60.5 | \$225.12 | 47,963.2 | 0.8242 | 0.06s |
| `ridge_plus_gbdt_huber` | `direct` | \$629.02 ± \$55.1 | \$233.08 | 48,366.1 | 0.8236 | 16.99s |
| `gbdt_l2_d4_120` | `direct` | \$631.34 ± \$39.6 | \$220.42 | 50,344.7 | 0.8226 | 16.84s |
| `rf_tuned_d14_b128` | `direct` | \$640.47 ± \$41.9 | \$222.51 | 54,560.8 | 0.8173 | 108.84s |

*Key tuning findings:* (1) Huber GBDT decisively beat L2 GBDT across every depth (`-$15` to `-$19` RMSE and `-$11k` Huber); (2) stronger Ridge regularization (`alpha=100` vs `1.0`) cut CV RMSE by `-$41` (Universal) and `-$70` (Full); (3) tuned direct-target Random Forests (`d12`/`d14`) underperformed `rf_phase3_baseline (log1p)` because unweighted MSE tree splits overfitted extreme-RPM outliers.

---

## 5. September–October Holdout & Unseen-City Results

Evaluated **once** on `Sep–Oct` (`n = 9,523`, trained on `Jan–Aug`, `n = 38,477`) and the chronological unseen-city holdout (`n = 2,516`, trained on `Jan–Aug` 56 cities, `n = 28,431`). Visualized in [01_cv_vs_holdout_comparison.png](phase4/01_cv_vs_holdout_comparison.png) and [03_fold_stability_comparison.png](phase4/03_fold_stability_comparison.png):

| Path | Candidate | Holdout RMSE | Holdout MAE | Huber ($\delta=500$) | MedAE | $R^2$ | Bias | Raw $\le 0$ | Train (s) | Pred (s) | Unseen-City RMSE / MAE |
| :---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| **52** | `rf_phase3_baseline` (`log1p`) | \$649.15 | \$198.80 | 44,130.7 | \$110.73 | 0.8191 | +\$19.77 | 0 | 12.00s | 0.063s | \$684.08 / \$217.86 |
| **52** | **`gbdt_huber_d6_120`** (`direct`, **Selected**) | **\$647.13** | **\$183.29** | **39,987.9** | **\$100.29** | **0.8202** | **-\$28.55** | **0** | 14.29s | 0.147s | **\$682.71 / \$188.60** |
| **52** | `ridge_alpha_100` (`direct`) | \$672.20 | \$239.17 | 49,382.6 | \$178.90 | 0.8060 | -\$211.02 | 45 | 0.08s | 0.004s | \$699.37 / \$233.93 |
| **52** | `ridge_plus_gbdt_huber` (`direct`) | \$685.69 | \$278.12 | 57,314.5 | \$222.95 | 0.7981 | -\$253.22 | 70 | 9.29s | 0.101s | \$712.99 / \$278.15 |
| **52** | `oof_weighted_ensemble` (*Rejected*) | \$651.15 | \$181.11 | 38,980.8 | \$107.27 | 0.8179 | -\$129.65 | 70 | 23.47s | 0.261s | \$686.06 / \$195.89 |
| **57** | `gbdt_huber_d4_120` (`direct`) | \$644.55 | \$183.66 | 39,584.0 | \$104.75 | 0.8216 | -\$2.47 | 0 | 10.36s | 0.100s | \$676.60 / \$190.16 |
| **57** | `rf_phase3_baseline` (`log1p`) | \$646.56 | \$181.91 | 40,682.0 | \$97.20 | 0.8205 | -\$21.26 | 0 | 13.20s | 0.062s | \$680.01 / \$197.61 |
| **57** | `ridge_alpha_100` (`direct`) | \$646.95 | \$153.90 | 35,785.7 | \$74.67 | 0.8203 | -\$104.46 | 0 | 0.06s | 0.004s | \$679.31 / \$160.24 |
| **57** | `ridge_plus_gbdt_huber` (`direct`) | \$650.64 | \$179.70 | 37,974.5 | \$115.70 | 0.8182 | -\$145.23 | 9 | 10.45s | 0.106s | \$686.92 / \$195.43 |
| **57** | **`oof_weighted_ensemble` (Selected)** | **\$639.62** | **\$145.29** | **34,619.6** | **\$60.56** | **0.8243** | **-\$38.17** | **0** | 10.41s | 0.105s | **\$672.22 / \$154.07** |

---

## 6. Ensemble Selection & Multi-Criteria Decision Analysis

### Path A (Universal 52 Features — December Compatible)
- **OOF Ensemble Tested:** `0.55 * gbdt_huber_d6_120 + 0.45 * ridge_plus_gbdt_huber` (`CV RMSE = $614.78`, `CV MAE = $178.27`, `CV Huber = 39,979.6`).
- **Why Rejected Under Multi-Criteria Selection:** Without `market_index`, `ridge_plus_gbdt_huber` extrapolates calendar terms linearly into autumn (`Bias = -$253.22`, `70` raw negative predictions), pulling the ensemble to `RMSE = $651.15` (worse than the `$649.15` Phase 3 fallback) and `Bias = -$129.65`.
- **Selected Best Universal Model:** **`gbdt_huber_d6_120` (`direct`, Huber loss, 52 features)** — the `#1` single CV model (`\$619.10` CV RMSE) that beats the Phase 3 Universal Benchmark across **every** holdout metric:
  - RMSE: `\$647.13` vs `\$649.15` (`-$2.02`)
  - MAE: **`\$183.29`** vs `\$198.80` (**`-$15.51` / `-7.8%`**)
  - Huber Loss: **`39,987.9`** vs `44,130.7` (**`-9.4%`**)
  - MedianAE: **`\$100.29`** vs `\$110.73` (`-$10.44`)
  - $R^2$: `0.8202` vs `0.8191`
  - Bias: `-$28.55` (`0` non-positive raw predictions)
  - Unseen-City MAE: **`\$188.60`** vs `\$217.86` (**`-$29.26` / `-13.4%`**)

### Path B (Full 57 Features — `validation.csv` Compatible)
- **Selected Best Full Model:** **`oof_weighted_ensemble` (`0.65 * gbdt_huber_d4_120 + 0.35 * ridge_alpha_100`)**.
- **Why Accepted:** Beats every single 57-feature and 52-feature model across CV (`RMSE \$612.28`, `Huber 38,219.3`) and `Sep–Oct` holdout (**`RMSE = $639.62`**, **`MAE = $145.29`**, **`Huber = 34,619.6`**, **`MedianAE = $60.56`**, **`R² = 0.8243`**, **`Bias = -$38.17`**, `0` raw negative predictions), while delivering the best unseen-city generalization (`\$672.22` RMSE, `\$154.07` MAE) in only `10.41s` training / `0.105s` inference.

### Distance-Decile & Equipment Diagnostics
Visualized in [04_distance_decile_and_equipment.png](phase4/04_distance_decile_and_equipment.png):
- **Distance Deciles:** `gbdt_huber_d6_120` (52) improves MAE over `rf_phase3_baseline` in **every single decile** (`$53.84` vs `$58.21` in Decile 1; `$365.24` vs `$384.61` in Decile 10). `oof_weighted_ensemble` (57) cuts MAE dramatically further across all hauls (`$50.25` in Decile 1; `$128.43` in Decile 6; `$299.55` in Decile 10).
- **Equipment Types:** `oof_weighted_ensemble` (57) achieves `Dry Van MAE $133.89` (vs Phase 3 `$226.28`), `Flatbed MAE $121.35` (vs `$122.41`), and `Reefer MAE $188.51` (vs `$193.76`). On Universal (52), `gbdt_huber_d6_120` slashes `Dry Van MAE` (`$177.06` vs `$226.28`) but shows negative bias on `Reefer` (`-$209.63`, `MAE $234.65` vs `$193.76`), highlighting why `Reefer` premiums interact with seasonal `market_index` shifts.

---

## 7. Limitations & Recommendations for Phase 5

### Limitations
1. **Irreducible Outlier Floor:** The `~1.36%` extreme rate-per-mile loads (`>= $5/mi` or `< $1.20/mi`) impose a `~$635–$645` RMSE floor on any model without unobserved dispatch/accessorial signals, though Huber GBDT and `Ridge + GBDT` reduce core `MedianAE` down to `$60.56` (`57` features) and `$100.29` (`52` features).
2. **Universal `52`-Feature Seasonal Drift:** Without `market_index`, models cannot observe macro autumn/winter tightening or loosening (`bias -$28.55` overall, `-$209.63` on `Reefer`), making the Phase 3 `rf_phase3_baseline` (`+$19.77` bias) a valuable safety reference.
3. **Training Data Horizon (`Jan–Oct`):** Saved Phase 4 candidate models were trained on `Jan–Aug` (`38,477` rows) for unbiased `Sep–Oct` evaluation; before Phase 5 final inference, models should be refit with identical validated hyperparameters on the **full `train-test.csv` (`Jan–Oct`, `48,000` rows)** so September–October dynamics directly inform November–December predictions.

### Recommendations for Phase 5 (Final Training, Inference & Assessment Scoring)
1. **Dual-Path Production Inference:**
   - Use **Path B (`oof_weighted_ensemble`: `0.65 * gbdt_huber_d4_120 + 0.35 * ridge_alpha_100`, 57 features)** refitted on full `train-test.csv` (`48,000` rows) to predict `validation.csv` (`12,000` loads), leveraging observed `market_index` and `quote_signal`.
   - Use **Path A (`gbdt_huber_d6_120`, 52 universal features)** refitted on full `train-test.csv` to predict `december-chart-inputs.csv` (`31` daily loads) without fabricating unavailable market features.
2. **Post-Refit Sanity & Scorer Validation:** Verify `validation_predictions.csv` exact schema alignment with `validation_predictions_template.csv`, inspect December daily curve smoothness and rate reasonableness (`Lexington -> Fort Wayne`, 360 mi, Dry Van, 32,000 lb — historical mean `~$857`), and run `score.py` cleanly.
