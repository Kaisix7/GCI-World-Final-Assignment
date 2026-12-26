# 10 — Robustness, Calibration, Subgroup Stability & Limitations Analysis

**Project:** Company A Telecommunications Churn Prediction & Profit-Oriented Retention Optimization  
**Source Artifacts:** `artifacts/cv_results.csv`, `artifacts/calibration_metrics.csv`, `artifacts/ablation_results.csv`, `artifacts/feature_importance_stability.csv`, `artifacts/robustness_subgroups.csv`, `artifacts/distribution_shift_ks.csv`, `artifacts/business_robustness_summary.json`.

---

## 1. Cross-Validation Stability & Interval Interpretation

On the 70,000-record training split (`StratifiedKFold`, 5 folds, `random_state=42`):

| Model | Fold 1 | Fold 2 | Fold 3 | Fold 4 | Fold 5 | Mean AUC | SD | Descriptive *t*-95% Interval (*df*=4) | Pooled OOF | PR-AUC | Brier |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **TriBlend_40_35_25** | 0.71303 | 0.71159 | 0.70963 | 0.69870 | 0.70218 | **0.70703** | 0.00625 | [0.69926, 0.71479] | 0.70700 | 0.69627 | 0.21713 |
| **LightGBM_Tuned** | 0.71127 | 0.71119 | 0.70888 | 0.69808 | 0.70300 | **0.70648** | 0.00578 | [0.69931, 0.71366] | 0.70644 | 0.69577 | 0.21715 |
| **XGBoost** | 0.71101 | 0.70916 | 0.70723 | 0.69578 | 0.69956 | **0.70455** | 0.00656 | [0.69641, 0.71269] | 0.70452 | 0.69356 | 0.21779 |
| **CatBoost** | 0.70961 | 0.70705 | 0.70580 | 0.69535 | 0.69660 | **0.70288** | 0.00647 | [0.69485, 0.71091] | 0.70283 | 0.69195 | 0.21847 |
| **RandomForest** | 0.69223 | 0.68916 | 0.68922 | 0.68021 | 0.68053 | **0.68627** | 0.00553 | [0.67941, 0.69314] | 0.68622 | 0.67290 | 0.22459 |
| **ExtraTrees** | 0.66392 | 0.66281 | 0.66490 | 0.65904 | 0.65677 | **0.66149** | 0.00345 | [0.65721, 0.66577] | 0.66143 | 0.63976 | 0.23220 |
| **LogisticRegression_OHE** | 0.66160 | 0.66453 | 0.65951 | 0.65479 | 0.65516 | **0.65912** | 0.00418 | [0.65392, 0.66431] | 0.65907 | 0.63285 | 0.23111 |

- **Consistency across folds:** Fold 4 is consistently the hardest fold for *every* architecture (~`0.011–0.013` lower than Fold 1), indicating shared fold-level sampling variation rather than model instability.
- **Bengio & Grandvalet (2004) caveat:** Because training folds share 80% of records in 5-fold CV (each fold trains on 56k/70k), fold errors are correlated and naive standard errors underestimate true generalization variance. The *t*-intervals above are strictly **descriptive summaries of fold-to-fold spread**, not unbiased inferential CIs.

---

## 2. Paired DeLong Inference on Serialized Test Predictions (`n = 20,000`)

Unlike the original repository (which lacked a saved test-prediction artifact), all test predictions are serialized in `artifacts/test_predictions.csv`, making every paired DeLong test (DeLong et al., 1988) **fully reproducible**:

| Comparison | $\Delta$ ROC-AUC | 95% CI | $z$-stat | $p$-value | Interpretation |
|:---|:---:|:---:|:---:|:---:|:---|
| `TriBlend_40_35_25` vs `LightGBM_Tuned` | `-0.00041` | `[-0.00139, +0.00057]` | `-0.823` | `0.4104` | Not significant — single `LightGBM_Tuned` is numerically slightly higher |
| `LightGBM_Tuned` vs `CatBoost` | `+0.00396` | `[+0.00173, +0.00619]` | `+3.476` | `0.00051` | Statistically significant advantage |
| `LightGBM_Tuned` vs `XGBoost` | `+0.00401` | `[+0.00248, +0.00554]` | `+5.139` | `2.76e-7` | Statistically significant advantage |
| `LightGBM_Tuned` vs `RandomForest` | `+0.01999` | `[+0.01639, +0.02360]` | `+10.871` | `< 1e-16` | Strongly significant advantage |
| `LightGBM_Tuned` vs `LogisticRegression_OHE` | `+0.04359` | `[+0.03850, +0.04868]` | `+16.791` | `< 1e-16` | Strongly significant non-linear advantage |

*Historical disclosure:* The 20,000-record test partition was inspected during earlier exploratory iterations in the original repository. Although strictly frozen throughout `enhanced_research/`, it is **not** a pristine never-seen external test set.

---

## 3. Probability Calibration & Overfitting Audit

Calibration fitted strictly on `X_val` (`10,000`) and evaluated on frozen `X_test` (`20,000`):

| Method | Val Brier | Val LogLoss | Val ECE (10) | Test AUC | Test Brier | Test LogLoss | Test ECE (10) |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **Uncalibrated** | 0.21540 | 0.61873 | 0.00870 | **0.70585** | **0.21712** | **0.62245** | **0.00502** |
| Platt (Sigmoid) | 0.21535 | 0.61851 | 0.00991 | 0.70585 | 0.21715 | 0.62245 | 0.00902 |
| Isotonic | 0.21419 | 0.61530 | 0.00000 | 0.70516 | 0.21750 | 0.62534 | 0.00711 |

**Unfavorable finding disclosed honestly:** Both post-hoc calibrators **slightly degraded Test Brier and Test ECE** relative to the already-well-calibrated raw `LightGBM_Tuned` probabilities (`ECE = 0.00502`). Isotonic regression visibly overfit the 10k validation split (`Val ECE = 0.0000` → `Test ECE = 0.00711`, and dropped AUC by `-0.00069`). **Recommendation:** Keep raw `LightGBM_Tuned` outputs for ranking/scoring under the sample prior, and apply **Bayes prior-odds shift** (Saerens et al., 2002) when translating scores to a different real-world churn base rate.

---

## 4. Feature Ablation & Importance Stability

- **5-fold Gain Importance Rank Stability:** Mean pairwise Spearman `r = 0.9845` (min `0.9799`, max `0.9899`) across 5 folds — highly stable feature rankings.
- **Ablation (`X_val`, `n=10,000`):**
  - `Raw_NoAdj_Only` (109 feats): `0.69925` AUC
  - `Engineered_NoAdj` (150 feats): **`0.71162` AUC** (`+0.01237` genuine engineering lift)
  - `Engineered_NoCliffFlags` (147 feats): **`0.71016` AUC** (sanity check confirms gains are *not* an artifact of adding `months_cliff_*` flags)
  - `Engineered_NoAdj_NoChangeMouRev` (146 feats): **`0.70037` AUC** (`-0.01125` drop — highlights substantial predictive reliance on `change_mou`/`change_rev`, whose exact calendar observation timestamps remain unverified).
- **Hyperparameter / Class-Weight Sensitivity (`X_val`):** Shallow trees (`num_leaves=24, depth=5`) scored `0.70821`; medium regularized (`num_leaves=40, depth=7`) peaked at `0.71162`; deeper (`num_leaves=63, depth=8`) plateaued at `0.71153`; `class_weight="balanced"` gave `0.71134` (no benefit on a ~50/50 split, as expected).

---

## 5. Subgroup Fairness, Calibration & Distribution Shift

- **Income bands (frozen test `n=20,000`):** Nearly identical performance across observed incomes — Low (`1–3`): AUC `0.7084`, gap `-0.16 pp`; Mid (`4–6`): AUC `0.7114`, gap `+0.06 pp`; High (`7–9`): AUC `0.7129`, gap `+0.10 pp`. Lower discrimination on **Missing income** (`n=5,065`, AUC `0.6883`, gap `+0.38 pp`) — warrants monitoring so data-sparse customers are not misprioritized.
- **Tenure cohorts:** Best discrimination in `6–10m` (**`0.7245` AUC**, gap `-0.22 pp`) and `31–61m` (**`0.7088` AUC**); lowest in `17–24m` (`0.6624` AUC, ECE `0.0302`). Mild overprediction (`+2.35 pp`) in `25–30m`.
- **Equipment age:** Strongest discrimination in **`181–365d` (`0.7452` AUC, ECE `0.0117`)** — directly aligned with proactive upgrade outreach before aging devices cross 1 year.
- **Train vs. Test KS Shift Check:** All top 10 numeric features have KS ≤ `0.0106` (`p ≥ 0.0614`), confirming a clean IID stratified split — **however, this does NOT assess real-world temporal drift across months, seasons, or macroeconomic shifts.**

---

## 6. Consolidated Limitations Register

1. **Historical test-set inspection** in the original repository (disclosed honestly throughout).
2. **Balanced sample prior (49.56% churn)** diverges from typical 1.5%–3%/month telecom churn; absolute financial projections depend heavily on the true deployment base rate (prior-shift sensitivity in `08_business_optimization.ipynb`).
3. **No calendar timestamps / temporal validation split:** Random IID splitting cannot measure concept drift or seasonal churn spikes; exact timing of `change_mou`/`change_rev` relative to cancellation is **unverified**.
4. **Data dictionary discrepancy:** `change_mou`/`change_rev` behave as absolute differences (`r = 0.903`, `0.944`), not percentage changes as documented in the course overview.
5. **Missing schema fields:** No contract-type column (limits RQ2) and no treatment/campaign/control column (precludes empirical uplift modeling).
6. **Hypothetical business parameters:** ARPU, contribution margin, discount rate, intervention costs, and save rates are illustrative scenario assumptions — not verified Company A accounting or experimental data.
7. **Discrimination ceiling in investigated space:** Even after leak-free engineering and tuning, Test AUC reaches **`0.70585`** (below `0.72` target mentioned in earlier repo explorations). This does *not* prove `0.72` is mathematically impossible, only that additional behavioral/contract/external signals (e.g., billing disputes, competitor promos, NPS, contract end dates, network telemetry logs) are likely needed for major leaps.
