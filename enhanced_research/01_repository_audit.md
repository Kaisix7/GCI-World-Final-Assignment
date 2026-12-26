# 01 — Complete Repository Audit & Forensic Verification

**Repository:** `https://github.com/Kaisix7/GCI-World-Final-Assignment`  
**Audit Scope:** Full read-only inspection of all files in the repository on commit `04b2187` (`main`). Zero existing files were modified.  
**Audit Date:** 2026-12-26  

---

## 1. Repository Inventory

| Path | Type / Size | Tracked in Git | Role |
|:---|:---|:---:|:---|
| `README.md` | Markdown (23 KB) | Yes | Project overview, headline results, methodology, Omnicampus checklist |
| `requirements.txt` | Text (380 B) | Yes | Python dependency list |
| `.gitignore` | Text (431 B) | Yes | Ignores raw datasets, `features_clean.csv`, `catboost_info/`, caches |
| `src/preprocessing.py` | Python (5.6 KB, 131 lines) | Yes | Raw data loading, row-wise feature engineering, train/val/test imputation & encoding |
| `src/features.py` | Python (1.5 KB, 59 lines) | Yes | Leakage correlation check, train-only collinearity filter (`r > 0.95`), actionable feature list |
| `src/models.py` | Python (2.8 KB, 99 lines) | Yes | Candidate model definitions (5 models) + Tri-Blend helper + evaluation dict |
| `src/cross_validation.py` | Python (6.8 KB, 169 lines) | Yes | 5-fold Stratified CV on 70k training split with within-fold preprocessing |
| `src/financial.py` | Python (15 KB, 301 lines) | Yes | Prospective/retrospective financial calculator & CSV exporter |
| `src/generate_presentation.py` | Python (44 KB, 790 lines) | Yes | FPDF2 15-slide landscape A4 PDF generator |
| `notebooks/analysis.ipynb` | Jupyter (629 KB, 30 cells) | Yes | Primary reproducible analysis notebook (with saved outputs) |
| `notebooks/analysis_executed.ipynb` | Jupyter (629 KB, 30 cells) | Yes | Clean-kernel executed copy |
| `data/raw/Client.csv` | CSV (17 MB, 100k × 50) | No | Raw customer account, demographic, and device table |
| `data/raw/Record.csv` | CSV (29 MB, 100k × 51) | No | Raw usage, billing, call-quality, and `churn` target table |
| `data/processed/features_clean.csv` | CSV (47 MB) | No | Intermediate cleaned feature matrix |
| `data/processed/cv_5fold_train_results.csv` | CSV (705 B) | Yes | 5-fold CV AUC summary across 6 model entries |
| `data/processed/model_comparison.csv` | CSV (453 B) | Yes | Val/Test AUC, Accuracy, F1, Precision, Recall table |
| `data/processed/feature_importance.csv` | CSV (1.9 KB, 121 features) | Yes | LightGBM split/gain feature importance table |
| `data/processed/financial_summary.csv` | CSV (10 KB, 94 rows) | Yes | Prospective & retrospective financial metrics (20k & 100k) |
| `data/processed/oof_predictions_v3.csv` | CSV (5.8 MB, 70k × 7) | Yes | Out-of-fold predictions for LGB V3, XGB V3, CatBoost V3, Tri-Blend |
| `reports/presentation.pdf` | PDF (1.70 MB, 15 slides) | Yes | Final submitted-style slide deck |
| `reports/references.md` | Markdown (15 KB) | Yes | Categorized reference list & AI disclosure |
| `reports/slide_images/slide_01..15.png` | 15 PNGs | Yes | Rendered images of PDF slides |
| `images/*.png` | 19 PNGs | Yes | EDA, ML, SHAP, financial, and A/B power charts (2 superseded duplicates present) |
| `drive-download-20261120T051651Z-1-001/` | Official course files | Partial (`telecom/` ignored) | `README.docx`, `ENG_Company _A_ Dataset Overview.docx`, `tutorial.ipynb`, `final_assignment_tutorial.pdf`, `Sample1.pptx` (15 slides, 10×7.5 in), `Sample2.pptx` (12 slides, 13.33×7.5 in), `telecom/*.csv` |

**Raw Data Integrity Check:** `data/raw/Client.csv` (`sha256: 264a58512dc857ff...`) and `data/raw/Record.csv` (`sha256: 5bd563bb77b35792...`) match the original files in `drive-download-20261120T051651Z-1-001/Final Assignment/telecom/` bit-for-bit.

---

## 2. What Has Already Been Done Correctly (Preserve These Strengths)

1. **Leak-free 3-way split & within-fold CV preprocessing:** `src/cross_validation.py` isolates `X_test` (20k) and `X_val` (10k), runs 5-fold `StratifiedKFold` strictly inside `X_train` (70k), and fits numeric medians, `drop_vce_Mean` threshold, `LabelEncoder`, and `r > 0.95` collinearity dropping inside each training fold.
2. **Reproducible OOF artifact:** Independent check of `data/processed/oof_predictions_v3.csv` confirms 70,000 rows, 0 nulls, 0 duplicate `train_row_idx`, exact reproduction of the `0.50/0.30/0.20` Tri-Blend formula (max abs diff `0.0`), and exact match to `cv_5fold_train_results.csv` to 5 decimal places:
   - Tuned LightGBM V3: `0.70106 ± 0.00556` (folds: `[0.70497, 0.70703, 0.70156, 0.69283, 0.69892]`, pooled OOF: `0.70100`)
   - Tri-Blend Benchmark: `0.70263 ± 0.00566` (folds: `[0.70773, 0.70756, 0.70407, 0.69464, 0.69917]`, pooled OOF: `0.70258`)
   - Tuned XGBoost V3: `0.69967 ± 0.00531` (pooled OOF: `0.69962`)
   - CatBoost V3: `0.69844 ± 0.00589` (pooled OOF: `0.69839`)
3. **Honest test-set history disclosure:** Both `README.md` and `reports/presentation.pdf` disclose that the 20,000 reserved test partition underwent historical exploratory inspection during early iterations.
4. **Prospective vs. retrospective financial separation:** `src/financial.py` explicitly separates forecasts based on summed predicted probabilities (`sum(p)`) from retrospective evaluations based on observed ground-truth labels.
5. **Non-causal SHAP & assumption disclosures:** Deliverables explicitly warn that SHAP is predictive attribution (not causation), that 25%/15% response rates and 50% EBITDA margin are scenario assumptions, and that a randomized controlled trial is required before full rollout.
6. **Zero-code-error reproducibility & PDF compliance:** Existing PDF is 15 slides and 1.70 MB (within the official 15-slide / 10 MB limits), and `notebooks/analysis_executed.ipynb` ran end-to-end without exceptions.

---

## 3. Verified Factual Errors, Bugs & Inconsistencies Found

Every issue below was independently verified against raw CSVs, executed outputs, or source code:

| # | Severity | Location | Claim in Existing Repo | Independently Verified Actual Fact |
|:---:|:---:|:---|:---|:---|
| 1 | **HIGH** | `reports/presentation.pdf` Slide 7 (`src/generate_presentation.py`) | *"New York (47.1%) and New England (46.4%) show lowest churn"* and *"North Florida (52.8%)"* | **Wrong.** Actual `area` churn rates: **New York City = 50.03%** (`n=11,098`), **New England = 51.74%** (`n=5,452`), **North Florida = 52.00%** (`n=4,350`), **California North = 52.11%** (`n=5,913`). Actual lowest regions: **Midwest (45.90%)**, **DC/MD/VA (46.03%)**, **Ohio (46.38%)**. (`NaN`, `n=40`, is 65.00%.) |
| 2 | **HIGH** | `reports/presentation.pdf` Slide 7 | *"Q2 tenure (12-16 months) churn at 55.4% ... churn drops steadily to 44.7% for mature accounts (>30 months) ... intervene at month 10-11"* | **Partially wrong / imprecise.** Actual `months > 30` churn is **48.68%** (`n=13,115`), not 44.7% (43.76% is only `months > 48`, `n=1,074`). Furthermore, month-by-month analysis shows the peak spike is at **month 11 (65.13%, `n=8,029`)** and **month 12 (61.86%, `n=6,033`)**, vs month 9 (28.80%) and month 10 (40.27%)—because `churn` is measured **31–60 days after observation**, intervening at month 10–11 is *already inside* the 1-year contract cliff! |
| 3 | **HIGH** | Prior summaries / framing vs. Official Dataset Overview | "30-day post-observation window" & "49.56% active churn exposure" | Official `ENG_Company _A_ Dataset Overview.docx` defines `churn` as **"Instance of churn between 31-60 days after observation date"**. Moreover, `tutorial.ipynb` explicitly flags that ~50% churn is unusually balanced compared to real-world telecom (1.5–3%/mo or 5–10% typical datasets), strongly indicating case-control/balanced sampling. Applying raw 50/50 probabilities directly to forecast 32,018 fleet churners in 1 month without **prior-shift recalibration** drastically inflates absolute business projections if the real base rate is 1.5–3%/month. |
| 4 | **HIGH** | `src/preprocessing.py` + `src/cross_validation.py` | Nominal categorical encoding (`LabelEncoder`) & `Scaled Logistic Regression` | Nominal features (`area`, `crclscod`, `ethnic`, `marital`, `prizm_social_one`) are label-encoded to alphabetical integers `0..K-1` (unseen → `-1`), imposing **arbitrary ordinality** on `XGBoost`, `CatBoost`, and especially `Scaled Logistic Regression` (crippling LR at `0.6316` CV AUC). |
| 5 | **MEDIUM** | `src/preprocessing.py` | Zero-denominator feature ratios (`+ 1e-6`) | `mou_Mean == 0` occurs in **1,615 rows (1.62%)**, causing `rev_per_mou = rev_Mean / 1e-6` to explode to **$10^7$–$10^8$**; `avg6mou == 0` in 718 rows (0.72%); `attempt_Mean == 0` in 8,160 rows (8.16%); `ovrrev_Mean == 0` in 42,552 rows (42.55%). Also `eqpdays` has **133 negative values** (`min=-5`, silently clipped to 0), `rev_Mean` has 5 negative values (`min=-6.17`), and `totmrc_Mean` has 23 negative values (`min=-26.92`). |
| 6 | **MEDIUM** | `reports/presentation.pdf` Slide 4 & Slide 8 | *"13 collinear >0.95"* and *"remaining 81 numeric features exhibit <5% missingness"* | `notebooks/analysis.ipynb` Cell 15 actually drops **21** collinear features (not 13). Raw data has **79 numeric columns total** (incl. `Customer_ID` and `churn`), of which **4** exceed 5% missingness: `numbcars` (49.37%), `lor` (30.19%), `income` (25.44%), `adults` (23.02%). Only 75 numeric columns (73 predictors) have `<5%` missingness. `dwllsize` missingness is **38.31%** (not 38.4%). |
| 7 | **MEDIUM** | `reports/presentation.pdf` Slide 15 & `README.md` | Red pilot *"Exact unpooled normal MDE is 5.29 pp"* (`N=3,000`, 80/20, 2,400/600) | Independent check yields: for `p0 = 1848/2351 = 0.7860`, **unpooled normal MDE = 5.33 pp** (pooled-$H_0$/unpooled-$H_1$ = **5.52 pp**, naive pooled = **5.24 pp**). For prospective `p0 = 0.7828`, unpooled = **5.36 pp** (pooled-$H_0$/unpooled-$H_1$ = **5.54 pp**). Amber pilot (`N=7,000`, 50/50) **does** match: MDE = **3.31 pp**, power for 3.33 pp = **80.58–80.61%** (actual) / **80.51–80.54%** (prosp). |
| 8 | **MEDIUM** | `src/generate_presentation.py` line 759 (PDF Slide 15) | Citation `[2]` reads: *"Industry ARPU benchmark context (- range)."* | Shell variable expansion stripped `$45-$55` into `(- range)` in the rendered PDF. |
| 9 | **MEDIUM** | `README.md` line 262 | Hardcoded URL `https://gemini.google.com/share/8f3373e04b344d08a5a6c67c1332d860` | Contradicts `reports/references.md` and `notebooks/analysis.ipynb`, which correctly use `[Student to insert verified AI conversation history URL here]`. |
| 10 | **MEDIUM** | `README.md` & `reports/references.md` drift | Stale PDF size (`892 KB`), image count (`12`), mixed baseline AUCs (`0.6968` vs `0.6979` vs `0.69559`), non-sequential ref IDs, missing `[14]–[17]` on Slide 15 | Actual PDF is **1,736 KB (1.70 MB)**; `images/` has **19 PNGs** (including 2 stale files: `14_risk_tier_calibration.png` and `16_financial_comparison_waterfall.png`). `references.md` orders IDs `[1],[7]–[11],[14]–[17],[2]–[4],[6],[12],[13],[5]`. |
| 11 | **LOW** | `notebooks/analysis.ipynb` Cell 20 vs. Slide 10 / `README.md` | Conflicting DeLong & latency numbers | Cell 20 still prints `IN-MEMORY RUNTIME DELONG TEST ... p-value: 0.4097` and latency `1.071 ms` (LGB) / `3.158 ms` (Tri-Blend) / `2.301 ms` (TreeSHAP), while Slide 10 & README report `~0.38–1.08 ms` / `~2.15 ms` / `~1.0 ms`. |
| 12 | **LOW** | `Slide 11` vs. `src/financial.py` | 1-row confusion matrix rounding discrepancy | Slide 11 shows `TP=6,437, FP=3,649, FN=3,475, TN=6,439` (`TP+FP = 10,086`, recall = `64.94%`), whereas `financial.py` has `Red+Amber = 10,085` and `TP = 6,436` (recall = `64.93%`). |
| 13 | **LOW** | `src/financial.py` vs. `notebooks/analysis.ipynb` | Hardcoded rounded `expected_churners` | `financial.py` hardcodes `1840.35, 4563.29, 3529.40`, giving `$5,150,614.50` / `$1,054,857.25` vs. notebook's unrounded `$5,150,620.70` / `$1,054,860.35` ($3–$6 diff). |
| 14 | **LOW** | `requirements.txt` | Missing dependencies & outdated metadata | Missing `catboost`, `scipy`, `pymupdf`, `python-pptx`; says "Winter" instead of "September"; says "Tested with Python 3.12" while current runtime is Python `3.14.5` (`pandas 3.1.1`, `numpy 2.5.4`, `sklearn 1.9.1`, `lightgbm 4.7.0`, `xgboost 3.4.1`, `catboost 1.2.10`, `shap 0.54.1`). |
| 15 | **DATA SCHEMA** | Official `ENG_Company _A_ Dataset Overview.docx` vs. raw values | `change_mou` / `change_rev` described as *"Percentage change"* | Empirically, `change_mou` ranges from `-3,875.0` to `+31,219.25` (`std=276.09`) and correlates **`r = 0.9025`** with `mou_Mean - avg3mou` (vs. `r = 0.1061` with relative `%` change). `change_rev` correlates **`r = 0.9440`** with `rev_Mean - avg3rev` (vs. `r = 0.4445` with relative `%` change). The dictionary description conflicts with the actual numeric scale. |

---

## 4. Scientific & Analytical Gaps (Opportunities for `enhanced_research/`)

1. **Missing contract-type & treatment columns (must disclose honestly):** The dataset contains **no contract-type field** (so RQ2 must be framed honestly using tenure/handset-age proxies) and **no campaign/treatment/control indicator** (so causal uplift modeling cannot be estimated empirically—only designed as a future RCT).
2. **Incomplete model suite & metrics:** Existing repo omits **Random Forest**, **Extra Trees**, **proper One-Hot-Encoded Logistic Regression / Elastic Net**, **PR-AUC**, **Brier score / Log-loss / Calibration curve / ECE**, **Balanced Accuracy**, **profit-maximizing threshold optimization**, and **hyperparameter tuning log**.
3. **No formal multiple-hypothesis-corrected statistical EDA:** Existing EDA only runs a Welch t-test on `eqpdays`. It lacks Mann-Whitney U, Chi-square tests of independence, standardized effect sizes (Cliff's delta / rank-biserial `r`, Cramér's V, Cohen's `d`), confidence intervals, and Benjamini-Hochberg FDR correction across features.
4. **No prior-shift / base-rate sensitivity in business optimization:** Financial scenarios blindly apply the 49.56% balanced-sample base rate as if it were a monthly fleet churn rate. Adding **Bayes prior-odds recalibration** (2%/mo, 5%/mo, 10%/mo vs. raw 49.56% sample rate) transforms the business case into a truly defensible consulting recommendation.
5. **Limited explainability & robustness analysis:** Existing repo has one SHAP summary plot and one gain bar chart. It lacks SHAP dependence plots, waterfall explanations for representative customers (Red/Amber/Green), segment-level SHAP comparisons, fold-to-fold feature importance stability, subgroup fairness/calibration audits (by `area`, `tenure`, `income`, `hnd_price`), and distribution-shift checks.
6. **Weak literature grounding:** Existing `reports/references.md` has industry overview pages rather than deep peer-reviewed telecom churn, imbalanced classification, probability calibration, profit-oriented retention (EMP / Verbeke et al.), SHAP, and uplift modeling papers.

---

## 5. What Should NOT Be Changed

1. **Every single original file** in the root repository (`src/`, `notebooks/`, `reports/`, `data/`, `images/`, `README.md`, `requirements.txt`, `drive-download-.../`).
2. **The honest historical test-set disclosure** (never falsely claim the 20k test split was never inspected in earlier repo history).
3. **The non-causal framing of observational ML & SHAP.**
4. **The transparency of hypothetical business assumptions** (ARPU, EBITDA margin, retention response rates).
5. **The `oof_predictions_v3.csv` artifact** (reproducible reference benchmark to compare against our upgraded models on identical splits).
