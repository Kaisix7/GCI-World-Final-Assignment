# An Explainable Machine Learning Framework for Telecom Customer Churn Prediction and Profit-Oriented Retention Optimization

**Author:** Karina B.  
**Programme:** GCI World 2026 September Final Assignment — Enhanced Research Upgrade (`enhanced_research/`)  
**Date:** December 2026  

---

## 1. Abstract

Customer churn erodes recurring revenue in saturated telecommunications markets, yet conventional churn-prediction studies often suffer from three recurring weaknesses: (i) evaluating models solely on rank discrimination (ROC-AUC) while ignoring probability calibration and retention unit economics, (ii) treating balanced benchmark samples (~50% churn) as if they reflected live-fleet base rates (~1.5%–5%/month), and (iii) conflating predictive feature importance with causal treatment effectiveness. This study develops a reproducible, leakage-free, explainable machine learning and profit-oriented retention framework on Company A's 100,000-subscriber dataset (`churn`: 31–60 days post-observation, 49.56% sample prevalence). Addressing verified data-hygiene defects in an earlier baseline pipeline—zero-denominator ratio explosions, unflagged negative readings, nominal-to-ordinal encoding bias, and informative missingness—lifts 5-fold cross-validation ROC-AUC across **every** model family (`LogisticRegression_OHE`: `0.63164` → **`0.65912`**, `+0.02748`; `LightGBM_Tuned`: `0.70106` → **`0.70648 ± 0.00578`**; `XGBoost`: `0.69967` → **`0.70455`**; `CatBoost`: `0.69844` → **`0.70288`**). On the frozen 20,000-record test partition *(disclosed as having undergone historical exploratory inspection in the original repository)*, single-model `LightGBM_Tuned` achieves **`0.70585` ROC-AUC**, **`0.69741` PR-AUC**, **`0.21712` Brier score**, and **`0.00502` ECE (10-bin)**—statistically indistinguishable from a 3-model ensemble (`TriBlend_40_35_25`: `0.70544`, DeLong `p = 0.4104`) while significantly outperforming `CatBoost` (`p = 0.00051`), `XGBoost` (`p = 2.76e-7`), `RandomForest` (`p < 1e-16`), and `LogisticRegression_OHE` (`p < 1e-16`). TreeSHAP analysis (5-fold gain rank stability Spearman `r = 0.9845`) identifies equipment age (`eqpdays`), recent usage change (`change_mou_rel_approx`), tenure (`months`), and relative usage (`mou_vs_life_avg`) as primary predictive signals—alongside a sharp Month 11–12 tenure cliff (`65.13%` / `61.86%`). Crucially, Bayes prior-odds shift analysis (Saerens et al., 2002) reveals that a fixed high-volume `$80`/`$15` campaign profitable under the 49.56% sample prior (`+$828.8k` net DCF) **destroys value (`-$559k` to `-$1.08M`)** under realistic 2%–10% churn priors. An expected-value-optimal policy (`Offer only when E[DCF Profit] > 0`) restores positive returns across every prior regime. Because no treatment/control data exist, causal uplift is not claimed; a stratified Phase 1 RCT is specified as the mandatory gate before full-fleet deployment.

---

## 2. Keywords

Telecommunications churn prediction; LightGBM; Explainable AI (TreeSHAP); Probability calibration; Prior probability shift; Expected Maximum Profit; Uplift modeling; Randomized controlled trials.

---

## 3. Introduction

Subscription telecommunications providers operate in mature, capital-intensive markets where subscriber retention protects recurring cash flow and network utilization. Retaining even 5% more customers can raise profits by 25%–95% in loyalty-driven businesses (Reichheld & Schefter, 2000), and wireless churn modeling tournaments demonstrate that even modest predictive improvements translate into meaningful economic differences when coupled with disciplined targeting (Neslin et al., 2006). At the same time, recent marketing science cautions against **blindly targeting the highest-risk subscribers**: Ascarza (2018) proved in field experiments that risk scores measure baseline defection probability—not campaign responsiveness—creating "retention futility" when high-risk customers are already disengaged. This paper therefore integrates rigorous statistical EDA, leak-free ML benchmarking, calibration and prior-shift correction, TreeSHAP explainability, profit-oriented policy optimization, and a causal RCT validation plan into one coherent scientific pipeline.

---

## 4. Problem Statement

Company A possesses 100,000 historical subscriber records with rich usage, billing, call-quality, demographic, and handset telemetry, but lacks a validated, profit-oriented retention decision framework. The core operational question is:

> *Which subscribers face the highest 31–60 day churn risk, which observable signals reliably predict risk without leakage, how should retention offers be allocated under uncertain real-world churn base rates, and what experimental evidence is required before committing full-fleet spend?*

---

## 5. Research Objectives

1. Perform a forensic audit of Company A's dataset, documentation, and an existing repository baseline (`01_repository_audit.md`, `04_dataset_audit.ipynb`).
2. Test churn associations formally using non-parametric and parametric hypothesis tests with effect sizes and FDR control (`05_exploratory_research.ipynb`).
3. Build a strictly leak-free, multi-family ML benchmark with proper encoding, calibration, threshold optimization, and serialized DeLong inference (`06_machine_learning.ipynb`).
4. Quantify global, local, dependence, segment, and cross-fold stability explanations via TreeSHAP without causal overclaiming (`07_explainable_ai.ipynb`).
5. Optimize retention budgets under **Bayes prior-odds shift** and DCF CLV assumptions, clearly separating observed data from hypothetical scenarios (`08_business_optimization.ipynb`).
6. Assess uplift-modeling feasibility and design a statistically powered Phase 1 RCT (`09_causal_research.md`, `10_robustness_analysis.md`).

---

## 6. Research Questions

- **RQ1:** Which customer, usage, billing, and device characteristics are most strongly associated with churn?
- **RQ2:** How do contract types relate to customer churn? *(Scoping note: no contract-type column exists; investigated via tenure/device-age proxies.)*
- **RQ3:** How does customer tenure (`months`) relate to churn probability?
- **RQ4:** How do monthly charges (`rev_Mean`, `totmrc_Mean`, `ovrrev_Mean`) relate to customer retention?
- **RQ5:** Which customer segments exhibit the highest churn risk?
- **RQ6:** Which numeric and categorical differences remain statistically significant after Benjamini–Hochberg FDR correction, and which carry meaningful effect sizes?

---

## 7. Literature Review

This research builds on 27 verified academic references (`03_literature_review.md`), spanning:
- **Telecom churn benchmarks:** Neslin et al. (2006), Coussement & Van den Poel (2008), Verbeke et al. (2012).
- **CLV & retention economics:** Reichheld & Schefter (2000; note correction removing unverified 5–7× attribution), Gupta et al. (2004).
- **ML algorithms:** Breiman (2001), Geurts et al. (2006), Chen & Guestrin (2016), Ke et al. (2017), Prokhorenkova et al. (2018), Pedregosa et al. (2011).
- **Imbalance & evaluation:** Chawla et al. (2002), Burez & Van den Poel (2009), Saito & Rehmsmeier (2015).
- **Calibration & prior shift:** Niculescu-Mizil & Caruana (2005), Guo et al. (2017), Saerens et al. (2002).
- **Explainable AI:** Lundberg & Lee (2017), Lundberg et al. (2020), Rudin (2019).
- **Profit optimization & causal uplift:** Verbraken et al. (2013), Gutiérrez & Gérardy (2017), Ascarza (2018), Künzel et al. (2019).
- **Statistical inference:** DeLong et al. (1988), Benjamini & Hochberg (1995), Bengio & Grandvalet (2004).

Industry reports (CTIA, GSMA Intelligence, Ericsson, FCC, McKinsey) are cited strictly for macro context—never as empirical Company A facts.

---

## 8. Dataset Description & Forensic Audit

- **Files:** `Client.csv` (`100,000 × 50`, SHA-256 `264a5851...`) and `Record.csv` (`100,000 × 51`, SHA-256 `5bd563bb...`), verified bit-for-bit against the official course archive. Merged 1:1 on `Customer_ID` → **`100,000 × 100`** (`0` duplicate IDs, `0` duplicate rows).
- **Target (`churn`):** `50,438` stayers (`50.44%`), `49,562` churners (`49.56%`), `0` missing. Officially defined as **"Instance of churn between 31-60 days after observation date."**
- **Missingness (43 columns):** Three exceed 35% (`numbcars` `49.37%`, `dwllsize` `38.31%`, `HHstatin` `37.92%`); three numeric predictors sit at 23%–30% (`lor` `30.19%`, `income` `25.44%`, `adults` `23.02%`). Several demographic fields share an identical 1,732-row co-missing block, and absence correlates with churn (MNAR).
- **Anomalies & zero denominators:** `eqpdays < 0` (`133` rows, `min = -5`), `totmrc_Mean < 0` (`23` rows, `min = -26.92`), `rev_Mean < 0` (`5` rows, `min = -6.17`), `avg6rev < 0` (`3` rows, `min = -2.0`). Zero values occur in `mou_Mean` (`1,615` rows, `1.62%`), `attempt_Mean` (`8,160`), `avg6mou` (`718`), and `ovrrev_Mean` (`42,552`).
- **Dictionary discrepancy:** `ENG_Company _A_ Dataset Overview.docx` describes `change_mou` and `change_rev` as *percentage changes*, yet raw values correlate far more strongly with **absolute differences** (`r = 0.9025` vs `0.1061` for `change_mou`; `r = 0.9440` vs `0.4445` for `change_rev`).
- **Schema gaps:** **No contract-type column** and **no treatment/campaign/control column**. One category (`crclscod = 'ZF'`) appears in test but not train.

---

## 9. Methodology

1. **Leak-free partitioning:** Stratified 70/10/20 split (`random_state=42`): Train `70,000`, Val `10,000`, Frozen Test `20,000`. *(Historical disclosure: the 20k test split underwent exploratory inspection in the original repository; it remained strictly frozen throughout all new `enhanced_research/` experiments.)*
2. **Feature engineering (`src/pipeline.py`):** Drops `Customer_ID`, `numbcars`, `dwllsize`, `HHstatin`, and billing-adjustment columns (`adjrev`, `adjmou`, `adjqty`, `r > 0.998` with lifetime totals). Adds 13 missingness indicators, negative-value flags (clipping `eqpdays < 0` to `0` after flagging), safe division returning `NaN` on zero denominators (eliminating `1e-6` explosions), lifecycle ratios, usage/revenue trends vs. 3m/6m/lifetime averages, overage ratios, and friction counts (**150 predictors: 131 numeric, 19 categorical**).
3. **Model-appropriate encoding:** Median imputation + `StandardScaler` + `OneHotEncoder(handle_unknown="ignore", min_frequency=25)` for `LogisticRegression_OHE`, `RandomForest`, and `ExtraTrees`; train-vocabulary **native categoricals** for `XGBoost` (`enable_categorical=True`), `CatBoost` (`cat_features`), and `LightGBM_Tuned`.
4. **Validation & calibration:** 5-fold Stratified CV on Train (`70k`), controlled hyperparameter sweep and ablations on Val (`10k`), Platt & Isotonic calibration fitted on Val (`10k`), single-pass final scoring on Frozen Test (`20k`) with serialized `test_predictions.csv` for reproducible paired DeLong tests.
5. **Reproducibility:** Fixed seeds (`42`), Python `3.14.5`, pinned packages (`requirements.txt`), serialized models/predictions/summaries in `enhanced_research/artifacts/`.

---

## 10. Exploratory Data Analysis & 11. Statistical Findings

- **RQ1 (Strongest associations):**
  - *Numeric (Mann-Whitney U, Cliff's δ, Cohen's d):* `eqpdays` (`δ = +0.1480`, `d = +0.2268`; churner mean `421.1d` vs. stayer `363.3d`), `hnd_price` (`δ = -0.1169`, `d = -0.2075`), `totmrc_Mean` (`δ = -0.0849`), `mou_opkv_Mean` (`δ = -0.0825`), `mou_cvce_Mean` (`δ = -0.0814`), `mou_Mean` (`δ = -0.0790`).
  - *Categorical (Chi-square, Cramér's V):* `hnd_webcap` (`V = 0.0910`), `crclscod` (`V = 0.0813`), `asl_flag` (`V = 0.0694`), `ethnic` (`V = 0.0650`), `dualband` (`V = 0.0540`), `area` (`V = 0.0523`).
- **RQ2 (Contract type):** **Not directly testable** without contract metadata; tenure/device-age proxies indicate a renewal-window pattern consistent with ~12-month terms, *unverified*.
- **RQ3 (Tenure cliff):** Churn rises from `28.80%` (month 9) and `40.27%` (month 10) to **`65.13%` at month 11 (`n = 8,029`)** and **`61.86%` at month 12 (`n = 6,033`)**, then declines gradually to `48.68%` past month 30 (`n = 13,115`). Because `churn` covers 31–60 days post-observation, month-11 observations correspond to ~month-12–13 cancellations.
- **RQ4 (Monthly charges):** Base recurring charge (`totmrc_Mean`, `δ = -0.0849`) and voice engagement (`mou_Mean`, `δ = -0.0790`) separate better than raw monthly revenue (`rev_Mean` medians: `$48.88` stay vs. `$47.49` churn).
- **RQ5 (Highest-risk segments):** Geographic spread is **11.0 pp** (excl. `n=40` missing at `65.00%`): **Northwest/Rocky Mountain (`56.91%`)** and **South Florida (`53.36%`)** highest; **Midwest (`45.90%`)**, **DC/MD/VA (`46.03%`)**, and **Ohio (`46.38%`)** lowest *(correcting original Slide 7's erroneous NY `50.03%` and New England `51.74%` claims)*. Two-way `eqpdays × months` heatmap identifies >60% churn clusters in older handsets at months 11–12.
- **RQ6 (Multiple testing):** **68 of 77** numeric and **16 of 21** categorical tests pass BH-FDR `q < 0.05`, illustrating why large-`n` analysis must emphasize **effect sizes** over p-values alone.

---

## 12. Machine Learning Experiments & 13. Model Evaluation

### A. 5-Fold Stratified CV (`n = 70,000`) — Enhanced vs. Original Baseline

| Model | Orig. Repo CV AUC | **Enhanced CV AUC (Mean ± SD)** | Pooled OOF AUC | Mean PR-AUC | Mean Brier | Mean LogLoss |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|
| `TriBlend_40_35_25` | 0.70263 | **0.70703 ± 0.00625** | 0.70700 | 0.69627 | 0.21713 | 0.62295 |
| **`LightGBM_Tuned`** | 0.70106 | **0.70648 ± 0.00578** | 0.70644 | 0.69577 | 0.21715 | 0.62289 |
| `XGBoost` | 0.69967 | **0.70455 ± 0.00656** | 0.70452 | 0.69356 | 0.21779 | 0.62440 |
| `CatBoost` | 0.69844 | **0.70288 ± 0.00647** | 0.70283 | 0.69195 | 0.21847 | 0.62601 |
| `RandomForest` | — | **0.68627 ± 0.00553** | 0.68622 | 0.67290 | 0.22459 | 0.63989 |
| `ExtraTrees` | — | **0.66149 ± 0.00345** | 0.66143 | 0.63976 | 0.23220 | 0.65668 |
| `LogisticRegression_OHE` | 0.63164 | **0.65912 ± 0.00418** | 0.65907 | 0.63285 | 0.23111 | 0.65502 |

### B. Frozen Test Set Performance (`n = 20,000`, Single Pass, `t = 0.50`)

| Model | Val AUC | **Test AUC** | **Test PR-AUC** | **Brier** | **ECE (10)** | **Bal. Acc.** | **F1** |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **`LightGBM_Tuned` (Champion)** | **0.71162** | **0.70585** | 0.69741 | **0.21712** | **0.00502** | 0.64475 | 0.64291 |
| `TriBlend_40_35_25` | 0.71054 | 0.70544 | **0.69796** | 0.21731 | 0.00846 | **0.64604** | **0.64368** |
| `CatBoost` | 0.70532 | 0.70190 | 0.69492 | 0.21845 | 0.01266 | 0.64359 | 0.64120 |
| `XGBoost` | 0.70820 | 0.70184 | 0.69402 | 0.21831 | 0.00513 | 0.64197 | 0.63871 |
| `RandomForest` | 0.68930 | 0.68586 | 0.67479 | 0.22429 | 0.03097 | 0.63102 | 0.63178 |
| `ExtraTrees` | 0.66395 | 0.66270 | 0.64385 | 0.23180 | 0.04143 | 0.61788 | 0.62129 |
| `LogisticRegression_OHE` | 0.65926 | 0.66226 | 0.64025 | 0.23000 | 0.00840 | 0.61667 | 0.61555 |

**Reproducible Paired DeLong Tests (`test_predictions.csv`):**
- `LightGBM_Tuned` vs. `TriBlend_40_35_25`: `diff = +0.00041`, `p = 0.4104` *(not significant — single model wins on parsimony, AUC, Brier, and ECE)*.
- `LightGBM_Tuned` vs. `CatBoost`: `diff = +0.00396`, `p = 0.00051`.
- `LightGBM_Tuned` vs. `XGBoost`: `diff = +0.00401`, `p = 2.76e-7`.
- `LightGBM_Tuned` vs. `RandomForest`: `diff = +0.01999`, `p < 1e-16`.
- `LightGBM_Tuned` vs. `LogisticRegression_OHE`: `diff = +0.04359`, `p < 1e-16`.

**Calibration:** Uncalibrated `LightGBM_Tuned` (`Brier = 0.21712`, `ECE = 0.00502`) outperformed both Platt scaling (`Brier = 0.21715`, `ECE = 0.00902`) and Isotonic regression (`Brier = 0.21750`, `ECE = 0.00711`, `AUC = 0.70516`, showing validation overfitting).

**Ablation (`Val n=10k`):** Raw no-`adj*` (`109` feats) = `0.69925` → Engineered (`150` feats) = **`0.71162`** (`+0.01237`) → Without cliff flags (`147` feats) = **`0.71016`** → Without `change_mou`/`change_rev` (`146` feats) = `0.70037` (`-0.01125`).

---

## 14. Explainable AI

Exact TreeSHAP on `n = 4,000` validation subscribers (`base log-odds ≈ -0.018`, 5-fold gain rank stability **Spearman `r = 0.9845` [`0.9799, 0.9899`]`) identifies:
1. `eqpdays` (`0.1834` mean |SHAP|) — older devices strongly elevate predicted churn log-odds.
2. `change_mou_rel_approx` (`0.1802`) — relative usage shifts drive large bidirectional adjustments *(temporal caveat applies)*.
3. `months` (`0.1269`) and `months_cliff_11_12` (`0.0712`) — capture the non-monotonic Month 11–12 cliff.
4. `mou_vs_life_avg` (`0.1000`), `hnd_price` (`0.0830`), `crclscod` (`0.0794`), `lor` (`0.0707`), `area` (`0.0692`), `totmrc_Mean` (`0.0640`), `drop_vce_Mean` (`0.0542`), `overage_mou_ratio` (`0.0444`).

Individual Red/Amber/Green profile plots and segment-level heatmaps (`07_explainable_ai.ipynb`) enable operational agents to see *why* a subscriber is flagged—strictly framed as **predictive associations, not proven causal effects**.

---

## 15. Business Optimization & 16. Financial Analysis

*Explicit assumptions (hypothetical scenarios, NOT verified Company A facts):* `ARPU = $50/mo` (`$45–$55`), `18-month` horizon, `50%` contribution/EBITDA margin (`40%–55%`), `10%` annual discount rate → **Gross LTV = `$900.00`**, **Undiscounted Margin CLV = `$450.00`**, **DCF Margin CLV = `$417.65`**. Unit offer costs: `$80` Red (handset + concierge), `$15` Amber (automated digital plan right-sizing). Save rates: Conservative (`12%`/`8%`), Base (`25%`/`15%`), Optimistic (`32%`/`20%`).

### A. Fixed Top-Tier Strategy Fails Under Realistic Low Churn Priors (Fleet `N = 100,000`)

| Assumed Churn Prior | Scenario | Campaign Cost | Exp. Retained | Net Margin Contrib. | Margin ROI | **Net DCF Contrib.** |
|:---:|:---|:---:|:---:|:---:|:---:|:---:|
| **2%** (real-world low) | Base | $1,250,400 | 410.3 | **-$1,065,782** | -85.2% | **-$1,079,055** |
| **5%** (real-world mid) | Base | $1,250,400 | 934.6 | **-$829,852** | -66.4% | **-$860,085** |
| **10%** (elevated) | Base | $1,250,400 | 1,655.7 | **-$505,338** | -40.4% | **-$558,901** |
| **49.56%** (raw sample) | Conservative | $1,683,125 | 3,056.8 | -$692,726 | -41.2% | -$763,925 |
| **49.56%** (raw sample) | **Base** | $1,683,125 | 6,014.4 | **+$1,023,375** | +60.8% | **+$828,804** |
| **49.56%** (raw sample) | Optimistic | $1,683,125 | 7,868.3 | **+$2,601,188** | +154.6% | **+$2,293,188** |

### B. EV-Optimal Policy Restores Positive ROI Across Every Prior Regime (`E[DCF Profit] > 0`, Base Params)

| Prior Churn Rate | Opt. Red ($80) | Opt. Amber ($15) | No Offer ($0) | Optimal Cost | **Net DCF Contrib.** | **DCF ROI** |
|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **2%** | 0 | 150 | 99,850 | $2,250 | **+$368** | **+16.4%** |
| **5%** | 0 | 3,085 | 96,915 | $46,275 | **+$15,451** | **+33.4%** |
| **10%** | 0 | 10,235 | 89,765 | $153,525 | **+$76,628** | **+49.9%** |
| **49.56%** | 0 | 90,310 | 9,690 | $1,354,650 | **+$1,655,257** | **+122.2%** |

**Key strategic insight:** Under the base save-rate assumptions (`r_Red = 25%`, `r_Amber = 15%`), the high-cost `$80` Red offer is **never** EV-dominant over the `$15` Amber offer at any probability `p` because the marginal gain `(0.25 - 0.15) × p × $417.65 = $41.77·p` never exceeds the marginal cost `$80 - $15 = $65`! Only if a Phase 1 RCT proves substantially higher incremental lift for handset upgrades (e.g., `r_Red - r_Amber > 15.6 pp` at `p = 1.0`) or lower subsidy cost should `$80` offers be deployed.

---

## 17. Robustness Analysis

Full details in `10_robustness_analysis.md`:
- **Subgroup fairness/calibration:** Virtually equal performance across observed income bands (`Low`: `0.7084`, `Mid`: `0.7114`, `High`: `0.7129`; ECE `0.008–0.017`); slightly weaker on Missing income (`0.6883`).
- **Lifecycle sweet spot:** Highest discrimination in **`eqp_band 181–365d` (`AUC = 0.7452`)** and **`tenure 6–10m` (`AUC = 0.7245`)**—precisely ahead of the Month 11–12 cliff.
- **IID shift check:** Max KS = `0.0106` (`p ≥ 0.0614`) across top 10 features (confirms clean split; does not test temporal drift).

---

## 18. Discussion

Three major lessons emerge beyond incremental AUC gains:
1. **Data hygiene beats hype:** Properly encoding categoricals (`+0.0275` LR AUC) and eliminating zero-division artifacts + adding missingness indicators (`+0.0124` Val AUC) yielded far larger, cleaner improvements than stacking three GBDTs (`+0.0004` non-significant test delta).
2. **Base-rate blindness is a silent financial hazard:** Ignoring the ~50/50 balanced sample prior leads executives to massively over-budget high-cost offers. Bayes prior-odds adjustment turns a fragile business case into a resilient, EV-positive decision policy.
3. **Prediction must precede—not replace—causation:** Following Ascarza (2018), Company A must validate *which offers actually persuade* via a Phase 1 RCT before scaling spend or training Phase 2 uplift meta-learners.

---

## 19. Limitations

1. **Historical test-set inspection** in the original repository (disclosed honestly; frozen in `enhanced_research/`).
2. **No calendar timestamps** — cannot run out-of-time validation or verify exact lag of `change_mou`/`change_rev` relative to cancellation.
3. **Unknown true deployment churn rate** and **data dictionary mismatch** for `change_mou`/`change_rev`.
4. **Missing contract-type and campaign/treatment columns** — RQ2 scoped to proxies; empirical uplift infeasible.
5. **Hypothetical financial assumptions** (ARPU, margin, discount rate, unit costs, save rates) require replacement with Company A accounting & RCT measurements.
6. **AUC ceiling in current feature set:** Test AUC `0.70585` (below `0.72`) suggests richer external/behavioral logs (billing disputes, competitor offers, NPS, contract end dates, network telemetry) are required for step-change accuracy improvements.

---

## 20. Conclusion

We deliver a fully reproducible, leakage-free, explainable churn-prediction and profit-optimization framework (`LightGBM_Tuned`: `0.70648` CV AUC, `0.70585` Test AUC, `0.00502` ECE) paired with a disciplined business recommendation: **start with a low-cost, EV-targeted Phase 1 RCT focused on pre-cliff (months 9–10) and aging-handset (`181–365d+`) cohorts**, replace hypothetical save rates with measured causal lift, and transition to Phase 2 uplift modeling (`X-learner` / Causal Forests) only once randomized outcomes exist.

---

## 21. References

Full annotated bibliography with verified DOIs and URLs appears in [`03_literature_review.md`](03_literature_review.md) (27 academic references `[R1]–[R27]`, 5 qualified industry sources `[I1]–[I5]`, 3 local course documents `[C1]–[C3]`).
