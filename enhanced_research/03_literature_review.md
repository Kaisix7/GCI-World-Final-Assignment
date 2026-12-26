# 03 — Literature Review & Verified Reference Synthesis

**Project:** Company A Telecommunications Churn Prediction & Profit-Oriented Retention Optimization  
**Purpose:** Synthesize real, independently verified peer-reviewed academic literature, clearly separated from industry reports, course materials, and hypothetical scenario assumptions. Every DOI and URL listed below was checked via web lookup during this research upgrade.

---

## Summary of Literature Coverage

| Research Theme | Verified Peer-Reviewed Sources | Key Takeaway Applied in `enhanced_research/` |
|:---|:---|:---|
| 1. Telecom churn prediction benchmarks | Neslin et al. (2006); Coussement & Van den Poel (2008); Verbeke et al. (2012) | Model choice directly affects retention profitability; tree/logistic baselines are competitive; benchmark AUC alone misses business value |
| 2. Customer behavior & retention economics | Gupta et al. (2004); Reichheld & Schefter (2000) | Retention elasticity strongly impacts firm value; CLV must be modeled carefully and distinguished from gross revenue |
| 3. Ensemble & tree-based ML methods | Breiman (2001); Geurts et al. (2006); Chen & Guestrin (2016); Ke et al. (2017); Prokhorenkova et al. (2018) | Controlled comparison of bagging (RF, Extra Trees) and boosting (XGBoost, LightGBM, CatBoost) against properly encoded Logistic Regression |
| 4. Imbalanced classification & evaluation | Chawla et al. (2002); Burez & Van den Poel (2009); Saito & Rehmsmeier (2015) | Use PR-AUC alongside ROC-AUC; do not blindly oversample; recognize when a dataset is already balanced (case-control sampling) |
| 5. Probability calibration & prior shift | Niculescu-Mizil & Caruana (2005); Guo et al. (2017); Saerens et al. (2002) | Measure Brier score, Log-loss, and ECE; apply Platt/isotonic calibration; **adjust 50/50 probabilities for real-world base rates via Bayes prior-odds shift** |
| 6. Explainable AI & SHAP | Lundberg & Lee (2017); Lundberg et al. (2020); Rudin (2019) | Pair TreeExplainer local/global explanations with transparent linear baselines; treat SHAP strictly as predictive attribution, never causation |
| 7. Profit-driven retention optimization | Verbraken et al. (2013) | Evaluate classifiers via Expected Maximum Profit Criterion (EMPC) and cost-sensitive thresholds, not only AUC or 0.50 accuracy |
| 8. Causal inference & uplift modeling | Gutiérrez & Gérardy (2017); Ascarza (2018); Künzel et al. (2019) | **High churn risk ≠ high treatment responsiveness ("retention futility").** Without randomized treatment/control data, design an RCT before claiming lift |
| 9. Statistical validation & multiple testing | DeLong et al. (1988); Benjamini & Hochberg (1995); Bengio & Grandvalet (2004) | Apply BH-FDR correction for exploratory testing; treat CV fold variance as descriptive due to overlapping training folds |

---

## Part I — Peer-Reviewed Academic Literature

### 1. Telecom Customer Churn Prediction

**[R1] Neslin, S. A., Gupta, S., Kamakura, W., Lu, J., & Mason, C. H. (2006).** *Defection Detection: Measuring and Understanding the Predictive Accuracy of Customer Churn Models.* **Journal of Marketing Research**, 43(2), 204–211.  
- **DOI:** https://doi.org/10.1509/jmkr.43.2.204  
- **Methodology:** Multi-team churn modeling tournament on a shared wireless carrier dataset with out-of-time validation databases.  
- **Relevance to Project:** Demonstrates that modest differences in predictive accuracy between churn models translate into substantial profit differences in retention campaigns, while also warning that modeling decisions (variable selection, estimation method) matter more than complexity alone. Directly motivates our controlled, leakage-free comparison in `06_machine_learning.ipynb`.

**[R2] Coussement, K., & Van den Poel, D. (2008).** *Churn prediction in subscription services: An application of support vector machines while comparing two parameter-selection techniques.* **Expert Systems with Applications**, 34(1), 313–327.  
- **DOI:** https://doi.org/10.1016/j.eswa.2006.09.038  
- **Methodology:** Empirical comparison of SVMs, random forests, and logistic regression on subscription churn using cross-validated hyperparameter selection.  
- **Relevance to Project:** Reinforces careful, validation-only hyperparameter tuning and evaluating multiple model families on identical subscription-churn splits. *(Note: Corrected from an earlier unverified mention of "Coussement & De Bock 2013".)*

**[R3] Verbeke, W., Dejaeger, K., Martens, D., Hur, J., & Baesens, B. (2012).** *New insights into churn prediction in the telecommunication sector: A profit driven data mining approach.* **European Journal of Operational Research**, 218(1), 211–229.  
- **DOI:** https://doi.org/10.1016/j.ejor.2011.09.031  
- **Methodology:** Benchmarks 21 classification techniques across 11 real-world telecom datasets using both statistical metrics and profit-based evaluation.  
- **Relevance to Project:** Establishes that standard accuracy/AUC rankings diverge from optimal profit rankings in telecom churn. Informs our threshold optimization and cost-benefit framing in `06_machine_learning.ipynb` and `08_business_optimization.ipynb`.

### 2. Customer Lifetime Value & Retention Economics

**[R4] Reichheld, F. F., & Schefter, P. (2000).** *E-loyalty: Your secret weapon on the web.* **Harvard Business Review**, 78(4), 105–113.  
- **URL:** https://hbr.org/2000/07/e-loyalty-your-secret-weapon-on-the-web  
- **Type:** Practitioner business journal (Harvard Business Review; not a peer-reviewed econometrics journal, categorized separately from empirical ML papers).  
- **Verified Finding & Correction:** Reports that retaining 5% more customers can boost profits by **25%–95%** in e-business settings, and that acquiring online customers was 20%–30% more expensive than traditional offline channels. **Correction to Original Repo:** The original repository attributed a "5–7× acquisition-vs-retention cost multiplier" to this article; that exact multiplier is **not** confirmed in our primary-source check of Reichheld & Schefter (2000) and is therefore **not** cited to them in `enhanced_research/`.

**[R5] Gupta, S., Lehmann, D. R., & Stuart, J. A. (2004).** *Valuing Customers.* **Journal of Marketing Research**, 41(1), 7–18.  
- **DOI:** https://doi.org/10.1509/jmkr.41.1.7.25084  
- **Methodology:** Analytical CLV-based valuation framework applied to five firms using public cohort and retention data.  
- **Relevance to Project:** Connects retention rate improvements to discounted cash-flow customer value rather than naive undiscounted gross revenue (`ARPU × months`). Motivates modeling both **contribution margin** and **undiscounted vs. discounted CLV** in `08_business_optimization.ipynb`.

### 3. Machine Learning Algorithms

**[R6] Breiman, L. (2001).** *Random Forests.* **Machine Learning**, 45(1), 5–32.  
- **DOI:** https://doi.org/10.1023/A:1010933404324  
- **Relevance:** Theoretical foundation for bagged randomized decision trees included as a non-boosting ensemble benchmark in `06_machine_learning.ipynb`.

**[R7] Geurts, P., Ernst, D., & Wehenkel, L. (2006).** *Extremely randomized trees.* **Machine Learning**, 63(1), 3–42.  
- **DOI:** https://doi.org/10.1007/s10994-006-6226-1  
- **Relevance:** Foundation for Extra Trees classifier evaluated alongside Random Forest to test variance reduction via random split thresholds.

**[R8] Chen, T., & Guestrin, C. (2016).** *XGBoost: A Scalable Tree Boosting System.* **Proceedings of the 22nd ACM SIGKDD International Conference on Knowledge Discovery and Data Mining**, 785–794.  
- **DOI:** https://doi.org/10.1145/2939672.2939785  
- **Relevance:** Second-order gradient boosting with regularization and sparsity-aware split finding; evaluated in our 6-model benchmark.

**[R9] Ke, G., Meng, Q., Finley, T., Wang, T., Chen, W., Ma, W., Ye, Q., & Liu, T.-Y. (2017).** *LightGBM: A Highly Efficient Gradient Boosting Decision Tree.* **Advances in Neural Information Processing Systems (NeurIPS 30)**, 3146–3154.  
- **URL:** https://papers.nips.cc/paper/2017/hash/6449f44a102fde848669bdd9eb6b76fa-Abstract.html  
- **Relevance:** Leaf-wise histogram GBDT with GOSS and EFB; serves as both the original project's Champion architecture and a core benchmark model.

**[R10] Prokhorenkova, L., Gusev, G., Vorobev, A., Dorogush, A. V., & Gulin, A. (2018).** *CatBoost: unbiased boosting with categorical features.* **Advances in Neural Information Processing Systems (NeurIPS 31)**, 6638–6648.  
- **URL:** https://papers.nips.cc/paper/2018/hash/14491b756b3a51daac41c24863285549-Abstract.html  
- **Relevance:** Ordered boosting and oblivious trees designed to mitigate target leakage/prediction shift on categorical variables.

**[R11] Pedregosa, F., et al. (2011).** *Scikit-learn: Machine Learning in Python.* **Journal of Machine Learning Research**, 12, 2825–2830.  
- **URL:** https://jmlr.csail.mit.edu/papers/v12/pedregosa11a.html  
- **Relevance:** Reference software implementation for `Pipeline`, `ColumnTransformer`, `OneHotEncoder`, `StratifiedKFold`, calibration, and evaluation metrics.

### 4. Imbalanced Classification & Evaluation Metrics

**[R12] Chawla, N. V., Bowyer, K. W., Hall, L. O., & Kegelmeyer, W. P. (2002).** *SMOTE: Synthetic Minority Over-sampling Technique.* **Journal of Artificial Intelligence Research**, 16, 321–357.  
- **DOI:** https://doi.org/10.1613/jair.953  
- **Relevance:** Establishes synthetic oversampling for severe class imbalance; explains why we explicitly **do not** apply SMOTE to Company A's already-balanced 49.56%/50.44% dataset (and instead analyze class-weight sensitivity transparently).

**[R13] Burez, J., & Van den Poel, D. (2009).** *Handling class imbalance in customer churn prediction.* **Expert Systems with Applications**, 36(3), 4626–4636.  
- **DOI:** https://doi.org/10.1016/j.eswa.2008.05.027  
- **Relevance:** Shows that balanced 50-50 downsampling is not always necessary for AUC and emphasizes threshold-independent metrics (AUC, Lift) alongside cost-sensitive learning.

**[R14] Saito, T., & Rehmsmeier, M. (2015).** *The Precision-Recall Plot Is More Informative than the ROC Plot When Evaluating Binary Classifiers on Imbalanced Datasets.* **PLOS ONE**, 10(3), e0118432.  
- **DOI:** https://doi.org/10.1371/journal.pone.0118432  
- **Relevance:** Motivates reporting **PR-AUC (Average Precision)** alongside ROC-AUC, particularly when translating results to imbalanced real-world deployment populations (e.g., 2%–5% monthly churn).

### 5. Probability Calibration & Prior-Shift Adjustment

**[R15] Niculescu-Mizil, A., & Caruana, R. (2005).** *Predicting good probabilities with supervised learning.* **Proceedings of the 22nd International Conference on Machine Learning (ICML)**, 625–632.  
- **DOI:** https://doi.org/10.1145/1102351.1102430  
- **Relevance:** Demonstrates how boosted trees, random forests, and linear models differ in probability calibration and compares Platt scaling vs. isotonic regression. Directly informs our calibration benchmark in `06_machine_learning.ipynb`.

**[R16] Guo, C., Pleiss, G., Sun, Y., & Weinberger, K. Q. (2017).** *On Calibration of Modern Neural Networks.* **Proceedings of the 34th International Conference on Machine Learning (ICML), PMLR 70**, 1321–1330.  
- **URL:** https://proceedings.mlr.press/v70/guo17a.html  
- **Relevance:** Formalizes **Expected Calibration Error (ECE)** and reliability diagrams used to audit probability quality in `06_machine_learning.ipynb` and `10_robustness_analysis.md`.

**[R17] Saerens, M., Latinne, P., & Decaestecker, C. (2002).** *Adjusting the outputs of a classifier to new a priori probabilities: a simple procedure.* **Neural Computation**, 14(1), 21–41.  
- **DOI:** https://doi.org/10.1162/089976602753284446  
- **Relevance:** **Critical for Company A.** When a classifier is trained on a ~50/50 balanced (case-control) sample and deployed on a fleet with a much lower real-world churn prior (e.g., 2%–10%), Bayes prior-odds adjustment corrects posterior probabilities without retraining. Applied directly in `08_business_optimization.ipynb`.

### 6. Explainable AI & Interpretability

**[R18] Lundberg, S. M., & Lee, S.-I. (2017).** *A Unified Approach to Interpreting Model Predictions.* **Advances in Neural Information Processing Systems (NeurIPS 30)**, 4765–4774.  
- **URL:** https://papers.nips.cc/paper/2017/hash/8a20a8621978632d76c43dfd28b67767-Abstract.html  
- **Relevance:** Axiomatic game-theoretic framework unifying additive feature attribution (SHAP).

**[R19] Lundberg, S. M., et al. (2020).** *From local explanations to global understanding with explainable AI for trees.* **Nature Machine Intelligence**, 2, 56–67.  
- **DOI:** https://doi.org/10.1038/s42256-019-0138-9  
- **Relevance:** Introduces **TreeExplainer** for exact polynomial-time SHAP values on tree ensembles, enabling global summaries, dependence plots, and individual waterfall explanations in `07_explainable_ai.ipynb`.

**[R20] Rudin, C. (2019).** *Stop explaining black box machine learning models for high stakes decisions and use interpretable models instead.* **Nature Machine Intelligence**, 1, 206–215.  
- **DOI:** https://doi.org/10.1038/s42256-019-0048-x  
- **Relevance:** Provides a crucial scientific counterweight: post-hoc explanations are approximations and do not guarantee causal fidelity. Motivates evaluating a properly specified, inherently interpretable **One-Hot-Encoded Logistic Regression** baseline alongside boosted trees.

### 7. Profit-Oriented Retention Optimization

**[R21] Verbraken, T., Verbeke, W., & Baesens, B. (2013).** *A Novel Profit Maximizing Metric for Measuring Classification Performance of Customer Churn Prediction Models.* **IEEE Transactions on Knowledge and Data Engineering**, 25(5), 961–973.  
- **DOI:** https://doi.org/10.1109/TKDE.2012.50  
- **Relevance:** Introduces the **Expected Maximum Profit Criterion (EMPC)** for churn prediction, directly linking predicted probability rankings, retention offer cost, customer CLV, and uncertain retention acceptance rates. Adapted directly into our profit-curve optimization in `06_machine_learning.ipynb` and `08_business_optimization.ipynb`.

### 8. Causal Inference & Uplift Modeling

**[R22] Gutiérrez, P., & Gérardy, J.-Y. (2017).** *Causal Inference and Uplift Modeling: A Review of the Literature.* **Proceedings of Machine Learning Research (PMLR)**, 67, 1–14.  
- **URL:** https://proceedings.mlr.press/v67/gutierrez17a.html  
- **Relevance:** Unifies uplift modeling as heterogeneous treatment effect (HTE) estimation requiring both treatment and control observations; directly explains why uplift cannot be computed from Company A's observational-only dataset.

**[R23] Ascarza, E. (2018).** *Retention Futility: Targeting High-Risk Customers Might Be Ineffective.* **Journal of Marketing Research**, 55(1), 80–98.  
- **DOI:** https://doi.org/10.1509/jmr.16.0163  
- **Relevance:** Seminal field-experiment evidence (including wireless telecom) showing that the highest-churn-risk customers are often **not** the most persuadable ("retention futility"), and that risk-based targeting can waste budget or even increase churn. Forms the core intellectual bridge between our predictive PoC and our proposed Phase 1 RCT (`09_causal_research.md`).

**[R24] Künzel, S. R., Sekhon, J. S., Bickel, P. J., & Yu, B. (2019).** *Metalearners for estimating heterogeneous treatment effects using machine learning.* **Proceedings of the National Academy of Sciences (PNAS)**, 116(10), 4156–4165.  
- **DOI:** https://doi.org/10.1073/pnas.1804597116  
- **Relevance:** Defines S-, T-, and X-learners for post-pilot uplift estimation once randomized treatment/control data are collected in Phase 1.

### 9. Statistical Testing & Validation Rigor

**[R25] DeLong, E. R., DeLong, D. M., & Clarke-Pearson, D. L. (1988).** *Comparing the areas under two or more correlated receiver operating characteristic curves: a nonparametric approach.* **Biometrics**, 44(3), 837–845.  
- **DOI:** https://doi.org/10.2307/2531595  
- **Relevance:** Non-parametric paired test for comparing correlated ROC-AUCs on the same evaluation records.

**[R26] Benjamini, Y., & Hochberg, Y. (1995).** *Controlling the false discovery rate: a practical and powerful approach to multiple testing.* **Journal of the Royal Statistical Society: Series B (Methodological)**, 57(1), 289–300.  
- **DOI:** https://doi.org/10.1111/j.2517-6161.1995.tb02031.x  
- **Relevance:** Controls the False Discovery Rate (FDR) when testing dozens of churn-associated features simultaneously in `05_exploratory_research.ipynb`.

**[R27] Bengio, Y., & Grandvalet, Y. (2004).** *No unbiased estimator of the variance of K-fold cross-validation.* **Journal of Machine Learning Research**, 5, 1089–1105.  
- **URL:** https://www.jmlr.org/papers/v5/grandvalet04a.html  
- **Relevance:** Explains why overlapping CV training folds correlate fold errors, meaning fold standard deviations describe empirical variability rather than unbiased independent confidence intervals.

---

## Part II — Industry Reports (Clearly Distinguished from Peer-Reviewed Research)

| ID | Source | Verified URL | Scope & Qualification |
|:---:|:---|:---|:---|
| [I1] | **CTIA (2024).** *Annual Wireless Industry Survey* | https://www.ctia.org/ | Tracks macro U.S. wireless connections and record data traffic (132.5 trillion MB in 2024 per public highlights). Detailed postpaid ARPU tables are behind the paid *Wireless Industry Indices Report*; therefore **ARPU = \$50/month is treated as an illustrative scenario parameter**, not an exact CTIA table citation. |
| [I2] | **GSMA Intelligence (2024).** *The Mobile Economy 2024* & consumer switching survey | https://www.gsmaintelligence.com/ | Consumer survey highlights ~1 in 7 (~14%) mobile users switching providers over 12 months (~1.2%/month). Does **not** publish a universal 1.5–3.0% monthly carrier churn metric; hence 2%–5%/month are used explicitly as **illustrative prior-shift sensitivity scenarios**. |
| [I3] | **Ericsson (2024).** *Ericsson Mobility Report* | https://www.ericsson.com/en/reports-and-papers/mobility-report | Provides macro context on 5G migration and handset upgrade cycles. Does **not** report `eqpdays`; the 300–400+ day churn elevation is an **empirical finding from Company A's dataset**. |
| [I4] | **FCC (2024).** *2024 Communications Marketplace Report (FCC 24-136)* | https://www.fcc.gov/document/2024-communications-marketplace-report | Defines churn as a competition indicator and tracks hard/soft data-cap overages. Does **not** establish causality for Company A's overage variables. |
| [I5] | **McKinsey & Company (2023).** *Why AI-enabled customer service is key to scaling telco personalization* | https://www.mckinsey.com/industries/technology-media-and-telecommunications/our-insights/why-ai-enabled-customer-service-is-key-to-scaling-telco-personalization | Advocates unified next-best-experience retention engines combining service and commercial context. Does **not** supply empirical 25%/15% campaign save rates for Company A. |

---

## Part III — Official Course Materials (Local Workspace Files, Not Public URLs)

- **[C1]** GCI World (2026). *Final Assignment README (`README.docx`).* Local file in `drive-download-20261120T051651Z-1-001/Final Assignment/`.
- **[C2]** GCI World (2026). *Company A Dataset Overview (`ENG_Company _A_ Dataset Overview.docx`).* Local file.
- **[C3]** GCI World (2026). *Final Assignment Tutorial (`tutorial.ipynb` & `final_assignment_tutorial.pdf`).* Local files.

---

## Part IV — Uncited / Hypothetical Scenario Assumptions

Clearly flagged whenever used in `08_business_optimization.ipynb`, `11_final_research_report.md`, and `12_final_presentation.pptx`:
1. **Monthly ARPU (\$50 base; \$40–\$60 sensitivity)** and **discount rate (10% annual)** for DCF CLV calculations.
2. **Gross/EBITDA contribution margin (50% base; 30%–65% sensitivity)** — unverified Company A internal figure.
3. **Intervention unit costs (\$80 high-touch handset/concierge; \$15 automated digital offer)** — illustrative consulting assumptions.
4. **Retention save / uplift rates** — conservative/base/optimistic scenarios (NOT empirically observed in the dataset).
5. **Real-world deployment base churn rate (2%, 5%, 10% vs. 49.56% raw sample)** — modeled via Bayes prior-odds adjustment (Saerens et al., 2002 [R17]) because the true Company A population rate is not disclosed.
