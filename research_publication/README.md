# An Explainable Machine Learning Framework for Telecommunications Customer Churn Prediction and Profit-Oriented Retention Optimization

**Author:** Karina B.  
**Role:** Independent Researcher  
**Date:** December 2026  
**Status:** Unpublished research manuscript

[Read or download the complete manuscript](FINAL_RESEARCH_MANUSCRIPT.pdf).

## Table of Contents

- [Abstract](#abstract)
- [Research Objectives](#research-objectives)
- [Dataset](#dataset)
- [Methodology](#methodology)
- [Main Quantitative Results](#main-quantitative-results)
- [Explainable AI and TreeSHAP](#explainable-ai-and-treeshap)
- [Calibration and Prior Probability Shift](#calibration-and-prior-probability-shift)
- [Financial Scenario Analysis](#financial-scenario-analysis)
- [Limitations](#limitations)
- [Ethical and Methodological Considerations](#ethical-and-methodological-considerations)
- [Reproducibility](#reproducibility)
- [Citation](#citation)
- [Disclaimer](#disclaimer)

## Abstract

This study develops an explainable machine-learning framework for telecommunications churn prediction and scenario-based retention planning. It analyzes 100,000 U.S. wireless subscriber records, with churn defined as attrition 31–60 days after the observation date. The reported research-sample churn prevalence is 49.56%; it is not an estimate of churn across Company A’s full customer base. Six individual model families and a three-model blend were assessed using training-set cross-validation, a validation partition, and a 20,000-record test partition. `LightGBM_Tuned` was selected as the single-model champion based on validation performance and operational parsimony. TreeSHAP was used to interpret predictive signals. Financial projections apply probability calibration and hypothetical prior-shift scenarios; they are not observed campaign outcomes or causal uplift estimates. The test partition had historical exploratory inspection and is not presented as independent external validation.

## Research Objectives

1. Audit the dataset and define a temporally bounded churn prediction target.
2. Compare candidate classification models using discrimination and probability-quality measures.
3. Examine calibration and the implications of hypothetical differences between sample and target-population churn prevalence.
4. Interpret model predictions using Explainable AI (XAI) and TreeSHAP, while distinguishing predictive attribution from causal explanation.
5. Estimate retention economics under explicit assumptions and propose a prospective randomized trial to measure actual treatment effects.

## Dataset

The analysis merges the course-provided `Client.csv` and `Record.csv` tables into 100,000 subscriber records with 100 columns. The binary target denotes churn during days 31–60 after the observation date. There are 49,562 churn observations, corresponding to 49.56% prevalence in this research sample. This class prevalence must not be interpreted as Company A’s fleet-wide churn rate.

The reported stratified split contains 70,000 training records, 10,000 validation records, and 20,000 test records, with `random_state=42` and no `Customer_ID` overlap. The test partition was historically inspected during earlier repository development. Although it is reported as a frozen internal holdout for the study’s final model evaluations, that history prevents treating it as a wholly untouched, independent external confirmation set.

The course-provided raw CSVs are excluded from Git by the repository’s `.gitignore`; the analysis scripts expect local source files. Derived analysis artifacts are available in the repository. Access, reuse, or redistribution of the source data remains subject to the course’s terms.

## Methodology

Preprocessing and feature engineering are implemented in [`pipeline.py`](../enhanced_research/src/pipeline.py). The pipeline excludes `Customer_ID` from model inputs, removes identified high-missingness and leakage-prone adjustment fields, constructs derived features, and uses safe division for ratio features. Candidate models include `LogisticRegression_OHE`, `RandomForest`, `ExtraTrees`, `XGBoost`, `CatBoost`, and `LightGBM_Tuned`, together with the `TriBlend_40_35_25` ensemble. The training partition uses five-fold cross-validation; model tuning and selection are reported as based on training cross-validation and validation results.

`LightGBM_Tuned` was designated the single-model champion despite the blend’s slightly higher mean cross-validation ROC-AUC. The blend’s mean CV ROC-AUC was 0.70703 (SD = 0.00625), compared with 0.70648 (SD = 0.00578) for LightGBM. On the validation partition, LightGBM had the higher ROC-AUC (0.71162 versus 0.71054) and lower Brier score (0.21540 versus 0.21581); it also offered a single-model implementation. The manuscript reports that this selection preceded formal evaluation of the test partition, while explicitly disclosing earlier exploratory inspection of that partition. The saved score files do not independently establish the chronology of the selection.

Test results are therefore final internal-holdout evaluations of the reported models, not independent external validation. Pairwise DeLong p-values are nominal and unadjusted; no multiple-comparison correction was applied.

## Main Quantitative Results

| Evaluation | Model | ROC-AUC | PR-AUC | Brier score | ECE |
|---|---|---:|---:|---:|---:|
| Five-fold training CV (mean ± SD) | `LightGBM_Tuned` | 0.70648 ± 0.00578 | 0.69577 | 0.21715 | — |
| Five-fold training CV (mean ± SD) | `TriBlend_40_35_25` | 0.70703 ± 0.00625 | 0.69627 | 0.21713 | — |
| Validation | `LightGBM_Tuned` | 0.71162 | 0.70607 | 0.21540 | — |
| Test internal holdout | `LightGBM_Tuned` | 0.70585 | 0.69741 | 0.21712 | 0.00502 |
| Test internal holdout | `TriBlend_40_35_25` | 0.70544 | 0.69796 | 0.21731 | 0.00846 |

ECE is the reported 10-bin expected calibration error for test metrics. Dashes indicate values not reported in the corresponding saved summary, not zero. The test comparison between the blend and LightGBM did not show a statistically significant ROC-AUC difference (DeLong *p* = 0.4104, nominal and unadjusted).

## Explainable AI and TreeSHAP

TreeSHAP was used to summarize the LightGBM model’s feature attributions. Equipment age (`eqpdays`), relative recent usage change (`change_mou_rel_approx`), tenure (`months`), and relative usage intensity (`mou_vs_life_avg`) were among the leading predictive signals reported. These attributions describe the model’s behavior; they do not establish that a feature causes churn.

The reported mean pairwise Spearman correlation of 0.9845 measures five-fold cross-fold rank stability of **LightGBM gain-importance rankings**. It is not a measure of SHAP-attribution stability.

## Calibration and Prior Probability Shift

Uncalibrated LightGBM scores were used for ranking and risk-tier assignment. Platt-adjusted probabilities were used as inputs to financial modeling. In the saved test results, uncalibrated scores had Brier = 0.21712 and ECE = 0.00502; Platt-adjusted probabilities had Brier = 0.21715 and ECE = 0.00902. These results do not establish that calibration improved test-set probability quality.

Financial analyses adjust probabilities to hypothetical target churn priors using a Bayes prior-odds adjustment:

$$
O_{\text{sample}}(x)=\frac{\hat p_{\text{sample}}(x)}{1-\hat p_{\text{sample}}(x)},\qquad
O_{\text{target}}(x)=O_{\text{sample}}(x)
\frac{\pi_{\text{target}}/(1-\pi_{\text{target}})}
{\pi_{\text{sample}}/(1-\pi_{\text{sample}})},\qquad
\hat p_{\text{target}}(x)=\frac{O_{\text{target}}(x)}{1+O_{\text{target}}(x)}.
$$

This adjustment assumes **prior probability shift** (also called label shift): the class-conditional feature distributions remain unchanged while class prevalence changes. That assumption was not established for Company A. The 2%, 5%, and 10% priors below are hypothetical scenarios, not measured company churn rates.

## Financial Scenario Analysis

The financial model uses an 18-month horizon, $50 monthly ARPU, a 50% margin, a 10% annual discount rate, and $80 Red / $15 Amber offer costs. The base scenario assumes save rates of 25% for Red and 15% for Amber. All outputs are modeled expectations under those assumptions—not observed campaign outcomes, causal effects, or demonstrated uplift.

The fixed policy assigns Red to the top 10% and Amber to the next 30% in the hypothetical 2%, 5%, and 10% prior scenarios; for the 49.56% research-sample prior it uses the reported score thresholds of 0.70 and 0.50. The expected-value (EV)-optimal policy evaluates the modeled expected discounted value of each offer for each customer and assigns the offer with the highest positive expected value, or no offer when neither offer has positive expected value. These are distinct decision rules, and neither has been validated in a live campaign.

| Assumed churn prior | Fixed-policy net DCF contribution | EV-optimal net DCF contribution | EV-optimal DCF ROI |
|---:|---:|---:|---:|
| 2% (scenario) | −$1,079,055 | $368 | 16.37% |
| 5% (scenario) | −$860,085 | $15,451 | 33.39% |
| 10% (scenario) | −$558,901 | $76,628 | 49.91% |
| 49.56% (research-sample prevalence) | $828,804 | $1,655,257 | 122.19% |

DCF means discounted cash flow; ROI means return on investment. These base-scenario values are reproduced from the saved scenario and policy artifacts. Results are sensitive to the assumed churn prior, save rates, customer value, discount rate, and offer costs. The positive projections do not demonstrate realized profitability or uplift.

## Limitations

- The 49.56% class prevalence belongs to the research sample and may not represent Company A’s full customer base.
- The test partition underwent historical exploratory inspection; it is not an untouched independent external validation set.
- The chronology of Champion Model selection is reported in the manuscript but cannot be independently confirmed from saved score files alone.
- The prior-shift correction depends on an unverified label-shift assumption.
- Financial projections depend on explicit scenario inputs and are not observed campaign results.
- The dataset contains no treatment/control assignment or randomized campaign outcomes; causal retention uplift cannot be estimated from these data.
- The reported validation ECE for isotonic regression is measured on the same validation data used to fit that calibrator and is therefore an in-sample diagnostic, not independent evidence of calibration performance.
- The available analysis does not provide external validation on a later period or another carrier.

## Ethical and Methodological Considerations

The manuscript uses course-provided subscriber data and does not redistribute the raw CSVs. Customer risk scores and SHAP values should be interpreted as predictive outputs, not causal explanations or deterministic judgments about individuals. Any operational use would require appropriate authorization, privacy and governance review, monitoring across relevant customer groups, and prospective evaluation.

The proposed next step is a prospective, stratified randomized controlled trial before deployment. The manuscript’s Amber-segment baseline, *p*₀ = 58.93%, is the observed churn proportion within the defined test-split risk segment; it is neither the overall sample prevalence nor a randomized control-group or verified live-fleet rate.

## Reproducibility

The repository provides analysis code, experiment configuration, environment requirements, and derived result files:

- [Experiment configuration](../enhanced_research/experiment_config.json)
- [Pinned analysis environment](../enhanced_research/requirements.txt)
- [Feature pipeline](../enhanced_research/src/pipeline.py)
- [Model experiments](../enhanced_research/src/run_ml_experiments.py)
- [SHAP analysis](../enhanced_research/src/run_shap_analysis.py)
- [Business robustness analysis](../enhanced_research/src/run_business_robustness.py)
- [Saved model metrics](../enhanced_research/artifacts/final_metrics.csv)
- [Saved CV results](../enhanced_research/artifacts/cv_results.csv)
- [Calibration metrics](../enhanced_research/artifacts/calibration_metrics.csv)
- [SHAP global importance](../enhanced_research/artifacts/shap_global_importance.csv)
- [Gain-importance stability](../enhanced_research/artifacts/feature_importance_stability.csv)
- [Prior-shift scenarios](../enhanced_research/artifacts/business_scenarios_prior_shift.csv)
- [EV-optimal policy results](../enhanced_research/artifacts/optimal_policy_by_prior.csv)

The manuscript records Python 3.14.5, `random_state=42`, and the package versions listed in the requirements file. The raw source CSVs are gitignored and are not included in the public repository; reproducing data-dependent model fitting therefore requires authorized access to those course-provided inputs. The saved derived artifacts support inspection of the reported results without implying that the full pipeline can be rerun from this publication folder alone.

## Citation

Karina B. (2026, December). *An explainable machine learning framework for telecommunications customer churn prediction and profit-oriented retention optimization* [Unpublished research manuscript]. Independent Researcher. [PDF](FINAL_RESEARCH_MANUSCRIPT.pdf).

## Disclaimer

This repository presents an unpublished independent research manuscript. It does not claim journal publication, peer review, a DOI, or endorsement by Company A. Financial figures are assumption-dependent model projections and must not be represented as observed campaign outcomes or causal uplift.
