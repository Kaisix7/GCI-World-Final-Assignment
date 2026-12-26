from __future__ import annotations

import json
import os
from pathlib import Path

import pandas as pd
from fpdf import FPDF
from PIL import Image as PILImage
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import PP_ALIGN
from pptx.util import Inches, Pt

ENH_DIR = Path(__file__).resolve().parent.parent
FIG_DIR = ENH_DIR / "figures"
ART_DIR = ENH_DIR / "artifacts"

NAVY = (15, 39, 71)
BLUE = (30, 64, 175)
TEAL = (15, 118, 110)
RED = (185, 28, 28)
LIGHT = (241, 245, 249)
LIGHT_GREEN = (236, 253, 245)
LIGHT_AMBER = (255, 251, 235)
BORDER = (203, 213, 225)
DARK = (15, 23, 42)
MUTED = (71, 85, 105)
WHITE = (255, 255, 255)


def load_data():
    with open(ART_DIR / "dataset_audit_summary.json") as f:
        audit = json.load(f)
    with open(ART_DIR / "eda_summary.json") as f:
        eda = json.load(f)
    with open(ART_DIR / "ml_summary.json") as f:
        ml = json.load(f)
    with open(ART_DIR / "shap_summary.json") as f:
        shp = json.load(f)
    with open(ART_DIR / "business_robustness_summary.json") as f:
        biz = json.load(f)
    cv_df = pd.read_csv(ART_DIR / "cv_results.csv")
    fin_df = pd.read_csv(ART_DIR / "final_metrics.csv")
    cal_df = pd.read_csv(ART_DIR / "calibration_metrics.csv")
    abl_df = pd.read_csv(ART_DIR / "ablation_results.csv")
    sc_df = pd.read_csv(ART_DIR / "business_scenarios_prior_shift.csv")
    opt_df = pd.read_csv(ART_DIR / "optimal_policy_by_prior.csv")
    return audit, eda, ml, shp, biz, cv_df, fin_df, cal_df, abl_df, sc_df, opt_df


def build_slides_spec():
    audit, eda, ml, shp, biz, cv_df, fin_df, cal_df, abl_df, sc_df, opt_df = load_data()
    lgb_cv = cv_df.loc[cv_df["Model"] == "LightGBM_Tuned"].iloc[0]
    lgb_te = fin_df.loc[fin_df["Model"] == "LightGBM_Tuned"].iloc[0]
    lr_cv = cv_df.loc[cv_df["Model"] == "LogisticRegression_OHE"].iloc[0]
    tb_te = fin_df.loc[fin_df["Model"] == "TriBlend_40_35_25"].iloc[0]
    dl_tb = ml["delong_test_serialized"]["TriBlend_vs_LightGBM_Test"]
    sc_49_base = sc_df[(sc_df["Prior_Churn_Rate"] > 40) & (sc_df["Scenario"] == "Base")].iloc[0]
    sc_2_base = sc_df[(sc_df["Prior_Churn_Rate"] == 2.0) & (sc_df["Scenario"] == "Base")].iloc[0]
    opt_5 = opt_df[opt_df["Prior_Pct"] == 5.0].iloc[0]
    opt_49 = opt_df[opt_df["Prior_Pct"] > 40].iloc[0]

    slides = [
        {
            "type": "title",
            "title": "Explainable Churn Prediction &\nProfit-Oriented Retention Optimization",
            "subtitle": "Company A Telecommunications — Enhanced Research Upgrade (PoC)",
            "meta": "GCI World 2026 September Final Assignment  |  Author: Karina B.  |  December 2026",
            "tagline": f"100,000 Subscribers  |  LightGBM_Tuned: {lgb_cv['Mean_ROC_AUC']:.4f} CV AUC, {lgb_te['Test_ROC_AUC']:.4f} Test AUC, {lgb_te['Test_ECE10']:.4f} ECE  |  15 Slides",
        },
        {
            "type": "kpis",
            "title": "Executive Summary: Rigorous ML Meets Real-World Retention Economics",
            "subtitle": "Key Verified Upgrades Over Original Baseline & Strategic Decision Mandate",
            "kpis": [
                ("Champion CV ROC-AUC", f"{lgb_cv['Mean_ROC_AUC']:.4f}", f"+{lgb_cv['Mean_ROC_AUC']-0.70106:.4f} vs orig. V3"),
                ("Frozen Test ROC-AUC", f"{lgb_te['Test_ROC_AUC']:.4f}", f"PR-AUC {lgb_te['Test_PR_AUC']:.4f}"),
                ("Calibration (Test ECE)", f"{lgb_te['Test_ECE10']:.4f}", f"Brier {lgb_te['Test_Brier']:.4f}"),
                ("OHE Linear Jump", f"{lr_cv['Mean_ROC_AUC']:.4f}", "+0.0275 vs LabelEnc"),
                ("5-Fold SHAP Stability", f"r = {shp['fold_rank_spearman_mean']:.3f}", "Spearman rank corr."),
                ("EV-Optimal @ 5% Prior", f"+${opt_5['Opt_Net_DCF_Fleet_USD']/1000:.1f}k", f"ROI {opt_5['Opt_DCF_ROI_Pct']:.1f}% (vs -$860k fixed)"),
            ],
            "box_title": "Core Consulting Conclusion",
            "box_body": (
                "1. Technical Breakthrough: Fixing zero-division explosions, nominal encoding bias, and MNAR missingness lifted every model family (+0.0044 to +0.0275 CV AUC) with zero leakage.\n"
                "2. Strategic Discovery: Because the dataset is balanced (~49.56% churn), a fixed $80/$15 campaign profitable on sample rates (+$829k DCF) LOSES -$559k to -$1.08M under realistic 2%-10% churn priors. Switching to EV-optimal targeting (Offer only if E[DCF Profit] > 0) restores positive ROI across every regime.\n"
                "3. Causal Gate: Zero treatment/control data exist; run a Phase 1 RCT before full-fleet rollout."
            ),
            "cite": "[R1, R3, R17, R21, R23] — Test split historically inspected in original repo; strictly frozen here.",
        },
        {
            "type": "two_col_text",
            "title": "Research Problem, Questions & Literature Foundation",
            "subtitle": "Grounding Company A's PoC in Peer-Reviewed Churn, Calibration & Causal Research",
            "left_title": "Core Questions (RQ1-RQ6)",
            "left_body": (
                "- RQ1: Which features show the largest churn separation?\n"
                "- RQ2: Contract types vs. churn? (DISCLOSED: No contract column exists; tenure proxies used.)\n"
                "- RQ3: How does tenure (months) shape churn risk?\n"
                "- RQ4: How do monthly charges vs. usage relate to retention?\n"
                "- RQ5: Which segments carry the highest churn risk?\n"
                "- RQ6: Which differences survive BH-FDR correction with meaningful effect sizes?"
            ),
            "right_title": "Key Peer-Reviewed Pillars (27 Verified)",
            "right_body": (
                "- Churn & Profit: Neslin et al. (2006), Verbeke et al. (2012), Verbraken et al. (2013) [EMPC], Gupta et al. (2004) [CLV].\n"
                "- Imbalance & Calibration: Burez & Van den Poel (2009), Saito & Rehmsmeier (2015) [PR-AUC], Guo et al. (2017) [ECE], Saerens et al. (2002) [Prior Shift].\n"
                "- Explainability: Lundberg et al. (2020) [TreeSHAP], Rudin (2019).\n"
                "- Causal / Uplift: Ascarza (2018) [Retention Futility], Kunzel et al. (2019) [Meta-learners]."
            ),
            "bottom_title": "Note on Loyalty Economics & Market Context",
            "bottom_body": (
                "Reichheld & Schefter (2000) report 5% higher retention boosts profit 25%-95% (earlier repo's 5-7x CAC claim was not confirmed in that paper and was removed). "
                "Industry reports (CTIA, GSMA ~14%/yr switching, Ericsson, FCC, McKinsey) frame macro context only; $50 ARPU and 50% margin are explicit scenario assumptions."
            ),
            "cite": "Sources: [R1-R5, R13-R24, R26], [I1-I5]. Full DOIs in 03_literature_review.md.",
        },
        {
            "type": "img_plus_text",
            "title": "Dataset Audit: Balanced 31-60d Target, MNAR Gaps & Dictionary Mismatch",
            "subtitle": "Forensic Inspection of Client.csv + Record.csv (100,000 x 100, SHA-256 Verified Bit-for-Bit)",
            "images": [("audit_02_missingness_and_mnar.png", 0.62)],
            "side_title": "Verified Forensic Findings",
            "side_body": (
                "- Target churn: 50,438 stay (50.44%) / 49,562 churn (49.56%), 0 missing. Official window: 31-60 days post-observation.\n\n"
                "- Informative Missingness: 3 cols >35% (numbcars 49.4%, dwllsize 38.3%, HHstatin 37.9%); 1,732-row co-missing demographic block shows churn gaps -> explicit indicators kept.\n\n"
                "- Anomalies Fixed: eqpdays < 0 (133 rows, min=-5), rev_Mean < 0 (5), totmrc_Mean < 0 (23), mou_Mean == 0 (1,615 rows).\n\n"
                "- Dictionary Mismatch: change_mou/rev track ABSOLUTE diffs (r=0.903 / 0.944), not % changes!"
            ),
            "cite": "Source: Company A raw CSVs [C2]; full audit in 04_dataset_audit.ipynb.",
        },
        {
            "type": "img_plus_text",
            "title": "RQ1 & RQ6: Device Age, Price & Base Plan Lead Effect Sizes (FDR-Controlled)",
            "subtitle": "With n = 100,000, Standardized Effect Sizes (Cliff's delta, Cramer's V) Matter Far More Than p-Values",
            "images": [("eda_01_numeric_effect_sizes.png", 0.56)],
            "side_title": "Statistical Highlights (n = 100,000)",
            "side_body": (
                "- Multiple Testing (BH-FDR q < 0.05): 68/77 numeric and 16/21 categorical features reach significance due to large n.\n\n"
                "- Top Numeric (Cliff's delta / Cohen's d):\n"
                "  eqpdays: +0.148 / +0.227 (421d vs 363d)\n"
                "  hnd_price: -0.117 / -0.207\n"
                "  totmrc_Mean: -0.085 (plan charge)\n"
                "  mou_opkv_Mean: -0.083 | mou_cvce: -0.081\n\n"
                "- Top Categorical (Cramer's V):\n"
                "  hnd_webcap (0.091), crclscod (0.081), asl_flag (0.069), ethnic (0.065), area (0.052).\n\n"
                "- All associations are observational (non-causal)."
            ),
            "cite": "Tests: Mann-Whitney U, Chi-square, Benjamini-Hochberg FDR [R26]. See 05_exploratory_research.ipynb.",
        },
        {
            "type": "img_bottom_note",
            "title": "RQ2-RQ4: Acute Month 11-12 Tenure Cliff & Steep Equipment-Age Gradient",
            "subtitle": "Month 11 Peaks at 65.1% Churn (n=8,029) — Consistent With a 12m Renewal Hypothesis (No Contract Column)",
            "images": [("eda_03_tenure_cliff_and_eqpdays.png", 0.96)],
            "note": (
                "Key Correction to Original Project: Exact month-by-month analysis puts the spike at MONTHS 11-12 (65.13% / 61.86%), NOT 12-16m — "
                "because churn is measured 31-60 days post-observation, Month 11 records cancel around Months 12-13. Proactive outreach must start at Months 9-10! "
                "Mature >30m churn is 48.68% (not 44.7%). Equipment age rises monotonically past 180-365 days."
            ),
            "cite": "Source: Raw dataset analysis (n = 100,000), 95% Wilson CIs. RQ2 proxy-only disclosure.",
        },
        {
            "type": "img_bottom_note",
            "title": "RQ5: 11.0 pp Geographic Spread & Acute eqpdays x Tenure Risk Clusters",
            "subtitle": "NW/Rocky Mtn (56.9%) vs. Midwest (45.9%) — Corrects Original Slide 7's Erroneous NY/NE Ranking",
            "images": [("eda_05_region_and_interaction_heatmap.png", 0.96)],
            "note": (
                "Verified Regional Rates (excl. n=40 missing at 65.0%): Highest = NW/Rocky Mtn (56.91%), South Florida (53.36%), California North (52.11%), North Florida (52.00%). "
                "Lowest = Midwest (45.90%), DC/MD/VA (46.03%), Ohio (46.38%). NY City is 50.03% and New England is 51.74% (original Slide 7 misreported both). "
                "Two-way heatmap highlights >60% churn cells combining 11-12m tenure with aging devices."
            ),
            "cite": "Source: Raw dataset (n = 100,000). Verified in artifacts/eda_churn_by_area.csv.",
        },
        {
            "type": "two_col_text",
            "title": "Leak-Free Pipeline & Verified Engineering Upgrades (150 Features)",
            "subtitle": "Fixing 4 Structural Pipeline Defects Before Benchmarking 6 Model Families",
            "left_title": "Key Pipeline Fixes (src/pipeline.py)",
            "left_body": (
                "1. Safe Division (NaN on zero denominator): Eliminated 1e-6 ratio explosions across 1,615 zero-MOU rows.\n\n"
                "2. Explicit Missingness & Anomaly Flags: Added 13 MNAR missing indicators + eqpdays/rev/totmrc negative flags.\n\n"
                "3. Proper Categorical Encoding: OneHotEncoder (min_freq=25, handle_unknown='ignore') for LR/RF/ET; native categoricals for XGB/CatBoost/LightGBM.\n\n"
                "4. Leakage Controls: Dropped Customer_ID, 3 >35%-missing cols, and adjrev/adjmou/adjqty (billing adjustments)."
            ),
            "right_title": "Validation Ablation (Val n = 10,000)",
            "right_body": (
                "- Raw features, no adj* (109 feats):  0.69925 AUC\n"
                "- Engineered, no adj* (150 feats):  0.71162 AUC  (+0.01237!)\n"
                "- Engineered, NO cliff flags (147): 0.71016 AUC  (robust!)\n"
                "- Engineered, NO change_mou/rev (146): 0.70037 AUC  (-0.01125)\n\n"
                "Interpretation: Gains come from genuine safe ratios, missingness & native encoding — NOT cliff-flag overfitting. Removing change_mou/rev drops AUC sharply, quantifying sensitivity to unverified-timestamp fields."
            ),
            "bottom_title": "Strict Data Partitioning & Historical Disclosure",
            "bottom_body": (
                "Stratified 70/10/20 split (Train=70,000 | Val=10,000 | Test=20,000; random_state=42). All tuning, ablations, and calibration fit on Train/Val only. "
                "Historical disclosure: The 20k test split underwent exploratory inspection in the original repository; it remained strictly frozen during all new experiments."
            ),
            "cite": "Artifacts: enhanced_research/artifacts/ablation_results.csv, ml_summary.json.",
        },
        {
            "type": "img_plus_text",
            "title": "Model Benchmark: Every Family Improved Over Original Project (+0.004 to +0.028)",
            "subtitle": "5-Fold Stratified CV on Training Split (n = 70,000) — Identical Folds Across All 6 Architectures",
            "images": [("ml_01_cv_comparison.png", 0.62)],
            "side_title": "CV ROC-AUC vs. Original Repo",
            "side_body": (
                "- TriBlend_40_35_25:\n  0.70703 +/- 0.00625 (orig 0.70263)\n"
                "- LightGBM_Tuned (Champion):\n  0.70648 +/- 0.00578 (orig 0.70106)\n"
                "- XGBoost:\n  0.70455 +/- 0.00656 (orig 0.69967)\n"
                "- CatBoost:\n  0.70288 +/- 0.00647 (orig 0.69844)\n"
                "- RandomForest: 0.68627 +/- 0.00553\n"
                "- ExtraTrees: 0.66149 +/- 0.00345\n"
                "- LogisticRegression_OHE:\n  0.65912 (orig 0.63164, +0.0275!)\n\n"
                "Caveat: Overlapping CV folds correlate errors (Bengio & Grandvalet, 2004 [R27]); SDs are descriptive."
            ),
            "cite": "Source: artifacts/cv_results.csv. Single LightGBM_Tuned matches TriBlend with 1 dependency.",
        },
        {
            "type": "img_bottom_note",
            "title": "Champion Evaluation: LightGBM_Tuned Wins on AUC, Brier, ECE & Parsimony",
            "subtitle": "Frozen Test Set (n = 20,000, Single Pass): ROC-AUC = 0.70585 | PR-AUC = 0.69741 | Serialized DeLong Verified",
            "images": [("ml_02_roc_pr_curves.png", 0.94)],
            "note": (
                f"Reproducible Paired DeLong Tests (from serialized test_predictions.csv [R25]): "
                f"LightGBM_Tuned ({lgb_te['Test_ROC_AUC']:.5f}) vs TriBlend ({tb_te['Test_ROC_AUC']:.5f}): diff=+0.00041, p={dl_tb['p_value']:.4f} (NOT significant). "
                "vs CatBoost: +0.00396 (p=0.00051) | vs XGBoost: +0.00401 (p=2.76e-7) | vs RF: +0.01999 (p<1e-16) | vs LR_OHE: +0.04359 (p<1e-16). "
                "Balanced Accuracy = 64.48%, F1 = 64.29% at t=0.50. Beats original LightGBM V3 (0.7015) by +0.00435 and initial baseline (0.6968) by +0.00905."
            ),
            "cite": "Source: artifacts/final_metrics.csv, ml_summary.json. Historical test-set inspection disclosed.",
        },
        {
            "type": "two_images",
            "title": "Calibration & Thresholds: Raw LightGBM Already Achieves ECE = 0.0050",
            "subtitle": "Post-Hoc Calibration Fit Strictly on Validation (10k) — Honest Finding: Isotonic Overfits Slightly",
            "img_left": "ml_03_calibration_reliability.png",
            "img_right": "ml_04_threshold_and_cm.png",
            "note": (
                "Calibration (Test n=20k): Uncalibrated Brier=0.21712 / ECE=0.00502 beats Platt (0.21715 / 0.00902) and Isotonic (0.21750 / 0.00711, AUC -0.00069). "
                "Under illustrative parameters (r=20%, LTV_margin=$450, C=$50), profit-optimal threshold is t*=0.56 (theory: C/(r*LTV)=0.556)."
            ),
            "cite": "Sources: [R15] Niculescu-Mizil & Caruana (2005), [R16] Guo et al. (2017), [R21] Verbraken et al. (2013).",
        },
        {
            "type": "two_images",
            "title": "Explainable AI (TreeSHAP): Stable, Actionable Predictive Drivers",
            "subtitle": "5-Fold Gain Rank Stability Spearman r = 0.9845 | Strictly Non-Causal Log-Odds Attribution",
            "img_left": "shap_01_beeswarm_summary.png",
            "img_right": "shap_05_segment_heatmap.png",
            "note": (
                "Top Mean |SHAP| (n=4,000 val): eqpdays (0.183), change_mou_rel_approx (0.180), months (0.127), mou_vs_life_avg (0.100), "
                "hnd_price (0.083), crclscod (0.079), months_cliff_11_12 (0.071), lor (0.071), area (0.069), totmrc_Mean (0.064). "
                "SHAP reveals predictive attribution, NOT causal intervention lift [R19, R20]."
            ),
            "cite": "Sources: [R18] Lundberg & Lee (2017), [R19] Lundberg et al. (2020), [R20] Rudin (2019).",
        },
        {
            "type": "img_bottom_note",
            "title": "Business Optimization: Fixed Campaigns Fail at Real-World Churn Rates",
            "subtitle": "Bayes Prior-Odds Shift (Saerens et al., 2002) Exposes Sample-Prior Fragility & Restores Positive ROI",
            "images": [("biz_01_prior_shift_and_optimal_policy.png", 0.94)],
            "note": (
                "CRITICAL INSIGHT (Fleet N=100k, DCF CLV=$417.65 @ $50 ARPU, 18m, 50% margin, 10% disc): "
                f"Fixed $80/$15 targeting earns +${sc_49_base['Net_DCF_Contrib_USD']/1000:,.0f}k DCF at 49.56% sample prior - but LOSES -${abs(sc_2_base['Net_DCF_Contrib_USD'])/1000:,.0f}k at 2% prior! "
                "EV-Optimal Policy (offer only when E[DCF]>0) keeps ROI positive everywhere: 2% (+$368, 150 Amber), 5% (+$15.5k, 3,085 Amber), 10% (+$76.6k, 10,235 Amber), 49.56% (+$1.66M, 90,310 Amber). "
                "$80 Red never beats $15 Amber unless RCT proves >15.6 pp extra lift!"
            ),
            "cite": "Sources: [R5] Gupta et al. (2004), [R17] Saerens et al. (2002), [R21] Verbraken et al. (2013). Scenario assumptions labeled.",
        },
        {
            "type": "two_col_text",
            "title": "Causal Feasibility, Phase 1 RCT Design & Robustness Audit",
            "subtitle": "Bridging Predictive Risk Scores to Verified Causal Lift & Operational Guardrails",
            "left_title": "Uplift Feasibility & Phase 1 RCT",
            "left_body": (
                "- Empirical uplift NOT feasible: dataset has zero treatment/campaign/control columns (recv_sms_Mean is inbound usage).\n"
                "- Risk != Persuadability (Ascarza, 2018 'Retention Futility').\n"
                "- Phase 1 RCT: Household-clustered random assignment, stratified by risk decile/area/tenure, 31-60d primary + 90d persistence endpoint, ITT analysis (alpha=0.05, 80% power).\n"
                "- Critical power reality check: at 2% base rate, $80 Red offer needs 19.15 pp drop vs 9.97% baseline (impossible!). Pilot low-cost ($5-$15) offers in the high-risk tail first."
            ),
            "right_title": "Robustness & Key Limitations",
            "right_body": (
                "- Subgroup stability: Low/Mid/High income AUC 0.708 / 0.711 / 0.713 (ECE <= 0.017); Missing income 0.688.\n"
                "- Lifecycle sweet spot: Best AUC in 181-365d eqpdays (0.745) and 6-10m tenure (0.725).\n"
                "- Limitations: (1) Test set historically inspected; (2) No timestamps/temporal drift test (KS <= 0.011 only checks IID split); (3) change_mou/rev lag unverified; (4) Hypothetical ARPU/margin/save rates; (5) AUC 0.706 < 0.72 suggests richer logs needed."
            ),
            "bottom_title": "Recommended 3-Stage Roadmap",
            "bottom_body": (
                "Stage 1 (Months 1-2): Log true fleet churn prior + run low-cost Phase 1 RCT on pre-cliff (9-10m) & aging-device (181-365d+) high-score cohorts.  "
                "Stage 2 (Months 3-4): Measure causal ATE, cannibalization & net margin; verify EV-positive segments.  "
                "Stage 3 (Month 5+): Train Phase 2 uplift meta-learners (X-learner / Causal Forest) on RCT logs."
            ),
            "cite": "Sources: [R22] Gutierrez & Gerardy (2017), [R23] Ascarza (2018), [R24] Kunzel et al. (2019). See 09_causal_research.md & 10_robustness_analysis.md.",
        },
        {
            "type": "references",
            "title": "References & Epistemic Classification",
            "subtitle": "All Academic Citations Verified via DOI/URL; Separated From Industry Reports & Assumptions",
            "refs_left": [
                "[R1] Neslin et al. (2006) J. Marketing Research, 43(2), 204-211.",
                "[R2] Coussement & Van den Poel (2008) Expert Syst. Appl., 34(1).",
                "[R3] Verbeke et al. (2012) Eur. J. Oper. Res., 218(1), 211-229.",
                "[R4] Reichheld & Schefter (2000) HBR, 78(4), 105-113.",
                "[R5] Gupta, Lehmann & Stuart (2004) J. Marketing Research, 41(1).",
                "[R6-R7] Breiman (2001) ML; Geurts et al. (2006) ML [RF & ET].",
                "[R8] Chen & Guestrin (2016) ACM SIGKDD, 785-794 [XGBoost].",
                "[R9] Ke et al. (2017) NeurIPS 30, 3146-3154 [LightGBM].",
                "[R10] Prokhorenkova et al. (2018) NeurIPS 31 [CatBoost].",
                "[R11] Pedregosa et al. (2011) JMLR 12, 2825-2830 [sklearn].",
                "[R12-R14] Chawla (2002); Burez (2009); Saito & Rehmsmeier (2015).",
            ],
            "refs_right": [
                "[R15] Niculescu-Mizil & Caruana (2005) ICML, 625-632.",
                "[R16] Guo et al. (2017) ICML / PMLR 70, 1321-1330 [ECE].",
                "[R17] Saerens, Latinne & Decaestecker (2002) Neural Comp., 14(1).",
                "[R18-R19] Lundberg & Lee (2017); Lundberg et al. (2020) Nat. MI.",
                "[R20] Rudin (2019) Nature Machine Intelligence, 1, 206-215.",
                "[R21] Verbraken, Verbeke & Baesens (2013) IEEE TKDE, 25(5).",
                "[R22] Gutierrez & Gerardy (2017) PMLR 67, 1-14 [Uplift].",
                "[R23] Ascarza (2018) J. Marketing Research, 55(1), 80-98.",
                "[R24] Kunzel et al. (2019) PNAS, 116(10), 4156-4165.",
                "[R25-R27] DeLong (1988); Benjamini-Hochberg (1995); Bengio (2004).",
                "[I1-I5] CTIA; GSMA; Ericsson; FCC 24-136; McKinsey (2023).",
            ],
            "footer_note": (
                "Course Files (Local): [C1] README.docx | [C2] ENG_Company _A_ Dataset Overview.docx | [C3] tutorial.ipynb.  "
                "Scenario Assumptions: $50 ARPU, 50% margin, 10% disc, $80/$15 costs, 12-32%/8-20% save rates, 2%/5%/10% priors."
            ),
        },
    ]
    return slides


def _rgb(t):
    return RGBColor(t[0], t[1], t[2])


def _add_rect(slide, x, y, w, h, fill, border=None):
    sh = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    sh.fill.solid()
    sh.fill.fore_color.rgb = _rgb(fill)
    if border:
        sh.line.color.rgb = _rgb(border)
        sh.line.width = Pt(0.75)
    else:
        sh.line.fill.background()
    return sh


def _add_tb(slide, x, y, w, h, text, size=10, color=DARK, bold=False, italic=False, align=PP_ALIGN.LEFT):
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = Inches(0.06)
    tf.margin_right = Inches(0.06)
    tf.margin_top = Inches(0.03)
    tf.margin_bottom = Inches(0.03)
    for i, line in enumerate(text.split("\n")):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = align
        r = p.add_run()
        r.text = line
        r.font.name = "Calibri"
        r.font.size = Pt(size)
        r.font.bold = bold
        r.font.italic = italic
        r.font.color.rgb = _rgb(color)
    return tb


def _add_img_fit(slide, path: Path, x, y, w, h):
    with PILImage.open(path) as im:
        iw, ih = im.size
    ar = iw / ih
    if w / h > ar:
        fh = h
        fw = h * ar
        fx = x + (w - fw) / 2
        fy = y
    else:
        fw = w
        fh = w / ar
        fx = x
        fy = y + (h - fh) / 2
    slide.shapes.add_picture(str(path), Inches(fx), Inches(fy), width=Inches(fw), height=Inches(fh))


def build_pptx(slides):
    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    blank = prs.slide_layouts[6]

    for idx, sp in enumerate(slides, 1):
        s = prs.slides.add_slide(blank)
        if sp["type"] == "title":
            _add_rect(s, 0, 0, 13.333, 7.5, NAVY)
            _add_rect(s, 0, 7.02, 13.333, 0.48, BLUE)
            _add_rect(s, 4.9, 4.65, 3.53, 0.08, RED)
            _add_tb(s, 0.8, 1.55, 11.73, 1.7, sp["title"], size=36, color=WHITE, bold=True, align=PP_ALIGN.CENTER)
            _add_tb(s, 0.8, 3.45, 11.73, 0.65, sp["subtitle"], size=18, color=(203, 213, 225), bold=True, align=PP_ALIGN.CENTER)
            _add_tb(s, 0.8, 4.1, 11.73, 0.45, sp["meta"], size=13, color=(226, 232, 240), align=PP_ALIGN.CENTER)
            _add_tb(s, 0.8, 5.0, 11.73, 0.6, sp["tagline"], size=12, color=(226, 232, 240), italic=True, align=PP_ALIGN.CENTER)
            _add_tb(s, 0.5, 7.08, 12.33, 0.35, "GCI World 2026 September Final Assignment  |  Enhanced Research Upgrade  |  Slide 1 / 15", size=9.5, color=WHITE, align=PP_ALIGN.CENTER)
            continue

        _add_rect(s, 0, 0, 13.333, 7.5, WHITE)
        _add_rect(s, 0, 0, 13.333, 1.18, NAVY)
        _add_rect(s, 0, 1.18, 13.333, 0.05, TEAL)
        _add_tb(s, 0.45, 0.16, 12.4, 0.56, sp["title"], size=20, color=WHITE, bold=True)
        _add_tb(s, 0.45, 0.72, 12.4, 0.38, sp["subtitle"], size=11.5, color=(203, 213, 225))
        _add_rect(s, 0, 7.12, 13.333, 0.38, NAVY)
        cite_txt = sp.get("cite", "Enhanced Research Upgrade — Company A Telecom")
        _add_tb(s, 0.4, 7.16, 11.1, 0.28, cite_txt, size=7.8, color=(226, 232, 240))
        _add_tb(s, 11.6, 7.16, 1.35, 0.28, f"Slide {idx} / 15", size=8.5, color=WHITE, bold=True, align=PP_ALIGN.RIGHT)

        if sp["type"] == "kpis":
            for i, (lbl, val, sub) in enumerate(sp["kpis"]):
                col, row = i % 3, i // 3
                x = 0.45 + col * 4.22
                y = 1.48 + row * 1.62
                _add_rect(s, x, y, 3.98, 1.40, LIGHT, BORDER)
                _add_tb(s, x + 0.1, y + 0.12, 3.78, 0.35, lbl, size=10.5, color=MUTED, bold=True, align=PP_ALIGN.CENTER)
                _add_tb(s, x + 0.1, y + 0.46, 3.78, 0.55, val, size=24, color=BLUE, bold=True, align=PP_ALIGN.CENTER)
                _add_tb(s, x + 0.1, y + 1.00, 3.78, 0.30, sub, size=9.5, color=TEAL, bold=True, align=PP_ALIGN.CENTER)
            _add_rect(s, 0.45, 4.82, 12.43, 2.02, LIGHT_GREEN, (167, 243, 208))
            _add_tb(s, 0.65, 4.94, 12.0, 0.34, sp["box_title"], size=13, color=TEAL, bold=True)
            _add_tb(s, 0.65, 5.30, 12.0, 1.42, sp["box_body"], size=10.5, color=DARK)

        elif sp["type"] == "two_col_text":
            _add_rect(s, 0.45, 1.48, 6.08, 3.75, LIGHT, BORDER)
            _add_tb(s, 0.65, 1.60, 5.68, 0.36, sp["left_title"], size=13, color=BLUE, bold=True)
            _add_tb(s, 0.65, 2.00, 5.68, 3.12, sp["left_body"], size=10.2, color=DARK)
            _add_rect(s, 6.80, 1.48, 6.08, 3.75, LIGHT, BORDER)
            _add_tb(s, 7.00, 1.60, 5.68, 0.36, sp["right_title"], size=13, color=TEAL, bold=True)
            _add_tb(s, 7.00, 2.00, 5.68, 3.12, sp["right_body"], size=10.2, color=DARK)
            _add_rect(s, 0.45, 5.42, 12.43, 1.48, LIGHT_AMBER, (253, 230, 138))
            _add_tb(s, 0.65, 5.54, 12.0, 0.34, sp["bottom_title"], size=11.5, color=(146, 64, 14), bold=True)
            _add_tb(s, 0.65, 5.88, 12.0, 0.96, sp["bottom_body"], size=9.8, color=DARK)

        elif sp["type"] == "img_plus_text":
            img_name, frac = sp["images"][0]
            iw = 12.13 * frac
            _add_img_fit(s, FIG_DIR / img_name, 0.42, 1.44, iw, 5.48)
            tx = 0.42 + iw + 0.25
            tw = 12.88 - tx
            _add_rect(s, tx, 1.48, tw, 5.42, LIGHT, BORDER)
            _add_tb(s, tx + 0.16, 1.60, tw - 0.32, 0.36, sp["side_title"], size=12.5, color=BLUE, bold=True)
            _add_tb(s, tx + 0.16, 2.00, tw - 0.32, 4.78, sp["side_body"], size=9.8, color=DARK)

        elif sp["type"] == "img_bottom_note":
            img_name, _ = sp["images"][0]
            _add_img_fit(s, FIG_DIR / img_name, 0.45, 1.38, 12.43, 4.25)
            _add_rect(s, 0.45, 5.74, 12.43, 1.22, LIGHT, BORDER)
            _add_tb(s, 0.65, 5.83, 12.0, 1.05, sp["note"], size=9.7, color=DARK)

        elif sp["type"] == "two_images":
            _add_img_fit(s, FIG_DIR / sp["img_left"], 0.42, 1.40, 6.12, 4.35)
            _add_img_fit(s, FIG_DIR / sp["img_right"], 6.78, 1.40, 6.12, 4.35)
            _add_rect(s, 0.45, 5.86, 12.43, 1.10, LIGHT, BORDER)
            _add_tb(s, 0.65, 5.95, 12.0, 0.94, sp["note"], size=9.6, color=DARK)

        elif sp["type"] == "references":
            _add_rect(s, 0.45, 1.45, 6.10, 4.58, LIGHT, BORDER)
            _add_tb(s, 0.62, 1.54, 5.76, 0.30, "Peer-Reviewed Research (Part 1)", size=11, color=BLUE, bold=True)
            _add_tb(s, 0.62, 1.88, 5.76, 4.05, "\n".join(sp["refs_left"]), size=9.1, color=DARK)
            _add_rect(s, 6.78, 1.45, 6.10, 4.58, LIGHT, BORDER)
            _add_tb(s, 6.95, 1.54, 5.76, 0.30, "Peer-Reviewed (Part 2) & Industry Sources", size=11, color=TEAL, bold=True)
            _add_tb(s, 6.95, 1.88, 5.76, 4.05, "\n".join(sp["refs_right"]), size=9.1, color=DARK)
            _add_rect(s, 0.45, 6.15, 12.43, 0.84, LIGHT_AMBER, (253, 230, 138))
            _add_tb(s, 0.62, 6.23, 12.08, 0.70, sp["footer_note"], size=8.6, color=(120, 53, 15))

    out_path = ENH_DIR / "12_final_presentation.pptx"
    prs.save(str(out_path))
    print(f"Saved {out_path} ({out_path.stat().st_size/1024:.0f} KB, {len(prs.slides)} slides)")


def _pdf_safe(text: str) -> str:
    rep = {
        "\u2014": "-", "\u2013": "-", "\u2018": "'", "\u2019": "'",
        "\u201c": '"', "\u201d": '"', "\u2264": "<=", "\u2265": ">=",
        "\u03b4": "delta", "\u00b1": "+/-", "\u00d7": "x", "\u2192": "->",
        "\u03b1": "alpha", "\u2260": "!=", "\u0394": "Delta",
    }
    for k, v in rep.items():
        text = text.replace(k, v)
    return text.encode("latin-1", "replace").decode("latin-1")


def _pdf_img_fit(pdf: FPDF, path: Path, x, y, w, h):
    with PILImage.open(path) as im:
        iw, ih = im.size
    ar = iw / ih
    if w / h > ar:
        fh = h
        fw = h * ar
        fx = x + (w - fw) / 2
        fy = y
    else:
        fw = w
        fh = w / ar
        fx = x
        fy = y + (h - fh) / 2
    pdf.image(str(path), x=fx, y=fy, w=fw, h=fh)


def build_pdf(slides):
    pdf = FPDF(orientation="L", unit="mm", format=(190.5, 338.667))
    pdf.set_auto_page_break(False)
    W, H = 338.667, 190.5
    sc = 25.4

    for idx, sp in enumerate(slides, 1):
        pdf.add_page()
        if sp["type"] == "title":
            pdf.set_fill_color(*NAVY); pdf.rect(0, 0, W, H, "F")
            pdf.set_fill_color(*BLUE); pdf.rect(0, 7.02 * sc, W, 0.48 * sc, "F")
            pdf.set_fill_color(*RED); pdf.rect(4.9 * sc, 4.65 * sc, 3.53 * sc, 0.08 * sc, "F")
            pdf.set_text_color(*WHITE); pdf.set_font("Helvetica", "B", 34)
            pdf.set_xy(0.8 * sc, 1.55 * sc); pdf.multi_cell(11.73 * sc, 15, _pdf_safe(sp["title"]), align="C")
            pdf.set_text_color(203, 213, 225); pdf.set_font("Helvetica", "B", 17)
            pdf.set_xy(0.8 * sc, 3.45 * sc); pdf.cell(11.73 * sc, 9, _pdf_safe(sp["subtitle"]), align="C")
            pdf.set_text_color(226, 232, 240); pdf.set_font("Helvetica", "", 12.5)
            pdf.set_xy(0.8 * sc, 4.1 * sc); pdf.cell(11.73 * sc, 7, _pdf_safe(sp["meta"]), align="C")
            pdf.set_font("Helvetica", "I", 11.5)
            pdf.set_xy(0.8 * sc, 5.0 * sc); pdf.multi_cell(11.73 * sc, 6.5, _pdf_safe(sp["tagline"]), align="C")
            pdf.set_text_color(*WHITE); pdf.set_font("Helvetica", "", 9.5)
            pdf.set_xy(0.5 * sc, 7.12 * sc); pdf.cell(12.33 * sc, 6, "GCI World 2026 September Final Assignment  |  Enhanced Research Upgrade  |  Slide 1 / 15", align="C")
            continue

        pdf.set_fill_color(*WHITE); pdf.rect(0, 0, W, H, "F")
        pdf.set_fill_color(*NAVY); pdf.rect(0, 0, W, 1.18 * sc, "F")
        pdf.set_fill_color(*TEAL); pdf.rect(0, 1.18 * sc, W, 0.05 * sc, "F")
        pdf.set_text_color(*WHITE); pdf.set_font("Helvetica", "B", 18.5)
        pdf.set_xy(0.45 * sc, 0.16 * sc); pdf.cell(12.4 * sc, 10, _pdf_safe(sp["title"]))
        pdf.set_text_color(203, 213, 225); pdf.set_font("Helvetica", "", 11)
        pdf.set_xy(0.45 * sc, 0.72 * sc); pdf.cell(12.4 * sc, 7, _pdf_safe(sp["subtitle"]))

        pdf.set_fill_color(*NAVY); pdf.rect(0, 7.12 * sc, W, 0.38 * sc, "F")
        pdf.set_text_color(226, 232, 240); pdf.set_font("Helvetica", "", 7.8)
        pdf.set_xy(0.4 * sc, 7.18 * sc); pdf.cell(11.0 * sc, 5.5, _pdf_safe(sp.get("cite", "")))
        pdf.set_text_color(*WHITE); pdf.set_font("Helvetica", "B", 8.5)
        pdf.set_xy(11.6 * sc, 7.18 * sc); pdf.cell(1.35 * sc, 5.5, f"Slide {idx} / 15", align="R")

        if sp["type"] == "kpis":
            for i, (lbl, val, sub) in enumerate(sp["kpis"]):
                col, row = i % 3, i // 3
                x, y = (0.45 + col * 4.22) * sc, (1.48 + row * 1.62) * sc
                pdf.set_fill_color(*LIGHT); pdf.set_draw_color(*BORDER); pdf.rect(x, y, 3.98 * sc, 1.40 * sc, "FD")
                pdf.set_text_color(*MUTED); pdf.set_font("Helvetica", "B", 10)
                pdf.set_xy(x, y + 3.5); pdf.cell(3.98 * sc, 6, _pdf_safe(lbl), align="C")
                pdf.set_text_color(*BLUE); pdf.set_font("Helvetica", "B", 22)
                pdf.set_xy(x, y + 12.5); pdf.cell(3.98 * sc, 11, _pdf_safe(val), align="C")
                pdf.set_text_color(*TEAL); pdf.set_font("Helvetica", "B", 9)
                pdf.set_xy(x, y + 25.5); pdf.cell(3.98 * sc, 6, _pdf_safe(sub), align="C")
            pdf.set_fill_color(*LIGHT_GREEN); pdf.set_draw_color(167, 243, 208)
            pdf.rect(0.45 * sc, 4.82 * sc, 12.43 * sc, 2.02 * sc, "FD")
            pdf.set_text_color(*TEAL); pdf.set_font("Helvetica", "B", 12.5)
            pdf.set_xy(0.65 * sc, 4.96 * sc); pdf.cell(12.0 * sc, 6.5, _pdf_safe(sp["box_title"]))
            pdf.set_text_color(*DARK); pdf.set_font("Helvetica", "", 10.2)
            pdf.set_xy(0.65 * sc, 5.34 * sc); pdf.multi_cell(12.0 * sc, 5.8, _pdf_safe(sp["box_body"]))

        elif sp["type"] == "two_col_text":
            pdf.set_fill_color(*LIGHT); pdf.set_draw_color(*BORDER)
            pdf.rect(0.45 * sc, 1.48 * sc, 6.08 * sc, 3.75 * sc, "FD")
            pdf.set_text_color(*BLUE); pdf.set_font("Helvetica", "B", 12.5)
            pdf.set_xy(0.65 * sc, 1.60 * sc); pdf.cell(5.68 * sc, 7, _pdf_safe(sp["left_title"]))
            pdf.set_text_color(*DARK); pdf.set_font("Helvetica", "", 9.8)
            pdf.set_xy(0.65 * sc, 2.00 * sc); pdf.multi_cell(5.68 * sc, 5.3, _pdf_safe(sp["left_body"]))

            pdf.set_fill_color(*LIGHT); pdf.rect(6.80 * sc, 1.48 * sc, 6.08 * sc, 3.75 * sc, "FD")
            pdf.set_text_color(*TEAL); pdf.set_font("Helvetica", "B", 12.5)
            pdf.set_xy(7.00 * sc, 1.60 * sc); pdf.cell(5.68 * sc, 7, _pdf_safe(sp["right_title"]))
            pdf.set_text_color(*DARK); pdf.set_font("Helvetica", "", 9.8)
            pdf.set_xy(7.00 * sc, 2.00 * sc); pdf.multi_cell(5.68 * sc, 5.3, _pdf_safe(sp["right_body"]))

            pdf.set_fill_color(*LIGHT_AMBER); pdf.set_draw_color(253, 230, 138)
            pdf.rect(0.45 * sc, 5.42 * sc, 12.43 * sc, 1.48 * sc, "FD")
            pdf.set_text_color(146, 64, 14); pdf.set_font("Helvetica", "B", 11)
            pdf.set_xy(0.65 * sc, 5.54 * sc); pdf.cell(12.0 * sc, 6, _pdf_safe(sp["bottom_title"]))
            pdf.set_text_color(*DARK); pdf.set_font("Helvetica", "", 9.5)
            pdf.set_xy(0.65 * sc, 5.88 * sc); pdf.multi_cell(12.0 * sc, 5.2, _pdf_safe(sp["bottom_body"]))

        elif sp["type"] == "img_plus_text":
            img_name, frac = sp["images"][0]
            iw = 12.13 * frac
            _pdf_img_fit(pdf, FIG_DIR / img_name, 0.42 * sc, 1.44 * sc, iw * sc, 5.48 * sc)
            tx = 0.42 + iw + 0.25
            tw = 12.88 - tx
            pdf.set_fill_color(*LIGHT); pdf.set_draw_color(*BORDER)
            pdf.rect(tx * sc, 1.48 * sc, tw * sc, 5.42 * sc, "FD")
            pdf.set_text_color(*BLUE); pdf.set_font("Helvetica", "B", 12)
            pdf.set_xy((tx + 0.16) * sc, 1.60 * sc); pdf.cell((tw - 0.32) * sc, 7, _pdf_safe(sp["side_title"]))
            pdf.set_text_color(*DARK); pdf.set_font("Helvetica", "", 9.5)
            pdf.set_xy((tx + 0.16) * sc, 2.00 * sc); pdf.multi_cell((tw - 0.32) * sc, 5.0, _pdf_safe(sp["side_body"]))

        elif sp["type"] == "img_bottom_note":
            img_name, _ = sp["images"][0]
            _pdf_img_fit(pdf, FIG_DIR / img_name, 0.45 * sc, 1.38 * sc, 12.43 * sc, 4.25 * sc)
            pdf.set_fill_color(*LIGHT); pdf.set_draw_color(*BORDER)
            pdf.rect(0.45 * sc, 5.74 * sc, 12.43 * sc, 1.22 * sc, "FD")
            pdf.set_text_color(*DARK); pdf.set_font("Helvetica", "", 9.5)
            pdf.set_xy(0.65 * sc, 5.84 * sc); pdf.multi_cell(12.0 * sc, 5.2, _pdf_safe(sp["note"]))

        elif sp["type"] == "two_images":
            _pdf_img_fit(pdf, FIG_DIR / sp["img_left"], 0.42 * sc, 1.40 * sc, 6.12 * sc, 4.35 * sc)
            _pdf_img_fit(pdf, FIG_DIR / sp["img_right"], 6.78 * sc, 1.40 * sc, 6.12 * sc, 4.35 * sc)
            pdf.set_fill_color(*LIGHT); pdf.set_draw_color(*BORDER)
            pdf.rect(0.45 * sc, 5.86 * sc, 12.43 * sc, 1.10 * sc, "FD")
            pdf.set_text_color(*DARK); pdf.set_font("Helvetica", "", 9.4)
            pdf.set_xy(0.65 * sc, 5.96 * sc); pdf.multi_cell(12.0 * sc, 5.1, _pdf_safe(sp["note"]))

        elif sp["type"] == "references":
            pdf.set_fill_color(*LIGHT); pdf.set_draw_color(*BORDER)
            pdf.rect(0.45 * sc, 1.45 * sc, 6.10 * sc, 4.58 * sc, "FD")
            pdf.set_text_color(*BLUE); pdf.set_font("Helvetica", "B", 10.5)
            pdf.set_xy(0.62 * sc, 1.54 * sc); pdf.cell(5.76 * sc, 6, "Peer-Reviewed Research (Part 1)")
            pdf.set_text_color(*DARK); pdf.set_font("Helvetica", "", 8.8)
            pdf.set_xy(0.62 * sc, 1.88 * sc); pdf.multi_cell(5.76 * sc, 5.3, _pdf_safe("\n".join(sp["refs_left"])))

            pdf.set_fill_color(*LIGHT); pdf.rect(6.78 * sc, 1.45 * sc, 6.10 * sc, 4.58 * sc, "FD")
            pdf.set_text_color(*TEAL); pdf.set_font("Helvetica", "B", 10.5)
            pdf.set_xy(6.95 * sc, 1.54 * sc); pdf.cell(5.76 * sc, 6, "Peer-Reviewed (Part 2) & Industry Sources")
            pdf.set_text_color(*DARK); pdf.set_font("Helvetica", "", 8.8)
            pdf.set_xy(6.95 * sc, 1.88 * sc); pdf.multi_cell(5.76 * sc, 5.3, _pdf_safe("\n".join(sp["refs_right"])))

            pdf.set_fill_color(*LIGHT_AMBER); pdf.set_draw_color(253, 230, 138)
            pdf.rect(0.45 * sc, 6.15 * sc, 12.43 * sc, 0.84 * sc, "FD")
            pdf.set_text_color(120, 53, 15); pdf.set_font("Helvetica", "", 8.4)
            pdf.set_xy(0.62 * sc, 6.24 * sc); pdf.multi_cell(12.08 * sc, 4.6, _pdf_safe(sp["footer_note"]))

    out_path = ENH_DIR / "12_final_presentation.pdf"
    pdf.output(str(out_path))
    print(f"Saved {out_path} ({out_path.stat().st_size/1024:.0f} KB, {pdf.page_no()} slides)")


if __name__ == "__main__":
    slides = build_slides_spec()
    build_pptx(slides)
    build_pdf(slides)
