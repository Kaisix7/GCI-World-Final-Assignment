# 09 — Causal Inference, Uplift Modeling Feasibility & RCT Design

**Project:** Company A Telecommunications Churn Prediction & Profit-Oriented Retention Optimization  
**Core Question:** *Can we estimate causal retention uplift ($\tau_i = P(Y_i(0)=1 \mid X_i) - P(Y_i(1)=1 \mid X_i)$) from the provided Company A dataset — and if not, how should Company A generate causal evidence before committing enterprise retention spend?*

---

## 1. Uplift Modeling Feasibility Audit

Following the unified uplift framework of **Gutiérrez & Gérardy (2017)** and **Künzel et al. (2019)**, estimating heterogeneous treatment effects (HTE) requires observing outcomes under **at least two treatment conditions** ($W_i \in \{0, 1\}$: treated vs. control) with a defensible identification strategy (typically random assignment $W_i \perp (Y_i(0), Y_i(1)) \mid X_i$ or credible quasi-experimental variation).

| Requirement | Present in Company A Dataset? | Forensic Evidence (`04_dataset_audit.ipynb`) |
|:---|:---:|:---|
| Treatment / campaign indicator ($W_i$) | **NO** | Zero columns matching `treat`, `camp`, `offer`, `promo`, `control`, `interven`, `voucher`, `subsid`, `uplift`. *(Note: `recv_sms_Mean` measures inbound SMS usage, not outbound retention campaigns.)* |
| Offer cost / channel / timing metadata | **NO** | Absent from both `Client.csv` and `Record.csv`. |
| Post-intervention response indicator | **NO** | Only a single binary `churn` label (31–60 days post-observation). |
| Exact calendar timestamps | **NO** | Cannot construct regression discontinuity or difference-in-differences designs across campaign launches. |
| Propensity score / assignment log | **NO** | Even observational matching/IPW/AIPW is impossible without an observed treatment variable. |

**Scientific Verdict:** **Empirical uplift modeling and causal effect estimation are NOT feasible on the provided dataset.** We explicitly **do not** fabricate treatment labels, **do not** present simulated uplift scores as empirical evidence, and **do not** interpret SHAP feature attributions or churn-probability differences as causal treatment effects.

---

## 2. Why Predictive Risk ≠ Persuasion Lift ("Retention Futility")

In a landmark field experiment including wireless telecommunications services, **Ascarza (2018)** (*Journal of Marketing Research*, 55(1), 80–98) demonstrated that targeting the *highest-churn-risk* customers is often suboptimal — and can even backfire ("retention futility"):

- **Sure things** (low risk, would stay anyway): Offers waste budget and compress margin.
- **Lost causes** (extreme risk, already switching): Expensive incentives (e.g., `$80` handset credit) may be ignored or redeemed solely before leaving.
- **Persuadables** (moderate-to-high risk, responsive to intervention): Deliver virtually all positive incremental retention lift.
- **Sleeping dogs** (react negatively to contact): Outreach reminds dormant accounts to cancel.

Our `LightGBM_Tuned` model accurately ranks **baseline churn risk** (`P(Y(0)=1|X)`, Test AUC = **`0.70585`**). It cannot distinguish *Lost causes* from *Persuadables* until paired with randomized intervention outcomes.

---

## 3. Recommended Phase 1 Randomized Controlled Trial (RCT) Protocol

Before rolling out any full-fleet budget, Company A should execute a **two-arm randomized field experiment** per offer tier:

### A. Experimental Design & Endpoints
- **Unit of randomization:** Account/household (`Customer_ID` grouped by household where identifiable to prevent spillover interference / SUTVA violations).
- **Stratification:** Stratify randomization by predicted risk decile, `area`, `months` cohort (`6–10m`, `11–12m`, `13+m`), and `eqpdays` bucket.
- **Primary endpoint:** Binary churn status during the **31–60 day** window post-assignment (matching the dataset definition), plus a **90-day secondary persistence endpoint** to verify retained subscribers do not merely delay cancellation.
- **Secondary / guardrail endpoints:** Net ARPU, gross/DCF contribution margin per assigned account, offer redemption rate, complaint/care call volume, and cannibalization (upgrades by customers who would have upgraded without subsidy).
- **Analysis protocol:** Pre-registered **Intention-to-Treat (ITT)** estimate using difference-in-proportions (and covariate-adjusted regression / CUPED for variance reduction), with a **2-sided $\alpha = 0.05$** and **80% target power**.

### B. Verified Power, MDE & Break-Even Reality Check

All calculations below were computed directly in `enhanced_research/src/run_business_robustness.py` (unpooled & pooled-$H_0$ normal approximations, 2-sided $\alpha = 0.05$, 80% power, assuming `ARPU = $50`, `18m`, `50%` margin, `10%` annual discount → **undiscounted margin CLV = `$450.00`**, **DCF margin CLV = `$417.65`**):

| Pilot Design | $p_0$ (Control Churn) | Break-Even Drop ($\Delta_{\text{BE}}$) | MDE (Unpooled / Pooled-$H_0$) | Power at $\Delta_{\text{BE}}$ | Feasibility Assessment |
|:---|:---:|:---:|:---:|:---:|:---|
| **Sample Prior — Red** (`N=3,000`, 80/20: 2,400/600, undiscounted CLV) | 79.03% | 17.78 pp | 5.29 / 5.48 pp | 100.0% | Statistically overpowered (`N=331` suffices) — **but sample prior is inflated!** |
| **Sample Prior — Amber** (`N=7,000`, 50/50: 3,500/3,500, undiscounted CLV) | 58.93% | 3.33 pp | 3.31 / 3.31 pp | 80.49% | Properly powered (`N=6,913` required) under sample prior |
| **Sample Prior — Amber** (`N=7,000`, 50/50, **DCF CLV**) | 58.93% | 3.59 pp | 3.31 / 3.31 pp | 85.92% | Properly powered under sample prior |
| **Real-World 2% Prior — Top 10% Red ($80)** | **9.97%** | **19.15 pp** | 3.70 / 3.43 pp | N/A *(impossible!)* | **CRITICAL: $\Delta_{\text{BE}} > p_0$!** An `$80` offer **cannot mathematically break even** when baseline churn is only `9.97%`! |
| **Real-World 2% Prior — Amber ($15)** | **3.58%** | **3.59 pp** | 0.97 / 0.97 pp | N/A *(boundary!)* | **CRITICAL: $\Delta_{\text{BE}} \approx p_0$!** Only the very top tail of calibrated scores (`p > 0.24` at base 15% save rate) clears break-even! |

> **Critical Methodological Insight:** Note that in the code's raw `calc_pilot_power_mde` output, clamping `p1 = max(p0 - d_be, 1e-6)` yields a mathematical `100.0%` power number for the 2%-prior Red/Amber rows — **that is physically infeasible** whenever $\Delta_{\text{BE}} \ge p_0$, because churn rate cannot drop below 0%! In real operations at a 2%/month fleet base rate, **low-cost automated offers (`$5–$15`) restricted strictly to the highest-score EV-positive tail** are required, rather than `$80` handset subsidies across the top 10%.

---

## 4. Phase 2 Post-Pilot Uplift Modeling Roadmap

Once Phase 1 RCT data (`X_i, W_i, Y_i`) are collected (e.g., logging all offers, control holds, and 31–60d outcomes):
1. Estimate **Average Treatment Effect (ATE)** per cohort using ITT difference-in-means with 95% confidence intervals.
2. Fit **meta-learners** (**S-, T-, and X-learners**; Künzel et al., 2019) and **Causal Forests** on `(X_i, W_i, Y_i)` to estimate Conditional Average Treatment Effects $\hat{\tau}(x_i)$.
3. Evaluate uplift ranking via **Qini curves / AUUC** and **Expected Incremental Profit** (net of unit offer cost and cannibalization).
4. Deploy **EV-optimal policy assignment**: assign offer $a^*$ maximizing $\hat{\tau}_{a^*}(x_i) \cdot \text{CLV}_{\text{DCF},i} - C_{a^*}$, defaulting to `No Offer` whenever the maximum is $\le 0$.
