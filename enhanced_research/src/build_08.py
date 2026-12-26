import json

def md(t): return {"cell_type": "markdown", "metadata": {}, "source": [l + "\n" for l in t.strip("\n").splitlines()]}
def code(t): return {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": [l + "\n" for l in t.strip("\n").splitlines()]}

cells = [
    md("""# 08 — Profit-Oriented Business Optimization & Prior-Shift Sensitivity

**Objective:** Translate `LightGBM_Tuned` churn risk scores into a financially defensible, transparent retention optimization framework grounded in CLV (Gupta et al., 2004), Expected Maximum Profit (Verbraken et al., 2013), and **Bayes prior-odds shift recalibration** (Saerens et al., 2002).

**Why Prior-Shift Analysis Matters (Critical Upgrade):**
- The provided dataset has **49.56% churn**, unusually balanced relative to real-world telecom monthly churn (~1.5%–3%/month).
- Treating raw 50/50 probabilities as live-fleet probabilities overstates churn counts and can make fixed-threshold campaigns appear profitable when they actually **lose money** at realistic base rates!
- We therefore model **four churn-prior regimes**: `2%`, `5%`, `10%`, and the raw `49.56%` sample rate, alongside **Conservative / Base / Optimistic** assumptions and **18-month undiscounted vs. DCF CLV** (10% annual discount rate).

**Transparency of Assumptions:**
- **Observed data:** `LightGBM_Tuned` frozen test predictions (`n = 20,000`, scaled `5×` to represent a hypothetical 100k fleet).
- **Hypothetical assumptions (NOT empirical Company A facts):** ARPU ($45–$55), contribution/EBITDA margin (40%–55%, base 50%), discount rate (10%/yr), unit offer costs ($80 Red, $15 Amber), conditional save rates (12%–32% Red, 8%–20% Amber)."""),

    code("""import json
from pathlib import Path
import pandas as pd
from IPython.display import Image, display

ART = Path("artifacts") if Path("08_business_optimization.ipynb").exists() else Path("enhanced_research/artifacts")
FIG = Path("figures") if Path("08_business_optimization.ipynb").exists() else Path("enhanced_research/figures")

fin_df = pd.read_csv(ART / "business_scenarios_prior_shift.csv")
opt_df = pd.read_csv(ART / "optimal_policy_by_prior.csv")
sub_df = pd.read_csv(ART / "robustness_subgroups.csv")
ks_df = pd.read_csv(ART / "distribution_shift_ks.csv")
with open(ART / "business_robustness_summary.json") as f:
    summary = json.load(f)

print(f"CLV Benchmarks (ARPU=$50, 18m, 50% margin, 10% annual disc): Gross=${summary['clv_gross_18']:.2f} | Undiscounted Margin=${summary['clv_ebitda_18']:.2f} | DCF Margin=${summary['clv_dcf_18_10pct']:.2f}")
print("\\n=== Fixed Top-Tier / Threshold Strategy Under Prior-Shift Scenarios (Fleet N=100,000) ===")
display(fin_df)
print("\\n=== EV-Optimal Per-Customer Offer Policy (Offer Only When E[DCF Profit] > 0) ===")
display(opt_df)
print("\\n=== Phase 1 RCT / A/B Pilot Power & MDE Verification ===")
display(pd.DataFrame([{"Pilot": k, **v} for k, v in summary["pilot_power"].items()]))"""),

    md("## Sensitivity Surface, Prior-Shift Plots & Robustness Checks"),

    code("""for img_name in ["biz_01_prior_shift_and_optimal_policy.png", "biz_02_sensitivity_breakeven.png", "rob_01_subgroup_performance.png"]:
    p = FIG / img_name
    if p.exists():
        print(img_name)
        display(Image(filename=str(p)))
print("\\n=== Train vs Test Distribution-Shift Check (KS Statistic) ===")
display(ks_df)"""),

    md("""## Executive Takeaway

1. **Fixed high-volume campaigns are fragile to base-rate mismatch:** Under realistic low churn priors (2%–5%), applying blanket $80 Red offers to the top 10% destroys value.
2. **Expected-Value (EV) optimization solves this:** Routing each subscriber to the action (`Red $80`, `Amber $15`, or `No Offer $0`) that maximizes $E[\\text{DCF Profit}] = \\hat{p}_{\\text{adj},i} \\cdot r_a \\cdot \\text{CLV}_{\\text{DCF}} - C_a$ preserves positive ROI across *every* churn-prior regime.
3. **Mandatory next step:** Replace hypothetical save rates ($r_{\\text{Red}}, r_{\\text{Amber}}$) with empirically measured causal lift from a **Phase 1 RCT** before scaling fleet spend.""")
]

nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}, "language_info": {"name": "python", "version": "3.14"}}, "nbformat": 4, "nbformat_minor": 5}
with open("enhanced_research/08_business_optimization.ipynb", "w") as f:
    json.dump(nb, f, indent=1)
print("Wrote enhanced_research/08_business_optimization.ipynb")
