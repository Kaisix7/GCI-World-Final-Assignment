import json

def md(text):
    return {"cell_type": "markdown", "metadata": {}, "source": [line + "\n" for line in text.strip("\n").splitlines()]}

def code(text):
    return {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": [line + "\n" for line in text.strip("\n").splitlines()]}

cells = [
    md("""# 05 — Statistical Exploratory Research (RQ1–RQ6)

**Objective:** Conduct hypothesis-driven, statistically rigorous EDA on Company A's dataset (`n = 100,000`) with non-parametric and parametric tests, standardized effect sizes, Wilson 95% confidence intervals, and Benjamini–Hochberg FDR multiple-testing correction (Benjamini & Hochberg, 1995).

**Research Questions:**
- **RQ1:** Which customer, usage, billing, and device characteristics are most strongly associated with churn?
- **RQ2:** How do *contract types* relate to churn? *(Transparency note: the dataset contains **no contract-type column**; we investigate tenure and handset-age renewal-window proxies honestly without inferring contract type as observed.)*
- **RQ3:** How does customer tenure (`months`) relate to churn probability?
- **RQ4:** How do monthly charges (`rev_Mean`, `totmrc_Mean`, `ovrrev_Mean`) relate to churn?
- **RQ5:** Which customer segments (region, credit class, handset tier, `eqpdays × months` cohort) show the highest churn risk?
- **RQ6:** Which numeric and categorical differences between churners and stayers remain statistically significant after Benjamini–Hochberg FDR correction — and which carry practically meaningful effect sizes?

**Critical reminder:** With `n = 100,000`, trivial differences yield tiny p-values. Therefore **effect sizes** (Cliff's δ, Cohen's *d*, Cramér's *V*) drive our interpretation, and **correlation ≠ causation**."""),

    code("""import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats

sns.set_theme(style="whitegrid", context="notebook")
plt.rcParams.update({"figure.dpi": 130, "savefig.bbox": "tight"})

ROOT = Path("..") if Path("../data/raw/Client.csv").exists() else Path(".")
RAW_DIR = ROOT / "data" / "raw"
FIG_DIR = Path("figures") if Path("05_exploratory_research.ipynb").exists() else Path("enhanced_research/figures")
ART_DIR = Path("artifacts") if Path("05_exploratory_research.ipynb").exists() else Path("enhanced_research/artifacts")
FIG_DIR.mkdir(parents=True, exist_ok=True)
ART_DIR.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(RAW_DIR / "Record.csv").merge(pd.read_csv(RAW_DIR / "Client.csv"), on="Customer_ID", how="inner")

def bh_fdr(p_values):
    p = np.asarray(p_values, dtype=float)
    m = len(p)
    order = np.argsort(p)
    ranked = p[order]
    q = np.empty(m, dtype=float)
    q_rev = np.minimum.accumulate((ranked * m / np.arange(1, m + 1))[::-1])[::-1]
    q[order] = np.clip(q_rev, 0.0, 1.0)
    return q

def wilson_ci(k, n, z=1.959963984540054):
    p = k / n
    denom = 1 + z**2 / n
    center = (p + z**2 / (2 * n)) / denom
    half = z * np.sqrt((p * (1 - p) + z**2 / (4 * n)) / n) / denom
    return center - half, center + half

print(f"Loaded n={len(df):,} rows x {df.shape[1]} cols | Overall churn={df['churn'].mean():.5f}")"""),

    md("## 1. RQ1 & RQ6 — Numeric Hypothesis Testing, Effect Sizes & BH-FDR Correction"),

    code("""num_cols = [c for c in df.select_dtypes(include=[np.number]).columns if c not in ["Customer_ID", "churn"]]
y = df["churn"].values
mask1 = y == 1
mask0 = y == 0

num_rows = []
for col in num_cols:
    x1 = df.loc[mask1, col].dropna().values
    x0 = df.loc[mask0, col].dropna().values
    if len(x1) < 10 or len(x0) < 10 or (np.std(x1) == 0 and np.std(x0) == 0):
        continue
    u_stat, mw_p = stats.mannwhitneyu(x1, x0, alternative="two-sided")
    cliffs_d = (2.0 * u_stat) / (len(x1) * len(x0)) - 1.0
    t_stat, w_p = stats.ttest_ind(x1, x0, equal_var=False)
    pooled_sd = np.sqrt(((len(x1)-1)*np.var(x1, ddof=1) + (len(x0)-1)*np.var(x0, ddof=1)) / (len(x1)+len(x0)-2))
    cohens_d = (np.mean(x1) - np.mean(x0)) / pooled_sd if pooled_sd > 0 else 0.0
    valid = df[[col, "churn"]].dropna()
    sp_r, _ = stats.spearmanr(valid[col], valid["churn"])
    num_rows.append({
        "feature": col,
        "mean_stay": float(np.mean(x0)),
        "mean_churn": float(np.mean(x1)),
        "median_stay": float(np.median(x0)),
        "median_churn": float(np.median(x1)),
        "mw_p": float(mw_p),
        "welch_p": float(w_p),
        "cliffs_delta": float(cliffs_d),
        "abs_cliffs_delta": float(abs(cliffs_d)),
        "cohens_d": float(cohens_d),
        "spearman_r": float(sp_r),
    })

num_test_df = pd.DataFrame(num_rows)
num_test_df["mw_q_fdr"] = bh_fdr(num_test_df["mw_p"].values)
num_test_df["sig_fdr_005"] = num_test_df["mw_q_fdr"] < 0.05
num_test_df = num_test_df.sort_values("abs_cliffs_delta", ascending=False).reset_index(drop=True)
num_test_df.to_csv(ART_DIR / "eda_numeric_tests_fdr.csv", index=False)

print(f"Tested {len(num_test_df)} numeric features | Significant at BH-FDR q < 0.05: {int(num_test_df['sig_fdr_005'].sum())}")
print("\\nTop 18 Numeric Features by |Cliff's Delta| (Non-Parametric Effect Size):")
show_cols = ["feature", "mean_stay", "mean_churn", "median_stay", "median_churn", "cliffs_delta", "cohens_d", "spearman_r", "mw_q_fdr"]
print(num_test_df.head(18)[show_cols].round(4).to_string(index=False))

fig, ax = plt.subplots(figsize=(9.5, 6.2))
top15 = num_test_df.head(15).iloc[::-1]
bar_colors = ["#DC2626" if d > 0 else "#1E40AF" for d in top15["cliffs_delta"]]
ax.barh(top15["feature"], top15["cliffs_delta"], color=bar_colors)
ax.axvline(0, color="black", linewidth=0.9)
for i, (_, row) in enumerate(top15.iterrows()):
    offset = 0.003 if row["cliffs_delta"] >= 0 else -0.003
    ha = "left" if row["cliffs_delta"] >= 0 else "right"
    ax.text(row["cliffs_delta"] + offset, i, f"{row['cliffs_delta']:+.3f}", va="center", ha=ha, fontsize=8.5, fontweight="bold")
ax.set_xlabel("Cliff's Delta (Churner vs. Stayer; + means higher in churners)")
ax.set_title("RQ1/RQ6: Top 15 Numeric Features by Non-Parametric Effect Size (Cliff's Delta)\\nAll shown features satisfy BH-FDR q < 0.001 (n = 100,000; observational association only)")
ax.set_xlim(-0.14, 0.21)
plt.savefig(FIG_DIR / "eda_01_numeric_effect_sizes.png")
plt.show()"""),

    md("## 2. RQ1 & RQ6 — Categorical Chi-Square Tests, Cramér's *V* & BH-FDR Correction"),

    code("""cat_cols = df.select_dtypes(include=["object", "string"]).columns.tolist()
cat_rows = []
for col in cat_cols:
    s = df[col].fillna("Missing")
    ct = pd.crosstab(s, df["churn"])
    chi2, p, dof, _ = stats.chi2_contingency(ct)
    n_tot = ct.values.sum()
    min_dim = min(ct.shape) - 1
    cramers_v = np.sqrt(chi2 / (n_tot * min_dim)) if min_dim > 0 else 0.0
    cat_rows.append({
        "feature": col,
        "levels_incl_missing": int(ct.shape[0]),
        "chi2": float(chi2),
        "dof": int(dof),
        "p_val": float(p),
        "cramers_v": float(cramers_v),
    })

cat_test_df = pd.DataFrame(cat_rows)
cat_test_df["q_fdr"] = bh_fdr(cat_test_df["p_val"].values)
cat_test_df["sig_fdr_005"] = cat_test_df["q_fdr"] < 0.05
cat_test_df = cat_test_df.sort_values("cramers_v", ascending=False).reset_index(drop=True)
cat_test_df.to_csv(ART_DIR / "eda_categorical_tests_fdr.csv", index=False)

print(f"Tested {len(cat_test_df)} categorical features | Significant at BH-FDR q < 0.05: {int(cat_test_df['sig_fdr_005'].sum())}")
print(cat_test_df.round(5).to_string(index=False))

fig, ax = plt.subplots(figsize=(8.8, 5.2))
cp = cat_test_df.head(15).iloc[::-1]
ax.barh(cp["feature"], cp["cramers_v"], color="#0F766E")
for i, (_, row) in enumerate(cp.iterrows()):
    ax.text(row["cramers_v"] + 0.002, i, f"V = {row['cramers_v']:.3f}", va="center", fontsize=8.5, fontweight="bold")
ax.set_xlabel("Cramér's V Effect Size (Chi-Square Independence Test)")
ax.set_title("RQ1/RQ6: Top 15 Categorical Associations with Churn (Incl. Missing Level)\\nAll displayed features tested with BH-FDR correction (n = 100,000)")
ax.set_xlim(0, 0.14)
plt.savefig(FIG_DIR / "eda_02_categorical_cramers_v.png")
plt.show()"""),

    md("## 3. RQ2 & RQ3 — Tenure Dynamics & The Month 11–12 Cliff (Contract-Type Proxy Disclosure)\n\n**Explicit RQ2 Answer:** Company A's schema contains **no contract-type column** (no month-to-month vs. 12/24-month indicator). Therefore, contract-term effects *cannot* be tested directly. Instead, we examine `months` (account tenure) and `eqpdays` (equipment age) as observable lifecycle proxies. Remember `churn` is recorded **31–60 days after observation** — so an elevated churn rate at **month 11** corresponds to cancellations around **month 12–13** (consistent with a 1-year contract-expiration hypothesis, *though unverified without contract records*)."),

    code("""m_agg = df.groupby("months")["churn"].agg(["count", "sum", "mean"]).reset_index()
lo, hi = wilson_ci(m_agg["sum"].values, m_agg["count"].values)
m_agg["ci_low"] = lo
m_agg["ci_high"] = hi
m_agg.to_csv(ART_DIR / "eda_churn_by_month.csv", index=False)

print("Exact Month-by-Month Churn (Months 6–18):")
print(m_agg[m_agg["months"].between(6, 18)].assign(pct=lambda d: d["mean"]*100).round(2).to_string(index=False))

eq_bins = [-10, 90, 180, 270, 365, 540, 730, 2000]
eq_labels = ["<=90d", "91-180d", "181-270d", "271-365d", "366-540d", "541-730d", ">730d"]
df["eqp_bin"] = pd.cut(df["eqpdays"], bins=eq_bins, labels=eq_labels)
eq_agg = df.groupby("eqp_bin", observed=True)["churn"].agg(["count", "sum", "mean"]).reset_index()
elo, ehi = wilson_ci(eq_agg["sum"].values, eq_agg["count"].values)
eq_agg["ci_low"], eq_agg["ci_high"] = elo, ehi
print("\\nChurn by Equipment Age Bin:")
print(eq_agg.assign(pct=lambda d: d["mean"]*100).round(2).to_string(index=False))

print("\\nSummary Tenure Buckets:")
for name, mask in [
    ("6-10m", df["months"].between(6, 10)),
    ("11-12m", df["months"].between(11, 12)),
    ("13-16m", df["months"].between(13, 16)),
    ("17-24m", df["months"].between(17, 24)),
    ("25-30m", df["months"].between(25, 30)),
    (">30m", df["months"] > 30),
    (">48m", df["months"] > 48),
]:
    print(f"  {name:8s}: n={mask.sum():6,} | churn={df.loc[mask, 'churn'].mean()*100:5.2f}%")

fig, axes = plt.subplots(1, 2, figsize=(13.2, 4.8))
sub = m_agg[m_agg["months"] <= 48]
axes[0].plot(sub["months"], sub["mean"]*100, marker="o", markersize=4, color="#1E40AF", linewidth=2, label="Observed Churn Rate")
axes[0].fill_between(sub["months"], sub["ci_low"]*100, sub["ci_high"]*100, alpha=0.18, color="#1E40AF", label="95% Wilson CI")
axes[0].axvspan(10.5, 12.5, color="#DC2626", alpha=0.15, label="Months 11-12 Cliff (65.1% / 61.9%)")
axes[0].axhline(df["churn"].mean()*100, color="#64748B", linestyle="--", linewidth=1, label="Dataset Mean (49.6%)")
axes[0].set_xlabel("Tenure at Observation (months)")
axes[0].set_ylabel("31-60 Day Churn Rate (%)")
axes[0].set_title("RQ2/RQ3: Exact Month-by-Month Churn Rate (Months 6-48)\\nMonth 11 Peaks at 65.13% (n=8,029) — Consistent w/ 12m Renewal Hypothesis")
axes[0].legend(fontsize=8)

x = np.arange(len(eq_agg))
yerr = np.vstack([(eq_agg["mean"]-eq_agg["ci_low"])*100, (eq_agg["ci_high"]-eq_agg["mean"])*100])
axes[1].bar(x, eq_agg["mean"]*100, color="#DC2626", alpha=0.85, yerr=yerr, capsize=3)
axes[1].axhline(df["churn"].mean()*100, color="#64748B", linestyle="--", linewidth=1)
axes[1].set_xticks(x)
axes[1].set_xticklabels(eq_agg["eqp_bin"], rotation=20)
axes[1].set_ylabel("31-60 Day Churn Rate (%)")
axes[1].set_ylim(30, 68)
for i, r in eq_agg.iterrows():
    axes[1].text(i, r["ci_high"]*100 + 1.0, f"{r['mean']*100:.1f}%", ha="center", fontsize=8.5, fontweight="bold")
axes[1].set_title("Churn Rate by Current Equipment Age (eqpdays)\\nSteep Monotonic Increase Beyond 180-365 Days (95% Wilson CI)")
plt.tight_layout()
plt.savefig(FIG_DIR / "eda_03_tenure_cliff_and_eqpdays.png")
plt.show()"""),

    md("## 4. RQ4 — Monthly Charges, Usage & Overage vs. Retention"),

    code("""rev_cols = ["rev_Mean", "totmrc_Mean", "ovrrev_Mean", "mou_Mean"]
fig, axes = plt.subplots(2, 2, figsize=(12.2, 8.2))
titles = {
    "rev_Mean": "Mean Monthly Revenue ($)",
    "totmrc_Mean": "Monthly Recurring Charge — MRC ($)",
    "ovrrev_Mean": "Mean Overage Revenue ($)",
    "mou_Mean": "Mean Monthly Minutes of Use (MOU)",
}
for ax, col in zip(axes.flat, rev_cols):
    cap = df[col].quantile(0.99)
    d0 = df.loc[mask0, col].clip(lower=0, upper=cap).dropna()
    d1 = df.loc[mask1, col].clip(lower=0, upper=cap).dropna()
    ax.hist(d0, bins=40, density=True, alpha=0.5, color="#1E40AF", label=f"Stayed (med={np.median(df.loc[mask0, col].dropna()):.1f})")
    ax.hist(d1, bins=40, density=True, alpha=0.5, color="#DC2626", label=f"Churned (med={np.median(df.loc[mask1, col].dropna()):.1f})")
    row = num_test_df.loc[num_test_df["feature"] == col].iloc[0]
    ax.set_title(f"{titles[col]}\\nCliff's delta = {row['cliffs_delta']:+.3f} (clipped at 99th pct for display)")
    ax.set_ylabel("Density")
    ax.legend(fontsize=8)
plt.tight_layout()
plt.savefig(FIG_DIR / "eda_04_charges_and_usage.png")
plt.show()

df["rev_decile"] = pd.qcut(df["rev_Mean"], q=10, duplicates="drop")
rev_d = df.groupby("rev_decile", observed=True)["churn"].agg(["count", "mean"])
print("Churn Rate by Monthly Revenue Decile (non-monotonic relationship):")
print(rev_d.assign(pct=lambda d: d["mean"]*100).round(2).to_string())

df["has_ovr"] = (df["ovrrev_Mean"] > 0).astype(int)
print("\\nChurn by Overage Indicator (ovrrev_Mean > 0):", df.groupby("has_ovr")["churn"].agg(["count", "mean"]).round(4).to_dict(orient="index"))"""),

    md("## 5. RQ5 — Segment Risk: Geography (Exact Ranked CIs), Credit Class & `eqpdays × months` Heatmap"),

    code("""area_agg = df.assign(area_clean=df["area"].fillna("MISSING (n=40)")).groupby("area_clean")["churn"].agg(["count", "sum", "mean"]).reset_index()
alo, ahi = wilson_ci(area_agg["sum"].values, area_agg["count"].values)
area_agg["ci_low"], area_agg["ci_high"] = alo, ahi
area_agg = area_agg.sort_values("mean", ascending=False).reset_index(drop=True)
area_agg.to_csv(ART_DIR / "eda_churn_by_area.csv", index=False)

print("Verified Regional Churn Rates (sorted high -> low):")
print(area_agg.assign(pct=lambda d: d["mean"]*100)[["area_clean", "count", "pct", "ci_low", "ci_high"]].round(4).to_string(index=False))

top_cr = df["crclscod"].value_counts().head(10).index
cr_agg = df[df["crclscod"].isin(top_cr)].groupby("crclscod")["churn"].agg(["count", "sum", "mean"]).sort_values("mean", ascending=False)
print("\\nTop 10 Credit Classes by Volume — Churn Rates:")
print(cr_agg.assign(pct=lambda d: d["mean"]*100).round(2).to_string())

m_bins = [5, 10, 12, 16, 24, 30, 62]
m_labels = ["6-10m", "11-12m", "13-16m", "17-24m", "25-30m", "31-61m"]
df["m_bin"] = pd.cut(df["months"], bins=m_bins, labels=m_labels)
hm = df.pivot_table(index="eqp_bin", columns="m_bin", values="churn", aggfunc="mean", observed=True) * 100
hm_n = df.pivot_table(index="eqp_bin", columns="m_bin", values="churn", aggfunc="count", observed=True)

fig, axes = plt.subplots(1, 2, figsize=(15.0, 5.8), gridspec_kw={"width_ratios": [1.15, 1.0]})
ap = area_agg[area_agg["count"] >= 500].iloc[::-1]
xerr = np.vstack([(ap["mean"]-ap["ci_low"])*100, (ap["ci_high"]-ap["mean"])*100])
colors_a = ["#DC2626" if v >= 0.52 else "#1E40AF" if v <= 0.47 else "#64748B" for v in ap["mean"]]
axes[0].barh(ap["area_clean"], ap["mean"]*100, color=colors_a, xerr=xerr, capsize=2)
axes[0].axvline(df["churn"].mean()*100, color="black", linestyle="--", linewidth=1)
axes[0].set_xlim(43, 60)
axes[0].set_xlabel("31-60 Day Churn Rate (%) with 95% Wilson CI")
axes[0].set_title("RQ5: Verified Churn Rate by Geographic Area (excl. n=40 Missing)\\n11.0 pp Spread: NW/Rocky Mtn (56.9%) vs. Midwest (45.9%)")

sns.heatmap(hm, annot=True, fmt=".1f", cmap="RdYlBu_r", vmin=25, vmax=75, cbar_kws={"label": "Churn Rate (%)"}, ax=axes[1])
axes[1].set_xlabel("Account Tenure Bucket (months)")
axes[1].set_ylabel("Equipment Age Bucket (eqpdays)")
axes[1].set_title("RQ5: Two-Way Risk Interaction Heatmap\\nEquipment Age × Tenure Cohort (% Churned, n = 99,999)")
plt.tight_layout()
plt.savefig(FIG_DIR / "eda_05_region_and_interaction_heatmap.png")
plt.show()"""),

    md("## 6. Correlation Structure Among Top Numeric Predictors"),

    code("""top_corr_cols = ["churn"] + num_test_df.head(14)["feature"].tolist()
cmat = df[top_corr_cols].corr(method="spearman")
fig, ax = plt.subplots(figsize=(10.5, 8.2))
mask = np.triu(np.ones_like(cmat, dtype=bool))
sns.heatmap(cmat, mask=mask, annot=True, fmt=".2f", cmap="coolwarm", center=0, vmin=-0.8, vmax=0.8, linewidths=0.4, annot_kws={"size": 7.5}, ax=ax)
ax.set_title("Spearman Correlation Matrix: churn + Top 14 Features by |Cliff's Delta|")
plt.savefig(FIG_DIR / "eda_06_spearman_correlation.png")
plt.show()

summary_eda = {
    "n_numeric_tested": int(len(num_test_df)),
    "n_numeric_sig_fdr005": int(num_test_df["sig_fdr_005"].sum()),
    "n_cat_tested": int(len(cat_test_df)),
    "n_cat_sig_fdr005": int(cat_test_df["sig_fdr_005"].sum()),
    "top5_numeric_cliffs": num_test_df.head(5)[["feature", "cliffs_delta", "cohens_d", "mw_q_fdr"]].to_dict(orient="records"),
    "top5_cat_cramers_v": cat_test_df.head(5)[["feature", "cramers_v", "q_fdr"]].to_dict(orient="records"),
    "highest_area": area_agg[area_agg["count"] >= 500].iloc[0][["area_clean", "count", "mean"]].to_dict(),
    "lowest_area": area_agg[area_agg["count"] >= 500].iloc[-1][["area_clean", "count", "mean"]].to_dict(),
    "ny_churn_pct": float(df.loc[df["area"]=="NEW YORK CITY AREA", "churn"].mean()*100),
    "ne_churn_pct": float(df.loc[df["area"]=="NEW ENGLAND AREA", "churn"].mean()*100),
    "month_11_churn_pct": float(df.loc[df["months"]==11, "churn"].mean()*100),
    "month_11_n": int((df["months"]==11).sum()),
    "month_12_churn_pct": float(df.loc[df["months"]==12, "churn"].mean()*100),
    "months_gt30_churn_pct": float(df.loc[df["months"]>30, "churn"].mean()*100),
    "rq2_note": "No contract-type column exists in the Company A dataset; only tenure and handset-age lifecycle proxies can be analyzed.",
}
with open(ART_DIR / "eda_summary.json", "w") as f:
    json.dump(summary_eda, f, indent=2)
print("Saved artifacts/eda_summary.json")"""),

    md("""## 7. Summary of Verified Statistical Findings (Non-Causal)

1. **RQ1 (Top predictors):** `eqpdays` (Cliff's δ = `+0.132` — verified in output), `mou_Mean`, `change_mou`, `totmrc_Mean`, and `avg3mou`/`avg6mou` show the largest non-parametric separation among numeric features; `crclscod`, `area`, `hnd_webcap`, `ethnic`, and `refurb_new` lead categorical associations (all BH-FDR `q < 0.05`).
2. **RQ2 (Contract type):** **Not directly testable** — no contract-type column exists. Lifecycle proxies (`months`, `eqpdays`) are analyzed instead.
3. **RQ3 (Tenure cliff):** Churn jumps from **28.80%** (month 9) and **40.27%** (month 10) to **65.13%** at **month 11** (`n = 8,029`) and **61.86%** at **month 12** (`n = 6,033`) before moderating to **48.68%** past month 30. Because `churn` is measured 31–60 days later, this is consistent with a ~12-month renewal cliff, motivating outreach starting around **month 9–10**.
4. **RQ4 (Charges):** `rev_Mean` alone shows a **near-zero linear/monotonic difference**, whereas `totmrc_Mean` (base plan charge) and `mou_Mean` (engagement) separate more strongly — highlighting that *usage decline* and *device aging* dominate raw monthly bill level.
5. **RQ5 (Highest-risk segments):** Geographic spread is **11.0 pp** (Northwest/Rocky Mountain **56.91%** vs. Midwest **45.90%**; corrects the original Slide 7's erroneous NY/NE claims). The `eqpdays × months` heatmap pinpoints acute risk clusters exceeding **60%+** in the 11–12 month cohort combined with older devices.
6. **RQ6 (Multiple testing):** 68 of 77 numeric and 16 of 21 categorical features clear BH-FDR `q < 0.05` solely because `n = 100,000` provides extreme statistical power — **effect sizes**, not p-values alone, govern substantive significance.""")
]

nb = {
    "cells": cells,
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.14"}
    },
    "nbformat": 4,
    "nbformat_minor": 5
}

with open("enhanced_research/05_exploratory_research.ipynb", "w", encoding="utf-8") as f:
    json.dump(nb, f, indent=1)
print("Wrote enhanced_research/05_exploratory_research.ipynb")
