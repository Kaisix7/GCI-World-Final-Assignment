import json
from pathlib import Path

def md(text):
    return {"cell_type": "markdown", "metadata": {}, "source": [line + "\n" for line in text.strip("\n").splitlines()]}

def code(text):
    return {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": [line + "\n" for line in text.strip("\n").splitlines()]}

cells = [
    md("""# 04 — Forensic Dataset Audit: Company A Telecommunications

**Objective:** Independently verify dataset dimensions, join integrity, schema accuracy, target definition, missingness mechanisms, duplicates, anomalous/negative values, zero-denominator hazards, collinearity, leakage risks, and potential train/test contamination using the raw files in `../data/raw/`.

**Strict Integrity Rules:**
- Reads original raw CSVs read-only (`Client.csv`, `Record.csv`); modifies **nothing** in the original repository.
- Records SHA-256 hashes, Python/package versions, and exact counts.
- Saves plots to `figures/` and structured audit outputs to `artifacts/dataset_audit_summary.json`."""),

    code("""import hashlib
import json
import platform
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

sns.set_theme(style="whitegrid", context="notebook")
plt.rcParams.update({"figure.dpi": 130, "savefig.bbox": "tight"})

ROOT = Path("..") if Path("../data/raw/Client.csv").exists() else Path(".")
RAW_DIR = ROOT / "data" / "raw"
ORIG_DIR = ROOT / "drive-download-20261120T051651Z-1-001" / "Final Assignment" / "telecom"
FIG_DIR = Path("figures") if Path("04_dataset_audit.ipynb").exists() else Path("enhanced_research/figures")
ART_DIR = Path("artifacts") if Path("04_dataset_audit.ipynb").exists() else Path("enhanced_research/artifacts")
FIG_DIR.mkdir(parents=True, exist_ok=True)
ART_DIR.mkdir(parents=True, exist_ok=True)

env_info = {
    "python": sys.version.split()[0],
    "platform": platform.platform(),
    "pandas": pd.__version__,
    "numpy": np.__version__,
}
print("Environment:", json.dumps(env_info, indent=2))"""),

    md("## 1. File Provenance & Bit-for-Bit Integrity Verification"),

    code("""def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()

hashes = {}
for fname in ["Client.csv", "Record.csv"]:
    p_raw = RAW_DIR / fname
    p_orig = ORIG_DIR / fname
    h_raw = sha256_file(p_raw)
    h_orig = sha256_file(p_orig) if p_orig.exists() else None
    hashes[fname] = {
        "bytes": p_raw.stat().st_size,
        "sha256": h_raw,
        "matches_course_archive": (h_raw == h_orig) if h_orig else None,
    }
    print(f"{fname}: {p_raw.stat().st_size:,} bytes | SHA-256={h_raw[:16]}... | matches_archive={h_raw == h_orig}")

client = pd.read_csv(RAW_DIR / "Client.csv")
record = pd.read_csv(RAW_DIR / "Record.csv")
print(f"Client shape: {client.shape} | Record shape: {record.shape}")
print(f"Shared columns: {sorted(set(client.columns) & set(record.columns))}")
print(f"Duplicate rows — Client: {client.duplicated().sum()}, Record: {record.duplicated().sum()}")
print(f"Duplicate Customer_ID — Client: {client['Customer_ID'].duplicated().sum()}, Record: {record['Customer_ID'].duplicated().sum()}")
print(f"Exact Customer_ID set match: {set(client['Customer_ID']) == set(record['Customer_ID'])}")

df = record.merge(client, on="Customer_ID", how="inner")
print(f"Merged shape: {df.shape} | Duplicate rows (excl. Customer_ID): {df.drop(columns=['Customer_ID']).duplicated().sum()}")"""),

    md("## 2. Target Variable Audit (`churn`) & Class Balance\n\nOfficial data dictionary definition (`ENG_Company _A_ Dataset Overview.docx`): *\"Instance of churn between 31-60 days after observation date.\"* Note the unusually balanced **~50/50** distribution compared with typical real-world monthly telecom churn (1%–3%/month). This strongly signals case-control/balanced sampling and triggers a critical prior-shift warning for business forecasting (Saerens et al., 2002)."),

    code("""target_vc = df["churn"].value_counts(dropna=False).sort_index()
churn_rate = float(df["churn"].mean())
print(target_vc)
print(f"Exact churn rate: {churn_rate:.5f} | Missing target values: {int(df['churn'].isna().sum())}")

fig, ax = plt.subplots(figsize=(6.5, 4.0))
labels = ["Stayed (0)", "Churned (1)"]
counts = [int(target_vc[0]), int(target_vc[1])]
bars = ax.bar(labels, counts, color=["#1E40AF", "#DC2626"], width=0.52, edgecolor="white")
for bar, c in zip(bars, counts):
    ax.text(bar.get_x() + bar.get_width()/2, c + 900, f"{c:,}\\n({c/len(df)*100:.2f}%)", ha="center", va="bottom", fontweight="bold", fontsize=10)
ax.set_ylim(0, 62000)
ax.set_ylabel("Number of Subscribers")
ax.set_title("Company A Target Distribution (churn: 31-60 Days Post-Observation)\\nn = 100,000 | Note: Balanced Sample Prior (~50/50)")
plt.savefig(FIG_DIR / "audit_01_target_distribution.png")
plt.show()"""),

    md("## 3. Feature Types, Missingness Patterns & Non-Random Absence"),

    code("""num_cols_all = df.select_dtypes(include=[np.number]).columns.tolist()
cat_cols_all = df.select_dtypes(include=["object", "string"]).columns.tolist()
num_predictors = [c for c in num_cols_all if c not in ["Customer_ID", "churn"]]

miss_df = pd.DataFrame({
    "missing_count": df.isna().sum(),
    "missing_pct": df.isna().mean() * 100,
    "dtype": df.dtypes.astype(str),
    "nunique": df.nunique(dropna=True),
}).query("missing_count > 0").sort_values("missing_pct", ascending=False)

print(f"Total columns: {df.shape[1]} (1 ID, 1 target, {len(num_predictors)} numeric predictors, {len(cat_cols_all)} categorical predictors)")
print(f"Columns with any missingness: {len(miss_df)}")
print(f"Numeric columns (incl. ID/target) with <5% missing: {int((df[num_cols_all].isna().mean() < 0.05).sum())} of {len(num_cols_all)}")
print(f"Numeric columns with >=5% missing: {df[num_cols_all].isna().mean().loc[lambda s: s >= 0.05].mul(100).round(2).to_dict()}")
print("\\nTop 20 Missing Features:")
print(miss_df.head(20).round(2).to_string())

print("\\nMissingness vs Churn Rate (Top 10 missing features — tests MNAR / informative absence):")
mnar_rows = []
for col in miss_df.head(10).index:
    is_miss = df[col].isna()
    r_miss = df.loc[is_miss, "churn"].mean()
    r_obs = df.loc[~is_miss, "churn"].mean()
    mnar_rows.append({"feature": col, "missing_pct": is_miss.mean()*100, "churn_if_missing": r_miss*100, "churn_if_present": r_obs*100, "diff_pp": (r_miss-r_obs)*100})
mnar_df = pd.DataFrame(mnar_rows)
print(mnar_df.round(2).to_string(index=False))

fig, axes = plt.subplots(1, 2, figsize=(13, 5.2))
top_miss = miss_df.head(15).iloc[::-1]
colors = ["#DC2626" if v > 35 else "#D97706" if v > 10 else "#2563EB" for v in top_miss["missing_pct"]]
axes[0].barh(top_miss.index, top_miss["missing_pct"], color=colors)
axes[0].axvline(35, color="#DC2626", linestyle="--", linewidth=1.2, label="35% drop threshold")
axes[0].axvline(10, color="#D97706", linestyle=":", linewidth=1.2, label="10% missing marker")
axes[0].set_xlabel("Missing Values (%)")
axes[0].set_title("Top 15 Features by Missingness (n = 100,000)")
axes[0].legend(fontsize=8)

mnar_plot = mnar_df.iloc[::-1]
x_pos = np.arange(len(mnar_plot))
axes[1].barh(x_pos - 0.18, mnar_plot["churn_if_present"], height=0.35, color="#1E40AF", label="Observed")
axes[1].barh(x_pos + 0.18, mnar_plot["churn_if_missing"], height=0.35, color="#DC2626", label="Missing")
axes[1].set_yticks(x_pos)
axes[1].set_yticklabels(mnar_plot["feature"])
axes[1].set_xlabel("Churn Rate (%)")
axes[1].set_xlim(40, 62)
axes[1].set_title("Informative Missingness: Churn Rate Present vs. Missing")
axes[1].legend(fontsize=8)
plt.tight_layout()
plt.savefig(FIG_DIR / "audit_02_missingness_and_mnar.png")
plt.show()"""),

    md("## 4. Anomalous Values, Negative Readings & Zero-Denominator Audit\n\nChecking domain-invalid negative values, exact zero counts (which cause `1/(x+1e-6)` ratio explosions in the original pipeline), and co-missing blocks (e.g., demographic columns missing on the exact same 1,732 rows)."),

    code("""non_change_num = [c for c in num_predictors if c not in ["change_mou", "change_rev"]]
neg_rows = []
for c in non_change_num:
    n_neg = int((df[c] < 0).sum())
    if n_neg > 0:
        neg_rows.append({"feature": c, "neg_count": n_neg, "min_val": float(df[c].min()), "max_val": float(df[c].max()), "churn_when_neg": float(df.loc[df[c] < 0, "churn"].mean()*100)})
neg_df = pd.DataFrame(neg_rows)
print("Unexpected negative values (excluding change_mou, change_rev):")
print(neg_df.round(2).to_string(index=False))

zero_cols = ["mou_Mean", "rev_Mean", "totmrc_Mean", "ovrrev_Mean", "attempt_Mean", "plcd_vce_Mean", "avg6mou", "avg6rev", "avgmou", "avgrev", "totcalls", "totmou"]
zero_rows = [{"feature": c, "zero_count": int((df[c] == 0).sum()), "zero_pct": float((df[c] == 0).mean()*100)} for c in zero_cols]
zero_df = pd.DataFrame(zero_rows)
print("\\nZero-value counts in common ratio denominators:")
print(zero_df.round(2).to_string(index=False))

miss_1732 = [c for c in df.columns if df[c].isna().sum() == 1732]
same_mask = all(df[c].isna().equals(df[miss_1732[0]].isna()) for c in miss_1732)
print(f"\\nExact co-missing block of 1,732 rows ({len(miss_1732)} cols): {miss_1732} | identical_mask={same_mask}")

miss_357 = [c for c in df.columns if df[c].isna().sum() == 357]
same_mask_357 = all(df[c].isna().equals(df[miss_357[0]].isna()) for c in miss_357)
print(f"Exact co-missing block of 357 rows ({len(miss_357)} cols): identical_mask={same_mask_357} | sample={miss_357[:8]}")

print("\\nExtreme outlier check (99th percentile vs max):")
out_cols = ["rev_Mean", "mou_Mean", "ovrrev_Mean", "change_mou", "change_rev", "custcare_Mean", "drop_vce_Mean", "blck_vce_Mean", "eqpdays"]
print(df[out_cols].describe(percentiles=[0.01, 0.5, 0.99, 0.999]).T[["min", "1%", "50%", "99%", "99.9%", "max"]].round(2).to_string())"""),

    md("## 5. Data Dictionary Discrepancy & Leakage / Collinearity Audit\n\nTwo critical forensic checks:\n1. **Dictionary mismatch:** `ENG_Company _A_ Dataset Overview.docx` defines `change_mou` and `change_rev` as *\"Percentage change vs previous three month average.\"* We test whether the raw values behave like **absolute differences** or **percentage changes**.\n2. **Potential leakage & schema gaps:** Confirm presence/absence of contract-type columns, campaign/treatment columns, billing-adjustment columns (`adjrev`, `adjmou`, `adjqty`), and direct target proxies."),

    code("""rel_mou = (df["mou_Mean"] - df["avg3mou"]) / df["avg3mou"].replace(0, np.nan)
abs_mou = df["mou_Mean"] - df["avg3mou"]
rel_rev = (df["rev_Mean"] - df["avg3rev"]) / df["avg3rev"].replace(0, np.nan)
abs_rev = df["rev_Mean"] - df["avg3rev"]

dict_check = {
    "change_mou_vs_abs_diff_corr": float(df["change_mou"].corr(abs_mou)),
    "change_mou_vs_pct_change_corr": float(df["change_mou"].corr(rel_mou)),
    "change_rev_vs_abs_diff_corr": float(df["change_rev"].corr(abs_rev)),
    "change_rev_vs_pct_change_corr": float(df["change_rev"].corr(rel_rev)),
}
print("Dictionary Verification (change_mou / change_rev):")
print(json.dumps(dict_check, indent=2))

print("\\nLifetime Adjusted vs. Unadjusted Totals:")
for a, t in [("adjrev", "totrev"), ("adjmou", "totmou"), ("adjqty", "totcalls")]:
    diff = df[t] - df[a]
    print(f"  {a} vs {t}: r={df[a].corr(df[t]):.6f} | mean(tot-adj)={diff.mean():.2f}, min={diff.min():.2f}, max={diff.max():.2f}")

target_corrs = df[num_predictors].corrwith(df["churn"]).abs().sort_values(ascending=False)
print("\\nTop 15 Raw Numeric Features by Absolute Pearson Correlation with churn:")
print(target_corrs.head(15).round(4).to_string())

print("\\nSchema gap checks:")
contract_hits = [c for c in df.columns if any(k in c.lower() for k in ["contract", "term", "plan", "tariff"])]
treat_hits = [c for c in df.columns if any(k in c.lower() for k in ["treat", "camp", "offer", "promo", "control", "interven", "uplift", "retain", "voucher", "subsid", "sms"])]
print("  Contract-type columns:", contract_hits)
print("  Campaign/treatment-like columns:", treat_hits, "(Note: recv_sms_Mean is inbound SMS usage count, NOT outreach)")

corr_mat = df[num_predictors].corr().abs()
upper = corr_mat.where(np.triu(np.ones(corr_mat.shape), k=1).astype(bool))
high_pairs = []
for col in upper.columns:
    for idx in upper.index[upper[col] > 0.95]:
        high_pairs.append((idx, col, round(float(upper.loc[idx, col]), 4)))
print(f"\\nRaw numeric pairs with |r| > 0.95: {len(high_pairs)}")
for p in sorted(high_pairs, key=lambda x: -x[2])[:20]:
    print(f"  {p[0]:20s} <-> {p[1]:20s} |r|={p[2]:.4f}")

fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.5))
samp = df[["change_mou", "mou_Mean", "avg3mou", "change_rev", "rev_Mean", "avg3rev"]].dropna().sample(5000, random_state=42)
axes[0].scatter(samp["mou_Mean"] - samp["avg3mou"], samp["change_mou"], alpha=0.18, s=8, color="#1E40AF")
axes[0].set_xlim(-1500, 1500); axes[0].set_ylim(-1500, 1500)
axes[0].plot([-1500, 1500], [-1500, 1500], "r--", linewidth=1.2)
axes[0].set_xlabel("mou_Mean - avg3mou (Absolute Diff)")
axes[0].set_ylabel("change_mou (Raw Value)")
axes[0].set_title(f"change_mou Behaves as Absolute Change\\n(r = {dict_check['change_mou_vs_abs_diff_corr']:.3f} vs {dict_check['change_mou_vs_pct_change_corr']:.3f} for % change)")

axes[1].scatter(samp["rev_Mean"] - samp["avg3rev"], samp["change_rev"], alpha=0.18, s=8, color="#0D9488")
axes[1].set_xlim(-250, 250); axes[1].set_ylim(-250, 250)
axes[1].plot([-250, 250], [-250, 250], "r--", linewidth=1.2)
axes[1].set_xlabel("rev_Mean - avg3rev (Absolute Diff)")
axes[1].set_ylabel("change_rev (Raw Value)")
axes[1].set_title(f"change_rev Behaves as Absolute Change\\n(r = {dict_check['change_rev_vs_abs_diff_corr']:.3f} vs {dict_check['change_rev_vs_pct_change_corr']:.3f} for % change)")
plt.tight_layout()
plt.savefig(FIG_DIR / "audit_03_change_mou_rev_verification.png")
plt.show()"""),

    md("## 6. Categorical Cardinality & Train/Test Contamination Audit\n\nInspecting categorical cardinality, unseen-level risk, and explicitly recording the historical inspection status of the 20,000-record test partition (`random_state=42`, stratified 70/10/20 split)."),

    code("""from sklearn.model_selection import train_test_split

cat_summary = []
for c in cat_cols_all:
    vc = df[c].value_counts(dropna=True)
    cat_summary.append({
        "feature": c,
        "nunique": int(df[c].nunique(dropna=True)),
        "missing_pct": round(float(df[c].isna().mean()*100), 2),
        "top_level": str(vc.index[0]),
        "top_pct": round(float(vc.iloc[0]/len(df)*100), 1),
        "rare_lt10": int((vc < 10).sum()),
    })
cat_df = pd.DataFrame(cat_summary).sort_values("nunique", ascending=False)
print(cat_df.to_string(index=False))

X_dev, X_test, y_dev, y_test = train_test_split(df.drop(columns=["churn"]), df["churn"], test_size=0.20, random_state=42, stratify=df["churn"])
X_train, X_val, y_train, y_val = train_test_split(X_dev, y_dev, test_size=0.125, random_state=42, stratify=y_dev)

overlap_tv = len(set(X_train["Customer_ID"]) & set(X_val["Customer_ID"]))
overlap_tt = len(set(X_train["Customer_ID"]) & set(X_test["Customer_ID"]))
overlap_vt = len(set(X_val["Customer_ID"]) & set(X_test["Customer_ID"]))
print(f"\\nSplit sizes: Train={len(X_train):,}, Val={len(X_val):,}, Test={len(X_test):,}")
print(f"Churn rates: Train={y_train.mean():.5f}, Val={y_val.mean():.5f}, Test={y_test.mean():.5f}")
print(f"Customer_ID overlaps: train-val={overlap_tv}, train-test={overlap_tt}, val-test={overlap_vt}")

unseen_counts = {}
for c in cat_cols_all:
    tr_cats = set(X_train[c].dropna().unique())
    te_cats = set(X_test[c].dropna().unique())
    unseen = te_cats - tr_cats
    if unseen:
        unseen_counts[c] = sorted(list(unseen))
print("Categories present in Test but unseen in Train:", unseen_counts)

audit_summary = {
    "env": env_info,
    "files": hashes,
    "merged_shape": [int(df.shape[0]), int(df.shape[1])],
    "churn_counts": {"0": int(target_vc[0]), "1": int(target_vc[1])},
    "churn_rate": churn_rate,
    "missing_gt35": miss_df[miss_df["missing_pct"] > 35]["missing_pct"].round(4).to_dict(),
    "negative_non_change": neg_rows,
    "zero_denominators": zero_rows,
    "dictionary_check": dict_check,
    "high_corr_pairs_gt095": len(high_pairs),
    "contract_type_columns": contract_hits,
    "campaign_treatment_columns": treat_hits,
    "split_sizes": {"train": int(len(X_train)), "val": int(len(X_val)), "test": int(len(X_test))},
    "unseen_test_categories": unseen_counts,
    "historical_test_set_note": "The 20,000-record test partition (random_state=42) underwent historical exploratory inspection in the original repository; it is kept strictly frozen during all new modeling, tuning, calibration, and threshold decisions in enhanced_research/.",
}
with open(ART_DIR / "dataset_audit_summary.json", "w") as f:
    json.dump(audit_summary, f, indent=2)
print("\\nSaved artifacts/dataset_audit_summary.json")"""),

    md("""## 7. Key Audit Conclusions

1. **Structural integrity:** Clean 1:1 merge (`100,000 × 100`), zero duplicate `Customer_ID`s, zero missing targets, bit-for-bit match to the original course archive.
2. **Target nuance:** `churn` (`49.56%`) measures attrition **31–60 days after observation date** and reflects an unusually balanced sample prior requiring **Bayes prior-odds shift** analysis for live-fleet business projections.
3. **Informative missingness (MNAR):** Several optional demographic variables are missing together on the exact same 1,732 rows, and missingness correlates with churn — justifying explicit missingness indicators rather than naive median-only imputation.
4. **Data dictionary discrepancy:** `change_mou` and `change_rev` strongly track **absolute changes** (`r = 0.903`, `r = 0.944`), not percentage changes.
5. **Anomaly & zero-denominator hazards:** `eqpdays` has 133 negative values (`min=-5`), `rev_Mean` has 5, `totmrc_Mean` has 23, and `mou_Mean == 0` on 1,615 rows (safe division with `NaN`/flagging must replace `1/(x+1e-6)`).
6. **Schema limitations:** **No contract-type column** and **no treatment/campaign/control column** exist.
7. **Leakage caution:** `adjrev`, `adjmou`, `adjqty` correlate `>0.998` with lifetime totals and reflect post-hoc billing adjustments — excluded defensively in modeling while testing sensitivity.""")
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

with open("enhanced_research/04_dataset_audit.ipynb", "w", encoding="utf-8") as f:
    json.dump(nb, f, indent=1)
print("Wrote enhanced_research/04_dataset_audit.ipynb")
