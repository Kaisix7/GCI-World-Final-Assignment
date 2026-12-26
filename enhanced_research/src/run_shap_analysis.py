from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import shap
from sklearn.model_selection import StratifiedKFold, train_test_split

warnings.filterwarnings("ignore")

SCRIPT_DIR = Path(__file__).resolve().parent
ENH_DIR = SCRIPT_DIR.parent
ROOT_DIR = ENH_DIR.parent
RAW_DIR = ROOT_DIR / "data" / "raw"
ART_DIR = ENH_DIR / "artifacts"
FIG_DIR = ENH_DIR / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(SCRIPT_DIR))
from pipeline import RANDOM_STATE, build_base_frame, load_merged_raw, prepare_native_cats

sns.set_theme(style="whitegrid", context="notebook")
plt.rcParams.update({"figure.dpi": 130, "savefig.bbox": "tight"})


def main():
    df_raw = load_merged_raw(RAW_DIR)
    df_eng = build_base_frame(df_raw, use_engineered=True, drop_temporal_caution=False)
    X_all = df_eng.drop(columns=["churn"])
    y_all = df_eng["churn"].astype(int)

    X_dev, X_test, y_dev, y_test = train_test_split(
        X_all, y_all, test_size=0.20, random_state=RANDOM_STATE, stratify=y_all
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_dev, y_dev, test_size=0.125, random_state=RANDOM_STATE, stratify=y_dev
    )

    bundle = joblib.load(ART_DIR / "champion_lgbm.joblib")
    meta = joblib.load(ART_DIR / "feature_metadata.joblib")
    cat_cols = meta["cat_cols"]
    clf = bundle["clf"]

    _, X_val_c = prepare_native_cats(X_train, X_val, cat_cols, for_catboost=False)
    explainer = shap.TreeExplainer(clf)

    n_shap = 4000
    rng = np.random.default_rng(RANDOM_STATE)
    sample_idx = rng.choice(len(X_val_c), size=n_shap, replace=False)
    X_shap = X_val_c.iloc[sample_idx].copy()
    p_shap = clf.predict_proba(X_shap)[:, 1]
    y_shap = y_val.iloc[sample_idx].values

    shap_exp = explainer(X_shap)
    sv = shap_exp.values
    if sv.ndim == 3:
        sv = sv[:, :, 1]
        base_val = float(explainer.expected_value[1])
    else:
        base_val = float(np.ravel(explainer.expected_value)[0])

    mean_abs = np.abs(sv).mean(axis=0)
    imp_df = pd.DataFrame({
        "feature": X_shap.columns,
        "mean_abs_shap": mean_abs,
        "lgbm_split_gain": clf.booster_.feature_importance(importance_type="gain"),
        "lgbm_split_count": clf.booster_.feature_importance(importance_type="split"),
    }).sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)
    imp_df.to_csv(ART_DIR / "shap_global_importance.csv", index=False)
    print("Top 15 Features by Mean |SHAP| (n=4,000 validation sample, log-odds):")
    print(imp_df.head(15).round(4).to_string(index=False))

    plt.figure(figsize=(10.0, 6.8))
    shap.summary_plot(sv, X_shap, max_display=18, show=False)
    plt.title("SHAP Beeswarm Summary — LightGBM_Tuned (Validation Sample n = 4,000)\nFeature Attribution in Log-Odds Space (Predictive, NOT Causal)", fontsize=11, pad=12)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "shap_01_beeswarm_summary.png")
    plt.close()

    top15 = imp_df.head(15).iloc[::-1]
    fig, ax = plt.subplots(figsize=(9.0, 5.8))
    ax.barh(top15["feature"], top15["mean_abs_shap"], color="#1E40AF")
    for i, (_, r) in enumerate(top15.iterrows()):
        ax.text(r["mean_abs_shap"] + 0.002, i, f"{r['mean_abs_shap']:.3f}", va="center", fontsize=8.2, fontweight="bold")
    ax.set_xlabel("Mean |SHAP Value| (|Log-Odds Contribution|)")
    ax.set_title("Global Feature Importance by Mean |SHAP| (Validation Sample n = 4,000)")
    plt.savefig(FIG_DIR / "shap_02_global_bar.png")
    plt.close()

    dep_candidates = [c for c in ["eqpdays", "months", "change_mou", "hnd_price"] if c in X_shap.columns]
    fig, axes = plt.subplots(2, 2, figsize=(13.0, 9.0))
    for ax, feat in zip(axes.flat, dep_candidates):
        fi = list(X_shap.columns).index(feat)
        xv = X_shap[feat].astype(float).values
        yv = sv[:, fi]
        q_lo, q_hi = np.nanpercentile(xv, 1), np.nanpercentile(xv, 99)
        mask = (xv >= q_lo) & (xv <= q_hi) & np.isfinite(xv)
        color_feat = "months" if feat == "eqpdays" else "eqpdays"
        ci = list(X_shap.columns).index(color_feat)
        cv = np.clip(X_shap[color_feat].astype(float).values[mask], np.nanpercentile(X_shap[color_feat].astype(float), 5), np.nanpercentile(X_shap[color_feat].astype(float), 95))
        sc = ax.scatter(xv[mask], yv[mask], c=cv, cmap="coolwarm", s=8, alpha=0.45)
        ax.axhline(0, color="black", linestyle="--", linewidth=0.9)
        cb = plt.colorbar(sc, ax=ax)
        cb.set_label(color_feat, fontsize=8)
        ax.set_xlabel(f"{feat} (1st–99th pct display range)")
        ax.set_ylabel(f"SHAP({feat}) [log-odds]")
        ax.set_title(f"SHAP Dependence: {feat} (colored by {color_feat})")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "shap_03_dependence_grid.png")
    plt.close()

    rep_idx = {
        "High_Risk_Red": int(np.argsort(p_shap)[-5]),
        "Moderate_Risk_Amber": int(np.argsort(np.abs(p_shap - 0.58))[0]),
        "Low_Risk_Green": int(np.argsort(p_shap)[5]),
    }
    local_records = []
    fig, axes = plt.subplots(3, 1, figsize=(10.5, 11.2))
    for ax, (label, idx) in zip(axes, rep_idx.items()):
        vals = sv[idx]
        top_k = np.argsort(np.abs(vals))[-10:]
        fnames = [f"{X_shap.columns[k]} = {X_shap.iloc[idx, k]}" for k in top_k]
        fvals = vals[top_k]
        cols = ["#DC2626" if v > 0 else "#1E40AF" for v in fvals]
        ax.barh(fnames, fvals, color=cols)
        ax.axvline(0, color="black", linewidth=0.9)
        ax.set_xlabel("SHAP Contribution to Churn Log-Odds")
        ax.set_title(f"{label} Customer | Predicted p = {p_shap[idx]:.3f} | Base log-odds = {base_val:.3f} | Actual y = {y_shap[idx]}")
        local_records.append({
            "profile": label,
            "val_row": int(X_val.index[sample_idx[idx]]),
            "pred_prob": float(p_shap[idx]),
            "actual_churn": int(y_shap[idx]),
            "top_drivers": [{"feature": str(X_shap.columns[k]), "value": str(X_shap.iloc[idx, k]), "shap": float(vals[k])} for k in top_k[::-1]],
        })
    plt.tight_layout()
    plt.savefig(FIG_DIR / "shap_04_individual_profiles.png")
    plt.close()

    tier_lbl = np.where(p_shap >= 0.70, "Red (>=0.70)", np.where(p_shap >= 0.50, "Amber (0.50-0.70)", "Green (<0.50)"))
    top8_feats = imp_df.head(8)["feature"].tolist()
    seg_rows = []
    for t in ["Red (>=0.70)", "Amber (0.50-0.70)", "Green (<0.50)"]:
        m = tier_lbl == t
        row = {"Tier": t, "n": int(m.sum())}
        for f in top8_feats:
            fi = list(X_shap.columns).index(f)
            row[f] = float(sv[m, fi].mean())
        seg_rows.append(row)
    seg_df = pd.DataFrame(seg_rows).set_index("Tier")
    seg_df.to_csv(ART_DIR / "shap_segment_means.csv")

    fig, ax = plt.subplots(figsize=(10.5, 3.8))
    sns.heatmap(seg_df[top8_feats], annot=True, fmt=".3f", cmap="RdBu_r", center=0, ax=ax, cbar_kws={"label": "Mean SHAP (log-odds)"})
    ax.set_title("Segment-Level Mean SHAP Attribution Across Risk Tiers (Validation Sample n = 4,000)")
    plt.xticks(rotation=25, ha="right")
    plt.savefig(FIG_DIR / "shap_05_segment_heatmap.png")
    plt.close()

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    from lightgbm import LGBMClassifier
    fold_ranks = {}
    fold_imps = {}
    for fold, (tr_i, va_i) in enumerate(skf.split(X_train, y_train), 1):
        tr_c, _ = prepare_native_cats(X_train.iloc[tr_i], X_train.iloc[va_i], cat_cols, for_catboost=False)
        m = LGBMClassifier(
            n_estimators=600, learning_rate=0.025, num_leaves=40, max_depth=7,
            subsample=0.80, subsample_freq=1, colsample_bytree=0.70,
            min_child_samples=60, reg_alpha=1.5, reg_lambda=4.0,
            cat_smooth=20.0, cat_l2=10.0, random_state=RANDOM_STATE + fold, verbose=-1, n_jobs=-1
        )
        m.fit(tr_c, y_train.iloc[tr_i])
        g = m.booster_.feature_importance(importance_type="gain")
        fold_imps[f"fold_{fold}"] = g
        fold_ranks[f"fold_{fold}"] = pd.Series(g).rank(ascending=False).values
    rank_df = pd.DataFrame(fold_ranks, index=X_train.columns)
    spearman_pairs = []
    for i in range(1, 6):
        for j in range(i + 1, 6):
            r = rank_df[f"fold_{i}"].corr(rank_df[f"fold_{j}"], method="spearman")
            spearman_pairs.append(float(r))
    imp_stab = pd.DataFrame(fold_imps, index=X_train.columns)
    imp_stab["mean_gain"] = imp_stab.mean(axis=1)
    imp_stab["std_gain"] = imp_stab.iloc[:, :5].std(axis=1)
    imp_stab["cv_gain"] = imp_stab["std_gain"] / (imp_stab["mean_gain"] + 1e-9)
    imp_stab = imp_stab.sort_values("mean_gain", ascending=False)
    imp_stab.to_csv(ART_DIR / "feature_importance_stability.csv")

    shap_summary = {
        "n_shap_validation": n_shap,
        "base_log_odds": base_val,
        "top10_mean_abs_shap": imp_df.head(10)[["feature", "mean_abs_shap"]].to_dict(orient="records"),
        "local_profiles": local_records,
        "fold_rank_spearman_mean": float(np.mean(spearman_pairs)),
        "fold_rank_spearman_min": float(np.min(spearman_pairs)),
        "fold_rank_spearman_max": float(np.max(spearman_pairs)),
        "non_causal_note": "SHAP values quantify predictive log-odds attribution within LightGBM_Tuned; they do not identify causal treatment effects.",
    }
    with open(ART_DIR / "shap_summary.json", "w") as f:
        json.dump(shap_summary, f, indent=2)
    print(f"5-fold Gain Importance Rank Stability — Spearman r: mean={np.mean(spearman_pairs):.4f} [{np.min(spearman_pairs):.4f}, {np.max(spearman_pairs):.4f}]")
    print("Saved Stage D SHAP artifacts & plots.")


if __name__ == "__main__":
    main()
