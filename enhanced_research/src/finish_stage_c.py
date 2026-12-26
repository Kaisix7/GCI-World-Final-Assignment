from __future__ import annotations

import json
import sys
import time
import warnings
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier
from sklearn.calibration import calibration_curve
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier

warnings.filterwarnings("ignore")

SCRIPT_DIR = Path(__file__).resolve().parent
ENH_DIR = SCRIPT_DIR.parent
ROOT_DIR = ENH_DIR.parent
RAW_DIR = ROOT_DIR / "data" / "raw"
ART_DIR = ENH_DIR / "artifacts"
FIG_DIR = ENH_DIR / "figures"

sys.path.insert(0, str(SCRIPT_DIR))
from pipeline import (
    RANDOM_STATE,
    build_base_frame,
    delong_paired_test,
    expected_calibration_error,
    load_merged_raw,
    make_ohe_preprocessor,
    prepare_native_cats,
    split_columns,
)

sns.set_theme(style="whitegrid", context="notebook")
plt.rcParams.update({"figure.dpi": 130, "savefig.bbox": "tight"})


def eval_binary_metrics(y_true, y_prob, threshold=0.50) -> dict:
    y_true = np.asarray(y_true, dtype=int)
    y_prob = np.asarray(y_prob, dtype=float)
    y_pred = (y_prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    return {
        "roc_auc": float(roc_auc_score(y_true, y_prob)),
        "pr_auc": float(average_precision_score(y_true, y_prob)),
        "brier": float(brier_score_loss(y_true, y_prob)),
        "log_loss": float(log_loss(y_true, np.clip(y_prob, 1e-7, 1 - 1e-7))),
        "ece_10": expected_calibration_error(y_true, y_prob, n_bins=10),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
    }


def main():
    t0 = time.perf_counter()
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
    num_cols, cat_cols = split_columns(X_train)

    val_df = pd.DataFrame({"val_idx": X_val.index, "actual_churn": y_val.values})
    test_df = pd.DataFrame({"test_idx": X_test.index, "actual_churn": y_test.values})

    print("[1/6] LogisticRegression_OHE...")
    pre_s = make_ohe_preprocessor(num_cols, cat_cols, scale=True)
    lr = LogisticRegression(C=0.1, max_iter=1000, solver="lbfgs", random_state=RANDOM_STATE)
    lr.fit(pre_s.fit_transform(X_train), y_train)
    val_df["LogisticRegression_OHE"] = lr.predict_proba(pre_s.transform(X_val))[:, 1]
    test_df["LogisticRegression_OHE"] = lr.predict_proba(pre_s.transform(X_test))[:, 1]

    print("[2/6] RandomForest...")
    pre_u = make_ohe_preprocessor(num_cols, cat_cols, scale=False)
    Z_tr_u = pre_u.fit_transform(X_train)
    Z_va_u = pre_u.transform(X_val)
    Z_te_u = pre_u.transform(X_test)
    rf = RandomForestClassifier(n_estimators=300, max_depth=18, min_samples_leaf=20, max_features="sqrt", random_state=RANDOM_STATE, n_jobs=4)
    rf.fit(Z_tr_u, y_train)
    val_df["RandomForest"] = rf.predict_proba(Z_va_u)[:, 1]
    test_df["RandomForest"] = rf.predict_proba(Z_te_u)[:, 1]

    print("[3/6] ExtraTrees...")
    et = ExtraTreesClassifier(n_estimators=300, max_depth=18, min_samples_leaf=20, max_features="sqrt", random_state=RANDOM_STATE, n_jobs=4)
    et.fit(Z_tr_u, y_train)
    val_df["ExtraTrees"] = et.predict_proba(Z_va_u)[:, 1]
    test_df["ExtraTrees"] = et.predict_proba(Z_te_u)[:, 1]

    print("[4/6] XGBoost...")
    tr_n, va_n = prepare_native_cats(X_train, X_val, cat_cols, for_catboost=False)
    _, te_n = prepare_native_cats(X_train, X_test, cat_cols, for_catboost=False)
    xgb_m = XGBClassifier(
        n_estimators=500, learning_rate=0.03, max_depth=5, subsample=0.80, colsample_bytree=0.70,
        min_child_weight=8, reg_alpha=1.0, reg_lambda=3.0, enable_categorical=True, max_cat_to_onehot=4,
        tree_method="hist", eval_metric="logloss", random_state=RANDOM_STATE, verbosity=0, n_jobs=4
    )
    xgb_m.fit(tr_n, y_train)
    val_df["XGBoost"] = xgb_m.predict_proba(va_n)[:, 1]
    test_df["XGBoost"] = xgb_m.predict_proba(te_n)[:, 1]

    print("[5/6] CatBoost...")
    tr_cb, va_cb = prepare_native_cats(X_train, X_val, cat_cols, for_catboost=True)
    _, te_cb = prepare_native_cats(X_train, X_test, cat_cols, for_catboost=True)
    cb_m = CatBoostClassifier(
        iterations=700, learning_rate=0.035, depth=6, l2_leaf_reg=5.0,
        cat_features=cat_cols, eval_metric="Logloss", random_seed=RANDOM_STATE, verbose=0, thread_count=4
    )
    cb_m.fit(tr_cb, y_train)
    val_df["CatBoost"] = cb_m.predict_proba(va_cb)[:, 1]
    test_df["CatBoost"] = cb_m.predict_proba(te_cb)[:, 1]

    print("[6/6] LightGBM_Tuned...")
    lgb_m = LGBMClassifier(
        n_estimators=600, learning_rate=0.025, num_leaves=40, max_depth=7, subsample=0.80, subsample_freq=1,
        colsample_bytree=0.70, min_child_samples=60, reg_alpha=1.5, reg_lambda=4.0, cat_smooth=20.0, cat_l2=10.0,
        random_state=RANDOM_STATE, verbose=-1, n_jobs=4
    )
    lgb_m.fit(tr_n, y_train)
    val_df["LightGBM_Tuned"] = lgb_m.predict_proba(va_n)[:, 1]
    test_df["LightGBM_Tuned"] = lgb_m.predict_proba(te_n)[:, 1]

    val_df["TriBlend_40_35_25"] = 0.40 * val_df["LightGBM_Tuned"] + 0.35 * val_df["CatBoost"] + 0.25 * val_df["XGBoost"]
    test_df["TriBlend_40_35_25"] = 0.40 * test_df["LightGBM_Tuned"] + 0.35 * test_df["CatBoost"] + 0.25 * test_df["XGBoost"]

    joblib.dump({"cat_cols": cat_cols, "clf": lgb_m, "kind": "native_lgb"}, ART_DIR / "champion_lgbm.joblib")
    joblib.dump({"num_cols": num_cols, "cat_cols": cat_cols}, ART_DIR / "feature_metadata.joblib")

    no_cliff_cols = [c for c in tr_n.columns if c not in ["months_cliff_11_12", "months_pre_cliff_9_10", "eqp_x_cliff_window"]]
    lgb_nc = LGBMClassifier(
        n_estimators=600, learning_rate=0.025, num_leaves=40, max_depth=7, subsample=0.80, subsample_freq=1,
        colsample_bytree=0.70, min_child_samples=60, reg_alpha=1.5, reg_lambda=4.0, cat_smooth=20.0, cat_l2=10.0,
        random_state=RANDOM_STATE, verbose=-1, n_jobs=4
    )
    lgb_nc.fit(tr_n[no_cliff_cols], y_train)
    pv_nc = lgb_nc.predict_proba(va_n[no_cliff_cols])[:, 1]
    print(f"[Sanity Check] Without cliff flags (147 feats): Val AUC = {roc_auc_score(y_val, pv_nc):.5f} vs With = {roc_auc_score(y_val, val_df['LightGBM_Tuned']):.5f}")
    abl_df = pd.read_csv(ART_DIR / "ablation_results.csv")
    if "Engineered_NoCliffFlags" not in abl_df["Feature_Set"].values:
        abl_df = pd.concat([abl_df, pd.DataFrame([{
            "Feature_Set": "Engineered_NoCliffFlags",
            "Num_Features": len(no_cliff_cols),
            "Val_ROC_AUC": round(float(roc_auc_score(y_val, pv_nc)), 5),
            "Val_PR_AUC": round(float(average_precision_score(y_val, pv_nc)), 5),
            "Val_Brier": round(float(brier_score_loss(y_val, pv_nc)), 5),
        }])], ignore_index=True)
        abl_df.to_csv(ART_DIR / "ablation_results.csv", index=False)

    pv_lgb = val_df["LightGBM_Tuned"].values
    pt_lgb = test_df["LightGBM_Tuned"].values
    logits_v = np.log(np.clip(pv_lgb, 1e-6, 1 - 1e-6) / (1 - np.clip(pv_lgb, 1e-6, 1 - 1e-6))).reshape(-1, 1)
    logits_t = np.log(np.clip(pt_lgb, 1e-6, 1 - 1e-6) / (1 - np.clip(pt_lgb, 1e-6, 1 - 1e-6))).reshape(-1, 1)
    platt = LogisticRegression(C=1e6, solver="lbfgs").fit(logits_v, y_val.values)
    p_val_platt = platt.predict_proba(logits_v)[:, 1]
    p_test_platt = platt.predict_proba(logits_t)[:, 1]
    iso = IsotonicRegression(out_of_bounds="clip").fit(pv_lgb, y_val.values)
    p_val_iso = iso.predict(pv_lgb)
    p_test_iso = iso.predict(pt_lgb)

    val_df["LightGBM_Platt"] = p_val_platt
    test_df["LightGBM_Platt"] = p_test_platt
    val_df["LightGBM_Isotonic"] = p_val_iso
    test_df["LightGBM_Isotonic"] = p_test_iso
    val_df.to_csv(ART_DIR / "val_predictions.csv", index=False)
    test_df.to_csv(ART_DIR / "test_predictions.csv", index=False)

    cal_rows = []
    for label, pv, pt in [("Uncalibrated", pv_lgb, pt_lgb), ("Platt_Sigmoid", p_val_platt, p_test_platt), ("Isotonic", p_val_iso, p_test_iso)]:
        mv = eval_binary_metrics(y_val, pv, 0.50)
        mt = eval_binary_metrics(y_test, pt, 0.50)
        cal_rows.append({
            "Method": label,
            "Val_Brier": round(mv["brier"], 5), "Val_LogLoss": round(mv["log_loss"], 5), "Val_ECE": round(mv["ece_10"], 5),
            "Test_ROC_AUC": round(mt["roc_auc"], 5), "Test_Brier": round(mt["brier"], 5),
            "Test_LogLoss": round(mt["log_loss"], 5), "Test_ECE": round(mt["ece_10"], 5),
        })
    cal_df = pd.DataFrame(cal_rows)
    cal_df.to_csv(ART_DIR / "calibration_metrics.csv", index=False)
    print("\n=== CALIBRATION (FITTED ON VAL 10k, EVALUATED ON TEST 20k) ===")
    print(cal_df.to_string(index=False))

    thresholds = np.linspace(0.10, 0.90, 81)
    ltv_margin, save_rate, cost = 450.0, 0.20, 50.0
    profits_val = []
    for thr in thresholds:
        sel = pv_lgb >= thr
        profits_val.append({
            "threshold": thr,
            "exp_profit": (sel * (pv_lgb * save_rate * ltv_margin - cost)).sum(),
            "obs_val_profit": (sel * (y_val.values * save_rate * ltv_margin - cost)).sum(),
        })
    prof_df = pd.DataFrame(profits_val)
    opt_thr = float(prof_df.loc[prof_df["exp_profit"].idxmax(), "threshold"])
    youden_fpr, youden_tpr, youden_t = roc_curve(y_val, pv_lgb)
    youden_thr = float(youden_t[np.argmax(youden_tpr - youden_fpr)])

    all_eval_models = ["TriBlend_40_35_25", "LightGBM_Tuned", "XGBoost", "CatBoost", "RandomForest", "ExtraTrees", "LogisticRegression_OHE"]
    final_rows = []
    for mname in all_eval_models:
        mv = eval_binary_metrics(y_val, val_df[mname].values, 0.50)
        mt = eval_binary_metrics(y_test, test_df[mname].values, 0.50)
        final_rows.append({
            "Model": mname,
            "Val_ROC_AUC": round(mv["roc_auc"], 5), "Val_PR_AUC": round(mv["pr_auc"], 5), "Val_Brier": round(mv["brier"], 5),
            "Test_ROC_AUC": round(mt["roc_auc"], 5), "Test_PR_AUC": round(mt["pr_auc"], 5),
            "Test_Brier": round(mt["brier"], 5), "Test_LogLoss": round(mt["log_loss"], 5),
            "Test_ECE10": round(mt["ece_10"], 5), "Test_BalAcc": round(mt["balanced_accuracy"], 5),
            "Test_Precision": round(mt["precision"], 5), "Test_Recall": round(mt["recall"], 5), "Test_F1": round(mt["f1"], 5),
            "TN": mt["tn"], "FP": mt["fp"], "FN": mt["fn"], "TP": mt["tp"],
        })
    final_df = pd.DataFrame(final_rows).sort_values("Test_ROC_AUC", ascending=False).reset_index(drop=True)
    final_df.to_csv(ART_DIR / "final_metrics.csv", index=False)
    print("\n=== FINAL METRICS ON FROZEN TEST SET (n=20,000, SINGLE PASS) ===")
    print(final_df[["Model", "Val_ROC_AUC", "Test_ROC_AUC", "Test_PR_AUC", "Test_Brier", "Test_ECE10", "Test_BalAcc", "Test_F1"]].to_string(index=False))

    delong_comparisons = {
        "TriBlend_vs_LightGBM_Test": delong_paired_test(y_test, test_df["TriBlend_40_35_25"], test_df["LightGBM_Tuned"]),
        "LightGBM_vs_CatBoost_Test": delong_paired_test(y_test, test_df["LightGBM_Tuned"], test_df["CatBoost"]),
        "LightGBM_vs_XGBoost_Test": delong_paired_test(y_test, test_df["LightGBM_Tuned"], test_df["XGBoost"]),
        "LightGBM_vs_RF_Test": delong_paired_test(y_test, test_df["LightGBM_Tuned"], test_df["RandomForest"]),
        "LightGBM_vs_LogRegOHE_Test": delong_paired_test(y_test, test_df["LightGBM_Tuned"], test_df["LogisticRegression_OHE"]),
    }
    print("\n=== REPRODUCIBLE PAIRED DELONG TESTS (SERIALIZED test_predictions.csv) ===")
    for k, v in delong_comparisons.items():
        print(f"  {k}: diff={v['diff']:+.5f}, 95%CI=[{v['ci95_low']:+.5f}, {v['ci95_high']:+.5f}], z={v['z']:+.3f}, p={v['p_value']:.4g}")

    cv_df = pd.read_csv(ART_DIR / "cv_results.csv")
    fig, ax = plt.subplots(figsize=(9.5, 5.2))
    cplot = cv_df.iloc[::-1]
    y_pos = np.arange(len(cplot))
    ax.barh(y_pos, cplot["Mean_ROC_AUC"], xerr=cplot["SD_ROC_AUC"],
            color=["#0F766E" if "Blend" in m else "#1E40AF" if "LightGBM" in m else "#64748B" for m in cplot["Model"]], capsize=3, alpha=0.9)
    for i, (_, r) in enumerate(cplot.iterrows()):
        ax.text(r["Mean_ROC_AUC"] + r["SD_ROC_AUC"] + 0.001, i, f"{r['Mean_ROC_AUC']:.4f} +/- {r['SD_ROC_AUC']:.4f}", va="center", fontsize=8.5, fontweight="bold")
    ax.set_yticks(y_pos); ax.set_yticklabels(cplot["Model"])
    ax.set_xlim(0.64, 0.728)
    ax.set_xlabel("5-Fold Stratified CV ROC-AUC (Mean +/- SD; descriptive per Bengio & Grandvalet, 2004)")
    ax.set_title("Model Benchmark: 5-Fold CV ROC-AUC on Training Split (n = 70,000)\nAll Enhanced GBDTs Exceed Original Project Benchmarks (OHE LR +0.027 vs LabelEnc LR)")
    plt.savefig(FIG_DIR / "ml_01_cv_comparison.png"); plt.close()

    fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.2))
    palette = {
        "TriBlend_40_35_25": "#0F766E", "LightGBM_Tuned": "#DC2626", "CatBoost": "#2563EB",
        "XGBoost": "#D97706", "RandomForest": "#7C3AED", "ExtraTrees": "#9333EA", "LogisticRegression_OHE": "#475569",
    }
    for mname in all_eval_models:
        pt = test_df[mname].values
        fpr, tpr, _ = roc_curve(y_test, pt)
        prec, rec, _ = precision_recall_curve(y_test, pt)
        ls = "--" if mname == "TriBlend_40_35_25" else "-"
        axes[0].plot(fpr, tpr, color=palette[mname], linestyle=ls, linewidth=1.6, label=f"{mname} ({roc_auc_score(y_test, pt):.4f})")
        axes[1].plot(rec, prec, color=palette[mname], linestyle=ls, linewidth=1.6, label=f"{mname} ({average_precision_score(y_test, pt):.4f})")
    axes[0].plot([0, 1], [0, 1], "k:", linewidth=1)
    axes[0].set_xlabel("False Positive Rate"); axes[0].set_ylabel("True Positive Rate")
    axes[0].set_title("ROC Curves — Frozen Test Set (n = 20,000)")
    axes[0].legend(fontsize=7.5, loc="lower right")
    axes[1].axhline(y_test.mean(), color="k", linestyle=":", linewidth=1, label=f"No-skill ({y_test.mean():.3f})")
    axes[1].set_xlabel("Recall"); axes[1].set_ylabel("Precision")
    axes[1].set_title("Precision-Recall Curves — Frozen Test Set (n = 20,000)")
    axes[1].legend(fontsize=7.5, loc="lower left")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "ml_02_roc_pr_curves.png"); plt.close()

    fig, ax = plt.subplots(figsize=(6.8, 5.4))
    for label, pt, col in [("Uncalibrated", pt_lgb, "#DC2626"), ("Platt Sigmoid", p_test_platt, "#1E40AF"), ("Isotonic", p_test_iso, "#0F766E")]:
        fp_cal, mp_cal = calibration_curve(y_test, pt, n_bins=10, strategy="uniform")
        ax.plot(mp_cal, fp_cal, marker="o", linewidth=1.8, color=col, label=f"{label} (Brier={brier_score_loss(y_test, pt):.4f}, ECE={expected_calibration_error(y_test, pt):.4f})")
    ax.plot([0, 1], [0, 1], "k--", linewidth=1, label="Perfect calibration")
    ax.set_xlabel("Mean Predicted Probability"); ax.set_ylabel("Observed Churn Fraction")
    ax.set_title("Reliability Diagram — LightGBM_Tuned (Test Set n = 20,000)\nCalibration Fitted Strictly on Validation Split (n = 10,000)")
    ax.legend(fontsize=8)
    plt.savefig(FIG_DIR / "ml_03_calibration_reliability.png"); plt.close()

    fig, axes = plt.subplots(1, 2, figsize=(12.8, 4.8))
    axes[0].plot(prof_df["threshold"], prof_df["exp_profit"] / 1000, color="#1E40AF", linewidth=2, label="Expected Val Profit ($k)")
    axes[0].plot(prof_df["threshold"], prof_df["obs_val_profit"] / 1000, color="#DC2626", linewidth=1.6, linestyle="--", label="Observed Val Profit ($k)")
    axes[0].axvline(opt_thr, color="#0F766E", linestyle=":", linewidth=1.5, label=f"Optimal t = {opt_thr:.2f}")
    axes[0].axvline(0.50, color="#64748B", linestyle="--", linewidth=1, label="Default t = 0.50")
    axes[0].set_xlabel("Probability Threshold (t)"); axes[0].set_ylabel("Illustrative Net Profit on Val 10k ($k)")
    axes[0].set_title("Threshold Optimization on Validation Set (Illustrative)\n(r=20%, LTV_margin=$450, C=$50 -> t* = C/(r*LTV_m) = 0.556)")
    axes[0].legend(fontsize=8)

    cm = confusion_matrix(y_test, (pt_lgb >= 0.50).astype(int))
    sns.heatmap(cm, annot=True, fmt=",d", cmap="Blues", xticklabels=["Pred Stay", "Pred Churn"], yticklabels=["Actual Stay", "Actual Churn"], ax=axes[1])
    axes[1].set_title(f"Confusion Matrix — LightGBM_Tuned (Test n = 20,000, t = 0.50)\nAcc={(cm[0,0]+cm[1,1])/len(y_test)*100:.2f}% | BalAcc={balanced_accuracy_score(y_test, pt_lgb>=0.50)*100:.2f}%")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "ml_04_threshold_and_cm.png"); plt.close()

    ml_summary = {
        "random_state": RANDOM_STATE,
        "feature_count": int(X_train.shape[1]),
        "num_features": len(num_cols),
        "cat_features": len(cat_cols),
        "split_sizes": {"train": len(X_train), "val": len(X_val), "test": len(X_test)},
        "cv_top_model": str(cv_df.iloc[0]["Model"]),
        "test_top_model": str(final_df.iloc[0]["Model"]),
        "lgbm_cv_auc": float(cv_df.loc[cv_df["Model"]=="LightGBM_Tuned", "Mean_ROC_AUC"].iloc[0]),
        "lgbm_test_auc": float(final_df.loc[final_df["Model"]=="LightGBM_Tuned", "Test_ROC_AUC"].iloc[0]),
        "triblend_cv_auc": float(cv_df.loc[cv_df["Model"]=="TriBlend_40_35_25", "Mean_ROC_AUC"].iloc[0]),
        "triblend_test_auc": float(final_df.loc[final_df["Model"]=="TriBlend_40_35_25", "Test_ROC_AUC"].iloc[0]),
        "no_cliff_val_auc": round(float(roc_auc_score(y_val, pv_nc)), 5),
        "val_profit_opt_threshold": opt_thr,
        "val_youden_threshold": youden_thr,
        "delong_test_serialized": delong_comparisons,
        "final_fit_runtime_s": round(time.perf_counter() - t0, 1),
        "historical_test_set_disclosure": "Test set (n=20,000) underwent historical exploratory inspection in the original repository; kept strictly frozen during all new modeling, tuning, calibration, and threshold decisions.",
    }
    with open(ART_DIR / "ml_summary.json", "w") as f:
        json.dump(ml_summary, f, indent=2)
    print(f"\nCompleted final fit + calibration + DeLong + plots in {ml_summary['final_fit_runtime_s']}s!")


if __name__ == "__main__":
    main()
