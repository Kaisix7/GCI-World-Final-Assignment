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
from scipy import stats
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
from sklearn.model_selection import StratifiedKFold, train_test_split
from xgboost import XGBClassifier

warnings.filterwarnings("ignore")

SCRIPT_DIR = Path(__file__).resolve().parent
ENH_DIR = SCRIPT_DIR.parent
ROOT_DIR = ENH_DIR.parent
RAW_DIR = ROOT_DIR / "data" / "raw"
ART_DIR = ENH_DIR / "artifacts"
FIG_DIR = ENH_DIR / "figures"
ART_DIR.mkdir(parents=True, exist_ok=True)
FIG_DIR.mkdir(parents=True, exist_ok=True)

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
        "threshold": float(threshold),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
    }


def fit_predict_model(model_name, X_tr, y_tr, X_ev, num_cols, cat_cols, params=None):
    params = params or {}
    t0 = time.perf_counter()
    if model_name == "LogisticRegression_OHE":
        pre = make_ohe_preprocessor(num_cols, cat_cols, scale=True)
        Z_tr = pre.fit_transform(X_tr)
        Z_ev = pre.transform(X_ev)
        clf = LogisticRegression(
            C=params.get("C", 0.2),
            max_iter=1000,
            solver="lbfgs",
            class_weight=params.get("class_weight", None),
            random_state=RANDOM_STATE,
        )
        clf.fit(Z_tr, y_tr)
        p_ev = clf.predict_proba(Z_ev)[:, 1]
        bundle = {"pre": pre, "clf": clf, "kind": "ohe"}
    elif model_name in ("RandomForest", "ExtraTrees"):
        pre = make_ohe_preprocessor(num_cols, cat_cols, scale=False)
        Z_tr = pre.fit_transform(X_tr)
        Z_ev = pre.transform(X_ev)
        cls = RandomForestClassifier if model_name == "RandomForest" else ExtraTreesClassifier
        clf = cls(
            n_estimators=params.get("n_estimators", 300),
            max_depth=params.get("max_depth", 18),
            min_samples_leaf=params.get("min_samples_leaf", 20),
            max_features="sqrt",
            class_weight=params.get("class_weight", None),
            random_state=RANDOM_STATE,
            n_jobs=-1,
        )
        clf.fit(Z_tr, y_tr)
        p_ev = clf.predict_proba(Z_ev)[:, 1]
        bundle = {"pre": pre, "clf": clf, "kind": "ohe"}
    elif model_name == "XGBoost":
        tr_c, ev_c = prepare_native_cats(X_tr, X_ev, cat_cols, for_catboost=False)
        clf = XGBClassifier(
            n_estimators=params.get("n_estimators", 500),
            learning_rate=params.get("learning_rate", 0.03),
            max_depth=params.get("max_depth", 5),
            subsample=params.get("subsample", 0.80),
            colsample_bytree=params.get("colsample_bytree", 0.70),
            min_child_weight=params.get("min_child_weight", 8),
            reg_alpha=params.get("reg_alpha", 1.0),
            reg_lambda=params.get("reg_lambda", 3.0),
            enable_categorical=True,
            max_cat_to_onehot=4,
            tree_method="hist",
            eval_metric="logloss",
            random_state=RANDOM_STATE,
            verbosity=0,
            n_jobs=-1,
        )
        clf.fit(tr_c, y_tr)
        p_ev = clf.predict_proba(ev_c)[:, 1]
        bundle = {"cat_cols": cat_cols, "clf": clf, "kind": "native_xgb"}
    elif model_name == "CatBoost":
        tr_c, ev_c = prepare_native_cats(X_tr, X_ev, cat_cols, for_catboost=True)
        clf = CatBoostClassifier(
            iterations=params.get("iterations", 700),
            learning_rate=params.get("learning_rate", 0.035),
            depth=params.get("depth", 6),
            l2_leaf_reg=params.get("l2_leaf_reg", 5.0),
            cat_features=cat_cols,
            eval_metric="Logloss",
            random_seed=RANDOM_STATE,
            verbose=0,
            thread_count=-1,
        )
        clf.fit(tr_c, y_tr)
        p_ev = clf.predict_proba(ev_c)[:, 1]
        bundle = {"cat_cols": cat_cols, "clf": clf, "kind": "native_cb"}
    elif model_name.startswith("LightGBM"):
        tr_c, ev_c = prepare_native_cats(X_tr, X_ev, cat_cols, for_catboost=False)
        clf = LGBMClassifier(
            n_estimators=params.get("n_estimators", 550),
            learning_rate=params.get("learning_rate", 0.025),
            num_leaves=params.get("num_leaves", 48),
            max_depth=params.get("max_depth", 7),
            subsample=params.get("subsample", 0.80),
            subsample_freq=1,
            colsample_bytree=params.get("colsample_bytree", 0.70),
            min_child_samples=params.get("min_child_samples", 50),
            reg_alpha=params.get("reg_alpha", 1.0),
            reg_lambda=params.get("reg_lambda", 3.0),
            cat_smooth=params.get("cat_smooth", 20.0),
            cat_l2=params.get("cat_l2", 10.0),
            class_weight=params.get("class_weight", None),
            random_state=RANDOM_STATE,
            verbose=-1,
            n_jobs=-1,
        )
        clf.fit(tr_c, y_tr)
        p_ev = clf.predict_proba(ev_c)[:, 1]
        bundle = {"cat_cols": cat_cols, "clf": clf, "kind": "native_lgb"}
    else:
        raise ValueError(f"Unknown model: {model_name}")
    elapsed = time.perf_counter() - t0
    return p_ev, bundle, elapsed


def main():
    t_start = time.perf_counter()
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
    print(f"Split: Train={len(X_train):,}, Val={len(X_val):,}, Test={len(X_test):,} | Features={X_train.shape[1]} ({len(num_cols)} num, {len(cat_cols)} cat)")

    models_spec = [
        ("LogisticRegression_OHE", {"C": 0.1}),
        ("RandomForest", {"n_estimators": 300, "max_depth": 18, "min_samples_leaf": 20}),
        ("ExtraTrees", {"n_estimators": 300, "max_depth": 18, "min_samples_leaf": 20}),
        ("XGBoost", {"n_estimators": 500, "learning_rate": 0.03, "max_depth": 5, "min_child_weight": 8}),
        ("CatBoost", {"iterations": 700, "learning_rate": 0.035, "depth": 6, "l2_leaf_reg": 5.0}),
        ("LightGBM_Tuned", {"n_estimators": 600, "learning_rate": 0.025, "num_leaves": 40, "max_depth": 7, "min_child_samples": 60, "reg_alpha": 1.5, "reg_lambda": 4.0}),
    ]

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    oof_preds = pd.DataFrame({"train_idx": X_train.index, "fold": 0, "actual_churn": y_train.values})
    cv_rows = []
    fold_times = {}

    for mname, mparams in models_spec:
        print(f"\n[CV] Running 5-fold Stratified CV: {mname}")
        oof_p = np.zeros(len(X_train), dtype=float)
        f_aucs, f_prs, f_briers, f_lls = [], [], [], []
        tot_t = 0.0
        for fold, (tr_i, va_i) in enumerate(skf.split(X_train, y_train), 1):
            p_va, _, dt = fit_predict_model(
                mname, X_train.iloc[tr_i], y_train.iloc[tr_i],
                X_train.iloc[va_i], num_cols, cat_cols, mparams
            )
            oof_p[va_i] = p_va
            if mname == "LightGBM_Tuned":
                oof_preds.iloc[va_i, oof_preds.columns.get_loc("fold")] = fold
            yv = y_train.iloc[va_i].values
            f_aucs.append(roc_auc_score(yv, p_va))
            f_prs.append(average_precision_score(yv, p_va))
            f_briers.append(brier_score_loss(yv, p_va))
            f_lls.append(log_loss(yv, np.clip(p_va, 1e-7, 1 - 1e-7)))
            tot_t += dt
            print(f"  Fold {fold}: AUC={f_aucs[-1]:.5f} PR-AUC={f_prs[-1]:.5f} Brier={f_briers[-1]:.5f} ({dt:.1f}s)")
        oof_preds[mname] = oof_p
        fold_times[mname] = round(tot_t, 2)
        t_crit = stats.t.ppf(0.975, df=4)
        se_auc = float(np.std(f_aucs, ddof=1) / np.sqrt(5))
        cv_rows.append({
            "Model": mname,
            "Fold_1": round(f_aucs[0], 5), "Fold_2": round(f_aucs[1], 5),
            "Fold_3": round(f_aucs[2], 5), "Fold_4": round(f_aucs[3], 5),
            "Fold_5": round(f_aucs[4], 5),
            "Mean_ROC_AUC": round(float(np.mean(f_aucs)), 5),
            "SD_ROC_AUC": round(float(np.std(f_aucs, ddof=1)), 5),
            "t95_CI_Low": round(float(np.mean(f_aucs) - t_crit * se_auc), 5),
            "t95_CI_High": round(float(np.mean(f_aucs) + t_crit * se_auc), 5),
            "Pooled_OOF_AUC": round(float(roc_auc_score(y_train, oof_p)), 5),
            "Mean_PR_AUC": round(float(np.mean(f_prs)), 5),
            "Mean_Brier": round(float(np.mean(f_briers)), 5),
            "Mean_LogLoss": round(float(np.mean(f_lls)), 5),
            "CV_Time_s": round(tot_t, 1),
        })

    oof_blend = 0.40 * oof_preds["LightGBM_Tuned"] + 0.35 * oof_preds["CatBoost"] + 0.25 * oof_preds["XGBoost"]
    oof_preds["TriBlend_40_35_25"] = oof_blend
    b_aucs, b_prs, b_briers, b_lls = [], [], [], []
    for f in range(1, 6):
        m = oof_preds["fold"] == f
        b_aucs.append(roc_auc_score(oof_preds.loc[m, "actual_churn"], oof_blend[m]))
        b_prs.append(average_precision_score(oof_preds.loc[m, "actual_churn"], oof_blend[m]))
        b_briers.append(brier_score_loss(oof_preds.loc[m, "actual_churn"], oof_blend[m]))
        b_lls.append(log_loss(oof_preds.loc[m, "actual_churn"], np.clip(oof_blend[m], 1e-7, 1 - 1e-7)))
    t_crit = stats.t.ppf(0.975, df=4)
    se_b = float(np.std(b_aucs, ddof=1) / np.sqrt(5))
    cv_rows.append({
        "Model": "TriBlend_40_35_25",
        "Fold_1": round(b_aucs[0], 5), "Fold_2": round(b_aucs[1], 5),
        "Fold_3": round(b_aucs[2], 5), "Fold_4": round(b_aucs[3], 5),
        "Fold_5": round(b_aucs[4], 5),
        "Mean_ROC_AUC": round(float(np.mean(b_aucs)), 5),
        "SD_ROC_AUC": round(float(np.std(b_aucs, ddof=1)), 5),
        "t95_CI_Low": round(float(np.mean(b_aucs) - t_crit * se_b), 5),
        "t95_CI_High": round(float(np.mean(b_aucs) + t_crit * se_b), 5),
        "Pooled_OOF_AUC": round(float(roc_auc_score(y_train, oof_blend)), 5),
        "Mean_PR_AUC": round(float(np.mean(b_prs)), 5),
        "Mean_Brier": round(float(np.mean(b_briers)), 5),
        "Mean_LogLoss": round(float(np.mean(b_lls)), 5),
        "CV_Time_s": 0.0,
    })

    cv_df = pd.DataFrame(cv_rows).sort_values("Mean_ROC_AUC", ascending=False).reset_index(drop=True)
    cv_df.to_csv(ART_DIR / "cv_results.csv", index=False)
    oof_preds.to_csv(ART_DIR / "oof_predictions.csv", index=False)
    print("\n=== 5-FOLD CV SUMMARY (TRAIN n=70,000) ===")
    print(cv_df[["Model", "Mean_ROC_AUC", "SD_ROC_AUC", "Mean_PR_AUC", "Mean_Brier", "Mean_LogLoss", "CV_Time_s"]].to_string(index=False))

    print("\n[Tuning] Controlled LightGBM hyperparameter sweep on X_val (n=10,000) — Test FROZEN")
    lgb_grid = [
        ("LGB_shallow_reg", {"n_estimators": 800, "learning_rate": 0.02, "num_leaves": 24, "max_depth": 5, "min_child_samples": 100, "reg_alpha": 2.0, "reg_lambda": 5.0}),
        ("LGB_medium_reg", {"n_estimators": 600, "learning_rate": 0.025, "num_leaves": 40, "max_depth": 7, "min_child_samples": 60, "reg_alpha": 1.5, "reg_lambda": 4.0}),
        ("LGB_deeper_reg", {"n_estimators": 700, "learning_rate": 0.02, "num_leaves": 63, "max_depth": 8, "min_child_samples": 80, "reg_alpha": 3.0, "reg_lambda": 6.0}),
        ("LGB_balanced_wt", {"n_estimators": 600, "learning_rate": 0.025, "num_leaves": 40, "max_depth": 7, "min_child_samples": 60, "reg_alpha": 1.5, "reg_lambda": 4.0, "class_weight": "balanced"}),
    ]
    tuning_rows = []
    for tag, cfg in lgb_grid:
        pv, _, dt = fit_predict_model("LightGBM_Tuned", X_train, y_train, X_val, num_cols, cat_cols, cfg)
        tuning_rows.append({
            "Config": tag,
            "Val_ROC_AUC": round(float(roc_auc_score(y_val, pv)), 5),
            "Val_PR_AUC": round(float(average_precision_score(y_val, pv)), 5),
            "Val_Brier": round(float(brier_score_loss(y_val, pv)), 5),
            "Val_LogLoss": round(float(log_loss(y_val, np.clip(pv, 1e-7, 1 - 1e-7))), 5),
            "Fit_Time_s": round(dt, 1),
        })
        print(f"  {tag}: Val AUC={tuning_rows[-1]['Val_ROC_AUC']:.5f}, Brier={tuning_rows[-1]['Val_Brier']:.5f}")
    pd.DataFrame(tuning_rows).to_csv(ART_DIR / "tuning_lgb_val.csv", index=False)

    print("\n[Ablation] Feature set & temporal-caution ablation on X_val (n=10,000) — Test FROZEN")
    abl_rows = []
    for abl_name, use_eng, drop_tc in [
        ("Raw_NoAdj_Only", False, False),
        ("Engineered_NoAdj", True, False),
        ("Engineered_NoAdj_NoChangeMouRev", True, True),
    ]:
        df_a = build_base_frame(df_raw, use_engineered=use_eng, drop_temporal_caution=drop_tc)
        Xa = df_a.drop(columns=["churn"])
        ya = df_a["churn"].astype(int)
        Xda, _, yda, _ = train_test_split(Xa, ya, test_size=0.20, random_state=RANDOM_STATE, stratify=ya)
        Xta, Xva, yta, yva = train_test_split(Xda, yda, test_size=0.125, random_state=RANDOM_STATE, stratify=yda)
        nc, cc = split_columns(Xta)
        pva, _, _ = fit_predict_model("LightGBM_Tuned", Xta, yta, Xva, nc, cc, models_spec[-1][1])
        abl_rows.append({
            "Feature_Set": abl_name,
            "Num_Features": int(Xta.shape[1]),
            "Val_ROC_AUC": round(float(roc_auc_score(yva, pva)), 5),
            "Val_PR_AUC": round(float(average_precision_score(yva, pva)), 5),
            "Val_Brier": round(float(brier_score_loss(yva, pva)), 5),
        })
        print(f"  {abl_name} ({Xta.shape[1]} feats): Val AUC={abl_rows[-1]['Val_ROC_AUC']:.5f}")
    pd.DataFrame(abl_rows).to_csv(ART_DIR / "ablation_results.csv", index=False)

    print("\n[Fit Full Train 70k] Fitting all 6 models on X_train -> Val & FROZEN Test (SINGLE FINAL SCORE)")
    val_df = pd.DataFrame({"val_idx": X_val.index, "actual_churn": y_val.values})
    test_df = pd.DataFrame({"test_idx": X_test.index, "actual_churn": y_test.values})
    bundles = {}

    for mname, mparams in models_spec:
        p_val, bundle, dt = fit_predict_model(mname, X_train, y_train, X_val, num_cols, cat_cols, mparams)
        if bundle["kind"] == "ohe":
            p_test = bundle["clf"].predict_proba(bundle["pre"].transform(X_test))[:, 1]
        elif bundle["kind"] in ("native_xgb", "native_lgb"):
            _, te_c = prepare_native_cats(X_train, X_test, cat_cols, for_catboost=False)
            p_test = bundle["clf"].predict_proba(te_c)[:, 1]
        else:
            _, te_c = prepare_native_cats(X_train, X_test, cat_cols, for_catboost=True)
            p_test = bundle["clf"].predict_proba(te_c)[:, 1]
        val_df[mname] = p_val
        test_df[mname] = p_test
        bundles[mname] = bundle

    val_df["TriBlend_40_35_25"] = 0.40 * val_df["LightGBM_Tuned"] + 0.35 * val_df["CatBoost"] + 0.25 * val_df["XGBoost"]
    test_df["TriBlend_40_35_25"] = 0.40 * test_df["LightGBM_Tuned"] + 0.35 * test_df["CatBoost"] + 0.25 * test_df["XGBoost"]

    joblib.dump(bundles["LightGBM_Tuned"], ART_DIR / "champion_lgbm.joblib")
    joblib.dump({"num_cols": num_cols, "cat_cols": cat_cols}, ART_DIR / "feature_metadata.joblib")

    print("\n[Calibration] Fitting Platt (Sigmoid) & Isotonic on Val 10k for LightGBM_Tuned (Test untouched!)")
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
    for label, pv, pt in [
        ("Uncalibrated", pv_lgb, pt_lgb),
        ("Platt_Sigmoid", p_val_platt, p_test_platt),
        ("Isotonic", p_val_iso, p_test_iso),
    ]:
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
    print(cal_df.to_string(index=False))

    print("\n[Threshold] Optimizing Expected Profit on Val 10k (Illustrative unit profit: LTV_EBITDA=$450, r=0.20, C=$50)")
    thresholds = np.linspace(0.10, 0.90, 81)
    ltv_margin, save_rate, cost = 450.0, 0.20, 50.0
    profits_val = []
    for thr in thresholds:
        sel = pv_lgb >= thr
        exp_profit = (sel * (pv_lgb * save_rate * ltv_margin - cost)).sum()
        obs_profit = (sel * (y_val.values * save_rate * ltv_margin - cost)).sum()
        profits_val.append({"threshold": thr, "targeted_pct": sel.mean()*100, "exp_profit": exp_profit, "obs_val_profit": obs_profit})
    prof_df = pd.DataFrame(profits_val)
    opt_row = prof_df.loc[prof_df["exp_profit"].idxmax()]
    opt_thr = float(opt_row["threshold"])
    youden_fpr, youden_tpr, youden_t = roc_curve(y_val, pv_lgb)
    youden_thr = float(youden_t[np.argmax(youden_tpr - youden_fpr)])
    print(f"  Val profit-optimal threshold (theoretical C/(r*LTV_m)={cost/(save_rate*ltv_margin):.3f}): {opt_thr:.2f} | Youden threshold: {youden_thr:.3f}")

    final_rows = []
    all_eval_models = [m for m, _ in models_spec] + ["TriBlend_40_35_25"]
    for mname in all_eval_models:
        mv = eval_binary_metrics(y_val, val_df[mname].values, 0.50)
        mt = eval_binary_metrics(y_test, test_df[mname].values, 0.50)
        final_rows.append({
            "Model": mname,
            "Val_ROC_AUC": round(mv["roc_auc"], 5),
            "Val_PR_AUC": round(mv["pr_auc"], 5),
            "Val_Brier": round(mv["brier"], 5),
            "Test_ROC_AUC": round(mt["roc_auc"], 5),
            "Test_PR_AUC": round(mt["pr_auc"], 5),
            "Test_Brier": round(mt["brier"], 5),
            "Test_LogLoss": round(mt["log_loss"], 5),
            "Test_ECE10": round(mt["ece_10"], 5),
            "Test_BalAcc": round(mt["balanced_accuracy"], 5),
            "Test_Precision": round(mt["precision"], 5),
            "Test_Recall": round(mt["recall"], 5),
            "Test_F1": round(mt["f1"], 5),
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
    print("\n=== REPRODUCIBLE PAIRED DELONG TESTS (FROM SERIALIZED test_predictions.csv) ===")
    for k, v in delong_comparisons.items():
        print(f"  {k}: diff={v['diff']:+.5f}, 95%CI=[{v['ci95_low']:+.5f}, {v['ci95_high']:+.5f}], z={v['z']:+.3f}, p={v['p_value']:.4g}")

    fig, ax = plt.subplots(figsize=(9.5, 5.2))
    cplot = cv_df.iloc[::-1]
    y_pos = np.arange(len(cplot))
    ax.barh(y_pos, cplot["Mean_ROC_AUC"], xerr=cplot["SD_ROC_AUC"], color=["#0F766E" if "Blend" in m else "#1E40AF" if "LightGBM" in m else "#64748B" for m in cplot["Model"]], capsize=3, alpha=0.9)
    for i, (_, r) in enumerate(cplot.iterrows()):
        ax.text(r["Mean_ROC_AUC"] + r["SD_ROC_AUC"] + 0.001, i, f"{r['Mean_ROC_AUC']:.4f} ± {r['SD_ROC_AUC']:.4f}", va="center", fontsize=8.5, fontweight="bold")
    ax.set_yticks(y_pos); ax.set_yticklabels(cplot["Model"])
    ax.set_xlim(0.64, 0.725)
    ax.set_xlabel("5-Fold Stratified CV ROC-AUC (Mean ± SD; descriptive per Bengio & Grandvalet, 2004)")
    ax.set_title("Model Benchmark: 5-Fold CV ROC-AUC on Training Split (n = 70,000)\nNote: Proper OHE Logistic Regression Lifts Linear Baseline Substantially Over Label-Encoded LR")
    plt.savefig(FIG_DIR / "ml_01_cv_comparison.png"); plt.close()

    fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.2))
    palette = {
        "TriBlend_40_35_25": "#0F766E",
        "LightGBM_Tuned": "#DC2626",
        "CatBoost": "#2563EB",
        "XGBoost": "#D97706",
        "RandomForest": "#7C3AED",
        "ExtraTrees": "#9333EA",
        "LogisticRegression_OHE": "#475569",
    }
    for mname in all_eval_models:
        pt = test_df[mname].values
        fpr, tpr, _ = roc_curve(y_test, pt)
        prec, rec, _ = precision_recall_curve(y_test, pt)
        auc_v = roc_auc_score(y_test, pt)
        ap_v = average_precision_score(y_test, pt)
        ls = "--" if mname == "TriBlend_40_35_25" else "-"
        axes[0].plot(fpr, tpr, color=palette[mname], linestyle=ls, linewidth=1.6, label=f"{mname} ({auc_v:.4f})")
        axes[1].plot(rec, prec, color=palette[mname], linestyle=ls, linewidth=1.6, label=f"{mname} ({ap_v:.4f})")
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
    ax.set_xlabel("Mean Predicted Probability")
    ax.set_ylabel("Observed Churn Fraction")
    ax.set_title("Reliability Diagram — LightGBM_Tuned (Test Set n = 20,000)\nCalibration Fitted Strictly on Validation Split (n = 10,000)")
    ax.legend(fontsize=8)
    plt.savefig(FIG_DIR / "ml_03_calibration_reliability.png"); plt.close()

    fig, axes = plt.subplots(1, 2, figsize=(12.8, 4.8))
    axes[0].plot(prof_df["threshold"], prof_df["exp_profit"] / 1000, color="#1E40AF", linewidth=2, label="Expected Val Profit (k$)")
    axes[0].plot(prof_df["threshold"], prof_df["obs_val_profit"] / 1000, color="#DC2626", linewidth=1.6, linestyle="--", label="Observed Val Profit (k$)")
    axes[0].axvline(opt_thr, color="#0F766E", linestyle=":", linewidth=1.5, label=f"Optimal t = {opt_thr:.2f}")
    axes[0].axvline(0.50, color="#64748B", linestyle="--", linewidth=1, label="Default t = 0.50")
    axes[0].set_xlabel("Probability Threshold (t)")
    axes[0].set_ylabel("Illustrative Net Profit on Val 10k ($k)")
    axes[0].set_title("Threshold Optimization on Validation Set (Illustrative Unit Params)\n(r = 20%, LTV_margin = $450, C = $50 -> t* = C/(r*LTV_m) = 0.556)")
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
        "val_profit_opt_threshold": opt_thr,
        "val_youden_threshold": youden_thr,
        "delong_test_serialized": delong_comparisons,
        "total_runtime_s": round(time.perf_counter() - t_start, 1),
        "historical_test_set_disclosure": "Test set (n=20,000) underwent historical exploratory inspection in the original repository; kept strictly frozen during all new modeling, tuning, calibration, and threshold decisions.",
    }
    with open(ART_DIR / "ml_summary.json", "w") as f:
        json.dump(ml_summary, f, indent=2)
    print(f"\nCompleted Stage C experiments in {ml_summary['total_runtime_s']}s. Artifacts saved to {ART_DIR}/")


if __name__ == "__main__":
    main()
