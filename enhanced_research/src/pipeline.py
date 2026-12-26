from __future__ import annotations

from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

RANDOM_STATE = 42
HIGH_MISSING_COLS = ["numbcars", "dwllsize", "HHstatin"]
LEAKAGE_ADJ_COLS = ["adjrev", "adjmou", "adjqty"]
TEMPORAL_CAUTION_COLS = ["change_mou", "change_rev"]
INFORMATIVE_MISS_COLS = [
    "numbcars", "dwllsize", "HHstatin", "ownrent", "dwlltype",
    "lor", "income", "adults", "infobase", "hnd_webcap",
    "prizm_social_one", "avg6mou", "eqpdays",
]


def load_merged_raw(data_dir: str | Path) -> pd.DataFrame:
    data_dir = Path(data_dir)
    client = pd.read_csv(data_dir / "Client.csv")
    record = pd.read_csv(data_dir / "Record.csv")
    df = record.merge(client, on="Customer_ID", how="inner")
    if df.shape != (100_000, 100):
        raise ValueError(f"Unexpected merged shape: {df.shape}")
    return df


def _safe_div(num: pd.Series, den: pd.Series, min_den: float = 0.0) -> pd.Series:
    valid = (den > min_den) & den.notna() & num.notna()
    out = pd.Series(np.nan, index=num.index, dtype=float)
    out.loc[valid] = num.loc[valid] / den.loc[valid]
    return out


def build_base_frame(df_raw: pd.DataFrame, use_engineered: bool = True, drop_temporal_caution: bool = False) -> pd.DataFrame:
    df = df_raw.copy()

    for col in INFORMATIVE_MISS_COLS:
        if col in df.columns:
            df[f"{col}_is_missing"] = df[col].isna().astype(np.int8)

    if "eqpdays" in df.columns:
        df["eqpdays_neg_flag"] = (df["eqpdays"] < 0).astype(np.int8)
        df["eqpdays"] = df["eqpdays"].clip(lower=0)

    for col in ["rev_Mean", "totmrc_Mean", "avg6rev"]:
        if col in df.columns:
            df[f"{col}_neg_flag"] = (df[col] < 0).astype(np.int8)

    drop_cols = ["Customer_ID"] + HIGH_MISSING_COLS + LEAKAGE_ADJ_COLS
    if drop_temporal_caution:
        drop_cols += TEMPORAL_CAUTION_COLS
    df = df.drop(columns=[c for c in drop_cols if c in df.columns])

    if use_engineered:
        df["eqpdays_per_month"] = _safe_div(df["eqpdays"], df["months"])
        df["eqp_tenure_ratio"] = _safe_div(df["eqpdays"], df["months"] * 30.4375)
        df["rev_per_mou"] = _safe_div(df["rev_Mean"], df["mou_Mean"])
        df["overage_mou_ratio"] = _safe_div(df["ovrmou_Mean"], df["mou_Mean"])
        df["overage_rev_ratio"] = _safe_div(df["ovrrev_Mean"], df["rev_Mean"])
        df["ovr_pct_of_mrc_plus_ovr"] = _safe_div(df["ovrrev_Mean"], df["totmrc_Mean"] + df["ovrrev_Mean"])
        df["vce_overage_share"] = _safe_div(df["vceovr_Mean"], df["ovrrev_Mean"])
        df["call_completion_rate"] = _safe_div(df["complete_Mean"], df["attempt_Mean"])
        df["drop_blk_rate"] = _safe_div(df["drop_blk_Mean"], df["attempt_Mean"])
        df["unanswered_rate"] = _safe_div(df["unan_vce_Mean"], df["plcd_vce_Mean"])
        df["custcare_rate"] = _safe_div(df["custcare_Mean"], df["plcd_vce_Mean"])
        df["custcare_flag"] = (df["custcare_Mean"] > 0).astype(np.int8)
        df["peak_vce_ratio"] = _safe_div(df["peak_vce_Mean"], df["plcd_vce_Mean"])
        df["mou_trend_3_vs_6"] = _safe_div(df["avg3mou"], df["avg6mou"])
        df["rev_trend_3_vs_6"] = _safe_div(df["avg3rev"], df["avg6rev"])
        df["mou_vs_life_avg"] = _safe_div(df["mou_Mean"], df["avgmou"])
        df["rev_vs_life_avg"] = _safe_div(df["rev_Mean"], df["avgrev"])
        df["mou_trend_3_vs_life"] = _safe_div(df["avg3mou"], df["avgmou"])
        df["rev_trend_3_vs_life"] = _safe_div(df["avg3rev"], df["avgrev"])
        df["mou_diff_cur_vs_3m"] = df["mou_Mean"] - df["avg3mou"]
        df["rev_diff_cur_vs_3m"] = df["rev_Mean"] - df["avg3rev"]
        df["totrev_per_month"] = _safe_div(df["totrev"], df["months"])
        df["totmou_per_call"] = _safe_div(df["totmou"], df["totcalls"])
        df["totcalls_per_month"] = _safe_div(df["totcalls"], df["months"])
        df["hist_rate_per_min"] = _safe_div(df["totrev"], df["totmou"])
        df["models_per_phone"] = _safe_div(df["models"], df["phones"])
        df["lines_inactive"] = (df["uniqsubs"] - df["actvsubs"]).clip(lower=0)
        df["active_sub_ratio"] = _safe_div(df["actvsubs"], df["uniqsubs"])
        df["discretionary_spend"] = df["rev_Mean"] - df["totmrc_Mean"]
        df["roam_rev_ratio"] = _safe_div(df["roam_Mean"], df["rev_Mean"])
        df["failed_call_count"] = (df["attempt_Mean"] - df["complete_Mean"]).clip(lower=0)
        df["months_cliff_11_12"] = df["months"].isin([11, 12]).astype(np.int8)
        df["months_pre_cliff_9_10"] = df["months"].isin([9, 10]).astype(np.int8)
        df["eqp_gt_365"] = (df["eqpdays"] > 365).astype(np.int8)
        df["eqp_gt_730"] = (df["eqpdays"] > 730).astype(np.int8)
        df["eqp_x_cliff_window"] = (
            (df["eqpdays"] > 365) & (df["months"].between(10, 18))
        ).astype(np.int8)
        df["overage_flag"] = (df["ovrrev_Mean"] > 0).astype(np.int8)
        df["data_user_flag"] = ((df["comp_dat_Mean"] > 0) | (df["plcd_dat_Mean"] > 0)).astype(np.int8)
        df["service_friction_count"] = (
            (df["drop_vce_Mean"] > 3).astype(np.int8)
            + (df["blck_vce_Mean"] > 2).astype(np.int8)
            + (df["custcare_Mean"] > 0).astype(np.int8)
        )
        if not drop_temporal_caution:
            df["change_mou_rel_approx"] = _safe_div(df["change_mou"], df["avg3mou"])
            df["change_rev_rel_approx"] = _safe_div(df["change_rev"], df["avg3rev"])

    return df


def split_columns(X: pd.DataFrame) -> tuple[list[str], list[str]]:
    cat_cols = X.select_dtypes(include=["object", "string"]).columns.tolist()
    num_cols = [c for c in X.columns if c not in cat_cols]
    return num_cols, cat_cols


def make_ohe_preprocessor(num_cols: Iterable[str], cat_cols: Iterable[str], scale: bool = False) -> ColumnTransformer:
    num_steps = [("imputer", SimpleImputer(strategy="median"))]
    if scale:
        num_steps.append(("scaler", StandardScaler()))
    cat_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="constant", fill_value="__MISSING__")),
        ("ohe", OneHotEncoder(handle_unknown="ignore", min_frequency=25, sparse_output=False)),
    ])
    return ColumnTransformer([
        ("num", Pipeline(num_steps), list(num_cols)),
        ("cat", cat_pipe, list(cat_cols)),
    ], remainder="drop")


def prepare_native_cats(
    X_tr: pd.DataFrame,
    X_va: pd.DataFrame,
    cat_cols: list[str],
    fill_str: str = "__MISSING__",
    for_catboost: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    tr = X_tr.copy()
    va = X_va.copy()
    for col in cat_cols:
        s_tr = tr[col].fillna(fill_str).astype(str)
        s_va = va[col].fillna(fill_str).astype(str)
        if for_catboost:
            tr[col] = s_tr
            va[col] = s_va
        else:
            cats = pd.CategoricalDtype(categories=sorted(s_tr.unique()))
            tr[col] = s_tr.astype(cats)
            va[col] = s_va.where(s_va.isin(cats.categories), np.nan).astype(cats)
    return tr, va


def expected_calibration_error(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    y_true = np.asarray(y_true)
    y_prob = np.asarray(y_prob)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    idx = np.clip(np.digitize(y_prob, bins[1:-1]), 0, n_bins - 1)
    ece = 0.0
    n = len(y_true)
    for b in range(n_bins):
        m = idx == b
        if m.any():
            ece += (m.sum() / n) * abs(y_true[m].mean() - y_prob[m].mean())
    return float(ece)


def delong_paired_test(y_true: np.ndarray, p1: np.ndarray, p2: np.ndarray) -> dict:
    from scipy import stats

    y = np.asarray(y_true, dtype=int)
    p1 = np.asarray(p1, dtype=float)
    p2 = np.asarray(p2, dtype=float)
    pos = y == 1
    neg = y == 0
    m = int(pos.sum())
    n = int(neg.sum())

    def structural_components(p):
        p_pos = p[pos]
        p_neg = p[neg]
        s_neg = np.sort(p_neg)
        s_pos = np.sort(p_pos)
        lt_neg = np.searchsorted(s_neg, p_pos, side="left")
        le_neg = np.searchsorted(s_neg, p_pos, side="right")
        v10 = (lt_neg + 0.5 * (le_neg - lt_neg)) / n
        lt_pos = np.searchsorted(s_pos, p_neg, side="left")
        le_pos = np.searchsorted(s_pos, p_neg, side="right")
        v01 = 1.0 - (lt_pos + 0.5 * (le_pos - lt_pos)) / m
        return v10, v01

    v10_1, v01_1 = structural_components(p1)
    v10_2, v01_2 = structural_components(p2)
    auc1 = float(np.mean(v10_1))
    auc2 = float(np.mean(v10_2))
    var1 = np.var(v10_1, ddof=1) / m + np.var(v01_1, ddof=1) / n
    var2 = np.var(v10_2, ddof=1) / m + np.var(v01_2, ddof=1) / n
    cov = np.cov(v10_1, v10_2, ddof=1)[0, 1] / m + np.cov(v01_1, v01_2, ddof=1)[0, 1] / n
    var_diff = max(float(var1 + var2 - 2.0 * cov), 1e-18)
    se = float(np.sqrt(var_diff))
    diff = auc1 - auc2
    z = diff / se
    p_val = float(2.0 * (1.0 - stats.norm.cdf(abs(z))))
    return {
        "auc_1": auc1,
        "auc_2": auc2,
        "diff": float(diff),
        "se": se,
        "z": float(z),
        "p_value": p_val,
        "ci95_low": float(diff - 1.959963984540054 * se),
        "ci95_high": float(diff + 1.959963984540054 * se),
    }


def prior_shift_adjust(p_train: np.ndarray, pi_train: float, pi_target: float) -> np.ndarray:
    p = np.clip(np.asarray(p_train, dtype=float), 1e-7, 1.0 - 1e-7)
    odds = p / (1.0 - p)
    ratio = (pi_target / (1.0 - pi_target)) / (pi_train / (1.0 - pi_train))
    adj_odds = odds * ratio
    return adj_odds / (1.0 + adj_odds)
