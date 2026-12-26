from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import train_test_split

warnings.filterwarnings("ignore")

SCRIPT_DIR = Path(__file__).resolve().parent
ENH_DIR = SCRIPT_DIR.parent
ROOT_DIR = ENH_DIR.parent
RAW_DIR = ROOT_DIR / "data" / "raw"
ART_DIR = ENH_DIR / "artifacts"
FIG_DIR = ENH_DIR / "figures"

sys.path.insert(0, str(SCRIPT_DIR))
from pipeline import RANDOM_STATE, expected_calibration_error, load_merged_raw, prior_shift_adjust

sns.set_theme(style="whitegrid", context="notebook")
plt.rcParams.update({"figure.dpi": 130, "savefig.bbox": "tight"})


def dcf_clv(arpu: float, margin: float, horizon_months: int, annual_discount: float = 0.10) -> float:
    r_m = (1.0 + annual_discount) ** (1.0 / 12.0) - 1.0
    pv = sum((arpu * margin) / ((1.0 + r_m) ** t) for t in range(1, horizon_months + 1))
    return float(pv)


def calc_pilot_power_mde(p0: float, n_treat: int, n_ctrl: int, d_be: float, alpha: float = 0.05, power: float = 0.80) -> dict:
    z_a = stats.norm.ppf(1.0 - alpha / 2.0)
    z_b = stats.norm.ppf(power)
    d = 0.01
    for _ in range(300):
        p1 = max(p0 - d, 1e-6)
        se_u = np.sqrt(p0 * (1 - p0) / n_ctrl + p1 * (1 - p1) / n_treat)
        d = (z_a + z_b) * se_u
    mde_unpooled = float(d)

    d = 0.01
    for _ in range(300):
        p1 = max(p0 - d, 1e-6)
        pb = (n_ctrl * p0 + n_treat * p1) / (n_ctrl + n_treat)
        se_p = np.sqrt(pb * (1 - pb) * (1 / n_ctrl + 1 / n_treat))
        se_u = np.sqrt(p0 * (1 - p0) / n_ctrl + p1 * (1 - p1) / n_treat)
        d = z_a * se_p + z_b * se_u
    mde_pooled_h0 = float(d)

    p1_be = max(p0 - d_be, 1e-6)
    pb_be = (n_ctrl * p0 + n_treat * p1_be) / (n_ctrl + n_treat)
    se_p_be = np.sqrt(pb_be * (1 - pb_be) * (1 / n_ctrl + 1 / n_treat))
    se_u_be = np.sqrt(p0 * (1 - p0) / n_ctrl + p1_be * (1 - p1_be) / n_treat)
    pwr_be = float(stats.norm.cdf((d_be - z_a * se_p_be) / se_u_be))

    ratio = n_treat / n_ctrl
    def req_n_ctrl(delta):
        p1 = max(p0 - delta, 1e-6)
        pb = (p0 + ratio * p1) / (1.0 + ratio)
        num = (z_a * np.sqrt(pb * (1 - pb) * (1 + 1 / ratio)) + z_b * np.sqrt(p0 * (1 - p0) + p1 * (1 - p1) / ratio)) ** 2
        return float(num / (delta ** 2))

    n_c_req = req_n_ctrl(d_be)
    n_tot_req = int(np.ceil(n_c_req * (1.0 + ratio)))
    return {
        "p0": round(p0, 5),
        "n_treat": n_treat,
        "n_ctrl": n_ctrl,
        "break_even_drop_pp": round(d_be * 100, 2),
        "mde_unpooled_pp": round(mde_unpooled * 100, 2),
        "mde_pooled_h0_pp": round(mde_pooled_h0 * 100, 2),
        "power_at_be_pct": round(pwr_be * 100, 2),
        "n_total_req_for_be": n_tot_req,
    }


def main():
    df_raw = load_merged_raw(RAW_DIR)
    test_pred = pd.read_csv(ART_DIR / "test_predictions.csv")
    val_pred = pd.read_csv(ART_DIR / "val_predictions.csv")
    oof_pred = pd.read_csv(ART_DIR / "oof_predictions.csv")

    p_te = test_pred["LightGBM_Tuned"].values
    p_te_platt = test_pred["LightGBM_Platt"].values
    y_te = test_pred["actual_churn"].values
    p_va = val_pred["LightGBM_Tuned"].values
    y_va = val_pred["actual_churn"].values

    X_test_raw = df_raw.loc[test_pred["test_idx"].values].reset_index(drop=True)
    X_train_raw = df_raw.loc[oof_pred["train_idx"].values].reset_index(drop=True)

    pi_sample = float(y_te.mean())
    print(f"Sample churn prevalence (test): {pi_sample:.5f}")

    print("\n[1] Bayes Prior-Shift Financial Scenarios (Saerens et al., 2002) — Fleet N = 100,000")
    arpu_base = 50.0
    margin_base = 0.50
    horizon = 18
    disc_annual = 0.10
    cost_red, cost_amber = 80.0, 15.0

    clv_gross_18 = arpu_base * horizon
    clv_ebitda_18 = clv_gross_18 * margin_base
    clv_dcf_18 = dcf_clv(arpu_base, margin_base, horizon, disc_annual)
    print(f"CLV benchmarks (ARPU=$50, 18m, 50% margin, 10% disc): Gross=${clv_gross_18:.2f}, Undisc Margin=${clv_ebitda_18:.2f}, DCF Margin=${clv_dcf_18:.2f}")

    scenarios = [
        ("Conservative", 0.12, 0.08, 45.0, 0.40),
        ("Base", 0.25, 0.15, 50.0, 0.50),
        ("Optimistic", 0.32, 0.20, 55.0, 0.55),
    ]
    prior_rates = [0.02, 0.05, 0.10, pi_sample]
    fin_rows = []

    for pi_t in prior_rates:
        p_adj = p_te_platt if abs(pi_t - pi_sample) < 1e-6 else prior_shift_adjust(p_te_platt, pi_sample, pi_t)
        if pi_t >= 0.40:
            t_red, t_amb = 0.70, 0.50
        else:
            red_cut_idx = int(len(p_adj) * 0.10)
            amb_cut_idx = int(len(p_adj) * 0.40)
            s_desc = np.sort(p_adj)[::-1]
            t_red = float(s_desc[red_cut_idx])
            t_amb = float(s_desc[amb_cut_idx])

        m_red = p_adj >= t_red
        m_amb = (p_adj >= t_amb) & (~m_red)
        scale = 5.0
        n_red_f = int(m_red.sum() * scale)
        n_amb_f = int(m_amb.sum() * scale)
        exp_ch_red_f = float(p_adj[m_red].sum() * scale)
        exp_ch_amb_f = float(p_adj[m_amb].sum() * scale)
        tot_cost = n_red_f * cost_red + n_amb_f * cost_amber

        for sc_name, r_red, r_amb, arpu_s, mgn_s in scenarios:
            ret_red = exp_ch_red_f * r_red
            ret_amb = exp_ch_amb_f * r_amb
            ret_tot = ret_red + ret_amb
            clv_g = arpu_s * horizon
            clv_m = clv_g * mgn_s
            clv_d = dcf_clv(arpu_s, mgn_s, horizon, disc_annual)
            gross_rev = ret_tot * clv_g
            margin_val = ret_tot * clv_m
            dcf_val = ret_tot * clv_d
            net_margin = margin_val - tot_cost
            net_dcf = dcf_val - tot_cost
            fin_rows.append({
                "Prior_Churn_Rate": round(pi_t * 100, 2),
                "Scenario": sc_name,
                "Red_Threshold": round(t_red, 4),
                "Amber_Threshold": round(t_amb, 4),
                "Fleet_Red_N": n_red_f,
                "Fleet_Amber_N": n_amb_f,
                "Exp_Churners_Red": round(exp_ch_red_f, 1),
                "Exp_Churners_Amber": round(exp_ch_amb_f, 1),
                "Exp_Retained_Total": round(ret_tot, 1),
                "Campaign_Cost_USD": round(tot_cost, 0),
                "Gross_Rev_USD": round(gross_rev, 0),
                "Net_Margin_Contrib_USD": round(net_margin, 0),
                "Margin_ROI_Pct": round(net_margin / tot_cost * 100, 2),
                "Net_DCF_Contrib_USD": round(net_dcf, 0),
                "DCF_ROI_Pct": round(net_dcf / tot_cost * 100, 2),
                "BE_Save_Mult_Pct": round(tot_cost / margin_val * 100, 2) if margin_val > 0 else 999.0,
            })

    fin_df = pd.DataFrame(fin_rows)
    fin_df.to_csv(ART_DIR / "business_scenarios_prior_shift.csv", index=False)
    print(fin_df[["Prior_Churn_Rate", "Scenario", "Fleet_Red_N", "Exp_Retained_Total", "Campaign_Cost_USD", "Net_Margin_Contrib_USD", "Margin_ROI_Pct", "Net_DCF_Contrib_USD"]].to_string(index=False))

    print("\n[2] Real-World Fleet Budget Optimization (Top-k Targeting at pi=2%, 5%, 10% vs 49.56%, Base Params, Red Offer=$80 vs Amber Offer=$15)")
    opt_rows = []
    for pi_t in [0.02, 0.05, 0.10, pi_sample]:
        p_adj = p_te_platt if abs(pi_t - pi_sample) < 1e-6 else prior_shift_adjust(p_te_platt, pi_sample, pi_t)
        ev_red = p_adj * 0.25 * clv_dcf_18 - cost_red
        ev_amb = p_adj * 0.15 * clv_dcf_18 - cost_amber
        ev_best = np.maximum(0.0, np.maximum(ev_red, ev_amb))
        choice = np.where((ev_red >= ev_amb) & (ev_red > 0), "Red ($80)", np.where(ev_amb > 0, "Amber ($15)", "No Offer ($0)"))
        vc = pd.Series(choice).value_counts().to_dict()
        tot_ev_fleet = float(ev_best.sum() * 5.0)
        tot_cost_fleet = float(((choice == "Red ($80)").sum() * cost_red + (choice == "Amber ($15)").sum() * cost_amber) * 5.0)
        opt_rows.append({
            "Prior_Pct": round(pi_t * 100, 2),
            "Opt_Red_Fleet": int(vc.get("Red ($80)", 0) * 5),
            "Opt_Amber_Fleet": int(vc.get("Amber ($15)", 0) * 5),
            "Opt_NoOffer_Fleet": int(vc.get("No Offer ($0)", 0) * 5),
            "Opt_Cost_Fleet_USD": round(tot_cost_fleet, 0),
            "Opt_Net_DCF_Fleet_USD": round(tot_ev_fleet, 0),
            "Opt_DCF_ROI_Pct": round(tot_ev_fleet / tot_cost_fleet * 100, 2) if tot_cost_fleet > 0 else 0.0,
        })
    opt_df = pd.DataFrame(opt_rows)
    opt_df.to_csv(ART_DIR / "optimal_policy_by_prior.csv", index=False)
    print(opt_df.to_string(index=False))

    print("\n[3] Phase 1 RCT / A/B Pilot Power Analysis (Sample-Base & Real-World 2%/5% Base Rates)")
    d_be_red_dcf = cost_red / clv_dcf_18
    d_be_amb_dcf = cost_amber / clv_dcf_18
    red_actual_mask = p_te >= 0.70
    amb_actual_mask = (p_te >= 0.50) & (p_te < 0.70)
    p0_red_samp = float(y_te[red_actual_mask].mean())
    p0_amb_samp = float(y_te[amb_actual_mask].mean())
    p0_red_2pct = float(prior_shift_adjust(p_te_platt, pi_sample, 0.02)[np.argsort(p_te_platt)[-int(0.10*len(p_te)):]].mean())
    p0_amb_2pct = float(prior_shift_adjust(p_te_platt, pi_sample, 0.02)[np.argsort(p_te_platt)[-int(0.40*len(p_te)):-int(0.10*len(p_te))]].mean())
    pilot_results = {
        "Red_SamplePrior_N3000_80_20": calc_pilot_power_mde(p0_red_samp, 2400, 600, cost_red / clv_ebitda_18),
        "Amber_SamplePrior_N7000_50_50": calc_pilot_power_mde(p0_amb_samp, 3500, 3500, cost_amber / clv_ebitda_18),
        "Amber_SamplePrior_DCF_N7000_50_50": calc_pilot_power_mde(p0_amb_samp, 3500, 3500, d_be_amb_dcf),
        "Red_RealWorld2pct_Top10_N3000_80_20": calc_pilot_power_mde(p0_red_2pct, 2400, 600, cost_red / clv_dcf_18),
        "Amber_RealWorld2pct_Next30_N10000_50_50": calc_pilot_power_mde(p0_amb_2pct, 5000, 5000, d_be_amb_dcf),
    }
    print(json.dumps(pilot_results, indent=2))

    print("\n[4] Robustness & Subgroup Fairness/Calibration Audit (Frozen Test Set n=20,000)")
    def subgroup_metrics(df_sub, col_name):
        rows = []
        vals = df_sub[col_name].fillna("Missing")
        for g, idx in vals.groupby(vals).groups.items():
            if len(idx) < 200:
                continue
            yt = y_te[idx]
            pt = p_te[idx]
            pt_c = p_te_platt[idx]
            rows.append({
                "Dimension": col_name,
                "Subgroup": str(g),
                "n": int(len(idx)),
                "Actual_Churn": round(float(yt.mean()), 4),
                "Pred_Mean_Raw": round(float(pt.mean()), 4),
                "Cal_Gap_Raw_pp": round(float((pt.mean() - yt.mean()) * 100), 2),
                "ROC_AUC": round(float(roc_auc_score(yt, pt)), 4),
                "PR_AUC": round(float(average_precision_score(yt, pt)), 4),
                "Brier": round(float(brier_score_loss(yt, pt_c)), 4),
                "ECE10": round(float(expected_calibration_error(yt, pt_c, 10)), 4),
            })
        return rows

    X_test_raw["tenure_band"] = pd.cut(X_test_raw["months"], bins=[5, 10, 12, 16, 24, 30, 62], labels=["6-10m", "11-12m", "13-16m", "17-24m", "25-30m", "31-61m"]).astype(str)
    X_test_raw["eqp_band"] = pd.cut(X_test_raw["eqpdays"].clip(lower=0), bins=[-1, 180, 365, 540, 2000], labels=["<=180d", "181-365d", "366-540d", ">540d"]).astype(str)
    X_test_raw["income_band"] = X_test_raw["income"].map(lambda v: "Missing" if pd.isna(v) else ("Low (1-3)" if v <= 3 else ("Mid (4-6)" if v <= 6 else "High (7-9)")))

    sub_rows = []
    for dim in ["tenure_band", "eqp_band", "income_band", "area", "asl_flag", "refurb_new"]:
        sub_rows.extend(subgroup_metrics(X_test_raw, dim))
    sub_df = pd.DataFrame(sub_rows)
    sub_df.to_csv(ART_DIR / "robustness_subgroups.csv", index=False)
    print(sub_df[sub_df["Dimension"].isin(["tenure_band", "eqp_band", "income_band"])].to_string(index=False))

    print("\n[5] Train vs Test Distribution-Shift Audit (KS Statistic for Top Numeric Features)")
    shift_rows = []
    for col in ["eqpdays", "months", "hnd_price", "totmrc_Mean", "mou_Mean", "rev_Mean", "change_mou", "change_rev", "drop_vce_Mean", "ovrrev_Mean"]:
        ks, pval = stats.ks_2samp(X_train_raw[col].dropna(), X_test_raw[col].dropna())
        shift_rows.append({"feature": col, "ks_stat": round(float(ks), 4), "ks_p": round(float(pval), 4), "train_mean": round(float(X_train_raw[col].mean()), 2), "test_mean": round(float(X_test_raw[col].mean()), 2)})
    shift_df = pd.DataFrame(shift_rows)
    shift_df.to_csv(ART_DIR / "distribution_shift_ks.csv", index=False)
    print(shift_df.to_string(index=False))

    fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.0))
    piv = fin_df.pivot(index="Prior_Churn_Rate", columns="Scenario", values="Net_DCF_Contrib_USD")[["Conservative", "Base", "Optimistic"]] / 1e6
    piv.plot(kind="bar", ax=axes[0], color=["#64748B", "#1E40AF", "#0F766E"])
    axes[0].axhline(0, color="black", linewidth=1.0)
    axes[0].set_xticklabels([f"{x:.2f}%" if x > 10 else f"{x:.0f}%" for x in piv.index], rotation=0)
    axes[0].set_xlabel("Assumed Live-Fleet 31-60d Churn Prior")
    axes[0].set_ylabel("Net Discounted Margin Contribution ($M)")
    axes[0].set_title("CRITICAL FINDING: Prior-Shift Sensitivity (Fleet N = 100k)\nFixed Red/Amber Strategy Becomes Negative at Low Real-World Churn!")
    axes[0].legend(title="Scenario", fontsize=8)

    opt_p = opt_df.copy()
    axes[1].bar([f"{x:.2f}%" if x > 10 else f"{x:.0f}%" for x in opt_p["Prior_Pct"]], opt_p["Opt_Net_DCF_Fleet_USD"] / 1e6, color="#0D9488", width=0.55)
    axes[1].axhline(0, color="black", linewidth=1.0)
    for i, r in opt_p.iterrows():
        axes[1].text(i, r["Opt_Net_DCF_Fleet_USD"]/1e6 + 0.04, f"${r['Opt_Net_DCF_Fleet_USD']/1e6:.2f}M\n(ROI {r['Opt_DCF_ROI_Pct']:.0f}%)", ha="center", fontsize=8, fontweight="bold")
    axes[1].set_ylim(0, 2.02)
    axes[1].set_xlabel("Assumed Live-Fleet 31-60d Churn Prior")
    axes[1].set_ylabel("Optimal Net Discounted Contribution ($M)")
    axes[1].set_title("EV-Optimal Policy (Offer Only When E[Profit] > 0)\nRecovers Positive ROI Across Every Churn Prior Regime")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "biz_01_prior_shift_and_optimal_policy.png"); plt.close()

    rng_s = np.linspace(0.05, 0.35, 31)
    mgn_s = np.linspace(0.25, 0.65, 25)
    p_base_te = p_te_platt
    red_m = p_base_te >= 0.70
    amb_m = (p_base_te >= 0.50) & (~red_m)
    ch_red_f = p_base_te[red_m].sum() * 5.0
    ch_amb_f = p_base_te[amb_m].sum() * 5.0
    cost_f = (red_m.sum() * cost_red + amb_m.sum() * cost_amber) * 5.0
    grid = np.zeros((len(mgn_s), len(rng_s)))
    for i, mg in enumerate(mgn_s):
        clv_d = dcf_clv(50.0, mg, 18, 0.10)
        for j, r_red in enumerate(rng_s):
            r_amb = r_red * 0.60
            grid[i, j] = ((ch_red_f * r_red + ch_amb_f * r_amb) * clv_d - cost_f) / 1e6
    fig, ax = plt.subplots(figsize=(9.5, 5.2))
    cs = ax.contourf(rng_s * 100, mgn_s * 100, grid, levels=16, cmap="RdYlGn")
    cb = plt.colorbar(cs, ax=ax, label="Net DCF Contribution ($M, Sample Prior)")
    c0 = ax.contour(rng_s * 100, mgn_s * 100, grid, levels=[0], colors=["black"], linewidths=2.0)
    ax.clabel(c0, fmt="Break-even = $0", fontsize=8.5)
    ax.scatter([25], [50], color="navy", s=80, marker="*", zorder=5, label="Base Case (r_Red=25%, Margin=50%)")
    ax.set_xlabel("Red Tier Conditional Save Rate (%) [Amber = 0.6 × Red]")
    ax.set_ylabel("Contribution / EBITDA Margin (%)")
    ax.set_title("Two-Way Sensitivity & Break-Even Surface (DCF CLV, 18m, 10% Discount, Sample Prior)")
    ax.legend(fontsize=8.5, loc="upper left")
    plt.savefig(FIG_DIR / "biz_02_sensitivity_breakeven.png"); plt.close()

    fig, axes = plt.subplots(1, 2, figsize=(13.2, 4.8))
    area_sub = sub_df[sub_df["Dimension"] == "area"].sort_values("ROC_AUC")
    axes[0].barh(area_sub["Subgroup"], area_sub["ROC_AUC"], color="#1E40AF", alpha=0.85)
    axes[0].axvline(roc_auc_score(y_te, p_te), color="#DC2626", linestyle="--", label=f"Overall Test AUC ({roc_auc_score(y_te, p_te):.4f})")
    axes[0].set_xlim(0.62, 0.78)
    axes[0].set_xlabel("ROC-AUC on Frozen Test Set")
    axes[0].set_title("Subgroup Discrimination Stability Across Geographic Areas")
    axes[0].legend(fontsize=8)

    tb_sub = sub_df[sub_df["Dimension"] == "tenure_band"]
    x_tb = np.arange(len(tb_sub))
    axes[1].bar(x_tb - 0.18, tb_sub["Actual_Churn"]*100, width=0.35, color="#1E40AF", label="Actual Churn (%)")
    axes[1].bar(x_tb + 0.18, tb_sub["Pred_Mean_Raw"]*100, width=0.35, color="#DC2626", alpha=0.85, label="Mean Pred Prob (%)")
    axes[1].set_xticks(x_tb); axes[1].set_xticklabels(tb_sub["Subgroup"])
    axes[1].set_ylabel("Churn Rate (%)")
    axes[1].set_title("Subgroup Calibration Check Across Tenure Cohorts (Test n = 20k)")
    axes[1].legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "rob_01_subgroup_performance.png"); plt.close()

    summary = {
        "clv_gross_18": clv_gross_18,
        "clv_ebitda_18": clv_ebitda_18,
        "clv_dcf_18_10pct": round(clv_dcf_18, 2),
        "sample_prior_test": round(pi_sample, 5),
        "pilot_power": pilot_results,
        "optimal_policy_summary": opt_rows,
        "ks_max_shift": float(shift_df["ks_stat"].max()),
        "area_auc_range": [float(area_sub["ROC_AUC"].min()), float(area_sub["ROC_AUC"].max())],
        "assumptions_note": "ARPU ($50), margin (50%), discount rate (10% annual), intervention costs ($80 Red, $15 Amber), save rates (12-32% Red, 8-20% Amber), and deployment priors (2%/5%/10%) are explicit scenario assumptions, not observed Company A causal data.",
    }
    with open(ART_DIR / "business_robustness_summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print("\nSaved Stage E business & robustness artifacts and plots.")


if __name__ == "__main__":
    main()
