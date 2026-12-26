import json

def md(t): return {"cell_type": "markdown", "metadata": {}, "source": [l + "\n" for l in t.strip("\n").splitlines()]}
def code(t): return {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": [l + "\n" for l in t.strip("\n").splitlines()]}

cells = [
    md("""# 07 — Explainable AI (SHAP TreeExplainer & Stability Audit)

**Objective:** Interpret the Champion `LightGBM_Tuned` model across global, dependence, individual (Red/Amber/Green), segment, and cross-fold stability dimensions using exact TreeExplainer SHAP values (Lundberg & Lee, 2017; Lundberg et al., 2020).

**Epistemic Boundary (Rudin, 2019):** SHAP decomposes **predictive log-odds attribution** inside the fitted model. It **does not prove causal treatment effects** — interventions derived from SHAP hypotheses must be tested in a randomized controlled trial (see `09_causal_research.md`)."""),

    code("""import json
from pathlib import Path
import pandas as pd
from IPython.display import Image, display

ART = Path("artifacts") if Path("07_explainable_ai.ipynb").exists() else Path("enhanced_research/artifacts")
FIG = Path("figures") if Path("07_explainable_ai.ipynb").exists() else Path("enhanced_research/figures")

imp_df = pd.read_csv(ART / "shap_global_importance.csv")
seg_df = pd.read_csv(ART / "shap_segment_means.csv")
stab_df = pd.read_csv(ART / "feature_importance_stability.csv")
with open(ART / "shap_summary.json") as f:
    summary = json.load(f)

print(f"SHAP validation sample: n = {summary['n_shap_validation']:,} | Base log-odds = {summary['base_log_odds']:.4f}")
print(f"5-fold Gain Importance Rank Stability (Spearman r): mean={summary['fold_rank_spearman_mean']:.4f} [min={summary['fold_rank_spearman_min']:.4f}, max={summary['fold_rank_spearman_max']:.4f}]")
print("\\nTop 15 Features by Mean |SHAP|:")
display(imp_df.head(15).round(4))
print("\\nSegment-Level Mean SHAP Attribution (Red / Amber / Green):")
display(seg_df.round(4))
print("\\nTop 10 Most Important Features — 5-Fold Gain Stability:")
display(stab_df.head(10).round(2))"""),

    md("## Representative Individual Explanations (Red, Amber, Green) & Visual Suite"),

    code("""for prof in summary["local_profiles"]:
    print(f"\\nProfile: {prof['profile']} | val_row={prof['val_row']} | pred_p={prof['pred_prob']:.3f} | actual={prof['actual_churn']}")
    display(pd.DataFrame(prof["top_drivers"]).head(6).round(4))

for img_name in ["shap_01_beeswarm_summary.png", "shap_02_global_bar.png", "shap_03_dependence_grid.png", "shap_04_individual_profiles.png", "shap_05_segment_heatmap.png"]:
    p = FIG / img_name
    if p.exists():
        print(img_name)
        display(Image(filename=str(p)))"""),

    md("""## Non-Causal Interpretation & Key Insights

- Model predictions are anchored by a small, stable set of behavioral, lifecycle, and billing signals (high 5-fold Spearman rank stability confirmed above).
- **Important distinction:** `change_mou` / `change_rev` contribute strongly to prediction, but their exact temporal distance from cancellation cannot be verified without calendar timestamps.
- `eqpdays`, `months` (and the 11–12 month spike), `totmrc_Mean`, `drop_vce_Mean`, and `overage_mou_ratio` represent **observable, actionable hypotheses** for retention experiment design — **not** proven causal levers until validated via Phase 1 A/B testing.""")
]

nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}, "language_info": {"name": "python", "version": "3.14"}}, "nbformat": 4, "nbformat_minor": 5}
with open("enhanced_research/07_explainable_ai.ipynb", "w") as f:
    json.dump(nb, f, indent=1)
print("Wrote enhanced_research/07_explainable_ai.ipynb")
