import json

def md(t): return {"cell_type": "markdown", "metadata": {}, "source": [l + "\n" for l in t.strip("\n").splitlines()]}
def code(t): return {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": [l + "\n" for l in t.strip("\n").splitlines()]}

cells = [
    md("""# 06 — Machine Learning Benchmark, Calibration & Threshold Optimization

**Objective:** Reproduce and audit the full leak-free 6-model benchmark (`LogisticRegression_OHE`, `RandomForest`, `ExtraTrees`, `XGBoost`, `CatBoost`, `LightGBM_Tuned`) plus a 3-model blend (`TriBlend_40_35_25`), probability calibration (Platt vs. Isotonic), feature/temporal ablations, profit-oriented threshold optimization, and **serialized paired DeLong tests**.

**Experimental Protocol:**
- **Identical 3-way stratified split** (`random_state=42`): Train = `70,000` | Val = `10,000` | Frozen Test = `20,000`.
- **Zero-leakage fixes vs. original repo:** Safe division (no `1e-6` ratio explosions), negative-value anomaly flags, explicit missingness indicators (MNAR blocks), `adj*` exclusion, **proper One-Hot Encoding** for linear/bagging models, and **native categorical handling** for GBDTs (no alphabetical ordinality).
- **Historical test-set disclosure:** The `20,000`-record test split underwent historical exploratory inspection in the original repository; it remained **strictly frozen** during all new modeling, tuning, calibration, and threshold decisions in `enhanced_research/`.
- **Execution note:** Full model fitting and 5-fold CV are executed via `src/run_ml_experiments.py` (CV, tuning, ablation) and `src/finish_stage_c.py` (single-pass final fit, calibration, DeLong tests, serialized predictions under `OMP_NUM_THREADS=4` to avoid macOS OpenMP contention)."""),

    code("""import json
from pathlib import Path
import pandas as pd
import numpy as np
from IPython.display import Image, display

ART = Path("artifacts") if Path("06_machine_learning.ipynb").exists() else Path("enhanced_research/artifacts")
FIG = Path("figures") if Path("06_machine_learning.ipynb").exists() else Path("enhanced_research/figures")

cv_df = pd.read_csv(ART / "cv_results.csv")
tuning_df = pd.read_csv(ART / "tuning_lgb_val.csv")
abl_df = pd.read_csv(ART / "ablation_results.csv")
cal_df = pd.read_csv(ART / "calibration_metrics.csv")
final_df = pd.read_csv(ART / "final_metrics.csv")
with open(ART / "ml_summary.json") as f:
    summary = json.load(f)

print("=== 1. 5-Fold Stratified CV on Training Split (n=70,000) ===")
display(cv_df)
print("\\n=== 2. Controlled LightGBM Hyperparameter Sweep (Val n=10,000) ===")
display(tuning_df)
print("\\n=== 3. Feature Engineering & Temporal-Caution Ablation (Val n=10,000) ===")
display(abl_df)"""),

    md("## 4. Calibration & Single-Pass Frozen Test Evaluation (`n = 20,000`)"),

    code("""print("=== Probability Calibration (Fit on Val 10k, Evaluated on Frozen Test 20k) ===")
display(cal_df)
print("\\n=== Final Model Benchmark on Frozen Test Set (n=20,000, threshold=0.50) ===")
display(final_df)
print("\\n=== Reproducible Paired DeLong Tests (from serialized test_predictions.csv) ===")
dl_rows = [{"Comparison": k, **v} for k, v in summary["delong_test_serialized"].items()]
display(pd.DataFrame(dl_rows))
print(f"\\nValidation Profit-Optimal Threshold (r=20%, LTV_m=$450, C=$50): {summary['val_profit_opt_threshold']:.2f} | Youden: {summary['val_youden_threshold']:.3f}")"""),

    md("## 5. Visualizations: CV Comparison, ROC/PR Curves, Calibration & Threshold Optimization"),

    code("""for img_name in ["ml_01_cv_comparison.png", "ml_02_roc_pr_curves.png", "ml_03_calibration_reliability.png", "ml_04_threshold_and_cm.png"]:
    p = FIG / img_name
    if p.exists():
        print(img_name)
        display(Image(filename=str(p)))"""),

    md("""## 6. Key Machine Learning Conclusions

1. **Every model family improved substantially** over the original repository using strictly leak-free engineering:
   - Proper OHE `LogisticRegression_OHE` jumped **+0.0275 CV AUC** (`0.63164` → `0.65912`).
   - `LightGBM_Tuned` reached **`0.70648 ± 0.00578` CV AUC**, **`0.71162` Val AUC**, and **`0.70585` Test AUC** (`+0.00542` CV / `+0.00435` Test over original LightGBM V3; `+0.00905` Test over initial `0.6968` baseline).
   - `LightGBM_Tuned` outperforms `CatBoost` (`p = 0.00051`), `XGBoost` (`p = 2.76e-7`), `RandomForest` (`p < 1e-16`), and `LogisticRegression_OHE` (`p < 1e-16`) via **reproducible DeLong tests** on serialized `test_predictions.csv`.
   - `TriBlend_40_35_25` is statistically indistinguishable from single `LightGBM_Tuned` on test (`diff = -0.00041, p = 0.4104`), decisively confirming **`LightGBM_Tuned` as Champion** (single dependency, lower latency, exact TreeSHAP, best calibration).
2. **Feature engineering & temporal sensitivity:** Engineered safe-ratio/missingness features add **`+0.01237` Val AUC** (`0.69925` → `0.71162`). Even removing `months_cliff_*` flags retains **`0.71016` Val AUC** (no flag overfitting). Removing `change_mou`/`change_rev` drops Val AUC to **`0.70037` (`-0.01125`)**, quantifying sensitivity to those unverified-timestamp variables.
3. **Honest calibration finding:** Uncalibrated `LightGBM_Tuned` already achieves the best Test Brier (`0.21712`) and ECE (`0.00502`). Isotonic regression overfit validation (`Val ECE=0.0000` → `Test ECE=0.00711`).""")
]

nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}, "language_info": {"name": "python", "version": "3.14"}}, "nbformat": 4, "nbformat_minor": 5}
with open("enhanced_research/06_machine_learning.ipynb", "w") as f:
    json.dump(nb, f, indent=1)
print("Wrote enhanced_research/06_machine_learning.ipynb")
