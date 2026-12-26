# Enhanced Research Upgrade — Company A Telecom Churn & Retention Optimization

This directory (`enhanced_research/`) contains a complete, fully reproducible, scientifically upgraded research study built **strictly alongside** the original GCI World 2026 Final Assignment repository. **Zero original repository files were modified, deleted, or overwritten.**

## Deliverables

| File | Description |
|:---|:---|
| `01_repository_audit.md` | Full inventory, 15 verified errors/discrepancies in original project, and strengths |
| `02_official_requirements.md` | Official GCI World 2026 requirements extracted from course documents |
| `03_literature_review.md` | 27 verified peer-reviewed references (DOIs/URLs) + 5 qualified industry sources |
| `04_dataset_audit.ipynb` | Executed forensic dataset audit (SHA-256, MNAR, anomalies, dictionary check, split audit) |
| `05_exploratory_research.ipynb` | Executed statistical EDA (RQ1–RQ6, Mann-Whitney U, Chi-square, Cliff's δ, Cramér's V, BH-FDR) |
| `06_machine_learning.ipynb` | Executed 6-model benchmark + blend, tuning, ablation, calibration, serialized DeLong tests |
| `07_explainable_ai.ipynb` | Executed TreeSHAP suite (beeswarm, global bar, dependence, local profiles, 5-fold stability) |
| `08_business_optimization.ipynb` | Executed DCF CLV, prior-shift scenarios (2%/5%/10%/49.56%), EV-optimal policy, RCT power |
| `09_causal_research.md` | Uplift feasibility audit, "retention futility" analysis, Phase 1 RCT protocol |
| `10_robustness_analysis.md` | CV stability, calibration overfitting, subgroup fairness, KS shift, limitations register |
| `11_final_research_report.md` | Complete 21-section research paper |
| `12_final_presentation.pptx` | **15-slide** consulting/academic presentation (respects official GCI slide cap) |
| `12_final_presentation.pdf` | Matching **15-slide** companion PDF (< 10 MB, generated natively via `fpdf2`) |
| `experiment_config.json` | Fixed random seed, split sizes, hyperparameters, and environment record |
| `src/` | Clean modular Python pipeline (`pipeline.py`, `run_ml_experiments.py`, `finish_stage_c.py`, `run_shap_analysis.py`, `run_business_robustness.py`, `build_presentations.py`) |
| `artifacts/` | Serialized CSVs, JSON summaries, OOF/val/test predictions, saved champion model |
| `figures/` | 16 high-resolution analytical figures embedded in notebooks and slides |

## Key Verified Results

- **Champion Model:** `LightGBM_Tuned` (single dependency, native categoricals, exact TreeSHAP)
- **5-Fold CV ROC-AUC (Train `70k`):** **`0.70648 ± 0.00578`** *(vs `0.70106` original)*
- **Validation ROC-AUC (`10k`):** **`0.71162`** *(raw no-`adj*`: `0.69925`, no-cliff check: `0.71016`)*
- **Frozen Test ROC-AUC (`20k`):** **`0.70585`** *(PR-AUC: `0.69741`, Brier: `0.21712`, ECE: `0.00502`)*
- **OHE Linear Baseline Jump:** `LogisticRegression_OHE` **`0.65912`** CV AUC *(vs `0.63164` label-encoded)*
- **Serialized DeLong (`TriBlend` vs `LightGBM_Tuned`):** `diff = -0.00041, p = 0.4104` (not significant)
- **Critical Business Finding:** Fixed `$80`/`$15` targeting loses `-$559k` to `-$1.08M` DCF at realistic `2%–10%` churn priors; EV-optimal targeting (`E[DCF] > 0`) restores positive ROI across every regime.

## Reproducibility

```bash
pip install -r enhanced_research/requirements.txt
OMP_NUM_THREADS=4 python3 enhanced_research/src/finish_stage_c.py
OMP_NUM_THREADS=4 python3 enhanced_research/src/run_shap_analysis.py
OMP_NUM_THREADS=4 python3 enhanced_research/src/run_business_robustness.py
python3 enhanced_research/src/build_presentations.py
```

*(Full 5-fold CV runner: `enhanced_research/src/run_ml_experiments.py`. Note: `OMP_NUM_THREADS=4` prevents macOS ARM64 OpenMP thread contention across LightGBM/XGBoost/CatBoost.)*

## Historical Disclosure

- The 20,000-record test partition (`random_state=42`) underwent historical exploratory inspection in the original repository; it remained strictly frozen throughout all `enhanced_research/` experiments.
