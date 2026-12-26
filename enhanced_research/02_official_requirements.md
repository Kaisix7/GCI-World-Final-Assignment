# 02 — Official GCI World 2026 Final Assignment Requirements

**Source Documents Extracted (Read-Only):**
- `drive-download-20261120T051651Z-1-001/Final Assignment/README.docx` (7 pages)
- `drive-download-20261120T051651Z-1-001/final_assignment_tutorial.pdf` (18 pages)
- `drive-download-20261120T051651Z-1-001/Final Assignment/ENG_Company _A_ Dataset Overview.docx` (4 pages)
- `drive-download-20261120T051651Z-1-001/Final Assignment/tutorial.ipynb` (46 cells)

---

## 1. Official Mandatory Requirements (Directly from Course Documents)

### A. Scenario & Objective
- **Role:** New associate at an IT consulting firm executing a **Proof of Concept (PoC)** project for **Company A** (anonymous telecommunications service provider).
- **Task:** Run EDA and build at least one machine learning or statistical model on the provided dataset, combine data evidence with external market analysis to define the client's core business problem, and deliver a quantified, data-driven business proposal.

### B. Evaluation Requirements (Section 2 of `README.docx`)
All 7 items are mandatory (failing to meet them may result in a non-passing grade):
1. Move beyond mere technical reporting; form a **clear business proposal** driven by insights from the data.
2. Base the business proposal on **actual EDA** of the dataset, highlighting client-specific challenges.
3. Appropriately build and report **at least one machine learning or statistical model** (multiple models preferable per FAQ):
   - **Explicitly write the model name, evaluation metric, and numeric score on the slide** (screenshots/figures alone are insufficient).
   - Ensure the model is appropriate for the data.
   - Explain **why** each model was chosen, **how** it was built, and **how** its quantitative insights inform the proposal.
4. Use **external sources** (data, reports, papers, etc.) and conduct **market analysis**; cite sources clearly.
5. Make the presentation **understandable to client executives with no ML background**.
6. Use **multiple data visualizations**, not just raw numbers.
7. Ensure **logical consistency** from analysis through proposal.

### C. Submission Deliverables, Naming & Format (Section 3 of `README.docx` & Tutorial p.13, p.16)
- **Portal:** Omnicampus (`https://edu.omnicamp.us/en/courses/170/reports/125/`)
- **Deadline:** `2026 November 28th, 11:30 UTC` *(note: current audit date is 2026-12-26; historical deadline recorded verbatim)*.
- **Mandatory Files:**
  1. **Slides (PDF format):** `[OmnicampusAccountName].pdf`
     - **Maximum 15 slides total** (including title page, table of contents, section dividers, and references). *Slides beyond 15 may be disregarded for evaluation.*
     - **Maximum file size:** `≤ 10 MB`.
  2. **List of References:** Entered in the Omnicampus "References" field (one reference per row).
     - Must **match** on-slide citations.
     - **If any generative AI was used, paste the URL to the chat history** in the List of References.
  3. **Reproducible Code / Notebook:** `[OmnicampusAccountName].ipynb`, `.py`, or `.zip` (no size limit).
- **Resubmission / Late Policy:** Multiple resubmissions allowed before deadline (latest submission graded, must attach all 3 items). No late submissions accepted.

### D. Citations & Academic Integrity (Section 2-1 & FAQ)
- Cite **all** external data, methods, figures, or text (including adapted methods/visualizations and any extra open data). Lack of citation may be judged as plagiarism.
- Direct quotations should be **< 40%** of final material; grades emphasize original analysis and synthesis.
- Show brief citations on slides **and** list every cited item in the References field.
- Copying another student's work or pasting raw AI output as one's own is prohibited.
- Generative AI is allowed for brainstorming, diagrams, discussion, etc., **with mandatory chat history URL disclosure**.

### E. Dataset Scope & Restrictions
- Official provided files: `Client.csv` (100,000 × 50) and `Record.csv` (100,000 × 51), joined 1:1 on `Customer_ID` → 100,000 × 100.
- Target variable: Any target is allowed if justified from EDA + market context; `churn` is officially defined as **"Instance of churn between 31-60 days after observation date"**.
- Missing/ambiguous definitions are acknowledged as part of real-world consulting constraints (note: `recv_sms_Mean`, `iwylis_vce_Mean`, `Customer_ID` are listed as `NaN` in the overview docx).
- Private course dataset files must **not** be committed publicly (already excluded in `.gitignore`).

### F. Grading / Outstanding Students Note
- "Outstanding Students" are selected based on **overall scores** combining final assignment, competition scores, attendance surveys, and homework submissions (exact rubric weights are **unverified** — not published in the provided documents).

### G. Minor Internal Course Document Discrepancies (Noted Verbatim)
- `README.docx` and `final_assignment_tutorial.pdf` say **"GCI World 2026 September"**, whereas `ENG_Company _A_ Dataset Overview.docx` says **"GCI World 2026 Winter"** and refers once to "Company I's strict data protection policies" (template reuse artifact).

---

## 2. Official Requirements vs. Enhanced Research Recommendations

| Dimension | Official Mandatory Requirement | Enhanced Research Upgrade (`enhanced_research/`) |
|:---|:---|:---|
| **Slide format & count** | **PDF, ≤ 15 slides total, ≤ 10 MB** | Master prompt requests `12_final_presentation.pptx` (target 15–20 slides, *subject to official requirements*). **Recommended resolution:** Build a **15-slide** `12_final_presentation.pptx` (strictly honoring the official 15-slide cap!) and note whether a PDF export is also desired. |
| **Models** | ≥ 1 appropriate ML/statistical model (multiple preferable) | Compare Logistic Regression (proper OHE), Random Forest, Extra Trees, XGBoost, CatBoost, LightGBM + calibration & threshold optimization |
| **Metrics** | Explicitly name metric + numeric score on slide | Report ROC-AUC, PR-AUC, Brier Score, Log-loss, ECE, Balanced Accuracy, Precision, Recall, F1, Confusion Matrix, and Expected Profit |
| **EDA & stats** | Actual EDA with visualizations | Full forensic data audit + statistical hypothesis testing (Chi-square, Mann-Whitney U, effect sizes, CIs, BH-FDR correction) |
| **Explainability** | Explain how model insights inform proposal | Full SHAP suite (summary, dependence, waterfall, segment-level, stability) with strict non-causal separation |
| **Business / causal** | Quantified proposal with transparent assumptions | Conservative/Base/Optimistic scenarios + prior-shift (base-rate) sensitivity + break-even + formal RCT/uplift design |
| **References** | External citations matching slides + AI URL | Peer-reviewed literature review (`03_literature_review.md`) with verified DOIs/URLs separated from industry reports & assumptions |
| **Academic paper** | Not required officially | Full research report (`11_final_research_report.md`) for academic rigor & portfolio value |

---

## 3. Unverified Items
- Exact numerical grading rubric weights for each of the 7 assignment requirements are **not specified** in the provided course documents (`unverified`).
- Official Omnicampus account name / final PDF renaming (`[OmnicampusAccountName].pdf`) must be applied manually by the student at submission time.
- Student's shareable AI conversation history URL must be inserted manually by the student.
