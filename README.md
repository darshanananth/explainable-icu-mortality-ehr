# 🩺 Explainable ICU Mortality & Clinical Risk Stratification from Longitudinal EHR

[![Live Clinical CDSS Demo](https://img.shields.io/badge/Live_Clinical_CDSS_Demo-explainable--icu--mortality--ehr.vercel.app-2563eb?style=for-the-badge&logo=vercel)](https://explainable-icu-mortality-ehr.vercel.app)

- **🌐 Live Interactive Clinical CDSS:** [https://explainable-icu-mortality-ehr.vercel.app](https://explainable-icu-mortality-ehr.vercel.app)
- **📂 GitHub Repository:** [https://github.com/darshanananth/explainable-icu-mortality-ehr](https://github.com/darshanananth/explainable-icu-mortality-ehr)
- **📊 Official Dataset:** [PhysioNet MIMIC-IV Clinical Database Demo (v2.2)](https://physionet.org/content/mimic-iv-demo/2.2/) *(Real de-identified hospital & ICU records — zero synthetic/mock data)*

An end-to-end, leakage-audited clinical risk stratification and explainability pipeline predicting **in-hospital mortality** across longitudinal Electronic Health Records (EHR), paired with an interactive **Streamlit Clinical Decision Support System (CDSS)** and live counterfactual physiology simulator.

---

## 🎯 Problem Statement Alignment

| Core Requirement | Engineering Implementation in This Repository | Key Verification |
| :--- | :--- | :--- |
| **1. Leakage-Free Cohort Splitting** | Strict patient-level (`subject_id`) partitioning via `StratifiedShuffleSplit` (70/15/15 Holdout) and 5-Fold `StratifiedGroupKFold`, backed by automated set-intersection assertions (`src/split.py`) + **intra-admission temporal censoring** (`src/data_loader.py`). | `Train ∩ Val = 0`, `Train ∩ Test = 0`, `Val ∩ Test = 0` across **100 unique patients** (48% of whom have multiple admissions). |
| **2. Sequential DL vs. Tabular Baselines** | **StageAwareRetainNet** (Reverse-Time $\alpha$-GRU + Stage $\beta$-GRU) and **ClinicalTransformer** benchmarked head-to-head against **XGBoost**, **L2 Logistic Regression**, and **Naive Prevalence** on **PR-AUC** and **AUROC** with 1,000× bootstrap 95% CIs. | Sequential DL achieves **`0.2558` PR-AUC** (**5.0× lift** over `0.0516` baseline) on 5-Fold Patient-Grouped OOF; XGBoost achieves **`0.4167` PR-AUC / `0.9697` AUROC** on the 70/15/15 holdout test split. |
| **3. Clinical Interpretability** | **Exact Riemann-Sum Integrated Gradients**, **RETAIN Reverse-Time Stage Attention ($\alpha_t$)** across 8 × 6h clinical stages, and **Exact Native C++ TreeSHAP** decoded to human-readable ICD-9/10 titles, medications, and physiological reference ranges. | Spatiotemporal `(26 biomarkers × 8 stages)` heatmaps, patient waterfall attributions, and real-time counterfactual simulation in `app.py`. |

---

## 🏗️ System Architecture

```mermaid
flowchart LR
    subgraph MIMIC["MIMIC-IV Demo v2.2 (Real EHR)"]
        T1["patients.csv.gz (N=100)"]
        T2["admissions.csv.gz (N=275)"]
        T3["diagnoses_icd (4,506 rows)"]
        T4["procedures_icd (722 rows)"]
        T5["prescriptions (18,087 rows)"]
        T6["labevents (107,727 rows)"]
        T7["icu/chartevents & icustays"]
    end

    subgraph Guard["Dual Anti-Leakage Layer"]
        G1["Prior-Visit Only ICD Diagnoses<br/>(Prevents Discharge Coding Leakage)"]
        G2["0–48h Window + 6h Pre-Outcome Censor<br/>(8 × 6h Clinical Stages)"]
        G3["Strict subject_id Grouping<br/>& Train-Only Imputer/Scaler"]
    end

    subgraph Models["Benchmark Models"]
        M1["StageAwareRetainNet (PyTorch)"]
        M2["ClinicalTransformer (PyTorch)"]
        M3["XGBoost Classifier"]
        M4["L2 Logistic Regression"]
    end

    subgraph XAI["Clinical Explainability & CDSS"]
        X1["Integrated Gradients + Stage α_t"]
        X2["Exact C++ TreeSHAP"]
        X3["Streamlit Bedside CDSS & Simulator"]
    end

    MIMIC --> Guard --> Models --> XAI
```

---

## 🔒 Dual-Level Anti-Leakage Design (Why Most Naive EHR Pipelines Leak)

Clinical EHR mortality pipelines suffer from **two distinct leakage failure modes**—both are explicitly eliminated and unit-tested (`tests/test_leakage_and_pipeline.py`):

1. **Inter-Admission Patient Leakage (`subject_id` Overlap):**
   In MIMIC-IV Demo v2.2, **48 out of 100 patients (48%) have multiple hospitalizations** (275 admissions total). Splitting randomly by `hadm_id` leaks a test patient's chronic comorbidities and baseline labs into training. We enforce strict `subject_id` grouping across both the 70/15/15 Holdout split and all 5 CV folds (`Overlap = 0`).
2. **Intra-Admission Temporal & Discharge-Coding Leakage:**
   - **Billing Diagnoses (`diagnoses_icd`):** Hospital ICD diagnosis codes carry no intra-admission timestamp and are assigned *at discharge*—frequently encoding terminal events (*Cardiac arrest*, *Palliative care*). Including index-stay `diagnoses_icd` artificially inflates AUROC via target leakage. We extract `diagnoses_icd` **exclusively from strictly prior hospitalizations** (`prev_dischtime <= current_admittime`).
   - **6-Hour Pre-Outcome Lead-Time Censoring:** Index-stay laboratory panels (`labevents`), continuous ICU vitals (`chartevents`), prescriptions (`prescriptions`), and dated procedures (`procedures_icd`) are restricted strictly to `[admittime, min(admittime + 48h, dischtime - 6h)]` so agonal peri-mortem orders never leak into model inputs.
   - **Strict Train-Only Preprocessing (`FoldFeaturePreprocessor`):** Physiological dispersion scalers and median imputers are fit strictly on training-fold patients before transforming validation and test folds.

---

## 📊 Reproducible Benchmark Results

### 1. Primary Evaluation: 5-Fold Stratified Patient-Grouped Out-of-Fold (`N = 275` Admissions, `100` Patients, Zero `subject_id` Leakage)

*Because a single 15% test split of 100 patients contains only 15 patients (~2 mortality events), 5-fold patient-grouped out-of-fold evaluation provides non-leaking predictions across all 275 admissions with 1,000-iteration bootstrap 95% confidence intervals.*

| Model Architecture | Paradigm | PR-AUC (95% CI) ↑ | Lift vs. Naive | AUROC (95% CI) ↑ | Brier Score ↓ | Complexity | Train Time |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **ClinicalTransformer** | Sequential DL | **`0.2558`** `(0.11–0.48)` | **5.0×** | `0.7854` `(0.63–0.90)` | **`0.0492`** | 5,482 params | 6.8 s |
| **StageAwareRetainNet** | Sequential DL | **`0.2541`** `(0.11–0.52)` | **4.9×** | `0.7608` `(0.61–0.89)` | `0.0517` | 7,464 params | 15.2 s |
| **Logistic Regression** | Tabular Linear | `0.2439` `(0.12–0.50)` | 4.7× | **`0.7964`** `(0.68–0.89)` | `0.0648` | 132 weights | 0.01 s |
| **XGBoost Classifier** | Tabular GBDT | `0.1795` `(0.09–0.38)` | 3.5× | `0.7869` `(0.67–0.89)` | `0.0582` | 120 trees (d=3) | 2.4 s |
| **Naive Prevalence** | Prior Baseline | `0.0516` `(0.03–0.09)` | 1.0× | `0.4710` `(0.34–0.61)` | `0.0518` | — | — |

### 2. Strict 70 / 15 / 15 Patient-Level Holdout Split (`Train`: 70 patients / 175 stays | `Val`: 15 patients / 32 stays | `Test`: 15 patients / 68 stays)

| Model Architecture | Test PR-AUC ↑ | Test AUROC ↑ | Test Brier Score ↓ | Specificity @ Opt-F1 |
| :--- | :---: | :---: | :---: | :---: |
| **XGBoost Classifier (Tabular Baseline)** | **`0.4167`** | **`0.9697`** | **`0.0346`** | `97.0%` |
| **StageAwareRetainNet (Sequential DL)** | **`0.1488`** | `0.6742` | `0.0378` | `95.5%` |
| **ClinicalTransformer (Sequential DL)** | `0.0935` | `0.7727` | `0.0359` | `86.4%` |
| **Logistic Regression (Linear Baseline)** | `0.0801` | `0.7348` | `0.0988` | `63.6%` |
| **Naive Prevalence Baseline** | `0.0294` | `0.5000` | `0.0297` | `0.0%` |

![ROC and PR Benchmark Curves](outputs/figures/roc_pr_benchmark.png)

---

## 🔍 Clinical Interpretability (Integrated Gradients, RETAIN Stage Attention & TreeSHAP)

### Sample High-Risk Patient Attribution (`subject_id=10006053`, `hadm_id=22942076`, Actual Outcome: Deceased, Predicted Risk: `57.1%`)

| Rank | Clinical Feature / Event | Observed Bedside Value | Peak Stage | Integrated Gradients | Clinical Effect |
| :---: | :--- | :--- | :---: | :---: | :---: |
| 1 | **Hospital / ED Transfer** | Present (Outside Acuity Transfer) | Admission | `+0.1168` | 🔴 Increases Risk |
| 2 | **GCS Motor Score (ICU Vital)** | `1.00` (Normal Ref `5.5–6.0`) | `12–18h` | `+0.0874` | 🔴 Coma / Unresponsive |
| 3 | **Potassium (Blood)** | `6.10 mEq/L` (Normal Ref `3.5–5.1`) | `0–6h` | `+0.0587` | 🔴 Severe Hyperkalemia |
| 4 | **Age (years)** | `52.0 yrs` (Younger than ICU mean) | Baseline | `-0.0720` | 🟢 Protective Factor |
| 5 | **Prior Chronic Kidney Disease** | Absent (`No`) | Prior EHR | `-0.0604` | 🟢 Protective Factor |

![Clinical Explainability Summary](outputs/figures/clinical_explainability_summary.png)

### Subgroup Fairness & Clinical Slice Evaluation (`StageAwareRetainNet`)

| Clinical Subpopulation | Admissions (`N`) | Deaths | Prevalence | PR-AUC | AUROC |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Sex: Female** | 133 | 3 | `2.3%` | `0.3927` | `0.8026` |
| **Sex: Male** | 142 | 12 | `8.5%` | `0.2640` | `0.7404` |
| **Age < 65 yrs** | 159 | 5 | `3.1%` | `0.2944` | `0.9221` |
| **Age >= 65 yrs** | 116 | 10 | `8.6%` | `0.3097` | `0.6472` |
| **Early ICU Stay (<=48h)** | 112 | 12 | `10.7%` | `0.3083` | `0.6933` |
| **Recurrent Patient (>=1 Prior Admit)** | 175 | 10 | `5.7%` | `0.2116` | `0.6733` |

---

## 🚀 Quickstart: Run Everything Locally in 3 Steps

### 1. Create Environment & Install Dependencies
```bash
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\pip install -r requirements.txt
# macOS / Linux:
# .venv/bin/pip install -r requirements.txt
```

### 2. Run Leakage Tests & End-to-End Training / Attribution Pipeline
*(Automatically downloads & extracts the official 15.4 MB MIMIC-IV Demo v2.2 archive from PhysioNet into `./data/` if not already present; raw PhysioNet CSV files are excluded via `.gitignore`.)*
```bash
python tests/test_leakage_and_pipeline.py
python run_pipeline.py
```

### 3. Launch the Interactive Clinical Decision Support Command Center
**Primary UI (React + Vite + Tailwind + Apache ECharts + ASGI Live Telemetry Server):**
```bash
# Windows PowerShell:
.venv\Scripts\python api_server.py
# Open http://localhost:8000 in your browser
```
*(Alternatively, a single-script Zinc-themed Streamlit companion interface is also included via `streamlit run app.py`.)*
The Streamlit CDSS provides 5 interactive views:
1. **🩺 Patient Risk & Explainability:** Multi-model risk scores, Integrated Gradients bar chart, TreeSHAP log-odds waterfall, RETAIN 6h stage attention ($\alpha_t$), `26 × 8` spatiotemporal biomarker heatmap, longitudinal lab trajectories with normal physiological bands, and decoded ICD history.
2. **🧪 Live What-If Intervention Simulator:** Real-time counterfactual bedside sliders (Lactate, pH, Anion Gap, Creatinine, BUN, Bilirubin, Platelets, Vasopressors) recomputing PyTorch `StageAwareRetainNet` + `XGBoost` risk and Integrated Gradients on the fly.
3. **📊 Benchmark & Calibration Arena:** Interactive PR-AUC / AUROC curves and dynamic decision-threshold confusion matrix / alert-burden analyzer.
4. **🛡️ Leakage Audit & Fairness Slices:** Visual `subject_id` zero-leakage proof and demographic subpopulation performance.
5. **🎯 Architecture & Interview Guide:** Design rationale and clinical engineering summary.

---

## 📁 Repository Structure

```text
explainable-icu-mortality-ehr/
├── app.py                              # Interactive Streamlit Clinical Decision Support UI
├── run_pipeline.py                     # Reproducible end-to-end training, CV & explainability pipeline
├── requirements.txt                    # Clean cross-platform dependencies
├── INTERVIEW_GUIDE.md                  # Technical evaluation walkthrough & Q&A notes
├── src/
│   ├── config.py                       # 26 lab/vital ontologies, critical Rx classes & ICD mappings
│   ├── data_loader.py                  # Auto-downloader + leakage-censored 6-table + ICU loader
│   ├── split.py                        # Patient-level splitting & train-only FoldFeaturePreprocessor
│   ├── explainability.py               # Exact Integrated Gradients, RETAIN α_t & C++ TreeSHAP
│   ├── evaluate.py                     # Bootstrap 95% CIs, slice fairness & Matplotlib figures
│   └── models/
│       ├── sequential_dl.py            # StageAwareRetainNet & ClinicalTransformerNet (PyTorch)
│       └── tabular_baselines.py        # XGBoost, L2 Logistic Regression & Naive Baseline
├── tests/
│   └── test_leakage_and_pipeline.py    # Automated zero-leakage & tensor integrity assertions
└── outputs/
    ├── benchmark_results.json          # Full metrics, CIs, curves & subgroup audits
    ├── patient_predictions.json        # Out-of-fold predictions & attributions for all 275 stays
    └── figures/                        # Publication-ready ROC/PR & explainability plots
```
