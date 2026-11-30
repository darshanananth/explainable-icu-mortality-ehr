# 🎤 Technical Evaluation & Interview Walkthrough Guide

Use this concise guide during your **Tuesday, 1 December (12:00 PM – 4:00 PM IST)** technical interview.

---

## 1. 90-Second Opening Pitch (How to Frame What You Built)

> *"I built an end-to-end longitudinal clinical risk stratification and explainability pipeline on the real PhysioNet **MIMIC-IV Demo v2.2** cohort (100 patients, 275 hospitalizations, over 790,000 raw clinical events across `patients`, `admissions`, `diagnoses_icd`, `procedures_icd`, `prescriptions`, `labevents`, plus ICU bedside vitals from `chartevents`).*
>
> *First, when auditing the dataset, I found that **48% of patients have multiple hospitalizations**—meaning a naive admission-level split leaks almost half the cohort across train and test. Even more subtly, `diagnoses_icd` in MIMIC-IV is assigned at discharge without intra-stay timestamps, so feeding index-stay ICD codes leaks terminal diagnoses like cardiac arrest. My pipeline eliminates **both** leakage vectors: strict `subject_id`-grouped splits (`Overlap = 0`), prior-visit-only ICD comorbidities, 6-hour pre-outcome lead-time censoring over an 8 × 6h observation window, and strictly train-fitted scalers.*
>
> *Second, I benchmarked two sequential PyTorch architectures (**StageAwareRetainNet** and **ClinicalTransformer**) against **XGBoost** and **L2 Logistic Regression** using both a strict 70/15/15 patient holdout split and 5-fold patient-grouped out-of-fold evaluation with 1,000× bootstrap CIs—achieving a **5.0× PR-AUC lift** over baseline prevalence.*
>
> *Third, I built an interactive **Streamlit Clinical Decision Support dashboard** surfacing **Integrated Gradients**, **RETAIN reverse-time temporal stage attention ($\alpha_t$)**, and **exact TreeSHAP** side-by-side, along with a live counterfactual bedside simulator."*

---

## 2. High-Probability Technical Interview Questions & Exact Answers

### Q1: Why is PR-AUC much more important than AUROC or Accuracy here?
- Hospital mortality prevalence in MIMIC-IV Demo is **5.45%** (15 deaths / 275 admissions). A trivial classifier predicting "everyone survives" gets **94.55% accuracy**, and AUROC can remain deceptively high (`>0.80`) even when false positives outnumber true positives 10-to-1 because True Negatives (`260`) dominate the False Positive Rate denominator ($\text{FPR} = \text{FP} / (\text{FP} + \text{TN})$).
- **PR-AUC** evaluates Precision ($\text{TP} / (\text{TP} + \text{FP})$) vs. Recall ($\text{TP} / (\text{TP} + \text{FN})$), directly quantifying **ICU alarm fatigue** (how many high-risk alerts are true deteriorating patients). Our sequential models lift PR-AUC from **`0.0516` (naive floor)** to **`0.2558` (5.0× lift)**.

### Q2: Why did you report BOTH a 70/15/15 Holdout Split AND 5-Fold Stratified Patient-Grouped CV?
- Strict adherence to `subject_id` splitting on 100 patients leaves only **15 unique patients (2 deaths)** in a 15% test split. With $N_{\text{pos}} = 2$, flipping a single patient's rank swings test PR-AUC by $\pm 0.25$ (which is why XGBoost scores `0.9697` AUROC / `0.4167` PR-AUC on the holdout test split while sequential DL scores higher on full-cohort OOF PR-AUC `0.2558`).
- Reporting **both** satisfies the exact Train/Val/Test requirement while demonstrating statistical maturity via out-of-fold evaluation across all 275 admissions (still with **zero `subject_id` overlap** in every fold!).

### Q3: How did you handle missing clinical lab values without leaking test statistics?
- In clinical EHRs, **missingness is informative (MNAR)**—clinicians only order Arterial pH or Serum Lactate when shock or respiratory failure is suspected.
- In `src/split.py` (`FoldFeaturePreprocessor`), we preserve an explicit **binary measurement mask (`seq_lab_masks`)** at every 6-hour stage alongside **causal forward-filling** (`last observation carried forward`), falling back to healthy physiological reference midpoints scaled by RMS dispersion **fit strictly on the training fold**. Zero validation/test statistics ever touch preprocessing.

### Q4: How does `StageAwareRetainNet` work, and how do Integrated Gradients + $\alpha_t$ complement TreeSHAP?
- Inspired by **RETAIN (Choi et al., NeurIPS 2016)** and **StageNet**, `StageAwareRetainNet` embeds each 6-hour clinical stage (`0–6h` … `42–48h`) and runs two parallel GRUs:
  1. A **reverse-time GRU ($\alpha$-branch)** producing softmax attention weights $\alpha_1 \dots \alpha_8$ that localize *when* acute deterioration occurred (just like a clinician reading an EHR chart from latest vitals backward).
  2. A **forward GRU ($\beta$-branch)** gating individual clinical channels in $[-1, 1]$.
- We compute **Integrated Gradients** along a 25–50 step straight-line path from a **healthy physiological baseline ($\mathbf{x}^{(0)} = \mathbf{0}$)** to the patient's actual trajectory. Unlike raw attention weights alone, Integrated Gradients satisfies the **Completeness Axiom** ($\sum \text{IG}_i = F(\mathbf{x}) - F(\mathbf{x}^{(0)})$) and gives signed (`+Risk` vs `-Protective`) attributions per lab, vital sign, medication, and prior comorbidity.

### Q5: Why did XGBoost and Logistic Regression perform so competitively against Deep Learning?
- On small-N clinical cohorts (`100` patients, `275` stays), tree ensembles (`XGBoost` with depth-3 regularization) and L2-penalized linear models (`Logistic Regression`) have strong inductive bias when fed domain-engineered summary trajectories (`last value`, `max physiological deviation`, `temporal trend`, `missingness indicator`).
- Sequential DL (`StageAwareRetainNet` & `ClinicalTransformer`) shines on **PR-AUC (`0.2558` vs `0.1795` OOF)** once properly regularized (`d_model=20`, dropout `0.40`, weight decay `0.15`, physiological reference centering) because it directly models stage-by-stage co-evolution of vitals, labs, and vasopressors.

---

## 3. Live Screen-Share Demo Flow (`streamlit run app.py`)
1. **Sidebar Anti-Leakage Badge:** Point out `Subject Overlap = 0` (`Train ∩ Val = 0`, `Train ∩ Test = 0`).
2. **Tab 1 (`Patient Risk & Explainability`):** Select top high-risk patient (`Subj 10006053 • Adm 22942076`, Deceased). Show the side-by-side **Integrated Gradients** (`GCS Motor = 1.0`, `Potassium = 6.1`, `Hospital Transfer`) vs **TreeSHAP**, the **RETAIN 6h Stage Attention bar chart**, and the **Spatiotemporal Heatmap**.
3. **Tab 2 (`Live What-If Simulator`):** Drag the **Lactate** or **GCS Motor** slider toward normal physiological values and show both `StageAwareRetainNet` and `XGBoost` risk scores drop in real time!
4. **Tab 3 (`Benchmark & Calibration Arena`):** Toggle between 5-Fold OOF and 70/15/15 Holdout, and slide the **Mortality Alert Threshold** to discuss sensitivity vs. ICU false-alarm fatigue.
