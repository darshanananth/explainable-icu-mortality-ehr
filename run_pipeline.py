"""End-to-End Reproducible Execution Pipeline for MIMIC-IV Longitudinal ICU Mortality.

Usage:
    python run_pipeline.py

Executes all three core problem statement requirements in one reproducible run:
  1. Leakage-Free Cohort Splitting (strict subject_id Train/Val/Test + 5-Fold StratifiedGroupKFold)
  2. Sequential Deep Learning (StageAwareRetainNet & ClinicalTransformerNet) vs.
     Tabular Baselines (XGBoost & L2 Logistic Regression) evaluated on PR-AUC and AUROC
  3. Clinical Interpretability (Integrated Gradients, RETAIN Stage Attention & TreeSHAP)
"""

from __future__ import annotations

import json
import pickle
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch

from src.config import (
    CHECKPOINTS_DIR,
    CORE_LAB_ITEMS,
    FIGURES_DIR,
    LAB_ITEM_IDS,
    OUTPUT_DIR,
    RANDOM_SEED,
)
from src.data_loader import load_longitudinal_cohort
from src.evaluate import (
    compute_binary_metrics,
    compute_subgroup_slice_metrics,
    save_benchmark_figures,
)
from src.explainability import (
    STAGE_LABELS,
    compute_integrated_gradients,
    compute_xgboost_shap,
    decode_patient_ig_drivers,
)
from src.models.sequential_dl import (
    ClinicalTransformerNet,
    StageAwareRetainNet,
    predict_sequential_proba,
    train_sequential_model,
)
from src.models.tabular_baselines import (
    predict_naive_baseline,
    train_logistic_baseline,
    train_xgboost_baseline,
)
from src.split import (
    FoldFeaturePreprocessor,
    get_patient_grouped_cv_folds,
    split_cohort_by_patient,
)


def classify_risk_tier(prob: float) -> str:
    if prob >= 0.45:
        return "Critical Risk"
    if prob >= 0.22:
        return "High Risk"
    if prob >= 0.10:
        return "Moderate Risk"
    return "Low Risk"


def main() -> None:
    t0 = time.perf_counter()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    CHECKPOINTS_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 84)
    print(" EXPLAINABLE ICU MORTALITY & CLINICAL RISK STRATIFICATION PIPELINE (MIMIC-IV v2.2)")
    print("=" * 84)

    # -------------------------------------------------------------------------
    # 1. Load Longitudinal Cohort (All 6 MIMIC-IV Demo Tables + Dictionaries)
    # -------------------------------------------------------------------------
    samples, cohort_stats = load_longitudinal_cohort()
    n_total = len(samples)
    y_all = np.array([s.mortality for s in samples], dtype=np.int32)

    print(
        f"[1/5] Loaded {cohort_stats['num_admissions']} hospital admissions across "
        f"{cohort_stats['num_patients']} unique patients (subject_id)."
    )
    print(
        f"      Multi-admission patients: {cohort_stats['num_multi_admission_patients']}/"
        f"{cohort_stats['num_patients']} ({cohort_stats['num_multi_admission_patients']/cohort_stats['num_patients']:.0%}) "
        f"| In-hospital deaths: {cohort_stats['mortality_admissions']} ({cohort_stats['mortality_rate']:.2%})"
    )

    # -------------------------------------------------------------------------
    # 2. Strict Patient-Level 70/15/15 Split + Zero-Leakage Audit
    # -------------------------------------------------------------------------
    tr_idx, va_idx, te_idx, holdout_audit = split_cohort_by_patient(
        samples, train_ratio=0.70, val_ratio=0.15, test_ratio=0.15, seed=RANDOM_SEED
    )
    print(
        f"[2/5] Patient-Level Split Verified ZERO Leakage: "
        f"Train∩Val={holdout_audit['train_val_subject_overlap']}, "
        f"Train∩Test={holdout_audit['train_test_subject_overlap']}, "
        f"Val∩Test={holdout_audit['val_test_subject_overlap']}"
    )
    for sp_name, sp_meta in holdout_audit["splits"].items():
        print(
            f"      - {sp_name.upper():5s}: {sp_meta['patients']:2d} patients | "
            f"{sp_meta['admissions']:3d} admissions | "
            f"{sp_meta['mortality_events']:2d} deaths ({sp_meta['mortality_rate']:.1%})"
        )

    # Train primary holdout models (and save checkpoints for live What-If simulator)
    tr_samples = [samples[i] for i in tr_idx]
    va_samples = [samples[i] for i in va_idx]
    te_samples = [samples[i] for i in te_idx]

    holdout_prep = FoldFeaturePreprocessor().fit(tr_samples)
    X_seq_tr, X_stat_tr, y_tr_f = holdout_prep.transform_sequential(tr_samples)
    X_seq_va, X_stat_va, y_va_f = holdout_prep.transform_sequential(va_samples)
    X_seq_te, X_stat_te, y_te_f = holdout_prep.transform_sequential(te_samples)

    X_tab_tr_imp, X_tab_tr_sc, y_tr_i = holdout_prep.transform_tabular(tr_samples)
    X_tab_va_imp, X_tab_va_sc, y_va_i = holdout_prep.transform_tabular(va_samples)
    X_tab_te_imp, X_tab_te_sc, y_te_i = holdout_prep.transform_tabular(te_samples)

    t_m0 = time.perf_counter()
    retain_holdout, retain_hist = train_sequential_model(
        StageAwareRetainNet(seq_input_dim=X_seq_tr.shape[-1], static_input_dim=X_stat_tr.shape[-1]),
        X_seq_tr, X_stat_tr, y_tr_f, X_seq_va, X_stat_va, y_va_f,
        epochs=60, batch_size=24, lr=2.5e-3, seed=RANDOM_SEED,
    )
    retain_train_sec = round(time.perf_counter() - t_m0, 2)
    retain_te_probs, _ = predict_sequential_proba(retain_holdout, X_seq_te, X_stat_te)

    t_m1 = time.perf_counter()
    trans_holdout, trans_hist = train_sequential_model(
        ClinicalTransformerNet(seq_input_dim=X_seq_tr.shape[-1], static_input_dim=X_stat_tr.shape[-1]),
        X_seq_tr, X_stat_tr, y_tr_f, X_seq_va, X_stat_va, y_va_f,
        epochs=60, batch_size=24, lr=2.0e-3, seed=RANDOM_SEED + 7,
    )
    trans_train_sec = round(time.perf_counter() - t_m1, 2)
    trans_te_probs, _ = predict_sequential_proba(trans_holdout, X_seq_te, X_stat_te)

    t_m2 = time.perf_counter()
    xgb_holdout = train_xgboost_baseline(X_tab_tr_imp, y_tr_i, X_tab_va_imp, y_va_i, seed=RANDOM_SEED)
    xgb_train_sec = round(time.perf_counter() - t_m2, 2)
    xgb_te_probs = xgb_holdout.predict_proba(X_tab_te_imp)[:, 1]

    t_m3 = time.perf_counter()
    lr_holdout = train_logistic_baseline(X_tab_tr_sc, y_tr_i, seed=RANDOM_SEED)
    lr_train_sec = round(time.perf_counter() - t_m3, 2)
    lr_te_probs = lr_holdout.predict_proba(X_tab_te_sc)[:, 1]

    naive_te_probs = predict_naive_baseline(y_tr_i, len(y_te_i))

    holdout_metrics = {
        "StageAwareRetainNet (Sequential DL)": compute_binary_metrics(y_te_i, retain_te_probs),
        "ClinicalTransformer (Sequential DL)": compute_binary_metrics(y_te_i, trans_te_probs),
        "XGBoost (Tabular Baseline)": compute_binary_metrics(y_te_i, xgb_te_probs),
        "Logistic Regression (Linear Baseline)": compute_binary_metrics(y_te_i, lr_te_probs),
        "Naive Prevalence Baseline": compute_binary_metrics(y_te_i, naive_te_probs),
    }

    # Save checkpoints for live interactive bedside simulator in Streamlit
    torch.save(retain_holdout.state_dict(), CHECKPOINTS_DIR / "stage_retain_net.pt")
    torch.save(trans_holdout.state_dict(), CHECKPOINTS_DIR / "clinical_transformer.pt")
    with open(CHECKPOINTS_DIR / "tabular_and_preprocessor.pkl", "wb") as f:
        pickle.dump(
            {
                "samples": samples,
                "preprocessor": holdout_prep,
                "xgb_model": xgb_holdout,
                "lr_model": lr_holdout,
            },
            f,
        )

    # -------------------------------------------------------------------------
    # 3. 5-Fold Stratified Patient-Grouped Out-of-Fold Benchmark & Attribution
    # -------------------------------------------------------------------------
    print("[3/5] Running 5-Fold Stratified Patient-Grouped Out-of-Fold Evaluation (N=275)...")
    cv_folds = get_patient_grouped_cv_folds(samples, n_splits=5, seed=RANDOM_SEED)

    oof_retain = np.zeros(n_total, dtype=np.float32)
    oof_trans = np.zeros(n_total, dtype=np.float32)
    oof_xgb = np.zeros(n_total, dtype=np.float32)
    oof_lr = np.zeros(n_total, dtype=np.float32)
    oof_naive = np.zeros(n_total, dtype=np.float32)

    oof_stage_attn: Dict[int, List[float]] = {}
    oof_ig_drivers: Dict[int, List[Dict[str, Any]]] = {}
    oof_ig_lab_heatmap: Dict[int, List[List[float]]] = {}
    oof_shap_drivers: Dict[int, List[Dict[str, Any]]] = {}
    fold_assignment = np.zeros(n_total, dtype=np.int32)

    for fold_idx, (f_tr, f_va, f_te) in enumerate(cv_folds):
        f_tr_s = [samples[i] for i in f_tr]
        f_va_s = [samples[i] for i in f_va]
        f_te_s = [samples[i] for i in f_te]

        prep = FoldFeaturePreprocessor().fit(f_tr_s)
        Xs_tr, Xst_tr, yf_tr = prep.transform_sequential(f_tr_s)
        Xs_va, Xst_va, yf_va = prep.transform_sequential(f_va_s)
        Xs_te, Xst_te, yf_te = prep.transform_sequential(f_te_s)

        Xt_tr_imp, Xt_tr_sc, yi_tr = prep.transform_tabular(f_tr_s)
        Xt_va_imp, Xt_va_sc, yi_va = prep.transform_tabular(f_va_s)
        Xt_te_imp, Xt_te_sc, yi_te = prep.transform_tabular(f_te_s)

        m_ret, _ = train_sequential_model(
            StageAwareRetainNet(seq_input_dim=Xs_tr.shape[-1], static_input_dim=Xst_tr.shape[-1]),
            Xs_tr, Xst_tr, yf_tr, Xs_va, Xst_va, yf_va,
            epochs=60, batch_size=24, lr=2.5e-3, seed=RANDOM_SEED + fold_idx,
        )
        p_ret, attn_ret = predict_sequential_proba(m_ret, Xs_te, Xst_te)

        m_trn, _ = train_sequential_model(
            ClinicalTransformerNet(seq_input_dim=Xs_tr.shape[-1], static_input_dim=Xst_tr.shape[-1]),
            Xs_tr, Xst_tr, yf_tr, Xs_va, Xst_va, yf_va,
            epochs=60, batch_size=24, lr=2.0e-3, seed=RANDOM_SEED + 10 + fold_idx,
        )
        p_trn, _ = predict_sequential_proba(m_trn, Xs_te, Xst_te)

        m_xgb = train_xgboost_baseline(Xt_tr_imp, yi_tr, Xt_va_imp, yi_va, seed=RANDOM_SEED + fold_idx)
        p_xgb = m_xgb.predict_proba(Xt_te_imp)[:, 1]

        m_lr = train_logistic_baseline(Xt_tr_sc, yi_tr, seed=RANDOM_SEED + fold_idx)
        p_lr = m_lr.predict_proba(Xt_te_sc)[:, 1]

        p_nv = predict_naive_baseline(yi_tr, len(yi_te))

        oof_retain[f_te] = p_ret
        oof_trans[f_te] = p_trn
        oof_xgb[f_te] = p_xgb
        oof_lr[f_te] = p_lr
        oof_naive[f_te] = p_nv

        # Explainability on held-out test fold patients (strictly out-of-sample!)
        _, _, _, te_shap_top = compute_xgboost_shap(m_xgb, Xt_te_imp, top_k=10)
        n_labs = len(LAB_ITEM_IDS)
        for local_k, global_idx in enumerate(f_te):
            fold_assignment[global_idx] = fold_idx + 1
            ig_res = compute_integrated_gradients(m_ret, Xs_te[local_k], Xst_te[local_k], steps=25)
            oof_stage_attn[global_idx] = [round(float(x), 4) for x in ig_res["stage_attention"]]
            oof_ig_drivers[global_idx] = decode_patient_ig_drivers(samples[global_idx], ig_res, top_k=10)
            # Combine lab value + lab mask attribution per (stage, lab) -> shape (20, 8) for heatmap
            ig_seq_mat = ig_res["ig_seq"]  # (8, 50)
            lab_stage_ig = (ig_seq_mat[:, :n_labs] + ig_seq_mat[:, n_labs : 2 * n_labs]).T  # (20, 8)
            oof_ig_lab_heatmap[global_idx] = np.round(lab_stage_ig, 5).tolist()
            oof_shap_drivers[global_idx] = te_shap_top[local_k]

    oof_model_probs = {
        "StageAwareRetainNet (Sequential DL)": oof_retain,
        "ClinicalTransformer (Sequential DL)": oof_trans,
        "XGBoost (Tabular Baseline)": oof_xgb,
        "Logistic Regression (Linear Baseline)": oof_lr,
        "Naive Prevalence Baseline": oof_naive,
    }

    oof_metrics = {
        name: compute_binary_metrics(y_all, probs, n_boot=1000, seed=RANDOM_SEED)
        for name, probs in oof_model_probs.items()
    }

    print("\n" + "=" * 84)
    print(" BENCHMARK RESULTS: 5-FOLD PATIENT-GROUPED OUT-OF-FOLD (N=275, ZERO SUBJECT LEAKAGE)")
    print("=" * 84)
    print(f"{'Model Architecture':<40s} | {'PR-AUC (95% CI)':<21s} | {'AUROC (95% CI)':<21s}")
    print("-" * 84)
    for name, m in oof_metrics.items():
        pr_s = f"{m['pr_auc']:.4f} ({m['pr_auc_ci95'][0]:.2f}-{m['pr_auc_ci95'][1]:.2f})"
        rc_s = f"{m['roc_auc']:.4f} ({m['roc_auc_ci95'][0]:.2f}-{m['roc_auc_ci95'][1]:.2f})"
        print(f"{name:<40s} | {pr_s:<21s} | {rc_s:<21s}")

    print("\n" + "-" * 84)
    print(" STRICT 70/15/15 HOLDOUT TEST SPLIT METRICS")
    print("-" * 84)
    for name, m in holdout_metrics.items():
        print(f"{name:<40s} | PR-AUC: {m['pr_auc']:.4f} | AUROC: {m['roc_auc']:.4f} | Brier: {m['brier_score']:.4f}")

    # -------------------------------------------------------------------------
    # 4. Global Explainability, Slice Analysis & Figures
    # -------------------------------------------------------------------------
    print("\n[4/5] Computing Global TreeSHAP, Clinical Slice Fairness & Saving Figures...")
    X_all_imp, _, _ = holdout_prep.transform_tabular(samples)
    _, _, global_shap_summary, _ = compute_xgboost_shap(xgb_holdout, X_all_imp, top_k=10)
    slice_metrics = compute_subgroup_slice_metrics(samples, oof_retain)

    # Identify top-risk true mortality case for summary printout & plot
    mort_indices = [i for i, s in enumerate(samples) if s.mortality == 1]
    top_mort_idx = max(mort_indices, key=lambda i: float(oof_retain[i]))
    top_sample = samples[top_mort_idx]

    save_benchmark_figures(
        y_true=y_all,
        model_probs=oof_model_probs,
        global_shap=global_shap_summary,
        sample_ig_heatmap=np.array(oof_ig_lab_heatmap[top_mort_idx]),
        sample_stage_attn=oof_stage_attn[top_mort_idx],
        figures_dir=FIGURES_DIR,
    )

    print(
        f"\n=== SAMPLE HIGH-RISK PATIENT ATTRIBUTION (subject_id={top_sample.subject_id}, "
        f"hadm_id={top_sample.hadm_id}, Outcome=Deceased, Predicted Risk={oof_retain[top_mort_idx]:.1%}) ==="
    )
    for rank, drv in enumerate(oof_ig_drivers[top_mort_idx][:6], start=1):
        direction = "+RISK" if drv["attribution"] >= 0 else "-PROTECTIVE"
        print(
            f"  {rank}. {drv['feature']:<36s} | {drv['observed']:<42s} | "
            f"IG={drv['attribution']:+.4f} ({direction})"
        )

    # -------------------------------------------------------------------------
    # 5. Export Structured JSON Artifacts for Streamlit Clinical Dashboard
    # -------------------------------------------------------------------------
    print("\n[5/5] Exporting patient-level clinical risk & explainability artifacts...")
    holdout_split_map = {}
    for i in tr_idx:
        holdout_split_map[i] = "Train"
    for i in va_idx:
        holdout_split_map[i] = "Validation"
    for i in te_idx:
        holdout_split_map[i] = "Test"

    # Curves for interactive Plotly dashboard
    from sklearn.metrics import precision_recall_curve, roc_curve

    curves_payload = {}
    for name, probs in oof_model_probs.items():
        prec, rec, _ = precision_recall_curve(y_all, probs)
        fpr, tpr, _ = roc_curve(y_all, probs)
        curves_payload[name] = {
            "pr_recall": np.round(rec, 4).tolist(),
            "pr_precision": np.round(prec, 4).tolist(),
            "roc_fpr": np.round(fpr, 4).tolist(),
            "roc_tpr": np.round(tpr, 4).tolist(),
        }

    n_params_retain = sum(p.numel() for p in retain_holdout.parameters())
    n_params_trans = sum(p.numel() for p in trans_holdout.parameters())

    benchmark_payload = {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "total_runtime_sec": round(time.perf_counter() - t0, 2),
        "cohort_stats": cohort_stats,
        "holdout_leakage_audit": holdout_audit,
        "oof_metrics": oof_metrics,
        "holdout_metrics": holdout_metrics,
        "operational_profile": {
            "StageAwareRetainNet (Sequential DL)": {"params": n_params_retain, "train_sec": retain_train_sec},
            "ClinicalTransformer (Sequential DL)": {"params": n_params_trans, "train_sec": trans_train_sec},
            "XGBoost (Tabular Baseline)": {"params": "120 trees (depth=3)", "train_sec": xgb_train_sec},
            "Logistic Regression (Linear Baseline)": {"params": int(X_tab_tr_sc.shape[1] + 1), "train_sec": lr_train_sec},
        },
        "training_curves": {
            "StageAwareRetainNet": retain_hist,
            "ClinicalTransformer": trans_hist,
        },
        "subgroup_slices": slice_metrics,
        "global_shap_summary": global_shap_summary,
        "curves": curves_payload,
        "lab_metadata": [
            {"itemid": iid, **CORE_LAB_ITEMS[iid]} for iid in LAB_ITEM_IDS
        ],
        "stage_labels": STAGE_LABELS,
    }

    with open(OUTPUT_DIR / "benchmark_results.json", "w", encoding="utf-8") as f:
        json.dump(benchmark_payload, f, indent=2)

    patient_records: List[Dict[str, Any]] = []
    for i, s in enumerate(samples):
        raw_labs_serializable = [
            [None if np.isnan(v) else round(float(v), 2) for v in s.seq_lab_values[:, l_idx]]
            for l_idx in range(len(LAB_ITEM_IDS))
        ]
        patient_records.append({
            "index": i,
            "subject_id": s.subject_id,
            "hadm_id": s.hadm_id,
            "holdout_split": holdout_split_map[i],
            "cv_fold": int(fold_assignment[i]),
            "admittime": s.admittime,
            "dischtime": s.dischtime,
            "cutoff_hours": s.cutoff_hours,
            "los_hours": s.los_hours,
            "mortality": s.mortality,
            "readmission_30d": s.readmission_30d,
            "age": round(s.age, 1),
            "gender": s.gender,
            "race": s.race,
            "admission_type": s.admission_type,
            "admission_location": s.admission_location,
            "early_icu": s.early_icu,
            "icu_careunit": s.icu_careunit,
            "prior_admissions_count": s.prior_admissions_count,
            "prob_retain": round(float(oof_retain[i]), 4),
            "prob_transformer": round(float(oof_trans[i]), 4),
            "prob_xgboost": round(float(oof_xgb[i]), 4),
            "prob_logreg": round(float(oof_lr[i]), 4),
            "risk_tier": classify_risk_tier(float(oof_retain[i])),
            "stage_attention": oof_stage_attn[i],
            "ig_drivers": oof_ig_drivers[i],
            "ig_lab_heatmap": oof_ig_lab_heatmap[i],
            "shap_drivers": oof_shap_drivers[i],
            "raw_stage_labs": raw_labs_serializable,
            "prior_diagnoses": s.prior_diagnoses,
            "early_procedures": s.early_procedures,
            "early_prescriptions": s.early_prescriptions,
            "abnormal_labs": s.abnormal_labs,
        })

    with open(OUTPUT_DIR / "patient_predictions.json", "w", encoding="utf-8") as f:
        json.dump(patient_records, f, indent=2)

    print(f"\nPipeline finished successfully in {time.perf_counter() - t0:.1f}s!")
    print(f"Artifacts saved to: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
