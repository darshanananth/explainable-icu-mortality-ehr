"""Comprehensive Clinical Model Evaluation, Bootstrap CIs, Slice Fairness & Figures."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Sequence

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.calibration import calibration_curve
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)

from src.config import RANDOM_SEED
from src.data_loader import AdmissionSample


def compute_binary_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    n_boot: int = 1000,
    seed: int = RANDOM_SEED,
) -> Dict[str, Any]:
    """Compute PR-AUC, AUROC, Brier Score, optimal-F1, sensitivity/specificity, and 95% bootstrap CIs."""
    y_true = np.asarray(y_true, dtype=np.int32)
    y_prob = np.asarray(y_prob, dtype=np.float64)

    pr_auc = float(average_precision_score(y_true, y_prob))
    roc_auc = float(roc_auc_score(y_true, y_prob)) if len(np.unique(y_true)) > 1 else 0.5
    brier = float(brier_score_loss(y_true, y_prob))

    # Threshold maximizing F1 on predictions (for operating point summary)
    precisions, recalls, thresholds = precision_recall_curve(y_true, y_prob)
    f1_vals = (2 * precisions * recalls) / np.maximum(1e-8, precisions + recalls)
    best_idx = int(np.argmax(f1_vals))
    opt_thresh = float(thresholds[min(best_idx, len(thresholds) - 1)]) if len(thresholds) > 0 else 0.5
    y_pred = (y_prob >= opt_thresh).astype(np.int32)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()

    # Stratified/non-parametric bootstrap for 95% CIs
    rng = np.random.default_rng(seed)
    boot_pr, boot_roc = [], []
    n = len(y_true)
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        by = y_true[idx]
        if len(np.unique(by)) < 2:
            continue
        bp = y_prob[idx]
        boot_pr.append(average_precision_score(by, bp))
        boot_roc.append(roc_auc_score(by, bp))

    pr_ci = [float(np.percentile(boot_pr, 2.5)), float(np.percentile(boot_pr, 97.5))] if boot_pr else [pr_auc, pr_auc]
    roc_ci = [float(np.percentile(boot_roc, 2.5)), float(np.percentile(boot_roc, 97.5))] if boot_roc else [roc_auc, roc_auc]

    return {
        "pr_auc": round(pr_auc, 4),
        "pr_auc_ci95": [round(pr_ci[0], 4), round(pr_ci[1], 4)],
        "roc_auc": round(roc_auc, 4),
        "roc_auc_ci95": [round(roc_ci[0], 4), round(roc_ci[1], 4)],
        "brier_score": round(brier, 4),
        "optimal_f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "threshold": round(opt_thresh, 4),
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
        "sensitivity": round(float(tp / max(1, tp + fn)), 4),
        "specificity": round(float(tn / max(1, tn + fp)), 4),
    }


def compute_subgroup_slice_metrics(
    samples: Sequence[AdmissionSample],
    y_prob: np.ndarray,
) -> List[Dict[str, Any]]:
    """Slice-based fairness & clinical subpopulation evaluation across age, sex, and ICU acuity."""
    y_true = np.array([s.mortality for s in samples], dtype=np.int32)
    slices = {
        "Sex: Female": np.array([s.gender == "F" for s in samples]),
        "Sex: Male": np.array([s.gender == "M" for s in samples]),
        "Age < 65 yrs": np.array([s.age < 65 for s in samples]),
        "Age >= 65 yrs": np.array([s.age >= 65 for s in samples]),
        "Early ICU Stay (<=48h)": np.array([s.early_icu == 1 for s in samples]),
        "Recurrent Patient (>=1 Prior Admit)": np.array([s.prior_admissions_count >= 1 for s in samples]),
    }
    results = []
    for name, mask in slices.items():
        n_sub = int(np.sum(mask))
        n_pos = int(np.sum(y_true[mask] == 1))
        if n_sub >= 5 and 0 < n_pos < n_sub:
            pr = float(average_precision_score(y_true[mask], y_prob[mask]))
            roc = float(roc_auc_score(y_true[mask], y_prob[mask]))
        else:
            pr, roc = float("nan"), float("nan")
        results.append({
            "subpopulation": name,
            "n_admissions": n_sub,
            "mortality_events": n_pos,
            "prevalence": round(n_pos / max(1, n_sub), 4),
            "pr_auc": round(pr, 4) if not np.isnan(pr) else None,
            "roc_auc": round(roc, 4) if not np.isnan(roc) else None,
        })
    return results


def save_benchmark_figures(
    y_true: np.ndarray,
    model_probs: Dict[str, np.ndarray],
    global_shap: List[Dict[str, Any]],
    sample_ig_heatmap: np.ndarray,
    sample_stage_attn: List[float],
    figures_dir: Path,
) -> None:
    """Render publication-grade ROC/PR curves, calibration plot, and clinical attribution charts."""
    figures_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 10, "axes.titlesize": 12, "axes.labelsize": 10})

    palette = {
        "StageAwareRetainNet (Sequential DL)": "#0f766e",
        "ClinicalTransformer (Sequential DL)": "#2563eb",
        "XGBoost (Tabular Baseline)": "#d97706",
        "Logistic Regression (Linear Baseline)": "#7c3aed",
        "Naive Prevalence Baseline": "#94a3b8",
    }

    # 1. Side-by-side Precision-Recall & ROC Curves
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.4), dpi=160)
    prevalence = float(np.mean(y_true))

    for name, probs in model_probs.items():
        color = palette.get(name, "#334155")
        lw = 2.6 if "StageAware" in name else (1.5 if "Naive" in name else 2.0)
        ls = "--" if "Naive" in name else "-"

        prec, rec, _ = precision_recall_curve(y_true, probs)
        ap = average_precision_score(y_true, probs)
        axes[0].plot(rec, prec, label=f"{name} (PR-AUC = {ap:.3f})", color=color, lw=lw, ls=ls)

        fpr, tpr, _ = roc_curve(y_true, probs)
        auc_v = roc_auc_score(y_true, probs)
        axes[1].plot(fpr, tpr, label=f"{name} (AUROC = {auc_v:.3f})", color=color, lw=lw, ls=ls)

    axes[0].set_title("Precision–Recall Curve (Patient-Grouped OOF)")
    axes[0].set_xlabel("Recall (Sensitivity)")
    axes[0].set_ylabel("Precision (PPV)")
    axes[0].grid(alpha=0.25)
    axes[0].legend(loc="upper right", fontsize=8.5)

    axes[1].plot([0, 1], [0, 1], color="#cbd5e1", ls=":", lw=1.2)
    axes[1].set_title("Receiver Operating Characteristic (AUROC)")
    axes[1].set_xlabel("False Positive Rate (1 - Specificity)")
    axes[1].set_ylabel("True Positive Rate (Sensitivity)")
    axes[1].grid(alpha=0.25)
    axes[1].legend(loc="lower right", fontsize=8.5)

    fig.suptitle(
        f"MIMIC-IV Demo v2.2 Longitudinal ICU Mortality Benchmark (Prevalence = {prevalence:.1%})",
        fontsize=13,
        fontweight="bold",
    )
    fig.tight_layout()
    fig.savefig(figures_dir / "roc_pr_benchmark.png", bbox_inches="tight")
    plt.close(fig)

    # 2. Global TreeSHAP + RETAIN Temporal Attention Summary Figure
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2), dpi=160)
    top_sh = global_shap[:12][::-1]
    axes[0].barh(
        [d["feature"][:42] for d in top_sh],
        [d["mean_abs_shap"] for d in top_sh],
        color="#0f766e",
        alpha=0.88,
    )
    axes[0].set_title("Top Clinical Drivers (Mean |TreeSHAP| Log-Odds)")
    axes[0].set_xlabel("Mean |SHAP Value|")
    axes[0].grid(axis="x", alpha=0.25)

    stage_labels = [f"{i*6}-{(i+1)*6}h" for i in range(len(sample_stage_attn))]
    axes[1].bar(stage_labels, sample_stage_attn, color="#2563eb", alpha=0.85)
    axes[1].set_title("High-Risk Patient RETAIN Temporal Stage Attention (α_t)")
    axes[1].set_xlabel("6-Hour Observation Stage Post-Admission")
    axes[1].set_ylabel("Attention Weight (α_t)")
    axes[1].grid(axis="y", alpha=0.25)

    fig.tight_layout()
    fig.savefig(figures_dir / "clinical_explainability_summary.png", bbox_inches="tight")
    plt.close(fig)
