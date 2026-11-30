"""Clinical Explainability Engine: Integrated Gradients, RETAIN Attention & TreeSHAP.

Provides multi-method, clinician-readable attributions for high-risk ICU mortality alerts:
  1. Exact Riemann-Sum Integrated Gradients (Sundararajan et al., ICML 2017) on
     StageAwareRetainNet across all (8 temporal stages x 50 clinical channels) AND
     19 historical comorbidity / admission context features.
  2. Reverse-Time Temporal Stage Attention (alpha_1 .. alpha_8) localizing the exact
     6-hour clinical window of peak physiological instability.
  3. Exact TreeSHAP (Lundberg & Lee, NeurIPS 2017) on XGBoost tabular clinical features.
"""

from __future__ import annotations

from typing import Any, Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import xgboost as xgb

from src.config import (
    CORE_LAB_ITEMS,
    CRITICAL_DRUG_CLASSES,
    DRUG_CLASS_KEYS,
    LAB_ITEM_IDS,
    NUM_STAGES,
    STAGE_BIN_HOURS,
)
from src.data_loader import STATIC_FEATURE_NAMES, AdmissionSample
from src.split import get_sequential_channel_names, get_tabular_feature_names


STAGE_LABELS = [
    f"{int(i * STAGE_BIN_HOURS)}–{int((i + 1) * STAGE_BIN_HOURS)}h"
    for i in range(NUM_STAGES)
]


def compute_integrated_gradients(
    model: nn.Module,
    x_seq_single: np.ndarray,
    x_static_single: np.ndarray,
    steps: int = 50,
) -> Dict[str, Any]:
    """Compute Integrated Gradients + Temporal Attention for one patient admission.

    Baseline x^(0) = 0 corresponds to training-split physiological median labs,
    zero critical medication orders, and average static baseline.
    """
    model.eval()
    x_seq_t = torch.tensor(x_seq_single[None, ...], dtype=torch.float32)    # (1, T, D_seq)
    x_stat_t = torch.tensor(x_static_single[None, ...], dtype=torch.float32)  # (1, D_stat)

    base_seq = torch.zeros_like(x_seq_t)
    base_stat = torch.zeros_like(x_stat_t)

    # Interpolated path alphas in (0, 1]
    alphas = torch.linspace(1.0 / steps, 1.0, steps, dtype=torch.float32)
    path_seq = base_seq + alphas.view(-1, 1, 1) * (x_seq_t - base_seq)
    path_stat = base_stat + alphas.view(-1, 1) * (x_stat_t - base_stat)
    path_seq.requires_grad_(True)
    path_stat.requires_grad_(True)

    logits = model(path_seq, path_stat)
    probs_sum = torch.sigmoid(logits).sum()
    grads_seq, grads_stat = torch.autograd.grad(probs_sum, (path_seq, path_stat))

    avg_grad_seq = grads_seq.mean(dim=0, keepdim=True)
    avg_grad_stat = grads_stat.mean(dim=0, keepdim=True)

    ig_seq = ((x_seq_t - base_seq) * avg_grad_seq).squeeze(0).detach().cpu().numpy()   # (T, D_seq)
    ig_stat = ((x_stat_t - base_stat) * avg_grad_stat).squeeze(0).detach().cpu().numpy()  # (D_stat,)

    with torch.no_grad():
        base_prob = float(torch.sigmoid(model(base_seq, base_stat)).item())
        if hasattr(model, "forward_with_attention"):
            out = model.forward_with_attention(x_seq_t, x_stat_t)
            pred_prob = float(torch.sigmoid(out[0]).item())
            stage_attn = out[1].squeeze(0).cpu().numpy()
        else:
            pred_prob = float(torch.sigmoid(model(x_seq_t, x_stat_t)).item())
            stage_attn = np.full(NUM_STAGES, 1.0 / NUM_STAGES, dtype=np.float32)

    # Completeness check: sum(IG) ~= F(x) - F(baseline)
    total_ig = float(np.sum(ig_seq) + np.sum(ig_stat))
    delta_prob = pred_prob - base_prob

    return {
        "pred_prob": pred_prob,
        "baseline_prob": base_prob,
        "completeness_delta": round(abs(total_ig - delta_prob), 5),
        "stage_attention": stage_attn.tolist(),
        "ig_seq": ig_seq,     # (8, 50)
        "ig_stat": ig_stat,   # (19,)
    }


def decode_patient_ig_drivers(
    sample: AdmissionSample,
    ig_result: Dict[str, Any],
    top_k: int = 10,
) -> List[Dict[str, Any]]:
    """Aggregate spatiotemporal Integrated Gradients into human-readable clinical drivers."""
    ig_seq: np.ndarray = ig_result["ig_seq"]
    ig_stat: np.ndarray = ig_result["ig_stat"]

    drivers: List[Dict[str, Any]] = []
    n_labs = len(LAB_ITEM_IDS)

    # 1. Aggregate each lab's value + measurement-mask attribution across the 8 stages
    for l_idx, iid in enumerate(LAB_ITEM_IDS):
        meta = CORE_LAB_ITEMS[iid]
        val_ig_per_stage = ig_seq[:, l_idx]
        mask_ig_per_stage = ig_seq[:, n_labs + l_idx]
        combined_stage_ig = val_ig_per_stage + mask_ig_per_stage
        net_ig = float(np.sum(combined_stage_ig))
        peak_stage = int(np.argmax(np.abs(combined_stage_ig)))

        raw_col = sample.seq_lab_values[:, l_idx]
        valid = raw_col[~np.isnan(raw_col)]
        if len(valid) > 0:
            peak_raw = raw_col[peak_stage] if not np.isnan(raw_col[peak_stage]) else valid[-1]
            obs_str = f"{peak_raw:.2f} {meta['unit']} (Ref {meta['low']}–{meta['high']}, peak @ {STAGE_LABELS[peak_stage]})"
        else:
            obs_str = f"Not ordered within 48h (Ref {meta['low']}–{meta['high']})"

        drivers.append({
            "feature": f"Lab: {meta['name']}",
            "category": meta["domain"],
            "observed": obs_str,
            "attribution": net_ig,
            "abs_attribution": abs(net_ig),
            "peak_window": STAGE_LABELS[peak_stage],
        })

    # 2. Aggregate each medication class attribution across stages
    rx_offset = 2 * n_labs
    for d_idx, dk in enumerate(DRUG_CLASS_KEYS):
        stage_ig = ig_seq[:, rx_offset + d_idx]
        net_ig = float(np.sum(stage_ig))
        peak_stage = int(np.argmax(np.abs(stage_ig)))
        active = bool(np.sum(sample.seq_rx_flags[:, d_idx]) > 0)
        drivers.append({
            "feature": f"Rx: {CRITICAL_DRUG_CLASSES[dk]['label'].split(' (')[0]}",
            "category": "Medications",
            "observed": f"Ordered in {STAGE_LABELS[peak_stage]}" if active else "Not prescribed",
            "attribution": net_ig,
            "abs_attribution": abs(net_ig),
            "peak_window": STAGE_LABELS[peak_stage],
        })

    # 3. Auxiliary sequential channels (procedures & abnormal flags)
    aux_offset = rx_offset + len(DRUG_CLASS_KEYS)
    proc_ig = float(np.sum(ig_seq[:, aux_offset]))
    abn_ig = float(np.sum(ig_seq[:, aux_offset + 1]))
    drivers.append({
        "feature": "Early ICD Procedures Burden",
        "category": "Procedures",
        "observed": f"{int(np.sum(sample.seq_aux[:, 0]))} early procedure(s)",
        "attribution": proc_ig,
        "abs_attribution": abs(proc_ig),
        "peak_window": "0–48h",
    })
    drivers.append({
        "feature": "Cumulative Abnormal Lab Alerts",
        "category": "Acuity",
        "observed": f"{int(np.sum(sample.seq_aux[:, 1]))} abnormal flags",
        "attribution": abn_ig,
        "abs_attribution": abs(abn_ig),
        "peak_window": "0–48h",
    })

    # 4. Static & longitudinal ICD comorbidity attributions
    for s_idx, s_name in enumerate(STATIC_FEATURE_NAMES):
        val = float(sample.static_vector[s_idx])
        att = float(ig_stat[s_idx])
        cat = "Prior ICD History" if "Prior " in s_name else "Demographics & Triage"
        if val in (0.0, 1.0) and ("Prior " in s_name or "Admission" in s_name or "Transfer" in s_name or "Sex" in s_name):
            obs = "Present (Yes)" if val == 1.0 else "Absent (No)"
        else:
            obs = f"{val:.1f}"
        drivers.append({
            "feature": s_name,
            "category": cat,
            "observed": obs,
            "attribution": att,
            "abs_attribution": abs(att),
            "peak_window": "Baseline / Prior EHR",
        })

    drivers.sort(key=lambda d: d["abs_attribution"], reverse=True)
    return drivers[:top_k]


def compute_xgboost_shap(
    xgb_model: Any,
    X_tab_imp: np.ndarray,
    top_k: int = 12,
) -> Tuple[np.ndarray, float, List[Dict[str, Any]], List[List[Dict[str, Any]]]]:
    """Compute exact native C++ TreeSHAP global importances and per-admission waterfall drivers."""
    booster = xgb_model.get_booster()
    dmat = xgb.DMatrix(X_tab_imp)
    # pred_contribs=True returns exact TreeSHAP values of shape (N, n_features + 1), last col = bias
    contribs = booster.predict(dmat, pred_contribs=True)
    shap_vals = contribs[:, :-1]
    base_val = float(contribs[0, -1]) if len(contribs) > 0 else 0.0

    feat_names = get_tabular_feature_names()
    mean_abs = np.mean(np.abs(shap_vals), axis=0)
    top_global_idx = np.argsort(mean_abs)[::-1][:15]
    global_summary = [
        {"feature": feat_names[j], "mean_abs_shap": round(float(mean_abs[j]), 4)}
        for j in top_global_idx
    ]

    per_sample_top: List[List[Dict[str, Any]]] = []
    for i in range(X_tab_imp.shape[0]):
        row_sv = shap_vals[i]
        idx_sorted = np.argsort(np.abs(row_sv))[::-1][:top_k]
        sample_list = []
        for j in idx_sorted:
            sample_list.append({
                "feature": feat_names[j],
                "value": round(float(X_tab_imp[i, j]), 3),
                "shap_log_odds": round(float(row_sv[j]), 4),
            })
        per_sample_top.append(sample_list)

    return shap_vals, base_val, global_summary, per_sample_top
