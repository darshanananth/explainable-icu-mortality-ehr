"""Strict patient-level (subject_id) cohort splitting & train-only feature preprocessing.

Guarantees:
  1. Zero patient overlap across Train / Val / Test splits (and across all 5 CV folds).
  2. Strict Featurization Ordering: all imputers, physiological reference scalers, and
     tabular feature normalizers are fit EXCLUSIVELY on the training split.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.model_selection import StratifiedGroupKFold, StratifiedShuffleSplit
from sklearn.preprocessing import StandardScaler

from src.config import (
    CORE_LAB_ITEMS,
    CRITICAL_DRUG_CLASSES,
    DRUG_CLASS_KEYS,
    LAB_ITEM_IDS,
    NUM_STAGES,
    RANDOM_SEED,
)
from src.data_loader import STATIC_FEATURE_NAMES, AdmissionSample


def split_cohort_by_patient(
    samples: Sequence[AdmissionSample],
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = RANDOM_SEED,
) -> Tuple[List[int], List[int], List[int], Dict[str, Any]]:
    """Stratified patient-level (subject_id) split into Train / Val / Test indices."""
    assert abs(train_ratio + val_ratio + test_ratio - 1.0) < 1e-6

    # Group admissions by subject_id and compute patient-level max mortality for stratification
    subj_to_indices: Dict[int, List[int]] = {}
    subj_to_label: Dict[int, int] = {}
    for idx, s in enumerate(samples):
        subj_to_indices.setdefault(s.subject_id, []).append(idx)
        subj_to_label[s.subject_id] = max(subj_to_label.get(s.subject_id, 0), s.mortality)

    unique_subjects = np.array(sorted(subj_to_indices.keys()))
    subj_labels = np.array([subj_to_label[sid] for sid in unique_subjects])

    # Step 1: Split unique patients into Train vs (Val + Test)
    holdout_ratio = val_ratio + test_ratio
    sss_outer = StratifiedShuffleSplit(n_splits=1, test_size=holdout_ratio, random_state=seed)
    train_s_idx, hold_s_idx = next(sss_outer.split(unique_subjects, subj_labels))

    train_subjs = set(unique_subjects[train_s_idx].tolist())
    hold_subjects = unique_subjects[hold_s_idx]
    hold_labels = subj_labels[hold_s_idx]

    # Step 2: Split holdout unique patients into Val vs Test
    rel_test_ratio = test_ratio / holdout_ratio
    sss_inner = StratifiedShuffleSplit(n_splits=1, test_size=rel_test_ratio, random_state=seed + 1)
    val_h_idx, test_h_idx = next(sss_inner.split(hold_subjects, hold_labels))

    val_subjs = set(hold_subjects[val_h_idx].tolist())
    test_subjs = set(hold_subjects[test_h_idx].tolist())

    # Automated Zero-Leakage Assertion Checks
    assert len(train_subjs & val_subjs) == 0, "LEAKAGE DETECTED: Train and Val share subject_ids!"
    assert len(train_subjs & test_subjs) == 0, "LEAKAGE DETECTED: Train and Test share subject_ids!"
    assert len(val_subjs & test_subjs) == 0, "LEAKAGE DETECTED: Val and Test share subject_ids!"
    assert len(train_subjs | val_subjs | test_subjs) == len(unique_subjects)

    train_idx = [i for i, s in enumerate(samples) if s.subject_id in train_subjs]
    val_idx = [i for i, s in enumerate(samples) if s.subject_id in val_subjs]
    test_idx = [i for i, s in enumerate(samples) if s.subject_id in test_subjs]

    audit_report = {
        "leakage_verified_zero": True,
        "train_val_subject_overlap": len(train_subjs & val_subjs),
        "train_test_subject_overlap": len(train_subjs & test_subjs),
        "val_test_subject_overlap": len(val_subjs & test_subjs),
        "splits": {
            "train": {
                "patients": len(train_subjs),
                "admissions": len(train_idx),
                "mortality_events": sum(samples[i].mortality for i in train_idx),
                "mortality_rate": float(np.mean([samples[i].mortality for i in train_idx])),
            },
            "val": {
                "patients": len(val_subjs),
                "admissions": len(val_idx),
                "mortality_events": sum(samples[i].mortality for i in val_idx),
                "mortality_rate": float(np.mean([samples[i].mortality for i in val_idx])),
            },
            "test": {
                "patients": len(test_subjs),
                "admissions": len(test_idx),
                "mortality_events": sum(samples[i].mortality for i in test_idx),
                "mortality_rate": float(np.mean([samples[i].mortality for i in test_idx])),
            },
        },
    }
    return train_idx, val_idx, test_idx, audit_report


def get_patient_grouped_cv_folds(
    samples: Sequence[AdmissionSample],
    n_splits: int = 5,
    seed: int = RANDOM_SEED,
) -> List[Tuple[List[int], List[int], List[int]]]:
    """Generate 5-fold StratifiedGroupKFold splits (train_idx, val_idx, test_idx) strictly grouped by subject_id."""
    groups = np.array([s.subject_id for s in samples])
    labels = np.array([s.mortality for s in samples])
    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)

    raw_folds = list(sgkf.split(np.zeros(len(samples)), labels, groups))
    folds: List[Tuple[List[int], List[int], List[int]]] = []
    for fold_i in range(n_splits):
        _, test_arr = raw_folds[fold_i]
        # Use next fold's test patients as validation patients so Train, Val, and Test are 100% disjoint by subject_id!
        _, val_arr = raw_folds[(fold_i + 1) % n_splits]
        test_set = set(test_arr.tolist())
        val_set = set(val_arr.tolist())
        train_idx = [i for i in range(len(samples)) if i not in test_set and i not in val_set]
        val_idx = sorted(val_set)
        test_idx = sorted(test_set)

        # Strict assertion on every fold
        tr_s = {samples[i].subject_id for i in train_idx}
        va_s = {samples[i].subject_id for i in val_idx}
        te_s = {samples[i].subject_id for i in test_idx}
        assert not (tr_s & va_s) and not (tr_s & te_s) and not (va_s & te_s)
        folds.append((train_idx, val_idx, test_idx))
    return folds


def get_tabular_feature_names() -> List[str]:
    names = list(STATIC_FEATURE_NAMES)
    for dk in DRUG_CLASS_KEYS:
        names.append(CRITICAL_DRUG_CLASSES[dk]["label"])
    names.append("Total Abnormal Lab Flags (<=48h)")
    for iid in LAB_ITEM_IDS:
        lname = CORE_LAB_ITEMS[iid]["name"]
        names.extend([
            f"{lname} — Last Value",
            f"{lname} — Max Physiological Deviation",
            f"{lname} — Temporal Trend (Last - First)",
            f"{lname} — Measured Indicator",
        ])
    return names


def get_sequential_channel_names() -> List[str]:
    names = [f"{CORE_LAB_ITEMS[iid]['name']} (Value)" for iid in LAB_ITEM_IDS]
    names += [f"{CORE_LAB_ITEMS[iid]['name']} (Measured Mask)" for iid in LAB_ITEM_IDS]
    names += [CRITICAL_DRUG_CLASSES[dk]["label"] for dk in DRUG_CLASS_KEYS]
    names += [
        "Stage ICD Procedures Count",
        "Stage Abnormal Lab Flags",
        "Stage Temporal Progression",
    ]
    return names


def _extract_raw_tabular_row(s: AdmissionSample) -> np.ndarray:
    """Extract raw (unimputed, unscaled) tabular summary vector for a single admission."""
    rx_any = (s.seq_rx_flags.sum(axis=0) > 0).astype(np.float32)
    total_abn = np.array([float(s.seq_aux[:, 1].sum())], dtype=np.float32)

    lab_feats = []
    for l_idx, iid in enumerate(LAB_ITEM_IDS):
        col = s.seq_lab_values[:, l_idx]
        valid = col[~np.isnan(col)]
        meta = CORE_LAB_ITEMS[iid]
        mid = 0.5 * (meta["low"] + meta["high"])
        half_span = max(1e-3, 0.5 * (meta["high"] - meta["low"]))

        if len(valid) > 0:
            last_v = float(valid[-1])
            first_v = float(valid[0])
            # Signed or unsigned worst z-like deviation from normal physiological range
            devs = np.abs(valid - mid) / half_span
            max_dev = float(np.max(devs))
            trend = float(last_v - first_v)
            measured = 1.0
        else:
            last_v = np.nan
            max_dev = 0.0
            trend = 0.0
            measured = 0.0
        lab_feats.extend([last_v, max_dev, trend, measured])

    return np.concatenate([s.static_vector, rx_any, total_abn, np.array(lab_feats, dtype=np.float32)], axis=0)


@dataclass
class FoldFeaturePreprocessor:
    """Fits imputation & scaling EXCLUSIVELY on training admissions; transforms train/val/test."""

    lab_medians_: np.ndarray = None
    lab_stds_: np.ndarray = None
    static_scaler_: StandardScaler = None
    tab_imputer_: SimpleImputer = None
    tab_scaler_: StandardScaler = None

    def fit(self, train_samples: Sequence[AdmissionSample]) -> "FoldFeaturePreprocessor":
        # 1. Sequential lab physiological reference midpoints + training-split dispersion (std)
        n_labs = len(LAB_ITEM_IDS)
        medians = np.zeros(n_labs, dtype=np.float32)
        stds = np.ones(n_labs, dtype=np.float32)
        for l_idx, iid in enumerate(LAB_ITEM_IDS):
            meta = CORE_LAB_ITEMS[iid]
            # Healthy physiological midpoint ensures x=0 represents normal baseline physiology for IG
            ref_mid = float(0.5 * (meta["low"] + meta["high"]))
            medians[l_idx] = ref_mid
            vals = []
            for s in train_samples:
                v = s.seq_lab_values[:, l_idx]
                vals.extend(v[~np.isnan(v)].tolist())
            if vals:
                # RMS deviation around physiological reference midpoint fit strictly on training split
                rms = float(np.sqrt(np.mean((np.array(vals, dtype=np.float32) - ref_mid) ** 2)))
                stds[l_idx] = rms if rms > 1e-4 else 1.0
            else:
                stds[l_idx] = max(1.0, 0.5 * (meta["high"] - meta["low"]))
        self.lab_medians_ = medians
        self.lab_stds_ = stds

        # 2. Static feature scaler fit strictly on training admissions
        X_static_tr = np.stack([s.static_vector for s in train_samples], axis=0)
        self.static_scaler_ = StandardScaler().fit(X_static_tr)

        # 3. Tabular imputer & scaler fit strictly on training admissions
        X_tab_raw_tr = np.stack([_extract_raw_tabular_row(s) for s in train_samples], axis=0)
        self.tab_imputer_ = SimpleImputer(strategy="median").fit(X_tab_raw_tr)
        X_tab_imp_tr = self.tab_imputer_.transform(X_tab_raw_tr)
        self.tab_scaler_ = StandardScaler().fit(X_tab_imp_tr)
        return self

    def transform_sequential(self, subset: Sequence[AdmissionSample]) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return (X_seq [N, 8, D_seq], X_static [N, D_static], y [N]) with causal forward-fill + train-median fallback."""
        N = len(subset)
        n_labs = len(LAB_ITEM_IDS)
        seq_dim = 2 * n_labs + len(DRUG_CLASS_KEYS) + 3
        X_seq = np.zeros((N, NUM_STAGES, seq_dim), dtype=np.float32)
        X_static_raw = np.stack([s.static_vector for s in subset], axis=0)
        X_static = self.static_scaler_.transform(X_static_raw).astype(np.float32)
        y = np.array([s.mortality for s in subset], dtype=np.float32)

        for i, s in enumerate(subset):
            # Causal forward-fill across the 8 stages; fallback to train-split physiological median
            filled_labs = np.zeros((NUM_STAGES, n_labs), dtype=np.float32)
            for l_idx in range(n_labs):
                last_seen = self.lab_medians_[l_idx]
                for st in range(NUM_STAGES):
                    raw_v = s.seq_lab_values[st, l_idx]
                    if not np.isnan(raw_v):
                        last_seen = raw_v
                    filled_labs[st, l_idx] = (last_seen - self.lab_medians_[l_idx]) / self.lab_stds_[l_idx]

            filled_labs = np.clip(filled_labs, -6.0, 6.0)
            aux_scaled = s.seq_aux.copy()
            aux_scaled[:, 0] = np.log1p(aux_scaled[:, 0])
            aux_scaled[:, 1] = np.log1p(aux_scaled[:, 1])

            X_seq[i] = np.concatenate(
                [filled_labs, s.seq_lab_masks, s.seq_rx_flags, aux_scaled],
                axis=-1,
            )
        return X_seq, X_static, y

    def transform_tabular(self, subset: Sequence[AdmissionSample]) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return (X_tab_imputed_unscaled, X_tab_scaled, y) for tree & linear tabular models."""
        X_raw = np.stack([_extract_raw_tabular_row(s) for s in subset], axis=0)
        X_imp = self.tab_imputer_.transform(X_raw).astype(np.float32)
        X_scaled = np.clip(self.tab_scaler_.transform(X_imp).astype(np.float32), -8.0, 8.0)
        y = np.array([s.mortality for s in subset], dtype=np.int32)
        return X_imp, X_scaled, y
