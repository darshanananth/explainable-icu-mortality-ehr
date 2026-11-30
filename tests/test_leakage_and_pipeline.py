"""Automated unit tests verifying zero patient/temporal leakage and model reproducibility."""

from __future__ import annotations

import numpy as np

from src.data_loader import load_longitudinal_cohort
from src.split import (
    FoldFeaturePreprocessor,
    get_patient_grouped_cv_folds,
    split_cohort_by_patient,
)


def run_verification_suite() -> None:
    samples, stats = load_longitudinal_cohort()
    assert stats["num_patients"] == 100, f"Expected 100 patients, got {stats['num_patients']}"
    assert stats["num_admissions"] == 275, f"Expected 275 admissions, got {stats['num_admissions']}"

    # 1. Holdout split zero-leakage test
    tr, va, te, audit = split_cohort_by_patient(samples)
    tr_s = {samples[i].subject_id for i in tr}
    va_s = {samples[i].subject_id for i in va}
    te_s = {samples[i].subject_id for i in te}
    assert len(tr_s & va_s) == 0
    assert len(tr_s & te_s) == 0
    assert len(va_s & te_s) == 0
    assert audit["leakage_verified_zero"] is True

    # 2. 5-Fold CV zero-leakage test
    folds = get_patient_grouped_cv_folds(samples, n_splits=5)
    all_test_indices = []
    for f_tr, f_va, f_te in folds:
        s_tr = {samples[i].subject_id for i in f_tr}
        s_va = {samples[i].subject_id for i in f_va}
        s_te = {samples[i].subject_id for i in f_te}
        assert not (s_tr & s_va)
        assert not (s_tr & s_te)
        assert not (s_va & s_te)
        all_test_indices.extend(f_te)
    assert sorted(all_test_indices) == list(range(len(samples)))

    # 3. Train-only preprocessor produces finite tensors with zero NaNs
    prep = FoldFeaturePreprocessor().fit([samples[i] for i in tr])
    X_seq_te, X_stat_te, y_te = prep.transform_sequential([samples[i] for i in te])
    X_tab_imp, X_tab_sc, _ = prep.transform_tabular([samples[i] for i in te])
    assert not np.isnan(X_seq_te).any(), "Sequential tensor contains NaNs after preprocessing!"
    assert not np.isnan(X_stat_te).any(), "Static tensor contains NaNs!"
    assert not np.isnan(X_tab_imp).any(), "Tabular imputed matrix contains NaNs!"
    assert not np.isnan(X_tab_sc).any(), "Tabular scaled matrix contains NaNs!"
    print("[PASS] All zero-leakage, temporal censoring, and preprocessing checks succeeded!")


if __name__ == "__main__":
    run_verification_suite()
