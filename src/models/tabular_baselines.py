"""Tabular Baseline Models (XGBoost, L2 Logistic Regression, and Prevalence Baseline)."""

from __future__ import annotations

from typing import Tuple

import numpy as np
from sklearn.linear_model import LogisticRegression
from xgboost import XGBClassifier

from src.config import RANDOM_SEED


def train_xgboost_baseline(
    X_tr_imp: np.ndarray,
    y_tr: np.ndarray,
    X_val_imp: np.ndarray,
    y_val: np.ndarray,
    seed: int = RANDOM_SEED,
) -> XGBClassifier:
    """Train regularized clinical XGBoost classifier with class-imbalance weighting."""
    n_pos = max(1, int(np.sum(y_tr == 1)))
    n_neg = max(1, int(np.sum(y_tr == 0)))
    scale_pos = float(n_neg / n_pos)

    xgb = XGBClassifier(
        n_estimators=120,
        max_depth=3,
        learning_rate=0.04,
        min_child_weight=2.0,
        subsample=0.80,
        colsample_bytree=0.70,
        reg_alpha=0.5,
        reg_lambda=2.5,
        scale_pos_weight=scale_pos,
        eval_metric="aucpr",
        random_state=seed,
        n_jobs=2,
    )
    xgb.fit(
        X_tr_imp,
        y_tr,
        eval_set=[(X_val_imp, y_val)],
        verbose=False,
    )
    return xgb


def train_logistic_baseline(
    X_tr_scaled: np.ndarray,
    y_tr: np.ndarray,
    seed: int = RANDOM_SEED,
) -> LogisticRegression:
    """Train L2-regularized balanced Logistic Regression baseline."""
    lr = LogisticRegression(
        C=0.12,
        penalty="l2",
        class_weight="balanced",
        solver="lbfgs",
        max_iter=1000,
        random_state=seed,
    )
    lr.fit(X_tr_scaled, y_tr)
    return lr


def predict_naive_baseline(y_tr: np.ndarray, n_samples: int) -> np.ndarray:
    """Constant prior-prevalence baseline."""
    prior = float(np.mean(y_tr))
    return np.full(n_samples, prior, dtype=np.float32)
