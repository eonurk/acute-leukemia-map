"""Leave-one-cohort-out (LOCO) splits and the classifier used on panels.

Random k-fold lets batch leak train->test on multi-cohort data. LOCO holds out
an entire cohort so a panel only "passes" if it transfers across labs/protocols.
"""

from __future__ import annotations
import numpy as np
from sklearn.linear_model import LogisticRegression


def loco_folds(cohort: np.ndarray):
    """Yield (train_idx, test_idx, held_out_cohort_name)."""
    for c in np.unique(cohort):
        te = np.where(cohort == c)[0]
        tr = np.where(cohort != c)[0]
        yield tr, te, c


def onehot(Q: np.ndarray, n_levels: int) -> np.ndarray:
    """One-hot encode integer-coded quantized columns, preserving discrete info.

    A gene at b bits contributes n_levels indicator columns, so the classifier
    sees the full 2**b-level information rather than an imposed ordinal scale.
    """
    N, G = Q.shape
    out = np.zeros((N, G * n_levels), dtype=np.float32)
    cols = Q.astype(np.int64) + (np.arange(G) * n_levels)[None, :]
    rows = np.repeat(np.arange(N), G)
    out[rows, cols.ravel()] = 1.0
    return out


def fit_predict_panel(Qtr, ytr, Qte, n_levels, C=1.0):
    """Logistic regression on one-hot quantized panel; return test predictions."""
    Xtr = onehot(Qtr, n_levels)
    Xte = onehot(Qte, n_levels)
    clf = LogisticRegression(
        max_iter=300, C=C, class_weight="balanced", solver="lbfgs",
    )
    clf.fit(Xtr, ytr)
    return clf.predict(Xte)
