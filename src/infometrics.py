"""Information metrics and *honest* Bayes-error bounds.

This module deliberately does NOT compute a Fano floor from the classifier
confusion matrix. That construction (I(Yhat;Y) via DPI, then Fano) does not yield
a valid lower bound on the Bayes error of X: DPI gives a *lower* bound on I(X;Y),
whereas a Fano floor needs an *upper* bound on I(X;Y). Plugging a lower bound into
Fano produces a "floor" the optimal predictor on X can beat -> not a floor at all.

What we report instead is a valid sandwich:
  * upper bound on Bayes error  = measured held-out (LOCO) classifier error.
  * lower bound on Bayes error  = Cover-Hart 1-NN bracket, which needs no
    high-dimensional MI estimator.
  * I(Yhat;Y) from the confusion matrix is reported separately, and ONLY as a
    valid statement of *signal present*: the measurement carries >= this many
    bits about the label (a lower bound on I(X;Y) by DPI).
"""

from __future__ import annotations
import numpy as np


def entropy(labels) -> float:
    """Shannon entropy H(Y) in bits from a label vector."""
    _, counts = np.unique(labels, return_counts=True)
    p = counts / counts.sum()
    return float(-(p * np.log2(p)).sum())


def confusion_mi(y_true, y_pred) -> dict:
    """I(Yhat;Y) in bits from the confusion matrix (plug-in).

    Valid interpretation: lower bound on I(X;Y) by the data-processing
    inequality, since Yhat = g(X). We also return the plug-in bias scale so the
    reader knows how much to trust it (bias ~ (|Y|-1)(|Yhat|-1)/(2 N ln2)).
    """
    yt = np.asarray(y_true)
    yp = np.asarray(y_pred)
    classes = np.unique(np.concatenate([yt, yp]))
    idx = {c: i for i, c in enumerate(classes)}
    k = len(classes)
    C = np.zeros((k, k), dtype=float)
    for a, b in zip(yt, yp):
        C[idx[a], idx[b]] += 1
    N = C.sum()
    Pxy = C / N
    Px = Pxy.sum(axis=1, keepdims=True)
    Py = Pxy.sum(axis=0, keepdims=True)
    with np.errstate(divide="ignore", invalid="ignore"):
        terms = Pxy * np.log2(Pxy / (Px @ Py))
    mi = float(np.nansum(terms))
    bias = (k - 1) ** 2 / (2 * N * np.log(2))
    return dict(mi_bits=mi, plugin_bias_bits=bias, n=int(N), k=k)


def cover_hart_bounds(nn_error: float, n_classes: int) -> dict:
    """Cover-Hart 1-NN Bayes-error bracket.

    Asymptotically, for a 1-NN classifier with error rate R_NN:
        R_NN * L/(2(L-1)) <= ... actually the classic pair of bounds is
        R* <= R_NN <= R* (2 - L/(L-1) R*)      (L = n_classes)
    which gives:
        upper: R* <= R_NN                              (NN error bounds Bayes above)
        lower: R* >= (L-1)/L * (1 - sqrt(1 - (L/(L-1)) * R_NN))
    The lower bound is the useful one here: a genuine floor on Bayes error that
    needs no MI estimate. Returns both ends of the bracket on R*.
    """
    L = n_classes
    R_NN = float(nn_error)
    # invert R_NN <= R*(2 - L/(L-1) R*) for the lower bound on R*
    disc = 1.0 - (L / (L - 1.0)) * R_NN
    disc = max(disc, 0.0)
    lower = (L - 1.0) / L * (1.0 - np.sqrt(disc))
    return dict(bayes_lower=float(lower), bayes_upper=float(R_NN), n_classes=L)


def error_sandwich(clf_error: float, nn_error: float, n_classes: int) -> dict:
    """The reportable statement: Bayes error is bracketed.

    upper bound  = min(best classifier error, 1-NN error)
    lower bound  = Cover-Hart floor from 1-NN error
    """
    ch = cover_hart_bounds(nn_error, n_classes)
    return dict(
        bayes_lower=ch["bayes_lower"],
        bayes_upper=float(min(clf_error, nn_error)),
        clf_error=float(clf_error),
        nn_error=float(nn_error),
        n_classes=n_classes,
    )
