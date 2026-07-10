"""Better approximations to 'maximize joint I(genes; Y)' than plain mRMR.

You cannot estimate the joint MI I(X_S;Y) for |S|>~3 (curse of dimensionality), so
every practical method is a low-order approximation of it. Ranked by how well they
approximate the true joint objective:

  mRMR  : relevance - mean pairwise redundancy I(g;s)      (class-BLIND redundancy)
  JMI   : sum_{s in S} I({g,s} ; Y)                        (class-AWARE joint pairs)
  CMIM  : min_{s in S} I(g ; Y | s)                        (conditional complementarity)

All are greedy forward selection with an O(pool) running update per step, so they
cost about the same as mRMR. Features are quantized (discrete); MI is histogram-based.
"""
from __future__ import annotations
import numpy as np
from featsel import mutual_info_all


def _hist3(a, s, y, La, Ls, K):
    idx = (a.astype(np.int64) * Ls + s.astype(np.int64)) * K + y.astype(np.int64)
    return np.bincount(idx, minlength=La * Ls * K).reshape(La, Ls, K).astype(float)


def jmi_pair(a, s, y, La, Ls, K):
    """I({a,s}; Y) in bits: treat (a,s) as one joint variable vs Y."""
    p = _hist3(a, s, y, La, Ls, K); p /= p.sum()
    p_as = p.sum(axis=2); p_y = p.sum(axis=(0, 1))
    den = p_as[:, :, None] * p_y[None, None, :]
    with np.errstate(divide="ignore", invalid="ignore"):
        t = p * np.log2(p / den)
    return float(np.nansum(t))


def cmi(a, s, y, La, Ls, K):
    """I(a; Y | s) in bits."""
    p = _hist3(a, s, y, La, Ls, K); p /= p.sum()
    p_s = p.sum(axis=(0, 2)); p_as = p.sum(axis=2); p_sy = p.sum(axis=0)
    num = p * p_s[None, :, None]
    den = p_as[:, :, None] * p_sy[None, :, :]
    with np.errstate(divide="ignore", invalid="ignore"):
        t = p * np.log2(num / den)
    return float(np.nansum(t))


def forward_select(Q, y, n_levels, criterion="jmi", n_select=25, pool_size=600,
                   relevance=None):
    """Greedy forward selection under a class-aware criterion. Returns gene indices."""
    if relevance is None:
        relevance = mutual_info_all(Q, y, n_levels)
    pool = np.argsort(relevance)[::-1][:pool_size]
    Qp = Q[:, pool]
    relp = relevance[pool]
    L, K = n_levels, len(np.unique(y))
    n_select = min(n_select, len(pool))

    selected = [int(np.argmax(relp))]
    if criterion == "jmi":
        acc = np.zeros(len(pool))          # running SUM of jmi_pair
    elif criterion == "cmim":
        acc = np.full(len(pool), np.inf)   # running MIN of cmi
    else:
        raise ValueError(criterion)

    for _ in range(1, n_select):
        last = Qp[:, selected[-1]]
        for r in range(len(pool)):
            if r in selected:
                continue
            if criterion == "jmi":
                acc[r] += jmi_pair(Qp[:, r], last, y, L, L, K)
            else:  # cmim: complementary info given the newly added feature
                acc[r] = min(acc[r], cmi(Qp[:, r], last, y, L, L, K))
        score = acc.copy()
        score[selected] = -np.inf
        selected.append(int(np.argmax(score)))
    return pool[selected]
