"""Feature selection: MI relevance + mRMR greedy ordering, on quantized genes.

Everything here operates on TRAIN-fold quantized data only. The output is an
ordered list of gene indices; prefixes of that list define the panels swept in
the frontier. Selection never touches the held-out cohort.

Relevance  : I(gene_b ; Y)                              (want high)
Redundancy : mean_{s in selected} I(gene_b ; s_b)       (want low)
mRMR score : relevance - beta * redundancy
"""

from __future__ import annotations
import numpy as np


def mutual_info_all(Q: np.ndarray, y: np.ndarray, n_levels: int) -> np.ndarray:
    """I(gene_b ; Y) in bits for every gene column of Q. Vectorized.

    Q : (n_samples, n_genes) int, values in [0, n_levels).
    y : (n_samples,) integer-encoded labels.
    """
    N, G = Q.shape
    classes = np.unique(y)
    K = len(classes)
    L = n_levels
    # joint counts J[l, k, g]
    J = np.zeros((L, K, G), dtype=np.float64)
    for ki, k in enumerate(classes):
        sub = Q[y == k]  # (n_k, G)
        for l in range(L):
            J[l, ki] = (sub == l).sum(axis=0)
    Pjk = J / N                         # p(level, class, gene)
    Pl = Pjk.sum(axis=1)                # (L, G) p(level | gene marginal)
    Pk = (Pjk.sum(axis=(0, 2)))         # (K,) class marginal (same across genes)
    Pk = Pk / Pk.sum()
    denom = Pl[:, None, :] * Pk[None, :, None]  # (L,K,G)
    with np.errstate(divide="ignore", invalid="ignore"):
        terms = Pjk * np.log2(Pjk / denom)
    mi = np.nansum(terms, axis=(0, 1))  # (G,)
    return mi


def _pair_mi(a: np.ndarray, b: np.ndarray, La: int, Lb: int) -> float:
    """I(a;b) in bits for two integer-encoded columns."""
    N = a.shape[0]
    idx = a.astype(np.int64) * Lb + b.astype(np.int64)
    joint = np.bincount(idx, minlength=La * Lb).reshape(La, Lb) / N
    pa = joint.sum(1, keepdims=True)
    pb = joint.sum(0, keepdims=True)
    with np.errstate(divide="ignore", invalid="ignore"):
        t = joint * np.log2(joint / (pa @ pb))
    return float(np.nansum(t))


def mrmr_order(Q: np.ndarray, y: np.ndarray, n_levels: int,
               n_select: int = 80, pool_size: int = 800,
               beta: float = 1.0, relevance: np.ndarray | None = None):
    """Return ordered gene indices (most informative first) via greedy mRMR.

    To stay fast over ~42k genes we first prefilter to `pool_size` genes by
    univariate relevance, then run greedy mRMR inside that pool.
    """
    if relevance is None:
        relevance = mutual_info_all(Q, y, n_levels)
    pool = np.argsort(relevance)[::-1][:pool_size]
    pool_rel = relevance[pool]
    Qp = Q[:, pool]  # (N, pool_size)

    selected = []
    remaining = list(range(len(pool)))
    # running sum of redundancy for each remaining candidate
    red_sum = np.zeros(len(pool))
    n_select = min(n_select, len(pool))
    for step in range(n_select):
        if step == 0:
            j = int(np.argmax(pool_rel))
        else:
            red_mean = red_sum / step
            score = pool_rel - beta * red_mean
            score[selected] = -np.inf
            j = int(np.argmax(score))
        selected.append(j)
        # update redundancy of remaining candidates against the newly selected j
        aj = Qp[:, j]
        for r in remaining:
            if r == j:
                continue
            red_sum[r] += _pair_mi(Qp[:, r], aj, n_levels, n_levels)
        remaining.remove(j)
    return pool[selected], relevance
