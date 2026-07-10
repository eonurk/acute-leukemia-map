"""Stability selection over mRMR (Meinshausen & Bühlmann, JRSS-B 2010).

Instead of trusting one greedy mRMR run, we resample the patients many times,
re-run selection, and keep genes by their SELECTION FREQUENCY. The panel becomes
a frequency threshold pi_thr, which is reproducible and comes with a per-gene
stability score.

Resampling: complementary subsampling WITHOUT replacement at 50% (the MB
convention), STRATIFIED by class so the rare WHO classes are not wiped out.
"""

from __future__ import annotations
import numpy as np

import quantize as Q
import featsel as S


def stratified_subsample(y, frac, rng, min_per_class=2):
    """Indices of a stratified subsample keeping `frac` of each class."""
    idx = []
    for c in np.unique(y):
        pool = np.where(y == c)[0]
        k = max(min(len(pool), min_per_class), int(round(frac * len(pool))))
        idx.append(rng.choice(pool, size=k, replace=False))
    return np.concatenate(idx)


def selection_frequency(X, y, b=2, k_run=30, n_boot=60, frac=0.5,
                        pool_size=600, beta=1.0, seed=0):
    """Return per-gene selection frequency (pi) over `n_boot` subsamples.

    Each subsample: quantize (fit on the subsample), mRMR-select top `k_run`
    genes, tally. pi_g = (# subsamples selecting g) / n_boot.
    """
    rng = np.random.default_rng(seed)
    G = X.shape[1]
    counts = np.zeros(G, dtype=int)
    nlev = 2 ** b
    for _ in range(n_boot):
        sub = stratified_subsample(y, frac, rng)
        Xs, ys = X[sub], y[sub]
        Qs = Q.QuantileQuantizer(b).fit_transform(Xs)
        order, _ = S.mrmr_order(Qs, ys, nlev, n_select=k_run,
                                pool_size=pool_size, beta=beta)
        counts[order[:k_run]] += 1
    return counts / n_boot


def stable_panel(X, y, pi_thr=0.6, **kw):
    """Genes with selection frequency >= pi_thr, sorted by frequency desc."""
    pi = selection_frequency(X, y, **kw)
    keep = np.where(pi >= pi_thr)[0]
    keep = keep[np.argsort(pi[keep])[::-1]]
    return keep, pi
