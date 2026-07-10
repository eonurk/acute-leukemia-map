"""Per-gene quantile quantization to b bits (2**b levels).

Bin edges are fit on TRAIN ONLY (fit/transform split) so quantization never
sees held-out samples -- otherwise the bin boundaries leak the test set.

Note (honesty about the flow analogy): these are per-gene *quantile* bins, i.e.
within-gene rank buckets. That is not identical to a flow cytometry gate, which
is a near-absolute threshold shared across samples. b=2 here means "four equally
populated expression levels for this gene", which is the information-theoretic
analogue of neg/dim/moderate/bright, not a literal reproduction of a flow gate.
"""

from __future__ import annotations
import numpy as np


class QuantileQuantizer:
    """Fit 2**b quantile bins per gene on train; apply to any matrix.

    Genes with too few distinct values to support 2**b bins collapse to as many
    levels as they support (ties in quantile edges are removed).
    """

    def __init__(self, b: int):
        self.b = b
        self.n_levels = 2 ** b
        self.edges_ = None  # list of arrays, one per gene

    def fit(self, X: np.ndarray) -> "QuantileQuantizer":
        n_genes = X.shape[1]
        qs = np.linspace(0.0, 1.0, self.n_levels + 1)[1:-1]  # interior quantiles
        self.edges_ = []
        # vectorized per-gene quantiles: quantile over axis=0 -> (n_edges, n_genes)
        if len(qs) == 0:
            self.edges_ = [np.array([]) for _ in range(n_genes)]
            return self
        Q = np.quantile(X, qs, axis=0)  # (n_edges, n_genes)
        for g in range(n_genes):
            e = np.unique(Q[:, g])  # drop duplicate edges (sparse genes)
            self.edges_.append(e)
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        out = np.empty(X.shape, dtype=np.int8)
        for g in range(X.shape[1]):
            e = self.edges_[g]
            if e.size == 0:
                out[:, g] = 0
            else:
                out[:, g] = np.searchsorted(e, X[:, g], side="right")
        return out

    def fit_transform(self, X: np.ndarray) -> np.ndarray:
        return self.fit(X).transform(X)


def quantize_columns(Xtr, Xte, b):
    """Convenience: fit on Xtr, return (Qtr, Qte) at b bits."""
    q = QuantileQuantizer(b).fit(Xtr)
    return q.transform(Xtr), q.transform(Xte), q
