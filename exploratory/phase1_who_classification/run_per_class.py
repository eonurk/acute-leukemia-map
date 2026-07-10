"""Decompose the multiclass difficulty: how many genes does EACH class need?

For each WHO class, one-vs-rest, LOCO:
  - held-out AUC of the SINGLE best marker gene
  - number of genes to reach 0.95 held-out AUC

If most classes need 1-2 genes and a few need many, then "hundreds of genes for 11
classes" is misleading: the budget is spent on a couple of heterogeneous categories,
not spread over 11 clean ones.
"""
from __future__ import annotations
import os, sys, json, warnings
warnings.filterwarnings("ignore")
import numpy as np
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from collections import Counter

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))
import data as D

RESULTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
SIZES = [1, 2, 3, 5, 8, 13, 21, 34]


def fast_auc_rank(Xtr_log, pos):
    """Approx train AUC per gene via rank-sum (for shortlisting only)."""
    ranks = np.argsort(np.argsort(Xtr_log, axis=0), axis=0) + 1  # ordinal ranks
    npos = pos.sum(); nneg = len(pos) - npos
    if npos == 0 or nneg == 0:
        return np.zeros(Xtr_log.shape[1])
    Rpos = ranks[pos].sum(axis=0)
    auc = (Rpos - npos * (npos + 1) / 2) / (npos * nneg)
    return np.maximum(auc, 1 - auc)


def main():
    d = D.load_dataset("corrected", "WHO_2022")
    X = np.log1p(d["X"]); y_str = d["y"]; cohort = d["cohort"]
    le = LabelEncoder().fit(y_str); y = le.transform(y_str)
    classes = le.classes_; cnt = Counter(y_str)
    folds = [(np.where(cohort != c)[0], np.where(cohort == c)[0]) for c in np.unique(cohort)]

    rows = {}
    for ci, cname in enumerate(classes):
        auc_by_size = {s: [] for s in SIZES}
        for tr, te in folds:
            ytr_bin = (y[tr] == ci); yte_bin = (y[te] == ci)
            if yte_bin.sum() == 0 or ytr_bin.sum() < 2:
                continue  # class absent from this held-out cohort -> AUC undefined
            score = fast_auc_rank(X[tr], ytr_bin)
            order = np.argsort(score)[::-1]
            for s in SIZES:
                cols = order[:s]
                sc = StandardScaler().fit(X[tr][:, cols])
                clf = LogisticRegression(max_iter=200, class_weight="balanced").fit(
                    sc.transform(X[tr][:, cols]), ytr_bin)
                p = clf.predict_proba(sc.transform(X[te][:, cols]))[:, 1]
                auc_by_size[s].append(roc_auc_score(yte_bin, p))
        means = {s: (float(np.mean(v)) if v else None) for s, v in auc_by_size.items()}
        reach = next((s for s in SIZES if means[s] is not None and means[s] >= 0.95), None)
        rows[cname] = dict(n=cnt[cname], auc1=means[1], reach95=reach, curve=means)

    print(f"{'class':18s} {'n':>4} {'1-gene AUC':>11} {'genes to 0.95 AUC':>18}")
    for cname in sorted(classes, key=lambda c: -cnt[c]):
        r = rows[cname]
        a1 = f"{r['auc1']:.3f}" if r['auc1'] is not None else "  n/a"
        rc = f"{r['reach95']}" if r['reach95'] else f">{max(SIZES)}"
        print(f"{cname:18s} {r['n']:>4} {a1:>11} {rc:>18}")

    json.dump(rows, open(os.path.join(RESULTS, "per_class.json"), "w"), indent=2)
    print("\nsaved results/per_class.json")


if __name__ == "__main__":
    main()
