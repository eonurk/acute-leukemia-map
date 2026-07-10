"""Do the per-class markers survive discretization?

The per-class AUCs (run_per_class.py) were on CONTINUOUS expression. Here we take the
SAME per-class marker genes (selected by continuous train-AUC) and evaluate held-out
one-vs-rest AUC when those genes are read at:
    continuous  |  2 bits (neg/dim/mod/bright)  |  1 bit (present/absent)

If the fusion markers are dominant on/off programs, 1-bit should barely hurt (this is
exactly why coarse flow gating works clinically). Subtler classes should lose more.
"""
from __future__ import annotations
import os, sys, json, warnings
warnings.filterwarnings("ignore")
import numpy as np
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from collections import Counter

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))
import data as D, quantize as Q, validate as V

RESULTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
KSET = [1, 5]


def train_auc_rank(Xtr_log, pos):
    ranks = np.argsort(np.argsort(Xtr_log, axis=0), axis=0) + 1
    npos = pos.sum(); nneg = len(pos) - npos
    Rpos = ranks[pos].sum(axis=0)
    auc = (Rpos - npos * (npos + 1) / 2) / (npos * nneg)
    return np.maximum(auc, 1 - auc)


def auc_logistic(Ftr, ytr_bin, Fte, yte_bin):
    clf = LogisticRegression(max_iter=200, class_weight="balanced").fit(Ftr, ytr_bin)
    return roc_auc_score(yte_bin, clf.predict_proba(Fte)[:, 1])


def main():
    d = D.load_dataset("corrected", "WHO_2022")
    Xlog = np.log1p(d["X"]); y = LabelEncoder().fit_transform(d["y"])
    classes = np.array(sorted(set(d["y"]), key=lambda c: -Counter(d["y"])[c]))
    cls_index = {c: i for i, c in enumerate(LabelEncoder().fit(d["y"]).classes_)}
    cnt = Counter(d["y"])
    cohort = d["cohort"]
    folds = [(np.where(cohort != c)[0], np.where(cohort == c)[0]) for c in np.unique(cohort)]

    rep = {}  # class -> {k -> {continuous,2bit,1bit}}
    for cname in classes:
        ci = cls_index[cname]
        acc = {k: {"continuous": [], "2bit": [], "1bit": []} for k in KSET}
        for tr, te in folds:
            ytr_b = (y[tr] == ci); yte_b = (y[te] == ci)
            if yte_b.sum() == 0 or ytr_b.sum() < 2:
                continue
            order = np.argsort(train_auc_rank(Xlog[tr], ytr_b))[::-1]
            q2 = Q.QuantileQuantizer(2).fit(Xlog[tr]); q1 = Q.QuantileQuantizer(1).fit(Xlog[tr])
            Q2tr, Q2te = q2.transform(Xlog[tr]), q2.transform(Xlog[te])
            Q1tr, Q1te = q1.transform(Xlog[tr]), q1.transform(Xlog[te])
            for k in KSET:
                cols = order[:k]
                sc = StandardScaler().fit(Xlog[tr][:, cols])
                acc[k]["continuous"].append(auc_logistic(
                    sc.transform(Xlog[tr][:, cols]), ytr_b, sc.transform(Xlog[te][:, cols]), yte_b))
                acc[k]["2bit"].append(auc_logistic(
                    V.onehot(Q2tr[:, cols], 4), ytr_b, V.onehot(Q2te[:, cols], 4), yte_b))
                acc[k]["1bit"].append(auc_logistic(
                    V.onehot(Q1tr[:, cols], 2), ytr_b, V.onehot(Q1te[:, cols], 2), yte_b))
        rep[cname] = {k: {r: (float(np.mean(v)) if v else None) for r, v in acc[k].items()}
                      for k in KSET}

    print("held-out one-vs-rest AUC of the SAME per-class markers, by resolution")
    print(f"{'class':18s} {'n':>4} | {'--- 1 marker gene ---':^24} | {'--- 5 marker genes ---':^24}")
    print(f"{'':18s} {'':>4} | {'cont':>7} {'2bit':>7} {'1bit':>7} | {'cont':>7} {'2bit':>7} {'1bit':>7}")
    for cname in classes:
        r1, r5 = rep[cname][1], rep[cname][5]
        f = lambda x: f"{x:.3f}" if x is not None else "  n/a"
        print(f"{cname:18s} {cnt[cname]:>4} | {f(r1['continuous']):>7} {f(r1['2bit']):>7} {f(r1['1bit']):>7} "
              f"| {f(r5['continuous']):>7} {f(r5['2bit']):>7} {f(r5['1bit']):>7}")
    json.dump(rep, open(os.path.join(RESULTS, "per_class_discretized.json"), "w"), indent=2)
    print("\nsaved results/per_class_discretized.json")


if __name__ == "__main__":
    main()
