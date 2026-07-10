"""Have we hit the selection ceiling? CMIM vs tree-ensemble vs a direct wrapper.

  mRMR / CMIM  : pairwise-MI filters (fast, myopic, linear-ish)
  RandomForest : embedded importance -> captures nonlinear + interaction effects
  wrapper      : greedy forward selection maximizing the classifier's OWN held-out
                 accuracy -> directly optimizes recovered information I(Yhat;Y),
                 the estimable surrogate for joint I(genes;Y). The principled ceiling.

Evaluation held fixed for all: 2-bit one-hot logistic, LOCO. Wrapper selects on an
inner split of the training cohorts only (no held-out-cohort leakage).
"""
from __future__ import annotations
import os, sys, json, time, warnings
warnings.filterwarnings("ignore")
import numpy as np
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import balanced_accuracy_score, accuracy_score

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))
import data as D, quantize as Q, featsel as S, validate as V, infometrics as IM
import mi_select as MIS

RESULTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
B, NLEV, K = 2, 4, 25
WPOOL = 60  # wrapper candidate pool (top MI); keeps it tractable


def sel_mrmr(Qtr, ytr, rel):
    return S.mrmr_order(Qtr, ytr, NLEV, n_select=K, pool_size=600, relevance=rel)[0][:K]

def sel_cmim(Qtr, ytr, rel):
    return MIS.forward_select(Qtr, ytr, NLEV, "cmim", n_select=K, pool_size=600, relevance=rel)

def sel_rf(Xtr, ytr):
    v = np.log1p(Xtr).var(0); cand = np.argsort(v)[::-1][:3000]
    rf = RandomForestClassifier(n_estimators=300, n_jobs=-1, class_weight="balanced",
                                random_state=0).fit(np.log1p(Xtr[:, cand]), ytr)
    return cand[np.argsort(rf.feature_importances_)[::-1][:K]]

def sel_wrapper(Qtr, ytr, rel):
    pool = list(np.argsort(rel)[::-1][:WPOOL])
    # non-stratified: holding out a cohort can leave a class with 1 training sample
    itr, iva = train_test_split(np.arange(len(ytr)), test_size=0.3, random_state=0)
    selected = []
    while len(selected) < K and pool:
        best, best_a = None, -1
        for g in pool:
            cols = selected + [g]
            pred = V.fit_predict_panel(Qtr[itr][:, cols], ytr[itr], Qtr[iva][:, cols], NLEV)
            a = accuracy_score(ytr[iva], pred)
            if a > best_a:
                best_a, best = a, g
        selected.append(best); pool.remove(best)
    return np.array(selected)


def main():
    t0 = time.time()
    d = D.load_dataset("corrected", "WHO_2022")
    X, y, cohort = d["X"], LabelEncoder().fit_transform(d["y"]), d["cohort"]
    folds = [(np.where(cohort != c)[0], np.where(cohort == c)[0]) for c in np.unique(cohort)]
    methods = ["mRMR", "CMIM", "RandomForest", "wrapper"]
    agg = {m: {"plain": [], "bacc": [], "yt": [], "yp": []} for m in methods}

    for fi, (tr, te) in enumerate(folds):
        q = Q.QuantileQuantizer(B).fit(X[tr]); Qtr, Qte = q.transform(X[tr]), q.transform(X[te])
        rel = S.mutual_info_all(Qtr, y[tr], NLEV)
        cols = {"mRMR": sel_mrmr(Qtr, y[tr], rel), "CMIM": sel_cmim(Qtr, y[tr], rel),
                "RandomForest": sel_rf(X[tr], y[tr]), "wrapper": sel_wrapper(Qtr, y[tr], rel)}
        for m, c in cols.items():
            pred = V.fit_predict_panel(Qtr[:, c], y[tr], Qte[:, c], NLEV)
            agg[m]["plain"].append(accuracy_score(y[te], pred))
            agg[m]["bacc"].append(balanced_accuracy_score(y[te], pred))
            agg[m]["yt"].append(y[te]); agg[m]["yp"].append(pred)
        print(f"  fold {fi+1}/5 done ({time.time()-t0:.0f}s)")

    print(f"\n=== {K} genes @ 2 bits, LOCO ===")
    print(f"{'method':14s} {'plain':>7} {'balanced':>9} {'I(Yhat;Y)':>10}")
    out = {}
    for m in methods:
        yt = np.concatenate(agg[m]["yt"]); yp = np.concatenate(agg[m]["yp"])
        mi = IM.confusion_mi(yt, yp)["mi_bits"]
        pl, ba = float(np.mean(agg[m]["plain"])), float(np.mean(agg[m]["bacc"]))
        out[m] = dict(plain=pl, bacc=ba, info_bits=mi)
        print(f"{m:14s} {pl:>7.3f} {ba:>9.3f} {mi:>10.2f}")
    json.dump(out, open(os.path.join(RESULTS, "selection_advanced.json"), "w"), indent=2)
    print(f"\nsaved  ({time.time()-t0:.0f}s total)")


if __name__ == "__main__":
    main()
