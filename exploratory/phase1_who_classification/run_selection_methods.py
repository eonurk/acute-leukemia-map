"""Does a better selection objective beat mRMR? mRMR vs JMI vs CMIM vs univariate.

Same evaluation held fixed (2-bit one-hot logistic, LOCO). We report plain accuracy,
balanced accuracy, AND information recovered I(Yhat;Y) -- the quantity the selection
is really trying to maximize. If JMI/CMIM don't beat mRMR, selection was not the
bottleneck; the redundancy is intrinsic.
"""
from __future__ import annotations
import os, sys, json, time, warnings
warnings.filterwarnings("ignore")
import numpy as np
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import balanced_accuracy_score, accuracy_score

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))
import data as D, quantize as Q, featsel as S, validate as V, infometrics as IM
import mi_select as MIS

RESULTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
B, NLEV = 2, 4
SIZES = [10, 25, 50]


def selectors(Qtr, ytr, k):
    rel = S.mutual_info_all(Qtr, ytr, NLEV)
    return {
        "univariate": np.argsort(rel)[::-1][:k],
        "mRMR": S.mrmr_order(Qtr, ytr, NLEV, n_select=k, pool_size=600, relevance=rel)[0][:k],
        "JMI": MIS.forward_select(Qtr, ytr, NLEV, "jmi", n_select=k, pool_size=600, relevance=rel),
        "CMIM": MIS.forward_select(Qtr, ytr, NLEV, "cmim", n_select=k, pool_size=600, relevance=rel),
    }


def main():
    t0 = time.time()
    d = D.load_dataset("corrected", "WHO_2022")
    X, y, cohort = d["X"], LabelEncoder().fit_transform(d["y"]), d["cohort"]
    folds = [(np.where(cohort != c)[0], np.where(cohort == c)[0]) for c in np.unique(cohort)]
    HY = IM.entropy(y)
    print(f"H(Y)={HY:.2f} bits\n")

    methods = ["univariate", "mRMR", "JMI", "CMIM"]
    res = {k: {m: {"plain": [], "bacc": [], "yt": [], "yp": []} for m in methods} for k in SIZES}

    for tr, te in folds:
        q = Q.QuantileQuantizer(B).fit(X[tr])
        Qtr, Qte = q.transform(X[tr]), q.transform(X[te])
        for k in SIZES:
            sels = selectors(Qtr, y[tr], k)
            for m, cols in sels.items():
                pred = V.fit_predict_panel(Qtr[:, cols], y[tr], Qte[:, cols], NLEV)
                res[k][m]["plain"].append(accuracy_score(y[te], pred))
                res[k][m]["bacc"].append(balanced_accuracy_score(y[te], pred))
                res[k][m]["yt"].append(y[te]); res[k][m]["yp"].append(pred)
        print(f"  fold done ({time.time()-t0:.0f}s)")

    out = {}
    for k in SIZES:
        print(f"\n=== {k} genes @ 2 bits ===")
        print(f"{'method':12s} {'plain':>7} {'balanced':>9} {'I(Yhat;Y)':>10}")
        out[k] = {}
        for m in methods:
            r = res[k][m]
            yt = np.concatenate(r["yt"]); yp = np.concatenate(r["yp"])
            mi = IM.confusion_mi(yt, yp)["mi_bits"]
            pl, ba = float(np.mean(r["plain"])), float(np.mean(r["bacc"]))
            out[k][m] = dict(plain=pl, bacc=ba, info_bits=mi)
            print(f"{m:12s} {pl:>7.3f} {ba:>9.3f} {mi:>10.2f}")
    json.dump(dict(HY=HY, sizes=SIZES, results=out),
              open(os.path.join(RESULTS, "selection_methods.json"), "w"), indent=2)
    print("\nsaved results/selection_methods.json")


if __name__ == "__main__":
    main()
