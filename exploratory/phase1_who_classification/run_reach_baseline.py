"""How many genes does each bit-depth need to REACH the full-precision baseline,
and WHY is there a gap? Decomposes panel-vs-baseline into quantization vs #genes.

For each panel size we evaluate THREE things on the SAME mRMR-selected genes:
  - quantized panel   (b bits/gene)          -> what we deploy
  - continuous on same genes (full precision) -> isolates the #-genes effect
  - baseline = full precision, all 5000 genes -> the target

gap(quantized -> continuous-same-genes) = cost of quantization
gap(continuous-same-genes -> baseline)  = cost of using fewer genes

Selection: mRMR for the first 100 genes (de-redundant core), then extend by
univariate MI relevance for the tail (fast + fine at large panel sizes).
"""
from __future__ import annotations
import os, sys, json, time, warnings
warnings.filterwarnings("ignore")
import numpy as np
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, accuracy_score

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))
import data as D, quantize as Q, featsel as S, validate as V

RESULTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
BITS = [1, 2, 3]
SIZES = [10, 25, 50, 100, 200, 400, 700]
MRMR_CORE = 100


def logistic(Xtr, ytr, Xte):
    sc = StandardScaler().fit(Xtr)
    clf = LogisticRegression(max_iter=200, C=0.1, class_weight="balanced",
                             solver="lbfgs").fit(sc.transform(Xtr), ytr)
    return clf.predict(sc.transform(Xte))


def baseline(X, y, folds):
    bp, bb = [], []
    for tr, te in folds:
        v = np.log1p(X[tr]).var(axis=0); top = np.argsort(v)[::-1][:5000]
        pred = logistic(np.log1p(X[tr][:, top]), y[tr], np.log1p(X[te][:, top]))
        bp.append(accuracy_score(y[te], pred)); bb.append(balanced_accuracy_score(y[te], pred))
    return float(np.mean(bp)), float(np.mean(bb))


def hybrid_order(Qtr, ytr, nlev, n_total):
    mi = S.mutual_info_all(Qtr, ytr, nlev)
    core, _ = S.mrmr_order(Qtr, ytr, nlev, n_select=min(MRMR_CORE, n_total),
                           pool_size=800, relevance=mi)
    seen = set(core.tolist())
    tail = [g for g in np.argsort(mi)[::-1] if g not in seen]
    return np.array(list(core) + tail)[:n_total]


def frontier_b(X, y, folds, b):
    nlev = 2 ** b
    qz = {s: [] for s in SIZES}; ct = {s: [] for s in SIZES}
    qzb = {s: [] for s in SIZES}
    for tr, te in folds:
        q = Q.QuantileQuantizer(b).fit(X[tr])
        Qtr, Qte = q.transform(X[tr]), q.transform(X[te])
        order = hybrid_order(Qtr, y[tr], nlev, max(SIZES))
        Xtr_log, Xte_log = np.log1p(X[tr]), np.log1p(X[te])
        for s in SIZES:
            cols = order[:s]
            pq = V.fit_predict_panel(Qtr[:, cols], y[tr], Qte[:, cols], nlev)
            qz[s].append(accuracy_score(y[te], pq)); qzb[s].append(balanced_accuracy_score(y[te], pq))
            pc = logistic(Xtr_log[:, cols], y[tr], Xte_log[:, cols])
            ct[s].append(accuracy_score(y[te], pc))
    m = lambda dd: {s: float(np.mean(dd[s])) for s in SIZES}
    return m(qz), m(qzb), m(ct)


def main(target="WHO_2022"):
    t0 = time.time()
    d = D.load_dataset("corrected", target)
    X, y, cohort = d["X"], LabelEncoder().fit_transform(d["y"]), d["cohort"]
    folds = [(np.where(cohort != c)[0], np.where(cohort == c)[0]) for c in np.unique(cohort)]
    bp, bb = baseline(X, y, folds)
    print(f"[{target}] baseline (5000 genes, full precision): plain={bp:.3f} balanced={bb:.3f}\n")

    out = dict(target=target, baseline_plain=bp, baseline_bacc=bb, sizes=SIZES, bits=BITS,
               quant_plain={}, quant_bacc={}, cont_plain={})
    for b in BITS:
        qz, qzb, ct = frontier_b(X, y, folds, b)
        out["quant_plain"][b] = qz; out["quant_bacc"][b] = qzb; out["cont_plain"][b] = ct
        reach = next((s for s in SIZES if qz[s] >= bp - 0.01), None)
        rtxt = f"{reach} genes" if reach else f">{max(SIZES)} (plateau {max(qz.values()):.3f})"
        print(f"  b={b}: quantized reaches baseline plain at {rtxt:26s}")
        print(f"        quant@700={qz[700]:.3f}  continuous-same-genes@700={ct[700]:.3f}  "
              f"baseline={bp:.3f}   ({time.time()-t0:.0f}s)")

    json.dump(out, open(os.path.join(RESULTS, f"reach_baseline_{target}.json"), "w"), indent=2)
    print(f"\nsaved results/reach_baseline_{target}.json")
    return out


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "WHO_2022")
