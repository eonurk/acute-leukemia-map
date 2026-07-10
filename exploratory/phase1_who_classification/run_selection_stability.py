"""Is the feature selection shaky? Three empirical stress tests.

TEST 1  cross-fold agreement : select on each LOCO fold, measure top-25 overlap.
TEST 2  bootstrap stability  : resample patients, re-select, gene selection frequency.
TEST 3  method robustness    : does LOCO ACCURACY depend on how we pick 25 genes?
                               mRMR vs univariate vs L1-logistic vs random-informative
                               vs random-any. Evaluation held fixed (2-bit onehot logit).

Expectation for a redundant-signal disease like AML: exact gene identity wobbles
(HOXA9 <-> HOXA10 carry the same program) but (a) a stable core survives, and
(b) accuracy is nearly method-invariant -> the RESULT is robust even if the panel
is not unique. This characterizes the shakiness instead of hand-waving it.
"""
from __future__ import annotations
import os, sys, json, warnings
warnings.filterwarnings("ignore")
import numpy as np
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, accuracy_score

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))
import data as D, quantize as Q, featsel as S, validate as V

RESULTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
B, NLEV, K = 2, 4, 25
rng = np.random.default_rng(0)


def jaccard(a, b):
    a, b = set(a), set(b)
    return len(a & b) / len(a | b)


# ---- selection methods (all fit on TRAIN only) -> return indices of K genes ----
def sel_mrmr(Xtr, ytr):
    Qtr = Q.QuantileQuantizer(B).fit_transform(Xtr)
    order, _ = S.mrmr_order(Qtr, ytr, NLEV, n_select=K, pool_size=600, beta=1.0)
    return order[:K]

def sel_univariate(Xtr, ytr):
    Qtr = Q.QuantileQuantizer(B).fit_transform(Xtr)
    mi = S.mutual_info_all(Qtr, ytr, NLEV)
    return np.argsort(mi)[::-1][:K]

def sel_l1(Xtr, ytr):
    from sklearn.multiclass import OneVsRestClassifier
    v = np.log1p(Xtr).var(axis=0)
    cand = np.argsort(v)[::-1][:2000]           # unsupervised prefilter, MI-independent
    Z = StandardScaler().fit_transform(np.log1p(Xtr[:, cand]))
    base = LogisticRegression(penalty="l1", solver="liblinear", C=0.1,
                              class_weight="balanced", max_iter=200)
    clf = OneVsRestClassifier(base).fit(Z, ytr)
    coef = np.vstack([e.coef_.ravel() for e in clf.estimators_])  # (n_classes, n_cand)
    imp = np.linalg.norm(coef, axis=0)          # per-gene L2 across the OvR models
    return cand[np.argsort(imp)[::-1][:K]]

def sel_random_informative(Xtr, ytr, seed=0):
    Qtr = Q.QuantileQuantizer(B).fit_transform(Xtr)
    mi = S.mutual_info_all(Qtr, ytr, NLEV)
    pool = np.argsort(mi)[::-1][:600]
    return np.random.default_rng(seed).choice(pool, K, replace=False)

def sel_random_any(Xtr, ytr, seed=0):
    return np.random.default_rng(seed).choice(Xtr.shape[1], K, replace=False)


def loco_eval(X, y, cohort, selector):
    """Balanced + plain accuracy under LOCO, given a selector fit per-fold."""
    ba, pa = [], []
    for c in np.unique(cohort):
        tr = np.where(cohort != c)[0]; te = np.where(cohort == c)[0]
        cols = selector(X[tr], y[tr])
        q = Q.QuantileQuantizer(B).fit(X[tr])
        Qtr, Qte = q.transform(X[tr])[:, cols], q.transform(X[te])[:, cols]
        pred = V.fit_predict_panel(Qtr, y[tr], Qte, NLEV)
        ba.append(balanced_accuracy_score(y[te], pred))
        pa.append(accuracy_score(y[te], pred))
    return float(np.mean(ba)), float(np.mean(pa))


def main():
    d = D.load_dataset("corrected", "WHO_2022")
    X, y, cohort = d["X"], LabelEncoder().fit_transform(d["y"]), d["cohort"]
    genes = d["genes"]

    # ---------- TEST 1: cross-fold agreement ----------
    print("=== TEST 1: cross-fold gene agreement (mRMR top-25 per LOCO fold) ===")
    fold_panels = {}
    for c in np.unique(cohort):
        tr = np.where(cohort != c)[0]
        fold_panels[c] = set(sel_mrmr(X[tr], y[tr]).tolist())
    cs = list(fold_panels)
    js = [jaccard(fold_panels[a], fold_panels[b]) for i, a in enumerate(cs) for b in cs[i+1:]]
    from collections import Counter
    freq = Counter()
    for s in fold_panels.values():
        freq.update(s)
    core = [g for g, n in freq.items() if n == len(cs)]
    print(f"mean pairwise Jaccard across 5 folds = {np.mean(js):.2f}")
    print(f"genes selected in ALL 5 folds: {len(core)} / 25")
    print(f"genes selected in >=4 folds : {sum(1 for g,n in freq.items() if n>=4)}")

    # ---------- TEST 2: bootstrap stability ----------
    print("\n=== TEST 2: bootstrap stability (40 patient resamples, full data) ===")
    NB = 40
    bfreq = Counter()
    for _ in range(NB):
        idx = rng.choice(len(y), len(y), replace=True)
        bfreq.update(sel_mrmr(X[idx], y[idx]).tolist())
    stable = [g for g, n in bfreq.items() if n >= 0.8 * NB]
    ever = len(bfreq)
    print(f"genes selected in >=80% of bootstraps (stable core): {len(stable)}")
    print(f"distinct genes ever selected across bootstraps: {ever} "
          f"(25 slots -> {ever/25:.1f}x churn)")

    # ---------- TEST 3: does accuracy depend on the method? ----------
    print("\n=== TEST 3: LOCO accuracy by selection method (25 genes @ 2 bits) ===")
    methods = [("mRMR (current)", sel_mrmr),
               ("univariate MI", sel_univariate),
               ("L1-logistic",   sel_l1),
               ("random-informative", lambda a, b: sel_random_informative(a, b, 1)),
               ("random-any (floor)", lambda a, b: sel_random_any(a, b, 1))]
    rows = {}
    for name, sel in methods:
        ba, pa = loco_eval(X, y, cohort, sel)
        rows[name] = dict(balanced=ba, plain=pa)
        print(f"  {name:22s}  balanced={ba:.3f}  plain={pa:.3f}")

    json.dump(dict(
        test1=dict(mean_jaccard=float(np.mean(js)), core_all5=len(core),
                   core_ge4=int(sum(1 for g,n in freq.items() if n>=4))),
        test2=dict(stable_core=len(stable), distinct_ever=ever, n_boot=NB),
        test3=rows,
        stable_core_ensembl=[str(genes[g]).split(".")[0] for g in stable],
    ), open(os.path.join(RESULTS, "selection_stability.json"), "w"), indent=2)
    print("\nsaved results/selection_stability.json")


if __name__ == "__main__":
    main()
