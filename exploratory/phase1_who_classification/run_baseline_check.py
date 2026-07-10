"""Is our model underpowered? Compare classifiers x validation schemes on the
17 transcriptomic clusters (expression-derived -> should be highly predictable).

If clusters are recoverable at high accuracy under RANDOM CV but not LOCO, the
"low" numbers are the cross-cohort penalty, not a weak model. If even a strong
SVM under random CV is mediocre, then the pipeline really is underpowered.
"""
from __future__ import annotations
import os, sys, json, time, warnings
warnings.filterwarnings("ignore")
import numpy as np
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC, SVC
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import balanced_accuracy_score, accuracy_score
from sklearn.pipeline import make_pipeline

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))
import data as D, validate as V

RESULTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
K_FEAT = 5000  # top variance genes (per-fold), matches the ceiling protocol


def models():
    return {
        "logistic (ours)": lambda: LogisticRegression(max_iter=200, C=0.1,
                              class_weight="balanced", solver="lbfgs"),
        "LinearSVC (AMLmapR-like)": lambda: LinearSVC(C=0.01, class_weight="balanced"),
        "SVC-rbf": lambda: SVC(C=10, gamma="scale", class_weight="balanced"),
    }


def evaluate(X, y, splits, make_model):
    ba, pa = [], []
    for tr, te in splits:
        v = np.log1p(X[tr]).var(axis=0)
        top = np.argsort(v)[::-1][:K_FEAT]
        Xtr = np.log1p(X[tr][:, top]); Xte = np.log1p(X[te][:, top])
        sc = StandardScaler().fit(Xtr)
        m = make_model().fit(sc.transform(Xtr), y[tr])
        pred = m.predict(sc.transform(Xte))
        ba.append(balanced_accuracy_score(y[te], pred))
        pa.append(accuracy_score(y[te], pred))
    return float(np.mean(ba)), float(np.mean(pa))


def run_target(target):
    d = D.load_dataset("corrected", target)
    X, y, cohort = d["X"], LabelEncoder().fit_transform(d["y"]), d["cohort"]
    print(f"\n===== target={target}  n={len(y)}  classes={len(set(y))} =====")
    rand = list(StratifiedKFold(5, shuffle=True, random_state=0).split(X, y))
    loco = [(np.where(cohort != c)[0], np.where(cohort == c)[0]) for c in np.unique(cohort)]
    out = {}
    for name, mk in models().items():
        t = time.time()
        rb, rp = evaluate(X, y, rand, mk)
        lb, lp = evaluate(X, y, loco, mk)
        out[name] = dict(random_bacc=rb, random_acc=rp, loco_bacc=lb, loco_acc=lp)
        print(f"  {name:26s}  random: bacc={rb:.3f} acc={rp:.3f}   "
              f"LOCO: bacc={lb:.3f} acc={lp:.3f}   ({time.time()-t:.0f}s)")
    return out


def main():
    res = {}
    for tgt in ["clusters", "WHO_2022"]:
        res[tgt] = run_target(tgt)
    json.dump(res, open(os.path.join(RESULTS, "baseline_check.json"), "w"), indent=2)
    print("\nsaved results/baseline_check.json")


if __name__ == "__main__":
    main()
