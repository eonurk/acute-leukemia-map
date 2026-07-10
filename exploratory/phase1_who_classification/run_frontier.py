"""Headline experiment: accuracy vs total measurement bits (LOCO-validated).

For each resolution b in {1,2,3,4}:
  - LOCO over the 5 cohorts
  - fit quantile bins on train, quantize
  - rank + mRMR-order genes on train
  - grow the panel; at each size fit logistic regression, predict held-out cohort
  - total bits = n_genes * b ; y = balanced accuracy (macro recall)

Also computes a full-precision all-gene ceiling and the Cover-Hart Bayes bracket
at the knee. Writes results/frontier.json and results/frontier.png.
"""

from __future__ import annotations
import os, sys, json, time, warnings
warnings.filterwarnings("ignore")
import numpy as np
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, accuracy_score, confusion_matrix

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))
import data as D
import quantize as Q
import featsel as S
import validate as V
import infometrics as IM

ROOT = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(ROOT, "results")
os.makedirs(RESULTS, exist_ok=True)

PANEL_SIZES = [1, 2, 3, 5, 8, 12, 18, 25, 35, 50]
BITS = [1, 2, 3, 4]
POOL = 600
N_SELECT = max(PANEL_SIZES)


def run(matrix="corrected", target="WHO_2022", genes_keep=None, tag_suffix=""):
    t0 = time.time()
    d = D.load_dataset(matrix, target, genes_keep=genes_keep)
    X, y_str, cohort = d["X"], d["y"], d["cohort"]
    le = LabelEncoder().fit(y_str)
    y = le.transform(y_str)
    n_classes = len(le.classes_)
    print(f"[{matrix}/{target}] X={X.shape} classes={n_classes} "
          f"H(Y)={IM.entropy(y):.2f} bits")

    folds = list(V.loco_folds(cohort))

    # ---- quantized frontier ----
    frontier = {b: {ps: [] for ps in PANEL_SIZES} for b in BITS}
    frontier_acc = {b: {ps: [] for ps in PANEL_SIZES} for b in BITS}
    # collect held-out predictions at a reference panel for the Bayes bracket
    knee_true, knee_pred = {b: [] for b in BITS}, {b: [] for b in BITS}
    KNEE_SIZE = 25

    for b in BITS:
        nlev = 2 ** b
        for tr, te, c in folds:
            Xtr, Xte = X[tr], X[te]
            ytr, yte = y[tr], y[te]
            q = Q.QuantileQuantizer(b).fit(Xtr)
            Qtr, Qte = q.transform(Xtr), q.transform(Xte)
            order, _ = S.mrmr_order(Qtr, ytr, nlev, n_select=N_SELECT,
                                    pool_size=POOL, beta=1.0)
            for ps in PANEL_SIZES:
                cols = order[:ps]
                pred = V.fit_predict_panel(Qtr[:, cols], ytr, Qte[:, cols], nlev)
                frontier[b][ps].append(balanced_accuracy_score(yte, pred))
                frontier_acc[b][ps].append(accuracy_score(yte, pred))
                if ps == KNEE_SIZE:
                    knee_true[b].append(yte)
                    knee_pred[b].append(pred)
        print(f"  b={b}: done ({time.time()-t0:.0f}s)")

    # ---- full-precision ceiling (top-CEIL_K variance genes, log1p+standardize) ----
    # NB: "full precision" = continuous values, not quantized. We cap gene count
    # per-fold by training variance so the ceiling fit is fast; 5000 genes covers
    # essentially all diagnostic signal on this data.
    CEIL_K = 5000
    ceil_bacc, ceil_acc = [], []
    for tr, te, c in folds:
        v = np.log1p(X[tr]).var(axis=0)
        top = np.argsort(v)[::-1][:CEIL_K]
        Xtr = np.log1p(X[tr][:, top]); Xte = np.log1p(X[te][:, top])
        sc = StandardScaler().fit(Xtr)
        Xtr, Xte = sc.transform(Xtr), sc.transform(Xte)
        clf = LogisticRegression(max_iter=200, C=0.1, class_weight="balanced", solver="lbfgs")
        clf.fit(Xtr, y[tr])
        pred = clf.predict(Xte)
        ceil_bacc.append(balanced_accuracy_score(y[te], pred))
        ceil_acc.append(accuracy_score(y[te], pred))
    ceiling = dict(bacc=float(np.mean(ceil_bacc)), acc=float(np.mean(ceil_acc)),
                   n_genes=CEIL_K)
    print(f"  ceiling (top-{CEIL_K} var genes, full precision): "
          f"bacc={ceiling['bacc']:.3f} acc={ceiling['acc']:.3f}")

    # ---- Bayes bracket + confusion-matrix MI at the knee (b=2) ----
    yt = np.concatenate(knee_true[2]); yp = np.concatenate(knee_pred[2])
    cmi = IM.confusion_mi(yt, yp)
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.model_selection import StratifiedKFold

    # The Bayes-error floor is a property of the MODALITY, so it must be estimated
    # IN-DISTRIBUTION. Under LOCO the 1-NN error is inflated by cross-cohort batch
    # shift, which pushes the Cover-Hart lower bound *above* the achievable error
    # (a contradiction). We therefore compute the Cover-Hart floor with stratified
    # random CV, and separately report the LOCO 1-NN error as the transfer gap.
    def nn_error(splits):
        errs = []
        for tr, te in splits:
            v = np.log1p(X[tr]).var(axis=0)
            top = np.argsort(v)[::-1][:5000]
            Xtr = np.log1p(X[tr][:, top]); Xte = np.log1p(X[te][:, top])
            sc = StandardScaler().fit(Xtr)
            knn = KNeighborsClassifier(n_neighbors=1).fit(sc.transform(Xtr), y[tr])
            errs.append(1 - accuracy_score(y[te], knn.predict(sc.transform(Xte))))
        return float(np.mean(errs))

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)
    nn_indist = nn_error(list(skf.split(X, y)))
    nn_loco = nn_error([(tr, te) for tr, te, _ in folds])

    # upper bound on Bayes error = best classifier we have = full-precision ceiling
    sandwich = IM.error_sandwich(1 - ceiling["acc"], nn_indist, n_classes)
    sandwich["nn_loco_transfer"] = nn_loco

    # ---- assemble + save ----
    out = dict(
        matrix=matrix, target=target, n_samples=int(X.shape[0]),
        n_genes=int(X.shape[1]), n_classes=n_classes,
        HY_bits=IM.entropy(y), classes=list(le.classes_),
        panel_sizes=PANEL_SIZES, bits=BITS,
        frontier_bacc={b: {ps: float(np.mean(v)) for ps, v in frontier[b].items()}
                       for b in BITS},
        frontier_bacc_std={b: {ps: float(np.std(v)) for ps, v in frontier[b].items()}
                           for b in BITS},
        frontier_acc={b: {ps: float(np.mean(v)) for ps, v in frontier_acc[b].items()}
                      for b in BITS},
        ceiling=ceiling,
        knee=dict(panel_size=KNEE_SIZE, bits_b2=KNEE_SIZE * 2,
                  confusion_mi=cmi, sandwich=sandwich),
    )
    tag = f"{matrix}_{target}{tag_suffix}"
    with open(os.path.join(RESULTS, f"frontier_{tag}.json"), "w") as f:
        json.dump(out, f, indent=2)
    print(f"  saved results/frontier_{tag}.json  ({time.time()-t0:.0f}s total)")
    return out


if __name__ == "__main__":
    mat = sys.argv[1] if len(sys.argv) > 1 else "corrected"
    tgt = sys.argv[2] if len(sys.argv) > 2 else "WHO_2022"
    run(mat, tgt)
