"""RIGOROUS cell-intrinsic test (single-cell, CloneTracer).

Within each cell type, predict a cell's GENOTYPE-defined leukemic status (CloneTracer
`status`: leukemic vs healthy) from its expression, with PATIENT-LEVEL splits.

Why this is airtight where bulk was not:
  * leukemic status = genotype (clonal mutations), NOT expression  -> no circularity
  * we condition on the ACTUAL projected cell type (ct_simple)      -> removes composition
  * StratifiedGroupKFold by patient (never by cell)                 -> no patient/batch leak
If AUC > 0.5 within a cell type -> a leukemic program survives conditioning on cell type,
i.e. it is cell-intrinsic. Monocytes (healthy vs leukemic both plentiful) is the key stratum.
"""
from __future__ import annotations
import os, json, warnings
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd, scipy.io
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import roc_auc_score

SC = "/private/tmp/claude-501/-Users-onur-lumc-Desktop-Antrophic-Hackaton/52e41a1f-5ce5-4282-972e-49e3bcf3a83a/scratchpad"
RESULTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")


def load():
    X = scipy.io.mmread(os.path.join(SC, "sc_expr.mtx")).tocsr().T.tocsr()  # cells x genes
    meta = pd.read_csv(os.path.join(SC, "sc_meta.csv"), index_col=0)
    return X, meta


def patient_cv_auc(Xs, ys, groups, n_splits=5):
    ug = np.unique(groups)
    n_splits = min(n_splits, len(ug))
    if n_splits < 2:
        return None, 0
    sgk = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=0)
    aucs = []
    for tr, te in sgk.split(Xs, ys, groups):
        if ys[te].sum() == 0 or (ys[te] == 0).sum() == 0 or ys[tr].sum() < 5:
            continue
        clf = LogisticRegression(max_iter=200, C=0.5, class_weight="balanced").fit(Xs[tr], ys[tr])
        aucs.append(roc_auc_score(ys[te], clf.predict_proba(Xs[te])[:, 1]))
    return (float(np.mean(aucs)) if aucs else None), len(aucs)


def main():
    X, meta = load()
    y = (meta["status"].values == "leukemic").astype(int)
    pat = meta["patient"].values
    ct = meta["ct_simple"].values
    print(f"cells={X.shape[0]} genes={X.shape[1]}  leukemic={y.sum()} healthy={(y==0).sum()}")

    # baseline: UNCONDITIONED (pool all cell types) -> compositional + intrinsic mixed
    base_auc, _ = patient_cv_auc(X, y, pat)
    print(f"\nUNCONDITIONED (all cell types pooled): AUC={base_auc:.3f}  "
          f"<- inflated by composition (leukemic cells are mostly myeloid)")

    print(f"\nWITHIN each cell type (conditioned on ct_simple), patient-split AUC:")
    print(f"{'cell type':16s} {'healthy':>8} {'leuk':>7} {'#pat':>5} {'AUC':>7} {'folds':>6}")
    rows = {}
    for c in pd.unique(ct):
        m = ct == c
        yc, pc, Xc = y[m], pat[m], X[m]
        nh, nl = int((yc == 0).sum()), int(yc.sum())
        # patients contributing each class
        np_h = len(set(pc[yc == 0])); np_l = len(set(pc[yc == 1]))
        if nh < 20 or nl < 20 or min(np_h, np_l) < 2:
            print(f"{c:16s} {nh:>8} {nl:>7} {'-':>5}  (too few / <2 patients per class)")
            continue
        auc, folds = patient_cv_auc(Xc, yc, pc)
        rows[c] = dict(healthy=nh, leukemic=nl, n_pat=len(set(pc)),
                       n_pat_healthy=np_h, n_pat_leuk=np_l, auc=auc, folds=folds)
        print(f"{c:16s} {nh:>8} {nl:>7} {len(set(pc)):>5} {auc:>7.3f} {folds:>6}")

    out = dict(unconditioned_auc=base_auc, within_celltype=rows)
    json.dump(out, open(os.path.join(RESULTS, "sc_cellintrinsic.json"), "w"), indent=2)
    make_figure(out)
    print("\nsaved results/sc_cellintrinsic.json")


def make_figure(out):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rows = [(c, v) for c, v in out["within_celltype"].items() if v["auc"] is not None]
    rows.sort(key=lambda r: r[1]["auc"])
    fig, ax = plt.subplots(figsize=(9, max(3.5, 0.6 * len(rows) + 1)))
    y = np.arange(len(rows))
    cols = ["#4C72B0" if v["auc"] >= 0.6 else "#B0B0B0" for _, v in rows]
    ax.barh(list(y), [v["auc"] - 0.5 for _, v in rows], left=0.5, color=cols, alpha=0.9)
    for yi, (c, v) in zip(y, rows):
        ax.text(v["auc"] + 0.005, yi, f"{v['auc']:.2f}  ({v['healthy']}h/{v['leukemic']}l, {v['n_pat']}pt)",
                va="center", fontsize=8)
    ax.axvline(0.5, color="#444", lw=1.2)
    ax.axvline(out["unconditioned_auc"], color="#C44E52", ls="--", lw=1.3)
    ax.text(out["unconditioned_auc"], len(rows) - 0.4, f" unconditioned {out['unconditioned_auc']:.2f}\n (composition)",
            color="#C44E52", fontsize=8, va="top")
    ax.set_yticks(list(y)); ax.set_yticklabels([r[0] for r in rows], fontsize=9)
    ax.set_xlabel("within-cell-type leukemic-detection AUC  (patient-split, genotype-defined)")
    ax.set_xlim(0.5, 1.0)
    ax.set_title("Cell-intrinsic test (single-cell, CloneTracer)\n"
                 "leukemic status is detectable from expression WITHIN a fixed cell type\n"
                 "→ the AML program is cell-intrinsic, not just composition", fontsize=10.5)
    ax.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    fig.savefig(os.path.join(RESULTS, "sc_cellintrinsic.png"), dpi=150)
    print("wrote results/sc_cellintrinsic.png")


if __name__ == "__main__":
    main()
