"""Is each lesion's bulk signature cell-intrinsic or compositional?

For each lesion, LOCO, compare three detectors on held-out cohorts:
  comp  : cell-type composition scores (van Galen) + blast%  -> how much is mixture?
  expr  : 2-bit CMIM gene panel                              -> the bulk signature
  both  : composition + expression                           -> does expression ADD?

  cell-intrinsic gain      = AUC(both) - AUC(comp)   (signal expression adds beyond mix)
  compositional fraction   = (AUC_comp-0.5) / (AUC_both-0.5)
  cell-intrinsic fraction  = 1 - compositional fraction

Interpretation: if composition alone already predicts the lesion (comp ~ both), the
bulk signature is a mixture artifact (redundant with flow); if expression adds a lot,
there is a real residual program in the cells.

CAVEAT: composition scores are themselves expression-derived and coarse (9 axes) — this
is a strong first pass, not the single-cell gold standard.
"""
from __future__ import annotations
import os, sys, json, time, warnings
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))
import data as D, lesions as L, quantize as Q, mi_select as MIS, validate as V
from run_diagnostic_budget import build_targets, prefilter_quantize

RESULTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
B, NLEV, PANEL = 2, 4, 15
COMP_COLS = ["HSC-like score", "Progenitor-like score", "GMP-like score",
             "Promonocyte-like score", "Monocyte-like score", "cDC-like score",
             "CD8+ T-cell & NK cell score", "HLA I score", "HLA II score"]


def logit_auc(Xtr, ytr, Xte, yte):
    clf = LogisticRegression(max_iter=300, class_weight="balanced").fit(Xtr, ytr)
    return roc_auc_score(yte, clf.predict_proba(Xte)[:, 1])


def main():
    t0 = time.time()
    X, genes, samples = D.load_counts("uncorrected")
    Xlog = np.log1p(X)
    labels = L.load_labels().set_index("sample_id").reindex(samples).reset_index()
    cohort = labels["cohort"].to_numpy()

    scores = pd.read_csv(os.path.join(L.AML, "scores.csv")).set_index("sample_id").reindex(samples)
    COMP = scores[COMP_COLS].to_numpy(dtype=float)
    meta = pd.read_csv(os.path.join(L.AML, "meta.csv")).set_index("sample_id").reindex(samples)
    blast = pd.to_numeric(meta["blasts"], errors="coerce").to_numpy()
    COMP = np.column_stack([COMP, blast])  # +blast% (has NaN, imputed per fold)

    targets = build_targets(labels)
    folds = [(np.where(cohort != c)[0], np.where(cohort == c)[0]) for c in np.unique(cohort)]
    cache = [(tr, te) + prefilter_quantize(Xlog[tr], Xlog[te]) for tr, te in folds]
    print(f"setup done ({time.time()-t0:.0f}s)")

    results = {}
    for name, tier, valid, y in targets:
        acc = {k: [] for k in ["comp", "expr", "both"]}
        for (tr, te, topg, Qtr, Qte) in cache:
            trv = tr[valid[tr]]; tev = te[valid[te]]
            ytr, yte = y[trv].astype(int), y[tev].astype(int)
            if yte.sum() == 0 or ytr.sum() < 2 or (~yte.astype(bool)).sum() == 0:
                continue
            # composition features (impute blast with train median, standardize on train)
            Ctr, Cte = COMP[trv].copy(), COMP[tev].copy()
            med = np.nanmedian(Ctr[:, -1])
            for Cm in (Ctr, Cte):
                Cm[np.isnan(Cm[:, -1]), -1] = med
            sc = StandardScaler().fit(Ctr); Ctr, Cte = sc.transform(Ctr), sc.transform(Cte)
            # expression panel (CMIM on prefiltered quantized train rows for valid samples)
            Qtr_v, Qte_v = Qtr[valid[tr]], Qte[valid[te]]
            cols = MIS.forward_select(Qtr_v, ytr, NLEV, "cmim", n_select=PANEL, pool_size=400)
            Etr, Ete = V.onehot(Qtr_v[:, cols], NLEV), V.onehot(Qte_v[:, cols], NLEV)
            acc["comp"].append(logit_auc(Ctr, ytr, Cte, yte))
            acc["expr"].append(logit_auc(Etr, ytr, Ete, yte))
            acc["both"].append(logit_auc(np.hstack([Ctr, Etr]), ytr, np.hstack([Cte, Ete]), yte))
        if not acc["comp"]:
            continue
        m = {k: float(np.mean(v)) for k, v in acc.items()}
        gain = m["both"] - m["comp"]
        denom = max(m["both"] - 0.5, 1e-6)
        comp_frac = float(np.clip((m["comp"] - 0.5) / denom, 0, 1))
        results[name] = dict(tier=tier, n_pos=int(y[valid].sum()), n_folds=len(acc["comp"]),
                             auc_comp=m["comp"], auc_expr=m["expr"], auc_both=m["both"],
                             cell_intrinsic_gain=gain, compositional_frac=comp_frac,
                             cell_intrinsic_frac=1 - comp_frac)
        print(f"  {name:22s} comp={m['comp']:.2f} expr={m['expr']:.2f} both={m['both']:.2f} "
              f"gain={gain:+.2f} comp%={comp_frac:.0%}  ({time.time()-t0:.0f}s)")

    json.dump(results, open(os.path.join(RESULTS, "cell_intrinsic.json"), "w"), indent=2)
    make_figure(results)
    print(f"\nsaved results/cell_intrinsic.json ({time.time()-t0:.0f}s)")


def make_figure(res):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    TCOL = {"tier1 entity": "#4C72B0", "tier2 mutation": "#DD8452", "tier3 cytogenetic": "#55A868"}
    # show lesions with a real bulk signature (both >= 0.75), sorted by cell-intrinsic gain
    rows = [(n.split(" (")[0], v) for n, v in res.items() if v["auc_both"] >= 0.75]
    rows.sort(key=lambda r: r[1]["cell_intrinsic_gain"])
    fig, ax = plt.subplots(figsize=(10, max(4, 0.42 * len(rows))))
    y = np.arange(len(rows))
    for yi, (nm, v) in zip(y, rows):
        comp = v["auc_comp"] - 0.5
        gain = max(v["auc_both"] - v["auc_comp"], 0)
        ax.barh(yi, comp, color="#9E9E9E", alpha=0.85)
        ax.barh(yi, gain, left=comp, color=TCOL[v["tier"]], alpha=0.95)
        ax.text(comp + gain + 0.006, yi, f"{v['cell_intrinsic_frac']:.0%} intrinsic",
                va="center", fontsize=8)
    ax.set_yticks(y); ax.set_yticklabels([r[0] for r in rows], fontsize=9)
    ax.set_xlabel("detection signal above chance  (AUC − 0.5)")
    ax.set_title("Cell-intrinsic vs compositional: what drives each bulk AML signature?\n"
                 "grey = explained by cell-type composition + blast%   |   "
                 "color = cell-intrinsic (expression beyond composition)", fontsize=10.5)
    h = [plt.Rectangle((0,0),1,1,color="#9E9E9E")] + [plt.Rectangle((0,0),1,1,color=c) for c in TCOL.values()]
    ax.legend(h, ["compositional"] + [t.replace(" entity","").replace("tier","T") for t in TCOL],
              loc="lower right", fontsize=8)
    ax.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    fig.savefig(os.path.join(RESULTS, "cell_intrinsic.png"), dpi=150)
    print("wrote results/cell_intrinsic.png")


if __name__ == "__main__":
    main()
