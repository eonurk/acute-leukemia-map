"""Answering the original question at molecular-lesion granularity:
how many measurement bits (genes x bits/gene) to diagnose AML?

Diagnosis = recover the molecular profile (tier-1 entity + defining lesions), so
each of ~24 molecular targets gets its own LOCO one-vs-rest bits-frontier
(CMIM selection, 2-bit quantization, UNCORRECTED counts). Then:
  * bits_needed(target) = smallest genes x 2 to reach detection AUC >= 0.90
  * the DIAGNOSTIC BUDGET = the union panel that detects every reachable target
  * bits-vs-target = the honest scaling picture

Outputs results/diagnostic_budget.json and results/diagnostic_budget.png.
"""
from __future__ import annotations
import os, sys, json, time, warnings
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))
import data as D, lesions as L, quantize as Q, mi_select as MIS, validate as V

RESULTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
B, NLEV = 2, 4
SIZES = [1, 2, 3, 5, 8, 12, 20, 30]
PREFILTER = 8000
AUC_THR = 0.90
CMIM_POOL = 400


def _truthy(x):
    return x is True or x == "True" or x == 1 or x == 1.0


def build_targets(labels):
    """Return list of (name, tier, valid_mask, y) aligned to labels row order."""
    T = []
    tier1 = ["PML-RARA", "CBFB-MYH11", "RUNX1-RUNX1T1", "KMT2A", "NUP98",
             "DEK-NUP214", "BCR_ABL1", "GATA2, MECOM", "NPM1", "CEBPA"]
    for e in tier1:
        y = (labels["primary_entity"] == e).to_numpy()
        T.append((e, "tier1 entity", np.ones(len(labels), bool), y))
    for g in L.MDR_GENES:
        col = labels[f"mut_{g}"]
        valid = col.notna().to_numpy()
        T.append((f"{g} (mut)", "tier2 mutation", valid, (col == 1).to_numpy()))
    cyto = ["complex", "minus7_del7q", "del5q", "i17q_del17p", "del12p", "del13q"]
    par = labels["karyo_parseable"].map(_truthy).to_numpy()
    for c in cyto:
        y = labels[f"cyto_{c}"].map(_truthy).to_numpy()
        T.append((f"{c} (cyto)", "tier3 cytogenetic", par, y))
    return T


def prefilter_quantize(Xtr_log, Xte_log):
    top = np.argsort(Xtr_log.var(0))[::-1][:PREFILTER]
    q = Q.QuantileQuantizer(B).fit(Xtr_log[:, top])
    return top, q.transform(Xtr_log[:, top]), q.transform(Xte_log[:, top])


def main():
    t0 = time.time()
    X, genes, samples = D.load_counts("uncorrected")
    Xlog = np.log1p(X)
    labels = L.load_labels().set_index("sample_id").reindex(samples).reset_index()
    cohort = labels["cohort"].to_numpy()
    targets = build_targets(labels)
    folds = [(np.where(cohort != c)[0], np.where(cohort == c)[0]) for c in np.unique(cohort)]

    # precompute prefiltered quantized matrices per fold (target-independent)
    fold_cache = []
    for tr, te in folds:
        top, Qtr, Qte = prefilter_quantize(Xlog[tr], Xlog[te])
        fold_cache.append((tr, te, top, Qtr, Qte))
    print(f"prefiltered+quantized {len(folds)} folds ({time.time()-t0:.0f}s)")

    results = {}
    for name, tier, valid, y in targets:
        auc_by_size = {s: [] for s in SIZES}
        nfold = 0
        for (tr, te, top, Qtr, Qte) in fold_cache:
            trv = tr[valid[tr]]; tev = te[valid[te]]
            ytr = y[trv]; yte = y[tev]
            if yte.sum() == 0 or ytr.sum() < 2 or (~yte).sum() == 0:
                continue
            nfold += 1
            # rows of the cached quantized matrices for valid samples of this fold
            Qtr_v = Qtr[valid[tr]]; Qte_v = Qte[valid[te]]
            cols = MIS.forward_select(Qtr_v, ytr.astype(int), NLEV, "cmim",
                                      n_select=max(SIZES), pool_size=CMIM_POOL)
            for s in SIZES:
                c = cols[:s]
                pred = V.fit_predict_panel(Qtr_v[:, c], ytr.astype(int), Qte_v[:, c], NLEV)
                # detection score = P(class 1); reuse logistic proba via decision — use accuracy fallback
                auc_by_size[s].append(_auc(Qtr_v[:, c], ytr.astype(int), Qte_v[:, c], yte.astype(int)))
        means = {s: (float(np.mean(v)) if v else None) for s, v in auc_by_size.items()}
        reach = next((s * B for s in SIZES if means[s] is not None and means[s] >= AUC_THR), None)
        maxauc = max([m for m in means.values() if m is not None], default=None)
        results[name] = dict(tier=tier, n_pos=int(y[valid].sum()), n_folds=nfold,
                             bits_needed=reach, genes_needed=(reach // B if reach else None),
                             max_auc=maxauc, auc_by_size=means)
        print(f"  {name:22s} n+={int(y[valid].sum()):3d} folds={nfold} "
              f"maxAUC={maxauc:.2f} bits->0.90={reach if reach else '>60'}  ({time.time()-t0:.0f}s)")

    budget = union_panel(Xlog, genes, labels, targets, results)
    out = dict(auc_threshold=AUC_THR, bits_per_gene=B, targets=results, budget=budget)
    json.dump(out, open(os.path.join(RESULTS, "diagnostic_budget.json"), "w"), indent=2)
    make_figure(out)
    print(f"\nsaved results/diagnostic_budget.json  ({time.time()-t0:.0f}s)")


def _auc(Qtr, ytr, Qte, yte):
    from sklearn.linear_model import LogisticRegression
    Xtr = V.onehot(Qtr, NLEV); Xte = V.onehot(Qte, NLEV)
    clf = LogisticRegression(max_iter=200, class_weight="balanced").fit(Xtr, ytr)
    return roc_auc_score(yte, clf.predict_proba(Xte)[:, 1])


def union_panel(Xlog, genes, labels, targets, results):
    """Full-data union panel covering every target that reached AUC 0.90."""
    top = np.argsort(Xlog.var(0))[::-1][:PREFILTER]
    q = Q.QuantileQuantizer(B).fit(Xlog[:, top]); Qall = q.transform(Xlog[:, top])
    union = set(); covered = []
    for name, tier, valid, y in targets:
        r = results[name]
        if r["genes_needed"] is None:
            continue
        yv = y[valid].astype(int); Qv = Qall[valid]
        cols = MIS.forward_select(Qv, yv, NLEV, "cmim",
                                  n_select=r["genes_needed"], pool_size=CMIM_POOL)
        union.update(top[cols].tolist()); covered.append(name)
    not_covered = [n for (n, _, _, _) in targets if results[n]["genes_needed"] is None]
    return dict(n_unique_genes=len(union), total_bits=len(union) * B,
                covered=covered, not_covered=not_covered,
                ensembl=[str(genes[g]).split(".")[0] for g in sorted(union)])


def make_figure(out):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    tiers = {"tier1 entity": "#4C72B0", "tier2 mutation": "#DD8452", "tier3 cytogenetic": "#55A868"}
    rows = [(n, d) for n, d in out["targets"].items()]
    CAP = 66
    rows.sort(key=lambda r: (r[1]["bits_needed"] or CAP))
    names = [r[0] for r in rows]
    vals = [r[1]["bits_needed"] or CAP for r in rows]
    cols = [tiers[r[1]["tier"]] for r in rows]
    fig, ax = plt.subplots(figsize=(9.5, 8))
    y = range(len(rows))
    ax.barh(list(y), vals, color=cols, alpha=0.9)
    for yi, r in zip(y, rows):
        b = r[1]["bits_needed"]
        lab = (f"{r[1]['genes_needed']}g = {b}b" if b else f">30g  (maxAUC {r[1]['max_auc']:.2f})")
        ax.text((r[1]["bits_needed"] or CAP) + 0.5, yi, lab, va="center", fontsize=8)
    ax.axvline(CAP, color="#888", ls=":", lw=1)
    ax.set_yticks(list(y)); ax.set_yticklabels(names, fontsize=8.5)
    ax.set_xlabel("bits to detect at AUC 0.90  (genes x 2 bits, LOCO, uncorrected)")
    ax.set_xlim(0, CAP + 12)
    b = out["budget"]
    ax.set_title(f"Bits to diagnose AML at molecular granularity\n"
                 f"union diagnostic panel = {b['n_unique_genes']} genes = {b['total_bits']} bits, "
                 f"covers {len(b['covered'])}/{len(rows)} targets", fontsize=11)
    handles = [plt.Rectangle((0,0),1,1,color=c) for c in tiers.values()]
    ax.legend(handles, list(tiers.keys()), loc="lower right", fontsize=9)
    ax.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    fig.savefig(os.path.join(RESULTS, "diagnostic_budget.png"), dpi=150)
    print("wrote results/diagnostic_budget.png")


if __name__ == "__main__":
    main()
