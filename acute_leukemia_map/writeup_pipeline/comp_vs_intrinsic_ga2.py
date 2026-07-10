"""Composition vs cell-intrinsic (held-out AUC) on InstaPrism 27-state GA2 composition.

The magnitude variance-partition is unusable on 27 collinear states (cond(Pi'Pi)~5e4;
ridge collapses every driver to frac_comp~0.31). The robust, discriminative measure
is DETECTABILITY: within a lesion's own sublineage, can composition alone separate
carriers, and does an expression panel add?

  comp : InstaPrism 27 cell-state fractions  -> differentiation identity
  both : composition + CMIM 2-bit expr panel -> + a program in the cells
  cell_intrinsic_frac = 1 - (AUC_comp-0.5)/(AUC_both-0.5)

Contrasts are WITHIN sublineage (AML / B-ALL / T-ALL) so T-ALL subtypes are compared
against other T-ALL. All 27 states kept (thymic informative for T-ALL; near-constant
thymic columns dropped per fold for AML). AML: leave-one-cohort-out; ALL: 5-fold.
"""
from __future__ import annotations

import ast
import json
import os
import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

HERE = Path(__file__).resolve().parent
MAP = HERE.parent
ROOT = MAP.parent
sys.path.insert(0, str(MAP))
sys.path.insert(0, str(ROOT / "src"))
from bulk_matrix import load_expanded_symbol_counts  # noqa: E402
import lesions as L, quantize as Q, mi_select as MIS, validate as V  # noqa: E402

STATES27 = ["BMT", "CD4", "CD8", "cDC", "ClassicalMono", "CLP", "CMP", "DN1", "DN2",
            "DN3", "DP_CD3min", "DP_CD3plus", "EoBasoMast", "Erythroid", "HSC",
            "ImmatureB", "ISP", "LMPP", "MatureB", "MKP", "MPP", "NK",
            "NonClassicalMono", "pDC", "Plasma", "PreB", "ProB"]
NLEV, PANEL, PREFILTER = 4, 15, 8000


def logit_auc(Xtr, ytr, Xte, yte):
    clf = LogisticRegression(max_iter=300, class_weight="balanced").fit(Xtr, ytr)
    return roc_auc_score(yte, clf.predict_proba(Xte)[:, 1])


def main():
    comp = pd.read_csv(HERE / "method_comparison" / "bayesprism_composition.csv", index_col=0)
    rows = pd.read_csv(HERE / "method_comparison" / "aberration_rows.csv")
    rows = rows[rows["name"] != "T-ALL"].reset_index(drop=True)
    rows["samples"] = rows["samples"].apply(ast.literal_eval)

    cnt = load_expanded_symbol_counts()
    samples = [s for s in comp.index if s in cnt.columns]
    comp = comp.loc[samples]
    Xlog = np.log1p(cnt[samples].to_numpy(np.float32).T)      # samples x genes
    COMP = comp[STATES27].to_numpy(float)
    S = {s: i for i, s in enumerate(samples)}

    # sublineage group per sample: AML / BALL / TALL
    lineage = comp["lineage"].to_numpy()
    is_tall = (comp["aberration"].astype(str) == "T-ALL").to_numpy()
    grp = np.where(lineage == "AML", "AML", np.where(is_tall, "TALL", "BALL"))
    lab = L.load_labels().set_index("sample_id")
    cohort = np.array([str(lab.loc[s, "cohort"]) if s in lab.index else "NA" for s in samples])

    # folds + prefilter/quantize cache per group
    def group_folds(g):
        idx = np.where(grp == g)[0]
        if g == "AML":
            fl = [(idx[cohort[idx] != c], idx[cohort[idx] == c]) for c in np.unique(cohort[idx])]
        else:
            skf = StratifiedKFold(5, shuffle=True, random_state=0)
            fl = [(idx[tr], idx[te]) for tr, te in skf.split(idx, np.zeros(len(idx)))]
        cache = []
        for tr, te in fl:
            top = np.argsort(Xlog[tr].var(0))[::-1][:PREFILTER]
            q = Q.QuantileQuantizer(2).fit(Xlog[tr][:, top])
            cache.append((tr, te, top, q.transform(Xlog[tr][:, top]), q.transform(Xlog[te][:, top])))
        return cache

    cache = {g: group_folds(g) for g in ["AML", "BALL", "TALL"]}
    print(f"samples={len(samples)}  AML={(grp=='AML').sum()} BALL={(grp=='BALL').sum()} TALL={(grp=='TALL').sum()}")

    results = {}
    for r in rows.itertuples():
        car = np.array([S[s] for s in r.samples if s in S])
        if len(car) < 8:
            continue
        g = grp[car[0]]
        y = np.zeros(len(samples), int); y[car] = 1
        acc = {"comp": [], "both": []}
        for (tr, te, top, Qtr, Qte) in cache[g]:
            ytr, yte = y[tr], y[te]
            if yte.sum() == 0 or ytr.sum() < 2 or (yte == 0).sum() == 0:
                continue
            Ctr, Cte = COMP[tr], COMP[te]
            keep = Ctr.std(0) > 1e-8
            sc = StandardScaler().fit(Ctr[:, keep])
            Ctr2, Cte2 = sc.transform(Ctr[:, keep]), sc.transform(Cte[:, keep])
            cols = MIS.forward_select(Qtr, ytr, NLEV, "cmim", n_select=PANEL, pool_size=400)
            Etr, Ete = V.onehot(Qtr[:, cols], NLEV), V.onehot(Qte[:, cols], NLEV)
            acc["comp"].append(logit_auc(Ctr2, ytr, Cte2, yte))
            acc["both"].append(logit_auc(np.hstack([Ctr2, Etr]), ytr, np.hstack([Cte2, Ete]), yte))
        if not acc["comp"]:
            continue
        mc, mb = float(np.mean(acc["comp"])), float(np.mean(acc["both"]))
        ci = float(np.clip(1 - (mc - 0.5) / max(mb - 0.5, 1e-6), 0, 1))
        results[r.name] = dict(group=g, tier=r.tier, n=int(r.n), auc_comp=mc, auc_both=mb,
                               cell_intrinsic_frac=ci)
        print(f"  {r.name:20s} [{g:4s}] n={int(r.n):3d} comp={mc:.2f} both={mb:.2f} intrinsic={ci:.0%}")

    json.dump(results, open(HERE / "comp_vs_intrinsic_ga2.json", "w"), indent=2)
    print(f"\nsaved comp_vs_intrinsic_ga2.json ({len(results)} lesions)")


if __name__ == "__main__":
    main()
