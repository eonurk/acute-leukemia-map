"""Synthesis: composition vs cell-intrinsic, on the BayesPrism differentiation composition.

The map shows WHICH differentiation state each aberration resembles. This asks: how much of
each aberration's detectability is that composition, vs a program in the cells BEYOND it?
Per aberration (within lineage), held-out:
  AUC(composition)          -> the differentiation identity alone
  AUC(composition + expr)   -> + a CMIM expression panel
  cell_intrinsic_frac = 1 - (AUC_comp-0.5)/(AUC_both-0.5)
AML: leave-one-cohort-out (5 cohorts). ALL: stratified 5-fold (single cohort).
By default outputs acute_leukemia_map/comp_vs_intrinsic.json.  ``COMPOSITION``
and ``OUT_COMP_VS_INTRINSIC`` make reference ablations non-destructive.
"""
from __future__ import annotations
import os, sys, json, warnings
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "src"))
import annotations as A
import lesions as L, quantize as Q, mi_select as MIS, validate as V
from make_map import MIN_N

B, NLEV, PANEL, PREFILTER = 2, 4, 15, 8000


def logit_auc(Xtr, ytr, Xte, yte):
    clf = LogisticRegression(max_iter=300, class_weight="balanced").fit(Xtr, ytr)
    return roc_auc_score(yte, clf.predict_proba(Xte)[:, 1])


def main():
    composition_path = os.environ.get("COMPOSITION", os.path.join(HERE, "composition.csv"))
    output_path = os.environ.get("OUT_COMP_VS_INTRINSIC", os.path.join(HERE, "comp_vs_intrinsic.json"))
    comp = pd.read_csv(composition_path, index_col=0)
    A.validate_composition(comp)
    df = pd.read_csv(os.path.join(ROOT, "RNA-seq", "combined_with_ALL_counts.csv"), index_col=0)
    samples = [s for s in comp.index if s in df.columns]
    comp = comp.loc[samples]
    Xlog = np.log1p(df[samples].to_numpy(dtype=np.float32).T)         # samples x genes
    COMP, _ = A.composition_matrix(comp, view="fine")
    lin = comp["lineage"].to_numpy()
    lab = L.load_labels().set_index("sample_id")
    cohort = np.array([str(lab.loc[s, "cohort"]) if s in lab.index else "ALL" for s in samples])

    # per-lineage folds (cache prefilter+quantize)
    def make_folds(mask):
        idx = np.where(mask)[0]
        if lin[idx][0] == "AML":
            return [(idx[cohort[idx] != c], idx[cohort[idx] == c]) for c in np.unique(cohort[idx])]
        skf = StratifiedKFold(5, shuffle=True, random_state=0)
        return [(idx[tr], idx[te]) for tr, te in skf.split(idx, np.zeros(len(idx)))]

    folds = {"AML": make_folds(lin == "AML"), "ALL": make_folds(lin == "ALL")}
    cache = {}
    for lg, fl in folds.items():
        cache[lg] = []
        for tr, te in fl:
            top = np.argsort(Xlog[tr].var(0))[::-1][:PREFILTER]
            q = Q.QuantileQuantizer(B).fit(Xlog[tr][:, top])
            cache[lg].append((tr, te, top, q.transform(Xlog[tr][:, top]), q.transform(Xlog[te][:, top])))

    # aberration -> boolean carrier vector (over `samples`), within lineage
    S = {s: i for i, s in enumerate(samples)}
    aml = lin == "AML"; allx = lin == "ALL"
    targets = []
    for e in A.TIER1_ENTITIES:
        y = np.array([aml[i] and str(lab.loc[samples[i], "primary_entity"]) == e if samples[i] in lab.index else False for i in range(len(samples))])
        targets.append(("AML", "AML entity", e, y))
    for g in L.MDR_GENES:
        y = np.array([aml[i] and samples[i] in lab.index and lab.loc[samples[i], f"mut_{g}"] == 1 for i in range(len(samples))])
        targets.append(("AML", "MDR mutation", g, y))
    for c in A.CYTO_FLAGS:
        y = np.array([aml[i] and samples[i] in lab.index and A.truthy(lab.loc[samples[i], f"cyto_{c}"]) for i in range(len(samples))])
        targets.append(("AML", "MDS cytogenetics", A.CYTO_DISPLAY[c], y))
    for sub in comp.loc[allx, "aberration"].value_counts().index:
        if sub in A.EXCLUDED_ALL_SUBTYPES:
            continue
        y = np.array([allx[i] and comp["aberration"].iloc[i] == sub for i in range(len(samples))])
        tier = "T-ALL subtype" if str(sub) == "T-ALL" else "B-ALL subtype"
        targets.append(("ALL", tier, sub, y))

    results = {}
    for lg, tier, name, y in targets:
        if y.sum() < MIN_N:
            continue
        ac = {"comp": [], "both": []}
        for (tr, te, top, Qtr, Qte) in cache[lg]:
            ytr, yte = y[tr].astype(int), y[te].astype(int)
            if yte.sum() == 0 or ytr.sum() < 2 or (~yte.astype(bool)).sum() == 0:
                continue
            Ctr = StandardScaler().fit(COMP[tr]); Cte = Ctr.transform(COMP[te]); Ctr = Ctr.transform(COMP[tr])
            cols = MIS.forward_select(Qtr, ytr, NLEV, "cmim", n_select=PANEL, pool_size=400)
            Etr, Ete = V.onehot(Qtr[:, cols], NLEV), V.onehot(Qte[:, cols], NLEV)
            ac["comp"].append(logit_auc(Ctr, ytr, Cte, yte))
            ac["both"].append(logit_auc(np.hstack([Ctr, Etr]), ytr, np.hstack([Cte, Ete]), yte))
        if not ac["comp"]:
            continue
        mc, mb = float(np.mean(ac["comp"])), float(np.mean(ac["both"]))
        ci = float(np.clip(1 - (mc - 0.5) / max(mb - 0.5, 1e-6), 0, 1))
        results[name] = dict(lineage=lg, tier=tier, n_pos=int(y.sum()), auc_comp=mc,
                             auc_both=mb, cell_intrinsic_frac=ci)
        print(f"  {name:20s} [{lg}] n={int(y.sum()):3d} comp={mc:.2f} both={mb:.2f} intrinsic={ci:.0%}")
    with open(output_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nsaved {output_path}")


if __name__ == "__main__":
    main()
