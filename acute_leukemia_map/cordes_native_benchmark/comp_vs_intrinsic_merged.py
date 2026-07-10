"""comp_vs_intrinsic (held-out AUC) on the MERGED 35-state InstaPrism composition.

Same machinery as comp_vs_intrinsic_ga2.py, but the composition axis is the
Cordes-style InstaPrism run on the merged 35-state reference (instaprism_theta_merged).
Used to build the merged-35 skew figure's panel C for side-by-side comparison.
"""
from __future__ import annotations

import ast
import json
import sys
from pathlib import Path

import warnings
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

WD = Path("/private/tmp/claude-501/-Users-onur-lumc-Desktop-Antrophic-Hackaton/3a6a4b47-36f5-48c8-b2e4-dc2466127e71/scratchpad/bmm/merged_native")
THETA = WD / "instaprism" / "instaprism_theta_merged.csv"
STATES35 = [str(s) for s in np.load(MAP / "reference_merged_fine.npz", allow_pickle=True)["celltypes"]]
NLEV, PANEL, PREFILTER = 4, 15, 8000


def logit_auc(Xtr, ytr, Xte, yte):
    clf = LogisticRegression(max_iter=300, class_weight="balanced").fit(Xtr, ytr)
    return roc_auc_score(yte, clf.predict_proba(Xte)[:, 1])


def main():
    meta = pd.read_csv(HERE / "method_comparison" / "bayesprism_composition.csv", index_col=0)
    theta = pd.read_csv(THETA, index_col=0)
    rows = pd.read_csv(HERE / "method_comparison" / "aberration_rows.csv")
    rows = rows[rows["name"] != "T-ALL"].reset_index(drop=True)
    rows["samples"] = rows["samples"].apply(ast.literal_eval)

    cnt = load_expanded_symbol_counts()
    samples = [s for s in meta.index if s in cnt.columns and s in theta.index]
    Xlog = np.log1p(cnt[samples].to_numpy(np.float32).T)
    COMP = theta.reindex(samples)[STATES35].to_numpy(float)
    S = {s: i for i, s in enumerate(samples)}
    lineage = meta.reindex(samples)["lineage"].to_numpy()
    is_tall = (meta.reindex(samples)["aberration"].astype(str) == "T-ALL").to_numpy()
    grp = np.where(lineage == "AML", "AML", np.where(is_tall, "TALL", "BALL"))
    lab = L.load_labels().set_index("sample_id")
    cohort = np.array([str(lab.loc[s, "cohort"]) if s in lab.index else "NA" for s in samples])

    def folds(g):
        idx = np.where(grp == g)[0]
        fl = ([(idx[cohort[idx] != c], idx[cohort[idx] == c]) for c in np.unique(cohort[idx])]
              if g == "AML" else
              [(idx[tr], idx[te]) for tr, te in StratifiedKFold(5, shuffle=True, random_state=0).split(idx, np.zeros(len(idx)))])
        cache = []
        for tr, te in fl:
            top = np.argsort(Xlog[tr].var(0))[::-1][:PREFILTER]
            q = Q.QuantileQuantizer(2).fit(Xlog[tr][:, top])
            cache.append((tr, te, q.transform(Xlog[tr][:, top]), q.transform(Xlog[te][:, top])))
        return cache

    cache = {g: folds(g) for g in ["AML", "BALL", "TALL"]}
    results = {}
    for r in rows.itertuples():
        car = np.array([S[s] for s in r.samples if s in S])
        if len(car) < 8:
            continue
        g = grp[car[0]]
        y = np.zeros(len(samples), int); y[car] = 1
        acc = {"comp": [], "both": []}
        for (tr, te, Qtr, Qte) in cache[g]:
            ytr, yte = y[tr], y[te]
            if yte.sum() == 0 or ytr.sum() < 2 or (yte == 0).sum() == 0:
                continue
            keep = COMP[tr].std(0) > 1e-8
            sc = StandardScaler().fit(COMP[tr][:, keep])
            Ctr, Cte = sc.transform(COMP[tr][:, keep]), sc.transform(COMP[te][:, keep])
            cols = MIS.forward_select(Qtr, ytr, NLEV, "cmim", n_select=PANEL, pool_size=400)
            Etr, Ete = V.onehot(Qtr[:, cols], NLEV), V.onehot(Qte[:, cols], NLEV)
            acc["comp"].append(logit_auc(Ctr, ytr, Cte, yte))
            acc["both"].append(logit_auc(np.hstack([Ctr, Etr]), ytr, np.hstack([Cte, Ete]), yte))
        if not acc["comp"]:
            continue
        mc, mb = float(np.mean(acc["comp"])), float(np.mean(acc["both"]))
        ci = float(np.clip(1 - (mc - 0.5) / max(mb - 0.5, 1e-6), 0, 1))
        results[r.name] = dict(group=g, tier=r.tier, n=int(r.n), auc_comp=mc, auc_both=mb, cell_intrinsic_frac=ci)
        print(f"  {r.name:20s} [{g:4s}] comp={mc:.2f} both={mb:.2f} intrinsic={ci:.0%}")
    json.dump(results, open(HERE / "comp_vs_intrinsic_merged.json", "w"), indent=2)
    print(f"saved comp_vs_intrinsic_merged.json ({len(results)} lesions)")


if __name__ == "__main__":
    main()
