"""Merge the BoneMarrowMap reference (26 states) with thymic early-T states (Park thymus)
into one NNLS reference: adds ETP-T / DN-T / DP-T / T-entry so T-ALL maps to its true arrest.
Outputs reference_merged_fine.npz (CP10k signatures, symbol genes, 30 states).
"""
from __future__ import annotations
import os, numpy as np, pandas as pd, anndata as ad, scipy.sparse as sp
import sys as _sys, pathlib as _pathlib
_sys.path.insert(0, str(_pathlib.Path(__file__).resolve().parents[1] / "src"))
from paths import BMM_WORK  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
S = str(BMM_WORK)
THYRAW = S + "/thymus.h5ad"
TCSV = S + "/HTA08.v01.A06.Science_human_tcells.csv"
ETMAP = {"DN(early)": "ETP-T", "DN(P)": "DN-T", "DN(Q)": "DN-T",
         "DP(P)": "DP-T", "DP(Q)": "DP-T"}   # drop αβT(entry): broad transitional state -> absorber


def uniq_first(var):
    seen, keep = {}, []
    for i, g in enumerate(var):
        if g not in seen:
            seen[g] = i; keep.append(i)
    return np.array(keep), np.array([var[i] for i in keep])


def main():
    bmm = np.load(os.path.join(HERE, "reference_bmm_fine.npz"), allow_pickle=True)
    bkeep, bgenes = uniq_first(np.array([str(g) for g in bmm["genes"]]))
    bsig = bmm["sig"][bkeep]; bstates = [str(c) for c in bmm["celltypes"]]

    T = ad.read_h5ad(THYRAW, backed="r")
    tkeep, tgenes = uniq_first(np.array([str(g) for g in T.var_names]))
    csv = pd.read_csv(TCSV).set_index("index")["cell types"]
    tstate = np.array([ETMAP.get(csv.get(str(b), ""), "") for b in T.obs_names])
    tstates = sorted(set(ETMAP.values()))
    tsig = np.zeros((len(tgenes), len(tstates)))
    for j, st in enumerate(tstates):
        idx = np.where(tstate == st)[0]
        acc = np.zeros(len(tkeep));
        for k in range(0, len(idx), 20000):
            X = T[idx[k:k + 20000]].to_memory().X
            X = X.toarray() if sp.issparse(X) else np.asarray(X)
            acc += np.asarray(X)[:, tkeep].sum(0)
        tsig[:, j] = acc / (acc.sum() + 1e-9) * 1e4          # CP10k pseudobulk
        print(f"  thymus {st:9s} n={len(idx)}")

    shared = np.array(sorted(set(bgenes) & set(tgenes)))
    bp = {g: i for i, g in enumerate(bgenes)}; tp = {g: i for i, g in enumerate(tgenes)}
    sig = np.column_stack([bsig[[bp[g] for g in shared]], tsig[[tp[g] for g in shared]]])
    states = bstates + tstates
    np.savez_compressed(os.path.join(HERE, "reference_merged_fine.npz"),
                        sig=sig.astype(np.float32), genes=shared, celltypes=np.array(states))
    print(f"\nsaved reference_merged_fine.npz  {sig.shape} (genes x {len(states)} states): "
          f"{len(bstates)} BMM + {len(tstates)} thymic-T")


if __name__ == "__main__":
    main()
