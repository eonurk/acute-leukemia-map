"""Build a FINE hematopoiesis signature from BoneMarrowMap (Zeng et al., 55 states).

Replaces the coarse 14-type atlas reference. Same output format as build_reference.py
(reference_fine.npz: sig genes x states, ensembl genes, state names), so deconvolve.py can
swap references. Signatures are per-state mean of LINEAR expression (expm1 of log-normalized).

Run after bmm.h5ad finishes downloading. Auto-detects the cell-state annotation column;
override with the STATE_COL env var if needed.
"""
from __future__ import annotations
import os, sys, numpy as np, anndata as ad, scipy.sparse as sp
import sys as _sys, pathlib as _pathlib
_sys.path.insert(0, str(_pathlib.Path(__file__).resolve().parents[1] / "src"))
from paths import BMM_WORK  # noqa: E402

BMM = str(BMM_WORK / "bmm.h5ad")
OUT = os.path.dirname(os.path.abspath(__file__))
MINCELLS = 50

# curated grouping of the 55 BMM states -> ~26 identifiable states (keeps the informative
# B, myeloid, HSPC ladders; merges redundant mature T/NK/erythroblast/DC subsets).
GROUPS = {
    "HSC": "HSC", "MPP-MkEry": "MPP-MkEry", "MPP-MyLy": "MPP-MyLy", "LMPP": "LMPP",
    "MLP": "MLP", "MLP-II": "MLP", "CLP": "CLP", "Cycling Progenitor": "Cycling-Prog",
    "Early GMP": "GMP", "GMP-Cycle": "GMP", "GMP-Neut": "GMP-Neut", "GMP-Mono": "GMP-Mono",
    "Early ProMono": "ProMono", "Late ProMono": "ProMono", "CD14 Mono": "Mono",
    "CD16 Mono": "Mono", "EoBasoMast Precursor": "EoBasoMast",
    "MEP": "MEP", "BFU-E": "Early-Ery", "CFU-E": "Early-Ery", "Pro-Erythroblast": "Early-Ery",
    "Basophilic Erythroblast": "Late-Ery", "Polychromatic Erythroblast": "Late-Ery",
    "Orthochromatic Erythroblast": "Late-Ery", "Megakaryocyte": "Mega",
    "Megakaryocyte Precursor": "Mega",
    "cDC1": "cDC", "cDC2": "cDC", "Pre-cDC": "cDC", "ASDC": "cDC",
    "pDC": "pDC", "Pre-pDC": "pDC", "Pre-pDC Cycling": "pDC",
    "Pre-ProB": "Pre-ProB", "Pro-B VDJ": "Pro-B", "Pro-B Cycling": "Pro-B",
    "Large Pre-B": "Pre-B", "Small Pre-B": "Pre-B", "Immature B": "Immature-B",
    "Mature B": "Mature-B", "Plasma Cell": "Plasma",
    "CD4 Naive": "CD4-Naive", "CD4 Central Memory": "CD4-Mem", "CD4 Effector Memory": "CD4-Mem",
    "CD4 Regulatory": "Treg", "CD8 Naive": "CD8-Naive", "CD8 Central Memory": "CD8-Mem",
    "CD8 Effector Memory 1": "CD8-Mem", "CD8 Effector Memory 2": "CD8-Mem",
    "CD8 Tissue Resident Memory": "CD8-Mem", "T Proliferating": "CD8-Mem",
    "NK": "NK", "NK CD56high": "NK-CD56hi", "NK Proliferating": "NK",
    "Stromal": None,
}


def pick_state_col(obs):
    return os.environ.get("STATE_COL", "CellType")


def _pick_state_col_auto(obs):
    # prefer a categorical/object column with 20-70 categories that looks like cell states
    cands = []
    for c in obs.columns:
        s = obs[c]
        if s.dtype == object or str(s.dtype).startswith("cat"):
            n = s.nunique()
            if 15 <= n <= 80 and not any(k in c.lower() for k in ["donor", "sample", "batch", "mutation", "patient", "study"]):
                cands.append((n, c))
    cands.sort(reverse=True)
    return cands[0][1] if cands else None


def main():
    A = ad.read_h5ad(BMM, backed="r")
    print("BMM:", A.shape)
    print("obs columns + cardinality:")
    for c in A.obs.columns:
        try:
            print(f"   {c:40s} {A.obs[c].nunique()}  e.g. {list(map(str, A.obs[c].dropna().unique()[:4]))}")
        except Exception:
            pass
    col = pick_state_col(A.obs)
    print(f"\n--> using cell-state column: {col}")
    if col is None:
        sys.exit("no suitable cell-state column found; set STATE_COL")

    var = np.array([str(g) for g in A.var_names])
    print("var example:", list(var[:4]))
    ct_raw = A.obs[col].astype(str).values
    # apply curated grouping (fall back to raw label if unmapped)
    ct = np.array([GROUPS.get(c, c) if GROUPS.get(c, c) is not None else "__drop__" for c in ct_raw])
    states = sorted(s for s in set(ct) if s != "__drop__" and (ct == s).sum() >= MINCELLS)

    # BMM X is RAW counts -> per-state pseudobulk, then CP10k linear (mixture-linear scale)
    sig = np.zeros((len(var), len(states)), dtype=np.float64)
    for j, s in enumerate(states):
        idx = np.where(ct == s)[0]
        acc = np.zeros(len(var)); n = 0
        for k in range(0, len(idx), 20000):
            X = A[idx[k:k + 20000]].to_memory().X
            X = X.toarray() if sp.issparse(X) else np.asarray(X)
            acc += np.asarray(X).sum(0); n += X.shape[0]
        sig[:, j] = acc / (acc.sum() + 1e-9) * 1e4          # CP10k pseudobulk
        print(f"  {s:38s} n={n:7d}")

    out = os.environ.get("OUTNAME", "reference_bmm.npz")
    np.savez_compressed(os.path.join(OUT, out),
                        sig=sig.astype(np.float32), genes=var, celltypes=np.array(states))
    print(f"\nsaved {out}  {sig.shape} (genes[SYMBOL] x {len(states)} states)")


if __name__ == "__main__":
    main()
