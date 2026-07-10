"""Export MuSiC inputs with BMM + Cordes early-T cells."""
from __future__ import annotations

import os
import sys

import anndata as ad
import numpy as np
import pandas as pd
import scipy.io as sio
import scipy.sparse as sp
import sys as _sys, pathlib as _pathlib
_sys.path.insert(0, str(_pathlib.Path(__file__).resolve().parents[1] / "src"))
from paths import BMM_WORK  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
S = str(BMM_WORK)
BMM = S + "/bmm.h5ad"
WD = os.environ.get("MUSIC_WD", S + "/music_cordes")
os.makedirs(WD, exist_ok=True)
PER_STATE = 250
sys.path.insert(0, HERE)
from build_fine_reference import GROUPS
from bulk_matrix import load_expanded_symbol_counts
from cordes_cells import COUNTS as CORDES_COUNTS, GENES as CORDES_GENES, LABELS as CORDES_LABELS, ensure_cordes_tdev_cells
from export_instaprism_merged import CC, SEX, OTHER, uniq_first

CLUSTER = {
    **{s: "Stem" for s in ["HSC", "MPP-MkEry", "MPP-MyLy", "LMPP", "MLP", "CLP", "Cycling-Prog"]},
    **{s: "Myeloid" for s in ["GMP", "GMP-Neut", "GMP-Mono", "ProMono", "Mono", "EoBasoMast", "cDC", "pDC"]},
    **{s: "Ery" for s in ["MEP", "Early-Ery", "Late-Ery", "Mega"]},
    **{s: "Bcell" for s in ["Pre-ProB", "Pro-B", "Pre-B", "Immature-B", "Mature-B", "Plasma"]},
    **{s: "TNK" for s in ["ETP-T", "DN-T", "DP-T", "CD4-Naive", "CD4-Mem", "Treg", "CD8-Naive", "CD8-Mem", "NK", "NK-CD56hi"]},
}


def clean_genes(genes):
    return np.array([g for g in genes if not (g.startswith(("RPL", "RPS", "MRPL", "MRPS", "MT-")) or g in CC or g in SEX or g in OTHER)])


def main() -> None:
    rng = np.random.default_rng(0)
    ensure_cordes_tdev_cells(per_state=600)

    a = ad.read_h5ad(BMM, backed="r")
    bkeep, bvar = uniq_first(np.array([str(g) for g in a.var_names]))
    fine = a.obs["CellType"].astype(str).values
    bstate = np.array([GROUPS.get(f, "__x__") if GROUPS.get(f) else "__x__" for f in fine])
    bdon = a.obs["Donor"].astype(str).values
    bidx = []
    for st in np.unique(bstate):
        if st == "__x__":
            continue
        ii = np.where(bstate == st)[0]
        bidx.extend(rng.choice(ii, min(PER_STATE, len(ii)), replace=False).tolist())
    bidx = np.array(sorted(bidx))

    cgenes = np.array([x.strip() for x in open(CORDES_GENES)])
    cmat = sio.mmread(CORDES_COUNTS).tocsr()
    clab = pd.read_csv(CORDES_LABELS)

    shared = clean_genes(np.array(sorted(set(bvar) & set(cgenes))))
    bp = {g: i for i, g in enumerate(bvar)}
    cp = {g: i for i, g in enumerate(cgenes)}
    xb = a[bidx].to_memory().X
    xb = (xb.tocsc() if sp.issparse(xb) else sp.csc_matrix(xb))[:, bkeep][:, [bp[g] for g in shared]]
    xc = cmat[:, [cp[g] for g in shared]]
    xsc = sp.vstack([sp.csr_matrix(xb), sp.csr_matrix(xc)])
    cell_type = np.concatenate([bstate[bidx], clab["cell.type"].astype(str).to_numpy()])
    donor = np.concatenate([bdon[bidx], clab["sample"].astype(str).to_numpy()])
    group = np.array([CLUSTER[c] for c in cell_type])

    sio.mmwrite(WD + "/sc_counts.mtx", sp.csr_matrix(xsc.T))
    open(WD + "/sc_genes.txt", "w").write("\n".join(shared))
    pd.DataFrame({"cell.type": cell_type, "group": group, "sample": donor}).to_csv(WD + "/sc_meta.csv", index=False)

    df = load_expanded_symbol_counts()
    bshared = np.array([g for g in shared if g in set(df.index)])
    sio.mmwrite(WD + "/bulk_counts.mtx", sp.csr_matrix(df.loc[bshared].to_numpy(float)))
    open(WD + "/bulk_genes.txt", "w").write("\n".join(bshared))
    open(WD + "/bulk_samples.txt", "w").write("\n".join(map(str, df.columns)))

    ref = np.load(os.path.join(HERE, "reference_cordes_fine.npz"), allow_pickle=True)
    rk, rgenes = uniq_first(np.array([str(g) for g in ref["genes"]]))
    rsig = ref["sig"][rk]
    rstates = [str(c) for c in ref["celltypes"]]
    logr = np.log1p(rsig)
    rows = []
    fine_markers = set()
    bshared_set = set(bshared)
    for cl in sorted(set(group)):
        members = [i for i, s in enumerate(rstates) if CLUSTER.get(s) == cl]
        mk = set()
        for j in members:
            spec = logr[:, j] - np.delete(logr[:, members], list(members).index(j), 1).max(1)
            for gi in np.argsort(spec)[::-1][:80]:
                if rgenes[gi] in bshared_set:
                    mk.add(rgenes[gi])
            spec_all = logr[:, j] - np.delete(logr, j, 1).max(1)
            for gi in np.argsort(spec_all)[::-1][:20]:
                if rgenes[gi] in bshared_set:
                    fine_markers.add(str(rgenes[gi]))
        for g in mk:
            rows.append((cl, g))
    pd.DataFrame(rows, columns=["cluster", "gene"]).to_csv(WD + "/group_markers.csv", index=False)
    open(WD + "/fine_markers.txt", "w").write("\n".join(sorted(fine_markers)))
    print(f"wrote Cordes MuSiC inputs to {WD}: ref {xsc.shape}, bulk {len(bshared)} x {df.shape[1]}")


if __name__ == "__main__":
    main()
