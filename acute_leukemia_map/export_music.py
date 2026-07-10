"""Export MuSiC (tree-guided) inputs: per-cell reference (BMM + thymic-T) with donor labels,
lineage clusters, and per-cluster marker genes; plus bulk. Tree-guided deconvolves coarse
lineages first, then fine states within — the fix for fine-state collinearity/absorbers.
"""
from __future__ import annotations
import os, sys, numpy as np, pandas as pd, anndata as ad
import scipy.sparse as sp, scipy.io as sio

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
S = "/private/tmp/claude-501/-Users-onur-lumc-Desktop-Antrophic-Hackaton/3a6a4b47-36f5-48c8-b2e4-dc2466127e71/scratchpad/bmm"
SCAT = "/private/tmp/claude-501/-Users-onur-lumc-Desktop-Antrophic-Hackaton/8dbabb0a-d0da-41f1-bbbf-5123254173f3/scratchpad/scatlas"
WD = S + "/music"; os.makedirs(WD, exist_ok=True)
PER_STATE = 250
sys.path.insert(0, HERE)
from build_fine_reference import GROUPS
from build_merged_reference import ETMAP
from export_instaprism_merged import CC, SEX, OTHER
from bulk_matrix import load_expanded_symbol_counts

CLUSTER = {
    **{s: "Stem" for s in ["HSC", "MPP-MkEry", "MPP-MyLy", "LMPP", "MLP", "CLP", "Cycling-Prog"]},
    **{s: "Myeloid" for s in ["GMP", "GMP-Neut", "GMP-Mono", "ProMono", "Mono", "EoBasoMast", "cDC", "pDC"]},
    **{s: "Ery" for s in ["MEP", "Early-Ery", "Late-Ery", "Mega"]},
    **{s: "Bcell" for s in ["Pre-ProB", "Pro-B", "Pre-B", "Immature-B", "Mature-B", "Plasma"]},
    **{s: "TNK" for s in ["ETP-T", "DN-T", "DP-T", "CD4-Naive", "CD4-Mem", "Treg", "CD8-Naive", "CD8-Mem", "NK", "NK-CD56hi"]},
}


def uniq_first(v):
    seen, keep = {}, []
    for i, g in enumerate(v):
        if g not in seen:
            seen[g] = i; keep.append(i)
    return np.array(keep), np.array([v[i] for i in keep])


def main():
    rng = np.random.default_rng(0)
    # BMM cells (raw counts) + Donor
    A = ad.read_h5ad(S + "/bmm.h5ad", backed="r")
    bkeep, bvar = uniq_first(np.array([str(g) for g in A.var_names]))
    fine = A.obs["CellType"].astype(str).values
    bstate = np.array([GROUPS.get(f, "__x__") if GROUPS.get(f) else "__x__" for f in fine])
    bdon = A.obs["Donor"].astype(str).values
    bidx = []
    for st in np.unique(bstate):
        if st == "__x__":
            continue
        ii = np.where(bstate == st)[0]
        bidx.extend(rng.choice(ii, min(PER_STATE, len(ii)), replace=False).tolist())
    bidx = np.array(sorted(bidx))

    # thymic early-T cells (raw) + donor
    T = ad.read_h5ad(S + "/thymus.h5ad", backed="r")
    tkeep, tvar = uniq_first(np.array([str(g) for g in T.var_names]))
    csv = pd.read_csv(S + "/HTA08.v01.A06.Science_human_tcells.csv").set_index("index")
    tstate = np.array([ETMAP.get(csv["cell types"].get(str(b), ""), "") for b in T.obs_names])
    tdon = np.array([str(csv["donor"].get(str(b), "thy")) for b in T.obs_names])
    tidx = []
    for st in set(ETMAP.values()):
        ii = np.where(tstate == st)[0]
        if len(ii):
            tidx.extend(rng.choice(ii, min(PER_STATE, len(ii)), replace=False).tolist())
    tidx = np.array(sorted(tidx))

    shared = np.array(sorted(set(bvar) & set(tvar)))
    shared = np.array([g for g in shared if not (g.startswith(("RPL", "RPS", "MRPL", "MRPS", "MT-"))
                                                 or g in CC or g in SEX or g in OTHER)])
    bp = {g: i for i, g in enumerate(bvar)}; tp = {g: i for i, g in enumerate(tvar)}
    Xb = A[bidx].to_memory().X; Xb = (Xb.tocsc() if sp.issparse(Xb) else sp.csc_matrix(Xb))[:, bkeep][:, [bp[g] for g in shared]]
    Xt = T[tidx].to_memory().X; Xt = (Xt.tocsc() if sp.issparse(Xt) else sp.csc_matrix(Xt))[:, tkeep][:, [tp[g] for g in shared]]
    Xsc = sp.vstack([sp.csr_matrix(Xb), sp.csr_matrix(Xt)])            # cells x genes
    cell_type = np.concatenate([bstate[bidx], tstate[tidx]])
    donor = np.concatenate([bdon[bidx], tdon[tidx]])
    group = np.array([CLUSTER[c] for c in cell_type])
    print(f"reference cells {Xsc.shape[0]} | {len(set(cell_type))} fine types | "
          f"{len(set(group))} clusters | {len(set(donor))} donors")

    sio.mmwrite(WD + "/sc_counts.mtx", sp.csr_matrix(Xsc.T))           # genes x cells
    open(WD + "/sc_genes.txt", "w").write("\n".join(shared))
    pd.DataFrame({"cell.type": cell_type, "group": group, "sample": donor}).to_csv(WD + "/sc_meta.csv", index=False)

    # bulk (symbol space, shared cleaned genes), including appended St. Jude T-ALL
    df = load_expanded_symbol_counts()
    bshared = np.array([g for g in shared if g in set(df.index)])
    sio.mmwrite(WD + "/bulk_counts.mtx", sp.csr_matrix(df.loc[bshared].to_numpy(float)))  # genes x samples
    open(WD + "/bulk_genes.txt", "w").write("\n".join(bshared))
    open(WD + "/bulk_samples.txt", "w").write("\n".join(map(str, df.columns)))

    # per-cluster fine-type markers (from fine signatures), for the within-cluster step
    ref = np.load(HERE + "/reference_merged_fine.npz", allow_pickle=True)
    rk, rgenes = uniq_first(np.array([str(g) for g in ref["genes"]])); rsig = ref["sig"][rk]
    rstates = [str(c) for c in ref["celltypes"]]; logr = np.log1p(rsig)
    gpos = {g: i for i, g in enumerate(rgenes)}
    rows = []
    for cl in sorted(set(group)):
        members = [i for i, s in enumerate(rstates) if CLUSTER.get(s) == cl]
        mk = set()
        for j in members:
            spec = logr[:, j] - np.delete(logr[:, members], list(members).index(j), 1).max(1)
            for gi in np.argsort(spec)[::-1][:80]:
                if rgenes[gi] in set(bshared):
                    mk.add(rgenes[gi])
        for g in mk:
            rows.append((cl, g))
    pd.DataFrame(rows, columns=["cluster", "gene"]).to_csv(WD + "/group_markers.csv", index=False)
    print(f"wrote MuSiC inputs to {WD}  (bulk {len(bshared)} genes x {df.shape[1]} samples)")


if __name__ == "__main__":
    main()
