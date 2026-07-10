"""Export InstaPrism (BayesPrism) inputs: BoneMarrowMap reference + acute-leukemia bulk.

Reference: subsample BMM cells per fine state (raw counts). cell.state = 55 fine states,
cell.type = our 26 curated groups (InstaPrism returns fractions at cell.type level).
Bulk: combined AML+ALL counts, mapped Ensembl->symbol, shared genes with the reference.
"""
from __future__ import annotations
import os, sys, numpy as np, pandas as pd, anndata as ad
import scipy.sparse as sp, scipy.io as sio

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
BMM = "/private/tmp/claude-501/-Users-onur-lumc-Desktop-Antrophic-Hackaton/3a6a4b47-36f5-48c8-b2e4-dc2466127e71/scratchpad/bmm/bmm.h5ad"
SCAT = "/private/tmp/claude-501/-Users-onur-lumc-Desktop-Antrophic-Hackaton/8dbabb0a-d0da-41f1-bbbf-5123254173f3/scratchpad/scatlas"
WD = os.environ.get(
    "INSTAPRISM_WD",
    "/private/tmp/claude-501/-Users-onur-lumc-Desktop-Antrophic-Hackaton/3a6a4b47-36f5-48c8-b2e4-dc2466127e71/scratchpad/bmm/instaprism_bmm",
)
os.makedirs(WD, exist_ok=True)
PER_STATE = 400
sys.path.insert(0, HERE)
from build_fine_reference import GROUPS


def main():
    # Ensembl<->symbol map from the scAtlas (aligned)
    ens = np.array([g.split(".")[0] for g in ad.read_h5ad(SCAT + "/aml_scatlas.h5ad", backed="r").var_names])
    symb = np.load(SCAT + "/pb_symbols.npy", allow_pickle=True).astype(str)
    ens2sym = {}
    for e, s in zip(ens, symb):
        ens2sym.setdefault(e, s)

    # bulk -> symbol space
    df = pd.read_csv(os.path.join(ROOT, "RNA-seq", "combined_with_ALL_counts.csv"), index_col=0)
    df.index = [g.split(".")[0] for g in df.index]
    df = df[df.index.isin(ens2sym)]
    df.index = [ens2sym[g] for g in df.index]
    df = df[~df.index.duplicated()]
    print(f"bulk in symbol space: {df.shape}")

    # BMM reference: subsample per fine state
    A = ad.read_h5ad(BMM, backed="r")
    bvar = np.array([str(g) for g in A.var_names])
    fine = A.obs["CellType"].astype(str).values
    broad = np.array([GROUPS.get(c, c) for c in fine])
    keepcell = np.array([b is not None and b != "None" for b in broad])
    rng = np.random.default_rng(0)
    idx = []
    for st in np.unique(fine[keepcell]):
        ii = np.where(keepcell & (fine == st))[0]
        idx.extend(rng.choice(ii, min(PER_STATE, len(ii)), replace=False).tolist())
    idx = np.array(sorted(idx))
    print(f"reference cells sampled: {len(idx)} across {len(np.unique(fine[keepcell]))} fine states")

    # shared genes
    shared = np.array([g for g in df.index if g in set(bvar)])
    shared = np.array(sorted(set(shared)))
    print(f"shared genes: {len(shared)}")
    bpos = {g: i for i, g in enumerate(bvar)}
    refX = A[idx].to_memory().X
    refX = refX.tocsc() if sp.issparse(refX) else sp.csc_matrix(refX)
    refX = refX[:, [bpos[g] for g in shared]]                 # cells x shared (raw counts)

    # write reference (cells x genes)
    sio.mmwrite(os.path.join(WD, "ref_counts.mtx"), sp.csr_matrix(refX))
    with open(os.path.join(WD, "ref_genes.txt"), "w") as f:
        f.write("\n".join(shared))
    pd.DataFrame({"cell.state": fine[idx],
                  "cell.type": broad[idx]}).to_csv(os.path.join(WD, "ref_labels.csv"), index=False)

    # write bulk (genes x samples)
    B = df.loc[shared].to_numpy(dtype=float)
    sio.mmwrite(os.path.join(WD, "bulk_counts.mtx"), sp.csr_matrix(B))
    with open(os.path.join(WD, "bulk_samples.txt"), "w") as f:
        f.write("\n".join(map(str, df.columns)))
    print(f"wrote InstaPrism inputs to {WD}")
    print(f"  ref {refX.shape} (cells x genes) | bulk {B.shape} (genes x samples) | "
          f"{len(np.unique(broad[idx]))} cell.types")


if __name__ == "__main__":
    main()
