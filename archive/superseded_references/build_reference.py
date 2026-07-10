"""Step 1 of the pan-acute-leukemia map: ONE normal-hematopoiesis reference.

From the scAtlas normal cells (166,765 cells, 14 cell types spanning myeloid + lymphoid),
build a per-cell-type mean expression signature. Every bulk sample (AML and ALL) is later
deconvolved against THIS single reference, so AML and ALL sit on the same differentiation axis.

Reference is built in LINEAR CP10k space (expm1 of the log-normalized atlas,
then library-normalized per cell type) so methods are not biased by different
atlas library-size scales across cell types.

Outputs acute_leukemia_map/reference.npz  (signatures genes x celltypes, ensembl ids, celltype names).
"""
from __future__ import annotations
import os, numpy as np, anndata as ad, scipy.sparse as sp

H = "/private/tmp/claude-501/-Users-onur-lumc-Desktop-Antrophic-Hackaton/8dbabb0a-d0da-41f1-bbbf-5123254173f3/scratchpad/scatlas/aml_scatlas.h5ad"
OUT = os.path.dirname(os.path.abspath(__file__))
MINCELLS = 200          # drop cell types with too few normal cells


def main():
    A = ad.read_h5ad(H, backed="r")
    genes = np.array([g.split(".")[0] for g in A.var_names])       # ensembl, versionless
    nm = (A.obs["disease"].astype(str) == "normal").values
    ct = A.obs["cell_type"].astype(str).values
    types = [t for t in sorted(set(ct[nm])) if (nm & (ct == t)).sum() >= MINCELLS]
    print(f"normal cells={int(nm.sum())}  cell types kept={len(types)}")

    sig = np.zeros((len(genes), len(types)), dtype=np.float32)
    for j, t in enumerate(types):
        idx = np.where(nm & (ct == t))[0]
        # chunked mean of linear expression
        acc = np.zeros(len(genes)); n = 0
        for s in range(0, len(idx), 20000):
            X = A[idx[s:s + 20000]].to_memory().X
            X = X.toarray() if sp.issparse(X) else np.asarray(X)
            acc += np.expm1(X).sum(0); n += X.shape[0]
        mean = acc / n
        sig[:, j] = mean / (mean.sum() + 1e-9) * 1e4
        print(f"  {t:42s} n={n:6d}")

    np.savez_compressed(os.path.join(OUT, "reference.npz"),
                        sig=sig, genes=genes, celltypes=np.array(types))
    print(f"\nsaved reference.npz  signatures {sig.shape} (genes x celltypes)")


if __name__ == "__main__":
    main()
