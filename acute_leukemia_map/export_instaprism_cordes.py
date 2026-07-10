"""Export BayesPrism/InstaPrism inputs with BMM + Cordes early-T cells."""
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
ROOT = os.path.dirname(HERE)
S = str(BMM_WORK)
BMM = S + "/bmm.h5ad"
WD = os.environ.get("INSTAPRISM_WD", S + "/instaprism_cordes")
os.makedirs(WD, exist_ok=True)
PER_STATE = 400
sys.path.insert(0, HERE)
from build_fine_reference import GROUPS
from bulk_matrix import load_expanded_symbol_counts
from cordes_cells import COUNTS as CORDES_COUNTS, GENES as CORDES_GENES, LABELS as CORDES_LABELS, ensure_cordes_tdev_cells
from export_instaprism_merged import clean, uniq_first


def main() -> None:
    rng = np.random.default_rng(0)
    ensure_cordes_tdev_cells(per_state=600)
    df = load_expanded_symbol_counts()
    bulk_syms = set(df.index)

    a = ad.read_h5ad(BMM, backed="r")
    bvar = np.array([str(g) for g in a.var_names])
    bkeep, bvar = uniq_first(bvar)
    fine = a.obs["CellType"].astype(str).values
    broad = np.array([GROUPS.get(c, c) for c in fine])
    ok = np.array([b is not None and b != "None" for b in broad])
    bidx = []
    for st in np.unique(fine[ok]):
        ii = np.where(ok & (fine == st))[0]
        bidx.extend(rng.choice(ii, min(PER_STATE, len(ii)), replace=False).tolist())
    bidx = np.array(sorted(bidx))

    cgenes = np.array([x.strip() for x in open(CORDES_GENES)])
    cmat = sio.mmread(CORDES_COUNTS).tocsr()  # cells x genes
    clab = pd.read_csv(CORDES_LABELS)

    shared = np.array(sorted(set(bvar) & set(cgenes) & bulk_syms))
    shared = clean(shared)
    bp = {g: i for i, g in enumerate(bvar)}
    cp = {g: i for i, g in enumerate(cgenes)}
    xb = a[bidx].to_memory().X
    xb = (xb.tocsc() if sp.issparse(xb) else sp.csc_matrix(xb))[:, bkeep][:, [bp[g] for g in shared]]
    xc = cmat[:, [cp[g] for g in shared]]
    refx = sp.vstack([sp.csr_matrix(xb), sp.csr_matrix(xc)])

    state = np.concatenate([fine[bidx], clab["cell.state"].astype(str).to_numpy()])
    ctype = np.concatenate([broad[bidx], clab["cell.type"].astype(str).to_numpy()])
    labels = pd.DataFrame({"cell.state": state, "cell.type": ctype})
    labels.to_csv(os.path.join(WD, "ref_labels.csv"), index=False)
    sio.mmwrite(os.path.join(WD, "ref_counts.mtx"), refx)
    open(os.path.join(WD, "ref_genes.txt"), "w").write("\n".join(shared))

    b = df.loc[shared].to_numpy(float)
    sio.mmwrite(os.path.join(WD, "bulk_counts.mtx"), sp.csr_matrix(b))
    open(os.path.join(WD, "bulk_samples.txt"), "w").write("\n".join(map(str, df.columns)))
    print(f"wrote Cordes InstaPrism inputs to {WD}: ref {refx.shape}, bulk {b.shape}, cell.types={len(set(ctype))}")


if __name__ == "__main__":
    main()
