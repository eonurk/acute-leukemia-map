"""Build an anchor-corrected BMM + thymus reference.

The old merged reference concatenates BoneMarrowMap and Park thymus signatures.
That gives T-ALL the needed ETP/DN/DP states, but it also leaves a source/tissue
axis: thymus cells can remain a separate island.  Here we use mature T cells
present in both atlases as anchors, estimate a thymus -> BMM offset in log-CP10k
space, apply it to thymic early-T cells, and rebuild the canonical 35-state
reference.

Output:
  acute_leukemia_map/reference_integrated_fine.npz
"""
from __future__ import annotations

from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import scipy.sparse as sp
import sys as _sys, pathlib as _pathlib
_sys.path.insert(0, str(_pathlib.Path(__file__).resolve().parents[1] / "src"))
from paths import BMM_WORK  # noqa: E402

HERE = Path(__file__).resolve().parent
SCRATCH = BMM_WORK
BMM_H5 = SCRATCH / "bmm.h5ad"
THYMUS_H5 = SCRATCH / "thymus.h5ad"
THYMUS_META = SCRATCH / "HTA08.v01.A06.Science_human_tcells.csv"
OUT = HERE / "reference_integrated_fine.npz"

ETMAP = {"DN(early)": "ETP-T", "DN(P)": "DN-T", "DN(Q)": "DN-T",
         "DP(P)": "DP-T", "DP(Q)": "DP-T"}

BMM_ANCHORS = {
    "CD4 Naive": "CD4",
    "CD4 Central Memory": "CD4",
    "CD4 Effector Memory": "CD4",
    "CD4 Regulatory": "Treg",
    "CD8 Naive": "CD8",
    "CD8 Central Memory": "CD8",
    "CD8 Effector Memory 1": "CD8",
    "CD8 Effector Memory 2": "CD8",
    "CD8 Tissue Resident Memory": "CD8",
}

THYMUS_ANCHORS = {
    "CD4+T": "CD4",
    "CD8+T": "CD8",
    "Treg": "Treg",
    "Treg(diff)": "Treg",
}


def uniq_first(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    seen = {}
    keep = []
    for i, value in enumerate(values):
        if value not in seen:
            seen[value] = i
            keep.append(i)
    keep = np.array(keep)
    return keep, values[keep]


def cp10k_log1p(x) -> sp.csr_matrix:
    x = x.tocsr() if sp.issparse(x) else sp.csr_matrix(x)
    lib = np.asarray(x.sum(axis=1)).ravel()
    scale = np.divide(1e4, lib, out=np.zeros_like(lib, dtype=float), where=lib > 0)
    x = sp.diags(scale) @ x
    x.data = np.log1p(x.data)
    return x.tocsr()


def mean_log_cp10k(adata, rows: np.ndarray, cols: list[int], chunk: int = 12000) -> np.ndarray:
    acc = np.zeros(len(cols), dtype=float)
    n = 0
    for start in range(0, len(rows), chunk):
        sub = rows[start:start + chunk]
        x = adata[sub].to_memory().X
        x = x.tocsr() if sp.issparse(x) else sp.csr_matrix(x)
        x = cp10k_log1p(x[:, cols])
        acc += np.asarray(x.sum(axis=0)).ravel()
        n += x.shape[0]
    return acc / max(n, 1)


def corrected_signature(adata, rows: np.ndarray, cols: list[int], offset: np.ndarray,
                        chunk: int = 12000) -> np.ndarray:
    acc = np.zeros(len(cols), dtype=float)
    n = 0
    for start in range(0, len(rows), chunk):
        sub = rows[start:start + chunk]
        x = adata[sub].to_memory().X
        x = x.tocsr() if sp.issparse(x) else sp.csr_matrix(x)
        logx = cp10k_log1p(x[:, cols]).toarray()
        lin = np.expm1(np.maximum(logx + offset[None, :], 0.0))
        acc += lin.sum(axis=0)
        n += lin.shape[0]
    mean = acc / max(n, 1)
    return mean / (mean.sum() + 1e-9) * 1e4


def main() -> None:
    import os
    alpha = float(os.environ.get("THYMUS_ANCHOR_ALPHA", "1.0"))
    out = Path(os.environ.get("OUTREF", str(OUT)))
    bmm_ref = np.load(HERE / "reference_bmm_fine.npz", allow_pickle=True)
    bmm_ref_keep, bmm_ref_genes = uniq_first(np.array([str(g) for g in bmm_ref["genes"]]))
    bmm_ref_sig = bmm_ref["sig"][bmm_ref_keep].astype(float)
    bmm_states = [str(x) for x in bmm_ref["celltypes"]]

    bmm = ad.read_h5ad(BMM_H5, backed="r")
    thymus = ad.read_h5ad(THYMUS_H5, backed="r")
    tmeta = pd.read_csv(THYMUS_META).set_index("index")["cell types"]

    bmm_keep, bmm_genes = uniq_first(np.array([str(g) for g in bmm.var_names]))
    thymus_keep, thymus_genes = uniq_first(np.array([str(g) for g in thymus.var_names]))
    shared = np.array(sorted(set(bmm_ref_genes) & set(thymus_genes) & set(bmm_genes)))
    print(f"shared genes for integrated reference: {len(shared)}")

    bmm_ref_pos = {g: i for i, g in enumerate(bmm_ref_genes)}
    bmm_pos = {g: i for i, g in enumerate(bmm_genes)}
    thymus_pos = {g: i for i, g in enumerate(thymus_genes)}
    bmm_ref_cols = [bmm_ref_pos[g] for g in shared]
    bmm_cols = [int(bmm_keep[bmm_pos[g]]) for g in shared]
    thymus_cols = [int(thymus_keep[thymus_pos[g]]) for g in shared]

    bmm_raw = bmm.obs["CellType"].astype(str).to_numpy()
    thymus_raw = np.array([str(tmeta.get(str(cell), "")) for cell in thymus.obs_names])

    anchor_offsets = []
    for anchor in ["CD4", "CD8", "Treg"]:
        bidx = np.where(np.array([BMM_ANCHORS.get(x, "") == anchor for x in bmm_raw]))[0]
        tidx = np.where(np.array([THYMUS_ANCHORS.get(x, "") == anchor for x in thymus_raw]))[0]
        if len(bidx) < 200 or len(tidx) < 200:
            print(f"skipping anchor {anchor}: BMM={len(bidx)} thymus={len(tidx)}")
            continue
        bmean = mean_log_cp10k(bmm, bidx, bmm_cols)
        tmean = mean_log_cp10k(thymus, tidx, thymus_cols)
        anchor_offsets.append(bmean - tmean)
        print(f"anchor {anchor}: BMM={len(bidx)} thymus={len(tidx)}")
    if not anchor_offsets:
        raise RuntimeError("no usable BMM/thymus mature-T anchors found")
    offset = alpha * np.median(np.vstack(anchor_offsets), axis=0)
    print(f"applying thymus anchor correction alpha={alpha:g}")

    tstate = np.array([ETMAP.get(label, "") for label in thymus_raw])
    tstates = ["DN-T", "DP-T", "ETP-T"]
    tsig = []
    for state in tstates:
        idx = np.where(tstate == state)[0]
        sig = corrected_signature(thymus, idx, thymus_cols, offset)
        tsig.append(sig)
        print(f"corrected thymus {state:5s} n={len(idx)}")

    sig = np.column_stack([bmm_ref_sig[bmm_ref_cols], np.column_stack(tsig)])
    states = bmm_states + tstates
    np.savez_compressed(out, sig=sig.astype(np.float32), genes=shared, celltypes=np.array(states))
    print(f"saved {out}  {sig.shape} ({len(bmm_states)} BMM + {len(tstates)} corrected thymus states)")


if __name__ == "__main__":
    main()
