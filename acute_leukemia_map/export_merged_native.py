"""Cordes-STYLE export for the MERGED 35-state reference (BMM + Park thymus).

Matches the Cordes-native pipeline exactly so InstaPrism/MuSiC run identically and the
only thing that differs from the Cordes-27 run is the REFERENCE:
  - flat cell.type == cell.state (no hierarchy)
  - 150 cells / state
  - ribo/mito/sex gene cleanup only (cell-cycle KEPT, like Cordes)
  - 20-marker/state panel for MuSiC; all shared genes for InstaPrism
Writes inst/ and music/ inputs consumable by run_instaprism_initial.R / run_music_plain.R.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import anndata as ad
import scipy.sparse as sp
import scipy.io as sio
import sys as _sys, pathlib as _pathlib
_sys.path.insert(0, str(_pathlib.Path(__file__).resolve().parents[1] / "src"))
from paths import BMM_WORK  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from build_fine_reference import GROUPS  # noqa: E402
from export_instaprism_merged import ETMAP, uniq_first  # noqa: E402
from bulk_matrix import load_expanded_symbol_counts  # noqa: E402

S = str(BMM_WORK)
BMM, THYRAW = S + "/bmm.h5ad", S + "/thymus.h5ad"
TCSV = S + "/HTA08.v01.A06.Science_human_tcells.csv"
WD = Path(os.environ.get("MERGED_NATIVE_WD", S + "/merged_native"))
PER_STATE, MARKERS_PER_STATE = 150, 20
STATES35 = [str(s) for s in np.load(HERE / "reference_merged_fine.npz", allow_pickle=True)["celltypes"]]


def clean_genes(genes):
    bad_prefix = ("RPL", "RPS", "MRPL", "MRPS", "MT-")
    bad = {"MALAT1", "XIST", "RPS4Y1", "DDX3Y", "KDM5D", "UTY", "TSIX"}
    return np.array([g for g in genes if not g.startswith(bad_prefix) and g not in bad])


def marker_genes(sig, genes, states, bulk_genes):
    shared = np.array(sorted(set(genes) & bulk_genes))
    pos = {g: i for i, g in enumerate(genes)}
    logr = np.log1p(sig[[pos[g] for g in shared]])
    markers = set()
    for j in range(len(states)):
        spec = logr[:, j] - np.delete(logr, j, axis=1).max(1)
        for k in np.argsort(spec)[::-1][:MARKERS_PER_STATE]:
            markers.add(str(shared[k]))
    return sorted(markers)


def subsample(state_arr, valid, rng):
    idx = []
    for st in sorted(set(state_arr[valid])):
        ii = np.where(valid & (state_arr == st))[0]
        idx.extend(rng.choice(ii, min(PER_STATE, len(ii)), replace=False).tolist())
    return np.array(sorted(idx))


def main():
    rng = np.random.default_rng(1)
    df = load_expanded_symbol_counts()
    bulk_syms = set(df.index)

    A = ad.read_h5ad(BMM, backed="r")
    bvar = np.array([str(g) for g in A.var_names]); bkeep, bvar = uniq_first(bvar)
    bstate = np.array([GROUPS.get(c, "__x__") for c in A.obs["CellType"].astype(str).values])
    bdon = A.obs["Donor"].astype(str).values
    bidx = subsample(bstate, np.isin(bstate, STATES35), rng)

    T = ad.read_h5ad(THYRAW, backed="r")
    tvar = np.array([str(g) for g in T.var_names]); tkeep, tvar = uniq_first(tvar)
    csv = pd.read_csv(TCSV).set_index("index")["cell types"]
    tstate = np.array([ETMAP.get(csv.get(str(b), ""), "") for b in T.obs_names])
    tstate = np.where(np.isin(tstate, STATES35), tstate, "")
    tdon = T.obs["donor"].astype(str).values
    tidx = subsample(tstate, tstate != "", rng)

    shared = clean_genes(np.array(sorted(set(bvar) & set(tvar) & bulk_syms)))
    bp = {g: i for i, g in enumerate(bvar)}; tp = {g: i for i, g in enumerate(tvar)}
    Xb = A[bidx].to_memory().X; Xb = (Xb.tocsc() if sp.issparse(Xb) else sp.csc_matrix(Xb))[:, bkeep][:, [bp[g] for g in shared]]
    Xt = T[tidx].to_memory().X; Xt = (Xt.tocsc() if sp.issparse(Xt) else sp.csc_matrix(Xt))[:, tkeep][:, [tp[g] for g in shared]]
    refX = sp.vstack([sp.csr_matrix(Xb), sp.csr_matrix(Xt)]).tocsr()
    state = np.concatenate([bstate[bidx], tstate[tidx]])
    donor = np.concatenate([bdon[bidx], tdon[tidx]])
    states = sorted(set(state))
    print(f"cells {refX.shape[0]} | genes {len(shared)} | states {len(states)} | donors {len(set(donor))}")

    sig = np.zeros((len(shared), len(states)))
    for j, st in enumerate(states):
        v = np.asarray(refX[state == st].sum(0)).ravel(); sig[:, j] = v / (v.sum() + 1e-9) * 1e4
    markers = list(clean_genes(np.array(marker_genes(sig, np.array(shared), states, bulk_syms))))
    B = df.loc[shared].to_numpy(float)

    inst = WD / "instaprism"; inst.mkdir(parents=True, exist_ok=True)
    sio.mmwrite(inst / "ref_counts.mtx", refX)
    (inst / "ref_genes.txt").write_text("\n".join(shared) + "\n")
    sio.mmwrite(inst / "bulk_counts.mtx", sp.csr_matrix(B))
    (inst / "bulk_samples.txt").write_text("\n".join(map(str, df.columns)) + "\n")
    pd.DataFrame({"cell.state": state, "cell.type": state}).to_csv(inst / "ref_labels.csv", index=False)

    music = WD / "music"; music.mkdir(parents=True, exist_ok=True)
    midx = [{g: i for i, g in enumerate(shared)}[g] for g in markers]
    sio.mmwrite(music / "sc_counts_markers.mtx", refX[:, midx].T.tocsr())
    sio.mmwrite(music / "bulk_counts_markers.mtx", sp.csr_matrix(B[midx]))
    for f in ("sc_marker_genes.txt", "bulk_marker_genes.txt", "fine_markers.txt"):
        (music / f).write_text("\n".join(markers) + "\n")
    (music / "bulk_samples.txt").write_text("\n".join(map(str, df.columns)) + "\n")
    pd.DataFrame({"cell.type": state, "sample": donor}).to_csv(music / "sc_meta.csv", index=False)
    pd.DataFrame({"cell": [f"c{i}" for i in range(len(state))], "cell.type": state,
                  "cell.state": state, "sample": donor}).to_csv(WD / "cordes_native_cells_labels.csv", index=False)
    print(f"wrote merged-native inputs to {WD} | markers {len(markers)}")


if __name__ == "__main__":
    main()
