"""Export a donor-balanced, mature-T-bridged reference for MuSiC/InstaPrism.

Unlike the signature-only NNLS ablation reference, this writes cell-level
non-negative pseudo-count profiles.  BMM cells are sampled evenly over each
donor × canonical-state stratum.  Park ETP/DN/DP cells are mapped into the BMM
gene space by a single log-CP10k offset learned from mature CD4/CD8/Treg bridge
populations.  Outputs are isolated under ``MERGED_NATIVE_WD``.
"""
from __future__ import annotations

import os
from pathlib import Path
import sys

import anndata as ad
import numpy as np
import pandas as pd
import scipy.io as sio
import scipy.sparse as sp

ROOT = Path(__file__).resolve().parents[1]
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(HERE))
from paths import BMM_WORK  # noqa: E402
from build_fine_reference import GROUPS  # noqa: E402
from build_integrated_reference import THYMUS_ANCHORS  # noqa: E402
from integrate_reference_atlas import EARLY_T  # noqa: E402
from plot_reference_integrated_atlas import sample_by_label, uniq_first  # noqa: E402
from bulk_matrix import load_expanded_symbol_counts  # noqa: E402

BMM = BMM_WORK / "bmm.h5ad"
THYMUS = BMM_WORK / "thymus.h5ad"
THYMUS_META = BMM_WORK / "HTA08.v01.A06.Science_human_tcells.csv"
WD = Path(os.environ.get("MERGED_NATIVE_WD", str(BMM_WORK / "donor_integrated_native")))
# A small, equal per-donor allocation preserves MuSiC's donor structure while
# keeping the cell-level reference tractable for both R methods.
PER_BMM_DONOR_STATE = 8
PER_THYMUS_DONOR_STATE = 20
PER_BRIDGE = 500


def cp10k(x: sp.spmatrix) -> sp.csr_matrix:
    x = x.tocsr().astype(np.float32)
    total = np.asarray(x.sum(axis=1)).ravel()
    return sp.diags(1e4 / np.maximum(total, 1.0)) @ x


def clean_genes(genes: np.ndarray) -> np.ndarray:
    prefixes = ("RPL", "RPS", "MRPL", "MRPS", "MT-")
    bad = {"MALAT1", "XIST", "RPS4Y1", "DDX3Y", "KDM5D", "UTY", "TSIX"}
    return np.array([g for g in genes if not g.startswith(prefixes) and g not in bad])


def marker_genes(profiles: sp.csr_matrix, states: np.ndarray, genes: np.ndarray) -> list[str]:
    markers: set[str] = set()
    for state in sorted(set(states)):
        a = np.asarray(profiles[states == state].mean(axis=0)).ravel()
        b = np.asarray(profiles[states != state].mean(axis=0)).ravel()
        score = np.log1p(a) - np.log1p(b)
        markers.update(genes[np.argsort(score)[-20:]].tolist())
    return sorted(markers)


def logmean(x: sp.csr_matrix, mask: np.ndarray) -> np.ndarray:
    y = cp10k(x[mask])
    y.data = np.log1p(y.data)
    return np.asarray(y.mean(axis=0)).ravel()


def donor_logmean(x: sp.csr_matrix, donors: np.ndarray, mask: np.ndarray) -> np.ndarray:
    return np.mean([logmean(x, mask & (donors == donor)) for donor in np.unique(donors[mask])], axis=0)


def main() -> None:
    bulk = load_expanded_symbol_counts()
    bmm = ad.read_h5ad(BMM, backed="r")
    thymus = ad.read_h5ad(THYMUS, backed="r")
    meta = pd.read_csv(THYMUS_META).set_index("index")["cell types"]

    bkeep, bgenes = uniq_first(np.asarray(bmm.var_names, dtype=str))
    tkeep, tgenes = uniq_first(np.asarray(thymus.var_names, dtype=str))
    genes = clean_genes(np.array(sorted(set(bgenes) & set(tgenes) & set(bulk.index))))
    bp, tp = {g: i for i, g in enumerate(bgenes)}, {g: i for i, g in enumerate(tgenes)}
    bcols = [int(bkeep[bp[g]]) for g in genes]
    tcols = [int(tkeep[tp[g]]) for g in genes]

    bstate = np.array([GROUPS.get(x, "") or "" for x in bmm.obs["CellType"].astype(str)])
    bdonor = bmm.obs["Donor"].astype(str).to_numpy()
    bgroups = np.where(bstate != "", bdonor + "|" + bstate, "__drop__")
    brows = sample_by_label(bgroups, PER_BMM_DONOR_STATE, seed=21)
    bx = bmm[brows].to_memory().X
    bx = (bx.tocsr() if sp.issparse(bx) else sp.csr_matrix(bx))[:, bcols]
    bs, bd = bstate[brows], bdonor[brows]

    traw = np.array([str(meta.get(str(x), "")) for x in thymus.obs_names])
    tearly = np.array([EARLY_T.get(x, "") for x in traw])
    tanchor = np.array([THYMUS_ANCHORS.get(x, "") for x in traw])
    tdonor = thymus.obs["donor"].astype(str).to_numpy()
    tgroups = np.where(tearly != "", tdonor + "|" + tearly,
                       np.where(tanchor != "", "bridge|" + tanchor, "__drop__"))
    trows = sample_by_label(tgroups, PER_THYMUS_DONOR_STATE, seed=22)
    tx = thymus[trows].to_memory().X
    tx = (tx.tocsr() if sp.issparse(tx) else sp.csr_matrix(tx))[:, tcols]
    ts, ta, td = tearly[trows], tanchor[trows], tdonor[trows]

    offsets = []
    anchors = {"CD4": ["CD4-Naive", "CD4-Mem"], "CD8": ["CD8-Naive", "CD8-Mem"], "Treg": ["Treg"]}
    for anchor, bstates in anchors.items():
        bm, tm = np.isin(bs, bstates), ta == anchor
        if bm.any() and tm.any():
            offsets.append(donor_logmean(bx, bd, bm) - logmean(tx, tm))
    if not offsets:
        raise RuntimeError("mature T bridge populations were not found")
    offset = np.median(np.vstack(offsets), axis=0)

    # All cells become equal-depth pseudo-count profiles.  This preserves relative
    # expression while making the cross-atlas bridge a valid non-negative matrix.
    bprof = cp10k(bx)
    tearly_mask = ts != ""
    tprof = cp10k(tx[tearly_mask])
    coo = tprof.tocoo(copy=True)
    coo.data = np.expm1(np.maximum(np.log1p(coo.data) + offset[coo.col], 0.0))
    tprof = coo.tocsr()
    tprof = cp10k(tprof)

    profiles = sp.vstack([bprof, tprof]).tocsr()
    state = np.concatenate([bs, ts[tearly_mask]])
    donor = np.concatenate([bd, td[tearly_mask]])
    if "" in state or len(set(state)) != 35:
        raise RuntimeError(f"expected 35 canonical states; found {sorted(set(state))}")
    marker = marker_genes(profiles, state, genes)
    gpos = {g: i for i, g in enumerate(genes)}
    midx = [gpos[g] for g in marker]
    bmat = sp.csr_matrix(bulk.loc[genes].to_numpy(float))

    inst, music = WD / "instaprism", WD / "music"
    inst.mkdir(parents=True, exist_ok=True); music.mkdir(parents=True, exist_ok=True)
    sio.mmwrite(inst / "ref_counts.mtx", profiles)
    (inst / "ref_genes.txt").write_text("\n".join(genes) + "\n")
    sio.mmwrite(inst / "bulk_counts.mtx", bmat)
    (inst / "bulk_samples.txt").write_text("\n".join(map(str, bulk.columns)) + "\n")
    pd.DataFrame({"cell.state": state, "cell.type": state}).to_csv(inst / "ref_labels.csv", index=False)
    sio.mmwrite(music / "sc_counts_markers.mtx", profiles[:, midx].T)
    sio.mmwrite(music / "bulk_counts_markers.mtx", bmat[midx])
    for name in ("sc_marker_genes.txt", "bulk_marker_genes.txt", "fine_markers.txt"):
        (music / name).write_text("\n".join(marker) + "\n")
    (music / "bulk_samples.txt").write_text("\n".join(map(str, bulk.columns)) + "\n")
    pd.DataFrame({"cell.type": state, "sample": donor}).to_csv(music / "sc_meta.csv", index=False)
    (WD / "README.txt").write_text(
        "Exploratory donor-balanced BMM + mature-T-bridged Park reference.\n"
        f"BMM per donor/state={PER_BMM_DONOR_STATE}; Park per donor/state={PER_THYMUS_DONOR_STATE}; markers={len(marker)}.\n"
    )
    print(f"wrote {WD}: cells={profiles.shape[0]}, genes={len(genes)}, markers={len(marker)}, states={len(set(state))}")


if __name__ == "__main__":
    main()
