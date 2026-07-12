"""Build an exploratory donor-balanced, BMM↔thymus-integrated signature reference.

This is the gene-space counterpart to ``integrate_reference_atlas.py``. It is
explicitly an ablation reference: 32 BMM state signatures are averaged equally
over donor × state strata, then the three Park early-thymic signatures are
aligned in log-expression space using mature CD4/CD8/Treg bridge populations.

The output is suitable for the marker-based NNLS implementation in
``deconvolve.py``. It does not replace ``reference_merged_fine.npz``.
"""
from __future__ import annotations

from pathlib import Path
import sys

import anndata as ad
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(HERE))

from paths import BMM_WORK  # noqa: E402
import annotations as A  # noqa: E402
from build_fine_reference import GROUPS  # noqa: E402
from build_integrated_reference import THYMUS_ANCHORS  # noqa: E402
from integrate_reference_atlas import EARLY_T, PER_BMM_DONOR_STATE  # noqa: E402
from plot_reference_integrated_atlas import (  # noqa: E402
    cp10k_log1p, reference_markers, sample_by_label, uniq_first,
)

BMM = BMM_WORK / "bmm.h5ad"
THYMUS = BMM_WORK / "thymus.h5ad"
THYMUS_META = BMM_WORK / "HTA08.v01.A06.Science_human_tcells.csv"
OUT = HERE / "reference_donor_integrated_fine.npz"
PER_BRIDGE = 500


def read_log(adata, rows: np.ndarray, cols: list[int]):
    x = adata[rows].to_memory().X
    return cp10k_log1p(x[:, cols])


def donor_balanced_linear(logx, donors: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Mean linear CP10k profile, weighting every donor equally."""
    means = []
    for donor in np.unique(donors[mask]):
        idx = mask & (donors == donor)
        means.append(np.expm1(logx[idx].toarray()).mean(axis=0))
    mean = np.mean(np.vstack(means), axis=0)
    return mean / (mean.sum() + 1e-12) * 1e4


def donor_balanced_log(logx, donors: np.ndarray, mask: np.ndarray) -> np.ndarray:
    means = []
    for donor in np.unique(donors[mask]):
        idx = mask & (donors == donor)
        means.append(np.asarray(logx[idx].mean(axis=0)).ravel())
    return np.mean(np.vstack(means), axis=0)


def main() -> None:
    bmm = ad.read_h5ad(BMM, backed="r")
    thymus = ad.read_h5ad(THYMUS, backed="r")
    tmeta = pd.read_csv(THYMUS_META).set_index("index")["cell types"]

    bkeep, bgenes = uniq_first(np.asarray(bmm.var_names, dtype=str))
    tkeep, tgenes = uniq_first(np.asarray(thymus.var_names, dtype=str))
    genes = reference_markers(sorted(set(bgenes) & set(tgenes)))
    bpos, tpos = {g: i for i, g in enumerate(bgenes)}, {g: i for i, g in enumerate(tgenes)}
    bcols = [int(bkeep[bpos[g]]) for g in genes]
    tcols = [int(tkeep[tpos[g]]) for g in genes]

    braw = bmm.obs["CellType"].astype(str).to_numpy()
    bstate = np.array([GROUPS.get(x, x) if GROUPS.get(x, x) is not None else "__drop__" for x in braw])
    bdonor = bmm.obs["Donor"].astype(str).to_numpy()
    bgroup = np.where(bstate == "__drop__", "__drop__", bdonor + "|" + bstate)
    brows = sample_by_label(bgroup, PER_BMM_DONOR_STATE, seed=21)
    blog = read_log(bmm, brows, bcols)
    bs, bd = bstate[brows], bdonor[brows]

    traw = np.array([str(tmeta.get(str(cell), "")) for cell in thymus.obs_names])
    tstate = np.array([EARLY_T.get(x, "") for x in traw])
    tanchor = np.array([THYMUS_ANCHORS.get(x, "") for x in traw])
    tgroup = np.where(tstate != "", "state:" + tstate,
                      np.where(tanchor != "", "bridge:" + tanchor, "__drop__"))
    trows = sample_by_label(tgroup, PER_BRIDGE, seed=22)
    tlog = read_log(thymus, trows, tcols)
    ts, ta = tstate[trows], tanchor[trows]

    signatures = {}
    for state in [s for s in A.CELL_STATE_ORDER if s not in {"ETP-T", "DN-T", "DP-T"}]:
        mask = bs == state
        if not np.any(mask):
            raise RuntimeError(f"no BMM cells sampled for {state}")
        signatures[state] = donor_balanced_linear(blog, bd, mask)

    offsets = []
    bmm_anchor_states = {"CD4": ["CD4-Naive", "CD4-Mem"],
                         "CD8": ["CD8-Naive", "CD8-Mem"], "Treg": ["Treg"]}
    for anchor, states in bmm_anchor_states.items():
        bmask = np.isin(bs, states)
        tmask = ta == anchor
        if bmask.sum() and tmask.sum():
            offsets.append(donor_balanced_log(blog, bd, bmask) - np.asarray(tlog[tmask].mean(axis=0)).ravel())
    if not offsets:
        raise RuntimeError("no mature-T bridge populations available")
    offset = np.median(np.vstack(offsets), axis=0)

    for state in ["ETP-T", "DN-T", "DP-T"]:
        x = tlog[ts == state].toarray()
        mean = np.expm1(np.maximum(x + offset[None, :], 0.0)).mean(axis=0)
        signatures[state] = mean / (mean.sum() + 1e-12) * 1e4

    sig = np.column_stack([signatures[s] for s in A.CELL_STATE_ORDER]).astype(np.float32)
    np.savez_compressed(OUT, sig=sig, genes=np.asarray(genes), celltypes=np.asarray(A.CELL_STATE_ORDER),
                        method="donor-balanced BMM + mature-T thymus bridge", n_bmm_donors=len(np.unique(bd)))
    print(f"saved {OUT}  {sig.shape}; BMM donors represented={len(np.unique(bd))}")


if __name__ == "__main__":
    main()
