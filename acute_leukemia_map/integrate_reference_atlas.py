"""Integrate BMM and Park thymus cells for the Distill reference-atlas map.

The production ontology has 32 BoneMarrowMap states and three early-thymic
states.  A direct joint PCA cannot harmonize the atlases because those displayed
populations do not overlap. This visualization therefore retains mature
CD4/CD8/Treg cells from both atlases as temporary bridge populations while a
shrinkage-covariance alignment learns the shared space, then removes the Park
bridge cells before plotting the exact 35-state production ontology.

This integrated embedding is visualization/QC only.  It does not replace the
state signatures used for deconvolution.
"""
from __future__ import annotations

from pathlib import Path
import sys

import anndata as ad
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.cluster import DBSCAN
from sklearn.covariance import LedoitWolf
from sklearn.decomposition import TruncatedSVD
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler
import umap

ROOT = Path(__file__).resolve().parents[1]
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(HERE))

from paths import BMM_WORK  # noqa: E402
import annotations as A  # noqa: E402
from build_fine_reference import GROUPS  # noqa: E402
from build_integrated_reference import BMM_ANCHORS, THYMUS_ANCHORS  # noqa: E402
from plot_reference_integrated_atlas import (  # noqa: E402
    cp10k_log1p, reference_markers, sample_by_label, uniq_first,
)

BMM = BMM_WORK / "bmm.h5ad"
THYMUS = BMM_WORK / "thymus.h5ad"
THYMUS_META = BMM_WORK / "HTA08.v01.A06.Science_human_tcells.csv"
OUT_FIG = ROOT / "distill_writeup" / "figures" / "figure_joint_reference_atlas.png"
OUT_FIG_MOBILE = ROOT / "distill_writeup" / "figures" / "figure_joint_reference_atlas_mobile.png"
OUT_DATA = ROOT / "distill_writeup" / "data" / "reference_joint_embedding.csv"
OUT_QC = HERE / "reference_atlas_qc" / "bridge_reference_integration_qc.csv"

EARLY_T = {"DN(early)": "ETP-T", "DN(P)": "DN-T", "DN(Q)": "DN-T",
           "DP(P)": "DP-T", "DP(Q)": "DP-T"}
# Sample evenly across donor × state strata so large BMM cohorts cannot dominate
# the visualization or hide donor-specific structure.
PER_BMM_DONOR_STATE = 25
PER_EARLY_T_STATE = 500
PER_BRIDGE = 500


def read_log_matrix(adata, rows: np.ndarray, cols: list[int]) -> sp.csr_matrix:
    x = adata[rows].to_memory().X
    x = x.tocsr() if sp.issparse(x) else sp.csr_matrix(x)
    return cp10k_log1p(x[:, cols])


def cross_source_fraction(coords: np.ndarray, source: np.ndarray, anchor: np.ndarray,
                          group: str, k: int = 50) -> float:
    mask = anchor == group
    xy, src = coords[mask], source[mask]
    kk = min(k + 1, len(xy))
    nn = NearestNeighbors(n_neighbors=kk).fit(xy)
    idx = nn.kneighbors(xy, return_distance=False)[:, 1:]
    return float(np.mean(src[idx] != src[:, None]))


def state_purity(coords: np.ndarray, state: np.ndarray, k: int = 30) -> float:
    kk = min(k + 1, len(coords))
    nn = NearestNeighbors(n_neighbors=kk).fit(coords)
    idx = nn.kneighbors(coords, return_distance=False)[:, 1:]
    return float(np.mean(state[idx] == state[:, None]))


def symmetric_sqrt(matrix: np.ndarray, inverse: bool = False) -> np.ndarray:
    values, vectors = np.linalg.eigh(matrix)
    values = np.maximum(values, 1e-6)
    power = -0.5 if inverse else 0.5
    return (vectors * (values ** power)) @ vectors.T


def bridge_coral(coords: np.ndarray, source: np.ndarray, anchor: np.ndarray) -> np.ndarray:
    """Align thymus PCs using only matched mature CD4/CD8/Treg populations."""
    b = (source == "BMM") & (anchor != "")
    t = (source == "Thymus") & (anchor != "")
    xb, xt = coords[b], coords[t]
    mb, mt = xb.mean(0), xt.mean(0)
    cb = LedoitWolf().fit(xb).covariance_
    ct = LedoitWolf().fit(xt).covariance_
    transform = symmetric_sqrt(ct, inverse=True) @ symmetric_sqrt(cb)
    out = coords.copy()
    thy = source == "Thymus"
    out[thy] = (coords[thy] - mt) @ transform + mb
    return out


def align_bmm_donors(coords: np.ndarray, source: np.ndarray, donor: np.ndarray,
                     state: np.ndarray, shrinkage: float = 20.0) -> np.ndarray:
    """Remove donor shifts within a state while retaining between-state structure."""
    out = coords.copy()
    for cell_state in A.CELL_STATE_ORDER:
        state_mask = (source == "BMM") & (state == cell_state)
        if state_mask.sum() < 2:
            continue
        target = coords[state_mask].mean(axis=0)
        for donor_id in np.unique(donor[state_mask]):
            idx = state_mask & (donor == donor_id)
            n = idx.sum()
            # Small donor-state strata are partially pooled toward the state mean.
            weight = n / (n + shrinkage)
            out[idx] -= weight * (coords[idx].mean(axis=0) - target)
    return out


def donor_mixing(coords: np.ndarray, source: np.ndarray, donor: np.ndarray,
                 state: np.ndarray, k: int = 20) -> float:
    """Mean cross-donor neighbour fraction, calculated only within each BMM state."""
    values = []
    for cell_state in A.CELL_STATE_ORDER:
        idx = np.where((source == "BMM") & (state == cell_state))[0]
        if len(idx) < 3 or len(np.unique(donor[idx])) < 2:
            continue
        kk = min(k + 1, len(idx))
        neighbours = NearestNeighbors(n_neighbors=kk).fit(coords[idx]).kneighbors(return_distance=False)[:, 1:]
        values.append(np.mean(donor[idx][neighbours] != donor[idx][:, None]))
    return float(np.mean(values))


def annotate_plasma_programs(ax, xy: np.ndarray, states: np.ndarray) -> None:
    """Mark the κ/λ plasma substructure without promoting it to two reference states."""
    plasma = xy[states == "Plasma"]
    labels = DBSCAN(eps=.5, min_samples=10).fit_predict(plasma)
    islands = []
    for cluster in sorted(set(labels) - {-1}):
        center = plasma[labels == cluster].mean(axis=0)
        islands.append(center)
    # In this reference embedding, the left island is κ-enriched and the right is λ-enriched.
    for (center, program, offset) in zip(sorted(islands, key=lambda c: c[0]),
                                         ["Plasma κ", "Plasma λ"],
                                         [(-6, 12), (8, -13)]):
        ax.annotate(program, xy=center, xytext=offset, textcoords="offset points",
                    fontsize=7.2, fontweight="bold", color="#53616b",
                    ha="right" if offset[0] < 0 else "left",
                    va="bottom" if offset[1] > 0 else "top",
                    arrowprops={"arrowstyle": "-", "color": "#9aa3aa", "lw": .7})


def state_colors() -> dict[str, tuple[float, float, float, float]]:
    colors = []
    for name in ["tab20", "tab20b", "tab20c"]:
        cmap = plt.get_cmap(name)
        colors.extend([cmap(i) for i in range(cmap.N)])
    return {state: colors[i] for i, state in enumerate(A.CELL_STATE_ORDER)}


COARSE_ORDER = ["primitive", "myeloid", "ery/mega", "B", "T/NK", "thymic"]
COARSE_COLORS = {
    "primitive": "#0072B2", "myeloid": "#E69F00", "ery/mega": "#D55E00",
    "B": "#009E73", "T/NK": "#CC79A7", "thymic": "#B49FD8",
}


def coarse_state(state: str) -> str:
    if state in A.CELL_STATE_ORDER[:7]:
        return "primitive"
    if state in A.CELL_STATE_ORDER[7:15]:
        return "myeloid"
    if state in A.CELL_STATE_ORDER[15:19]:
        return "ery/mega"
    if state in A.CELL_STATE_ORDER[19:25]:
        return "B"
    if state in {"ETP-T", "DN-T", "DP-T"}:
        return "thymic"
    return "T/NK"


def draw_figure(path: Path, xy: np.ndarray, states: np.ndarray, mobile: bool = False) -> None:
    colors = state_colors()
    coarse = np.array([coarse_state(state) for state in states])
    if mobile:
        fig, axes = plt.subplots(2, 1, figsize=(7.2, 11.0), constrained_layout=True)
    else:
        fig, axes = plt.subplots(1, 2, figsize=(13.8, 6.9), constrained_layout=True)
    coarse_ax, fine_ax = axes
    for group in COARSE_ORDER:
        mask = coarse == group
        coarse_ax.scatter(xy[mask, 0], xy[mask, 1], s=9.0, lw=0, alpha=.78,
                          c=COARSE_COLORS[group], label=group, rasterized=True)
    coarse_ax.set_title("a  SIX BROAD STATE GROUPS", loc="left", fontsize=10.5, fontweight="bold", pad=5)
    coarse_ax.set_xticks([]); coarse_ax.set_yticks([])
    for spine in coarse_ax.spines.values():
        spine.set_visible(False)
    for state in A.CELL_STATE_ORDER:
        mask = states == state
        if not np.any(mask):
            continue
        fine_ax.scatter(xy[mask, 0], xy[mask, 1], s=9.0, lw=0, alpha=.78,
                        c=[colors[state]], rasterized=True)
    fine_ax.set_title("b  ALL 35 CANONICAL STATES", loc="left", fontsize=10.5, fontweight="bold", pad=5)
    fine_ax.set_xticks([]); fine_ax.set_yticks([])
    for spine in fine_ax.spines.values():
        spine.set_visible(False)
    annotate_plasma_programs(fine_ax, xy, states)
    if not mobile:
        fig.add_artist(Line2D([.5, .5], [.10, .88], transform=fig.transFigure,
                              color="#d9dde1", lw=.8))
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=180, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main() -> None:
    bmm = ad.read_h5ad(BMM, backed="r")
    thymus = ad.read_h5ad(THYMUS, backed="r")
    tmeta = pd.read_csv(THYMUS_META).set_index("index")["cell types"]

    bkeep, bgenes = uniq_first(np.asarray(bmm.var_names, dtype=str))
    tkeep, tgenes = uniq_first(np.asarray(thymus.var_names, dtype=str))
    shared = sorted(set(bgenes) & set(tgenes))
    genes = reference_markers(shared)
    bpos, tpos = {g: i for i, g in enumerate(bgenes)}, {g: i for i, g in enumerate(tgenes)}
    bcols = [int(bkeep[bpos[g]]) for g in genes]
    tcols = [int(tkeep[tpos[g]]) for g in genes]

    braw = bmm.obs["CellType"].astype(str).to_numpy()
    bstate = np.array([GROUPS.get(x, x) if GROUPS.get(x, x) is not None else "__drop__" for x in braw])
    bdonor = bmm.obs["Donor"].astype(str).to_numpy()
    b_sampling_group = np.where(bstate == "__drop__", "__drop__", bdonor + "|" + bstate)
    brows = sample_by_label(b_sampling_group, PER_BMM_DONOR_STATE, seed=21)

    traw = np.array([str(tmeta.get(str(cell), "")) for cell in thymus.obs_names])
    tstate = np.array([EARLY_T.get(x, "") for x in traw])
    tanchor = np.array([THYMUS_ANCHORS.get(x, "") for x in traw])
    tintegration_group = np.where(tstate != "", "state:" + tstate,
                                  np.where(tanchor != "", "bridge:" + tanchor, "__drop__"))
    trows = sample_by_label(tintegration_group, PER_BRIDGE, seed=22)

    xb, xt = read_log_matrix(bmm, brows, bcols), read_log_matrix(thymus, trows, tcols)
    meta = pd.DataFrame({
        "source": ["BMM"] * len(brows) + ["Thymus"] * len(trows),
        "state": np.concatenate([bstate[brows], tstate[trows]]),
        "donor": np.concatenate([bdonor[brows], np.repeat("Park_thymus", len(trows))]),
        "anchor": np.concatenate([
            np.array([BMM_ANCHORS.get(x, "") for x in braw[brows]]), tanchor[trows],
        ]),
        "raw_label": np.concatenate([braw[brows], traw[trows]]),
        "display": np.concatenate([np.ones(len(brows), dtype=bool), tstate[trows] != ""]),
    })

    xraw = sp.vstack([xb, xt]).tocsr()
    before = StandardScaler().fit_transform(TruncatedSVD(n_components=50, random_state=23).fit_transform(xraw))
    bmm_aligned = align_bmm_donors(before, meta.source.to_numpy(), meta.donor.to_numpy(),
                                   meta.state.to_numpy())
    z = bridge_coral(bmm_aligned, meta.source.to_numpy(), meta.anchor.to_numpy())
    rows = []
    for anchor in ["CD4", "CD8", "Treg"]:
        rows.append({"anchor": anchor,
                     "before": cross_source_fraction(before, meta.source.to_numpy(), meta.anchor.to_numpy(), anchor),
                     "after": cross_source_fraction(z, meta.source.to_numpy(), meta.anchor.to_numpy(), anchor)})
    qc = pd.DataFrame(rows)

    donor_before = donor_mixing(before, meta.source.to_numpy(), meta.donor.to_numpy(), meta.state.to_numpy())
    donor_after = donor_mixing(bmm_aligned, meta.source.to_numpy(), meta.donor.to_numpy(), meta.state.to_numpy())

    display = meta["display"].to_numpy(dtype=bool)
    purity = state_purity(z[display], meta.loc[display, "state"].to_numpy())
    qc["state_purity"] = purity
    qc["bmm_donor_mixing_before"] = donor_before
    qc["bmm_donor_mixing_after"] = donor_after
    qc["delta"] = qc["after"] - qc["before"]
    passed = bool((qc["after"] >= .20).all() and (qc["delta"] > 0).all()
                  and donor_after > donor_before + .05 and purity >= .50)
    qc["passed"] = passed
    OUT_QC.parent.mkdir(parents=True, exist_ok=True)
    qc.to_csv(OUT_QC, index=False)
    print(qc.to_string(index=False))
    print(f"BMM within-state donor mixing: {donor_before:.3f} → {donor_after:.3f}")
    print(f"35-state kNN purity after integration: {purity:.3f}")
    if not passed:
        raise RuntimeError("integration QC did not pass; Distill figure was not written")

    embedding = umap.UMAP(n_neighbors=30, min_dist=.25, metric="euclidean",
                          random_state=23).fit_transform(z)
    shown = meta.loc[display].copy()
    shown["umap_1"] = embedding[display, 0]
    shown["umap_2"] = embedding[display, 1]
    OUT_DATA.parent.mkdir(parents=True, exist_ok=True)
    shown.to_csv(OUT_DATA, index=False)
    draw_figure(OUT_FIG, embedding[display], shown["state"].to_numpy(), mobile=False)
    draw_figure(OUT_FIG_MOBILE, embedding[display], shown["state"].to_numpy(), mobile=True)
    print(f"wrote {OUT_FIG}")
    print(f"wrote {OUT_FIG_MOBILE}")
    print(f"wrote {OUT_DATA}")


if __name__ == "__main__":
    main()
