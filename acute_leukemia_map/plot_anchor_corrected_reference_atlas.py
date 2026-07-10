"""Batch-effect QC for the BMM + thymus single-cell reference map.

This compares a joint sampled BMM/thymus embedding before and after the same
mature-T anchor correction used by build_integrated_reference.py.  It is a visual
QC only: the corrected deconvolution reference is still experimental because it
made DP-T too absorbent in bulk sanity checks.
"""
from __future__ import annotations

from pathlib import Path
import os
import sys

import anndata as ad
import matplotlib
import sys as _sys, pathlib as _pathlib
_sys.path.insert(0, str(_pathlib.Path(__file__).resolve().parents[1] / "src"))
from paths import BMM_WORK  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.decomposition import TruncatedSVD
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler
import umap

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
SCRATCH = BMM_WORK
BMM = SCRATCH / "bmm.h5ad"
THYMUS = SCRATCH / "thymus.h5ad"
THYMUS_META = SCRATCH / "HTA08.v01.A06.Science_human_tcells.csv"
OUT = HERE / "reference_atlas_qc"
PER_STATE = 350
PER_THYMUS_STATE = 700
PER_STATE_MARKERS = 160
ALPHA = float(os.environ.get("THYMUS_ANCHOR_ALPHA", "1.0"))

sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(HERE))
import annotations as A
from build_fine_reference import GROUPS
from build_integrated_reference import BMM_ANCHORS, THYMUS_ANCHORS, cp10k_log1p, mean_log_cp10k

ETMAP = {"DN(early)": "ETP-T", "DN(P)": "DN-T", "DN(Q)": "DN-T",
         "DP(P)": "DP-T", "DP(Q)": "DP-T", "αβT(entry)": "T-entry"}


def uniq_first(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    seen = {}
    keep = []
    for i, value in enumerate(values):
        if value not in seen:
            seen[value] = i
            keep.append(i)
    keep = np.array(keep)
    return keep, values[keep]


def reference_markers(shared: list[str]) -> list[str]:
    ref = np.load(HERE / "reference_merged_fine.npz", allow_pickle=True)
    genes = np.array([str(g) for g in ref["genes"]])
    sig = ref["sig"].astype(float)
    states = [str(s) for s in ref["celltypes"]]
    gpos = {g: i for i, g in enumerate(genes)}
    spos = [states.index(s) for s in A.CELL_STATE_ORDER if s in states]
    idx = np.array([gpos[g] for g in shared if g in gpos])
    subgenes = genes[idx]
    log_sig = np.log1p(sig[idx][:, spos])
    markers: set[str] = set()
    for j in range(log_sig.shape[1]):
        spec = log_sig[:, j] - np.delete(log_sig, j, axis=1).max(1)
        for k in np.argsort(spec)[::-1][:PER_STATE_MARKERS]:
            markers.add(str(subgenes[k]))
    return sorted(markers)


def sample_by_label(labels: np.ndarray, per_label: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    idx = []
    for label in sorted(set(labels)):
        if label == "__drop__":
            continue
        ii = np.where(labels == label)[0]
        idx.extend(rng.choice(ii, min(per_label, len(ii)), replace=False).tolist())
    return np.array(sorted(idx))


def read_log_matrix(adata, rows: np.ndarray, cols: list[int]) -> sp.csr_matrix:
    x = adata[rows].to_memory().X
    x = x.tocsr() if sp.issparse(x) else sp.csr_matrix(x)
    return cp10k_log1p(x[:, cols])


def pca_coords(x: sp.csr_matrix | np.ndarray) -> np.ndarray:
    svd = TruncatedSVD(n_components=40, random_state=7)
    return StandardScaler().fit_transform(svd.fit_transform(x))


def embed(x: sp.csr_matrix | np.ndarray) -> np.ndarray:
    return umap.UMAP(n_neighbors=30, min_dist=0.25, random_state=7).fit_transform(pca_coords(x))


def knn_lisi(coords: np.ndarray, labels: np.ndarray, k: int = 90) -> np.ndarray:
    """Per-cell inverse Simpson index of a label over k nearest neighbours.

    This is the kNN approximation to LISI (Korsunsky 2019).  For `source` it is
    iLISI (1 = neighbourhood is one batch, 2 = two batches evenly mixed); for
    `state` it is cLISI (near 1 = cell types stay pure, i.e. biology preserved).
    """
    nn = NearestNeighbors(n_neighbors=k + 1).fit(coords)
    _, idx = nn.kneighbors(coords)
    idx = idx[:, 1:]  # drop self
    codes = pd.Categorical(labels)
    ncat = len(codes.categories)
    cc = codes.codes
    out = np.empty(len(coords))
    for i in range(len(coords)):
        p = np.bincount(cc[idx[i]], minlength=ncat) / k
        out[i] = 1.0 / np.sum(p ** 2)
    return out


def knn_group_fraction(coords: np.ndarray, target: np.ndarray, query: np.ndarray,
                       k: int = 90) -> np.ndarray:
    """For each `query` cell, fraction of its k nearest neighbours that are `target`.

    Neighbours are drawn from the whole embedding (excluding self), so this is a
    graft-integration score: 0 = the query cells sit on their own island, higher
    = they have moved into the target (BMM) manifold.
    """
    nn = NearestNeighbors(n_neighbors=k + 1).fit(coords)
    _, idx = nn.kneighbors(coords[query])
    idx = idx[:, 1:]  # drop self
    return target[idx].mean(axis=1)


def violin_pair(ax, before: np.ndarray, after: np.ndarray, title: str, ylabel: str,
                ref_line: float | None = None) -> None:
    grey, blue = "#9aa0a6", "#1f77b4"
    parts = ax.violinplot([before, after], positions=[0, 1], showextrema=False, widths=0.8)
    for body, c in zip(parts["bodies"], [grey, blue]):
        body.set_facecolor(c); body.set_alpha(0.55); body.set_edgecolor("none")
    for j, (data, c) in enumerate([(before, grey), (after, blue)]):
        ax.scatter(j, np.median(data), color=c, s=40, zorder=3, edgecolor="white", lw=1.2)
        ax.text(j, np.median(data), f"  {np.median(data):.2f}", va="center", ha="left", fontsize=9)
    if ref_line is not None:
        ax.axhline(ref_line, ls=":", lw=1, color="black", alpha=0.6)
    ax.set_xticks([0, 1]); ax.set_xticklabels(["before", "after"], fontsize=9)
    ax.set_xlim(-0.6, 1.6)
    ax.set_title(title, loc="left", fontsize=10)
    ax.set_ylabel(ylabel, fontsize=9)
    for spine in ["top", "right"]:
        ax.spines[spine].set_visible(False)


def family_for_state(state: str) -> str:
    if state == "T-entry":
        return "T-lineage"
    return A.CELL_STATE_FAMILY.get(state, "other")


def scatter(ax, xy: np.ndarray, values: pd.Series, title: str, size: float = 2.0,
            legend: bool = True) -> None:
    vals = values.astype(str).to_numpy()
    cats = sorted(pd.unique(vals))
    colors = []
    for cmap_name in ["tab20", "tab20b", "tab20c"]:
        cmap = plt.get_cmap(cmap_name)
        colors.extend([cmap(i) for i in range(cmap.N)])
    color_map = {cat: colors[i % len(colors)] for i, cat in enumerate(cats)}
    for cat in cats:
        m = vals == cat
        ax.scatter(xy[m, 0], xy[m, 1], s=size, lw=0, alpha=0.72, c=[color_map[cat]],
                   rasterized=True, label=cat)
    ax.set_title(title, loc="left", fontsize=10)
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)
    if legend:
        ax.legend(loc="center left", bbox_to_anchor=(1.01, 0.5), frameon=False,
                  fontsize=7, markerscale=3, ncol=1)


def main() -> None:
    OUT.mkdir(exist_ok=True)
    bmm = ad.read_h5ad(BMM, backed="r")
    thymus = ad.read_h5ad(THYMUS, backed="r")
    tmeta = pd.read_csv(THYMUS_META).set_index("index")

    bmm_keep, bmm_genes = uniq_first(np.array([str(g) for g in bmm.var_names]))
    thymus_keep, thymus_genes = uniq_first(np.array([str(g) for g in thymus.var_names]))
    shared = sorted(set(bmm_genes) & set(thymus_genes))
    markers = reference_markers(shared)
    bmm_pos = {g: i for i, g in enumerate(bmm_genes)}
    thymus_pos = {g: i for i, g in enumerate(thymus_genes)}
    bmm_cols = [int(bmm_keep[bmm_pos[g]]) for g in markers]
    thymus_cols = [int(thymus_keep[thymus_pos[g]]) for g in markers]

    bmm_raw = bmm.obs["CellType"].astype(str).to_numpy()
    bmm_state = np.array([GROUPS.get(x, x) if GROUPS.get(x, x) is not None else "__drop__" for x in bmm_raw])
    bmm_rows = sample_by_label(bmm_state, PER_STATE, seed=11)

    thymus_raw = np.array([str(tmeta["cell types"].get(str(cell), "")) for cell in thymus.obs_names])
    thymus_state = np.array([ETMAP.get(x, "__drop__") for x in thymus_raw])
    thymus_rows = sample_by_label(thymus_state, PER_THYMUS_STATE, seed=12)

    anchor_offsets = []
    for anchor in ["CD4", "CD8", "Treg"]:
        bidx = np.where(np.array([BMM_ANCHORS.get(x, "") == anchor for x in bmm_raw]))[0]
        tidx = np.where(np.array([THYMUS_ANCHORS.get(x, "") == anchor for x in thymus_raw]))[0]
        if len(bidx) >= 200 and len(tidx) >= 200:
            anchor_offsets.append(mean_log_cp10k(bmm, bidx, bmm_cols) - mean_log_cp10k(thymus, tidx, thymus_cols))
    offset = ALPHA * np.median(np.vstack(anchor_offsets), axis=0)

    xb = read_log_matrix(bmm, bmm_rows, bmm_cols)
    xt = read_log_matrix(thymus, thymus_rows, thymus_cols)
    x_uncorrected = sp.vstack([xb, xt]).tocsr()
    xt_corr = xt.toarray()
    xt_corr = np.maximum(xt_corr + offset[None, :], 0.0)
    x_corrected = np.vstack([xb.toarray(), xt_corr])

    meta = pd.DataFrame({
        "source": ["BMM"] * len(bmm_rows) + ["Thymus"] * len(thymus_rows),
        "state": np.concatenate([bmm_state[bmm_rows], thymus_state[thymus_rows]]),
        "raw_label": np.concatenate([bmm_raw[bmm_rows], thymus_raw[thymus_rows]]),
        "donor": np.concatenate([
            bmm.obs["Donor"].astype(str).to_numpy()[bmm_rows],
            np.array([str(tmeta["donor"].get(str(cell), "thymus")) for cell in thymus.obs_names])[thymus_rows],
        ]),
    })
    meta["family"] = meta["state"].map(family_for_state)

    emb_unc = embed(x_uncorrected)
    emb_cor = embed(x_corrected)

    fig, axes = plt.subplots(2, 3, figsize=(20, 11), constrained_layout=True)
    scatter(axes[0, 0], emb_unc, meta["source"], "Before anchor correction: source")
    scatter(axes[0, 1], emb_unc, meta["state"], "Before anchor correction: state")
    scatter(axes[0, 2], emb_unc, meta["donor"], "Before anchor correction: donor", size=1.7)
    scatter(axes[1, 0], emb_cor, meta["source"], f"After anchor correction: source (alpha={ALPHA:g})")
    scatter(axes[1, 1], emb_cor, meta["state"], "After anchor correction: state")
    scatter(axes[1, 2], emb_cor, meta["donor"], "After anchor correction: donor", size=1.7)
    fig.suptitle(f"BMM + thymus single-cell reference batch QC ({len(meta):,} sampled cells)", fontsize=13)

    suffix = str(ALPHA).replace(".", "p")
    png = OUT / f"anchor_corrected_reference_batch_qc_alpha{suffix}.png"
    meta.to_csv(OUT / f"anchor_corrected_reference_batch_qc_alpha{suffix}_cells.csv", index=False)
    fig.savefig(png, dpi=180, bbox_inches="tight")
    print(f"wrote {png}")

    clean, ax = plt.subplots(2, 2, figsize=(13, 9), constrained_layout=True)
    scatter(ax[0, 0], emb_unc, meta["source"], "Before correction: source", size=2.3)
    scatter(ax[0, 1], emb_cor, meta["source"], f"After correction: source (alpha={ALPHA:g})", size=2.3)
    scatter(ax[1, 0], emb_unc, meta["donor"], "Before correction: donor", size=1.8, legend=False)
    scatter(ax[1, 1], emb_cor, meta["donor"], "After correction: donor", size=1.8, legend=False)
    clean.suptitle("BMM + thymus reference batch-effect QC", fontsize=13)
    clean_png = OUT / f"anchor_corrected_reference_batch_qc_alpha{suffix}_clean.png"
    clean.savefig(clean_png, dpi=180, bbox_inches="tight")
    print(f"wrote {clean_png}")

    # ---- Quantified graft integration ----
    # The two sources are compositionally disjoint here (thymus = early-T only,
    # BMM = everything else), so a symmetric batch metric like iLISI is ill-posed:
    # there is no shared population to mix.  The well-posed question for a graft is
    # whether the thymus early-T cells leave their own island, i.e. how many of
    # their nearest neighbours become BMM cells after correction.  cLISI(state) is
    # kept as a biology-preservation control (should not rise = cell types stay put).
    pcs_unc = pca_coords(x_uncorrected)
    pcs_cor = pca_coords(x_corrected)
    src = meta["source"].to_numpy()
    state = meta["state"].to_numpy()
    thy = src == "Thymus"

    fb_unc = knn_group_fraction(pcs_unc, target=(src == "BMM"), query=thy)
    fb_cor = knn_group_fraction(pcs_cor, target=(src == "BMM"), query=thy)
    clisi_unc = knn_lisi(pcs_unc, state)
    clisi_cor = knn_lisi(pcs_cor, state)

    fig3, ax3 = plt.subplots(1, 3, figsize=(15, 5), constrained_layout=True)
    violin_pair(ax3[0], fb_unc, fb_cor,
                "Thymus graft integration\nBMM neighbours among thymus early-T cells (higher = off its island)",
                "fraction of kNN that are BMM")
    ax3[0].set_ylim(0, 1)
    violin_pair(ax3[1], clisi_unc, clisi_cor,
                "Biology-preservation control (cLISI, state)\nunchanged = cell types stay put",
                "cLISI  (1 = pure cell type)", ref_line=1.0)

    thy_states = ["ETP-T", "DN-T", "DP-T"]
    xb = np.arange(len(thy_states))
    b_means = [fb_unc[state[thy] == s].mean() for s in thy_states]
    a_means = [fb_cor[state[thy] == s].mean() for s in thy_states]
    ax3[2].bar(xb - 0.2, b_means, 0.4, label="before", color="#9aa0a6")
    ax3[2].bar(xb + 0.2, a_means, 0.4, label="after", color="#1f77b4")
    for x, b, a in zip(xb, b_means, a_means):
        ax3[2].text(x - 0.2, b, f"{b:.2f}", ha="center", va="bottom", fontsize=8)
        ax3[2].text(x + 0.2, a, f"{a:.2f}", ha="center", va="bottom", fontsize=8)
    ax3[2].set_xticks(xb); ax3[2].set_xticklabels(thy_states, fontsize=9)
    ax3[2].set_ylabel("mean BMM-neighbour fraction", fontsize=9)
    ax3[2].set_ylim(0, 1)
    ax3[2].set_title("Integration by graft state", loc="left", fontsize=10)
    ax3[2].legend(frameon=False, fontsize=9)
    for spine in ["top", "right"]:
        ax3[2].spines[spine].set_visible(False)
    fig3.suptitle(f"BMM + thymus reference: anchor-correction integration metric (alpha={ALPHA:g})", fontsize=13)
    mix_png = OUT / f"anchor_corrected_reference_mixing_alpha{suffix}.png"
    fig3.savefig(mix_png, dpi=180, bbox_inches="tight")
    print(f"wrote {mix_png}")

    rows = [("BMM_neighbour_frac_thymus_all", fb_unc.mean(), fb_cor.mean())]
    rows += [(f"BMM_neighbour_frac_{s}", fb_unc[state[thy] == s].mean(), fb_cor[state[thy] == s].mean())
             for s in thy_states]
    rows += [("cLISI_state_all", clisi_unc.mean(), clisi_cor.mean())]
    summary = pd.DataFrame(rows, columns=["metric", "before", "after"])
    summary["delta"] = summary["after"] - summary["before"]
    mix_csv = OUT / f"anchor_corrected_reference_mixing_alpha{suffix}.csv"
    summary.to_csv(mix_csv, index=False)
    print(f"wrote {mix_csv}")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
