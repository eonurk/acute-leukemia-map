"""Plot the integrated reference atlas used by the acute-leukemia map.

This is a QC embedding of the production reference cells: BoneMarrowMap fine
hematopoiesis plus Park thymus early-T development states.  It is computed from
sampled cells on shared marker genes, so it is intended for visual inspection of
the reference structure rather than as a replacement for the original atlas
integrations.
"""
from __future__ import annotations

from pathlib import Path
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

sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(HERE))
import annotations as A
from build_fine_reference import GROUPS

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


def cp10k_log1p(x):
    if not sp.issparse(x):
        x = sp.csr_matrix(x)
    lib = np.asarray(x.sum(axis=1)).ravel()
    scale = np.divide(1e4, lib, out=np.zeros_like(lib, dtype=float), where=lib > 0)
    x = sp.diags(scale) @ x
    x.data = np.log1p(x.data)
    return x


def read_sampled_matrix(adata, rows: np.ndarray, col_positions: list[int]):
    x = adata[rows].to_memory().X
    x = x.tocsr() if sp.issparse(x) else sp.csr_matrix(x)
    return cp10k_log1p(x[:, col_positions])


def family_for_state(state: str) -> str:
    if state == "T-entry":
        return "T-lineage"
    return A.CELL_STATE_FAMILY.get(state, "other")


def scatter(ax, xy: np.ndarray, values: pd.Series, title: str, size: float = 2.2) -> None:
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
    ax.legend(loc="center left", bbox_to_anchor=(1.01, 0.5), frameon=False,
              fontsize=6, markerscale=3, ncol=1)


def main() -> None:
    OUT.mkdir(exist_ok=True)
    bmm = ad.read_h5ad(BMM, backed="r")
    thymus = ad.read_h5ad(THYMUS, backed="r")
    tmeta = pd.read_csv(THYMUS_META).set_index("index")["cell types"]

    bmm_var_keep, bmm_genes = uniq_first(np.array([str(g) for g in bmm.var_names]))
    thymus_var_keep, thymus_genes = uniq_first(np.array([str(g) for g in thymus.var_names]))
    shared = sorted(set(bmm_genes) & set(thymus_genes))
    markers = reference_markers(shared)

    bmm_col_map = {g: i for i, g in enumerate(bmm_genes)}
    thymus_col_map = {g: i for i, g in enumerate(thymus_genes)}
    bmm_cols = [int(bmm_var_keep[bmm_col_map[g]]) for g in markers]
    thymus_cols = [int(thymus_var_keep[thymus_col_map[g]]) for g in markers]

    bmm_raw = bmm.obs["CellType"].astype(str).to_numpy()
    bmm_state = np.array([GROUPS.get(x, x) if GROUPS.get(x, x) is not None else "__drop__" for x in bmm_raw])
    bmm_rows = sample_by_label(bmm_state, PER_STATE, seed=1)

    thymus_raw = np.array([str(tmeta.get(str(cell), "")) for cell in thymus.obs_names])
    thymus_state = np.array([ETMAP.get(x, "__drop__") for x in thymus_raw])
    thymus_rows = sample_by_label(thymus_state, PER_THYMUS_STATE, seed=2)

    xb = read_sampled_matrix(bmm, bmm_rows, bmm_cols)
    xt = read_sampled_matrix(thymus, thymus_rows, thymus_cols)
    x = sp.vstack([xb, xt]).tocsr()

    meta = pd.DataFrame({
        "source": ["BMM"] * len(bmm_rows) + ["Thymus"] * len(thymus_rows),
        "state": np.concatenate([bmm_state[bmm_rows], thymus_state[thymus_rows]]),
        "raw_label": np.concatenate([bmm_raw[bmm_rows], thymus_raw[thymus_rows]]),
    })
    meta["family"] = meta["state"].map(family_for_state)
    meta.to_csv(OUT / "reference_integrated_atlas_cells.csv", index=False)
    meta.groupby(["source", "state", "raw_label"], observed=True).size().rename("n_cells").reset_index().to_csv(
        OUT / "reference_integrated_atlas_counts.csv", index=False
    )

    svd = TruncatedSVD(n_components=40, random_state=3)
    pcs = svd.fit_transform(x)
    pcs = StandardScaler().fit_transform(pcs)
    emb = umap.UMAP(n_neighbors=30, min_dist=0.25, metric="euclidean", random_state=3).fit_transform(pcs)

    fig, axes = plt.subplots(2, 2, figsize=(16, 11), constrained_layout=True)
    scatter(axes[0, 0], emb, meta["source"], "Joint reference UMAP: source", size=2.0)
    scatter(axes[0, 1], emb, meta["family"], "Joint reference UMAP: lineage family", size=2.0)
    scatter(axes[1, 0], emb, meta["state"], "Joint reference UMAP: canonical state", size=2.0)
    scatter(axes[1, 1], emb, meta["raw_label"], "Joint reference UMAP: original atlas label", size=1.8)
    fig.suptitle(
        f"BMM + thymus reference atlas QC ({len(meta):,} sampled cells, {len(markers):,} marker genes)",
        fontsize=13,
    )
    path = OUT / "reference_integrated_atlas_qc.png"
    fig.savefig(path, dpi=180, bbox_inches="tight")
    print(f"wrote {path}")
    print(f"wrote {OUT / 'reference_integrated_atlas_cells.csv'}")
    print(f"wrote {OUT / 'reference_integrated_atlas_counts.csv'}")


if __name__ == "__main__":
    main()
