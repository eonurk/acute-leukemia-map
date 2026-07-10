"""Plot integrated AML scAtlas embeddings for QC.

The atlas stores both an integrated scVI UMAP and an uncorrected UMAP.  This
figure makes it easy to inspect whether biological labels are coherent and
whether study/donor structure is still dominating the integrated space.
"""
from __future__ import annotations

from pathlib import Path

import anndata as ad
import matplotlib
import sys as _sys, pathlib as _pathlib
_sys.path.insert(0, str(_pathlib.Path(__file__).resolve().parents[1] / "src"))
from paths import SCATLAS  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

SCAT = SCATLAS
OUT = Path(__file__).resolve().parent / "results"
MAX_POINTS = 220_000


def balanced_sample(obs: pd.DataFrame, columns: list[str], max_points: int) -> np.ndarray:
    if len(obs) <= max_points:
        return np.arange(len(obs))
    key = obs[columns].astype(str).agg("|".join, axis=1)
    counts = key.value_counts()
    per_group = max(100, int(np.ceil(max_points / len(counts))))
    rng = np.random.default_rng(4)
    idx = []
    for value in counts.index:
        ii = np.flatnonzero(key.to_numpy() == value)
        idx.extend(rng.choice(ii, min(per_group, len(ii)), replace=False).tolist())
    if len(idx) > max_points:
        idx = rng.choice(np.array(idx), max_points, replace=False).tolist()
    return np.array(sorted(idx))


def palette(values: pd.Series) -> dict[str, tuple[float, float, float, float]]:
    cats = sorted(values.astype(str).unique())
    cmap_names = ["tab20", "tab20b", "tab20c"]
    colors = []
    for name in cmap_names:
        cmap = plt.get_cmap(name)
        colors.extend([cmap(i) for i in range(cmap.N)])
    return {cat: colors[i % len(colors)] for i, cat in enumerate(cats)}


def scatter(ax, xy: np.ndarray, values: pd.Series, title: str, legend: bool = True) -> None:
    vals = values.astype(str)
    pal = palette(vals)
    for cat in sorted(vals.unique()):
        m = vals.to_numpy() == cat
        ax.scatter(xy[m, 0], xy[m, 1], s=0.8, lw=0, alpha=0.55, c=[pal[cat]], rasterized=True, label=cat)
    ax.set_title(title, loc="left", fontsize=10)
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)
    if legend:
        ax.legend(
            loc="center left",
            bbox_to_anchor=(1.01, 0.5),
            frameon=False,
            fontsize=6,
            markerscale=5,
            ncol=1,
        )


def main() -> None:
    OUT.mkdir(exist_ok=True)
    atlas = ad.read_h5ad(SCAT / "aml_scatlas.h5ad", backed="r")
    obs = atlas.obs[["disease", "cell_type", "Study", "donor_id"]].copy().reset_index(drop=True)
    fine = pd.read_parquet(SCAT / "obs_fine.parquet")["fine"].astype(str).reset_index(drop=True)
    if len(fine) != atlas.n_obs:
        raise ValueError("obs_fine.parquet is not row-aligned with aml_scatlas.h5ad")
    obs["fine"] = fine

    idx = balanced_sample(obs, ["disease", "cell_type", "Study"], MAX_POINTS)
    obs_s = obs.iloc[idx].reset_index(drop=True)
    scvi = np.asarray(atlas.obsm["X_scVI_umap"])[idx]
    unc = np.asarray(atlas.obsm["X_uncorrected_umap"])[idx]

    counts = obs.groupby(["disease", "cell_type", "fine"], observed=True).size().rename("n_cells")
    counts.reset_index().to_csv(OUT / "integrated_atlas_counts.csv", index=False)

    fig, axes = plt.subplots(2, 3, figsize=(18, 10), constrained_layout=True)
    scatter(axes[0, 0], scvi, obs_s["cell_type"], "Integrated scVI UMAP: coarse cell type")
    scatter(axes[0, 1], scvi, obs_s["fine"], "Integrated scVI UMAP: fine label")
    scatter(axes[0, 2], scvi, obs_s["disease"], "Integrated scVI UMAP: disease")
    scatter(axes[1, 0], scvi, obs_s["Study"], "Integrated scVI UMAP: study")
    scatter(axes[1, 1], unc, obs_s["Study"], "Uncorrected UMAP: study")
    scatter(axes[1, 2], unc, obs_s["disease"], "Uncorrected UMAP: disease")

    fig.suptitle(
        f"AML scAtlas integrated embedding QC ({len(idx):,} sampled cells from {atlas.n_obs:,})",
        fontsize=13,
    )
    out = OUT / "integrated_atlas_qc.png"
    fig.savefig(out, dpi=180, bbox_inches="tight")
    print(f"wrote {out}")
    print(f"wrote {OUT / 'integrated_atlas_counts.csv'}")


if __name__ == "__main__":
    main()
