"""Metadata overlays on the cached corrected-counts t-SNE (results/tsne_coords.csv).

2x2:
  cohort            -> batch sanity (should be well-mixed on corrected counts)
  17 clusters       -> original transcriptomic clustering
  blast %           -> continuous
  splicing mutants  -> SRSF2/SF3B1/U2AF1/ZRSR2 highlighted across ALL samples
"""
from __future__ import annotations
import os, sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))
import lesions as L

ROOT = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(ROOT, "results")


def scatter_cat(ax, df, col, title, palette=None, size=12, legend_fs=7.5):
    cats = [c for c in pd.unique(df[col].dropna()) ]
    cats = sorted(cats, key=lambda c: -(df[col] == c).sum())
    if palette is None:
        cols = list(plt.cm.tab20.colors) + list(plt.cm.tab20b.colors)
        palette = {c: cols[i % len(cols)] for i, c in enumerate(cats)}
    for c in cats:
        s = df[df[col] == c]
        ax.scatter(s.x, s.y, s=size, color=palette[c], label=f"{c} ({len(s)})",
                   alpha=0.85, linewidths=0)
    ax.set_title(title, fontsize=11)
    ax.legend(loc="upper left", bbox_to_anchor=(1.0, 1.0), fontsize=legend_fs, framealpha=0.9)
    ax.set_xticks([]); ax.set_yticks([])


def main():
    coords = pd.read_csv(os.path.join(RESULTS, "tsne_coords.csv"))
    lab = L.load_labels()
    meta = pd.read_csv(os.path.join(L.AML, "meta.csv"))[["sample_id", "clusters", "blasts"]]
    m = coords.merge(lab, on="sample_id", how="left").merge(meta, on="sample_id", how="left")

    fig, ax = plt.subplots(2, 2, figsize=(15.5, 13))

    # 1) cohort — batch sanity
    scatter_cat(ax[0, 0], m, "cohort", "Cohort (batch sanity — should be mixed)", legend_fs=8)

    # 2) 17 transcriptomic clusters
    scatter_cat(ax[0, 1], m, "clusters", "Original 17 transcriptomic clusters", legend_fs=7)

    # 3) blast fraction (continuous)
    b = pd.to_numeric(m["blasts"], errors="coerce")
    sc = ax[1, 0].scatter(m.x, m.y, s=12, c=b, cmap="viridis", alpha=0.85, linewidths=0)
    ax[1, 0].set_title("Blast %", fontsize=11)
    ax[1, 0].set_xticks([]); ax[1, 0].set_yticks([])
    fig.colorbar(sc, ax=ax[1, 0], fraction=0.046, pad=0.04)

    # 4) splicing-factor mutants highlighted across ALL samples
    ax[1, 1].scatter(m.x, m.y, s=10, color="#E8E8E8", alpha=0.7, linewidths=0)
    spl = {"SRSF2": "#1f77b4", "SF3B1": "#4c9be8", "U2AF1": "#17becf", "ZRSR2": "#9467bd"}
    for g, col in spl.items():
        s = m[m[f"mut_{g}"] == 1]
        ax[1, 1].scatter(s.x, s.y, s=22, color=col, label=f"{g} ({len(s)})",
                         alpha=0.9, linewidths=0.3, edgecolor="white")
    ax[1, 1].set_title("Splicing-factor mutants (all samples)", fontsize=11)
    ax[1, 1].legend(loc="upper left", bbox_to_anchor=(1.0, 1.0), fontsize=8)
    ax[1, 1].set_xticks([]); ax[1, 1].set_yticks([])

    fig.suptitle("Metadata overlays on corrected-counts t-SNE", fontsize=13, y=1.005)
    fig.tight_layout()
    out = os.path.join(RESULTS, "tsne_overlays.png")
    fig.savefig(out, dpi=150, bbox_inches="tight")
    print("wrote", out)


if __name__ == "__main__":
    main()
