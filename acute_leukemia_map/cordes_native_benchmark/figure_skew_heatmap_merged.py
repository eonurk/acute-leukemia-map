"""Two-panel differentiation-state map on the merged 35-state reference.

The panels are stacked to keep state labels legible at Distill/Nature figure scale:
absolute estimated composition above, and within-state z-scores below. Fixed lineage
strips and lesion-group brackets connect the map to the shared visual vocabulary.
"""
from __future__ import annotations

import ast
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, TwoSlopeNorm
from matplotlib.patches import Patch

HERE = Path(__file__).resolve().parent
MAP = HERE.parent
ROOT = MAP.parent
sys.path.insert(0, str(ROOT / "src"))
import natfig as NF  # noqa: E402

NF.apply()

WD = Path("/private/tmp/claude-501/-Users-onur-lumc-Desktop-Antrophic-Hackaton/3a6a4b47-36f5-48c8-b2e4-dc2466127e71/scratchpad/bmm/merged_native")
STATE_ORDER = [
    ("HSC", "primitive"), ("MPP-MkEry", "primitive"), ("MPP-MyLy", "primitive"),
    ("LMPP", "primitive"), ("MLP", "primitive"), ("CLP", "primitive"), ("Cycling-Prog", "primitive"),
    ("GMP", "myeloid"), ("GMP-Neut", "myeloid"), ("GMP-Mono", "myeloid"), ("ProMono", "myeloid"),
    ("Mono", "myeloid"), ("EoBasoMast", "myeloid"), ("cDC", "myeloid"), ("pDC", "myeloid"),
    ("MEP", "ery/mega"), ("Early-Ery", "ery/mega"), ("Late-Ery", "ery/mega"), ("Mega", "ery/mega"),
    ("Pre-ProB", "B"), ("Pro-B", "B"), ("Pre-B", "B"), ("Immature-B", "B"), ("Mature-B", "B"), ("Plasma", "B"),
    ("CD4-Naive", "T/NK"), ("CD4-Mem", "T/NK"), ("Treg", "T/NK"), ("CD8-Naive", "T/NK"),
    ("CD8-Mem", "T/NK"), ("NK", "T/NK"), ("NK-CD56hi", "T/NK"),
    ("ETP-T", "thymic"), ("DN-T", "thymic"), ("DP-T", "thymic"),
]
STATES = [s for s, _ in STATE_ORDER]
STATE_LIN = [l for _, l in STATE_ORDER]
LIN_BOUNDS = [i for i in range(1, len(STATE_LIN)) if STATE_LIN[i] != STATE_LIN[i - 1]]


def load():
    theta = pd.read_csv(WD / "instaprism" / "instaprism_theta_merged.csv", index_col=0)
    theta = theta[STATES].astype(float)
    theta = theta.div(theta.sum(1), axis=0)
    rows = pd.read_csv(HERE / "method_comparison" / "aberration_rows.csv")
    rows = rows[rows["name"] != "T-ALL"].reset_index(drop=True)
    rows["samples"] = rows["samples"].apply(ast.literal_eval)
    ci = json.load(open(HERE / "comp_vs_intrinsic_merged.json"))
    rows = rows[rows["name"].isin(ci)].reset_index(drop=True)
    M = np.vstack([theta.loc[[s for s in r.samples if s in theta.index]].mean().to_numpy()
                   for r in rows.itertuples()])
    return rows, M, {k: v["cell_intrinsic_frac"] for k, v in ci.items()}


SUPER = {"AML entity": "AML", "MDR mutation": "AML", "MDS cytogenetics": "AML",
         "B-ALL subtype": "B-ALL", "T-ALL subtype": "T-ALL"}
SUPERCOL = {"AML": "#1a6faa", "B-ALL": "#c05a97", "T-ALL": "#6f4fa0"}


def main():
    from matplotlib.transforms import blended_transform_factory
    rows, M, _ = load()
    E = (M - M.mean(0)) / (M.std(0) + 1e-9)
    labels = [f"{r.name}  (n={r.n})" for r in rows.itertuples()]
    tiers = rows["tier"].to_list()
    ycol = [NF.TIER[t] for t in tiers]
    seps = [i for i in range(1, len(rows)) if tiers[i] != tiers[i - 1]]           # tier subsets
    sgrp = [SUPER[t] for t in tiers]
    super_bounds = [i for i in range(1, len(rows)) if sgrp[i] != sgrp[i - 1]]      # AML/B-ALL/T-ALL
    n = len(rows)

    fig = plt.figure(figsize=(NF.COL2, 0.20 * n + 2.3))
    gs = fig.add_gridspec(2, 1, hspace=0.28)
    axA, axB = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[1, 0])

    imA = axA.imshow(M, aspect="auto", cmap=NF.SEQ, vmin=0, vmax=float(min(0.45, np.percentile(M, 99.5))))
    axA.set_title("Mean estimated state composition by subtype", fontsize=8, loc="left", pad=12)
    dv = float(np.percentile(np.abs(E), 98))
    imB = axB.imshow(E, aspect="auto", cmap=NF.DIVERGING, norm=TwoSlopeNorm(0, -dv, dv))
    axB.set_title("Relative enrichment within each state (z-score across subtypes)", fontsize=8,
                  loc="left", pad=12)

    for ax, im, clab in [(axA, imA, "mean fraction"), (axB, imB, "z-score")]:
        ax.set_xticks(range(len(STATES))); ax.set_xticklabels(STATES, rotation=52, ha="right", fontsize=5.6)
        for b in LIN_BOUNDS:
            ax.axvline(b - 0.5, color="#8a8a8a", lw=0.9, ls=":")
        for s in seps:                          # thin: tier subsets
            ax.axhline(s - 0.5, color="w", lw=1.3)
        for s in super_bounds:                  # thick: AML / B-ALL / T-ALL groups
            ax.axhline(s - 0.5, color="#111", lw=2.6)
        ax.tick_params(length=0)
        for sp in ax.spines.values():
            sp.set_linewidth(0.5)
        cb = fig.colorbar(im, ax=ax, fraction=0.018, pad=0.015)
        cb.set_label(clab, fontsize=6.5); cb.ax.tick_params(labelsize=5.5, width=0.5, length=2)
        cb.outline.set_linewidth(0.5)
        # A fixed lineage strip makes the columns readable without reusing method colors.
        lineage_colors = [NF.LINEAGE[lineage] for _, lineage in STATE_ORDER]
        strip = ax.inset_axes([0, 1.012, 1, 0.025], transform=ax.transAxes)
        strip.imshow(np.arange(len(STATES))[None, :], aspect="auto",
                     cmap=ListedColormap(lineage_colors), interpolation="nearest")
        strip.set_axis_off()
    for ax in (axA, axB):
        ax.set_yticks(range(n)); ax.set_yticklabels(labels, fontsize=5.7)
        for yt, c in zip(ax.get_yticklabels(), ycol):
            yt.set_color(c); yt.set_fontweight("bold")
    NF.panel(axA, "a", dx=-0.25, dy=1.10)
    NF.panel(axB, "b", dx=-0.25, dy=1.10)

    # AML / B-ALL / T-ALL super-group brackets + labels on the far left
    trans = blended_transform_factory(axA.transAxes, axA.transData)
    seg = [0] + super_bounds + [n]
    for a, b in zip(seg[:-1], seg[1:]):
        g = sgrp[a]; col = SUPERCOL[g]; cen = (a + b - 1) / 2
        axA.plot([-0.245, -0.245], [a - 0.4, b - 0.6], transform=trans, color=col, lw=3,
                 solid_capstyle="round", clip_on=False)
        axA.text(-0.285, cen, g, transform=trans, rotation=90, ha="center", va="center",
                 fontsize=7, fontweight="bold", color=col, clip_on=False)

    lineages = ["primitive", "myeloid", "ery/mega", "B", "T/NK", "thymic"]
    handles = [Patch(facecolor=NF.LINEAGE[g], edgecolor="none", label=g) for g in lineages]
    fig.legend(handles=handles, ncol=6, loc="upper center", bbox_to_anchor=(0.57, 0.951),
               title="Reference-state lineage", title_fontsize=6.5)
    fig.suptitle("Differentiation-state associations across acute-leukemia molecular subtypes",
                 fontsize=9, y=0.997, fontweight="bold")
    fig.text(0.5, 0.976, "InstaPrism · bone-marrow + thymus reference · 35 states · 1,714 samples",
             ha="center", va="top", fontsize=6.5, color=NF.MUTED)
    fig.subplots_adjust(left=0.25, right=0.96, top=0.89, bottom=0.08, hspace=0.28)
    fig.savefig(HERE / "figure_skew_heatmap_merged.png", bbox_inches="tight")
    fig.savefig(HERE / "figure_skew_heatmap_merged.pdf", bbox_inches="tight")
    print(f"wrote figure_skew_heatmap_merged.png/.pdf  ({n} aberrations x {len(STATES)} states, 2 panels)")


if __name__ == "__main__":
    main()
