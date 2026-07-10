"""STANDARD method-comparison heatmap — NNLS / MuSiC / InstaPrism on merged-35.

Mean absolute composition per lesion for each method, same 35 states. InstaPrism is
the benchmarked best (matched no-thymic coarse 0.855 / fine 0.541); shown alongside
NNLS and MuSiC so the method choice is visible.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Rectangle

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent.parent / "src"))
import natfig as NF  # noqa: E402
import merged35 as MG  # noqa: E402

NF.apply()
AMBER = LinearSegmentedColormap.from_list("amber", ["#0d1524", "#3a4a63", "#e0872a", "#ffd9a0"])
SCORES = {"NNLS": "coarse 0.51 · fine 0.20", "MuSiC": "coarse 0.70 · fine 0.44",
          "InstaPrism": "coarse 0.86 · fine 0.54  ← best"}


def main():
    r = MG.rows()
    mats = {m: MG.mean_composition(MG.theta(m), r) for m in ["NNLS", "MuSiC", "InstaPrism"]}
    for m in mats:
        mats[m] = mats[m] / mats[m].sum(1, keepdims=True)
    labels = [f"{row.name}  (n={row.n})" for row in r.itertuples()]
    tiers = r["tier"].to_list()
    bounds = [i for i in range(1, len(tiers)) if tiers[i] != tiers[i - 1]]
    lin_bounds = [i for i in range(1, len(MG.STATE_LIN)) if MG.STATE_LIN[i] != MG.STATE_LIN[i - 1]]
    n = len(r)
    vmax = float(min(0.45, np.percentile(np.concatenate(list(mats.values())), 99.5)))

    fig = plt.figure(figsize=(13.5, 0.238 * n + 2.2))
    gs = fig.add_gridspec(1, 4, width_ratios=[1, 1, 1, 0.04], wspace=0.06, left=0.135, right=0.965,
                          top=0.86, bottom=0.11)
    axes = [fig.add_subplot(gs[0, i]) for i in range(3)]
    cax = fig.add_subplot(gs[0, 3])
    im = None
    for k, (m, ax) in enumerate(zip(["NNLS", "MuSiC", "InstaPrism"], axes)):
        im = ax.imshow(mats[m], aspect="auto", cmap=AMBER, vmin=0, vmax=vmax)
        for b in bounds:
            ax.axhline(b - 0.5, color="white", lw=1.4)
        for b in lin_bounds:
            ax.axvline(b - 0.5, color="#5a5a5a", lw=0.5)
        ax.set_xticks(range(len(MG.STATES))); ax.set_xticklabels(MG.STATES, rotation=60, ha="right", fontsize=4.8)
        ax.tick_params(length=0)
        for sp in ax.spines.values():
            sp.set_linewidth(0.5)
        ax.set_title(m, loc="left", fontsize=9.5, fontweight="bold")
        ax.text(0, 1.03, SCORES[m], transform=ax.transAxes, fontsize=5.8,
                color=(NF.BLUE if m == "InstaPrism" else NF.MUTED), va="bottom", fontweight="bold")
        if k == 0:
            ax.set_yticks(range(n)); ax.set_yticklabels(labels, fontsize=5.8)
            for yt, t in zip(ax.get_yticklabels(), tiers):
                yt.set_color(NF.TIER[t]); yt.set_fontweight("bold")
        else:
            ax.set_yticks([])

    cb = fig.colorbar(im, cax=cax); cb.set_label("mean fraction", fontsize=6.5)
    cb.ax.tick_params(labelsize=6, width=0.5, length=2); cb.outline.set_linewidth(0.5)
    fig.suptitle("Deconvolution method comparison on the merged-35 reference   ·   "
                 "matched-benchmark accuracy in each subtitle", fontsize=11, y=0.945, x=0.135, ha="left")
    fig.savefig(HERE / "figure_method_heatmap_merged.png", bbox_inches="tight")
    fig.savefig(HERE / "figure_method_heatmap_merged.pdf", bbox_inches="tight")
    print(f"wrote figure_method_heatmap_merged.png/.pdf  ({n} lesions x {len(MG.STATES)} states x 3 methods)")


if __name__ == "__main__":
    main()
