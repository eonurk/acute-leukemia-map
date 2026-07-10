"""Coarse-lineage matched validation: single-cell vs deconvolved fraction.

One panel per broad lineage (primitive / myeloid / ery-mega / B / T-NK). Each point
is one of the 16 matched Leucegene specimens: x = single-cell projected fraction,
y = bulk deconvolved fraction, overlaid for NNLS / MuSiC / InstaPrism with a per-
lineage Pearson r across the 16 samples. No-thymic, coarse-normalized (matches the
coarse benchmark: InstaPrism 0.855 > MuSiC 0.70 > NNLS 0.51).
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent.parent / "src"))
import natfig as NF  # noqa: E402
import merged35 as MG  # noqa: E402

NF.apply()
MCOL = {"InstaPrism": NF.BLUE, "MuSiC": NF.GREEN, "NNLS": NF.ORANGE}
LIN5 = ["primitive", "myeloid", "ery/mega", "B", "T/NK"]
LINCOL = {"primitive": NF.BLUE, "myeloid": NF.ORANGE, "ery/mega": NF.VERM, "B": NF.GREEN, "T/NK": NF.PURPLE}
COARSE = {g: [s for s, l in MG.STATE_ORDER if l == g] for g in LIN5}
LIN_LABEL = {"primitive": "primitive / HSPC", "myeloid": "myeloid", "ery/mega": "erythroid / mega",
             "B": "B lineage", "T/NK": "T / NK"}


def coarse(df):
    C = pd.DataFrame({g: df[COARSE[g]].sum(1) for g in LIN5})
    return C.div(C.sum(1), axis=0).fillna(0.0)


def main():
    truth = coarse(pd.read_csv(HERE / "sc_composition_merged35.csv", index_col=0))
    preds = {m: coarse(MG.theta(m).reindex(truth.index)) for m in MCOL}

    fig, axes = plt.subplots(2, 3, figsize=(9.2, 6.3))
    axes = axes.ravel()
    for ax, g in zip(axes, LIN5):
        vals = [truth[g].to_numpy()] + [preds[m][g].to_numpy() for m in MCOL]
        lim = max(0.1, float(np.max(np.concatenate(vals))) * 1.12)
        ax.plot([0, lim], [0, lim], color=NF.MUTED, lw=0.7, ls=(0, (3, 3)), zorder=1)
        for i, m in enumerate(["InstaPrism", "MuSiC", "NNLS"]):
            x, y = truth[g].to_numpy(), preds[m][g].to_numpy()
            ax.scatter(x, y, s=26, color=MCOL[m], alpha=0.8, edgecolors="white", linewidths=0.4, zorder=3)
            r = np.corrcoef(x, y)[0, 1] if x.std() > 0 and y.std() > 0 else np.nan
            ax.text(0.05, 0.965 - i * 0.09, f"{m} r={r:+.2f}" if r == r else f"{m} r=—",
                    transform=ax.transAxes, fontsize=6.6, color=MCOL[m], va="top", ha="left", fontweight="bold",
                    bbox=dict(boxstyle="square,pad=0.08", fc="white", ec="none", alpha=0.7))
        ax.set_title(LIN_LABEL[g], fontsize=8.5, color=LINCOL[g], fontweight="bold", pad=3)
        ax.set_xlim(-lim * 0.03, lim); ax.set_ylim(-lim * 0.03, lim)
        ax.tick_params(labelsize=6, length=2.5, width=0.5)
        NF.despine(ax)
    axes[5].axis("off")
    # summary text in the empty 6th panel
    mean_r = {m: np.nanmean([np.corrcoef(truth[g], preds[m][g])[0, 1]
                             if truth[g].std() > 0 and preds[m][g].std() > 0 else np.nan for g in LIN5])
              for m in MCOL}
    axes[5].text(0.08, 0.82, "mean per-lineage r", fontsize=8, fontweight="bold", color=NF.INK, transform=axes[5].transAxes)
    for i, m in enumerate(["InstaPrism", "MuSiC", "NNLS"]):
        axes[5].text(0.12, 0.66 - i * 0.13, f"{m}", fontsize=8, color=MCOL[m], fontweight="bold", transform=axes[5].transAxes)
        axes[5].text(0.72, 0.66 - i * 0.13, f"{mean_r[m]:+.2f}", fontsize=8, color=MCOL[m], fontweight="bold", transform=axes[5].transAxes)
    axes[5].text(0.08, 0.20, "matched benchmark (per-sample):\ncoarse r 0.86 / 0.70 / 0.51", fontsize=6.2,
                 color=NF.MUTED, transform=axes[5].transAxes, va="top")

    fig.supxlabel("single-cell projected fraction", fontsize=8.5, y=0.03)
    fig.supylabel("bulk deconvolved fraction", fontsize=8.5, x=0.01)
    handles = [plt.Line2D([], [], marker="o", ls="", ms=5, color=MCOL[m], label=m) for m in MCOL]
    fig.legend(handles=handles, loc="upper right", bbox_to_anchor=(0.995, 0.995), fontsize=7.5, ncol=3, frameon=False)
    fig.suptitle("Coarse-lineage matched validation — single-cell vs deconvolved fraction",
                 fontsize=11, fontweight="bold", x=0.5, y=1.0)
    fig.text(0.5, 0.972, "each point = one matched Leucegene specimen (n=16) · 5 broad lineages · merged-35 InstaPrism/MuSiC/NNLS",
             fontsize=6.8, color=NF.MUTED, ha="center", va="top")
    fig.tight_layout(rect=(0.03, 0.04, 1, 0.965))
    fig.savefig(HERE / "figure_matched_coarse_merged.png")
    fig.savefig(HERE / "figure_matched_coarse_merged.pdf")
    print(f"wrote figure_matched_coarse_merged.png/.pdf  (5 lineages x 16 samples x 3 methods)")


if __name__ == "__main__":
    main()
