"""Per-sample COARSE matched validation: single-cell vs deconvolved fraction, 4x4.

16 matched Leucegene specimens, one panel each. Within a panel, each point is one of
the 5 broad lineages (primitive / myeloid / ery-mega / B / T-NK): x = single-cell
projected fraction, y = bulk deconvolved fraction, overlaid for NNLS / MuSiC /
InstaPrism. Per-panel r is the per-sample coarse Pearson -> its mean over 16 is the
headline coarse benchmark (InstaPrism 0.86 > MuSiC 0.70 > NNLS 0.51).
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent.parent / "src"))
import natfig as NF  # noqa: E402
import merged35 as MG  # noqa: E402

NF.apply()
METHODS = ["InstaPrism", "MuSiC", "NNLS"]
MCOL = NF.METHOD
LIN5 = ["primitive", "myeloid", "ery/mega", "B", "T/NK"]
MARKER = {"primitive": "o", "myeloid": "s", "ery/mega": "^", "B": "D", "T/NK": "P"}
COARSE = {g: [s for s, l in MG.STATE_ORDER if l == g] for g in LIN5}


def coarse(df):
    C = pd.DataFrame({g: df[COARSE[g]].sum(1) for g in LIN5})
    return C.div(C.sum(1), axis=0).fillna(0.0)


def main():
    truth = coarse(pd.read_csv(HERE / "sc_composition_merged35.csv", index_col=0))
    preds = {m: coarse(MG.theta(m).reindex(truth.index)) for m in METHODS}
    samples = list(truth.index)

    means = {m: [] for m in METHODS}
    fig, axes = plt.subplots(4, 4, figsize=(NF.COL2, 7.35), sharex=True, sharey=True)
    for k, (ax, samp) in enumerate(zip(axes.ravel(), samples)):
        ax.plot([0, 1], [0, 1], color=NF.MUTED, lw=0.65, ls=(0, (3, 3)), zorder=1)
        for i, m in enumerate(METHODS):
            x = truth.loc[samp].to_numpy(); y = preds[m].loc[samp].to_numpy()
            for j, lineage in enumerate(LIN5):
                ax.scatter(x[j], y[j], s=18, marker=MARKER[lineage], color=MCOL[m], alpha=0.88,
                           edgecolors="white", linewidths=0.4, zorder=3)
            r = np.corrcoef(x, y)[0, 1] if x.std() > 0 and y.std() > 0 else np.nan
            means[m].append(r)
            short = {"InstaPrism": "IP", "MuSiC": "MuSiC", "NNLS": "NNLS"}[m]
            ax.text(0.04, 0.96 - i * 0.105, f"{short}  r={r:.2f}", transform=ax.transAxes,
                    fontsize=5.2, color=MCOL[m], va="top", ha="left", fontweight="bold")
        ax.set_title(str(samp), fontsize=6.4, pad=2.5)
        ax.set_xlim(-0.03, 1.03); ax.set_ylim(-0.03, 1.03)
        ax.set_xticks([0, 0.5, 1.0]); ax.set_yticks([0, 0.5, 1.0])
        ax.tick_params(labelsize=5.4, length=2, width=0.5)
        ax.set_aspect("equal", adjustable="box")
        NF.despine(ax)

    mr = {m: np.nanmean(means[m]) for m in METHODS}
    fig.supxlabel("Single-cell projected fraction", fontsize=7.5, y=0.052)
    fig.supylabel("Bulk deconvolved fraction", fontsize=7.5, x=0.025)
    method_handles = [Line2D([], [], marker="o", ls="", ms=4.2, color=MCOL[m], label=m) for m in METHODS]
    lineage_handles = [Line2D([], [], marker=MARKER[g], ls="", ms=4.2, color=NF.INK,
                              markerfacecolor="white", label=g) for g in LIN5]
    leg1 = fig.legend(handles=method_handles, loc="upper left", bbox_to_anchor=(0.075, 0.932),
                      ncol=3, title="Method", title_fontsize=6.5)
    fig.add_artist(leg1)
    fig.legend(handles=lineage_handles, loc="upper right", bbox_to_anchor=(0.99, 0.932),
               ncol=5, title="Lineage (marker)", title_fontsize=6.5)
    fig.suptitle("Per-specimen broad-lineage agreement", fontsize=9, fontweight="bold", y=0.995)
    fig.text(0.5, 0.962, "16 matched AML specimens · five lineages per specimen · dashed line indicates equality",
             fontsize=6.5, color=NF.MUTED, ha="center", va="top")
    fig.tight_layout(rect=(0.04, 0.07, 1, 0.87), h_pad=1.0, w_pad=0.8)
    fig.savefig(HERE / "figure_matched_persample_coarse_merged.png")
    fig.savefig(HERE / "figure_matched_persample_coarse_merged.pdf")
    print(f"wrote figure_matched_persample_coarse_merged.png/.pdf  | mean coarse r "
          f"Inst={mr['InstaPrism']:.3f} MuSiC={mr['MuSiC']:.3f} NNLS={mr['NNLS']:.3f}")


if __name__ == "__main__":
    main()
