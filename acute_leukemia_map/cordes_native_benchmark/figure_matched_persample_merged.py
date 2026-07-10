"""Per-sample matched validation: single-cell vs deconvolved composition, 4x4 grid.

16 matched Leucegene specimens (bulk + scRNA), one panel each. Within a panel, each
point is a cell state: x = single-cell projected fraction, y = bulk deconvolved
fraction, overlaid for NNLS / MuSiC / InstaPrism. No-thymic states, renormalized
(the AML control), so per-panel Pearson r matches the fine no-thymic benchmark.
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
NT = [s for s in MG.STATES if s not in MG.THYMIC]


def renorm(df):
    d = df[NT].astype(float)
    return d.div(d.sum(1), axis=0).fillna(0.0)


def main():
    truth = renorm(pd.read_csv(HERE / "sc_composition_merged35.csv", index_col=0))
    preds = {m: renorm(MG.theta(m).reindex(truth.index)) for m in ["InstaPrism", "MuSiC", "NNLS"]}
    samples = list(truth.index)

    fig, axes = plt.subplots(4, 4, figsize=(8.6, 8.9))
    lim = 0.6
    for k, (ax, samp) in enumerate(zip(axes.ravel(), samples)):
        ax.plot([0, lim], [0, lim], color=NF.MUTED, lw=0.6, ls=(0, (3, 3)), zorder=1)
        rtxt = []
        for m in ["InstaPrism", "MuSiC", "NNLS"]:
            x = truth.loc[samp].to_numpy(); y = preds[m].loc[samp].to_numpy()
            ax.scatter(x, y, s=7, color=MCOL[m], alpha=0.75, edgecolors="none", zorder=3)
            r = np.corrcoef(x, y)[0, 1] if x.std() > 0 and y.std() > 0 else np.nan
            rtxt.append((m, r))
        for i, (m, r) in enumerate(rtxt):
            ax.text(0.04, 0.97 - i * 0.11, f"{m[:4]} r={r:.2f}", transform=ax.transAxes,
                    fontsize=5.4, color=MCOL[m], va="top", ha="left", fontweight="bold")
        ax.set_title(samp, fontsize=6.5, pad=2)
        ax.set_xlim(-0.02, lim); ax.set_ylim(-0.02, lim)
        ax.set_xticks([0, 0.25, 0.5]); ax.set_yticks([0, 0.25, 0.5])
        ax.tick_params(labelsize=5.2, length=2, width=0.5)
        NF.despine(ax)
        if k % 4 != 0:
            ax.set_yticklabels([])
        if k < 12:
            ax.set_xticklabels([])

    fig.supxlabel("single-cell projected fraction", fontsize=8, y=0.045)
    fig.supylabel("bulk deconvolved fraction", fontsize=8, x=0.04)
    handles = [plt.Line2D([], [], marker="o", ls="", ms=4, color=MCOL[m], label=m) for m in MCOL]
    fig.legend(handles=handles, loc="upper right", bbox_to_anchor=(0.995, 0.995),
               fontsize=7, ncol=3, frameon=False)
    fig.suptitle("Per-sample matched validation — single-cell vs deconvolved composition",
                 fontsize=10.5, fontweight="bold", x=0.5, y=1.0)
    fig.text(0.5, 0.975, "16 matched Leucegene specimens · 32 no-thymic merged-35 states · mean per-sample r: InstaPrism 0.54, MuSiC 0.44, NNLS 0.20 (per-sample mixed; NNLS weakest)",
             fontsize=6.4, color=NF.MUTED, ha="center", va="top")
    fig.tight_layout(rect=(0.05, 0.05, 1, 0.965))
    fig.savefig(HERE / "figure_matched_persample_merged.png")
    fig.savefig(HERE / "figure_matched_persample_merged.pdf")
    print(f"wrote figure_matched_persample_merged.png/.pdf  ({len(samples)} samples x 3 methods)")


if __name__ == "__main__":
    main()
