"""Per-cell-type matched validation: single-cell vs deconvolved fraction, per state.

One panel per cell state; each point is one of the 16 matched Leucegene specimens
(x = single-cell projected fraction, y = bulk deconvolved fraction), overlaid for
NNLS / MuSiC / InstaPrism with a per-state Pearson r across the 16 samples. Shows
which cell types each method recovers vs misses. No-thymic, renormalized; only
states the single cell actually contains (max fraction > 0.02) are shown.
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
LINCOL = {"primitive": NF.BLUE, "myeloid": NF.ORANGE, "ery/mega": NF.VERM, "B": NF.GREEN, "T/NK": NF.PURPLE}
STATE_LIN = dict(MG.STATE_ORDER)


def renorm(df):
    d = df[NT].astype(float)
    return d.div(d.sum(1), axis=0).fillna(0.0)


def main():
    truth = renorm(pd.read_csv(HERE / "sc_composition_merged35.csv", index_col=0))
    preds = {m: renorm(MG.theta(m).reindex(truth.index)) for m in ["InstaPrism", "MuSiC", "NNLS"]}
    states = [s for s in NT if truth[s].max() > 0.02]  # states present in the single cell
    ncol = 5
    nrow = int(np.ceil(len(states) / ncol))

    fig, axes = plt.subplots(nrow, ncol, figsize=(2.05 * ncol, 2.05 * nrow))
    axes = np.atleast_1d(axes).ravel()
    for ax, st in zip(axes, states):
        vals = [truth[st].to_numpy()] + [preds[m][st].to_numpy() for m in MCOL]
        lim = max(0.05, float(np.max(np.concatenate(vals))) * 1.12)
        ax.plot([0, lim], [0, lim], color=NF.MUTED, lw=0.6, ls=(0, (3, 3)), zorder=1)
        for i, m in enumerate(["InstaPrism", "MuSiC", "NNLS"]):
            x, y = truth[st].to_numpy(), preds[m][st].to_numpy()
            ax.scatter(x, y, s=11, color=MCOL[m], alpha=0.8, edgecolors="white", linewidths=0.3, zorder=3)
            r = np.corrcoef(x, y)[0, 1] if x.std() > 0 and y.std() > 0 else np.nan
            rlab = f"{r:+.2f}" if r == r else "flat 0" if y.std() == 0 else "—"
            ax.text(0.05, 0.97 - i * 0.115, f"{m[:4]} {rlab}", transform=ax.transAxes,
                    fontsize=5.6, color=MCOL[m], va="top", ha="left", fontweight="bold")
        ax.set_title(st, fontsize=7, pad=2, color=LINCOL[STATE_LIN[st]], fontweight="bold")
        ax.set_xlim(-lim * 0.04, lim); ax.set_ylim(-lim * 0.04, lim)
        ax.set_xticks([0, round(lim / 2, 2)]); ax.set_yticks([0, round(lim / 2, 2)])
        ax.tick_params(labelsize=5.2, length=2, width=0.5)
        NF.despine(ax)
    for ax in axes[len(states):]:
        ax.axis("off")

    fig.supxlabel("single-cell projected fraction", fontsize=8.5, y=0.02)
    fig.supylabel("bulk deconvolved fraction", fontsize=8.5, x=0.005)
    handles = [plt.Line2D([], [], marker="o", ls="", ms=5, color=MCOL[m], label=m) for m in MCOL]
    fig.legend(handles=handles, loc="upper right", bbox_to_anchor=(0.998, 0.998), fontsize=7.5,
               ncol=3, frameon=False)
    fig.suptitle("Per-cell-type matched validation — single-cell vs deconvolved fraction across 16 specimens",
                 fontsize=10.5, fontweight="bold", x=0.5, y=1.0)
    fig.text(0.5, 0.982, "each point = one matched Leucegene specimen · per-state r across 16 · title colored by lineage · merged-35, no-thymic",
             fontsize=6.6, color=NF.MUTED, ha="center", va="top")
    fig.tight_layout(rect=(0.02, 0.03, 1, 0.975))
    fig.savefig(HERE / "figure_matched_percelltype_merged.png")
    fig.savefig(HERE / "figure_matched_percelltype_merged.pdf")
    print(f"wrote figure_matched_percelltype_merged.png/.pdf  ({len(states)} states x 16 samples x 3 methods)")


if __name__ == "__main__":
    main()
