"""STANDARD composition fingerprint — merged-35 InstaPrism (absolute mean composition)."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent.parent / "src"))
import natfig as NF  # noqa: E402
import merged35 as MG  # noqa: E402

NF.apply()


def main():
    r = MG.rows()
    mat = MG.mean_composition(MG.theta(), r)
    mat = mat / mat.sum(1, keepdims=True)
    labels = [f"{row.name}  (n={row.n})" for row in r.itertuples()]
    tiers = r["tier"].to_list()
    bounds = [i for i in range(1, len(tiers)) if tiers[i] != tiers[i - 1]]
    lin_bounds = [i for i in range(1, len(MG.STATE_LIN)) if MG.STATE_LIN[i] != MG.STATE_LIN[i - 1]]

    fig = plt.figure(figsize=(NF.COL2 + 0.6, 0.208 * len(r) + 1.5))
    gs = fig.add_gridspec(2, 3, height_ratios=[0.14, 4.0], width_ratios=[4.0, 0.16, 0.12],
                          hspace=0.015, wspace=0.02, left=0.20, right=0.94, top=0.925, bottom=0.09)
    ax = fig.add_subplot(gs[1, 0]); ax_top = fig.add_subplot(gs[0, 0], sharex=ax)
    ax_right = fig.add_subplot(gs[1, 1], sharey=ax); cax = fig.add_subplot(gs[1, 2])

    im = ax.imshow(mat, aspect="auto", cmap=NF.SEQ, vmin=0, vmax=float(np.percentile(mat, 99)))
    for b in bounds:
        ax.axhline(b - 0.5, color="white", lw=1.8); ax.axhline(b - 0.5, color=NF.INK, lw=0.4)
    for b in lin_bounds:
        ax.axvline(b - 0.5, color="white", lw=1.1)
    ax.set_xticks(range(len(MG.STATES))); ax.set_xticklabels(MG.STATES, rotation=55, ha="right", fontsize=5.6)
    ax.set_yticks(range(len(labels))); ax.set_yticklabels(labels, fontsize=6.1)
    ax.tick_params(length=0)
    for sp in ax.spines.values():
        sp.set_linewidth(0.5)

    for j, lin in enumerate(MG.STATE_LIN):
        ax_top.add_patch(Rectangle((j - 0.5, 0), 1, 1, color=NF.LINEAGE[lin], lw=0))
    for lin in MG.LIN_ORDER:
        idx = [j for j, l in enumerate(MG.STATE_LIN) if l == lin]
        ax_top.text(np.mean(idx), 0.5, lin, ha="center", va="center", fontsize=5.4,
                    color="white", fontweight="bold")
    ax_top.set_xlim(-0.5, len(MG.STATES) - 0.5); ax_top.set_ylim(0, 1); ax_top.axis("off")

    for i, t in enumerate(tiers):
        ax_right.add_patch(Rectangle((0, i - 0.5), 1, 1, color=NF.TIER[t], lw=0))
    seg = [0] + bounds + [len(tiers)]
    for a, b in zip(seg[:-1], seg[1:]):
        ax_right.text(0.5, (a + b - 1) / 2, MG.TIER_LABEL[tiers[a]], rotation=90, ha="center",
                      va="center", fontsize=5.6, color="white", fontweight="bold", clip_on=False)
    ax_right.set_ylim(len(tiers) - 0.5, -0.5); ax_right.set_xlim(0, 1); ax_right.axis("off")

    cb = fig.colorbar(im, cax=cax); cb.set_label("mean cell-state fraction", fontsize=6.5)
    cb.ax.tick_params(labelsize=6, width=0.5, length=2); cb.outline.set_linewidth(0.5)

    fig.text(0.20, 0.965, "Compositional fingerprint of leukemia lesions", fontsize=9,
             fontweight="bold", ha="left", va="bottom")
    fig.text(0.20, 0.945, MG.REF_TAG + " bulk transcriptomes", fontsize=6.8, color=NF.MUTED,
             ha="left", va="bottom")
    fig.savefig(HERE / "figure_composition_fingerprint_merged.png")
    fig.savefig(HERE / "figure_composition_fingerprint_merged.pdf")
    print(f"wrote figure_composition_fingerprint_merged.png/.pdf  ({len(r)} lesions x {len(MG.STATES)} states)")


if __name__ == "__main__":
    main()
