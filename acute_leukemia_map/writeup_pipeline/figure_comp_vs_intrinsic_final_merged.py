"""STANDARD composition-vs-cell-intrinsic paired figure — merged-35 InstaPrism.

LEFT  differential composition (Δ vs same-sublineage background, diverging).
RIGHT held-out AUC decomposition (comp_vs_intrinsic_merged.json), stacked bar.
"""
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
TCOL = {"AML entity": NF.BLUE, "MDR mutation": NF.VERM, "MDS cytogenetics": NF.GREEN,
        "B-ALL subtype": NF.PURPLE, "T-ALL subtype": "#7D5BA6"}


def main():
    r = MG.rows()
    ci = MG.intrinsic()
    dmat = MG.differential_composition(MG.theta(), r)
    labels = [f"{row.name}  (n={row.n})" for row in r.itertuples()]
    tiers = r["tier"].to_list()
    bounds = [i for i in range(1, len(tiers)) if tiers[i] != tiers[i - 1]]
    lin_bounds = [i for i in range(1, len(MG.STATE_LIN)) if MG.STATE_LIN[i] != MG.STATE_LIN[i - 1]]
    n = len(r)

    fig = plt.figure(figsize=(NF.COL2 + 1.9, 0.216 * n + 1.6))
    gs = fig.add_gridspec(2, 5, height_ratios=[0.13, 4.0],
                          width_ratios=[3.7, 0.14, 0.11, 0.22, 2.05],
                          hspace=0.015, wspace=0.05, left=0.135, right=0.975, top=0.875, bottom=0.105)
    axH = fig.add_subplot(gs[1, 0]); ax_top = fig.add_subplot(gs[0, 0], sharex=axH)
    ax_tier = fig.add_subplot(gs[1, 1]); cax = fig.add_subplot(gs[1, 2]); axB = fig.add_subplot(gs[1, 4])

    vmax = float(np.percentile(np.abs(dmat), 98))
    im = axH.imshow(dmat, aspect="auto", cmap=NF.DIVERGING, vmin=-vmax, vmax=vmax)
    for b in bounds:
        axH.axhline(b - 0.5, color="white", lw=1.7); axH.axhline(b - 0.5, color=NF.INK, lw=0.35)
    for b in lin_bounds:
        axH.axvline(b - 0.5, color="white", lw=1.0)
    axH.set_xticks(range(len(MG.STATES))); axH.set_xticklabels(MG.STATES, rotation=60, ha="right", fontsize=5.2)
    axH.set_yticks(range(n)); axH.set_yticklabels(labels, fontsize=5.9); axH.tick_params(length=0)
    for sp in axH.spines.values():
        sp.set_linewidth(0.5)

    for j, lin in enumerate(MG.STATE_LIN):
        ax_top.add_patch(Rectangle((j - 0.5, 0), 1, 1, color=NF.LINEAGE[lin], lw=0))
    for lin in MG.LIN_ORDER:
        idx = [j for j, l in enumerate(MG.STATE_LIN) if l == lin]
        ax_top.text(np.mean(idx), 0.5, lin, ha="center", va="center", fontsize=5.2,
                    color="white", fontweight="bold")
    ax_top.set_xlim(-0.5, len(MG.STATES) - 0.5); ax_top.set_ylim(0, 1); ax_top.axis("off")

    for i, t in enumerate(tiers):
        ax_tier.add_patch(Rectangle((0, i - 0.5), 1, 1, color=NF.TIER[t], lw=0))
    seg = [0] + bounds + [n]
    for a, b in zip(seg[:-1], seg[1:]):
        ax_tier.text(0.5, (a + b - 1) / 2, MG.TIER_LABEL[tiers[a]], rotation=90, ha="center",
                     va="center", fontsize=5.2, color="white", fontweight="bold", clip_on=False)
    ax_tier.set_ylim(n - 0.5, -0.5); ax_tier.set_xlim(0, 1); ax_tier.axis("off")

    cb = fig.colorbar(im, cax=cax); cb.set_label("Δ fraction (carrier − background)", fontsize=6)
    cb.ax.tick_params(labelsize=5.5, width=0.5, length=2); cb.outline.set_linewidth(0.5)

    import json
    full = json.load(open(MG.INTRINSIC_JSON))
    for i, row in enumerate(r.itertuples()):
        v = full.get(row.name)
        if v is None:
            continue
        comp_sig = max(v["auc_comp"] - 0.5, 0); gain = max(v["auc_both"] - v["auc_comp"], 0)
        axB.barh(i, comp_sig, color=NF.GREY_FILL, height=0.74, zorder=3)
        axB.barh(i, gain, left=comp_sig, color=TCOL[row.tier], height=0.74, zorder=3)
        axB.text(comp_sig + gain + 0.008, i, f"{v['cell_intrinsic_frac']:.0%}", va="center",
                 ha="left", fontsize=5.4, color=TCOL[row.tier], fontweight="bold")
    axB.set_ylim(n - 0.5, -0.5); axB.set_xlim(0, 0.62)
    axB.set_yticks([]); axB.set_xticks([0, 0.25, 0.5]); axB.tick_params(length=2, width=0.5, labelsize=5.5)
    axB.set_xlabel("detection signal above chance  (AUC − 0.5)", fontsize=6)
    for sp in ["top", "right", "left"]:
        axB.spines[sp].set_visible(False)
    axB.grid(axis="x", color=NF.GRID, lw=0.5); axB.set_axisbelow(True)

    fig.text(0.135, 0.96, "Composition vs cell-intrinsic — every leukemia lesion on merged-35 InstaPrism",
             fontsize=9.5, fontweight="bold", ha="left", va="bottom")
    fig.text(0.135, 0.933, "differential composition · held-out AUC decomposition · within-sublineage contrast · label = % intrinsic · " + MG.REF_TAG,
             fontsize=6.2, color=NF.MUTED, ha="left", va="bottom")
    fig.text(axH.get_position().x0, 0.89, "COMPOSITION SHIFT   ·   Δ cell-state fraction vs sublineage background",
             fontsize=7.5, fontweight="bold", ha="left", va="bottom")
    fig.text(axB.get_position().x0, 0.89, "CELL-INTRINSIC   ·   grey composition, color +expression",
             fontsize=7.5, fontweight="bold", ha="left", va="bottom")
    fig.savefig(HERE / "figure_comp_vs_intrinsic_final_merged.png")
    fig.savefig(HERE / "figure_comp_vs_intrinsic_final_merged.pdf")
    print(f"wrote figure_comp_vs_intrinsic_final_merged.png/.pdf  ({n} lesions)")


if __name__ == "__main__":
    main()
