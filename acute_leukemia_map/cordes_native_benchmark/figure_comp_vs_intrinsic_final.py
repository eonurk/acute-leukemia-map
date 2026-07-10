"""Composition vs cell-intrinsic, InstaPrism 27-state GA2 — the paired figure.

LEFT  : DIFFERENTIAL composition, mean cell-state fraction in carriers minus the
        same-sublineage background (Δpi, diverging). The absolute mixture is
        dominated by shared background (ClassicalMono / thymic bleed), so the
        differential is what makes each aberration's distinctive shift -- and the
        small subsets -- legible: CEBPA->LMPP, del(5q)->Erythroid, TLX3->DN3, ...
RIGHT : held-out AUC decomposition (comp_vs_intrinsic_ga2.json) as a stacked bar --
        grey = detectable from composition alone, color = cell-intrinsic gain from
        an expression panel; label = % cell-intrinsic.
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
from matplotlib.patches import Rectangle

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(ROOT / "src"))
import natfig as NF  # noqa: E402

NF.apply()

STATE_ORDER = [
    ("HSC", "primitive"), ("MPP", "primitive"), ("LMPP", "primitive"),
    ("CMP", "primitive"), ("CLP", "primitive"),
    ("EoBasoMast", "myeloid"), ("ClassicalMono", "myeloid"),
    ("NonClassicalMono", "myeloid"), ("cDC", "myeloid"), ("pDC", "myeloid"),
    ("Erythroid", "ery/mega"), ("MKP", "ery/mega"),
    ("ProB", "B"), ("PreB", "B"), ("ImmatureB", "B"), ("MatureB", "B"), ("Plasma", "B"),
    ("BMT", "T/NK"), ("NK", "T/NK"), ("CD4", "T/NK"), ("CD8", "T/NK"),
    ("DN1", "thymic"), ("DN2", "thymic"), ("DN3", "thymic"),
    ("ISP", "thymic"), ("DP_CD3min", "thymic"), ("DP_CD3plus", "thymic"),
]
STATES = [s for s, _ in STATE_ORDER]
STATE_LIN = [l for _, l in STATE_ORDER]
LIN_ORDER = ["primitive", "myeloid", "ery/mega", "B", "T/NK", "thymic"]
TIER_LABEL = {"AML entity": "AML entity", "MDR mutation": "AML MDS-related mut.",
              "MDS cytogenetics": "AML MDS cytogenetics", "B-ALL subtype": "B-ALL",
              "T-ALL subtype": "T-ALL"}
TCOL = {"AML entity": NF.BLUE, "MDR mutation": NF.VERM, "MDS cytogenetics": NF.GREEN,
        "B-ALL subtype": NF.PURPLE, "T-ALL subtype": "#7D5BA6"}


def load():
    comp = pd.read_csv(HERE / "method_comparison" / "bayesprism_composition.csv", index_col=0)
    rows = pd.read_csv(HERE / "method_comparison" / "aberration_rows.csv")
    rows = rows[rows["name"] != "T-ALL"].reset_index(drop=True)
    rows["samples"] = rows["samples"].apply(ast.literal_eval)
    ci = json.load(open(HERE / "comp_vs_intrinsic_ga2.json"))
    rows = rows[rows["name"].isin(ci)].reset_index(drop=True)

    P = comp[STATES].astype(float)
    P = P.div(P.sum(1), axis=0)
    lineage = comp["lineage"].astype(str)
    is_tall = comp["aberration"].astype(str) == "T-ALL"
    grp = np.where(lineage == "AML", "AML", np.where(is_tall, "TALL", "BALL"))
    grp = pd.Series(grp, index=comp.index)

    dmat = []
    for r in rows.itertuples():
        car = [s for s in r.samples if s in P.index]
        g = grp.loc[car[0]]
        bg = grp.index[(grp == g) & ~grp.index.isin(car)]
        dmat.append(P.loc[car].mean().to_numpy() - P.loc[bg].mean().to_numpy())
    return rows, np.vstack(dmat), ci


def main():
    rows, dmat, ci = load()
    labels = [f"{r.name}  (n={r.n})" for r in rows.itertuples()]
    tiers = rows["tier"].to_list()
    bounds = [i for i in range(1, len(tiers)) if tiers[i] != tiers[i - 1]]
    lin_bounds = [i for i in range(1, len(STATE_LIN)) if STATE_LIN[i] != STATE_LIN[i - 1]]
    nrow = len(rows)

    fig = plt.figure(figsize=(NF.COL2 + 1.4, 0.216 * nrow + 1.6))
    gs = fig.add_gridspec(2, 5, height_ratios=[0.13, 4.0],
                          width_ratios=[3.3, 0.14, 0.11, 0.22, 2.05],
                          hspace=0.015, wspace=0.05,
                          left=0.135, right=0.975, top=0.875, bottom=0.105)
    axH = fig.add_subplot(gs[1, 0]); ax_top = fig.add_subplot(gs[0, 0], sharex=axH)
    ax_tier = fig.add_subplot(gs[1, 1])
    cax = fig.add_subplot(gs[1, 2])
    axB = fig.add_subplot(gs[1, 4])

    # differential composition heatmap (diverging, symmetric)
    vmax = float(np.percentile(np.abs(dmat), 98))
    im = axH.imshow(dmat, aspect="auto", cmap=NF.DIVERGING, vmin=-vmax, vmax=vmax)
    for b in bounds:
        axH.axhline(b - 0.5, color="white", lw=1.7); axH.axhline(b - 0.5, color=NF.INK, lw=0.35)
    for b in lin_bounds:
        axH.axvline(b - 0.5, color="white", lw=1.0)
    axH.set_xticks(range(len(STATES))); axH.set_xticklabels(STATES, rotation=60, ha="right", fontsize=5.4)
    axH.set_yticks(range(nrow)); axH.set_yticklabels(labels, fontsize=5.9)
    axH.tick_params(length=0)
    for sp in axH.spines.values():
        sp.set_linewidth(0.5)

    for j, lin in enumerate(STATE_LIN):
        ax_top.add_patch(Rectangle((j - 0.5, 0), 1, 1, color=NF.LINEAGE[lin], lw=0))
    for lin in LIN_ORDER:
        idx = [j for j, l in enumerate(STATE_LIN) if l == lin]
        ax_top.text(np.mean(idx), 0.5, lin, ha="center", va="center", fontsize=5.4,
                    color="white", fontweight="bold")
    ax_top.set_xlim(-0.5, len(STATES) - 0.5); ax_top.set_ylim(0, 1); ax_top.axis("off")

    # tier strip on the RIGHT of the heatmap (keeps lesion labels clear on the left)
    for i, t in enumerate(tiers):
        ax_tier.add_patch(Rectangle((0, i - 0.5), 1, 1, color=NF.TIER[t], lw=0))
    seg = [0] + bounds + [nrow]
    for a, b in zip(seg[:-1], seg[1:]):
        ax_tier.text(0.5, (a + b - 1) / 2, TIER_LABEL[tiers[a]], rotation=90, ha="center",
                     va="center", fontsize=5.2, color="white", fontweight="bold", clip_on=False)
    ax_tier.set_ylim(nrow - 0.5, -0.5); ax_tier.set_xlim(0, 1); ax_tier.axis("off")

    cb = fig.colorbar(im, cax=cax); cb.set_label("Δ fraction (carrier − background)", fontsize=6)
    cb.ax.tick_params(labelsize=5.5, width=0.5, length=2); cb.outline.set_linewidth(0.5)

    # cell-intrinsic stacked bar (own y-axis, matched ylim)
    for i, r in enumerate(rows.itertuples()):
        v = ci[r.name]
        comp_sig = max(v["auc_comp"] - 0.5, 0)
        gain = max(v["auc_both"] - v["auc_comp"], 0)
        axB.barh(i, comp_sig, color=NF.GREY_FILL, height=0.74, zorder=3)
        axB.barh(i, gain, left=comp_sig, color=TCOL[r.tier], height=0.74, zorder=3)
        axB.text(comp_sig + gain + 0.008, i, f"{v['cell_intrinsic_frac']:.0%}", va="center",
                 ha="left", fontsize=5.4, color=TCOL[r.tier], fontweight="bold")
    axB.set_ylim(nrow - 0.5, -0.5); axB.set_xlim(0, 0.62)
    axB.set_yticks([]); axB.set_xticks([0, 0.25, 0.5])
    axB.tick_params(length=2, width=0.5, labelsize=5.5)
    axB.set_xlabel("detection signal above chance  (AUC − 0.5)", fontsize=6)
    for sp in ["top", "right", "left"]:
        axB.spines[sp].set_visible(False)
    axB.grid(axis="x", color=NF.GRID, lw=0.5); axB.set_axisbelow(True)

    fig.text(0.135, 0.965, "Composition vs cell-intrinsic — every leukemia lesion on InstaPrism GA2",
             fontsize=9.5, fontweight="bold", ha="left", va="bottom")
    fig.text(0.135, 0.94, "27-state GA2 (thymic kept for T-ALL) · differential composition · held-out AUC decomposition · within-sublineage contrast · label = % intrinsic · n = 1,714",
             fontsize=6.2, color=NF.MUTED, ha="left", va="bottom")
    # panel labels lifted clear of the lineage strips
    fig.text(axH.get_position().x0, 0.89, "COMPOSITION SHIFT   ·   Δ cell-state fraction vs sublineage background",
             fontsize=7.5, fontweight="bold", ha="left", va="bottom")
    fig.text(axB.get_position().x0, 0.89, "CELL-INTRINSIC   ·   grey composition, color +expression",
             fontsize=7.5, fontweight="bold", ha="left", va="bottom")
    fig.savefig(HERE / "figure_comp_vs_intrinsic_final.png")
    fig.savefig(HERE / "figure_comp_vs_intrinsic_final.pdf")
    print(f"wrote figure_comp_vs_intrinsic_final.png/.pdf  ({nrow} lesions)")


if __name__ == "__main__":
    main()
