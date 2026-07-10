"""Hero figure: the compositional fingerprint of every leukemia lesion.

InstaPrism (best GA2 method) mean cell-state composition for each AML/ALL lesion
class over the 27 Cordes-native Global Annotations 2 states, ordered
along the haematopoietic hierarchy. Thymic states are excluded -- they cannot
exist in marrow/PB specimens and are the deconvolution's known reference-bleed
artifact (the benchmark's primary AML control), and this is exactly the
composition axis the cell-intrinsic analysis is measured against.

Each lesion locks its blasts into a characteristic differentiation identity: the
"compositional" signal that flow already captures.
"""
from __future__ import annotations

import ast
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

# full 27-state column order along the hierarchy (thymic kept so T-ALL subtypes'
# thymocyte-arrest identity is representable -- the reason the thymus was integrated)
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
              "MDS cytogenetics": "AML MDS cytogenetics",
              "B-ALL subtype": "B-ALL", "T-ALL subtype": "T-ALL"}


def load():
    comp = pd.read_csv(HERE / "method_comparison" / "bayesprism_composition.csv", index_col=0)
    rows = pd.read_csv(HERE / "method_comparison" / "aberration_rows.csv")
    # drop the coarse "T-ALL" bucket: it double-counts the 150 StJude samples already
    # shown as the fine T-ALL subtype rows (TAL1/TLX3/HOXA/LMO1-2/NEC/NOS).
    rows = rows[rows["name"] != "T-ALL"].reset_index(drop=True)
    rows["samples"] = rows["samples"].apply(ast.literal_eval)
    mat = np.vstack([comp.loc[[s for s in r.samples if s in comp.index], STATES].mean().to_numpy()
                     for r in rows.itertuples()])
    mat = mat / mat.sum(1, keepdims=True)  # renormalize over the 27 states
    return rows, mat


def main():
    rows, mat = load()
    labels = [f"{r.name}  (n={r.n})" for r in rows.itertuples()]
    tiers = rows["tier"].to_list()
    bounds = [i for i in range(1, len(tiers)) if tiers[i] != tiers[i - 1]]

    fig = plt.figure(figsize=(NF.COL2, 0.208 * len(rows) + 1.5))
    gs = fig.add_gridspec(2, 3, height_ratios=[0.14, 4.0], width_ratios=[4.0, 0.16, 0.12],
                          hspace=0.015, wspace=0.02,
                          left=0.205, right=0.935, top=0.925, bottom=0.075)
    ax = fig.add_subplot(gs[1, 0])
    ax_top = fig.add_subplot(gs[0, 0], sharex=ax)    # lineage strip (top)
    ax_right = fig.add_subplot(gs[1, 1], sharey=ax)  # tier strip (right)
    cax = fig.add_subplot(gs[1, 2])

    vmax = float(np.percentile(mat, 99))
    im = ax.imshow(mat, aspect="auto", cmap=NF.SEQ, vmin=0, vmax=vmax)

    for b in bounds:  # tier block separators
        ax.axhline(b - 0.5, color="white", lw=1.8)
        ax.axhline(b - 0.5, color=NF.INK, lw=0.4)
    lin_bounds = [i for i in range(1, len(STATE_LIN)) if STATE_LIN[i] != STATE_LIN[i - 1]]
    for b in lin_bounds:
        ax.axvline(b - 0.5, color="white", lw=1.1)

    ax.set_xticks(range(len(STATES)))
    ax.set_xticklabels(STATES, rotation=55, ha="right", fontsize=6.0)
    ax.set_yticks(range(len(labels)))
    ax.set_yticklabels(labels, fontsize=6.1)
    ax.tick_params(length=0)
    for sp in ax.spines.values():
        sp.set_visible(True); sp.set_linewidth(0.5)

    # top lineage strip
    for j, lin in enumerate(STATE_LIN):
        ax_top.add_patch(Rectangle((j - 0.5, 0), 1, 1, color=NF.LINEAGE[lin], lw=0))
    for lin in LIN_ORDER:
        idx = [j for j, l in enumerate(STATE_LIN) if l == lin]
        ax_top.text(np.mean(idx), 0.5, lin, ha="center", va="center", fontsize=5.8,
                    color="white", fontweight="bold")
    ax_top.set_xlim(-0.5, len(STATES) - 0.5); ax_top.set_ylim(0, 1); ax_top.axis("off")

    # right tier strip
    for i, t in enumerate(tiers):
        ax_right.add_patch(Rectangle((0, i - 0.5), 1, 1, color=NF.TIER[t], lw=0))
    seg = [0] + bounds + [len(tiers)]
    for a, b in zip(seg[:-1], seg[1:]):
        ax_right.text(0.5, (a + b - 1) / 2, TIER_LABEL[tiers[a]], rotation=90,
                      ha="center", va="center", fontsize=5.6, color="white",
                      fontweight="bold", clip_on=False)
    ax_right.set_ylim(len(tiers) - 0.5, -0.5); ax_right.set_xlim(0, 1); ax_right.axis("off")

    cb = fig.colorbar(im, cax=cax)
    cb.set_label("mean cell-state fraction", fontsize=6.5)
    cb.ax.tick_params(labelsize=6, width=0.5, length=2)
    cb.outline.set_linewidth(0.5)

    fig.text(0.205, 0.965, "Compositional fingerprint of leukemia lesions", fontsize=9,
             fontweight="bold", ha="left", va="bottom")
    fig.text(0.205, 0.945,
             "InstaPrism deconvolution · 27 Global Annotations 2 states (thymic kept for T-ALL) · n = 1,714 bulk transcriptomes",
             fontsize=6.8, color=NF.MUTED, ha="left", va="bottom")
    fig.savefig(HERE / "figure_composition_fingerprint.png")
    fig.savefig(HERE / "figure_composition_fingerprint.pdf")
    print(f"wrote figure_composition_fingerprint.png / .pdf  ({mat.shape[0]} lesions x {mat.shape[1]} states)")


if __name__ == "__main__":
    main()
