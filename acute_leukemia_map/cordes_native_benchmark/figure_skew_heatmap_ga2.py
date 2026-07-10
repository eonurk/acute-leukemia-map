"""The skew map, rebuilt on InstaPrism 27-state GA2 (make_map.py design, new data).

Three panels, rows = aberrations grouped by tier:
  A. absolute mean composition  — what normal state each aberration resembles.
  B. z-score per state across aberrations — subtle driver-to-driver differences;
     z-scoring removes the ~uniform baseline (incl. the AML thymic-DP bleed), so
     what survives is each driver's SPECIFIC skew. All 27 states kept (thymic
     resolves T-ALL subtypes).
  C. cell-intrinsic fraction (comp_vs_intrinsic_ga2.json) — program beyond the mix.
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
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm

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
LYMPH_DIV = 12  # B onward is lymphoid
AMBER = LinearSegmentedColormap.from_list("amber", ["#0d1524", "#3a4a63", "#e0872a", "#ffd9a0"])


def load():
    comp = pd.read_csv(HERE / "method_comparison" / "bayesprism_composition.csv", index_col=0)
    rows = pd.read_csv(HERE / "method_comparison" / "aberration_rows.csv")
    rows = rows[rows["name"] != "T-ALL"].reset_index(drop=True)
    rows["samples"] = rows["samples"].apply(ast.literal_eval)
    ci = json.load(open(HERE / "comp_vs_intrinsic_ga2.json"))
    rows = rows[rows["name"].isin(ci)].reset_index(drop=True)
    P = comp[STATES].astype(float)
    P = P.div(P.sum(1), axis=0)
    M = np.vstack([P.loc[[s for s in r.samples if s in P.index]].mean().to_numpy()
                   for r in rows.itertuples()])
    return rows, M, {k: v["cell_intrinsic_frac"] for k, v in ci.items()}


def main():
    rows, M, ci = load()
    E = (M - M.mean(0)) / (M.std(0) + 1e-9)
    labels = [f"{r.name}  (n={r.n})" for r in rows.itertuples()]
    tiers = rows["tier"].to_list()
    ycol = [NF.TIER[t] for t in tiers]
    seps = [i for i in range(1, len(rows)) if tiers[i] != tiers[i - 1]]
    n = len(rows)

    fig = plt.figure(figsize=(14.5, 0.30 * n + 2.2))
    gs = fig.add_gridspec(1, 3, width_ratios=[1, 1, 0.40], wspace=0.5)
    axA, axB, axC = (fig.add_subplot(gs[0, i]) for i in range(3))

    imA = axA.imshow(M, aspect="auto", cmap=AMBER, vmin=0, vmax=float(min(0.45, np.percentile(M, 99.5))))
    axA.set_title("A. What each aberration resembles\n(absolute mean composition)", fontsize=10, loc="left")
    dv = float(np.percentile(np.abs(E), 98))
    imB = axB.imshow(E, aspect="auto", cmap="RdBu_r", norm=TwoSlopeNorm(0, -dv, dv))
    axB.set_title("B. Subtle differences between drivers\n(z-score per state, across aberrations)", fontsize=10, loc="left")

    for ax, im, clab in [(axA, imA, "mean fraction"), (axB, imB, "z-score")]:
        ax.set_xticks(range(len(STATES))); ax.set_xticklabels(STATES, rotation=55, ha="right", fontsize=6.5)
        ax.axvline(LYMPH_DIV - 0.5, color="#8a8a8a", lw=0.9, ls=":")
        for s in seps:
            ax.axhline(s - 0.5, color="w", lw=1.6)
        ax.tick_params(length=0)
        for sp in ax.spines.values():
            sp.set_linewidth(0.5)
        cb = fig.colorbar(im, ax=ax, fraction=0.026, pad=0.02)
        cb.set_label(clab, fontsize=7.5); cb.ax.tick_params(labelsize=6.5, width=0.5, length=2)
        cb.outline.set_linewidth(0.5)
    axA.set_yticks(range(n)); axA.set_yticklabels(labels, fontsize=7)
    for yt, c in zip(axA.get_yticklabels(), ycol):
        yt.set_color(c); yt.set_fontweight("bold")
    axB.set_yticks(range(n)); axB.set_yticklabels([])

    # C: cell-intrinsic fraction bars (light track + tier fill)
    y = np.arange(n)
    fr = [ci.get(r.name, np.nan) for r in rows.itertuples()]
    axC.barh(y, [1] * n, color="#e7edf4", height=0.82, zorder=1)
    axC.barh(y, fr, color=ycol, height=0.82, zorder=2)
    for yi, f in zip(y, fr):
        if f == f:
            axC.text(min(f, 0.98) + 0.02, yi, f"{f:.0%}", va="center", fontsize=6.5, color=NF.INK)
    axC.set_ylim(-0.5, n - 0.5); axC.invert_yaxis()
    axC.set_yticks([]); axC.set_xlim(0, 1.28); axC.set_xticks([0, 0.5, 1.0])
    axC.tick_params(labelsize=6.5, length=2, width=0.5)
    axC.set_xlabel("cell-intrinsic\nfraction", fontsize=8)
    axC.set_title("C. Beyond composition\n(program in the cells)", fontsize=10, loc="left")
    for s in seps:
        axC.axhline(s - 0.5, color="#bbb", lw=0.9)
    for sp in ["top", "right", "left"]:
        axC.spines[sp].set_visible(False)

    fig.suptitle("Every acute-leukemia aberration imposes a differentiation identity   ·   "
                 "InstaPrism GA2, 27 states, AML + ALL", fontsize=12, y=1.004, x=0.5, ha="center")
    fig.text(0.008, 0.5, "AML entities  →  MDR mutations  →  MDS cytogenetics  →  B-ALL  →  T-ALL",
             rotation=90, va="center", ha="left", fontsize=7.5, color=NF.MUTED)
    fig.subplots_adjust(left=0.11)
    fig.savefig(HERE / "figure_skew_heatmap_ga2.png", bbox_inches="tight")
    fig.savefig(HERE / "figure_skew_heatmap_ga2.pdf", bbox_inches="tight")
    print(f"wrote figure_skew_heatmap_ga2.png/.pdf  ({n} aberrations x {len(STATES)} states)")


if __name__ == "__main__":
    main()
