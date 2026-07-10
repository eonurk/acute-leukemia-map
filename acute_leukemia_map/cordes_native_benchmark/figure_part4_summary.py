"""Part-4 summary figure — composition vs cell-intrinsic across all lesions at once.

The interactive explorer in section 4 shows one lesion at a time. This is its
static counterpart: every well-powered lesion, ranked by cell-intrinsic fraction.

a  held-out AUC, composition model -> composition + expression model (dumbbell).
b  share of above-chance detectability: compositional (grey) vs cell-intrinsic (color).

Reads the same data/intrinsic.js the interactive figure reads, so the two cannot disagree.
Lesions carrying a `note` are clamps rather than estimates and are excluded here; the
interactive version can show them on request.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(ROOT / "src"))
import natfig as NF  # noqa: E402

NF.apply()
DATA = ROOT / "distill_writeup" / "data" / "intrinsic.js"
OUT = ROOT / "distill_writeup" / "figures" / "figure_part4_summary"


def lesions():
    """The interpretable lesions from data/intrinsic.js, ranked by cell-intrinsic fraction."""
    src = DATA.read_text()
    d = json.loads(src[src.index("{"):].strip().rstrip(";"))
    rows = [(l["name"], l["tier"], l["n"], l["auc_comp"], l["auc_both"], l["intrinsic"])
            for l in d["lesions"] if not l.get("note")]
    return sorted(rows, key=lambda r: r[5])


def main():
    rows = lesions()
    n = len(rows)
    ys = list(range(n))[::-1]  # first row (most compositional) at the top

    fig = plt.figure(figsize=(NF.COL2, 0.205 * n + 1.35))
    gs = fig.add_gridspec(1, 2, width_ratios=[2.35, 1.55], wspace=0.06,
                          left=0.175, right=0.965, top=0.885, bottom=0.095)
    axA, axB = fig.add_subplot(gs[0]), fig.add_subplot(gs[1])

    for ax in (axA, axB):
        ax.set_ylim(-0.85, n - 0.15)
        ax.tick_params(axis="y", length=0)
        ax.spines["left"].set_visible(False)

    # ---- a: AUC dumbbell ---------------------------------------------------
    axA.axvline(0.5, color=NF.INK, lw=0.5, ls=(0, (3, 2)), zorder=0)
    axA.text(0.503, n - 0.6, "chance", fontsize=5.6, color=NF.MUTED, ha="left", va="bottom")
    for y, (name, tier, nn, comp, both, intr) in zip(ys, rows):
        col = NF.TIER[tier]
        axA.axhline(y, color=NF.GRID, lw=0.5, zorder=0)
        axA.plot([comp, both], [y, y], color=col, lw=1.5, alpha=0.45, zorder=1,
                 solid_capstyle="round")
        axA.plot([comp], [y], "o", ms=4.2, mfc="white", mec=NF.GREY_FILL, mew=1.2, zorder=2)
        axA.plot([both], [y], "o", ms=4.2, color=col, zorder=2)

    axA.set_yticks(ys)
    axA.set_yticklabels([f"{r[0]}  (n={r[2]})" for r in rows], fontsize=6.1)
    for lab, r in zip(axA.get_yticklabels(), rows):
        lab.set_color(NF.TIER[r[1]])
    axA.set_xlim(0.5 - 0.035, 1.02)
    axA.set_xticks([0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
    axA.set_xlabel("held-out AUC")
    NF.panel(axA, "a", dx=-0.30, dy=1.055)
    axA.set_title("DETECTABILITY  ·  composition → composition + expression",
                  fontsize=6.6, pad=9)

    # ---- b: share of above-chance signal -----------------------------------
    for y, (name, tier, nn, comp, both, intr) in zip(ys, rows):
        col = NF.TIER[tier]
        axB.barh(y, 1 - intr, height=0.56, color=NF.GREY_FILL, lw=0)
        axB.barh(y, intr, left=1 - intr, height=0.56, color=col, lw=0)
        axB.text(1.03, y, f"{intr * 100:.0f}%", fontsize=5.9, color=col,
                 va="center", ha="left", fontweight="bold")

    axB.set_yticks([])
    axB.set_xlim(0, 1)
    axB.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
    axB.set_xticklabels(["0", "25", "50", "75", "100%"])
    axB.set_xlabel("share of above-chance detectability")
    NF.panel(axB, "b", dx=-0.035, dy=1.055)
    axB.set_title("DECOMPOSITION  ·  grey composition, color cell-intrinsic",
                  fontsize=6.6, pad=9)

    # ---- legend ------------------------------------------------------------
    tiers = ["AML entity", "MDR mutation", "MDS cytogenetics", "B-ALL subtype", "T-ALL subtype"]
    handles = [Line2D([], [], marker="o", ls="", ms=4.2, color=NF.TIER[t], label=t) for t in tiers]
    handles.insert(0, Line2D([], [], marker="o", ls="", ms=4.2, mfc="white",
                             mec=NF.GREY_FILL, mew=1.2, label="composition only"))
    fig.legend(handles=handles, loc="lower center", ncol=6, fontsize=6.1,
               bbox_to_anchor=(0.55, -0.005), columnspacing=1.1)

    for ext in ("png", "pdf"):
        fig.savefig(f"{OUT}.{ext}")
    print(f"wrote {OUT}.png  ({n} lesions)")


if __name__ == "__main__":
    main()
