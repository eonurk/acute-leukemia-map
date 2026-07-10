"""Nature-style matplotlib defaults + a validated colorblind-safe palette.

One import for every figure in the story so they read as a single system.

- Typography: Arial (Nature's sans), true 5-7 pt sizing at physical figure widths.
- Marks: thin 0.6 pt spines, outward ticks, top/right despined, recessive grid.
- Color: Okabe-Ito categorical (CVD-safe; validated with the dataviz palette
  checker in both light and dark), one-hue sequential, gray-midpoint diverging.
- Editable text embedded (fonttype 42) so panels drop straight into Illustrator.

Physical widths follow Nature: single column 89 mm (3.50 in), 1.5-col 120 mm
(4.72 in), double column 183 mm (7.20 in).  Export at 400 dpi.
"""
from __future__ import annotations

import os

import matplotlib as mpl
from matplotlib.colors import LinearSegmentedColormap

# ---- Nature column widths (inches) -----------------------------------------
COL1, COL15, COL2 = 3.50, 4.72, 7.20

# ---- Okabe-Ito base (colorblind-safe) --------------------------------------
BLUE = "#0072B2"   # primitive / tier1 entity / InstaPrism (the winner)
ORANGE = "#E69F00" # myeloid / NNLS
GREEN = "#009E73"  # B / tier3 cytogenetic / MuSiC
VERM = "#D55E00"   # erythroid-mega / tier2 mutation
PURPLE = "#CC79A7" # T/NK
SKY = "#56B4E9"
YELLOW = "#F0E442"
INK = "#222222"    # primary text
MUTED = "#8A8A8A"  # secondary text / compositional gray
GRID = "#E6E6E6"
GREY_FILL = "#B8B8B8"  # "explained by composition" fill

# ---- Semantic maps (fixed order; never cycled) -----------------------------
METHOD = {"InstaPrism": BLUE, "NNLS": ORANGE, "MuSiC": GREEN}
TIER = {"tier1 entity": BLUE, "tier2 mutation": VERM, "tier3 cytogenetic": GREEN,
        "AML entity": BLUE, "MDR mutation": VERM, "MDS cytogenetics": GREEN,
        "B-ALL subtype": PURPLE, "T-ALL subtype": "#7D5BA6"}
LINEAGE = {"primitive": BLUE, "myeloid": ORANGE, "ery/mega": VERM,
           "erythroid": VERM, "B": GREEN, "T/NK": PURPLE, "thymic": "#B49FD8"}

# ---- Sequential (one hue, light->dark) & diverging (gray midpoint) ----------
SEQ = LinearSegmentedColormap.from_list(
    "nat_seq", ["#f7fbfd", "#d7e9f2", "#93c4de", "#3d8fc0", "#1b5e96", "#0b3355"])
DIVERGING = LinearSegmentedColormap.from_list(
    "nat_div", [BLUE, "#8FB8D4", "#EFEFEF", "#EBB27A", VERM])


def apply() -> None:
    """Install the Nature-style rcParams globally."""
    # Matplotlib stamps a wall-clock CreationDate into every PDF, so an unchanged
    # figure re-exports to different bytes and shows up as a spurious git diff.
    # SOURCE_DATE_EPOCH pins it; the PNGs are already deterministic.
    os.environ.setdefault("SOURCE_DATE_EPOCH", "0")
    mpl.rcParams.update({
        "figure.dpi": 130, "savefig.dpi": 400,
        "savefig.bbox": "tight", "savefig.facecolor": "white",
        "figure.facecolor": "white", "axes.facecolor": "white",
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "font.size": 7, "axes.titlesize": 8, "axes.labelsize": 7.5,
        "xtick.labelsize": 6.5, "ytick.labelsize": 6.5, "legend.fontsize": 6.5,
        "axes.linewidth": 0.6, "axes.edgecolor": INK, "axes.labelcolor": INK,
        "text.color": INK, "xtick.color": INK, "ytick.color": INK,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.titlelocation": "left", "axes.titlepad": 4.0,
        "axes.titleweight": "regular",
        "xtick.direction": "out", "ytick.direction": "out",
        "xtick.major.width": 0.6, "ytick.major.width": 0.6,
        "xtick.major.size": 2.6, "ytick.major.size": 2.6,
        "lines.linewidth": 1.1, "lines.markersize": 4.5,
        "legend.frameon": False, "legend.handlelength": 1.1,
        "legend.handletextpad": 0.5, "legend.columnspacing": 1.0,
        "grid.color": GRID, "grid.linewidth": 0.6,
        "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none",
    })


def panel(ax, letter: str, dx: float = -0.09, dy: float = 1.06, size: float = 9.5):
    """Bold lower-case panel letter in the Nature convention (a, b, c ...)."""
    ax.text(dx, dy, letter, transform=ax.transAxes, fontsize=size,
            fontweight="bold", va="top", ha="right", color=INK)


def despine(ax, left: bool = True, bottom: bool = True):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.spines["left"].set_visible(left)
    ax.spines["bottom"].set_visible(bottom)


def hgrid(ax, axis: str = "x"):
    ax.grid(axis=axis, color=GRID, linewidth=0.6, zorder=0)
    ax.set_axisbelow(True)
