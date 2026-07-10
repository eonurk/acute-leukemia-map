"""Signature-level QC for the integrated BMM + thymus reference.

The UMAP QC figures show that thymus early-T cells sit on the T-lineage island
after anchor correction.  These two figures instead interrogate the *production
signature matrix* (reference_integrated_fine.npz) directly, so they do not need
the multi-GB single-cell h5ads:

  1. reference_state_similarity.png
     Spearman correlation between the 35 state signatures on high-variance genes.
     Confirms the 3 grafted thymus states (ETP-T, DN-T, DP-T) form a coherent
     T-development block that connects the early-lymphoid progenitors (MLP/CLP)
     to the mature BMM T cells, rather than sitting off on their own.

  2. reference_tlineage_markers.png
     Canonical hematopoietic + T-development markers (z-scored per gene across
     states).  Shows the thymus states carry the ETP->DN->DP program
     (CD34/CD7/DNTT/RAG1/PTCRA/CD1A rising, CD4/CD8 switching on at DP) that the
     BoneMarrowMap states do not cover -- the reason the thymus graft exists.
"""
from __future__ import annotations

from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np
import pandas as pd
from scipy.stats import rankdata

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OUT = HERE / "reference_atlas_qc"
REF = HERE / "reference_integrated_fine.npz"

sys.path.insert(0, str(ROOT / "src"))
import annotations as A

THYMUS_STATES = ["ETP-T", "DN-T", "DP-T"]

FAMILY_COLOR = {
    "stem/progenitor": "#c1272d",
    "granulocyte/monocyte": "#8bc34a",
    "dendritic": "#f2a900",
    "erythroid/megakaryocytic": "#2e7d32",
    "B-lineage": "#1f77b4",
    "T-lineage": "#f57c00",
    "NK": "#9c8ad6",
}

# Canonical markers grouped by program.  Order within groups is developmental.
MARKER_GROUPS = [
    ("Stem/prog", ["CD34", "SPI1"]),
    ("Myeloid", ["MPO", "ELANE", "LYZ", "CD14"]),
    ("Ery/Mk", ["GATA1", "HBB"]),
    ("B", ["CD19", "CD79A", "MS4A1"]),
    ("Early-T / thymus", ["CD7", "CCR9", "DNTT", "RAG1", "RAG2", "CD1A", "CD1E",
                          "PTCRA", "NOTCH1", "HES1", "BCL11B", "GATA3", "TCF7"]),
    ("T commit", ["CD4", "CD8A", "CD8B", "CD3D", "CD3E", "TRAC", "TRBC2", "IL7R"]),
    ("NK", ["NKG7", "GNLY"]),
    ("Cycling", ["MKI67"]),
]


def load_reference() -> tuple[np.ndarray, np.ndarray, list[str]]:
    d = np.load(REF, allow_pickle=True)
    genes = np.array([str(g) for g in d["genes"]])
    states = [str(s) for s in d["celltypes"]]
    sig = d["sig"].astype(float)  # genes x states, linear CP10k
    return sig, genes, states


def ordered_states(states: list[str]) -> list[str]:
    have = set(states)
    ordered = [s for s in A.CELL_STATE_ORDER if s in have]
    ordered += [s for s in states if s not in ordered]  # anything unmapped, keep
    return ordered


def spearman_matrix(logsig: np.ndarray) -> np.ndarray:
    ranked = np.column_stack([rankdata(logsig[:, j]) for j in range(logsig.shape[1])])
    ranked = ranked - ranked.mean(0, keepdims=True)
    norm = np.sqrt((ranked ** 2).sum(0))
    return (ranked.T @ ranked) / np.outer(norm, norm)


def family_bar(ax, states: list[str], horizontal: bool) -> None:
    for i, s in enumerate(states):
        fam = "T-lineage" if s in THYMUS_STATES else A.CELL_STATE_FAMILY.get(s, "other")
        c = FAMILY_COLOR.get(fam, "#cccccc")
        if horizontal:
            ax.add_patch(Rectangle((i, 0), 1, 1, color=c, lw=0))
        else:
            ax.add_patch(Rectangle((0, i), 1, 1, color=c, lw=0))
    if horizontal:
        ax.set_xlim(0, len(states)); ax.set_ylim(0, 1)
    else:
        ax.set_xlim(0, 1); ax.set_ylim(0, len(states))
    ax.invert_yaxis()
    ax.axis("off")


def bold_thymus(labels: list[str]):
    return ["$\\bf{" + l.replace("-", "\\text{-}") + "}$" if l in THYMUS_STATES else l
            for l in labels]


def plot_similarity(sig: np.ndarray, genes: np.ndarray, states: list[str]) -> None:
    order = ordered_states(states)
    idx = [states.index(s) for s in order]
    logsig = np.log1p(sig[:, idx])

    var = logsig.var(1)
    hv = np.argsort(var)[::-1][:2000]
    corr = spearman_matrix(logsig[hv])

    fig = plt.figure(figsize=(12.5, 11))
    gs = fig.add_gridspec(2, 2, width_ratios=[12, 0.7], height_ratios=[0.35, 12],
                          wspace=0.02, hspace=0.02)
    ax = fig.add_subplot(gs[1, 0])
    im = ax.imshow(corr, cmap="RdBu_r", vmin=-1, vmax=1, aspect="equal")
    n = len(order)
    ax.set_xticks(range(n)); ax.set_yticks(range(n))
    ax.set_xticklabels(bold_thymus(order), rotation=90, fontsize=7)
    ax.set_yticklabels(bold_thymus(order), fontsize=7)
    ax.tick_params(length=0)
    # outline the thymus block
    tpos = [order.index(s) for s in THYMUS_STATES if s in order]
    lo, hi = min(tpos), max(tpos) + 1
    for span in [(lo, hi)]:
        ax.add_patch(Rectangle((span[0] - 0.5, span[0] - 0.5), span[1] - span[0],
                               span[1] - span[0], fill=False, ec="black", lw=2))

    ax_top = fig.add_subplot(gs[0, 0]); family_bar(ax_top, order, horizontal=True)
    cax = fig.add_subplot(gs[1, 1])
    fig.colorbar(im, cax=cax, label="Spearman r across high-variance genes")

    handles = [Rectangle((0, 0), 1, 1, color=c) for c in FAMILY_COLOR.values()]
    ax.legend(handles, list(FAMILY_COLOR.keys()), loc="upper left",
              bbox_to_anchor=(1.15, 1.0), frameon=False, fontsize=8, title="lineage family")
    fig.suptitle("Integrated reference: state signature similarity\n"
                 "grafted thymus states (bold) bridge early-lymphoid progenitors and mature T",
                 fontsize=12)
    path = OUT / "reference_state_similarity.png"
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {path}")

    # print where the thymus states' nearest BMM neighbours are
    print("\nNearest states to each grafted thymus state (Spearman r):")
    for s in THYMUS_STATES:
        j = order.index(s)
        r = corr[j].copy(); r[j] = -np.inf
        top = np.argsort(r)[::-1][:5]
        print(f"  {s:6s}: " + ", ".join(f"{order[k]}({corr[j, k]:.2f})" for k in top))


def plot_markers(sig: np.ndarray, genes: np.ndarray, states: list[str]) -> None:
    order = ordered_states(states)
    sidx = [states.index(s) for s in order]
    gpos = {g: i for i, g in enumerate(genes)}

    rows, row_groups, group_bounds = [], [], []
    start = 0
    for gname, glist in MARKER_GROUPS:
        present = [g for g in glist if g in gpos]
        for g in present:
            rows.append(g); row_groups.append(gname)
        group_bounds.append((gname, start, start + len(present)))
        start += len(present)

    M = np.log1p(np.array([sig[gpos[g], sidx] for g in rows]))  # genes x states
    z = (M - M.mean(1, keepdims=True)) / (M.std(1, keepdims=True) + 1e-9)

    fig, ax = plt.subplots(figsize=(13.5, 12))
    im = ax.imshow(z, cmap="magma", aspect="auto", vmin=-1.2, vmax=2.2)
    ax.set_xticks(range(len(order)))
    ax.set_xticklabels(bold_thymus(order), rotation=90, fontsize=8)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels(rows, fontsize=8)
    ax.tick_params(length=0)

    # highlight the thymus columns
    for s in THYMUS_STATES:
        c = order.index(s)
        ax.add_patch(Rectangle((c - 0.5, -0.5), 1, len(rows), fill=False, ec="cyan", lw=1.6))
    # group dividers + labels
    for gname, lo, hi in group_bounds:
        if lo > 0:
            ax.axhline(lo - 0.5, color="white", lw=1.2)
        ax.text(-4.4, (lo + hi - 1) / 2, gname, rotation=90, va="center", ha="center",
                fontsize=8, fontweight="bold")
    fig.colorbar(im, ax=ax, label="row z-score (log1p CP10k across states)", shrink=0.5, pad=0.02)
    ax.set_title("Integrated reference: marker programs across states\n"
                 "thymus states (cyan) supply the ETP->DN->DP early-T program absent from BoneMarrowMap",
                 fontsize=12)
    path = OUT / "reference_tlineage_markers.png"
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {path}")


def main() -> None:
    OUT.mkdir(exist_ok=True)
    sig, genes, states = load_reference()
    print(f"reference: {sig.shape[0]:,} genes x {len(states)} states "
          f"({len(THYMUS_STATES)} grafted thymus states)")
    plot_similarity(sig, genes, states)
    plot_markers(sig, genes, states)


if __name__ == "__main__":
    main()
