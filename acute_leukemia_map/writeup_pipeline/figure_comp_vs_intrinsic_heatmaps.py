"""Composition vs cell-intrinsic, on InstaPrism's full 27-state GA2 composition.

Exact linear-CPM mixture split (per the driver-decomposition method): fit the bulk
as a mixture of the 27 InstaPrism cell-state signatures, E ~ M . pi^T; the residual
R = E - M.pi^T is the cell-intrinsic expression the mixture cannot explain.

Per lesion (carriers vs same-lineage background):
  dE = COMP + INTR ,  COMP = M.dpi  ,  INTR = dE - COMP = dR
  frac_comp = <dE,COMP>/<dE,dE> ,  frac_intr = <dE,INTR>/<dE,dE>

The 27 states are kept (incl. thymic DN/ISP/DP) on purpose -- the thymus was
integrated so T-ALL subtypes' thymocyte-arrest composition is representable; within
AML the ~constant thymic bleed cancels in the carrier-minus-background contrast.

Two paired heatmaps (lesion x 27 states):
  COMPOSITION  = mean InstaPrism cell-state fraction (differentiation identity)
  CELL-INTRINSIC = alignment of the intrinsic residual with each state's program
                   (cosine(INTR, M_c)); where the lesion reprograms cells beyond the mix
Right strip = frac_intr (overall intrinsic share of the bulk signature).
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
MAP = HERE.parent
ROOT = MAP.parent
sys.path.insert(0, str(MAP))
sys.path.insert(0, str(ROOT / "src"))
from bulk_matrix import load_expanded_symbol_counts  # noqa: E402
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
              "MDS cytogenetics": "AML MDS cytogenetics",
              "B-ALL subtype": "B-ALL", "T-ALL subtype": "T-ALL"}
N_HVG = 3000


def load():
    comp = pd.read_csv(HERE / "method_comparison" / "bayesprism_composition.csv", index_col=0)
    rows = pd.read_csv(HERE / "method_comparison" / "aberration_rows.csv")
    rows = rows[rows["name"] != "T-ALL"].reset_index(drop=True)  # drop coarse T-ALL bucket
    rows["samples"] = rows["samples"].apply(ast.literal_eval)

    cnt = load_expanded_symbol_counts()
    samples = [s for s in comp.index if s in cnt.columns]
    comp = comp.loc[samples]
    counts = cnt[samples].to_numpy(float)                      # genes x samples
    cpm = counts / counts.sum(0, keepdims=True) * 1e6          # LINEAR cpm (mixture-linear)
    expressed = (cpm > 1).mean(1) > 0.1
    cpm = cpm[expressed]
    hv = np.argsort(cpm.var(1))[::-1][:N_HVG]
    E = cpm[hv]                                                # HVG x samples (linear cpm)
    Pi = comp[STATES].to_numpy(float)                          # samples x 27
    Pi = Pi / Pi.sum(1, keepdims=True)
    return comp, rows, samples, E, Pi


def decompose(E, Pi):
    """Fit E ~ M.Pi^T (linear cpm); return state signatures M and residual R."""
    M = E @ Pi @ np.linalg.pinv(Pi.T @ Pi)                     # HVG x 27
    R = E - M @ Pi.T                                           # HVG x samples (intrinsic)
    return M, R


def lesion_stats(rows, comp, samples, E, M, R, Pi):
    S = {s: i for i, s in enumerate(samples)}
    lineage = comp["lineage"].to_numpy()
    is_tall = (comp["aberration"].astype(str) == "T-ALL").to_numpy()
    grp = np.where(lineage == "AML", "AML", np.where(is_tall, "TALL", "BALL"))
    Mn = M / (np.linalg.norm(M, axis=0, keepdims=True) + 1e-12)

    out = []
    for r in rows.itertuples():
        car = np.array([S[s] for s in r.samples if s in S])
        if len(car) < 8:
            continue
        g = grp[car[0]]
        bg = np.where((grp == g) & ~np.isin(np.arange(len(samples)), car))[0]
        dE = E[:, car].mean(1) - E[:, bg].mean(1)
        dpi = Pi[car].mean(0) - Pi[bg].mean(0)
        COMP = M @ dpi
        INTR = dE - COMP
        den = float(dE @ dE) + 1e-12
        frac_comp = float(dE @ COMP / den)
        frac_intr = float(dE @ INTR / den)
        intr_loc = (INTR / (np.linalg.norm(INTR) + 1e-12)) @ Mn   # 27 cosines
        out.append(dict(name=r.name, tier=r.tier, n=r.n,
                        meanpi=Pi[car].mean(0), intr_loc=intr_loc,
                        frac_comp=frac_comp, frac_intr=np.clip(frac_intr, 0, 1)))
    return out


def draw(stats):
    comp_mat = np.vstack([s["meanpi"] for s in stats])
    intr_mat = np.vstack([s["intr_loc"] for s in stats])
    labels = [f"{s['name']}  (n={s['n']})" for s in stats]
    tiers = [s["tier"] for s in stats]
    fintr = np.array([s["frac_intr"] for s in stats])
    bounds = [i for i in range(1, len(tiers)) if tiers[i] != tiers[i - 1]]
    lin_bounds = [i for i in range(1, len(STATE_LIN)) if STATE_LIN[i] != STATE_LIN[i - 1]]
    nrow = len(stats)

    fig = plt.figure(figsize=(11.4, 0.212 * nrow + 1.7))
    gs = fig.add_gridspec(2, 5, height_ratios=[0.13, 4.0],
                          width_ratios=[0.14, 3.4, 3.4, 0.55, 0.10],
                          hspace=0.015, wspace=0.05,
                          left=0.135, right=0.95, top=0.9, bottom=0.11)
    ax_tier = fig.add_subplot(gs[1, 0])
    axC = fig.add_subplot(gs[1, 1]); axC_top = fig.add_subplot(gs[0, 1], sharex=axC)
    axI = fig.add_subplot(gs[1, 2], sharey=axC); axI_top = fig.add_subplot(gs[0, 2], sharex=axI)
    axF = fig.add_subplot(gs[1, 3], sharey=axC)
    cax = fig.add_subplot(gs[1, 4])

    # composition heatmap (sequential)
    vmaxC = float(np.percentile(comp_mat, 99))
    imC = axC.imshow(comp_mat, aspect="auto", cmap=NF.SEQ, vmin=0, vmax=vmaxC)
    # intrinsic heatmap (diverging, symmetric)
    vmaxI = float(np.percentile(np.abs(intr_mat), 98))
    imI = axI.imshow(intr_mat, aspect="auto", cmap=NF.DIVERGING, vmin=-vmaxI, vmax=vmaxI)

    for ax, im, title, sub in [(axC, imC, "COMPOSITION", "mean InstaPrism cell-state fraction"),
                               (axI, imI, "CELL-INTRINSIC", "intrinsic residual aligned to state program")]:
        for b in bounds:
            ax.axhline(b - 0.5, color="white", lw=1.6); ax.axhline(b - 0.5, color=NF.INK, lw=0.35)
        for b in lin_bounds:
            ax.axvline(b - 0.5, color="white", lw=1.0)
        ax.set_xticks(range(len(STATES)))
        ax.set_xticklabels(STATES, rotation=60, ha="right", fontsize=5.2)
        ax.tick_params(length=0)
        for sp in ax.spines.values():
            sp.set_linewidth(0.5)
        ax.set_title(title, fontsize=8.5, loc="left", fontweight="bold")
        ax.text(0.0, 1.11, sub, transform=ax.transAxes, fontsize=5.8, color=NF.MUTED, va="bottom")
    axC.set_yticks(range(nrow)); axC.set_yticklabels(labels, fontsize=5.8)
    axI.tick_params(labelleft=False)

    # top lineage strips
    for axt in (axC_top, axI_top):
        for j, lin in enumerate(STATE_LIN):
            axt.add_patch(Rectangle((j - 0.5, 0), 1, 1, color=NF.LINEAGE[lin], lw=0))
        for lin in LIN_ORDER:
            idx = [j for j, l in enumerate(STATE_LIN) if l == lin]
            axt.text(np.mean(idx), 0.5, lin if len(idx) > 1 else "", ha="center", va="center",
                     fontsize=5.0, color="white", fontweight="bold")
        axt.set_xlim(-0.5, len(STATES) - 0.5); axt.set_ylim(0, 1); axt.axis("off")

    # tier strip (left)
    for i, t in enumerate(tiers):
        ax_tier.add_patch(Rectangle((0, i - 0.5), 1, 1, color=NF.TIER[t], lw=0))
    seg = [0] + bounds + [nrow]
    for a, b in zip(seg[:-1], seg[1:]):
        ax_tier.text(0.5, (a + b - 1) / 2, TIER_LABEL[tiers[a]], rotation=90, ha="center",
                     va="center", fontsize=5.2, color="white", fontweight="bold", clip_on=False)
    ax_tier.set_ylim(nrow - 0.5, -0.5); ax_tier.set_xlim(0, 1); ax_tier.axis("off")

    # frac_intr bar (right)
    axF.barh(range(nrow), fintr, color=[NF.TIER[t] for t in tiers], height=0.82, zorder=3)
    axF.set_ylim(nrow - 0.5, -0.5); axF.set_xlim(0, 1)
    axF.axvline(0.5, color=NF.MUTED, lw=0.5, ls=(0, (2, 2)))
    axF.set_xticks([0, 0.5, 1.0]); axF.set_xticklabels(["0", ".5", "1"], fontsize=5.2)
    axF.tick_params(labelleft=False, length=2, width=0.5)
    axF.set_title("frac\nintrinsic", fontsize=5.8, loc="center")
    for sp in ["top", "right", "left"]:
        axF.spines[sp].set_visible(False)

    cb = fig.colorbar(imI, cax=cax); cb.set_label("intrinsic alignment (cosine)", fontsize=6)
    cb.ax.tick_params(labelsize=5.5, width=0.5, length=2); cb.outline.set_linewidth(0.5)

    fig.text(0.135, 0.965, "Composition vs cell-intrinsic decomposition of every leukemia lesion",
             fontsize=9.5, fontweight="bold", ha="left", va="bottom")
    fig.text(0.135, 0.938, "InstaPrism 27-state GA2 mixture · exact linear-CPM split · carriers vs same-lineage background · n = 1,714",
             fontsize=6.6, color=NF.MUTED, ha="left", va="bottom")
    fig.savefig(HERE / "figure_comp_vs_intrinsic_heatmaps.png")
    fig.savefig(HERE / "figure_comp_vs_intrinsic_heatmaps.pdf")
    print(f"wrote figure_comp_vs_intrinsic_heatmaps.png/.pdf  ({nrow} lesions x {len(STATES)} states)")


def main():
    comp, rows, samples, E, Pi = load()
    M, R = decompose(E, Pi)
    print(f"decomposition: {E.shape[0]} HVG x {len(samples)} samples x {len(STATES)} states")
    stats = lesion_stats(rows, comp, samples, E, M, R, Pi)
    tab = pd.DataFrame([{k: s[k] for k in ("name", "tier", "n", "frac_comp", "frac_intr")} for s in stats])
    tab.to_csv(HERE / "comp_vs_intrinsic_ga2_fractions.csv", index=False)
    print(tab.round(2).to_string(index=False))
    draw(stats)


if __name__ == "__main__":
    main()
