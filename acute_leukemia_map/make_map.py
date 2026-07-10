"""Step 3: the pan-acute-leukemia differentiation map, at LESION granularity.

Rows = specific aberrations, not lumped classes: AML tier-1 entities + tier-2 MDR mutations
(STAG2/BCOR/SRSF2/ASXL1/U2AF1/SF3B1/EZH2/ZRSR2) + tier-3 MDS cytogenetics,
B-ALL subtypes, and T-ALL subtypes.
Two panels:
  (A) absolute composition  — what normal cell type each aberration's leukemias resemble.
  (B) within-lineage enrichment — how each aberration SHIFTS composition vs its lineage
      baseline (carriers − other same-lineage), i.e. its specific effect on proportions.
"""
from __future__ import annotations
import os, sys, numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "src"))
import annotations as A
import lesions as L
MIN_N = 8

ORDER = A.CELL_STATE_ORDER
SHORT = ORDER
LYMPH_DIV = A.LYMPHOID_START
CYTO = A.CYTO_FLAGS
CYNAME = A.CYTO_DISPLAY
TIER1 = A.TIER1_ENTITIES
_truthy = A.truthy


def build_rows(comp):
    A.validate_composition(comp)
    lab = L.load_labels().set_index("sample_id")
    aml = comp[comp.lineage == "AML"]; allx = comp[comp.lineage == "ALL"]
    amlidx = [s for s in aml.index if s in lab.index]
    rows = []

    def add(group, tier, name, carriers):
        car = [s for s in carriers if s in comp.index]
        if len(car) >= MIN_N:
            rows.append(dict(group=group, tier=tier, name=name, n=len(car),
                             comp=comp.loc[car, ORDER].mean().values))

    for e in TIER1:
        add("AML", "AML entity", e, [s for s in amlidx if str(lab.loc[s, "primary_entity"]) == e])
    for g in L.MDR_GENES:
        col = f"mut_{g}"
        add("AML", "MDR mutation", g, [s for s in amlidx if lab.loc[s, col] == 1])
    for c in CYTO:
        col = f"cyto_{c}"
        add("AML", "MDS cytogenetics", CYNAME[c], [s for s in amlidx if _truthy(lab.loc[s, col])])
    for sub, n in allx["aberration"].value_counts().items():
        if sub in A.EXCLUDED_ALL_SUBTYPES:
            continue
        tier = "T-ALL subtype" if str(sub) == "T-ALL" else "B-ALL subtype"
        add("ALL", tier, sub, allx.index[allx["aberration"] == sub])
    if "stjude_tall_subtype" in allx.columns:
        st = allx[allx["source"].fillna("").eq("StJude")].copy() if "source" in allx.columns else allx.iloc[0:0]
        for sub, n in st["stjude_tall_subtype"].dropna().value_counts().items():
            add("ALL", "T-ALL subtype", A.TALL_SUBTYPE_DISPLAY.get(str(sub), str(sub)),
                st.index[st["stjude_tall_subtype"].astype(str) == str(sub)])

    df = pd.DataFrame(rows)
    df["argpos"] = [int(np.argmax(c)) for c in df["comp"]]
    df["to"] = df["tier"].map(lambda t: A.ANNOTATION_TIERS[t]["order"])
    df = df.sort_values(["to", "argpos", "name"]).reset_index(drop=True)
    return df


def heatmaps(df, comp):
    M = np.vstack(df["comp"].values)
    # z-score each state across aberrations -> exposes SUBTLE driver-to-driver differences
    # (removes the ~uniform baseline like the DP-T thymus bleed, and the dominant identity)
    E = (M - M.mean(0)) / (M.std(0) + 1e-9)

    labels = [f"{r.name}  (n={r.n})" for r in df.itertuples()]
    tcol = {t: v["color"] for t, v in A.ANNOTATION_TIERS.items()}
    ycol = [tcol[r.tier] for r in df.itertuples()]
    seps = [i for i in range(1, len(df)) if df.tier.iloc[i] != df.tier.iloc[i - 1]]

    import json
    ci = {}
    try:
        ci = {k: v["cell_intrinsic_frac"] for k, v in json.load(open(os.path.join(HERE, "comp_vs_intrinsic.json"))).items()}
    except Exception:
        pass
    fig = plt.figure(figsize=(18, 0.34 * len(df) + 2.4))
    gs = fig.add_gridspec(1, 3, width_ratios=[1, 1, 0.42], wspace=0.5)
    axA = fig.add_subplot(gs[0, 0]); axB = fig.add_subplot(gs[0, 1]); axC = fig.add_subplot(gs[0, 2])
    ampl = LinearSegmentedColormap.from_list("amber", ["#0d1524", "#3a4a63", "#e0872a", "#ffd9a0"])
    imA = axA.imshow(M, aspect="auto", cmap=ampl, vmin=0, vmax=0.5)
    axA.set_title("A. What each aberration resembles\n(absolute mean composition)", fontsize=11, loc="left")
    dv = float(np.percentile(np.abs(E),98))
    imB = axB.imshow(E, aspect="auto", cmap="RdBu_r", norm=TwoSlopeNorm(0, -dv, dv))
    axB.set_title("B. Subtle differences between drivers\n(z-score per state, across aberrations)", fontsize=11, loc="left")

    for ax, im, lab in [(axA, imA, "mean fraction"), (axB, imB, "z-score")]:
        ax.set_xticks(range(len(SHORT))); ax.set_xticklabels(SHORT, rotation=45, ha="right", fontsize=8.5)
        ax.axvline(LYMPH_DIV - 0.5, color="#888", lw=1, ls=":")
        for s in seps:
            ax.axhline(s - 0.5, color="w", lw=1.5)
        fig.colorbar(im, ax=ax, fraction=0.026, pad=0.02).set_label(lab, fontsize=8)
    axA.set_yticks(range(len(df))); axA.set_yticklabels(labels, fontsize=8)
    for yt, c in zip(axA.get_yticklabels(), ycol): yt.set_color(c)
    axB.set_yticks(range(len(df))); axB.set_yticklabels([])

    # C: cell-intrinsic fraction (how much of the signature is a program BEYOND the differentiation state)
    y = np.arange(len(df))
    fr = [ci.get(r.name, np.nan) for r in df.itertuples()]
    axC.barh(y, [1] * len(df), color="#e7edf4", height=0.82)                 # compositional track
    axC.barh(y, fr, color=[tcol[r.tier] for r in df.itertuples()], height=0.82)
    for yi, f in zip(y, fr):
        if f == f:
            axC.text(min(f, 0.98) + 0.02, yi, f"{f:.0%}", va="center", fontsize=7)
    axC.set_ylim(-0.5, len(df) - 0.5); axC.invert_yaxis()
    axC.set_yticks([]); axC.set_xlim(0, 1.25); axC.set_xticks([0, 0.5, 1.0])
    axC.set_xlabel("cell-intrinsic\nfraction", fontsize=9)
    axC.set_title("C. Beyond composition\n(program in the cells)", fontsize=11, loc="left")
    for s in seps:
        axC.axhline(s - 0.5, color="#bbb", lw=1)

    fig.suptitle("Every acute-leukemia aberration imposes a differentiation identity  ·  "
                 "one normal reference, one method, AML + ALL", fontsize=12.5, y=1.005)
    fig.text(0.012, 0.5, "AML entities  ->  MDR mutations  ->  MDS cytogenetics  ->  B-ALL  ->  T-ALL",
             rotation=90, va="center", fontsize=8, color="#888")
    fig.savefig(os.path.join(HERE, "skew_heatmap.png"), dpi=150, bbox_inches="tight")
    print(f"wrote skew_heatmap.png  ({len(df)} aberrations)")


if __name__ == "__main__":
    comp = pd.read_csv(os.path.join(HERE, "composition.csv"), index_col=0)
    heatmaps(build_rows(comp), comp)
