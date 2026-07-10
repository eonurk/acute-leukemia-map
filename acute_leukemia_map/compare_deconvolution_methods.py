"""Compare NNLS, MuSiC, and BayesPrism/InstaPrism deconvolution on the map.

All three methods are coerced to the canonical 35-state ontology and summarized
by the same aberration annotations.  Outputs:
  - acute_leukemia_map/deconv_method_comparison/*_composition.csv
  - acute_leukemia_map/deconv_method_comparison/method_absolute_heatmaps.png
  - acute_leukemia_map/deconv_method_comparison/method_enrichment_heatmaps.png
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "src"))
import annotations as A
import lesions as L

MUSIC_THETA = Path(os.environ.get(
    "MUSIC_THETA",
    "/private/tmp/claude-501/-Users-onur-lumc-Desktop-Antrophic-Hackaton/3a6a4b47-36f5-48c8-b2e4-dc2466127e71/scratchpad/bmm/music_cordes_ds100/music_theta_plain.csv",
))
BAYES_THETA = Path(os.environ.get(
    "BAYES_THETA",
    "/private/tmp/claude-501/-Users-onur-lumc-Desktop-Antrophic-Hackaton/3a6a4b47-36f5-48c8-b2e4-dc2466127e71/scratchpad/bmm/instaprism_cordes/instaprism_theta_updated.csv",
))
OUT = HERE / "deconv_method_comparison"
MIN_N = 8


def normalize_states(df: pd.DataFrame) -> pd.DataFrame:
    x = df.copy()
    if "T-entry" in x.columns:
        x["ETP-T"] = x.get("ETP-T", 0.0) + x["T-entry"]
        x = x.drop(columns=["T-entry"])
    for c in A.CELL_STATE_ORDER:
        if c not in x.columns:
            x[c] = 0.0
    x = x[A.CELL_STATE_ORDER].astype(float)
    rs = x.sum(axis=1).replace(0, np.nan)
    x = x.div(rs, axis=0).fillna(0.0)
    return x


def method_tables() -> dict[str, pd.DataFrame]:
    meta = pd.read_csv(HERE / "composition.csv", index_col=0)
    A.validate_composition(meta)
    meta_cols = [c for c in meta.columns if c not in A.CELL_STATE_ORDER]

    raw = {
        "NNLS": meta[A.CELL_STATE_ORDER],
        "MuSiC": pd.read_csv(MUSIC_THETA, index_col=0),
        "BayesPrism": pd.read_csv(BAYES_THETA, index_col=0),
    }
    out = {}
    for method, mat in raw.items():
        states = normalize_states(mat).reindex(meta.index)
        if states.isna().any().any():
            missing = states.index[states.isna().any(1)].tolist()
            raise ValueError(f"{method} is missing composition rows: {missing[:5]}")
        table = pd.concat([meta[meta_cols], states], axis=1)
        A.validate_composition(table)
        out[method] = table
    return out


def aberration_rows(comp: pd.DataFrame) -> pd.DataFrame:
    lab = L.load_labels().set_index("sample_id")
    aml = comp[comp.lineage == "AML"]
    allx = comp[comp.lineage == "ALL"]
    amlidx = [s for s in aml.index if s in lab.index]
    rows = []

    def add(group, tier, name, carriers):
        car = [s for s in carriers if s in comp.index]
        if len(car) >= MIN_N:
            rows.append({"group": group, "tier": tier, "name": name, "n": len(car), "samples": car})

    for e in A.TIER1_ENTITIES:
        add("AML", "AML entity", e, [s for s in amlidx if str(lab.loc[s, "primary_entity"]) == e])
    for g in L.MDR_GENES:
        add("AML", "MDR mutation", g, [s for s in amlidx if lab.loc[s, f"mut_{g}"] == 1])
    for c in A.CYTO_FLAGS:
        add("AML", "MDS cytogenetics", A.CYTO_DISPLAY[c],
            [s for s in amlidx if A.truthy(lab.loc[s, f"cyto_{c}"])])
    for sub in allx["aberration"].value_counts().index:
        if sub in A.EXCLUDED_ALL_SUBTYPES:
            continue
        tier = "T-ALL subtype" if str(sub) == "T-ALL" else "B-ALL subtype"
        add("ALL", tier, sub, allx.index[allx["aberration"] == sub])
    if "stjude_tall_subtype" in allx.columns:
        st = allx[allx["source"].fillna("").eq("StJude")].copy() if "source" in allx.columns else allx.iloc[0:0]
        for sub in st["stjude_tall_subtype"].dropna().value_counts().index:
            add("ALL", "T-ALL subtype", A.TALL_SUBTYPE_DISPLAY.get(str(sub), str(sub)),
                st.index[st["stjude_tall_subtype"].astype(str) == str(sub)])

    rows = pd.DataFrame(rows)
    # Keep one row order for all methods: tier, then dominant NNLS state.
    rows["argpos"] = [
        int(comp.loc[r.samples, A.CELL_STATE_ORDER].mean().to_numpy().argmax())
        for r in rows.itertuples()
    ]
    rows["tier_order"] = rows["tier"].map(lambda t: A.ANNOTATION_TIERS[t]["order"])
    return rows.sort_values(["tier_order", "argpos", "name"]).reset_index(drop=True)


def row_matrix(comp: pd.DataFrame, rows: pd.DataFrame, enrichment: bool) -> np.ndarray:
    vals = []
    base = {
        "AML": comp[comp.lineage == "AML"][A.CELL_STATE_ORDER].mean().to_numpy(),
        "ALL": comp[comp.lineage == "ALL"][A.CELL_STATE_ORDER].mean().to_numpy(),
    }
    for r in rows.itertuples():
        v = comp.loc[r.samples, A.CELL_STATE_ORDER].mean().to_numpy()
        if enrichment:
            v = v - base[r.group]
        vals.append(v)
    return np.vstack(vals)


def draw(methods: dict[str, pd.DataFrame], rows: pd.DataFrame, enrichment: bool, path: Path) -> None:
    labels = [f"{r.name}  (n={r.n})" for r in rows.itertuples()]
    tcol = {t: v["color"] for t, v in A.ANNOTATION_TIERS.items()}
    ycol = [tcol[r.tier] for r in rows.itertuples()]
    seps = [i for i in range(1, len(rows)) if rows.tier.iloc[i] != rows.tier.iloc[i - 1]]

    mats = {m: row_matrix(c, rows, enrichment) for m, c in methods.items()}
    fig, axes = plt.subplots(1, len(mats), figsize=(7.2 * len(mats), max(6, 0.34 * len(rows) + 2.4)),
                             sharey=True)
    if len(mats) == 1:
        axes = [axes]

    if enrichment:
        vmax = max(float(np.percentile(np.abs(M), 98)) for M in mats.values())
        cmap = "RdBu_r"
        norm = TwoSlopeNorm(0, -vmax, vmax)
        cbar_label = "carrier - lineage baseline"
        title = "Within-lineage composition enrichment by aberration"
    else:
        cmap = LinearSegmentedColormap.from_list("amber", ["#0d1524", "#3a4a63", "#e0872a", "#ffd9a0"])
        norm = None
        cbar_label = "mean fraction"
        title = "Absolute composition by aberration"

    im = None
    for ax, (method, M) in zip(axes, mats.items()):
        im = ax.imshow(M, aspect="auto", cmap=cmap, norm=norm, vmin=None if enrichment else 0,
                       vmax=None if enrichment else 0.5)
        ax.set_title(method, fontsize=12, loc="left")
        ax.set_xticks(range(len(A.CELL_STATE_ORDER)))
        ax.set_xticklabels(A.CELL_STATE_ORDER, rotation=45, ha="right", fontsize=8)
        ax.axvline(A.LYMPHOID_START - 0.5, color="#888", lw=1, ls=":")
        for s in seps:
            ax.axhline(s - 0.5, color="w" if not enrichment else "#555", lw=1.2)
        ax.set_yticks(range(len(rows)))

    axes[0].set_yticklabels(labels, fontsize=8)
    for yt, c in zip(axes[0].get_yticklabels(), ycol):
        yt.set_color(c)
    for ax in axes[1:]:
        ax.tick_params(labelleft=False)

    fig.colorbar(im, ax=axes, fraction=0.018, pad=0.01).set_label(cbar_label, fontsize=9)
    fig.suptitle(title + "  |  AML/B-ALL/T-ALL tiers, NNLS vs MuSiC vs BayesPrism/InstaPrism, n=1,714 samples",
                 fontsize=13, y=1.01)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    print(f"wrote {path}")


def main() -> None:
    OUT.mkdir(exist_ok=True)
    methods = method_tables()
    for method, df in methods.items():
        df.to_csv(OUT / f"{method.lower()}_composition.csv")
    rows = aberration_rows(methods["NNLS"])
    draw(methods, rows, enrichment=False, path=OUT / "method_absolute_heatmaps.png")
    draw(methods, rows, enrichment=True, path=OUT / "method_enrichment_heatmaps.png")
    print(f"methods: {', '.join(methods)} | samples={len(next(iter(methods.values())))} | rows={len(rows)}")


if __name__ == "__main__":
    main()
