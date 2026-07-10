"""Compare Cordes-native GA2 NNLS, MuSiC, and BayesPrism outputs by aberration."""
from __future__ import annotations

from pathlib import Path
import os
import sys

import numpy as np
import pandas as pd

import matplotlib
import sys as _sys, pathlib as _pathlib
_sys.path.insert(0, str(_pathlib.Path(__file__).resolve().parents[2] / "src"))
from paths import BMM_WORK  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
MAP = HERE.parent
ROOT = MAP.parent
sys.path.insert(0, str(ROOT / "src"))
import annotations as A  # noqa: E402
import lesions as L  # noqa: E402

BASE = Path(os.environ.get(
    "CORDES_NATIVE_WD",
    str(BMM_WORK / "cordes_native_ga2"),
))
MUSIC = Path(os.environ.get("CORDES_NATIVE_MUSIC", BASE / "music" / "music_theta_plain.csv"))
BAYES = Path(os.environ.get("CORDES_NATIVE_BAYES", BASE / "instaprism" / "instaprism_theta_initial.csv"))
OUT = HERE / "method_comparison"
MIN_N = 8


def states() -> list[str]:
    ref = np.load(HERE / "reference_cordes_native.npz", allow_pickle=True)
    return [str(s) for s in ref["celltypes"]]


def normalize(df: pd.DataFrame, cols: list[str], meta_index: pd.Index) -> pd.DataFrame:
    x = df.copy()
    for c in cols:
        if c not in x.columns:
            x[c] = 0.0
    x = x[cols].astype(float).reindex(meta_index)
    x = x.div(x.sum(1).replace(0, np.nan), axis=0).fillna(0.0)
    return x


def method_tables() -> dict[str, pd.DataFrame]:
    cols = states()
    meta = pd.read_csv(MAP / "composition.csv", index_col=0)
    meta_cols = [c for c in meta.columns if c not in A.CELL_STATE_ORDER]
    raw = {
        "NNLS": pd.read_csv(HERE / "cordes_native_nnls_composition.csv", index_col=0),
        "MuSiC": pd.read_csv(MUSIC, index_col=0),
        "BayesPrism": pd.read_csv(BAYES, index_col=0),
    }
    out = {}
    for method, mat in raw.items():
        states_df = normalize(mat, cols, meta.index)
        out[method] = pd.concat([meta[meta_cols], states_df], axis=1)
    return out


def aberration_rows(comp: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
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
    df = pd.DataFrame(rows)
    df["argpos"] = [int(comp.loc[r.samples, cols].mean().to_numpy().argmax()) for r in df.itertuples()]
    df["tier_order"] = df["tier"].map(lambda t: A.ANNOTATION_TIERS[t]["order"])
    return df.sort_values(["tier_order", "argpos", "name"]).reset_index(drop=True)


def draw(methods: dict[str, pd.DataFrame], rows: pd.DataFrame, cols: list[str], path: Path) -> None:
    labels = [f"{r.name}  (n={r.n})" for r in rows.itertuples()]
    mats = {m: np.vstack([df.loc[r.samples, cols].mean().to_numpy() for r in rows.itertuples()])
            for m, df in methods.items()}
    fig, axes = plt.subplots(1, len(mats), figsize=(6.6 * len(mats), max(6, .34 * len(rows) + 2.4)),
                             sharey=True)
    if len(mats) == 1:
        axes = [axes]
    im = None
    for ax, (method, mat) in zip(axes, mats.items()):
        im = ax.imshow(mat, aspect="auto", cmap="magma", vmin=0, vmax=min(.6, np.percentile(mat, 99)))
        ax.set_title(method, loc="left", fontsize=12)
        ax.set_xticks(range(len(cols)))
        ax.set_xticklabels(cols, rotation=45, ha="right", fontsize=8)
        ax.set_yticks(range(len(rows)))
    axes[0].set_yticklabels(labels, fontsize=8)
    for ax in axes[1:]:
        ax.tick_params(labelleft=False)
    fig.colorbar(im, ax=axes, fraction=.018, pad=.01).set_label("mean fraction", fontsize=9)
    fig.suptitle("Cordes-native Global Annotations 2 deconvolution by aberration, n=1,714",
                 fontsize=13, y=1.01)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    print(f"wrote {path}")


def main() -> None:
    OUT.mkdir(exist_ok=True)
    cols = states()
    methods = method_tables()
    for method, table in methods.items():
        table.to_csv(OUT / f"{method.lower()}_composition.csv")
    rows = aberration_rows(methods["NNLS"], cols)
    rows.to_csv(OUT / "aberration_rows.csv", index=False)
    draw(methods, rows, cols, OUT / "cordes_native_ga2_method_heatmap.png")
    print(f"methods={', '.join(methods)} samples={len(next(iter(methods.values())))} states={len(cols)} rows={len(rows)}")


if __name__ == "__main__":
    main()
